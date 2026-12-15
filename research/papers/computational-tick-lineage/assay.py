"""Post hoc analysis of saved states. No fitting or long-run simulation.
Uses the assayed input generator's draw order, the archived linear heads, and
a teacher-forced one-step evaluation at late first mismatches.
Usage: python assay.py /path/to/archives
"""
from pathlib import Path
import io,sys,hashlib,json,zipfile,pickletools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'raw'
OUT=ROOT/'data'
CP={651000000:('checkpoint0.zip','66f1e75728af70358e24a875116f93cf6012c24585c87c4dd1b7c646c3e6fc93'),
    632730000:('checkpoint1.zip','517cf4a22c1c09571376a40b771af952aac146974918665e90369f5dd439a86c')}
SEED_SHA='39b9377c002f6114f14f55c66609c95f46c6476c603a51b10002feac4db5db41'
def checked(name,sha):
    data=(RAW/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==sha
    return zipfile.ZipFile(io.BytesIO(data))

def parameters(cp):
    # These two fixed SHA-verified PyTorch checkpoints have the same contiguous
    # little-endian storage layout. Inspect metadata without unpickling code.
    z=checked(*CP[cp])
    data=z.read('checkpoint.pt')
    assert hashlib.sha256(data).hexdigest()==json.loads(z.read('night_summary.json'))['checkpoint_sha256']
    model=zipfile.ZipFile(io.BytesIO(data))
    assert model.read('checkpoint/byteorder')==b'little'
    tokens=[v for op,v,_ in pickletools.genops(model.read('checkpoint/data.pkl')) if op.name=='BINUNICODE']
    shapes={0:('W',(6,26,224)),1:('b',(6,224)),2:('V',(6,7,32,4)),3:('c',(6,7,4)),
            4:('R',(6,26,6)),5:('rb',(6,6)),6:('A',(6,7,6)),7:('ab',(6,6)),
            8:('gates',(105,6)),10:('generator.core.0.weight',(64,37)),11:('generator.core.0.bias',(64,)),
            12:('generator.core.2.weight',(48,64)),13:('generator.core.2.bias',(48,)),
            14:('generator.x.weight',(10,48)),15:('generator.x.bias',(10,)),
            20:('head.weight',(10,24)),21:('head.bias',(10,))}
    w={}
    for j,(key,shape) in shapes.items():
        assert str(j) in tokens[tokens.index(key)+1:tokens.index(key)+4]
        w[key]=np.frombuffer(model.read('checkpoint/data/'+str(j)),dtype='<f4').reshape(shape)
    return w

def schedules(seed,ds):
    # Match all calls to default_rng in the corrected native assay, including
    # two instrumentation tests and unused choices between successive cases.
    g=np.random.default_rng(seed)
    def pair(d):
        return (int(g.integers(1,9))*int(d)+int(g.integers(0,d)),int(d))
    pair(ds[0]);pair(ds[1])
    for case,d in enumerate(g.choice(ds,size=8,replace=False)):
        other=g.choice(ds[ds!=d])
        warmup=[pair(d) for _ in range(4)]
        seq=[pair(other) for _ in range(16)]
        direction=g.normal(size=4)
        residues=g.choice(d,2,replace=False)
        quotient=g.integers(1,9)
        yield case,seq

def encoded(seq):
    return np.asarray([[((int(v)>>(2*i))&3)*2/3-1 for v in pair for i in range(5)] for pair in seq],np.float32)

def decode(S,w):
    # Independent evaluation of the same ten binary readouts at every block end.
    h=S[104::105].reshape(16,24)
    W=w['head.weight'];bias=w['head.bias']
    v=h.astype('float64')@W.T+bias
    f=h@W.T+bias
    serial=np.tile(bias,(16,1))
    for j in range(24):serial+=h[:,j,None]*W[None,:,j]
    assert np.array_equal(v>0,f>0) and np.array_equal(v>0,serial>0)
    return (v>0)@(1<<np.arange(10)),np.abs(v).min(1)

def generator(S,X,w,ticks,clock=420):
    # Reconstruct post-warmup encoder signals from *observed* states. The
    # unknown initial generator h has coefficient 2^(-m) after m refreshes.
    h=np.zeros(48);data={};updates=0
    def linear(label,x):
        return w['generator.'+label+'.weight']@x+w['generator.'+label+'.bias']
    for i in range(max(ticks)+1):
        x=X[i//105].astype(float)
        event=(clock+i)%11==0
        if event:
            assert i>0
            feat=np.r_[x,S[i-1].ravel()/4,1.,0.,0.]
            h=.5*h+.5*np.tanh(linear('core.2',np.tanh(linear('core.0',feat))))
            updates+=1
        if i%105==0 or event:
            xx=np.clip(x+.5*np.tanh(linear('x',h)),-1,1)
            n=updates;signal_h=h.copy()
        if i in ticks:data[i]=(xx,n,signal_h)
    return data

def vector(S,i,H,C,xx):
    old=S[i-1].astype(float)
    # H is a block-local *index*. Convert to absolute row in the archived S.
    ix=i-(i%105)-33+H
    assert ix.min()>=0 and ix.max()<i
    r=np.arange(6)
    left=S[ix[:,0],(r-1)%6]
    right=S[ix[:,1],(r+1)%6]
    remote=old[(r+C+1)%6].copy()
    remote[C==0]=0
    assert C.max()<=3
    return np.concatenate((np.tile(xx,(6,1)),old,left,right,remote),axis=1)

def update(w,v,i):
    # Independent float64 re-evaluation of a single state update, with all
    # choices fixed. Discrete decisions are read directly from the trace.
    u=np.tanh(np.einsum('ri,rij->rj',v,w['W'])+w['b']).reshape(6,7,32)
    q=1/(1+np.exp(-np.einsum('ri,rij->rj',v,w['R'])-w['rb']))
    d=np.einsum('rmi,rmij->rmj',u,w['V'])+w['c']
    out=d[:,0]+(d[:,1:]*q[:,:,None]).sum(axis=1)
    return float(np.float32(.99))*v[:,10:14]+out*w['gates'][i%105,:,None]

def test_one(i,S0,S1,H0,H1,C0,C1,w,xx0,xx1,fixture):
    A=vector(S0,i,H0[i],C0[i],xx0)
    B=vector(S1,i,H1[i],C1[i],xx1)
    Ar=vector(S0,i,H1[i],C0[i],xx0)
    Br=vector(S1,i,H0[i],C1[i],xx1)
    s0,s1,swap0,swap1=(update(w,x,i) for x in (A,B,Ar,Br))
    fixture.append((A,B,Ar,Br,S0[i],S1[i],s0,s1,swap0,swap1))
    norm=np.linalg.norm
    return dict(actual=norm(S0[i].astype(float)-S1[i]),replay=norm(s0-s1),
        err_A=norm(S0[i]-s0),err_B=norm(S1[i]-s1),
        restored_B=norm(s0-swap1),transplanted_A=norm(s1-swap0),
        effect_B=norm(s1-swap1),effect_A=norm(s0-swap0))

def main():
    with np.load(io.BytesIO(checked('seed.zip',SEED_SHA).read('dataset.npz'))) as d:
        pool=np.unique(np.concatenate([d[k] for k in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
        ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)]
        train={tuple(x) for x in d['train']}
    p=pd.read_csv(OUT/'pairs.csv')
    weights={cp:parameters(cp) for cp in CP}
    checkpoints={cp:{k:t.astype(float) for k,t in w.items()} for cp,w in weights.items()}
    manifest={m['name']:m for m in json.loads((ROOT/'manifest.json').read_text())}
    answers=[];tests=[];checks=[];boundary=[];fixture=[]
    for (cp,seed),g in p.groupby(['cp','seed']):
        cp=int(cp)
        name=f'tick-lineage-{"0" if cp==651000000 else "0.03"}-{seed}'
        z=checked(name+'.zip',manifest[name]['digest'].split(':')[-1])
        seqs=dict(schedules(seed,ds)); w=checkpoints[cp]
        for idx,row in g.iterrows():
            case=int(row['case']);seq=seqs[case]
            suffix='natural' if pd.isna(row.amp) else f'amp-{row.amp:.0e}'
            ex=io.BytesIO(z.read(f'case-{case}-{suffix}.npz'))
            with np.load(ex,allow_pickle=False) as a:
                A=a['baseline'];B=a['alternate'];H0=a['base_delay_indices'];H1=a['delay_indices']
                C0=a['base_routes'];C1=a['routes']
            pa,ma=decode(A,weights[cp]);pb,mb=decode(B,weights[cp])
            for j,(n,d) in enumerate(seq):
                answers.append(dict(pair=idx,tick=(j+1)*105,n=n,d=d,in_train=int((n,d) in train),
                    target=n%d,baseline=pa[j],alternate=pb[j],min_margin=min(ma[j],mb[j])))
            if row['mode']!='local':continue
            X=encoded(seq)
            # At each block endpoint test the reconstructed external input
            # against the corresponding archived 24-coordinate transition.
            check=set(range(104,1680,105)) if row.amp==1e-6 else set()
            i=int(row.tH)-1 if pd.notna(row.tH) else -1
            need=check|({i} if i>=420 else set())
            if need:
                g0=generator(A,X,w,need)
                for j in sorted(check):
                    est=update(w,vector(A,j,H0[j],C0[j],g0[j][0]),j)
                    # Compare with a changed low-order base-4 digit at that read,
                    # holding the reconstructed generator signal fixed.
                    signal=g0[j][0]
                    digit=X[j//105,0]
                    control=signal.copy()
                    alt=digit+2/3 if digit<.9 else digit-2/3
                    control[0]=np.clip(alt+.5*np.tanh(w['generator.x.weight'][0]@g0[j][2]+w['generator.x.bias'][0]),-1,1)
                    bad=update(w,vector(A,j,H0[j],C0[j],control),j)
                    checks.append(dict(pair=idx,tick=j+1,error=np.linalg.norm(est-A[j]),other_digit_error=np.linalg.norm(bad-A[j])))
            if i<0:continue
            assert not (H0[:i]!=H1[:i]).any() and not (C0[:i+1]!=C1[:i+1]).any()
            hit=(H0[i]!=H1[i]).any(1)
            e=((A[i].astype(float)-B[i])**2).sum(1)
            boundary.append(dict(pair=idx,reads=int((H0[i]!=H1[i]).sum()),
                largest_in_receivers=int(hit[e.argmax()]),receiver_share=e[hit].sum()/e.sum()))
            if i>=420:
                g1=generator(B,X,w,{i})
                tests.append(dict(pair=idx,tick=i+1,refreshes=g0[i][1],
                     **test_one(i,A,B,H0,H1,C0,C1,w,g0[i][0],g1[i][0],fixture)))
    for name,x in [('readout',answers),('replay',tests),('input_checks',checks),('receivers',boundary)]:
        pd.DataFrame(x).to_csv(OUT/(name+'.csv'),index=False)
    np.savez_compressed(OUT/'replay_inputs.npz',**{k:np.stack(v) for k,v in
        zip(('A','B','A_with_B_index','B_with_A_index','observed_A','observed_B','replay_A','replay_B','swapped_A','swapped_B'),zip(*fixture))})
    print('Endpoint, replay, schedule-check and receiver rows:',len(answers),len(tests),len(checks),len(boundary))

if __name__=='__main__':main()
