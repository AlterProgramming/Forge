"""Paired probes from a continuous stream. No target enters the recurrence."""
import hashlib, io, zipfile
from pathlib import Path
import numpy as np
from run import BITS, Lifetime, checkpoint, data, encode
from extend import STATE

OUT=Path('results')
SNAPS={1024:'9aa2fb1634f46da563cd266213626f2663adf7efbd84cb475f796fec4c6fecd1',
       952381:'439f5db099fb9e91d9b8336514e51c2bf5408c026dbbc6ea4fe17d91653211a7'}
# (divisor, increment, withdraw increment after tick 11)
ARMS=[(d,inc,pulse) for d in (4,24) for inc,pulse in ((0,False),(1,False),(4,False),(4,True))]+[(24,24,False)]
COMPS=[(0,2,'4 +4'),(4,6,'24 +4'),(0,1,'4 +1'),(4,5,'24 +1'),(4,8,'24 +24'),(0,3,'4 pulse'),(4,7,'24 pulse')]

def design():
    rng=np.random.default_rng(182026)
    pool=np.array([n for n in range(24,488) if n%4<3 and n//4%4<3 and n%24<20])
    picks=[]
    for r in np.unique(pool%24):
        a=pool[pool%24==r]
        if r==1:
            picks.extend([25,*rng.choice(a[a!=25],6,replace=False)])
        else:
            picks.extend(rng.choice(a,7,replace=False))
    n=rng.permutation(picks)
    assert len(np.unique(n))==105 and 25 in n
    assert set([4,24])<=set(data()['held_m'])
    for i in n:
        for d in (4,24):
            for inc,digit in [(1,0),(4,1)]:
                a=encode(i,d)
                b=encode(i+inc,d)
                assert np.array_equal(np.flatnonzero(a!=b),[digit])
                assert (i+inc)%d-i%d==inc%d
    # Only the unchanged member of one preselected divisor continues to the next case.
    return n,rng.permutation(np.arange(len(n))%2)*4

def copy_state(st):
    return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in st.items()}

def measure(q,num,n,carry):
    with zipfile.ZipFile('trace.zip') as z:
        raw=z.read(f'state-{num}.npz')
    assert hashlib.sha256(raw).hexdigest()==SNAPS[num]
    with np.load(io.BytesIO(raw)) as snap:
        st={k:(int(snap[k]) if k=='clock' else snap[k].copy()) for k in STATE}
    clock=st['clock']
    assert clock==651430080+num*105 and clock%11==10 and clock%105==0
    assert np.array_equal(st['s'].ravel(),st['hist'][0,-1])
    net=Lifetime(dict(q,runtime=st,step=clock//105),1)
    shape=(len(n),len(ARMS),105)
    states=np.empty((*shape,6,4),'f')
    logits=np.empty((*shape,10),'f')
    inputs=np.empty((*shape,10),'f')
    routes=np.empty((*shape,6),np.int8)
    for j,x in enumerate(n):
        origin=net.st
        for arm,(d,inc,pulse) in enumerate(ARMS):
            net.st=copy_state(origin)
            assert net.st['clock']==clock+105*j
            a,b=net.advance(encode(x+inc,d),1,switch_to=encode(x,d) if pulse else None,capture=True)
            states[j,arm]=a.reshape(105,6,4)
            logits[j,arm]=b
            inputs[j,arm],routes[j,arm]=net.probe
            if arm==carry[j]:
                keep=net.st
        for k in (0,4):
            assert np.array_equal(states[j,k+2,:11],states[j,k+3,:11])
        net.st=keep
    assert net.st['clock']==clock+105*len(n)
    pred=((logits>0)@BITS).astype(np.int16)
    np.savez_compressed(OUT/f'probe-{num}.npz',n=n,carry=carry,arms=np.asarray(ARMS),
        start=clock,states=states,logits=logits,inputs=inputs,routes=routes,pred=pred,
        **{'end_'+k:net.st[k] for k in STATE})
    print('Verified',clock,net.st['clock'],states.shape,flush=True)
    return states,logits,inputs,routes,pred

def pct(arr):
    return f'{np.mean(arr):.1%}'
def table(lines,header):
    lines.extend(['','| '+header+' |','|'+'---|'*(1+header.count('|'))])
def ratio(a):
    return f'{a.sum()}/{a.size}'
def summary(n,runs):
    L=['# When does changing one digit change the answer?','',
       '198,450 evaluated ticks including all diagnostic branches. Each snapshot contributes 105 matched groups of nine 105-tick probes. The ongoing path advances 11,025 ticks per snapshot. Both start at the same phase of the 105- and 11-tick cycles. Frozen weights, inherited state and delays, 10% separated update, no answer hints.',
       '', 'For 105 distinct n, adding 4 changes just the second base-four digit. It leaves the answer unchanged modulo 4 and increases it by 4 modulo 24. Adding 1 changes both answers. Adding 24 preserves the answer modulo 24. Both divisors were held out of training. Each group shares the entire pre-problem state. Only one unperturbed path continues, chosen before scoring.',
       '', '## Terminal predictions',
       '', 'Change counts any difference between the two outputs. Correct shift checks the signed difference alone. Both exact requires both answers to be correct. Pulse trials switch back to the original input at tick 12, so the desired final shift is zero.']
    table(L,'Snapshot | Divisor and change | Change | Correct shift | Both exact | Both exact at any common tick | Mean state distance')
    for label,(s,z,x,c,p) in runs.items():
        for a,b,name in COMPS:
            d,inc,pulse=ARMS[b]
            y=n%d
            w=(n+(0 if pulse else inc))%d
            both=(p[:,a]==y[:,None])&(p[:,b]==w[:,None])
            delta=p[:,b,-1]-p[:,a,-1]
            dist=np.linalg.norm((s[:,b,-1]-s[:,a,-1]).reshape(len(n),24),axis=1)
            L.append(f'| {label} | {name} | {pct(delta!=0)} | {pct(delta==w-y)} | {ratio(both[:,-1])} | {ratio(both[:,11 if pulse else 0:].any(1))} | {dist.mean():.3f} |')
    L+=['','## Paired selectivity at tick 105','']
    for label,(_,_,_,_,p) in runs.items():
        y=p[:,:,-1]
        i=y[:,2]!=y[:,0]
        j=y[:,6]!=y[:,4]
        exact=(y[:,2]==n%4)&(y[:,0]==n%4)&(y[:,6]==n%24+4)&(y[:,4]==n%24)
        L.append(f'{label} — changed only for 24 {ratio(j&~i)}, only for 4 {ratio(i&~j)}, both {ratio(i&j)}, neither {ratio(~i&~j)}. Correct shifts for both divisors {ratio(~i&(y[:,6]-y[:,4]==4))}. All four answers correct {ratio(exact)}.\n')
    L+=['## Where the difference traveled, late snapshot']
    table(L,'Divisor and change | Tick | Input gap at digit 2 | Mean state distance | Different route | Output changed | Correct signed shift')
    s,z,x,c,p=runs['Late']
    for a,b,name in [COMPS[k] for k in (0,1,5,6)]:
        for t in (1,11,12,35,70,105):
            t0=t-1
            gap=abs(x[:,a,t0,1]-x[:,b,t0,1])
            dist=np.linalg.norm((s[:,b,t0]-s[:,a,t0]).reshape(len(n),24),axis=1)
            delta=p[:,b,t0]-p[:,a,t0]
            desired=4 if a==4 and (b==6 or t<=11) else 0
            L.append(f'| {name} | {t} | {gap.mean():.3f} | {dist.mean():.3f} | {pct(c[:,a,t0]!=c[:,b,t0])} | {pct(delta!=0)} | {pct(delta==desired)} |')
    L+=['','## Regional response to sustained +4, late snapshot',
        '', 'Mean Euclidean distance between each region’s four state coordinates on the matched paths. These measure sensitivity, without isolating the causal contribution of a region.']
    table(L,'Divisor | Tick | Region 1 | Region 2 | Region 3 | Region 4 | Region 5 | Region 6')
    for a,b,name in COMPS[:2]:
        for t in (1,11,35,105):
            dist=np.linalg.norm(s[:,b,t-1]-s[:,a,t-1],axis=-1).mean(0)
            L.append(f'| {ARMS[a][0]} | {t} | '+' | '.join(f'{u:.4f}' for u in dist)+' |')
    L+=['','## Disappearance and return after withdrawal, late snapshot','',
        'Return requires the predictions to differ, agree for at least five consecutive ticks, then differ again, all after tick 11. A difference at the readout can disappear even while internal states still differ.']
    for a,b,name in COMPS[-2:]:
        diff=p[:,a,11:]!=p[:,b,11:]
        returned=np.zeros(len(n),bool)
        for t in range(1,diff.shape[1]-5):
            returned|=diff[:,:t].any(1)&~diff[:,t:t+5].any(1)&diff[:,t+5:].any(1)
        L.append(f'\n{name} — output difference returned in {ratio(returned)}. Still different at tick 105 in {ratio(diff[:,-1])}.')
    L+=['','## Worked case at the late snapshot']
    table(L,'Problem | Truth | Tick 1 | Tick 11 | Tick 35 | Tick 70 | Tick 105')
    j=np.flatnonzero(n==25)[0]
    for k in (0,2,4,6):
        d,inc,_=ARMS[k]
        L.append(f'| {25+inc} mod {d} | {(25+inc)%d} | '+' | '.join(map(str,p[j,k,[0,10,34,69,104]]))+' |')
    L+=['','The snapshots come from one lifetime. A difference between them does not by itself establish learning. Raw arrays use axes problem, branch, tick, then feature. The branch key stores divisor, increment, pulse flag. Inputs are the effective values after generator modulation and clipping.']
    return '\n'.join(L)+'\n'

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    n,carry=design()
    q=checkpoint('parent.zip',16608408013)
    runs={label:measure(q,num,n,carry) for label,num in zip(('Early','Late'),SNAPS)}
    md=summary(n,runs)
    (OUT/'summary.md').write_text(md)
    print(md)

