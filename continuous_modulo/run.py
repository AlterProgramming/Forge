"""Persistent modulo assay. Only the offline scorer and post-hoc probes see labels."""
import argparse, csv, json, pathlib, time
import numpy as np
from source import checkpoint, data
from kernel import forward

BITS=1<<np.arange(10)
GROUPS=['larger_m','larger_n','unseen_divisors','seen_pairs']
MODES=['ordinary','separate','rotated']

def encode(n,d):
    if not (0<=n<1024 and 0<d<1024):
        raise ValueError('Single frame overflow or invalid divisor')
    return np.array([((int(v)>>(2*i))&3)*2/3-1 for v in (n,d) for i in range(5)],np.float32)

def audit(ds,m):
    pairs=np.vstack([ds[k] for k in ['train']+GROUPS])
    assert len(set(encode(*p).tobytes() for p in pairs))==len(pairs)==5120
    train=ds['train']
    assert (train[:,0]%train[:,1]).max()==62
    big=ds['larger_m']
    assert np.sum(big[:,0]%big[:,1]>=64)==76
    w,b=m['head.weight'],m['head.bias']
    codes=np.arange(1024)
    signs=2*((codes[:,None]&BITS)>0)-1
    states=np.linalg.lstsq(w.astype(float),(signs-b).T,rcond=None)[0].T.astype('f')
    assert np.array_equal(((states@w.T+b)>0)@BITS,codes)
    # Format test only. A 30-bit frame requires a new protocol before model use.
    for pair in [(10**9,97),(512,97),(10**9-1,10**9),(10**9,10**9)]:
        for value in (*pair,pair[0]%pair[1]):
            words=[(value>>i)&1023 for i in (20,10,0)]
            assert (words[0]<<20)+(words[1]<<10)+words[2]==value
    try: encode(10**9,97)
    except ValueError: pass
    else: raise AssertionError('unsafe truncation')
    return dict(unique_inputs=len(pairs),constructed_codes=len(states),head_rank=int(np.linalg.matrix_rank(w)),
                largest_train_remainder=62,high_required=76,large_format_cases=4)

class Lifetime:
    def __init__(self,q,mode):
        m=q['model']
        self.mode=mode
        self.st={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in q['runtime'].items()}
        self.W,self.b=m['head.weight'],m['head.bias']
        self.args=[m[k] for k in ('W','b','V','c','R','rb','gates')]
        for k in ('core.0','core.2','x'):
            self.args.extend([m['generator.'+k+'.weight'].T.copy(),m['generator.'+k+'.bias']])
        self.args.extend([m['A'],m['ab']])
        self.inactive=np.ones((105,6),np.float32)
        assert self.st['clock']==105*q['step'] and max(self.st['cooldown'])<=self.st['clock']

    def advance(self,x,blocks,switch_to=None,capture=False,switch_at=11,regional=None):
        st=self.st
        # A boundary takes a read-only reference copy. All recurrent variables carry.
        anchor=st['s'].reshape(6,4).copy()
        seq=[]
        for _ in range(blocks):
            a=forward(x,st['s'],st['h'].reshape(48),st['hist'],st['age'],st['avg'],st['clock'],
                      st['last'].reshape(6,12),True,st['net'],*self.args,True,np.zeros(4,np.float32),
                      self.inactive,self.inactive,st['cooldown'],-1.,False,st['special_memory'],
                      st['special_mailbox'],anchor,self.mode,switch_to,switch_at,regional)
            assert not a[9][[2,3,7,8,9]].any() and a[13][10].all() and not a[13][11].any()
            assert np.array_equal(a[13][8][32].ravel(),st['s'].ravel())
            for i,k in enumerate(('s','h','hist','age','avg','last','net')):
                st[k]=a[i].copy()
            for i,k in enumerate(('cooldown','special_memory','special_mailbox'),10):
                st[k]=a[i].copy()
            if capture:
                self.probe=(a[13][0][:,0,:10].copy(),a[13][6].copy())
            self.route_counts=a[8][:,:4].copy()
            st['clock']+=105
            anchor=a[-1]
            seq.append(a[13][8][33:].reshape(105,24).copy())
        states=np.vstack(seq)
        z=states@self.W.T+self.b
        assert np.isfinite(z).all()
        return states,z

def schedule(ds,seed,smoke):
    rng=np.random.default_rng(seed)
    # Same held-out problems twice at 105 ticks, then 420 ticks on larger divisors.
    pool=[(k,int(n),int(d)) for k in GROUPS for n,d in ds[k]]
    for visit in (1,2,3):
        rows=pool if visit<3 else pool[:256]
        for i in rng.permutation(len(rows))[:2 if smoke else None]:
            yield visit,1 if visit<3 else 4,*rows[i]
    # Only AFTER evaluation. Disjoint divisors supply both labels for offline probes.
    for i in rng.choice(64*1024,8 if smoke else 1024,replace=False):
        yield 4,1,'calibration',int(i%1024),128+int(i//1024)

def probe(X,y,cal,test):
    a=X[cal].astype(float)
    mu,sd=a.mean(0),a.std(0)+1e-6
    a=(a-mu)/sd
    b=(X[test]-mu)/sd
    Y=np.column_stack([y[cal],(y[cal]&64)>0]).astype(float)
    w=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(Y-Y.mean(0)))
    r,p=(b@w+Y.mean(0)).T
    truth=y[test]
    pos=(truth&64)>0
    return dict(n=len(truth),rounded=int((np.rint(r)==truth).sum()),abs_error=float(abs(r-truth).sum()),
                tp=int((p[pos]>.5).sum()),positive=int(pos.sum()),fp=int((p[~pos]>.5).sum()))

def run(artifact,seed,path,out,smoke=False):
    ds=data()
    q=checkpoint(path,artifact)
    out.mkdir(exist_ok=True,parents=True)
    info=dict(artifact=artifact,seed=seed,start=q['runtime']['clock'],audit=audit(ds,q['model']),modes={})
    plan=list(schedule(ds,seed,smoke))
    for mode,name in enumerate(MODES):
        start=time.monotonic()
        net=Lifetime(q,mode)
        rows=[]; inputs=[]; features=[]; emissions=[]; margins=[]
        for visit,blocks,group,n,d in plan:
            x=encode(n,d)
            states,z=net.advance(x,blocks)
            # No labels or readouts influence the continuation.
            truth=n%d
            pred=(z>0)@BITS
            exact=pred==truth
            hits=np.flatnonzero(exact)
            episodes=int(exact[0])+int(np.count_nonzero(exact[1:]&~exact[:-1]))
            rows.append(dict(mode=name,visit=visit,group=group,n=n,d=d,truth=truth,ticks=len(z),
                end_clock=net.st['clock'],pred=int(pred[-1]),final=int(exact[-1]),ever=int(exact.any()),
                first=int(hits[0]+1) if hits.size else 0,episodes=episodes,correct_ticks=int(exact.sum()),
                high_ticks=int((z[:,6]>0).sum()),peak64=float(z[:,6].max()),invalid=int(pred[-1]>=d),
                error=abs(int(pred[-1])-truth)))
            inputs.append(x)
            features.append(np.concatenate([states[-1],states.mean(0),states[::21].mean(0)]))
            emissions.append(pred.astype(np.int16))
            margins.append(z[:,6].copy())
        ticks=sum(r['ticks'] for r in rows)
        assert net.st['clock']==info['start']+ticks
        tps=ticks/(time.monotonic()-start)
        y=np.array([r['truth'] for r in rows])
        cal=np.array([r['visit']==4 for r in rows])
        test=np.array([r['visit']==1 and r['group']=='larger_m' for r in rows])
        F=np.array(features)
        probes={k:probe(v,y,cal,test) for k,v in [('input',np.array(inputs)),('terminal',F[:,:24]),('trajectory',F)]}
        info['modes'][name]=dict(ticks=ticks,ticks_per_second=tps,probes=probes)
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(out/(name+'.npz'),prediction=np.concatenate(emissions),margin64=np.concatenate(margins),
                            features=F,offsets=np.cumsum([0]+[r['ticks'] for r in rows]),
                            **{'end_'+k:net.st[k] for k in ('clock','s','h','hist','age','avg','last','net','cooldown')})
        print(name,ticks,round(tps),'ticks/s including any JIT startup',flush=True)
    (out/'info.json').write_text(json.dumps(info,indent=2))
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('artifact',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('path')
    p.add_argument('out',type=pathlib.Path)
    p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))


