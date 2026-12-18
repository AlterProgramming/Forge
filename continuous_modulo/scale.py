"""One continuing six-region system with matched views and switch probes.

No arithmetic target, format label, or answer feedback is read by the recurrent kernel.
Array axes in traces.npz: case, view, probe, tick, [regional state coordinate].
Probe order: new throughout, old throughout, then each switch in SWITCHES.
"""
from pathlib import Path
import time
import numpy as np
from radix import start, START
from run import BITS, Lifetime, data, encode
from extend import STATE
from distinction import copy_state

SEED=2026121805
DIVISORS=(3,4,5,6,7,8,10,12,16,17,24,31,60,72,97,120)
SWITCHES=(3,11,35,70)
VIEWS={'Original':None,'Half-4':(4,)*6,'Scalar':(0,)*6,
       'Mixed':(0,3,4,5,7,10),'Without-4':(0,3,11,5,7,10)}
MAIN=list(VIEWS).index('Mixed')
OUT=Path('results')

def book(base):
    # Separate encodings for each operand, never using the other number.
    v=np.arange(1024,dtype=np.int64)
    if base==0:
        z=np.zeros((1024,5),np.float32)
        z[:,0]=v/1023-.5
        decoded=np.rint((z[:,0]+.5)*1023)
    else:
        # Four low digits and one high quotient. This avoids ternary wrap at 243.
        # Use the normal fifth digit scale when it already covers 0..1023.
        maxhigh=max(base-1,1023//base**4)
        digits=(v[:,None]//(base**np.arange(5)))%base
        digits[:,4]=v//base**4
        scale=np.array([base-1]*4+[maxhigh])
        z=(digits/scale-.5).astype(np.float32)
        decoded=np.rint((z+.5)*scale)@(base**np.arange(5))
    assert np.array_equal(decoded,v) and len(np.unique(z,axis=0))==1024
    assert abs(z).max()<=.5
    return z

BOOK={b:book(b) for b in (0,3,4,5,7,10,11)}

def frame(n,d,view):
    if not (0<=n<=1023 and 1<=d<=1023):
        raise ValueError('Operand out of range')
    spec=VIEWS[view]
    if spec is None: return encode(n,d),None
    x=np.array([np.concatenate([BOOK[b][n],BOOK[b][d]]) for b in spec],np.float32)
    # A shared generator sees the mean. Each region receives its own row.
    return (x[0].copy() if len(set(spec))==1 else x.mean(0)),x

def schedule():
    rng=np.random.default_rng(SEED)
    used=set(map(tuple,data()['train']))
    tests=[];cal=[]
    for d in DIVISORS:
        # No query pair or comparator is repeated, or present in calibration/training.
        for kind in rng.permutation(np.repeat(np.arange(4),8)):
            for trial in range(5000):
                delta=[d,1,4,int(rng.integers(2,96))][kind]
                if kind==3 and (delta%d==0 or delta==4):continue
                n=int(rng.integers(d,1024-delta))
                a=(n,d);b=(n+delta,d)
                if a in used or b in used:continue
                used.update([a,b])
                tests.append((n,d,delta,kind))
                break
            else: raise RuntimeError('pair selection failed')
        options=[n for n in range(d,1024) if (n,d) not in used]
        for n in rng.choice(options,64,replace=False):
            cal.append((int(n),d))
    rng.shuffle(tests);rng.shuffle(cal)
    assert len(cal)==1024 and len(tests)==512 and not used.intersection(cal)
    return np.array(cal),np.array(tests)

def features(states):
    # A separate categorical readout sees recurrent activity only.
    blocks=[states[-1],states[:11].mean(0),states[11:35].mean(0),
            states[35:70].mean(0),states[70:].mean(0)]
    return np.concatenate(blocks)

def step(net,origin,initial,target=None,at=105):
    net.st=copy_state(origin)
    x,z=initial
    x2,z2=target if target is not None else initial
    views=None if z is None else np.stack((z,z2))
    s,logits=net.advance(x,1,switch_to=x2,switch_at=at,regional=views)
    return s,(logits>0)@BITS

def train_readouts(X,cal):
    # The same closed-form ridge classifier for each view, with a fixed penalty.
    labels=np.eye(128)[cal[:,0]%cal[:,1]]
    mu=X.mean(0);sd=X.std(0)+1e-6
    bias=labels.mean(0)
    coef=[]
    for v in range(len(VIEWS)):
        z=(X[:,v]-mu[v])/sd[v]
        coef.append(np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(labels-bias)))
    return dict(mu=mu,sd=sd,bias=bias,coef=np.stack(coef))

def decode(f,params,v):
    z=(f-params['mu'][v])/params['sd'][v]
    return np.argmax(z@params['coef'][v]+params['bias'],axis=-1)

def main():
    from scale_report import report
    OUT.mkdir(exist_ok=True)
    cal,tests=schedule()
    q=start()
    net=Lifetime(q,1)
    tic=time.monotonic()
    X=np.empty((len(cal),len(VIEWS),120),float)
    for j,(n,d) in enumerate(cal):
        origin=net.st
        for v,name in enumerate(VIEWS):
            s,_=step(net,origin,frame(n,d,name))
            X[j,v]=features(s)
            if v==MAIN: keep=net.st
        net.st=keep
        if (j+1)%256==0:print('calibration',j+1,net.st['clock'],flush=True)
    params=train_readouts(X,cal)
    np.savez_compressed(OUT/'readouts.npz',**params,cal=cal,X=X,views=list(VIEWS))
    shape=(len(tests),len(VIEWS),len(SWITCHES)+2,105)
    pred=np.empty(shape,np.int16)
    # Distances are computed in float32 before storing compact state traces.
    states=np.empty((*shape,24),np.float16)
    distances=np.empty((len(tests),len(VIEWS),len(SWITCHES),105,2),np.float32)
    end=np.empty(shape[:3],np.int16)
    cross=np.empty_like(end)
    clocks=[]
    for j,(n,d,delta,kind) in enumerate(tests):
        origin=net.st
        clocks.append(origin['clock'])
        for v,name in enumerate(VIEWS):
            new=frame(n,d,name);old=frame(n+delta,d,name)
            seq=[]
            for k,at in enumerate((105,105,*SWITCHES)):
                s,y=step(net,origin,new if k==0 else old,new if k>1 else None,at)
                if v==MAIN and k==0: keep=net.st
                if k>1:
                    assert np.array_equal(s[:at],seq[1][:at])
                    distances[j,v,k-2]=np.stack([np.linalg.norm(s-ref,axis=1) for ref in seq[:2]],axis=-1)
                seq.append(s)
                pred[j,v,k]=y
                assert np.max(abs(s))<65000
                states[j,v,k]=s
                feat=features(s)
                end[j,v,k]=decode(feat,params,v)
                cross[j,v,k]=decode(feat,params,MAIN)
        net.st=keep
        if (j+1)%64==0:print('matched groups',j+1,'clock',net.st['clock'],flush=True)
    ticks=(len(cal)+len(tests)*shape[2])*105*len(VIEWS)
    assert net.st['clock']==START+(len(cal)+len(tests))*105
    assert np.isfinite(distances).all() and np.isfinite(states).all()
    np.savez_compressed(OUT/'continuation.npz',**{k:net.st[k] for k in STATE})
    np.savez_compressed(OUT/'traces.npz',views=list(VIEWS),tests=tests,clocks=clocks,pred=pred,
        categorical=end,transfer=cross,dist=distances,switches=SWITCHES,states=states,
        ticks=ticks,seconds=time.monotonic()-tic)
    report(OUT)

if __name__=='__main__':main()

