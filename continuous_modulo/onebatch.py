"""One averaged gradient update, followed by two uninterrupted 10,000-tick evaluations."""
import ctypes as ct,hashlib,io,time,zipfile
from pathlib import Path
import numpy as np
from source import checkpoint,data
OUT=Path("results");OUT.mkdir(exist_ok=True)
G=['generator.'+block+'.'+name for block in ('core.0','core.2','x') for name in ('weight','bias')]
TRAIN=['W','b','V','c','R','rb']+G+['head.weight','head.bias']
KEYS=TRAIN+['A','ab','gates']
STATE=['hist','h','age','avg','last','net']
BITS=1<<np.arange(10)
BUDGET=10000
SEED=2026121901
def encode(n,d):
    return np.array([((int(v)>>(2*i))&3)*2/3-1 for v in (n,d) for i in range(5)],np.float32)
def load():
    q=checkpoint('parent.zip',16608408013)
    with zipfile.ZipFile('trace.zip') as z:
        raw=z.read('state-952381.npz')
        pool=np.load(io.BytesIO(z.read('pairs.npy')))
    assert hashlib.sha256(raw).hexdigest()=='439f5db099fb9e91d9b8336514e51c2bf5408c026dbbc6ea4fe17d91653211a7'
    snap=dict(np.load(io.BytesIO(raw)))
    assert snap['clock']==751430085 and (snap['cooldown']<snap['clock']).all()
    assert np.array_equal(snap['s'],snap['hist'][:,-1])
    assert len(set(map(tuple,pool)))==1024 and not set(map(tuple,pool))&set(map(tuple,data()['train']))
    return q['model'],snap,pool
def pack(model,st):
    return (np.concatenate([(model[k].T if k in G else model[k]).ravel() for k in KEYS]),
            np.concatenate([st[k].ravel() for k in STATE]))
def unpack(a,source,keys):
    i=0;out={}
    for k in keys:
        b=source[k]
        out[k]=a[i:i+b.size].reshape(b.T.shape).T if k in G else a[i:i+b.size].reshape(b.shape)
        i+=b.size
    assert i==len(a)
    return out
def ptr(a):
    if a is None:return None
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
class Engine:
    def __init__(self,check=False):
        self.lib=ct.CDLL(str(Path('check.so' if check else 'fast.so').resolve()))
        self.dtype=np.float64 if check else np.float32
        self.lib.run.restype=self.lib.gradient.restype=None
        self.tape=np.empty(105*self.lib.sizes(2),np.uint8)
    def run(self,m,st,clock,x,N,target=None,trace=None):
        assert st.nbytes==self.lib.sizes(1) and m.nbytes==self.lib.sizes(0)
        assert st.dtype==m.dtype==self.dtype and (trace is None or (trace.shape==(N,24) and trace.dtype==self.dtype))
        x=x.astype(self.dtype,copy=False)
        y=np.empty(N,np.int16);z=np.empty(10,self.dtype)
        tape=self.tape if target is not None else None
        assert N>0 and (tape is None or N<=105)
        self.lib.run(ptr(m),ptr(st),ct.c_longlong(clock),ptr(x),N,ptr(y),ptr(z),ptr(tape),ptr(trace))
        assert np.isfinite(st).all() and np.isfinite(z).all()
        if target is None:return y,z
        v=np.where((target&BITS)>0,1.,-1.)
        loss=np.logaddexp(0.,-v*z).mean()
        dl=(-v*.1*np.exp(-np.logaddexp(0.,v*z))).astype(self.dtype)
        grad=np.zeros_like(m)
        self.lib.gradient(ptr(m),ptr(grad),ct.c_longlong(clock),ptr(x),N,ptr(tape),ptr(dl))
        assert np.isfinite(grad).all()
        return y,z,loss,grad
def check(m,st,clock,model):
    eng=Engine(True)
    m=m.astype(float);st=st.astype(float)
    rng=np.random.default_rng(9881)
    x=encode(341,16)
    errors=[]
    for length in (7,105):
        def f(w):return eng.run(w,st.copy(),clock,x,length,5)
        _,_,loss,g=f(m)
        for group in (TRAIN[:6],G,TRAIN[-2:]):
            direction=np.zeros_like(m)
            for k,v in unpack(direction,model,KEYS).items():
                if k in group:v[:]=rng.standard_normal(v.shape)
            direction/=np.linalg.norm(direction)
            expect=g@direction
            estimates=[]
            for step in [1e-6,1e-7,1e-8]:
                estimates.append((f(m+step*direction)[2]-f(m-step*direction)[2])/(2*step))
            err=min(abs(np.array(estimates)-expect))/(abs(expect)+1e-6)
            print('gradient check',length,group[0],expect,estimates,'relative',err)
            errors.append(err)
    assert max(errors)<.003
    return max(errors)
def train():
    model,snap,pool=load()
    m,st=pack(model,snap)
    clock=int(snap['clock'])
    err=check(m,st,clock,model)
    e=Engine();print('tape bytes',e.tape.nbytes,'untruncated',1024*e.tape.nbytes,flush=True)
    rng=np.random.default_rng(SEED)
    order=rng.permutation(1024);test=rng.permutation(1024)
    acc=np.zeros(m.shape,np.float64)
    record=[];start=time.monotonic()
    for i,j in enumerate(order):
        n,d=pool[j]
        y,z,loss,g=e.run(m,st,clock,encode(n,d),105,n%d)
        clock+=105
        acc+=g
        record.append((j,loss,y[-1],np.linalg.norm(g.astype(float))))
        if i%256==255:print('supervised',i+1,clock,time.monotonic()-start,flush=True)
    assert clock==int(snap['clock'])+107520 and np.array_equal(m,pack(model,snap)[0])
    record=np.array(record)
    avg=acc/len(order)
    assert not avg[49096:].any()
    norm=np.linalg.norm(avg)
    factor=min(1.,5/max(norm,1e-12))
    # Single plain SGD step. One global clip on the mean, no per-example clipping.
    trained=(m-.001*factor*avg).astype(np.float32)
    assert np.isfinite(trained).all() and (trained!=m).any()
    print('grad',norm,'mean individual norm',record[:,3].mean(),'max',record[:,3].max(),
          'update norm',np.linalg.norm(trained-m),'weights changed',sum(trained!=m),flush=True)
    np.savez_compressed(OUT/'batch.npz',base=m,trained=trained,grad=avg,live=st,clock=clock,
        order=order,test=test,pool=pool,record=record,tape=e.tape.nbytes,err=err,clip=factor)
    save_checkpoint(np.load(OUT/'batch.npz'))

def save_checkpoint(batch):
    # Also reconstructs the checkpoint from the first run's packed batch.npz.
    model,snap,pool=load()
    assert np.array_equal(pack(model,snap)[0],batch['base']) and np.array_equal(pool,batch['pool'])
    trained,st,clock=batch['trained'],batch['live'],int(batch['clock'])
    model.update(unpack(trained,model,KEYS))
    snap.update(unpack(st,snap,STATE));snap['s']=snap['hist'][:,-1].copy();snap['clock']=clock
    snap.pop('done',None)
    np.savez_compressed(OUT/'after_update.npz',**model,**snap)
def validate():
    from radix import start
    from run import Lifetime
    model,snap,pool=load()
    m,st=pack(model,snap)
    engine=Engine()
    x=encode(341,16)
    trace=np.empty((105,24),np.float32)
    y,z=engine.run(m,st,int(snap['clock']),x,105,trace=trace)
    states,v=Lifetime(start(),1).advance(x,1)
    agree=(y==((v>0)@BITS)).sum()
    error=abs(trace-states).max()
    print('Reference match on 341 mod 16',agree,'/105, max state discrepancy',error,flush=True)
    assert agree==105 and error<.001

def evaluate(b,name):
    eng=Engine()
    m=b[name]
    origin=b['live'].copy();clock=int(b['clock'])
    start=time.monotonic()
    y=np.empty((1024,BUDGET),np.int16)
    for i,j in enumerate(b['test']):
        n,d=b['pool'][j]
        # No target or first-hit signal enters the computation.
        y[j],_=eng.run(m,origin,clock,encode(n,d),BUDGET)
        clock+=BUDGET
        if i%128==127:print(name,i+1,clock,round(time.monotonic()-start,2),flush=True)
    assert clock==int(b['clock'])+1024*BUDGET
    _,snap,_=load()
    snap.update(unpack(origin,snap,STATE));snap['s']=snap['hist'][:,-1].copy();snap['clock']=clock
    snap.pop('done',None)
    np.savez_compressed(OUT/(name+'.npz'),pred=y,**snap)
    return y

def metrics(y,t):
    ok=y==t[:,None]
    q=ok.any(1)
    first=np.where(q,ok.argmax(1)+1,0)
    starts=np.c_[ok[:,0],ok[:,1:]&~ok[:,:-1]]
    episodes=starts.sum(1)
    longest=[];stable=[]
    for v in ok:
        edge=np.flatnonzero(np.diff(np.r_[False,v,False])).reshape(-1,2)
        lens=edge[:,1]-edge[:,0]
        longest.append(lens.max(initial=0))
        stable.append(edge[lens>=105,0][0]+1 if (lens>=105).any() else 0)
    tail=np.logical_and.accumulate(ok[:,::-1],axis=1).sum(1)
    gone=(ok[:,:-1]&~ok[:,1:]).any(1)
    return dict(first=first,episodes=episodes,longest=np.array(longest),first105=np.array(stable),
                tail=tail,lost=gone,good=ok.sum(1),end=ok[:,-1],early=ok[:,104])
def report(b,base,trained):
    import csv
    n,d=b['pool'].T
    t=n%d
    names=['Original','One update']
    ys=[base,trained]
    ms=[metrics(y,t) for y in ys]
    rank=np.argsort(b['order'])
    assert np.array_equal(np.sort(b['order']),np.arange(1024)) and np.array_equal(np.sort(b['test']),np.arange(1024))
    with open(OUT/'problems.csv','w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['arm','id','n','divisor','answer','training_position','test_position',*ms[0]])
        for name,m in zip(names,ms):
            for i in range(1024):w.writerow([name,i,n[i],d[i],t[i],rank[i]+1,np.argsort(b['test'])[i]+1,*[v[i] for v in m.values()]])
    delta=b['trained']-b['base'];norm=np.linalg.norm(b['grad'])
    L=['# One supervised batch and uninterrupted replay','',
       'The 1,024 distinct evaluation pairs from the existing 100M stream were each presented once for 105 ticks. The loss is mean binary cross-entropy on the ten output bits at tick 105. The numerical state carries through every problem. Backpropagation stops at the start of each 105-tick window. No gradient is applied until the final problem. One SGD step uses the mean, learning rate 0.001, maximum mean gradient norm 5. The greedy router, rounded delays and rhythm schedule have no gradient update. The regional transformations, active generator layers and readout are trainable.',
       '',f"Training clock 751,430,085 to {int(b['clock']):,}. Backward storage {int(b['tape']):,} bytes at a time versus {int(b['tape'])*1024:,} bytes with the same tape for all 107,520 ticks. This excludes parameters, gradients, live state and process overhead. The active gradient includes 49,096 parameters. Largest relative error of the directional checks {float(b['err']):.2g}.",
       '',f"Mean individual gradient norm {b['record'][:,3].mean():.5g}. Norm of mean {norm:.5g}. Clip factor {float(b['clip']):.5f}. Weight change norm {np.linalg.norm(delta):.6g} across {np.count_nonzero(delta):,} values. Before updating, {sum(b['record'][:,2]==t[b['order']])}/1,024 were correct at tick 105.",
       '', '## Replay',
       '', 'Each frozen arm starts from the identical end-of-batch live state at the same clock and sees the same reshuffled order. Each problem runs 10,000 ticks regardless of correctness. There is no validation signal inside the loop. 10,240,000 evaluation ticks per arm, 20,587,520 training plus evaluation ticks. Native float32 arithmetic may diverge over long horizons from the earlier kernel. Differences between arms include all accumulated effects of the update.']
    def table(s):L.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
    def row(*args):L.append('| '+' | '.join(map(str,args))+' |')
    table('Budget | Original hit by | Updated hit by | Original exact at | Updated exact at | Updated newly hit | Updated correct in last 105')
    prev=0
    for k in [105,500,1000,2500,5000,10000]:
        row(k,*[sum((m['first']>0)&(m['first']<=k)) for m in ms],*[sum(y[:,k-1]==t) for y in ys],
            sum((ms[1]['first']>prev)&(ms[1]['first']<=k)),sum((trained[:,k-105:k]==t[:,None]).all(1)))
        prev=k
    L+=['','## Does it hold the answer?','',
        'A return requires a correct output, a miss, and a later correct output. A streak can end before the budget. Median longest streak uses problems hit at least once.']
    table('Arm | Ever | First hit after 105 | Subsequently lost | Returned | Median longest streak | Held 105 anywhere | Final 105 correct | Final 1,000 correct | Correct ticks')
    for name,m in zip(names,ms):
        h=m['first']>0
        row(name,sum(h),sum(m['first']>105),sum(m['lost']),sum(m['episodes']>1),np.median(m['longest'][h]),sum(m['longest']>=105),sum(m['tail']>=105),sum(m['tail']>=1000),f"{m['good'].mean()/BUDGET:.2%}")
    table('Criterion | Both | Original only | Updated only | Neither')
    for label,fn in [('Any',lambda m:m['first']>0),('Exact at 105',lambda m:m['early']),('Exact at 10,000',lambda m:m['end']),('Held final 105',lambda m:m['tail']>=105)]:
        u,v=map(fn,ms)
        row(label,sum(u&v),sum(u&~v),sum(v&~u),sum(~u&~v))
    table('Training positions | Arm | Ever hit | Median first tick among hits | Final correct | Final 105 correct')
    for j in range(4):
        idx=(rank//256)==j
        for name,m in zip(names,ms):
            v=m['first'][idx]
            row(f'{j*256+1}–{j*256+256}',name,sum(v>0),np.median(v[v>0]),sum(m['end'][idx]),sum(m['tail'][idx]>=105))
    L+=['','## Input groups and high bit']
    table('Group | Arm | Ever hit | Exact at 105 | Final correct | Final 105 correct | Problems ever emitting bit 64')
    for group,mask in [(s,np.arange(1024)//256==j) for j,s in enumerate(['Larger divisors','Larger dividends','Unseen divisors in original training','Seen divisor range'])]+[('Requires bit 64',t>=64)]:
        for name,m,y in zip(names,ms,ys):
            row(group,name,sum(m['first'][mask]>0),sum(m['early'][mask]),sum(m['end'][mask]),sum(m['tail'][mask]>=105),sum(((y[mask]&64)>0).any(1)))
    L+=['','These are supervised replay results from one order on one previously trained checkpoint. A hit is an external observation. It cannot establish recognition of success or generalization. Full per-tick predictions, weights, carry state and per-problem metrics are archived.']
    md='\n'.join(L)+'\n'
    print(md,flush=True)
    (OUT/'summary.md').write_text(md)
if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--restore-batch':
        with np.load(sys.argv[2]) as batch:save_checkpoint(batch)
        sys.exit(0)
    import concurrent.futures as cf
    validate()
    train()
    batch=dict(np.load(OUT/'batch.npz'))
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        base,trained=ex.map(lambda name:evaluate(batch,name),('base','trained'))
    report(batch,base,trained)
