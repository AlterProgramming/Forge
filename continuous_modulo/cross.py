"""Compare per-problem and end-to-end gradients on the very same supervised pass."""
from onebatch import (Engine,TRAIN,KEYS,G,OUT,SEED,load,encode,pack,unpack,ptr,metrics,
                      validate,evaluate,save_checkpoint,BITS,BUDGET)
import ctypes as ct
import csv
import numpy as np

L=105
COUNT=1024
def forward(e,m,live,clock,x,n,target):
    tape=np.empty(e.lib.sizes(2)*n,np.uint8)
    z=np.empty(10,e.dtype);p=np.empty(n,np.int16)
    e.lib.run(ptr(m),ptr(live),ct.c_longlong(clock),ptr(x),n,ptr(p),ptr(z),ptr(tape),None)
    v=np.where((target&BITS)>0,1.,-1.)
    dz=(-v*.1*np.exp(-np.logaddexp(0.,v*z))).astype(e.dtype)
    return tape,dz,np.logaddexp(0.,-v*z).mean(),p[-1]
def reverse(e,m,clock,x,n,tape,dz,carry):
    e.lib.linked.restype=None
    g=np.zeros_like(m)
    assert 0<n<=105 and carry.size==840 and tape.size==n*e.lib.sizes(2)
    assert m.dtype==carry.dtype==x.dtype==dz.dtype==e.dtype
    e.lib.linked(ptr(m),ptr(g),ct.c_longlong(clock),ptr(x),n,ptr(tape),ptr(dz),ptr(carry))
    assert np.isfinite(g).all() and np.isfinite(carry).all()
    return g
def checks(model,m,st,clock):
    # Only block 2 contributes a loss. Perturbing weights in block 1 alone
    # must still reproduce the directional derivative reaching that block.
    e=Engine(True)
    m=m.astype(float); st=st.astype(float)
    x=encode(341,16).astype(float);y=encode(115,9).astype(float)
    rng=np.random.default_rng(7714)
    errors=[]
    for length in [13,105]:
        def loss(w,with_grad=False):
            state=st.copy()
            a=forward(e,w,state,clock,x,length,5)[0]
            b,dz,val,_=forward(e,m,state,clock+length,y,length,7)
            if not with_grad:return val
            carry=np.zeros(840)
            reverse(e,m,clock+length,y,length,b,dz,carry)
            assert np.linalg.norm(carry)>0
            return reverse(e,w,clock,x,length,a,np.zeros(10),carry)
        grad=loss(m,True)
        for group in (TRAIN[:6],G):
            direction=np.zeros_like(m)
            for k,p in unpack(direction,model,KEYS).items():
                if k in group:p[:]=rng.normal(size=p.shape)
            direction/=np.linalg.norm(direction)
            analytic=direction@grad
            assert abs(analytic)>1e-12
            estimates=[]
            for eps in (1e-5,1e-6,1e-7,1e-8):
                estimates.append((loss(m+eps*direction)-loss(m-eps*direction))/(2*eps))
            err=np.min(abs(np.asarray(estimates)-analytic))/abs(analytic)
            print('Across boundary',length,group[0],analytic,estimates,'relative error',err)
            errors.append(err)
    assert max(errors)<.003
    return max(errors)

def sgd(m,g):
    norm=np.linalg.norm(g)
    scale=min(1.,5/max(norm,1e-15))
    updated=(m-.001*scale*g).astype('f')
    assert np.isfinite(updated).all() and (updated!=m).any()
    return updated,scale
def train():
    model,snap,pool=load()
    m,live=pack(model,snap)
    epoch=int(snap['clock'])
    err=checks(model,m,live,epoch)
    rng=np.random.default_rng(SEED)
    order=rng.permutation(COUNT);test=rng.permutation(COUNT)
    e=Engine()
    xs=[encode(*pool[j]) for j in order]
    tapes=[];deltas=[];record=[]
    for i,j in enumerate(order):
        n,d=pool[j]
        tape,dl,loss,last=forward(e,m,live,epoch+i*L,xs[i],L,n%d)
        tapes.append(tape);deltas.append(dl);record.append([j,loss,last])
    assert np.isfinite(live).all() and np.array_equal(m,pack(model,snap)[0])
    print('Forward finished',len(tapes)*L,'ticks, bytes',sum(v.nbytes for v in tapes),flush=True)
    truncated=np.zeros_like(m,dtype=float)
    full=np.zeros_like(truncated)
    carry=np.zeros(840,dtype='f')
    diag=np.zeros((COUNT,5))
    # A second adjoint isolates propagation of the very last loss. Its magnitude
    # is recorded in log space to separate tiny from exactly zero derivatives.
    probe=np.zeros_like(carry)
    probe_scale=0.
    isolated=np.zeros_like(carry)
    sample=np.zeros((64,16))
    scale=0.
    for i in reversed(range(COUNT)):
        tape=tapes.pop()
        args=(e,m,epoch+i*L,xs[i],L,tape)
        # Original truncated gradient, recomputed from the identical tape.
        local=np.zeros_like(m)
        e.lib.gradient(ptr(m),ptr(local),ct.c_longlong(epoch+i*L),ptr(xs[i]),L,ptr(tape),ptr(deltas[i]))
        entire=reverse(*args,deltas[i],carry)
        if i==COUNT-1:assert np.linalg.norm(local-entire)<1e-5*max(1.,np.linalg.norm(local))
        truncated+=local
        full+=entire
        reverse(*args,deltas[i] if i==COUNT-1 else np.zeros(10,dtype='f'),probe)
        magnitude=np.linalg.norm(probe.astype(float))
        if magnitude>0:
            probe/=magnitude
            probe_scale+=np.log10(magnitude)
        else:probe_scale=-np.inf
        # Independently seed the last loss of each consecutive 16-problem group.
        lag=15-i%16
        if lag==0:
            isolated.fill(0)
            scale=0.
        reverse(*args,deltas[i] if not lag else np.zeros(10,dtype='f'),isolated)
        mag=np.linalg.norm(isolated.astype(float))
        if mag:
            scale+=np.log10(mag)
            isolated/=mag
        else:scale=-np.inf
        sample[i//16,lag]=scale
        diag[i]=[np.linalg.norm(v.astype(float)) for v in (local,entire,entire-local,carry)]+[probe_scale]
        if i%128==0:print('Backward',i,diag[i],flush=True)
    truncated/=COUNT;full/=COUNT
    assert np.isfinite(full).all() and not full[49096:].any()
    assert np.array_equal(full[48846:49096],truncated[48846:49096])
    short,c0=sgd(m,truncated)
    linked,c1=sgd(m,full)
    assert (linked!=short).any()
    print('Gradient norms',np.linalg.norm(truncated),np.linalg.norm(full),'clip',c0,c1,flush=True)
    np.savez_compressed(OUT/'pair.npz',base=m,short=short,trained=linked,live=live,clock=epoch+COUNT*L,
         order=order,test=test,pool=pool,grad=full,localgrad=truncated,diagnostics=diag,
         sample=sample,err=err,record=record,clips=[c0,c1])
    batch=dict(np.load(OUT/'pair.npz'))
    save_checkpoint(batch)
    return batch

def report(b,ys):
    t=b['pool'][:,0]%b['pool'][:,1]
    names=['105-tick gradient','Full gradient']
    ms=[metrics(y,t) for y in ys]
    lfn=np.linalg.norm
    a,f=b['localgrad'],b['grad']
    dg=lfn(a-f)/lfn(a)
    cosine=(a@f)/(lfn(a)*lfn(f))
    diag=b['diagnostics']
    ranks=np.argsort(b['order'])
    with (OUT/'problems.csv').open('w',newline='') as file:
        wr=csv.writer(file)
        wr.writerow(['arm','id','n','divisor','answer','position','replay_position',*ms[0]])
        for name,m in zip(names,ms):
            for i in range(COUNT):wr.writerow([name,i,*b['pool'][i],t[i],ranks[i]+1,np.argsort(b['test'])[i]+1,*[v[i] for v in m.values()]])
    assert int(b['clock'])==751537605
    assert all(y.shape==(COUNT,BUDGET) for y in ys)
    L=['# Backpropagation across 1,024 consecutive problems','',
       'One supervised forward pass from the 100M endpoint. Same pre-update states, training order, targets, clock and activations for both calculations. Each loss is binary cross-entropy on the ten output bits after 105 ticks. The short gradient stops at every problem boundary. The full gradient runs through all 107,520 ticks, including the history buffer, decaying reference and generator. Route choices and rounded delay indices are discrete and locally constant. Each alternative takes just one SGD step on the mean loss with rate 0.001 and a global norm cap of 5.',
       '',f"Before updating, {sum(b['record'][:,2]==t[b['order']])}/1,024 final predictions were correct. Both replays start from clock 751,537,605 and the same live state. Every input stays for 10,000 ticks. All 20,480,000 replay predictions are saved. No answer or success flag enters the evaluation. The training activation tape was 1,572,802,560 bytes.",
       '', '## Did later losses affect earlier computation?', '',
       f"Maximum relative discrepancy in the two-block directional checks {float(b['err']):.3g}. Only the second loss was scored and only the first block’s weights were perturbed. The aggregate gradients differed by {dg:.2%} of the short gradient norm. Cosine similarity {cosine:.5f}. Maximum norm of the full incoming state gradient {diag[:,3].max():.4g}. The individual losses were summed in the backward pass before averaging their parameter gradients.",
       '',f"Final loss alone, log10 gradient norm at the initial training state {diag[0,4]:.2f}. This is a scaling estimate. Isolated diagnostic derivatives were normalized between blocks with their magnitude accumulated separately. The training gradient itself was propagated without intermediate normalization. Tiny components can vanish in finite precision."]
    def table(s):L.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
    def row(*args):L.append('| '+' | '.join(map(str,args))+' |')
    table('Gradient | Norm before clipping | Clip multiplier | Weight change norm')
    for name,grad,clip,key in zip(names,[a,f],b['clips'],['short','trained']):
        row(name,f'{lfn(grad):.6f}',clip,f"{lfn(b[key]-b['base']):.7f}")
    L.extend(['','For 64 separately scored losses, one every 16 problems, measure sensitivity to the incoming state of the scored problem and earlier problems. Ratios divide by the sensitivity at the start of the scored problem. A ratio below 1 means weaker sensitivity.'])
    sample=b['sample']
    valid=np.isfinite(sample[:,0])
    rel=10**(sample[valid]-sample[valid,:1])
    table('Extra problems back | Extra ticks | Median ratio | 10th percentile | 90th percentile | Valid')
    for j in [0,1,2,3,4,7,10,15]:
        v=rel[:,j]
        row(j,j*105,*[f'{val:.4g}' for val in np.percentile(v,[50,10,90])],len(v))
    L.extend(['','## Reach and retention','', 'Hits by a budget include transient correct outputs. Exact counts require the answer at that tick. Held requires correctness on all 105 ticks ending at the budget.'])
    table('Budget | Short hit by | Full hit by | Short exact | Full exact | Short held | Full held')
    for k in [105,500,1000,2500,5000,10000]:
        row(k,*[sum((m['first']>0)&(m['first']<=k)) for m in ms],*[sum(y[:,k-1]==t) for y in ys],
            *[sum((y[:,k-105:k]==t[:,None]).all(1)) for y in ys])
    table('Gradient | First correct after 105 | Of these, exact at end | Of these, held last 105 | Ever lost | Returned | Held 105 anywhere | Held last 1,000 | Fraction correct ticks | Bit 64 active ticks')
    for name,y,m in zip(names,ys,ms):
        late=m['first']>105
        row(name,sum(late),sum(m['end']&late),sum((m['tail']>=105)&late),sum(m['lost']),sum(m['episodes']>1),sum(m['longest']>=105),
            sum(m['tail']>=1000),f"{m['good'].mean()/BUDGET:.4%}",np.count_nonzero(y&64))
    table('Criterion | Both | Short only | Full only | Neither')
    for label,fn in [('Any',lambda m:m['first']>0),('Exact at 105',lambda m:m['early']),('Exact at 10,000',lambda m:m['end']),('Held final 105',lambda m:m['tail']>=105),('Held final 1,000',lambda m:m['tail']>=1000)]:
        u,v=map(fn,ms)
        row(label,sum(u&v),sum(u&~v),sum(v&~u),sum(~u&~v))
    table('Training positions | Gradient | Hit | Median first tick among hits | Exact at end | Held last 105')
    for j in range(4):
        sel=(ranks//256)==j
        for name,m in zip(names,ms):
            v=m['first'][sel]
            row(f'{j*256+1}–{(j+1)*256}',name,sum(v>0),np.median(v[v>0]),sum(m['end'][sel]),sum(m['tail'][sel]>=105))
    L.extend(['','One order on a previously trained checkpoint. This is supervised replay. It cannot distinguish learned recall from generalization. Both arms use the same native CPU kernel in this run. Replaying on other hardware may change individual trajectories.'])
    md='\n'.join(L)+'\n'
    (OUT/'summary.md').write_text(md)
    print(md,flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    validate()
    batch=train()
    with ThreadPoolExecutor(max_workers=2) as ex:
        ys=list(ex.map(lambda name:evaluate(batch,name),('short','trained')))
    report(batch,ys)
