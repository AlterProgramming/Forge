"""One-batch gradient reactivation. Forward ticks and the baseline derivative are unchanged."""
import csv, ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from cross import checks,reverse,sgd,L,COUNT
from onebatch import (BITS,BUDGET,Engine,SEED,OUT,KEYS,pack,ptr,load,encode,metrics,
                      evaluate,validate,data,save_checkpoint)
AGE=128
MIN=5
HALF=32
ANGLE=.20
ARMS=('full','shuffled','trained')
LABELS=('Full gradient','Shuffled ages','Activity matched')
norm=np.linalg.norm
def unit(a):
    return a/np.maximum(norm(a,axis=-1,keepdims=True),1e-20)
def regions(model):
    idx=np.arange(sum(model[k].size for k in KEYS[:6]))
    return np.column_stack([p.reshape(6,-1) for p in np.split(idx,np.cumsum([model[k].size for k in KEYS[:5]]))])
def events(e,m,st,clock,x,target):
    tape=np.empty(e.lib.sizes(2)*L,np.uint8)
    z=np.empty(10,e.dtype);p=np.empty(L,np.int16);s=np.empty((L,24),e.dtype)
    e.lib.run(ptr(m),ptr(st),ct.c_longlong(clock),ptr(x),L,ptr(p),ptr(z),ptr(tape),ptr(s))
    v=np.where((target&BITS)>0,1.,-1.)
    dz=(-v*.1*np.exp(-np.logaddexp(0.,v*z))).astype(e.dtype)
    g=np.zeros_like(m)
    e.lib.gradient(ptr(m),ptr(g),ct.c_longlong(clock),ptr(x),L,ptr(tape),ptr(dz))
    # Local keys: regional activity in five consecutive 21-tick windows.
    key=s.reshape(5,21,6,4).mean(1).transpose(1,0,2).reshape(6,20)
    # Fraction of the current problem during which receiver r selected sender h.
    # Read the discrete choices already made, without changing the forward kernel.
    assert e.lib.sizes(2)==14628
    peer=np.ndarray((L,6),dtype=np.int32,buffer=tape,offset=6*2*(26+224+6+28)*4+12*4,
                    strides=(e.lib.sizes(2),4))
    assert peer.min()>=-1 and peer.max()<6
    edges=(peer[:,:,None]==np.arange(6)).mean(0)
    return tape,dz,g,key,edges
def training():
    model,snap,pool=load()
    m,live=pack(model,snap)
    epoch=int(snap['clock'])
    err=checks(model,m,live,epoch)
    rng=np.random.default_rng(SEED)
    order=rng.permutation(COUNT);test=rng.permutation(COUNT)
    e=Engine();idx=regions(model)
    xs=[encode(*pool[j]) for j in order]
    tapes=[];deltas=[];keys=[];edges=[]
    local=np.empty((COUNT,6,idx.shape[1]),np.float32)
    for i,j in enumerate(order):
        n,d=pool[j]
        tape,dl,g,key,link=events(e,m,live,epoch+i*L,xs[i],n%d)
        local[i]=g[idx]
        keys.append(key);edges.append(link);tapes.append(tape);deltas.append(dl)
    assert np.isfinite(live).all() and np.array_equal(m,pack(model,snap)[0])
    print('Completed continuous training pass',L*COUNT,flush=True)
    full=np.zeros_like(m,dtype=float)
    carry=np.zeros(840,dtype='f')
    for i in reversed(range(COUNT)):
        full+=reverse(e,m,epoch+i*L,xs[i],L,tapes.pop(),deltas[i],carry)
    full/=COUNT
    assert np.isfinite(full).all() and not full[49096:].any()
    # A new trace needs no knowledge of future problems. Trace contents are
    # local gradients available immediately at each problem boundary.
    keys=unit(np.array(keys,dtype=float));edges=np.array(edges)
    rows=np.arange(AGE,COUNT)
    r=np.arange(6)
    ages=np.arange(MIN,AGE+1)
    sim=np.zeros((len(rows),len(ages),6))
    for h,lag in enumerate(ages):
        sim[:,h]=(keys[rows]*keys[rows-lag]).sum(-1)
    best=ages[sim.argmax(1)]
    # This diagnostic control permutes age assignments offline. All selected
    # source indices still precede the target by at least MIN problems.
    rng=np.random.default_rng(SEED+17)
    shuffled=np.stack([rng.permutation(col) for col in best.T],axis=1)
    assert np.array_equal(np.sort(best,axis=0),np.sort(shuffled,axis=0))
    # Reassign the same gap multiset 199 times to check gradient agreement.
    # This does not train extra models or use evaluation labels.
    align=np.empty_like(sim,dtype='f')
    for reg in range(6):
        u=unit(np.ascontiguousarray(local[:,reg]))
        dot=u@u.T
        align[:,:,reg]=dot[rows[:,None],rows[:,None]-ages]
    def summarize(lag):
        q=align[np.arange(len(rows))[:,None],lag-MIN,r]
        return [q.mean(),abs(q).mean(),(q>0).mean(),(q>.1).mean(),(q<-.1).mean()]
    null=np.array([summarize(np.stack([rng.permutation(col) for col in best.T],axis=1))
                   for _ in range(199)])
    observed=np.array(summarize(best))
    print('alignment:',observed,'shuffled:',np.percentile(null,[2.5,97.5],axis=0))
    base,clip=sgd(m,full)
    result=dict(base=m,live=live,clock=epoch+COUNT*L,pool=pool,order=order,test=test,err=err,
                keys=keys,edges=edges,null=null,observed=observed,full=base,grad_full=full,clip=clip,ages=best,shuffled_ages=shuffled)
    for name,lag in [('shuffled',shuffled),('trained',best)]:
        # A matching region revives its own older gradient. Its selected outgoing
        # routes also signal receivers to retrieve their own gradient of that age.
        # Keep the local component at 80%, share up to 20% via the measured edges.
        boost=np.zeros_like(full)
        diag=[]
        for h,i in enumerate(rows):
            source=i-lag[h]
            assert (source<=i-MIN).all() and (source>=0).all()
            old=local[source,r]
            now=local[i]
            alignment=(unit(old)*unit(now)).sum(-1)
            decay=np.exp2(-lag[h]/HALF)
            # Recurrent activation restores part of the decayed magnitude for
            # compatible directions. Conflict suppresses a trace to zero.
            weight=decay*np.maximum(alignment,0)
            boost[idx]+=.8*weight[:,None]*old
            transmitted=0.
            for sender in r:
                if weight[sender]<=0:continue
                for receiver in np.flatnonzero(edges[i,:,sender]>0):
                    past=local[source[sender],receiver]
                    agree=max(0.,float(unit(past)@unit(now[receiver])))
                    w=.2*edges[i,receiver,sender]*weight[sender]*agree
                    boost[idx[receiver]]+=w*past
                    transmitted+=w
            diag.append([sim[h,lag[h]-MIN,r],alignment,weight,np.repeat(transmitted,6)])
        boost/=len(rows)
        # Change only the regional update direction. Identical angular departure
        # from the baseline and identical step lengths across both interventions.
        ref=full[idx].ravel()
        vec=boost[idx].ravel()
        tangent=vec-ref*((vec@ref)/(ref@ref))
        assert norm(tangent)>1e-12
        edited=full.copy()
        edited[idx]=(np.cos(ANGLE)*ref+np.sin(ANGLE)*norm(ref)*unit(tangent)).reshape(idx.shape)
        assert np.isclose(norm(edited),norm(full),rtol=1e-10)
        updated,c=sgd(m,edited)
        assert c==clip and np.array_equal(updated[idx.max()+1:],base[idx.max()+1:])
        result.update({name:updated,'grad_'+name:edited,'boost_'+name:boost,'diag_'+name:np.array(diag)})
        print(name,'mean similarity, alignment, release, transmitted',np.mean(diag,axis=(0,2)),
              'step',norm(updated-m),'shift from baseline',norm(updated-base),flush=True)
    assert len({result[name].tobytes() for name in ARMS})==3
    np.savez_compressed(OUT/'updates.npz',**result)
    save_checkpoint(result)
    return result

def holdout(b):
    # Same divisor distribution sampled from the replay pool. All new pairs.
    rng=np.random.default_rng(SEED+902)
    used=set(map(tuple,np.vstack((data()['train'],b['pool']))))
    out=[]
    for d in rng.permutation(b['pool'][:,1])[:512]:
        n=rng.choice([v for v in range(1024) if (v,d) not in used])
        out.append((n,d));used.add((n,d))
    return np.array(out)
def test(b,name,fresh):
    e=Engine()
    live=b['live'].copy()
    clock=int(b['clock'])
    unseen=[]
    for n,d in fresh:
        p,_=e.run(b[name],live,clock,encode(n,d),L)
        clock+=L
        unseen.append(p)
    preds=evaluate(b,name)
    return preds,np.stack(unseen)
def report(b,ys,novel,unseen):
    n,d=b['pool'].T;t=n%d
    target=novel[:,0]%novel[:,1]
    assert all(y.shape==(1024,10000) for y in ys)
    assert unseen.shape==(3,512,L)
    np.savez_compressed(OUT/'holdout.npz',pairs=novel,pred=unseen,arms=ARMS)
    ms=[metrics(y,t) for y in ys]
    with (OUT/'problems.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['arm','id','n','d','target','training_position','test_position',*ms[0]])
        for label,m in zip(LABELS,ms):
            for j in range(COUNT):
                w.writerow([label,j,n[j],d[j],t[j],np.argsort(b['order'])[j]+1,np.argsort(b['test'])[j]+1,*[v[j] for v in m.values()]])
    lines=['# Do old gradients help when similar activity returns?', '',
        'One common 107,520-tick forward pass from the 100M endpoint, 1,024 problems, 105 ticks each. Full backpropagation through that same recorded lifetime supplies the baseline gradient. The weights stay fixed throughout the pass. Each alternative takes one SGD step (0.001, mean gradient norm cap 5) and starts its frozen evaluation from exactly the same live state and clock.',
        '', 'Each of six regions stores its own per-problem gradient and five consecutive 21-tick means of its four state coordinates. Beginning at problem 129 it retrieves the most similar regional activity by cosine similarity from 5–128 problems ago. The trace weight is the positive part of gradient cosine similarity times exponential decay with a 32-problem half-life. Opposing directions are suppressed. 80% is local. The remaining 20% is weighted by actual remote routes, letting receivers retrieve their own compatible trace of the same age.',
        '', 'The shuffled control redistributes the same gaps across problems separately by region. Both alternatives rotate the baseline regional gradient by 0.20 radians toward their accumulated trace while preserving its norm. The shared generator and output-head update stay identical. Trace selection affects a single weight update. No trace is read during inference. This tests reuse of earlier local gradients and does not change the original derivative through time.',
        '', '## Training diagnostics']
    def table(s):lines.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
    def row(*v):lines.append('| '+' | '.join(map(str,v))+' |')
    def pct(x):return f'{np.mean(x):.3%}'
    table('Arm | Update size | Distance from baseline update | Mean state cosine | Positive gradient pairs | Mean absolute gradient cosine | Mean release weight')
    for key,label in zip(ARMS,LABELS):
        q=b.get('diag_'+key)
        stats=['—']*4 if q is None else [round(q[:,0].mean(),5),pct(q[:,1]>0),round(abs(q[:,1]).mean(),5),round(q[:,2].mean(),5)]
        row(label,f"{norm(b[key]-b['base']):.8f}",f"{norm(b[key]-b['full']):.8f}",*stats)
    lines.extend(['',f"The median retrieved age was {np.median(b['ages']):g} problems. Each method draws {b['ages'].size:,} local traces. The 199 additional age shuffles below are a diagnostic on the same training stream. They do not represent independent training runs."])
    table('Gradient association | Matched | 2.5th, median, 97.5th percentiles across shuffles')
    for j,nm in enumerate(['Mean cosine','Mean absolute cosine','Positive fraction','Cosine above 0.1','Cosine below −0.1']):
        row(nm,f"{b['observed'][j]:.5f}",', '.join(f'{v:.5f}' for v in np.percentile(b['null'][:,j],[2.5,50,97.5])))
    lines.extend(['','## Frozen replay of all 1,024 problems', '',
        'No reset or early stopping. The primary measures are fraction of ticks correct and count correct on all final 105 ticks. A hit means correct at least once. A return requires a miss after an earlier hit.'])
    table('Arm | Correct ticks | Final 105 held | Final 1,000 held | Ever hit | Final exact | Lost after hit | Returned | First hit after 105 | Late hits held final 105 | Bit 64 active ticks')
    for name,m,y in zip(LABELS,ms,ys):
        late=m['first']>105
        row(name,pct(m['good']/BUDGET),sum(m['tail']>=105),sum(m['tail']>=1000),sum(m['first']>0),sum(m['end']),sum(m['lost']),sum(m['episodes']>1),sum(late),sum(late&(m['tail']>=105)),np.count_nonzero(y&64))
    table('Budget | Full ever | Shuffled ever | Matched ever | Full exact | Shuffled exact | Matched exact')
    for k in [105,500,1000,2500,5000,10000]:
        row(k,*[sum((m['first']>0)&(m['first']<=k)) for m in ms],*[sum(y[:,k-1]==t) for y in ys])
    table('Matched compared with | Criterion | More / gained | Less / lost | Same')
    for label,m in zip(LABELS[:2],ms[:2]):
        for tag,f in [('Correct tick count',lambda u:u['good']),('Ever hit',lambda u:u['first']>0),('Exact at end',lambda u:u['end']),('Held final 105',lambda u:u['tail']>=105)]:
            a,c=f(ms[2]),f(m)
            row(label,tag,sum(a>c),sum(a<c),sum(a==c))
    lines.extend(['','## Transfer to 512 fresh inputs', '',
        'This separate continuous branch starts at the shared post-training state. Divisors are sampled from the evaluation pool. None of the new pairs occurred in that pool or the original 4,096 training pairs. Each pair receives 105 ticks.'])
    table('Arm | Hit | Exact at 105 | Last 10 all correct | Correct ticks')
    for label,y in zip(LABELS,unseen):
        ok=y==target[:,None]
        row(label,ok.any(1).sum(),ok[:,-1].sum(),ok[:,-10:].all(1).sum(),pct(ok))
    lines.extend(['',f"Total training and evaluation ticks {COUNT*L+3*(COUNT*BUDGET+len(novel)*L):,}. One seed, one order, one trace strength and one shuffled replay. Small differences can arise from sensitive trajectories. An observed hit does not imply the model recognizes correctness."])
    md='\n'.join(lines)+'\n'
    print(md,flush=True)
    (OUT/'summary.md').write_text(md)
if __name__=='__main__':
    validate()
    b=training()
    fresh=holdout(b)
    with ThreadPoolExecutor(max_workers=3) as ex:
        replay,transfer=zip(*ex.map(lambda name:test(b,name,fresh),ARMS))
    report(b,replay,fresh,np.stack(transfer))
