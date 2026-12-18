"""Read-only observations and controlled forks from the 100M lifetime."""
from pathlib import Path
import io, zipfile
import numpy as np
OUT=Path('results')
OUT.mkdir(exist_ok=True)
SNAPS=[1024]+[93*1024*k for k in range(1,11)]
VIEWS=['Original','Mixed']
PHASES=[0,5]
DIVS=[5,7,8,12,16,17,24,31]
def read(z,key):
    return np.load(io.BytesIO(z.read(key)))
def probes(pool,train):
    used=set(map(tuple,np.vstack([pool,train])))
    rng=np.random.default_rng(181211)
    tests=[]
    for d in DIVS:
        # Pair each target with a distinct remainder. All inputs are new to the stream.
        for _ in range(4):
            for r in rng.choice(d,2,replace=False):
                options=[n for n in range(d,1024) if n%d==r and (n,d) not in used]
                p=(int(rng.choice(options)),d)
                tests.append(p)
                used.add(p)
    return np.array(tests)
def collect():
    from scale import step,frame,Lifetime,start,data
    from extend import STATE,START
    z=zipfile.ZipFile('trace.zip')
    pool=read(z,'pairs.npy')
    tests=probes(pool,data()['train'])
    rows=read(z,'restart.npz')['rows']
    net=Lifetime(start(),1)
    shape=(len(SNAPS),2,2,2,len(tests),2,105)
    preds=np.empty(shape,np.int16)
    states=np.empty(shape+(24,),np.float32)
    routes=np.empty(shape[:-1]+(6,4),np.uint8)
    executed=0
    def run(st,x,other=None):
        nonlocal executed
        executed+=105
        return step(net,st,x,other,11 if other is not None else 105)
    for a,idx in enumerate(SNAPS):
        snap=read(z,f'state-{idx}.npz')
        raw={k:int(snap[k]) if k=='clock' else snap[k].copy() for k in STATE}
        assert raw['clock']==START+idx*105
        assert np.array_equal(raw['s'][0],raw['hist'][0,-1])
        # Advance only by actual logged inputs, never change a clock or erase state.
        for ph,phase in enumerate(PHASES):
            st=raw
            cur=idx
            while (st['clock']+105)%11!=phase:
                row=rows[cur]
                s,y=run(st,frame(*pool[row['id']],'Original'))
                assert y[-1]==row['pred'] and np.array_equal(net.route_counts,row['routes'])
                assert np.array_equal(np.packbits(y==(pool[row['id'],0]%pool[row['id'],1]),bitorder='little'),row['hit_mask'])
                st=net.st
                cur+=1
            for v,name in enumerate(VIEWS):
                xs=[frame(n,d,name) for n,d in tests]
                for c,preceding in enumerate([(421,9),(902,23)]):
                    run(st,frame(*preceding,name))
                    origin=net.st
                    assert origin['clock']%11==phase and origin['clock']%105==0
                    for j,x in enumerate(xs):
                        for cond in range(2):
                            key=a,v,ph,c,j,cond
                            s,y=run(origin,x) if cond==0 else run(origin,xs[j^1],x)
                            preds[key]=y
                            states[key]=s
                            routes[key]=net.route_counts
        print('Matched checkpoint',idx,'evaluated ticks',executed,flush=True)
    assert np.isfinite(states).all() and (routes.sum(-1)==105).all()
    assert np.array_equal(states[...,0,:11,:],states[:,:,:,:,np.arange(len(tests))^1,1,:11,:])
    np.savez_compressed(OUT/'probes.npz',tests=tests,views=VIEWS,snaps=SNAPS,phases=PHASES,
                        pred=preds,routes=routes,states=states,ticks=executed)
def identify(train,test):
    # Nearest reference in raw coordinate space. No access to operands or answers.
    d=((test*test).sum(1)[:,None]+(train*train).sum(1)[None,:]-2*test@train.T)
    tied=d==d.min(1)[:,None]
    return (tied.diagonal()/tied.sum(1)).mean()
def archive():
    z=zipfile.ZipFile('trace.zip')
    pairs=read(z,'pairs.npy')
    rows=read(z,'restart.npz')['rows']
    assert len(rows)==952381
    truth=pairs[:,0]%pairs[:,1]
    obs=[]
    for w,b in enumerate(rows[:930*1024].reshape(10,93,1024)):
        b=np.take_along_axis(b,np.argsort(b['id'],axis=1),axis=1)
        assert (b['id']==np.arange(1024)).all()
        p=b['pred']
        r=b['routes'].reshape(93,1024,24).astype(float)
        # Average across disjoint sets of visits, cross-validate identity on individual visits.
        cross=[]
        for k in range(3):
            tr=r[np.arange(93)%3!=k].mean(0)
            for x in r[k::3]:
                # Exact squares after common scaling avoid numerical tie bias.
                cross.append(identify(np.rint(tr*62),x*62))
        between=((r.mean(0)-r.mean((0,1)))**2).sum(1).mean()
        within=((r-r.mean(0))**2).sum(2).mean()
        agree=(p[1:]==p[:-1]).mean()
        base=(p[1:]==np.roll(p[:-1],257,axis=1)).mean()
        ok=p==truth
        mask=np.unpackbits(b['hit_mask'],axis=-1,bitorder='little')[...,:105].astype(bool)
        assert np.array_equal(mask[...,-1],ok)
        hit=mask.any(2)
        obs.append([np.mean(cross),between/(between+within),agree,base,hit.mean(),ok.mean(),
                    mask[...,-10:].all(2).mean(),mask.mean(),b['first'][hit].mean(),b['mean_delay'].mean()])
    return np.array(obs)
def recovery(p,s,r,t):
    # p: phase, context, input, condition, tick
    a,b=p[...,0,:],p[...,1,:]
    x,y=s[...,0,:,:],s[...,1,:,:]
    npairs=len(t)
    ix=np.arange(npairs)^1
    assert np.array_equal(a[:,:,ix,:11],b[...,:11])
    new=np.linalg.norm(y-x,axis=-1)
    old=np.linalg.norm(y-x[:,:,ix],axis=-1)
    near=new[...,11:]<old[...,11:]
    # First post-interruption tick from which the new reference stays closer.
    sustained=np.logical_and.accumulate(near[...,::-1],axis=-1)[...,::-1]
    stable=(a[...,11:]==b[...,11:])
    # Mean time lost, counting non-recovery as the whole 94 ticks.
    lost=(~np.logical_and.accumulate(stable[...,::-1],axis=-1)[...,::-1]).sum(-1)
    # Reproducibility across contexts vs a different dividend with the same divisor.
    def across(u):
        return np.mean([identify(row[c],row[1-c]) for row in u for c in (0,1)])
    state_id=across(x[...,-1,:].astype(float))
    route_id=across(r[...,0,:,:].reshape(2,2,npairs,24).astype(float))
    repeat=(a[:,0,:,-1]==a[:,1,:,-1]).mean()
    distinct=(a[...,-1]!=a[:,:,ix,-1]).mean()
    ok=a==t[:,None]
    # Speed of settling on the eventual output, including wrong outputs.
    last_change=(~np.logical_and.accumulate((a==a[...,-1:])[...,::-1],axis=-1)[...,::-1]).sum(-1)
    return [state_id,route_id,repeat,distinct,last_change.mean()+1,
            sustained[...,3].mean(),(~sustained).sum(-1).mean(),lost.mean(),
            stable[...,-10:].all(-1).mean(),np.mean(new[...,-1]),
            ok[...,-1].mean(),ok[...,-10:].all(-1).mean(),ok.any(-1).mean(),(b[...,-1]==t).mean()]
def report():
    hist=archive()
    a=np.load(OUT/'probes.npz')
    p,s,r=a['pred'],a['states'],a['routes']
    n,d=a['tests'].T
    results=np.array([[recovery(p[k,v],s[k,v],r[k,v],n%d) for k in range(len(SNAPS))] for v in range(2)])
    np.savez(OUT/'metrics.npz',history=hist,matched=results)
    L=['# Does the continuing system become better organized?', '',
       'One frozen lifetime, measured from clock 651,430,080. All 930 complete passes are included. The last partial pass of 61 problems is excluded from the 10 equal windows. Each window covers 93 visits to every one of the same 1,024 problems in shuffled order.',
       '', '## Identification by communication alone', '',
       'For each trial, identify its problem by the closest average counts of each route taken by each region, using 62 separate visits as references. Three folds. Uniform chance is 0.098%. Specificity is between-problem variance divided by total route-count variance. Repeat compares consecutive visits to the same problem. Control pairs them with a different problem. No answer enters the identification test.']
    def table(s):L.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
    def row(*v):L.append('| '+' | '.join(map(str,v))+' |')
    def fmt(v,raw):
        return [f'{x:.3f}' if j in raw else f'{x:.2%}' for j,x in enumerate(v)]
    table('End M ticks | Route ID | Specificity | Repeat final | Control | Any correct | Final exact | Last 10 correct | Correct ticks | First hit if hit | Mean delay')
    for i,v in enumerate(hist):
        row(round(SNAPS[i+1]*105/1e6,2),*fmt(v,[8,9]))
    L+=['','## Matched interventions', '',
        f"{int(a['ticks']):,} diagnostic ticks in disposable continuations from 11 archived states. The original stream is unchanged. We aligned two phases of the 11-tick generator by continuing the logged stream and verifying its output, correct-tick mask and routing. Each state then received two different preceding problems separately. Every combination tested the same 64 previously unvisited inputs across eight divisors, with both original and mixed encodings. Mixed is an intervention on states accumulated with the original encoding.",
        '', 'State ID and route ID match each input to one of 64 references after a different preceding problem at the same phase (chance 1.56%). Repeat measures agreement across those contexts. Distinct measures whether two inputs with the same divisor and different remainders give different outputs. Settle reports the first tick of the final constant output, including errors.',
        '', 'In the disturbance branch, the first 11 ticks used the paired alternative, then 94 used the intended input. Near by +4 means closer to the uninterrupted target than to the alternative from the fourth tick after switching through the end. State wait and output wait count post-switch ticks before sustained proximity and exact output agreement, capped at 94. Last 10 agree requires recovery on all final ten ticks.']
    for name,arr in zip(VIEWS,results):
        L.extend(['',f'### {name}'])
        table('M ticks | State ID | Route ID | Repeat | Distinct | Settle | Near by +4 | State wait | Output wait | Last 10 agree | Final state gap | Final exact | Last 10 correct | Any correct | Disturbed exact')
        for tick,v in list(zip(np.array(SNAPS)*105/1e6,arr))+[('First 3',arr[:3].mean(0)),('Last 3',arr[-3:].mean(0))]:
            row(round(tick,2) if not isinstance(tick,str) else tick,*fmt(v,[4,6,7,9]))
    L+=['','These are repeated observations on one already-trained system. Recognition can arise from fixed input encoding. Reliability can include repeated errors. A change with time does not by itself isolate learning.']
    md='\n'.join(L)+'\n'
    (OUT/'summary.md').write_text(md)
    print(md)
if __name__=='__main__':
    collect()
    report()
