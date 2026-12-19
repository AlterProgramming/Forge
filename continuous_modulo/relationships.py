"""Same input over time, and matched changes in arithmetic relationships."""
import io,zipfile,itertools
from pathlib import Path
import numpy as np
from source import data
from organization import read,probes
OUT=Path('results')
OUT.mkdir(exist_ok=True)
GROUPS=[(3,5),(6,10),(7,9),(11,13),(12,20),(14,18),(15,17),(21,27),(23,25),(24,40),(29,31),(33,35)]
SNAPS=(1024,476160,952320)
def design(pool):
    rng=np.random.default_rng(121953)
    used=set(map(tuple,np.vstack((pool,data()['train']))))
    def digits(n):return n//(4**np.arange(5))%4
    delta=np.array(list(itertools.product(range(-2,3),repeat=5)))
    val=delta@(4**np.arange(5))
    pairs=np.array([(i,j) for i in np.where(val>0)[0] for j in np.where((np.abs(delta)==np.abs(delta[i])).all(1)&(val>0))[0]])
    u,v=val[pairs].T
    triples=[]
    for d,e in GROUPS:
        options=pairs[(u%d==0)&(u%e!=0)&(v%e==0)&(v%d!=0)]
        total=0
        for _ in range(20000):
            a,b=delta[options[rng.integers(len(options))]]
            a=a*rng.choice([-1,1]);b=b*rng.choice([-1,1])
            lo=np.maximum(0,-np.minimum(a,b));hi=4-np.maximum(0,np.maximum(a,b))
            if np.any(lo>=hi):continue
            x=rng.integers(lo,hi)
            ns=np.array([x,x+a,x+b])@(4**np.arange(5))
            if min(ns)<max(d,e):continue
            keys=set(itertools.product(ns,(d,e)))
            if keys & used:continue
            assert len(keys)==6 and np.array_equal(abs(digits(ns[0])-digits(ns[1])),abs(digits(ns[0])-digits(ns[2])))
            assert ns[0]%d==ns[1]%d!=ns[2]%d and ns[0]%e==ns[2]%e!=ns[1]%e
            used.update(keys)
            triples.append([*ns,d,e])
            total+=1
            if total==32:break
        assert total==32,(total,d,e)
    return np.array(triples)
L=[]
def table(s):L.extend(['','| '+s+' |','|'+'---|'*(s.count('|')+1)])
def row(*args):L.append('| '+' | '.join(map(str,args))+' |')
def pct(x):return f'{np.mean(x):.2%}'
def archive(z):
    pool=read(z,'pairs.npy')
    rr=read(z,'restart.npz')['rows']
    r=rr[:930*1024].reshape(930,1024)
    r=np.take_along_axis(r,np.argsort(r['id'],axis=1),axis=1)
    assert (r['id']==np.arange(1024)).all()
    hit=r['first']>0
    exact=r['pred']==pool[:,0]%pool[:,1]
    L.extend(['# Persistence, new hits and arithmetic relationships','',
        '## Same 1,024 problems across 930 complete shuffled passes',
        '', 'A hit is at least one correct tick in 105. Gained and lost compare consecutive visits. Early-only and late-only compare the first and last 93 visits per problem. A first appearance can result from repeated opportunities.'])
    table('Criterion | Unique ever | Gained | Lost | Early only | Late only | Higher rate late | Lower rate late | Equal rate')
    for name,ok in [('Any hit',hit),('Final correct',exact)]:
        b=ok[:93].sum(0);c=ok[-93:].sum(0)
        row(name,ok.any(0).sum(),(~ok[:-1]&ok[1:]).sum(),(ok[:-1]&~ok[1:]).sum(),((b>0)&(c==0)).sum(),((b==0)&(c>0)).sum(),sum(c>b),sum(c<b),sum(c==b))
    L.extend(['','Compare observed coverage with 1,000 random reorderings of the same 930 complete passes. Reordering preserves which problems were easy and how often each was hit. It tests whether the order of discovery stands out. Descriptive reference intervals assume exchangeable pass order.'])
    table('Visits per problem | Distinct problems hit | Additional since prior row | Shuffled 2.5%, median, 97.5%')
    rng=np.random.default_rng(181925)
    cut=[1,10,93,279,465,744,837,930]
    def coverage(order):
        f=np.maximum.accumulate(hit[order],axis=0)
        return f[np.array(cut)-1].sum(1)
    obs=coverage(np.arange(930))
    null=np.array([coverage(rng.permutation(930)) for _ in range(1000)])
    for v,h,g,ref in zip(cut,obs,np.diff(np.r_[0,obs]),np.percentile(null,[2.5,50,97.5],axis=0).T):
        row(v,h,g,', '.join(f'{x:.1f}' for x in ref))
    routes=r['routes']
    L.extend(['','## Repetition does not require identical activity','',
        'Route distance is the mean across regions of total variation between the fractions of ticks spent on four routes. The hit-mask column compares all 105 correctness indicators. Neither summary observes all internal activity.'])
    table('Gap in visits | Route counts changed | Route distance | Final output changed | Hit mask changed | Any hit status changed')
    for gap in [1,10,93,465,837]:
        delta=np.abs(routes[gap:].astype(np.int16)-routes[:-gap])
        row(gap,pct(delta.any((2,3))),f'{delta.sum(-1).mean()/210:.5f}',pct(r['pred'][gap:]!=r['pred'][:-gap]),pct((r['hit_mask'][gap:]!=r['hit_mask'][:-gap]).any(2)),pct(hit[gap:]!=hit[:-gap]))
    return pool
def collect(z,pool):
    from scale import step,frame,Lifetime,start
    from run import encode,BITS
    from extend import STATE,START
    from distinction import copy_state
    rows=read(z,'restart.npz')['rows']
    net=Lifetime(start(),1)
    tr=design(pool)
    fixed=probes(pool,data()['train'])
    shape=(len(SNAPS),len(tr),2,3)
    states=np.empty(shape+(5,24),np.float32)
    routes=np.empty(shape+(24,),np.uint8)
    pred=np.empty(shape+(105,),np.int16)
    ticks=np.array([1,11,35,70,105])
    # 23 blocks give three phase-matched samples 11 blocks apart.
    held=np.empty((len(SNAPS),len(fixed),23,105),np.int16)
    total=0
    for a,idx in enumerate(SNAPS):
        snap=read(z,f'state-{idx}.npz')
        origin={k:int(snap[k]) if k=='clock' else snap[k].copy() for k in STATE}
        assert origin['clock']==START+idx*105
        while origin['clock']%11:
            row=rows[idx]
            _,y=step(net,origin,frame(*pool[row['id']],'Original'))
            assert y[-1]==row['pred'] and np.array_equal(net.route_counts,row['routes'])
            origin=net.st
            idx+=1
            total+=105
        for b,(n,d) in enumerate(fixed):
            net.st=copy_state(origin)
            _,zout=net.advance(encode(n,d),23)
            held[a,b]=((zout>0)@BITS).reshape(23,105)
            total+=23*105
        for b,values in enumerate(tr):
            for c,d in enumerate(values[3:]):
                for j,n in enumerate(values[:3]):
                    s,y=step(net,origin,frame(n,d,'Original'))
                    key=(a,b,c,j)
                    states[key]=s[ticks-1]
                    routes[key]=net.route_counts.ravel()
                    pred[key]=y
                    total+=105
        print('Finished',idx,'ticks evaluated',total,flush=True)
    np.savez_compressed(OUT/'relationships.npz',states=states,routes=routes,pred=pred,held=held,
        ticks=ticks,tests=fixed,snaps=SNAPS,triples=tr,total=total)
def score(a):
    tr=a['triples'];held=a['held']
    n,d=a['tests'].T
    ok=held==(n%d)[None,:,None,None]
    L.extend(['','## What happens if the input stays in place?',
        '',f'The 64 probes from the earlier organization assay each remain in place for 2,415 consecutive ticks, once from each of three saved states. Each branch starts at an aligned clock phase. No input changes, feedback or state resets within the branch. Blocks 1, 12 and 23 have identical starting phases for the 105- and 11-tick rhythms. Counts pool repeated measurements of the same 64 inputs.'])
    table('Block | Hit within block | Correct ticks | Exact at block end | Last ten correct | Cumulative inputs hit out of 64 per state')
    for j in range(23):
        w=ok[:,:,j]
        row(j+1,pct(w.any(-1)),pct(w),pct(w[:,:,-1]),pct(w[:,:,-10:].all(-1)),', '.join(map(str,ok[:,:,:j+1].any((2,3)).sum(1))))
    L.extend(['','## Relationship test with the raw digit distances held equal','',
        'For each triple A, B, C the absolute change in every base-four digit from A to B equals that from A to C. With the first divisor, A and B share a remainder. With the second divisor, A and C do. The dividends stay fixed. All six branches start from identical state and clock. A simpler rule always preferring B or always preferring C scores 50%.',
        '', 'We sampled 32 triples per divisor pair outside training and the archived evaluation pool. Distances use the 24 coordinate state or 24 route counts. A win means the same-remainder candidate is closer to A. Ties get half credit. The two-way comparison counts how often the preference switches in the required direction versus the opposite direction. Repeated checkpoints are not independent samples.',
        '',f'First example {tr[0].tolist()} gives A, B, C and two divisors. Across all tests {int(a["total"]):,} ticks were evaluated from three archived states, near 0.1M, 50M and 100M ticks. The lifetime was previously trained.'])
    table('Measure | Early | Middle | Late | Overall | Both directions correct | Both reversed | Tied comparisons')
    def compare(x):
        x=x.astype(float)
        dist=np.linalg.norm(x[:,:,:,1:]-x[:,:,:,0:1],axis=-1)
        diff=(dist[:,:,:,1]-dist[:,:,:,0])*np.array([1,-1])
        return np.sign(diff)
    def show(name,w):
        val=(1+w)*.5
        row(name,*[pct(u) for u in val],pct(val),pct((w>0).all(-1)),pct((w<0).all(-1)),pct(w==0))
    route=compare(a['routes'])
    show('Routes',route)
    for j,t in enumerate(a['ticks']):
        state=compare(a['states'][...,j,:])
        show(f'State at {t}',state)
    pred=a['pred'][...,-1]
    show('Final output equality',compare((pred==pred[:,:,:,0:1])[...,None]))
    L.extend(['','A positive result can still reflect nonlinear interactions of digits and divisor. The test does not prove the system runs a general algorithm. The external measurements never feed into it.'])
    table('Divisors | Route win rate | Final state win rate | Correct swaps, state | Reverse swaps, state | Final exact')
    for d,e in GROUPS:
        sel=tr[:,3]==d
        same=state[:,sel]
        truth=tr[sel,None,:3]%tr[sel,3:,None]
        row(f'{d} and {e}',pct((1+route[:,sel])*.5),pct((1+same)*.5),pct((same>0).all(-1)),pct((same<0).all(-1)),pct(pred[:,sel]==truth))
    md='\n'.join(L)+'\n'
    print(md,flush=True)
    (OUT/'summary.md').write_text(md)
if __name__=='__main__':
    z=zipfile.ZipFile('trace.zip')
    pool=archive(z)
    collect(z,pool)
    score(np.load(OUT/'relationships.npz'))
