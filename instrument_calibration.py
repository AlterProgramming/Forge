"""Synthetic instrument calibration; known causal ground truth, no parent writes.
This is an analogous benchmark for the logic of prior probes, not their exact kernel.
"""
import json, pathlib
import numpy as np
rng=np.random.default_rng(81226)
def one(m,a):
    x=np.zeros(m);x[int(a)%m]=1.;return x
def perms(m,q):
    return np.random.default_rng(np.random.SeedSequence([m,q,81226])).permutation(m)
def A(kind,n,m,q):
    r=n%m
    if kind in ('cancellation','bypass'):r=0
    p=np.arange(m) if kind in ('plain','redundant') else perms(m,q)
    return one(m,p[r])
def B(kind,u,n,m,k,q):
    direct=(n+k)%m
    if kind=='bypass':return one(m,direct)
    if kind=='redundant' and np.linalg.norm(u)==0:return one(m,direct)
    p=np.arange(m) if kind in ('plain','redundant') else perms(m,q)
    decoded=int(np.argmax(u[p]))
    return one(m,(direct+decoded)%m if kind=='cancellation' else (decoded+k)%m)
def loss(z,y):return float(np.sum((z-y)**2))
def same(z,y):return int(np.argmax(z)==np.argmax(y))
kinds=('plain','gauge','redundant','bypass','cancellation')
rows=[]
for i in range(512):
    m=int(rng.choice([7,11,17,23]));q0,q1,q2=map(int,rng.choice(np.arange(1,15),3,replace=False))
    a,b=map(int,rng.choice(m,2,replace=False));n=q0*m+a;n2=q0*m+b;k=int(rng.integers(m))
    y=one(m,(a+k)%m);cf=one(m,(b+k)%m)
    for kind in kinds:
        def out(qa,qb):return B(kind,A(kind,n,m,qa),n,m,k,qb)
        base=out(q0,q0);assert same(base,y)
        # Same natural input, changed representation conventions, crossed factors.
        la,lb,lab,lx=map(lambda z:loss(z,y),(out(q1,q0),out(q0,q1),out(q1,q1),out(q1,q2)))
        # Fixed receiver; change source operand only, preserving quotient context.
        natural=B(kind,A(kind,n2,m,q0),n,m,k,q0)
        cut=B(kind,np.zeros(m),n,m,k,q0)
        # Transplant natural donor message from a different quotient, same label.
        native=B(kind,A(kind,q1*m+a,m,q1),n,m,k,q0)
        wrong=B(kind,A(kind,q1*m+b,m,q1),n,m,k,q0)
        delta=A(kind,q1*m+b,m,q1)-A(kind,q1*m+a,m,q1)
        add=B(kind,A(kind,n,m,q0)+delta,n,m,k,q0)
        # Compare conditional response functions on all one-hot probes. B has same
        # context for same/wrong donor remainder when donor quotient is held fixed.
        def fp(nc,qc):
            z0=B(kind,np.zeros(m),nc,m,k,qc)
            return np.concatenate([B(kind,one(m,j),nc,m,k,qc)-z0 for j in range(m)])
        f0=fp(n,q0);fg=fp(q1*m+a,q1);fw=fp(q1*m+b,q1)
        # Probe B's communication-conditioned response; B in cancellation has direct label.
        fp_score=float(np.linalg.norm(fw-f0)-np.linalg.norm(fg-f0))
        # Nonadditive output effect, even for noncompositional cancellation.
        mixed=float(np.linalg.norm(out(q1,q1)-out(q1,q0)-out(q0,q1)+base))
        rows.append(dict(kind=kind,m=m,source_cf_exact=same(natural,cf),source_cf_gain=same(natural,cf)-same(base,cf),ablation_damage=loss(cut,y),native_same_adv=loss(wrong,y)-loss(native,y),additive_shift_exact=same(add,cf),coherent_recovery=min(la,lb)-lab,coherence_adv=lx-lab,interaction=la+lb-lab,mixed=mixed,fingerprint=fp_score,base_exact=same(base,y)))
keys=[k for k in rows[0] if k not in ('kind','m')]
summary={kind:{key:float(np.mean([x[key] for x in rows if x['kind']==kind])) for key in keys} for kind in kinds}
for kind in ('plain','gauge','redundant'):
    assert summary[kind]['source_cf_gain']==1
for kind in ('bypass','cancellation'):
    assert summary[kind]['source_cf_gain']==0
assert summary['cancellation']['coherent_recovery']>0
assert summary['plain']['coherent_recovery']==0
assert summary['redundant']['ablation_damage']==0
print('MEASUREMENT',json.dumps(summary),flush=True)
# Developmental positive control. A is deliberately learned by table updates.
# It learns modulo on ALL source operands, but sees NO successor labels.
# B only sees successor examples from the first half of quotient groups.
# This is engineered composition, not an emergent network architecture.
budgets=[0,8,16,32,64,128,256,512,1024]
curves=[]
for seed in range(24):
    m=(7,11,17)[seed%3];N=16*m
    rr=np.random.default_rng(2000+seed)
    labels=np.arange(N)%m
    learned=np.full(N,-1,dtype=int)
    # Single supervised pass through the A task. Record exact acquired behavior.
    for n in rr.permutation(N):learned[n]=labels[n]
    assert np.array_equal(learned,labels)
    scrambled=learned[rr.permutation(N)]
    perm=rr.permutation(m)
    features={'acquired':learned,'same_function_permuted':perm[learned],'scrambled_acquired':scrambled,'constant':np.zeros(N,dtype=int),'oracle':labels.copy(),'raw_memorizer':np.arange(N)}
    train=np.array([(n,k) for n in range(N//2) for k in range(m)])
    test=np.array([(n,k) for n in range(N//2,N) for k in range(m)])
    rr.shuffle(train)
    # Shared ordered training stream, fixed table learner. Cycle only if budget > dataset.
    stream=np.concatenate([train]*((max(budgets)+len(train)-1)//len(train)),axis=0)
    for name,fv in features.items():
        bins=N if name=='raw_memorizer' else m
        count=np.zeros((bins,m,m),int);last=0
        for budget in budgets:
            for n,k in stream[last:budget]:
                count[fv[n],k,(n+k)%m]+=1
            last=budget
            pred=count[fv[test[:,0]],test[:,1]].argmax(axis=-1)
            exact=float(np.mean(pred==(test[:,0]+test[:,1])%m))
            # After B learns, clamp source feature to zero, preserve learned B.
            cut=count[np.zeros(len(test),int),test[:,1]].argmax(axis=-1)
            # Replace a source operand by its next remainder within same quotient.
            n=test[:,0];cf=n-n%m+(n%m+1)%m
            cfp=count[fv[cf],test[:,1]].argmax(axis=-1)
            cfexact=float(np.mean(cfp==(cf+test[:,1])%m))
            curves.append(dict(seed=seed,m=m,arm=name,budget=budget,exact=exact,cut_exact=float(np.mean(cut==(test[:,0]+test[:,1])%m)),counterfactual_exact=cfexact))
curves_summary={name:[dict(budget=b,exact=float(np.mean([r['exact'] for r in curves if r['arm']==name and r['budget']==b])),cut_exact=float(np.mean([r['cut_exact'] for r in curves if r['arm']==name and r['budget']==b])),counterfactual_exact=float(np.mean([r['counterfactual_exact'] for r in curves if r['arm']==name and r['budget']==b]))) for b in budgets] for name in features}
assert curves_summary['acquired']==curves_summary['oracle']
assert curves_summary['acquired'][-1]['exact']>.99
assert curves_summary['scrambled_acquired'][-1]['exact']<.3
# Paired seed-level differences, simple descriptive bootstrap.
rr=np.random.default_rng(913)
diff=np.array([next(x['exact'] for x in curves if x['seed']==s and x['arm']=='acquired' and x['budget']==128)-next(x['exact'] for x in curves if x['seed']==s and x['arm']=='scrambled_acquired' and x['budget']==128) for s in range(24)])
bs=diff[rr.integers(24,size=(5000,24))].mean(1)
report=dict(measurements=summary,learning=curves_summary,paired_128=dict(mean=float(diff.mean()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975))),limitations=['toy known-ground-truth systems, not actual six-region kernel; analogous probes, not exact reproduction','gauge and cancellation deliberately constructed; source-only interventions rely on known causal separation','stage A supervised lookup trained on all source operands, stage B unseen successor labels on heldout quotients; engineered reusable feature not autonomous emergence','B table capacity matched across feature arms except raw memorizer; matched labels and successor examples but stage A supervision is additional','bootstrap over 24 deterministic seeded task instances; no real-network result'])
out=pathlib.Path('instrument_calibration');out.mkdir(exist_ok=True)
(out/'summary.json').write_text(json.dumps(report,indent=2));(out/'measurements.json').write_text(json.dumps(rows));(out/'learning.json').write_text(json.dumps(curves))
print('RESULT',json.dumps(report),flush=True)
