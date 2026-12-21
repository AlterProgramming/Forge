"""Read-only gradient trace of exact Local Zero checkpoint."""
import json, hashlib, pathlib, csv
import numpy as np
import torch
from torch.nn import functional as F
P=pathlib.Path(__file__).resolve().parent
out=P/'gradient_results'; out.mkdir(exist_ok=True)
# Add an instrumentation copy of the original backward pass; preserve math.
k=P/'oracle_kernel.py'
source=k.read_text()
start=source.index('@njit(cache=True)\ndef backward(')
stop=source.index('\ndef arr(',start)
trace=source[start:stop].replace('def backward(', 'def backward_trace(',1)
needle='return dw,db,dv,dc,dR,drb,dA,dab'
assert trace.count(needle)==1
trace=trace.replace(needle,needle+',adj')
k.write_text(source+'\n'+trace+'\n')
import oracle_kernel as kernel
import candidate_kernels as native
from oracle_train import setup, restore, randoms, packet, START, pred, encode, target
from train import detach
torch.set_num_threads(1); torch.manual_seed(11)
src=torch.load(P/'inherited_core.pt',weights_only=True,map_location='cpu')
q0=torch.load(P/'run/checkpoint.pt',weights_only=True,map_location='cpu')
cp=P/'handoff/checkpoint.pt'
q=torch.load(cp,weights_only=True,map_location='cpu')
summary=json.loads((P/'handoff/night_summary.json').read_text())
digest=hashlib.sha256(cp.read_bytes()).hexdigest()
assert digest==summary['checkpoint_sha256']
assert q['runtime']['clock']==q['step']*105==summary['end_ticks']==1196175015
assert q['rate']==0 and q['model']['V'].shape[1]==7 and summary['recurrent_resets_added']==0
m,mom,opt=setup(src,q0)
restore(m,mom,q['model']['V'].shape[1])
m.load_state_dict(q['model'],strict=True); m.train()
st=q['runtime']
from copy import deepcopy
with np.load(P/'dataset.npz') as f: datasets={name:f[name].copy() for name in ('train','seen_pairs','unseen_divisors','larger_n','larger_m')}
before={n:p.detach().clone() for n,p in m.named_parameters()}
records=[]; comparisons=[]; captured=[]; upstream=[]
kernel.forward=native.forward_native
def gradient_trace(ds,clock,W,V,R,gates,A,*tape):
    result=kernel.backward_trace(ds,clock,W,V,R,gates,A,*tape)
    grads=tuple(native.backward_native(ds,clock,W,V,R,gates,A,*tape))
    traced=result[:-1]
    diff=sum(np.square(a.astype(np.float64)-b.astype(np.float64)).sum() for a,b in zip(traced,grads))
    denom=sum(np.square(b.astype(np.float64)).sum() for b in grads)
    comparisons.append(float(np.sqrt(diff/max(denom,1e-60))))
    captured.append(result[-1][33:138].copy())
    upstream.append(float(np.linalg.norm(ds.astype(np.float64))))
    return grads
kernel.backward=gradient_trace
# Matched checkpoint, no optimization, independent continuous history per cohort.
for group, pairs in datasets.items():
    st=deepcopy(q['runtime'])
    if group=='train':
        ids=[]
        for i in range(q['step']+1,q['step']+129):
            ep=(i-START-1)//4096
            perm=np.random.default_rng(np.random.SeedSequence([7021,ep])).permutation(4096)
            ids.append(int(perm[(i-START-1)%4096]))
    else:
        rng=np.random.default_rng(7251)
        ids=rng.permutation(len(pairs))[:min(256,len(pairs))].tolist()
    for idx,item in enumerate(ids):
        n,div=map(int,pairs[item])
        clock=int(st['clock']); draw,ex=randoms(19419,clock,True)
        z,st,_=m.step(encode(n,div),st,packet(n%div),draw,ex,float(q['rate']))
        loss=F.binary_cross_entropy_with_logits(z,target(n,div))
        m.zero_grad(set_to_none=True); loss.backward()
        assert len(captured)==len(records)+1
        a=captured[-1]; assert a.shape==(105,6,4) and np.isfinite(a).all()
        records.append(dict(group=group,item=item,n=n,divisor=div,clock_before=clock,loss=float(loss.item()),correct=int(pred(z)==n%div),native_relative_l2=comparisons[-1]))
        st=detach(st)
    print('COHORT_FINISHED',group,len(ids),flush=True)
assert all(torch.equal(before[n],p.detach()) for n,p in m.named_parameters())
assert hashlib.sha256(cp.read_bytes()).hexdigest()==digest
a=np.stack(captured).astype(np.float64)
l2=np.linalg.norm(a.reshape(len(records),105,24),axis=-1)
regional=np.linalg.norm(a,axis=-1)
groups=np.array([r['group'] for r in records])
correct=np.array([r['correct'] for r in records],dtype=bool)
losses=np.array([r['loss'] for r in records])
valid=l2[:,-1]>0; assert valid.any()
ratio=np.zeros_like(l2); ratio[valid]=l2[valid]/l2[valid,-1,None]
np.savez_compressed(out/'gradient_arrays.npz',adjoints=a,l2=l2,regional_l2=regional,normalized_l2=ratio,valid_normalization=valid,group=groups,correct=correct,loss=losses)
subgroups={'all':np.ones(len(records),dtype=bool),'heldout':groups!='train','heldout_correct':(groups!='train')&correct,'heldout_wrong':(groups!='train')&~correct}
for group in datasets:
    subgroups[group]=groups==group
    subgroups[group+'_correct']=(groups==group)&correct
    subgroups[group+'_wrong']=(groups==group)&~correct
rows=[]; reports={}
for name,mask in subgroups.items():
    if not mask.any(): continue
    select=mask&valid
    report=dict(cohort=name,count=int(mask.sum()),correct=int(correct[mask].sum()),normalized_count=int(select.sum()),median_loss=float(np.median(losses[mask])))
    if select.any():
        med=np.median(ratio[select],axis=0)
        lo=np.quantile(ratio[select],.1,axis=0);hi=np.quantile(ratio[select],.9,axis=0)
        abs_med=np.median(l2[mask],axis=0)
        for t in range(105):
            row=dict(cohort=name,tick=t+1,median_ratio=float(med[t]),p10_ratio=float(lo[t]),p90_ratio=float(hi[t]),median_l2=float(abs_med[t]),zero_fraction=float(np.mean(l2[mask,t]==0)))
            for r in range(6): row['region_'+str(r+1)+'_median_l2']=float(np.median(regional[mask,t,r]))
            rows.append(row)
        report.update(tick1_ratio=float(med[0]),tick1_p10=float(lo[0]),tick1_p90=float(hi[0]),tick1_l2=float(abs_med[0]),tick105_l2=float(abs_med[-1]),early_min_ratio=float(med[:35].min()),early_median_ratio=float(np.median(med[:35])),tick72_ratio=float(med[71]),selected_ticks={str(t):float(med[t-1]) for t in (1,5,10,15,20,25,30,35,40,50,60,65,70,72,75,80,85,90,95,100,104,105)})
    reports[name]=report
    print('COHORT_GRAD',json.dumps(report,allow_nan=False),flush=True)
with (out/'gradient_profile.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result=dict(checkpoint_ticks=q['runtime']['clock'],checkpoint_sha256=digest,samples=len(records),native_comparison_max_relative_l2=max(comparisons),trace_agrees_with_native=bool(max(comparisons)<1e-3),weights_unchanged=True,scope='Original recurrence with native forward; actual clipped-horizon state adjoints before optimizer clipping. Cohorts begin with identical saved runtime, preserve state within each cohort; no optimizer updates; deterministic training-like routing without successful oracle grant. Heldout wrong/correct are post hoc strata.',cohorts=reports,profile=rows,examples=records)
(out/'gradient_report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print('HARD_GRAD_SUMMARY',json.dumps({k:v for k,v in result.items() if k not in ('profile','examples','cohorts')},allow_nan=False),flush=True)
assert result['trace_agrees_with_native']
