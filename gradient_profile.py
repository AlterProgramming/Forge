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
with np.load(P/'dataset.npz') as f: train=f['train'].copy()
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
epoch=-1;perm=None
for i in range(q['step']+1,q['step']+129):
    ep=(i-START-1)//4096
    if ep!=epoch:
        perm=np.random.default_rng(np.random.SeedSequence([7021,ep])).permutation(4096); epoch=ep
    item=int(perm[(i-START-1)%4096]); n,div=map(int,train[item])
    clock=int(st['clock']); draw,ex=randoms(19419,clock,True)
    z,st,_=m.step(encode(n,div),st,packet(n%div),draw,ex,float(q['rate']))
    loss=F.binary_cross_entropy_with_logits(z,target(n,div))
    m.zero_grad(set_to_none=True); loss.backward()
    assert len(captured)==len(records)+1
    a=captured[-1]
    assert a.shape==(105,6,4) and np.isfinite(a).all()
    records.append(dict(item=item,n=n,divisor=div,clock_before=clock,loss=float(loss.item()),correct=int(pred(z)==n%div),native_relative_l2=comparisons[-1]))
    st=detach(st)
    if len(records)%32==0: print('PROFILE_PROGRESS',len(records),flush=True)
assert all(torch.equal(before[n],p.detach()) for n,p in m.named_parameters())
assert hashlib.sha256(cp.read_bytes()).hexdigest()==digest
a=np.stack(captured).astype(np.float64)
l2=np.linalg.norm(a.reshape(len(records),105,24),axis=-1)
region=np.linalg.norm(a,axis=-1)
nonzero=l2[:,-1]>0; assert nonzero.any()
ratio=l2[nonzero]/l2[nonzero,-1,None]
np.savez_compressed(out/'gradient_arrays.npz',adjoints=a,l2=l2,regional_l2=region,normalized_l2=ratio,valid_normalization=nonzero,native_upstream_l2=np.array(upstream))
rows=[]
for t in range(105):
    row=dict(tick=t+1,median_l2=float(np.median(l2[:,t])),rms_l2=float(np.sqrt(np.mean(l2[:,t]**2))),median_ratio=float(np.median(ratio[:,t])),p10_ratio=float(np.quantile(ratio[:,t],.1)),p90_ratio=float(np.quantile(ratio[:,t],.9)),zero_fraction=float(np.mean(l2[:,t]==0)))
    for r in range(6): row['region_'+str(r+1)+'_median_l2']=float(np.median(region[:,t,r]))
    rows.append(row)
with (out/'gradient_profile.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result=dict(checkpoint_ticks=q['runtime']['clock'],checkpoint_sha256=digest,samples=len(records),normalized_samples=int(nonzero.sum()),native_comparison_max_relative_l2=max(comparisons),native_comparison_median_relative_l2=float(np.median(comparisons)),trace_agrees_with_native=bool(max(comparisons)<1e-3),median_loss=float(np.median([r['loss'] for r in records])),correct=sum(r['correct'] for r in records),weights_unchanged=True,scope='Native forward and reference reverse adjoints of existing truncated backward algorithm, before gradient clipping; frozen weights and no optimizer updates; generator and discrete paths not expanded',profile=rows,examples=records)
(out/'gradient_report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print('GRADIENT_SUMMARY',json.dumps({k:v for k,v in result.items() if k not in ('profile','examples')},allow_nan=False),flush=True)
for row in rows:
    print('TICK_GRAD',row['tick'],f"{row['median_l2']:.8g}",f"{row['median_ratio']:.8g}",f"{row['p10_ratio']:.8g}",f"{row['p90_ratio']:.8g}",f"{row['zero_fraction']:.6g}",flush=True)
assert result['trace_agrees_with_native'], 'Reference gradient totals do not agree with native within 0.1% relative L2; do not interpret.'
