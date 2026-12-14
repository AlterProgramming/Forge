"""Frozen lifetime assay: temporal yield from related experience, not a new architecture."""
import copy, hashlib, json, os, pathlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import oracle_kernel as k
from oracle_train import randoms, packet, init_special
from org_advance import encode, target, pred

torch.set_num_threads(1)
torch.manual_seed(801)
root=pathlib.Path('.')
out=root/'temporal_yield'; out.mkdir(exist_ok=True)
q=torch.load('parent_checkpoint.pt',weights_only=True,map_location='cpu')
src=torch.load('inherited_core.pt',weights_only=True,map_location='cpu')
meta=json.loads((root/'parent_summary.json').read_text())
assert q['runtime']['clock']==int(os.environ['TICKS'])==q['step']*105
assert q['rate']==float(os.environ['RATE'])
assert hashlib.sha256((root/'parent_checkpoint.pt').read_bytes()).hexdigest()==meta['checkpoint_sha256']
template=dict(src);template['model']=dict(q['model'])
for name in ('W','R'):template['model'][name]=q['model'][name][:,:22]
m=k.FastNetwork(template,False);m.head=nn.Linear(24,10)
m.load_state_dict(q['model']);m.eval()
for p in m.parameters():p.requires_grad_(False)
def fingerprint():
    h=hashlib.sha256()
    for name,v in sorted(m.state_dict().items()):
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
initial_hash=fingerprint()
seed=int(os.environ['SEED']); rng=np.random.default_rng(seed)
with np.load('dataset.npz') as d:data={key:d[key].copy() for key in d.files}
pool=np.unique(np.concatenate([data[x] for x in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)]
assert len(ds)>=8
def fresh(clock=0):
    st=init_special(m.init_runtime());st['clock']=clock
    return st
@torch.no_grad()
def step(pair,st):
    n,d=map(int,pair)
    draw,ex=randoms(8202,st['clock'],False)
    z,next_st,_=m.step(encode(n,d),st,packet(0),draw,ex,-1.,False)
    assert next_st['clock']==st['clock']+105
    assert int(next_st['stats'][3])==0 and int(next_st['stats'][7])==0 and int(next_st['stats'][8])==0
    assert torch.isfinite(z).all() and torch.isfinite(next_st['s']).all()
    return z,next_st
def advance(st,seq):
    for p in seq:_,st=step(p,st)
    return st
def score(st,pair):
    n,d=map(int,pair);z,_=step(pair,copy.deepcopy(st))
    y=target(n,d);p=int(pred(z))
    return {'exact':int(p==n%d),'bce':float(F.binary_cross_entropy_with_logits(z,y).item()),'mae':abs(p-n%d),'invalid':int(p>=d),'prediction':p}
def pair(d):
    return int(rng.integers(1,9))*int(d)+int(rng.integers(0,d)),int(d)
def sample(d,count,exclude=()):
    ex=set(exclude); candidates=[(a*int(d)+b,int(d)) for a in range(1,9) for b in range(int(d)) if (a*int(d)+b,int(d)) not in ex]
    assert candidates
    ids=rng.choice(len(candidates),size=count,replace=count>len(candidates))
    return [candidates[int(i)] for i in ids]
# Same multiset, same elapsed ticks, same final query, same distractor suffix.
# Distinguish dose, order and persistence; the reset comparator is phase aligned.
# No target, correctness, oracle, or special-memory feedback enters the history.
rows=[]; start=time.perf_counter()
for case,d in enumerate(rng.choice(ds,size=8,replace=False)):
    d=int(d);other=int(rng.choice(ds[ds!=d]))
    probes=sample(d,4)
    related=sample(d,64,probes)
    distract=sample(other,80)
    for L in (1,4,16,64):
        a=related[:L]; b=distract[:L]
        histories={'recent':b+a,'remote':a+b,'interleaved':[p for ab in zip(a,b) for p in ab]}
        assert all(sorted(v)==sorted(a+b) for v in histories.values())
        states={name:advance(fresh(),seq) for name,seq in histories.items()}
        # Same number of steps, but only unrelated experience.
        states['unrelated']=advance(fresh(),distract[:2*L] if 2*L<=len(distract) else distract[:L]+distract[:L])
        suffix=sample(other,16)
        previous=0
        for age in (0,4,16):
            if age>previous:
                states={name:advance(st,suffix[previous:age]) for name,st in states.items()}
            previous=age
            clock=(2*L+age)*105
            assert all(st['clock']==clock for st in states.values())
            all_states=dict(states,reset=fresh(clock))
            for j,p in enumerate(probes):
                scores={name:score(st,p) for name,st in all_states.items()}
                rows.append(dict(seed=seed,case=case,divisor=d,other=other,dose=L,age=age,clock=clock,query=list(p),query_id=j,scores=scores))
    print('CASE',case,'divisor',d,'rows',len(rows),'seconds',round(time.perf_counter()-start,2),flush=True)
    (out/'rows.json').write_text(json.dumps(rows))
assert fingerprint()==initial_hash
def agg(sub):
    contrasts={}
    for a,b in [('recent','reset'),('recent','unrelated'),('recent','remote'),('interleaved','remote'),('remote','reset')]:
        values=np.array([[r['scores'][a]['exact']-r['scores'][b]['exact'],r['scores'][b]['bce']-r['scores'][a]['bce'],r['scores'][b]['mae']-r['scores'][a]['mae']] for r in sub],float)
        contrasts[a+'_minus_'+b]={'exact_gain':float(values[:,0].mean()),'bce_gain':float(values[:,1].mean()),'mae_gain':float(values[:,2].mean()),'positive_bce_fraction':float((values[:,1]>0).mean()),'negative_bce_fraction':float((values[:,1]<0).mean()),'per_divisor_bce_gain':{str(d):float(values[[r['divisor']==d for r in sub],1].mean()) for d in sorted({r['divisor'] for r in sub})}}
    return contrasts
summary=dict(seed=seed,checkpoint_ticks=q['runtime']['clock'],checkpoint_rate=q['rate'],weights_unchanged=True,oracle_disabled=True,special_memory_disabled=True,rows=len(rows),cases=8,queries_per_case=4,ticks_per_example=105,elapsed_seconds=time.perf_counter()-start,curves=[dict(dose=L,age=age,history_ticks=2*L*105,interference_ticks=age*105,contrasts=agg([r for r in rows if r['dose']==L and r['age']==age])) for L in (1,4,16,64) for age in (0,4,16)],limitations=['same-divisor exposure tests frozen-state context effects, not acquisition of a new algorithm','unrelated-only stream differs in input multiset; order contrasts are exactly multiset matched','random generated operand cases not certified disjoint from original training corpus','probe evaluation branches without updating shared history','reset comparator has no prior history compute; order and unrelated comparators match tick count','all conditions use original timing; no rhythm-specific claim without a schedule intervention'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
