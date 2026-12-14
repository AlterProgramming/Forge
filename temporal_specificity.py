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
out=root/'temporal_specificity'; out.mkdir(exist_ok=True)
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
# Crossed histories: same divisor and quotient sequence, distinct residues.
# Both probes use an unseen quotient; each state is independently tested on both.
rows=[];start=time.perf_counter()
for case,d in enumerate(rng.choice(ds,size=12 if len(ds)>=12 else len(ds),replace=False)):
    d=int(d);other=int(rng.choice(ds[ds!=d]));a,b=map(int,rng.choice(d,2,replace=False))
    hold=int(rng.integers(1,9));qs=rng.choice([x for x in range(1,9) if x!=hold],size=64,replace=True)
    p=[(hold*d+a,d),(hold*d+b,d)]
    histories=[[(int(q)*d+r,d) for q in qs] for r in (a,b)]
    assert not set(p)&set(histories[0]+histories[1])
    neutral=sample(d,64,p+histories[0]+histories[1])
    suffix=sample(other,16)
    states=[fresh(),fresh(),fresh()]
    previous=0
    for dose in (1,2,4,8,16,32,64):
        for i,seq in enumerate(histories+[neutral]):
            states[i]=advance(states[i],seq[previous:dose])
        previous=dose
        branches=copy.deepcopy(states);last_age=0
        for age in (0,1,4,16):
            branches=[advance(s,suffix[last_age:age]) for s in branches];last_age=age
            clock=(dose+age)*105
            assert all(s['clock']==clock for s in branches)
            results=[[score(s,q) for q in p] for s in branches+[fresh(clock)]]
            # A crossed contrast cancels history-specific global improvements and
            # differences in inherent query difficulty.
            def yield_for(metric,sign):
                return sign*((results[0][0][metric]+results[1][1][metric])-(results[0][1][metric]+results[1][0][metric]))/2
            matched_bce=(results[0][0]['bce']+results[1][1]['bce'])/2
            neutral_bce=(results[2][0]['bce']+results[2][1]['bce'])/2
            reset_bce=(results[3][0]['bce']+results[3][1]['bce'])/2
            state_distance=float(torch.linalg.vector_norm(branches[0]['s']-branches[1]['s']))
            rows.append(dict(seed=seed,case=case,d=d,other=other,residues=[a,b],probe_quotient=hold,dose=dose,age=age,clock=clock,results=results,bce_specificity=yield_for('bce',-1),exact_specificity=yield_for('exact',1),mae_specificity=yield_for('mae',-1),matched_vs_neutral=neutral_bce-matched_bce,matched_vs_reset=reset_bce-matched_bce,state_distance=state_distance))
    print('CASE',case,'rows',len(rows),'seconds',round(time.perf_counter()-start,2),flush=True)
    (out/'rows.json').write_text(json.dumps(rows))
assert fingerprint()==initial_hash
curves=[]
for dose in (1,2,4,8,16,32,64):
    for age in (0,1,4,16):
        sub=[r for r in rows if r['dose']==dose and r['age']==age]
        metrics={}
        for key in ('bce_specificity','exact_specificity','mae_specificity','matched_vs_neutral','matched_vs_reset','state_distance'):
            v=np.array([r[key] for r in sub])
            metrics[key]=dict(mean=float(v.mean()),positive_fraction=float((v>0).mean()),median=float(np.median(v)),case_values=v.tolist())
        curves.append(dict(dose=dose,age=age,metrics=metrics))
summary=dict(seed=seed,checkpoint_ticks=q['runtime']['clock'],checkpoint_rate=q['rate'],weights_unchanged=True,oracle_disabled=True,special_memory_disabled=True,rows=len(rows),curves=curves,elapsed_seconds=time.perf_counter()-start,limitations=['crossed residue-specific effects do not establish learning a new algorithm','congruent inputs can have correlated encoding features','held-out quotient is excluded from history but not certified unseen during training','no changes to native timing','repeated quotient sequence may produce habituation'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
