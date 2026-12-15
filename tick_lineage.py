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
out=root/'tick_lineage'; out.mkdir(exist_ok=True)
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
# The native kernel already records every public state and route. Do not alter its recurrence.
arr=k.arr
g=m.generator
W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
@torch.no_grad()
def trace(pair,st):
    n,d=map(int,pair);clock=st['clock'];draw,ex=randoms(8202,clock,False)
    a=k.forward(arr(encode(n,d)),arr(st['s']),arr(st['h']).reshape(48),arr(st['hist']),arr(st['age']),arr(st['avg']),clock,np.zeros((6,12),np.float32) if st['last'] is None else arr(st['last']).reshape(6,12),st['last'] is not None,arr(st['net']),W,b,V,c,R,rb,arr(m.gates),arr(g.core[0].weight).T.copy(),arr(g.core[0].bias),arr(g.core[2].weight).T.copy(),arr(g.core[2].bias),arr(g.x.weight).T.copy(),arr(g.x.bias),A,ab,True,packet(0),draw,ex,arr(st['cooldown']).copy(),-1.,False,np.zeros((32,4),np.float32),np.zeros(6,np.int64))
    assert a[9][3]==a[9][7]==a[9][8]==0
    Z,U,Q,Y,H,P,C,features,S,remote,active,isolated,visible,denies=a[13]
    assert active.all() and not isolated.any()
    nxt=dict(st)
    for name,idx in [('s',0),('h',1),('hist',2),('age',3),('avg',4),('last',5),('net',6),('cooldown',10),('special_memory',11),('special_mailbox',12)]:
        nxt[name]=torch.from_numpy(a[idx].copy())
    nxt['last']=nxt['last'].reshape(6,1,12);nxt['clock']=clock+105
    return nxt,S[33:].copy(),C.copy(),H.copy(),P.copy()
def sequence(st,seq):
    traces=[];routes=[];delays=[];probs=[]
    for p in seq:
        st,s,c,h,pr=trace(p,st);traces.append(s);routes.append(c);delays.append(h);probs.append(pr)
    return st,np.concatenate(traces),np.concatenate(routes),np.concatenate(delays),np.concatenate(probs)
# Validate instrumentation against the normal inference route, including across a boundary.
test=fresh()
for p in [pair(int(ds[0])),pair(int(ds[1]))]:
    z,normal=step(p,test);t,S,C,H,P=trace(p,test)
    for name in ('s','h','hist','age','avg','last','net','cooldown'):
        assert torch.equal(t[name],normal[name]),name
    assert torch.equal(z,m.head(torch.from_numpy(S[-1].reshape(1,24))))
    test=t
# Natural history and injected local probes both followed by identical inputs.
# Track raw vectors in float32, calculate differences and statistics in float64.
def perturb(st,r,amplitude,direction):
    st=copy.deepcopy(st)
    x=st['s'].reshape(6,4);before=x[r].clone()
    x[r]+=torch.tensor(direction*amplitude,dtype=x.dtype)
    # Synchronize the current public-history slot; no older history rewritten.
    st['hist'].reshape(33,6,4)[-1,r]=x[r]
    return st,float(torch.linalg.vector_norm((x[r]-before).double()))
def norm(x,axis=None):return np.linalg.norm(x,axis=axis)
def summarize(delta,initial,source,route,base_route,delay,base_delay,prob,base_prob,clock):
    # Norm of state differences, not an information measure.
    local=norm(delta,axis=2);total=norm(delta.reshape(len(delta),-1),axis=1)
    power=local**2;share=power/np.maximum(power.sum(axis=1,keepdims=True),1e-300)
    entropy=-(share*np.log(np.maximum(share,1e-300))).sum(axis=1)/np.log(6)
    flat=delta.reshape(len(delta),-1)
    cos=(flat[1:]*flat[:-1]).sum(1)/np.maximum(total[1:]*total[:-1],1e-300)
    # Renewal is a norm increase, not proof of the original computation returning.
    trough=np.minimum.accumulate(total);renewal=total/np.maximum(trough,1e-300)
    gain=total/max(initial,1e-300)
    change=(route!=base_route).sum(1);delaychange=(delay!=base_delay).sum((1,2))
    pd=norm((prob.astype(float)-base_prob.astype(float)).reshape(len(delta),-1),axis=1)
    phase={}
    for period in (3,5,7,11,105):
        phase[str(period)]=[dict(phase=p,mean_norm=float(total[(clock+np.arange(len(total))+1)%period==p].mean()),mean_route_changes=float(change[(clock+np.arange(len(total))+1)%period==p].mean())) for p in range(period)]
    levels=(1e-3,1e-4,1e-5,1e-6,1e-7)
    first={str(x):[int(np.flatnonzero(local[:,r]>=x)[0]+1) if np.any(local[:,r]>=x) else None for r in range(6)] for x in levels}
    checkpoints=[1,2,3,5,7,11,21,35,70,105,210,420,840,1680]
    return dict(initial_norm=initial,peak_norm=float(total.max()),peak_tick=int(total.argmax()+1),peak_gain=float(gain.max()),final_norm=float(total[-1]),max_renewal=float(renewal.max()),mean_direction_cosine=float(cos.mean()),route_changes=int(change.sum()),delay_index_changes=int(delaychange.sum()),max_router_probability_distance=float(pd.max()),first_crossings=first,phase=phase,checkpoints=[dict(tick=t,norm=float(total[t-1]),regional_norms=local[t-1].tolist(),entropy=float(entropy[t-1]),outside_source_share=float(1-share[t-1,source]) if source>=0 else None,route_changes=int(change[t-1]),renewal=float(renewal[t-1])) for t in checkpoints if t<=len(total)])
rows=[];start=time.perf_counter();native_seconds=0.;native_ticks=0
for case,d in enumerate(rng.choice(ds,size=8,replace=False)):
    d=int(d);other=int(rng.choice(ds[ds!=d]))
    base=advance(fresh(),[pair(d) for _ in range(4)])
    # Measure ordinary compiled native inference independently of diagnostic overhead.
    seq=[pair(other) for _ in range(16)]
    t=time.perf_counter();base_end=advance(copy.deepcopy(base),seq);native_seconds+=time.perf_counter()-t;native_ticks+=16*105
    _,S0,C0,H0,P0=sequence(copy.deepcopy(base),seq)
    assert torch.equal(base_end['s'],torch.from_numpy(S0[-1].reshape(1,24)))
    _,Sr,Cr,Hr,Pr=sequence(copy.deepcopy(base),seq)
    assert np.array_equal(S0,Sr) and np.array_equal(C0,Cr) and np.array_equal(H0,Hr) and np.array_equal(P0,Pr)
    r=case%6;direction=rng.normal(size=4);direction/=norm(direction)
    trials=[]
    for amp in (1e-6,1e-5,1e-4,1e-3,1e-2):
        st,real=perturb(base,r,amp,direction)
        if real==0:
            rows.append(dict(case=case,mode='local',amplitude=amp,source=r+1,rounded_to_zero=True));continue
        trials.append(('local',amp,r,st,real))
    residue_a,residue_b=map(int,rng.choice(d,2,replace=False));q0=int(rng.integers(1,9))
    na=advance(copy.deepcopy(base),[(q0*d+residue_a,d)])
    nb=advance(copy.deepcopy(base),[(q0*d+residue_b,d)])
    _,Sa,Ca,Ha,Pa=sequence(na,seq)
    _,Sb,Cb,Hb,Pb=sequence(nb,seq)
    natural=Sb.astype(np.float64)-Sa.astype(np.float64)
    ni=float(torch.linalg.vector_norm((nb['s']-na['s']).double()))
    rows.append(dict(case=case,mode='natural',source=None,amplitude=None,**summarize(natural,ni,-1,Cb,Ca,Hb,Ha,Pb,Pa,na['clock'])))
    np.savez_compressed(out/f'case-{case}-natural.npz',baseline=Sa,alternate=Sb,delta=natural,base_routes=Ca,routes=Cb,base_delay_indices=Ha,delay_indices=Hb)
    for mode,amp,r,st,real in trials:
        _,S,C,H,P=sequence(st,seq)
        delta=S.astype(np.float64)-S0.astype(np.float64)
        rows.append(dict(case=case,mode=mode,source=r+1,amplitude=amp,**summarize(delta,real,r,C,C0,H,H0,P,P0,base['clock'])))
        np.savez_compressed(out/f'case-{case}-amp-{amp:.0e}.npz',baseline=S0,alternate=S,delta=delta,base_routes=C0,routes=C,base_delay_indices=H0,delay_indices=H)
    print('CASE',case,'rows',len(rows),'native_ticks_per_s',native_ticks/native_seconds,flush=True)
    (out/'rows.json').write_text(json.dumps(rows))
assert fingerprint()==initial_hash
summary=dict(seed=seed,checkpoint_ticks=q['runtime']['clock'],checkpoint_rate=q['rate'],weights_unchanged=True,oracle_disabled=True,special_memory_disabled=True,native_ticks=native_ticks,native_seconds=native_seconds,native_ticks_per_second=native_ticks/native_seconds,elapsed_seconds=time.perf_counter()-start,rows=len(rows),repeatability='bitwise identical unperturbed trace',groups=[])
for mode,amp in [('natural',None)]+[('local',a) for a in (1e-6,1e-5,1e-4,1e-3,1e-2)]:
    sub=[r for r in rows if r['mode']==mode and r['amplitude']==amp and not r.get('rounded_to_zero')]
    if not sub:continue
    summary['groups'].append(dict(mode=mode,amplitude=amp,cases=len(sub),metrics={key:[float(r[key]) for r in sub] for key in ('initial_norm','peak_norm','peak_tick','peak_gain','final_norm','max_renewal','mean_direction_cosine','route_changes','delay_index_changes','max_router_probability_distance')},checkpoints=[dict(tick=c['tick'],mean_norm=float(np.mean([r['checkpoints'][i]['norm'] for r in sub])),mean_entropy=float(np.mean([r['checkpoints'][i]['entropy'] for r in sub]))) for i,c in enumerate(sub[0]['checkpoints'])]))
summary['limitations']=['local injection into current state and matching public slot is an artificial intervention','float32 dynamics include rounding and discontinuous router/delay choices; differences computed in float64 do not remove those effects','phase-conditioned associations do not identify phase causality','regional state distance and redistribution do not establish semantic information transfer','throughput measured on ordinary native step including encoding and wrapper, excludes diagnostic trace analysis and initialization']
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
