"""Frozen causal probes plus scratch successor-learning test. No parent writes."""
import hashlib,json,pathlib,os,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import oracle_kernel as k
from oracle_train import randoms,packet,init_special
from org_advance import encode,target,pred
torch.set_num_threads(1)
torch.manual_seed(801)
root=pathlib.Path('.')
q=torch.load('parent_checkpoint.pt',weights_only=True,map_location='cpu')
src=torch.load('inherited_core.pt',weights_only=True,map_location='cpu')
meta=json.loads(root.joinpath('parent_summary.json').read_text())
assert q['runtime']['clock']==int(os.environ['TICKS'])==q['step']*105
assert q['rate']==float(os.environ['RATE'])
assert hashlib.sha256(root.joinpath('parent_checkpoint.pt').read_bytes()).hexdigest()==meta['checkpoint_sha256']
template=dict(src);template['model']=dict(q['model'])
for name in ('W','R'):template['model'][name]=q['model'][name][:,:22]
def model():
    m=k.FastNetwork(template,False);m.head=nn.Linear(24,10);m.load_state_dict(q['model']);return m
m=model().eval()
with np.load('dataset.npz') as d:data={key:d[key].copy() for key in d.files}
source=root.joinpath('oracle_kernel.py').read_text()
code=source[:source.index('@njit(cache=True)\ndef backward')].replace('import torch\n','').replace('from train import Network, REG\n','')
def once(a,b):
    global code
    assert code.count(a)==1,(a,code.count(a))
    code=code.replace(a,b)
once('@njit(cache=True)\ndef forward(', '@njit(cache=True)\ndef probe(')
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,mode,donor,region,impulse,at,ref):')
once('inp[10:34]=public.reshape(24)/f(4);','inp[10:34]=public.reshape(24)/f(4) if mode!=1 and mode!=3 else np.zeros(24,np.float32);')
once('z[22:26]=remote[t,r,choice]','''z[22:26]=remote[t,r,choice]
            if mode==1 or mode==3:
                z[14:]=0
            elif mode==2:
                z[14:]=donor[t,r,14:]
            elif mode==4 and t==at and r==region:
                z[14:]=donor[t,r,14:]
            elif mode==5 and t==at and r==region:
                z[10:14]=donor[t,r,10:14]
            elif mode==6 and t==at and r==region:
                z[10:]=donor[t,r,10:]
            if mode==8 or mode==9:
                if mode==9 and t==at and r==region:
                    z[10:]=ref[t,r,10:]
                z[14:]+=donor[t,r,14:]
            if mode==3:
                z[10:14]=s[(r+5)%6]''')
once('sn[r]=f(.99)*s[r]+live','sn[r]=f(.99)*(s[(r+5)%6] if mode==3 else s[r])+live')
once('        S[t+33]=sn','''        if mode==7 and t==at:
            sn[region,0]+=impulse
        S[t+33]=sn''')
root.joinpath('audit_kernel.py').write_text(code)
from audit_kernel import probe
arr=k.arr
g=m.generator
W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
def inputs(pair,st):
    n,d=map(int,pair);clock=st['clock'];draw,ex=randoms(8202,clock,False)
    return (arr(encode(n,d)),arr(st['s']),arr(st['h']).reshape(48),arr(st['hist']),arr(st['age']),arr(st['avg']),clock,np.zeros((6,12),np.float32) if st['last'] is None else arr(st['last']).reshape(6,12),st['last'] is not None,arr(st['net']),W,b,V,c,R,rb,arr(m.gates),arr(g.core[0].weight).T.copy(),arr(g.core[0].bias),arr(g.core[2].weight).T.copy(),arr(g.core[2].bias),arr(g.x.weight).T.copy(),arr(g.x.bias),A,ab,True,packet(0),draw,ex,arr(st['cooldown']).copy(),-1.,False,np.zeros((32,4),np.float32),np.zeros(6,np.int64))
zero=np.zeros((105,6,26),np.float32)
def run(pair,st,mode=0,donor=zero,region=0,impulse=0.001,at=20,ref=zero):
    return probe(*inputs(pair,st),mode,donor,region,np.float32(impulse),at,ref)
def tape(a):return a[14]
# tuple: state,h,hist,age,avg,last,net,drive,counts,stats,cooldown,memory,mailbox,tape,public,...
def tape(a):return a[13]
def public(a):return a[14]
def logits(a):return m.head(torch.from_numpy(public(a))).detach()
def state(st):return init_special(m.init_runtime()) if st=='fresh' else copy.deepcopy(q['runtime'])
def same(a,b):
    if isinstance(a,tuple):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return np.array_equal(a,b)
first=state('fresh');pair=data['unseen_divisors'][0]
assert same(k.forward(*inputs(pair,first)),run(pair,first)), 'instrumented baseline differs'
# Factorial source pulse x later probe, with conditional input restoration.
rng=np.random.default_rng(221214)
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
pool=np.unique(np.concatenate([data[x] for x in groups]),axis=0)
pool=pool[(pool[:,1]>=5)&(pool[:,1]<250)&(pool[:,0]>=0)]
divs=np.unique(pool[:,1]);rng.shuffle(divs);split=len(divs)//2
def sample(ds,n):
    p=pool[np.isin(pool[:,1],ds)];rng.shuffle(p);return p[:n]
discover=sample(divs[:split],24);validate=sample(divs[split:],96)
assert len(discover)==24 and len(validate)==96
late_r=5;late_t=60 if q['rate']==0 else 80
sites=[(r,t) for t in (10,20,35) for r in range(6)]
def ts(out):
    return tape(out)[8][33:]
def scores(out):
    with torch.no_grad():return m.head(torch.from_numpy(ts(out).reshape(105,24))).numpy()
def bits(n,d):return target(int(n),int(d)).detach().numpy().reshape(-1)
def unit(v):return v/(np.linalg.norm(v)+1e-12)
def prepare(p):
    n,d=map(int,p);rem=n%d;quo=max(1,n//d)
    v=bits(rem,d)
    f1=(rem+1)%d
    a=v-bits(f1,d)
    # Later foil is chosen by the arithmetic target, not network responses.
    opts=[j for j in range(d) if j!=rem and j!=f1]
    f2=min(opts,key=lambda j:abs(float(unit(v-bits(j,d))@unit(a))))
    b=v-bits(f2,d);orth=b-a*float(a@b)/float(a@a)
    st=state('fresh');base=run(p,st)
    # Early same-remainder vs foil, later same-remainder vs a different foil, on different moduli.
    e1=run((quo*(d+1)+rem,d+1),st);e0=run((quo*(d+1)+f1,d+1),st)
    l1=run((quo*(d+2)+rem,d+2),st);l0=run((quo*(d+2)+f2,d+2),st)
    return st,base,e1,e0,l1,l0,unit(a),unit(b),unit(orth)
def pulse(base,d1,d0,r,t):
    z=tape(base)[0][t,r,14:];a=tape(d1)[0][t,r,14:]-z;b=tape(d0)[0][t,r,14:]-z
    scale=min(float(np.linalg.norm(a)),float(np.linalg.norm(b)))
    if scale<1e-7:return None
    return unit(a)*scale,unit(b)*scale,scale
def make(er,et,e,lr,lt,l):
    z=np.zeros_like(zero)
    z[et,er,14:]=e
    z[lt,lr,14:]=l
    return z
empty=np.zeros(12,np.float32)
def trial(p,prep,er,et,full=False):
    st,base,e1,e0,l1,l0,a,b,orth=prep
    ep=pulse(base,e1,e0,er,et);lp=pulse(base,l1,l0,late_r,late_t)
    if ep is None or lp is None:return None
    eplus,eminus,es=ep;lplus,lminus,ls=lp
    def execute(e,l,restore=False):
        z=make(er,et,e,late_r,late_t,l)
        return run(p,st,9 if restore else 8,z,late_r,at=late_t,ref=tape(base)[0])
    # Early-only states, late-only effect, and factorial interaction using fixed additive late probes.
    early=[execute(e,empty) for e in (eplus,eminus)]
    ed=scores(early[0])-scores(early[1])
    pre=float(ed[late_t-1]@a)
    local=np.linalg.norm(ts(early[0])-ts(early[1]),axis=(1,2))
    joint=[[scores(execute(e,l)) for l in (lplus,lminus)] for e in (eplus,eminus)]
    le0=joint[0][0]-joint[0][1];le1=joint[1][0]-joint[1][1];interaction=le0-le1
    # Fixed primary endpoint uses final 10 ticks, and orthogonalized later target direction.
    def avg(x,v):return float(np.mean(x[-10:]@v))
    n,d=map(int,p)
    result=dict(n=n,m=d,early_region=er+1,early_tick=et+1,source_at_birth=float(ed[et]@a),source_pre_late=pre,source_pre_window=float(np.mean(ed[late_t-5:late_t]@a)),source_terminal=avg(ed,a),source_numeric_pre=float(local[late_t-1]),source_numeric_terminal=float(local[-1]),interaction=avg(interaction,b),orth_interaction=avg(interaction,orth),late_given_good=avg(le0,b),late_given_wrong=avg(le1,b),early_scale=es,late_scale=ls)
    if full:
        lateonly=scores(execute(empty,lplus))-scores(execute(empty,lminus))
        restored=[[scores(execute(e,l,True)) for l in (lplus,lminus)] for e in (eplus,eminus)]
        ri=restored[0][0]-restored[0][1]-restored[1][0]+restored[1][1]
        # Magnitude-matched random early directions, same pulse schedule and late probes.
        rr=np.random.default_rng(np.random.SeedSequence([n,d,er,et,712]))
        ra=unit(rr.normal(size=12).astype(np.float32))*es;rb=unit(rr.normal(size=12).astype(np.float32))*es
        rand=[[scores(execute(e,l)) for l in (lplus,lminus)] for e in (ra,rb)]
        rand_i=rand[0][0]-rand[0][1]-rand[1][0]+rand[1][1]
        result.update(late_only=avg(lateonly,b),late_only_orth=avg(lateonly,orth),restored_interaction=avg(ri,b),restored_orth=avg(ri,orth),restoration_difference=avg(interaction-ri,orth),random_interaction=avg(rand_i,b),random_orth=avg(rand_i,orth),random_difference=avg(interaction-rand_i,orth),trajectory_source=(ed@a).tolist(),trajectory_interaction=(interaction@orth).tolist(),trajectory_numeric=local.tolist())
    return result
rows=[]
for p in discover:
    prep=prepare(p)
    for er,et in sites:
        x=trial(p,prep,er,et)
        if x is not None:rows.append(x)
def ranking(site):
    er,et=site;xs=[x for x in rows if x['early_region']==er+1 and x['early_tick']==et+1]
    if len(xs)<12:return -1e30
    # discovery selection only; signed effect and explicit penalty for persistent source readout
    return float(np.mean([x['orth_interaction'] for x in xs])-.25*abs(np.mean([x['source_pre_window'] for x in xs])))
rank=sorted(sites,key=ranking,reverse=True);chosen=rank[0]
print('DISCOVERY',json.dumps(dict(chosen=[chosen[0]+1,chosen[1]+1],rank=[dict(region=r+1,tick=t+1,score=ranking((r,t))) for r,t in rank])),flush=True)
held=[]
for p in validate:
    x=trial(p,prepare(p),*chosen,True)
    if x is not None:held.append(x)
assert len(held)>=48
def stats(key):
    a=np.asarray([r[key] for r in held],float);ds=sorted(set(r['m'] for r in held))
    blocks=[a[[i for i,r in enumerate(held) if r['m']==d]] for d in ds]
    rr=np.random.default_rng(91);samples=[]
    for _ in range(3000):
        ii=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ii]).mean(axis=0))
    return dict(mean=a.mean(axis=0).tolist(),lo=np.quantile(samples,.025,axis=0).tolist(),hi=np.quantile(samples,.975,axis=0).tolist())
keys=('source_at_birth','source_pre_late','source_pre_window','source_terminal','source_numeric_pre','source_numeric_terminal','interaction','orth_interaction','late_given_good','late_given_wrong','late_only','late_only_orth','restored_interaction','restored_orth','restoration_difference','random_interaction','random_orth','random_difference')
metrics={key:stats(key) for key in keys}
# Gate is descriptive unless replicated across independent lifetime seeds.
src=metrics['source_pre_window'];birth=metrics['source_at_birth'];later=metrics['late_only_orth'];inter=metrics['orth_interaction'];rd=metrics['random_difference'];med=metrics['restoration_difference']
gates=dict(source_detected=(birth['lo']>0 or birth['hi']<0),source_equivalent=src['lo']>-.1 and src['hi']<.1,late_probe_detected=later['lo']>0,successor_interaction=inter['lo']>0,above_random=rd['lo']>0,input_restoration_attenuates=med['lo']>0)
out=pathlib.Path('succession');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(held))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,early_region=chosen[0]+1,early_tick=chosen[1]+1,late_region=late_r+1,late_tick=late_t+1,discovery_count=len(discover),validation_count=len(held),validation_divisors=len(set(x['m'] for x in held)),metrics=metrics,gates=gates,source_equivalence_margin=.1,trajectory={key:stats(key) for key in ('trajectory_source','trajectory_interaction','trajectory_numeric')},limitations=['early and late donors are candidate task directions, not independently established computations','later probe is an artificial fixed additive perturbation, not endogenous birth of a new computation','input restoration clamps only contribution inputs for one region at one tick, not all mediator paths','fixed terminal head applied to intermediate states; null does not prove erasure','pointwise intervals and one selected site; independent lifetime replication needed'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
