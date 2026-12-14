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
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,mode,donor,region,impulse,at):')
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
def run(pair,st,mode=0,donor=zero,region=0,impulse=0.001,at=20):
    return probe(*inputs(pair,st),mode,donor,region,np.float32(impulse),at)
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
# A matched, finite intervention, not a claim of an identified algorithm.
rng=np.random.default_rng(20261214)
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
pool=np.unique(np.concatenate([data[x] for x in groups]),axis=0)
pool=pool[(pool[:,1]>=4)&(pool[:,1]<256)&(pool[:,0]>=0)]
divs=np.unique(pool[:,1]);rng.shuffle(divs); split=len(divs)//2
def choose(ds,count):
    valid=pool[np.isin(pool[:,1],ds)]
    rng.shuffle(valid)
    # Distinct recipients; fixed split by modulus and no fitting on test.
    return valid[:count]
discovery=choose(divs[:split],24)
validation=choose(divs[split:],48)
assert len(discovery)==24 and len(validation)==48
sites=[(r,t) for t in (10,35,60,80) for r in range(6)]
lags=(0,1,2,4,8,16,24)
def tick_logits(out):
    s=tape(out)[8][33:].reshape(105,24)
    with torch.no_grad():return m.head(torch.from_numpy(s)).numpy()
def bits(n,d):return target(int(n),int(d)).detach().numpy().reshape(-1)
def align(out,ref,n,d,alt):
    # Difference in binary log likelihood for target versus foil; normalization by changed bits.
    v=bits(n,d)-bits(alt,d)
    assert np.any(v)
    return (tick_logits(out)-tick_logits(ref))@v/np.abs(v).sum()
def prepare(p):
    n,d=map(int,p);r=n%d;alt=r+1 if r<d-1 else r-1
    # Distinct divisor, matched quotient and adjacent alternate remainder.
    dm=d+1; quotient=max(1,n//d);dn=quotient*dm+r;wn=quotient*dm+alt
    st=state('fresh');base=run(p,st)
    good=run((dn,dm),st);bad=run((wn,dm),st)
    return st,base,good,bad,alt
def patched(p,prepared,r,t):
    st,base,good,bad,alt=prepared
    b=tape(base)[0];a=tape(good)[0][t,r,14:]-b[t,r,14:];w=tape(bad)[0][t,r,14:]-b[t,r,14:]
    na=float(np.linalg.norm(a));nw=float(np.linalg.norm(w));scale=min(na,nw)
    if scale<1e-7:return None
    vectors=[a*(scale/na),w*(scale/nw),-a*(scale/na)]
    outs=[]
    for v in vectors:
        z=b.copy();z[t,r,14:]+=v
        outs.append(run(p,st,4,z,r,at=t))
    return outs,scale
def nextstate(st,out):
    # Rebuild runtime from the exact forward tuple; clocks preserve rhythm.
    v=copy.deepcopy(st)
    for idx,key in [(0,'s'),(1,'h'),(2,'hist'),(3,'age'),(4,'avg'),(5,'last'),(6,'net'),(10,'cooldown'),(11,'special_memory'),(12,'special_mailbox')]:
        v[key]=torch.from_numpy(out[idx].copy())
    v['last']=v['last'].reshape(6,1,12);v['clock']+=105
    return v
def trial(p,prepared,r,t,follow=False):
    patch=patched(p,prepared,r,t)
    if patch is None:return None
    outs,scale=patch;st,base,good,bad,alt=prepared;n,d=map(int,p)
    a,w,neg=[align(o,base,n,d,alt) for o in outs]
    idx=np.array(lags)+t
    rec=dict(n=n,m=d,region=r,tick=t+1,scale=scale,good=a[idx].tolist(),wrong=w[idx].tolist(),negative=neg[idx].tolist(),contrast=(a-w)[idx].tolist(),endpoint=float(a[-1]-w[-1]),good_final=float(a[-1]),wrong_final=float(w[-1]),base_correct=int(pred(logits(base))==n%d),good_correct=int(pred(logits(outs[0]))==n%d),wrong_correct=int(pred(logits(outs[1]))==n%d))
    if follow:
        # A new problem arrives. Contrast same versus different remainder.
        newn=n+3*d;other=newn+(alt-n%d)
        for name,p2,foil in [('same',(newn,d),other),('different',(other,d),newn)]:
            ref=run(p2,nextstate(st,base))
            followouts=[run(p2,nextstate(st,o)) for o in outs[:2]]
            g,w=[align(o,ref,*p2,foil) for o in followouts]
            rec['follow_'+name]=(g-w)[[0,1,2,4,8,16,32,64,104]].tolist()
    return rec
rows=[]
for p in discovery:
    prep=prepare(p)
    for r,t in sites:
        x=trial(p,prep,r,t)
        if x is not None:rows.append(x)
# Select site by discovery only; require both early and late signed contrasts, not state distance.
def score_site(r,t):
    xs=[x for x in rows if x['region']==r and x['tick']==t+1]
    return float(np.mean([np.mean(x['contrast'][3:6]) for x in xs])) if len(xs)>=12 else -1e30
rank=sorted(sites,key=lambda s:score_site(*s),reverse=True);chosen=rank[0]
print('DISCOVERY',json.dumps(dict(chosen=chosen,score=score_site(*chosen),rank=[dict(region=r,tick=t+1,score=score_site(r,t)) for r,t in rank])),flush=True)
held=[]
for p in validation:
    x=trial(p,prepare(p),*chosen,follow=True)
    if x is not None:held.append(x)
assert len(held)>=24
# Bootstrap by distinct divisor (clustered), not interventions or ticks.
def stats(x,key):
    a=np.asarray([r[key] for r in x],float)
    ds=sorted(set(r['m'] for r in x));blocks=[a[[i for i,r in enumerate(x) if r['m']==d]] for d in ds]
    rr=np.random.default_rng(901);samples=[]
    for _ in range(2000):
        ii=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ii]).mean(axis=0))
    return dict(mean=a.mean(axis=0).tolist(),lo=np.quantile(samples,.025,axis=0).tolist(),hi=np.quantile(samples,.975,axis=0).tolist())
# Analyze archived impulse trajectories, distinct from semantic intervention.
old=json.loads(pathlib.Path('old_lineage.json').read_text())
lag_ids=[0,1,2,4,8,16,32,64,84]
lineage=[]
for row in old:
    a=np.asarray(row['delta'],float)[20:];s=row['source'];on=a[:,s];off=np.linalg.norm(np.delete(a,s,axis=1),axis=1)
    lineage.append(dict(source=s,on=on[lag_ids].tolist(),off=off[lag_ids].tolist(),ratio=(off/(np.linalg.norm(a,axis=1)+1e-12))[lag_ids].tolist()))
out=pathlib.Path('computation_lifetime');out.mkdir(exist_ok=True)
for name,obj in [('discovery',rows),('validation',held),('lineage_summary_rows',lineage)]:
    (out/(name+'.json')).write_text(json.dumps(obj))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,discovery_count=len(discovery),validation_count=len(held),validation_divisors=len(set(x['m'] for x in held)),chosen_region=chosen[0]+1,chosen_tick=chosen[1]+1,discovery_score=score_site(*chosen),lags=list(lags),follow_ticks=[1,2,3,5,9,17,33,65,105],heldout={key:stats(held,key) for key in ('good','wrong','negative','contrast','endpoint','good_final','wrong_final','follow_same','follow_different','base_correct','good_correct','wrong_correct')},lineage=dict(count=len(lineage),lags=lag_ids,**{key:np.mean([x[key] for x in lineage],axis=0).tolist() for key in ('on','off','ratio')}),limitations=['fixed head at intermediate ticks is a diagnostic, not trained early readout','donor semantics are not proven computation identity','one discovery site per lifetime, independent recipient divisors, not independent checkpoints','synthetic cross-divisor donor inputs may differ in unmeasured ways','functional lifetime here is within and across examples, not age across training checkpoints','pointwise intervals exploratory; no multiplicity-adjusted birth/death claim'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
