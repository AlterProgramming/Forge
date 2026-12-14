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
            if mode==8 and r==region:
                z[14:]=0
            elif mode==9 and r==region:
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
# Frozen relative-shift equivariance audit. No parameter or decoder fitting.
rng=np.random.default_rng(20261214)
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
pool=np.unique(np.concatenate([data[x] for x in groups]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)]
assert len(ds)>=12
rng.shuffle(ds);split=len(ds)//2
def cases(divs,count,seed):
    rr=np.random.default_rng(seed);out=[]
    for i in range(count):
        d=int(divs[i%len(divs)])
        # Two distinct quotient contexts; same donor pair used at both offsets.
        a,b,c=map(int,rr.choice(d,3,replace=False))
        offsets=[k for k in range(1,d) if (b+k)%d not in (a,b,c) and (c+k)%d not in (a,b,c)]
        if len(offsets)<2:
            offsets=list(range(1,d))
        k1,k2=map(int,rr.choice(offsets,2,replace=False))
        q0,q1=map(int,rr.choice(np.arange(1,8),2,replace=False))
        out.append(dict(id=i,m=d,a=a,b=b,c=c,k1=k1,k2=k2,q0=q0,q1=q1))
    return out
disc=cases(ds[:split],24,919);held=cases(ds[split:],96,920)
assert not set(x['m'] for x in disc)&set(x['m'] for x in held)
sites=[(r,t) for t in (10,20,35,60,80) for r in range(6)]
def vec(r,d):return target(int(r),int(d)).detach().numpy().reshape(-1).astype(float)
def logit(out):return logits(out).numpy().reshape(-1).astype(float)
def signed(delta,y,foil,d):
    v=vec(y,d)-vec(foil,d)
    n=np.abs(v).sum()
    return float(delta@v/n) if n else 0.
def unit(x):return x/(np.linalg.norm(x)+1e-12)
def prepare(x):
    d,a,b,c,k1,k2,q0,q1=[x[k] for k in ('m','a','b','c','k1','k2','q0','q1')]
    st=state('fresh')
    donor=[run((q0*d+y,d),st) for y in (a,b,c)]
    rec=[(q1*d+a+k,d) for k in (k1,k2)]
    base=[run(p,st) for p in rec]
    return st,donor,rec,base
def trial(x,prep,r,t,full=False):
    d,a,b,c,k1,k2=[x[k] for k in ('m','a','b','c','k1','k2')]
    st,donor,rec,base=prep
    z=[tape(o)[0][t,r,14:].copy() for o in donor]
    v=z[1]-z[0];w=z[2]-z[0]
    nv,nw=map(float,(np.linalg.norm(v),np.linalg.norm(w)))
    if min(nv,nw)<1e-7:return None
    scale=.5*min(nv,nw)
    v=unit(v)*scale;w=unit(w)*scale
    rr=np.random.default_rng(np.random.SeedSequence([x['id'],d,r,t,713]))
    rand=unit(rr.normal(size=12).astype(np.float32))*scale
    def pert(p,o,dv):
        patch=tape(o)[0].copy();patch[t,r,14:]+=dv
        po=run(p,st,4,patch,r,at=t)
        return logit(po)-logit(o),po
    dv=[];dw=[];dr=[];outs=[]
    for p,o in zip(rec,base):
        change,po=pert(p,o,v);dv.append(change);outs.append(po)
        dw.append(pert(p,o,w)[0]);dr.append(pert(p,o,rand)[0])
    y=[(b+k)%d for k in (k1,k2)];f=[(c+k)%d for k in (k1,k2)]
    old=[(a+k)%d for k in (k1,k2)]
    # Crossed offset labels: same donor delta, different recipient context.
    def crossed(deltas,ys):
        return .5*(signed(deltas[0],ys[0],ys[1],d)+signed(deltas[1],ys[1],ys[0],d))
    # Crossed donor identity: two different donor differences, same recipient.
    ident=.5*sum(signed(vv-ww,yy,ff,d) for vv,ww,yy,ff in zip(dv,dw,y,f))
    shift=float(np.mean([signed(vv,yy,oo,d) for vv,yy,oo in zip(dv,y,old)]))
    # Compare translated prediction against copying unshifted donor remainder.
    copyvalid=[i for i in range(2) if y[i]!=b]
    copycontrast=float(np.mean([signed(dv[i],y[i],b,d) for i in copyvalid]))
    randomshift=float(np.mean([signed(vv,yy,oo,d) for vv,yy,oo in zip(dr,y,old)]))
    row=dict(**x,region=r+1,tick=t+1,scale=scale,offset_specific=crossed(dv,y),offset_random=crossed(dr,y),offset_wrong=crossed(dw,y),offset_control_difference=crossed(dv,y)-crossed(dr,y),donor_specific=ident,shift=shift,random_shift=randomshift,shift_vs_random=shift-randomshift,shift_vs_copy=copycontrast,wrong_own_offset=crossed(dw,f),base_exact=float(np.mean([pred(logits(o))==yy for o,yy in zip(base,old)])),counterfactual_exact=float(np.mean([pred(logits(o))==yy for o,yy in zip(outs,y)])),base_target_exact=float(np.mean([pred(logits(o))==yy for o,yy in zip(base,y)])),copy_exact=float(np.mean([pred(logits(o))==b for o in outs])))
    if full:
        # Opposite direction tests signed modular shift. Also measure zero-offset control.
        neg=[pert(p,o,-v)[0] for p,o in zip(rec,base)]
        inverse=[(2*a-b+k)%d for k in (k1,k2)]
        row['inverse_shift']=float(np.mean([signed(dd,yy,oo,d) for dd,yy,oo in zip(neg,inverse,old)]))
        p0=(x['q1']*d+a,d);base0=run(p0,st)
        dv0,po0=pert(p0,base0,v)
        row['zero_offset_shift']=signed(dv0,b,a,d)
        row['zero_offset_exact']=int(pred(logits(po0))==b)
        row['zero_offset_base_exact']=int(pred(logits(base0))==b)
        # Continuous signed evidence, separate from exact decoding.
        row['numeric_change']=float(np.mean([np.linalg.norm(vv) for vv in dv]))
    return row
rows=[]
for x in disc:
    p=prepare(x)
    for r,t in sites:
        y=trial(x,p,r,t)
        if y is not None:rows.append(y)
def rank(s):
    a=[x for x in rows if (x['region'],x['tick'])==(s[0]+1,s[1]+1)]
    if len(a)<12:return -1e30
    return float(np.mean([x['offset_control_difference']+x['donor_specific']+x['shift_vs_copy'] for x in a])/3)
ordered=sorted(sites,key=rank,reverse=True);chosen=ordered[0]
assert rank(chosen)>-1e29
print('DISCOVERY',json.dumps(dict(chosen=[chosen[0]+1,chosen[1]+1],rank=[dict(region=r+1,tick=t+1,score=rank((r,t))) for r,t in ordered])),flush=True)
valid=[]
for x in held:
    y=trial(x,prepare(x),*chosen,True)
    if y is not None:valid.append(y)
assert len(valid)>=48
def boot(key):
    a=np.asarray([x[key] for x in valid],float);d=np.array([x['m'] for x in valid])
    blocks=[a[d==i] for i in np.unique(d)];rr=np.random.default_rng(919);draw=[]
    for _ in range(3000):
        ids=rr.integers(len(blocks),size=len(blocks));draw.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(draw,.025)),hi=float(np.quantile(draw,.975)))
keys=('offset_specific','offset_random','offset_wrong','offset_control_difference','donor_specific','shift','random_shift','shift_vs_random','shift_vs_copy','wrong_own_offset','base_exact','counterfactual_exact','base_target_exact','copy_exact','inverse_shift','zero_offset_shift','zero_offset_exact','zero_offset_base_exact','numeric_change','scale')
metrics={k:boot(k) for k in keys}
for x in valid:x['exact_gain']=x['counterfactual_exact']-x['base_target_exact']
metrics['exact_gain']=boot('exact_gain')
gates={k:metrics[k]['lo']>0 for k in ('offset_specific','offset_control_difference','donor_specific','shift_vs_random','shift_vs_copy','exact_gain')}
out=pathlib.Path('algebraic_dependency');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(valid))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,chosen_region=chosen[0]+1,chosen_tick=chosen[1]+1,discovery_count=len(disc),validation_count=len(valid),validation_divisors=len(set(x['m'] for x in valid)),discovery_divisors=len(set(x['m'] for x in disc)),metrics=metrics,gates=gates,limitations=['synthetic divisor-disjoint discovery/validation, not certified unseen during parent training','recipient receives n+k as one operand, not independent n and k; this tests relative-shift equivariance, not acquired successor algorithm','single-tick difference of natural incoming representations, scaled to match magnitude; no injected ground-truth intermediate or fitted decoder','same donor difference tested at two offsets; random vector matched in input norm, not downstream distribution','bit-logit contrasts may reflect encoding geometry rather than modular arithmetic; exact target shift is a separate metric','one selected site per frozen checkpoint and exploratory clustered pointwise intervals; independent replication needed'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
