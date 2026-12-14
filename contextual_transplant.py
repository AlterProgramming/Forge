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
            if mode==10 and r==region and at<=t<at+8:
                z[14:]=donor[t,r,14:]
            elif mode==11 and r==region and at<=t<at+8:
                z[14:]=0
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
# Native-message transplantation with matched recipient context.
rng=np.random.default_rng(20261215)
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
pool=np.unique(np.concatenate([data[x] for x in groups]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)]
rng.shuffle(ds);split=len(ds)//2
assert len(ds)>=12
def makecases(divs,count,seed):
    rr=np.random.default_rng(seed);out=[]
    for i in range(count):
        d=int(divs[i%len(divs)])
        a,b=map(int,rr.choice(d,2,replace=False))
        q0=int(rr.integers(1,9))
        qs=[int(v) for v in range(1,9) if v!=q0]
        out.append(dict(id=i,m=d,a=a,b=b,q=q0,donor_q=qs))
    return out
disc=makecases(ds[:split],24,201);held=makecases(ds[split:],96,202)
assert not set(x['m'] for x in disc)&set(x['m'] for x in held)
sites=[(r,t) for t in (10,20,35,60,80) for r in range(6)]
def vec(r,d):return target(int(r),int(d)).detach().numpy().reshape(-1).astype(float)
def logit(out):return logits(out).numpy().reshape(-1).astype(float)
def contrast(z,a,b,d):
    v=vec(a,d)-vec(b,d);return float(z@v/np.abs(v).sum())
def loss(out,p):
    with torch.no_grad():return float(F.binary_cross_entropy_with_logits(logits(out),target(*map(int,p))))
def prepare(x):
    d,a,b,q0=[x[k] for k in ('m','a','b','q')]
    st=state('fresh');p=(q0*d+a,d);base=run(p,st)
    donors=[(q1,run((q1*d+a,d),st),run((q1*d+b,d),st)) for q1 in x['donor_q']]
    return st,p,base,donors
def select(base,donors,r,t):
    bz=tape(base)[0];bc=tape(base)[6];idx=slice(t,t+8)
    local=bz[idx,r,10:14]
    msg=bz[idx,r,14:]
    candidates=[]
    for q1,a,b in donors:
        az,bzz=tape(a)[0],tape(b)[0]
        ac,bcc=tape(a)[6],tape(b)[6]
        # No readout, loss, or correctness used to select donor.
        da=float(np.linalg.norm(az[idx,r,14:]-msg));db=float(np.linalg.norm(bzz[idx,r,14:]-msg))
        if min(da,db)<1e-7:continue
        context=float((np.linalg.norm(az[idx,r,10:14]-local)+np.linalg.norm(bzz[idx,r,10:14]-local))/(2*(np.linalg.norm(local)+1e-6)))
        route=float(.5*(np.mean(ac[idx,r]!=bc[idx,r])+np.mean(bcc[idx,r]!=bc[idx,r])))
        imbalance=abs(da-db)/(da+db)
        dist=float((da+db)/(2*(np.linalg.norm(msg)+1e-6)))
        score=context+route+imbalance+0.25*dist
        candidates.append(dict(q=q1,a=a,b=b,score=score,context=context,route=route,imbalance=imbalance,da=da,db=db))
    candidates.sort(key=lambda x:x['score'])
    return candidates
def evaluate(x,prep,r,t,c,full=False):
    st,p,base,donors=prep;d,a,b=x['m'],x['a'],x['b'];idx=slice(t,t+8)
    bz=tape(base)[0];az=tape(c['a'])[0];wz=tape(c['b'])[0]
    good=run(p,st,10,az,r,at=t);wrong=run(p,st,10,wz,r,at=t)
    # No scaling of native donor messages. Sham directions matched in each tick's input norm.
    rr=np.random.default_rng(np.random.SeedSequence([x['id'],d,r,t,c['q'],703]))
    rand=rr.normal(size=(8,12)).astype(np.float32)
    rand/=np.linalg.norm(rand,axis=1,keepdims=True)+1e-12
    random_out=[]
    for zz in (az,wz):
        patch=bz.copy()
        mag=np.linalg.norm(zz[idx,r,14:]-bz[idx,r,14:],axis=1,keepdims=True)
        patch[idx,r,14:]+=rand*mag
        random_out.append(run(p,st,10,patch,r,at=t))
    z0,zg,zw,zra,zrb=map(logit,(base,good,wrong,*random_out))
    dg=contrast(zg-z0,a,b,d);dw=contrast(zw-z0,a,b,d)
    diff=dg-dw;rdiff=contrast(zra-zrb,a,b,d)
    row=dict(q_donor=c['q'],context=c['context'],route_mismatch=c['route'],norm_imbalance=c['imbalance'],compatibility=c['score'],good_distance=c['da'],wrong_distance=c['db'],good_effect=dg,wrong_effect=dw,identity=diff,random_identity=rdiff,identity_minus_random=diff-rdiff,good_loss=loss(good,p),wrong_loss=loss(wrong,p),base_loss=loss(base,p),base_correct=int(pred(logits(base))==a),good_correct=int(pred(logits(good))==a),wrong_correct=int(pred(logits(wrong))==a),wrong_donor_exact=int(pred(logits(wrong))==b),base_foil_exact=int(pred(logits(base))==b),numeric=float(.5*(np.linalg.norm(zg-z0)+np.linalg.norm(zw-z0))))
    if full:
        native=run(p,st,10,bz,r,at=t)
        assert same(native,base), 'native replay changed baseline'
        cut=run(p,st,11,region=r,at=t)
        row['ablation_damage']=loss(cut,p)-loss(base,p)
        row['good_recovery']=loss(cut,p)-loss(good,p)
        row['wrong_recovery']=loss(cut,p)-loss(wrong,p)
        row['same_vs_wrong_recovery']=row['good_recovery']-row['wrong_recovery']
        # Single-tick transplant for duration sensitivity, no selection on validation.
        single_good=run(p,st,4,az,r,at=t);single_wrong=run(p,st,4,wz,r,at=t)
        row['single_identity']=contrast(logit(single_good)-logit(single_wrong),a,b,d)
        # Native message with a different context but same arithmetic label vs wrong label.
        row['good_absolute_distance']=float(np.linalg.norm(zg-z0))
        row['wrong_absolute_distance']=float(np.linalg.norm(zw-z0))
    return row
def trial(x,prep,r,t,full=False):
    st,p,base,donors=prep
    opts=select(base,donors,r,t)
    if len(opts)<2:return None
    near=evaluate(x,prep,r,t,opts[0],full)
    out=dict(id=x['id'],m=x['m'],a=x['a'],b=x['b'],region=r+1,tick=t+1,**near)
    if full:
        far=evaluate(x,prep,r,t,opts[-1],True)
        out.update({('far_'+key):value for key,value in far.items()})
        out['near_far_identity']=near['identity']-far['identity']
        out['near_far_correct']=near['good_correct']-far['good_correct']
        out['near_far_sham_adjusted']=near['identity_minus_random']-far['identity_minus_random']
        out['identity_exact']=near['good_correct']-near['wrong_correct']
        out['wrong_target_gain']=near['wrong_donor_exact']-near['base_foil_exact']
    return out
rows=[]
for x in disc:
    prep=prepare(x)
    for r,t in sites:
        v=trial(x,prep,r,t)
        if v is not None:rows.append(v)
def rank(site):
    xs=[v for v in rows if (v['region'],v['tick'])==(site[0]+1,site[1]+1)]
    return float(np.mean([v['identity_minus_random'] for v in xs])) if len(xs)>=12 else -1e30
ranked=sorted(sites,key=rank,reverse=True);chosen=ranked[0]
assert rank(chosen)>-1e29
print('DISCOVERY',json.dumps(dict(chosen=[chosen[0]+1,chosen[1]+1],rank=[dict(region=r+1,tick=t+1,score=rank((r,t))) for r,t in ranked])),flush=True)
valid=[]
for x in held:
    v=trial(x,prepare(x),*chosen,True)
    if v is not None:valid.append(v)
assert len(valid)>=48
def boot(key):
    a=np.asarray([x[key] for x in valid],float);d=np.array([x['m'] for x in valid]);blocks=[a[d==v] for v in np.unique(d)]
    rr=np.random.default_rng(201);samples=[]
    for _ in range(3000):
        ids=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(samples,.025)),hi=float(np.quantile(samples,.975)))
keys=[k for k in valid[0] if k not in ('id','m','a','b','region','tick','q_donor','far_q_donor')]
metrics={k:boot(k) for k in keys}
gates={k:metrics[k]['lo']>0 for k in ('identity','identity_minus_random','same_vs_wrong_recovery','near_far_sham_adjusted','identity_exact','wrong_target_gain')}
out=pathlib.Path('contextual_transplant');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(valid))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,native_replay_exact=True,chosen_region=chosen[0]+1,chosen_tick=chosen[1]+1,window=8,discovery_count=len(disc),validation_count=len(valid),validation_divisors=len(set(x['m'] for x in valid)),metrics=metrics,gates=gates,limitations=['native incoming messages are replaced for eight ticks, but donor and recipient may still be incompatible across unpatched pathways','same divisor and matched donor quotient, different recipient quotient; synthetic divisors held out from discovery, not certified unseen during parent training','nearest and farthest selected on local input, routing, displacement and imbalance, not task loss; compatibility is a composite proxy','natural donor differences not scaled; random directions matched individually by per-tick input norm, not downstream effect','native replay is instrumentation check not evidence of recovery or semantic transfer','one selected site per lifetime, exploratory pointwise intervals; task-relative message identity is not yet computational composition'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
