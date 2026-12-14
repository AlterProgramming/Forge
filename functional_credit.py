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
# Equal-query, equal-update-budget experiment. Dense natural is a separate reference.
from train import detach
import math
rng=np.random.default_rng(81214)
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
pool=np.unique(np.concatenate([data[x] for x in groups]),axis=0)
pool=pool[(pool[:,1]>=4)&(pool[:,1]<256)&(pool[:,0]>=0)]
divs=np.unique(pool[:,1]);rng.shuffle(divs);split=len(divs)//2
def pick(ds,n):
    p=pool[np.isin(pool[:,1],ds)].copy();rng.shuffle(p);return p[:n]
discover=pick(divs[:split],24);valid=pick(divs[split:],64)
assert len(discover)==24 and len(valid)==64
trainpool=data['train'][~np.isin(data['train'][:,1],divs[split:])]
assert len(trainpool)>=64
train=trainpool[rng.choice(len(trainpool),256,replace=len(trainpool)<256)]
REG=('W','b','V','c','R','rb','A','ab')
conditions=('credit_top3','protect_top3','activity_top3','random_top3','natural_dense')
steps=(0,32,64,128,256)
def bind(net):
    global m,g,W,b,V,c,R,rb,A,ab
    m=net;g=m.generator
    W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
def loss(out,p):
    with torch.no_grad():return float(F.binary_cross_entropy_with_logits(logits(out),target(*map(int,p))))
def credits(p,st,base,sham=False):
    l0=loss(base,p);z=tape(base)[0];rows=[]
    for r in range(6):
        cut=run(p,st,8,region=r)
        cr=loss(cut,p)-l0
        row=dict(region=r+1,credit=cr,numeric=float(np.linalg.norm(tape(cut)[8][33:]-tape(base)[8][33:])),base_loss=l0,base_correct=int(pred(logits(base))==int(p[0])%int(p[1])),input_norm=float(np.linalg.norm(z[:,r,14:])))
        if sham:
            rr=np.random.default_rng(np.random.SeedSequence([int(p[0]),int(p[1]),r,92]))
            v=rr.normal(size=(105,12)).astype(np.float32)
            v*=np.linalg.norm(z[:,r,14:],axis=1,keepdims=True)/(np.linalg.norm(v,axis=1,keepdims=True)+1e-12)
            patch=np.zeros_like(zero);patch[:,r,14:]=v
            row['random_credit']=loss(run(p,st,9,patch,r),p)-l0
        rows.append(row)
    return rows
bind(model())
disc=[]
for p in discover:
    st=state('fresh');base=run(p,st)
    disc+=credits(p,st,base,True)
regionmeans=[float(np.mean([x['credit'] for x in disc if x['region']==r])) for r in range(1,7)]
chosen=int(np.argmax(regionmeans))+1
print('DISCOVERY',json.dumps(dict(candidate=chosen,means=regionmeans)),flush=True)
def snapshot(net,condition,step):
    bind(net);rows=[]
    for p in valid:
        st=state('fresh');base=run(p,st)
        for x in credits(p,st,base,True):
            rows.append(dict(condition=condition,step=step,n=int(p[0]),m=int(p[1]),**x))
    return rows
def new():
    net=model()
    mom={k:[v.clone() for v in vs] for k,vs in q['mom'].items()}
    opt=torch.optim.Adam(net.head.parameters(),lr=.0003);opt.load_state_dict(copy.deepcopy(q['optimizer']))
    st=copy.deepcopy(q['runtime']);cnt=q['cnt'].clone()
    return net,mom,opt,st,cnt
allrows=[];audits=[];counts={};trainlogs=[];costs={}
for condition in conditions:
    net,mom,opt,st,cnt=new();bind(net);initial=cnt.clone()
    allrows+=snapshot(net,condition,0)
    import time
    begin=time.perf_counter();probe_seconds=0.;base_queries=0;counterfactual_queries=0
    for i,p in enumerate(train,1):
        n,d=map(int,p);bind(net)
        # All arms pay for the same pre-update audit. No test labels used.
        start=time.perf_counter()
        saved=copy.deepcopy(st);base=run(p,saved)
        obs=credits(p,saved,base)
        base_queries+=1;counterfactual_queries+=6
        probe_seconds+=time.perf_counter()-start
        draw,ex=randoms(8202,st['clock'],False)
        z,st,drive=net.step(encode(n,d),st,packet(0),draw,ex,-1.,False)
        assert np.allclose(z.detach().numpy(),logits(base).numpy(),rtol=1e-5,atol=1e-5), (condition,i)
        l=F.binary_cross_entropy_with_logits(z,target(n,d))
        net.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        with torch.no_grad():
            proposal=st['phase']+src['alpha']*src['scale']*drive
            natural=proposal>=1
            st['phase']=proposal-natural.float()
            cr=np.asarray([x['credit'] for x in obs])
            dd=drive.detach().numpy().reshape(-1)
            # Same deterministic random permutation as tie breaker across arms.
            prng=np.random.default_rng(np.random.SeedSequence([i,731]))
            perm=prng.permutation(6)
            if condition=='credit_top3':ranked=perm[np.argsort(-cr[perm],kind='stable')]
            elif condition=='protect_top3':ranked=perm[np.argsort(cr[perm],kind='stable')]
            elif condition=='activity_top3':ranked=perm[np.argsort(-dd[perm],kind='stable')]
            else:ranked=perm
            if condition=='natural_dense':
                due=natural
            else:
                due=torch.zeros_like(natural,dtype=torch.bool)
                due.reshape(-1)[torch.from_numpy(ranked[:3])]=True
                assert int(due.sum())==3
            cnt+=due.long()
            for r in range(6):
                audits.append(dict(condition=condition,step=i,drive=float(dd[r]),due=int(due.reshape(-1)[r]),**obs[r]))
            for name in REG:
                par=getattr(net,name);ma,sq=mom[name]
                for j in due.reshape(-1).nonzero().flatten().tolist():
                    gg=par.grad[j];ma[j].mul_(.9).add_(gg,alpha=.1);sq[j].mul_(.999).addcmul_(gg,gg,value=.001)
                    t=int(cnt.reshape(-1)[j]);den=sq[j].sqrt()/math.sqrt(1-.999**t)+1e-8
                    par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))
            opt.step()
        st=detach(st)
        trainlogs.append(dict(condition=condition,step=i,loss=float(l.detach()),updates=int(due.sum()),correct=int(pred(z.detach())==n%d)))
        if i in steps[1:]:
            allrows+=snapshot(net,condition,i)
            print('PROGRESS',condition,i,flush=True)
    counts[condition]=(cnt-initial).reshape(-1).tolist()
    costs[condition]=dict(training_probe_baselines=base_queries,training_counterfactuals=counterfactual_queries,training_forward_backward=len(train),validation_probe_calls=len(steps)*len(valid)*13,probe_seconds=probe_seconds,elapsed_including_validation=time.perf_counter()-begin)
for c0 in conditions[:-1]:assert sum(counts[c0])==768
# Cluster bootstrap over validation divisors, same held-out input/region pairs.
def boot(v,ds):
    v=np.asarray(v,float);ds=np.asarray(ds);blocks=[v[ds==d] for d in np.unique(ds)]
    rr=np.random.default_rng(902);samples=[]
    for _ in range(2000):
        ii=rr.integers(len(blocks),size=len(blocks));a=np.concatenate([blocks[i] for i in ii],axis=0);samples.append(a.mean(axis=0))
    return dict(mean=v.mean(axis=0).tolist(),lo=np.quantile(samples,.025,axis=0).tolist(),hi=np.quantile(samples,.975,axis=0).tolist())
lookup={(x['condition'],x['step'],x['n'],x['m'],x['region']):x for x in allrows}
def report():
    out=[]
    for cond in conditions:
        for scope in ('all','candidate'):
            old=[x for x in allrows if x['condition']==cond and x['step']==0 and (scope=='all' or x['region']==chosen)]
            ds=[x['m'] for x in old]
            b0=np.array([x['credit'] for x in old]);good=b0>.05;bad=b0<-.05
            for step in steps:
                now=[lookup[cond,step,x['n'],x['m'],x['region']] for x in old]
                a=np.array([x['credit'] for x in now]);rand=np.array([x['random_credit'] for x in now])
                row=dict(condition=cond,scope=scope,step=step,count=len(now),initial_positive=int(good.sum()),initial_negative=int(bad.sum()),credit=boot(a,ds),credit_minus_random=boot(a-rand,ds),paired_change=boot(a-b0,ds),positive_fraction=float(np.mean(a>.05)),positive_retention=float(np.mean(a[good]>.05)) if good.any() else None,negative_retention=float(np.mean(a[bad]<-.05)) if bad.any() else None,base_loss=float(np.mean([x['base_loss'] for x in now])),exact=float(np.mean([x['base_correct'] for x in now])))
                if cond!='random_top3':
                    control=np.array([lookup['random_top3',step,x['n'],x['m'],x['region']]['credit'] for x in old])
                    row['paired_vs_random']=boot(a-control,ds)
                    if good.any():row['positive_retention_vs_random']=boot((a[good]>.05).astype(float)-(control[good]>.05).astype(float),np.asarray(ds)[good])
                out.append(row)
    return out
schedule={}
for cond in conditions:
    a=[x for x in audits if x['condition']==cond]
    schedule[cond]=dict(updates=sum(x['due'] for x in a),positive=sum(x['credit']>.05 for x in a),negative=sum(x['credit']<-.05 for x in a),near_zero=sum(abs(x['credit'])<=.05 for x in a),selected_credit=float(np.mean([x['credit'] for x in a if x['due']])),unselected_credit=float(np.mean([x['credit'] for x in a if not x['due']])) if any(not x['due'] for x in a) else None,positive_update_fraction=float(np.mean([x['due'] for x in a if x['credit']>.05])) if any(x['credit']>.05 for x in a) else None,negative_update_fraction=float(np.mean([x['due'] for x in a if x['credit']<-.05])) if any(x['credit']<-.05 for x in a) else None)
out=pathlib.Path('functional_credit');out.mkdir(exist_ok=True)
for name,v in [('discovery',disc),('validation',allrows),('scheduler_audit',audits),('training',trainlogs)]:(out/(name+'.json')).write_text(json.dumps(v))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,training_steps=len(train),validation_problems=len(valid),candidate_region=chosen,conditions=list(conditions),update_counts=counts,costs=costs,scheduler=schedule,validation=report(),limitations=['whole-example receiving-channel ablation is a coarse dependency proxy, not identified computation identity','not all communication paths removed; shared generator remains intact','random perturbations matched per-tick input norm, not downstream state change','credit depends on training labels and six extra forward queries per example','four sparse arms match region updates; dense natural does not','scratch continuation disables oracle and archive; fixed heldout divisors and no independent-seed replication','bootstrap clustered by divisor, exploratory pointwise comparisons'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
