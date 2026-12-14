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
# Audit existing scheduler with exact matched regional update counts.
from train import detach
import math
from collections import defaultdict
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
sites=[(r,t) for t in (10,35,60,80) for r in range(6)]
def bind(net):
    global m,g,W,b,V,c,R,rb,A,ab
    m=net;g=m.generator
    W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
def loss(out,p):
    with torch.no_grad():return float(F.binary_cross_entropy_with_logits(logits(out),target(*map(int,p))))
def credit(p,st,base,r,t,sham=False):
    z=tape(base)[0];live=z[t,r,14:].copy()
    if np.linalg.norm(live)<1e-7:return None
    repl=z.copy();repl[t,r,14:]=0
    ablated=run(p,st,4,repl,r,at=t)
    l0=loss(base,p);la=loss(ablated,p)
    result=dict(credit=la-l0,numeric=float(np.linalg.norm(tape(ablated)[8][33:]-tape(base)[8][33:])),base_loss=l0,base_correct=int(pred(logits(base))==int(p[0])%int(p[1])))
    if sham:
        rr=np.random.default_rng(np.random.SeedSequence([int(p[0]),int(p[1]),r,t,92]))
        v=rr.normal(size=12).astype(np.float32);v*=np.linalg.norm(live)/(np.linalg.norm(v)+1e-12)
        repl[t,r,14:]=live+v
        result['random_credit']=loss(run(p,st,4,repl,r,at=t),p)-l0
    return result
bind(model())
disc=[]
for p in discover:
    st=state('fresh');base=run(p,st)
    for r,t in sites:
        x=credit(p,st,base,r,t)
        if x is not None:disc.append(dict(region=r,tick=t,**x))
def rank(site):
    a=[v['credit'] for v in disc if (v['region'],v['tick'])==site]
    return float(np.mean(a)) if len(a)>=12 else -1e30
ranked=sorted(sites,key=rank,reverse=True);chosen=ranked[0];low=min([s for s in sites if rank(s)>-1e29],key=rank)
assert rank(chosen)>-1e29
print('DISCOVERY',json.dumps(dict(best=[chosen[0]+1,chosen[1]+1],low=[low[0]+1,low[1]+1],scores=[dict(region=r+1,tick=t+1,credit=rank((r,t))) for r,t in ranked])),flush=True)
def snapshot(net,condition,step):
    bind(net);rows=[]
    for p in valid:
        st=state('fresh');base=run(p,st)
        for role,(r,t) in [('candidate',chosen),('comparison',low)]:
            x=credit(p,st,base,r,t,True)
            if x is not None:rows.append(dict(condition=condition,step=step,role=role,n=int(p[0]),m=int(p[1]),**x))
    return rows
def new():
    net=model()
    mom={k:[v.clone() for v in vs] for k,vs in q['mom'].items()}
    opt=torch.optim.Adam(net.head.parameters(),lr=.0003);opt.load_state_dict(copy.deepcopy(q['optimizer']))
    st=copy.deepcopy(q['runtime']);cnt=q['cnt'].clone()
    return net,mom,opt,st,cnt
REG=('W','b','V','c','R','rb','A','ab')
allrows=[];audits=[];schedules=[];counts={};trainlogs=[]
for condition in ('natural','matched_shuffle'):
    net,mom,opt,st,cnt=new();bind(net);initial=cnt.clone()
    allrows+=snapshot(net,condition,0)
    for i,p in enumerate(train,1):
        n,d=map(int,p)
        # No label-bearing oracle, no archive use; deterministic greedy routing.
        draw,ex=randoms(8202,st['clock'],False)
        base=run(p,st) if condition=='natural' and i%4==0 else None
        saved=st
        z,st,drive=net.step(encode(n,d),st,packet(0),draw,ex,-1.,False)
        if base is not None:
            assert np.allclose(z.detach().numpy(),logits(base).numpy(),rtol=1e-5,atol=1e-5)
        l=F.binary_cross_entropy_with_logits(z,target(n,d))
        net.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        with torch.no_grad():
            proposal=st['phase']+src['alpha']*src['scale']*drive
            natural=proposal>=1
            st['phase']=proposal-natural.float()
            if condition=='natural':
                due=natural;schedules.append(due.reshape(-1).clone())
            else:
                mask=schedules[i-1].reshape(-1);prng=np.random.default_rng(np.random.SeedSequence([i,731]))
                due=mask[torch.from_numpy(prng.permutation(len(mask)))].reshape_as(natural)
            cnt+=due.long()
            if base is not None:
                for r in range(6):
                    obs=credit(p,saved,base,r,chosen[1])
                    if obs is not None:audits.append(dict(step=i,region=r+1,drive=float(drive.reshape(-1)[r]),due=int(due.reshape(-1)[r]),**obs))
            for name in REG:
                par=getattr(net,name);ma,sq=mom[name]
                for j in due.reshape(-1).nonzero().flatten().tolist():
                    gg=par.grad[j];ma[j].mul_(.9).add_(gg,alpha=.1);sq[j].mul_(.999).addcmul_(gg,gg,value=.001)
                    t=int(cnt.reshape(-1)[j]);den=sq[j].sqrt()/math.sqrt(1-.999**t)+1e-8
                    par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))
            opt.step()
        st=detach(st)
        trainlogs.append(dict(condition=condition,step=i,loss=float(l.detach()),updates=int(due.sum()),correct=int(pred(z.detach())==n%d)))
        if i in (32,64,128,256):
            allrows+=snapshot(net,condition,i)
    counts[condition]=(cnt-initial).reshape(-1).tolist()
assert sum(counts['natural'])==sum(counts['matched_shuffle'])
# Paired validation effects against exactly the same baseline operands.
def summary_rows():
    out=[]
    for cond in ('natural','matched_shuffle'):
        for role in ('candidate','comparison'):
            old={(r['n'],r['m']):r for r in allrows if r['condition']==cond and r['role']==role and r['step']==0}
            for step in (0,32,64,128,256):
                now=[r for r in allrows if r['condition']==cond and r['role']==role and r['step']==step and (r['n'],r['m']) in old]
                a=np.array([r['credit'] for r in now]);b0=np.array([old[(r['n'],r['m'])]['credit'] for r in now]);rand=np.array([r['random_credit'] for r in now])
                useful=b0>.05;bad=b0<-.05
                out.append(dict(condition=cond,role=role,step=step,count=len(now),credit=float(a.mean()),random_credit=float(rand.mean()),positive=float(np.mean(a>.05)),paired_change=float((a-b0).mean()),positive_retention=float(np.mean(a[useful]>.05)) if useful.any() else None,negative_retention=float(np.mean(a[bad]<-.05)) if bad.any() else None,initial_positive=int(useful.sum()),initial_negative=int(bad.sum()),base_loss=float(np.mean([r['base_loss'] for r in now])),exact=float(np.mean([r['base_correct'] for r in now]))))
    return out
def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None
centered=[]
for step in sorted(set(v['step'] for v in audits)):
    vals=[v for v in audits if v['step']==step]
    for v in vals:centered.append({k:v[k]-np.mean([x[k] for x in vals]) for k in ('credit','drive','due','numeric')})
schedule_audit=dict(count=len(audits),credit_drive=corr([x['credit'] for x in centered],[x['drive'] for x in centered]),credit_due=corr([x['credit'] for x in centered],[x['due'] for x in centered]),numeric_drive=corr([x['numeric'] for x in centered],[x['drive'] for x in centered]),by_sign={key:dict(n=len(v),drive=float(np.mean([x['drive'] for x in v])) if v else None,due=float(np.mean([x['due'] for x in v])) if v else None) for key,v in [('positive',[x for x in audits if x['credit']>.05]),('negative',[x for x in audits if x['credit']<-.05]),('near_zero',[x for x in audits if abs(x['credit'])<=.05])]})
out=pathlib.Path('selective_preservation');out.mkdir(exist_ok=True)
for name,v in [('discovery',disc),('validation',allrows),('scheduler_audit',audits),('training',trainlogs)]:(out/(name+'.json')).write_text(json.dumps(v))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,training_steps=256,validation_problems=len(valid),candidate=[chosen[0]+1,chosen[1]+1],comparison=[low[0]+1,low[1]+1],matched_updates=counts,scheduler=schedule_audit,validation=summary_rows(),limitations=['single-tick ablation credit is a proxy for a functional event, not an identified algorithm','one candidate selected on discovery divisors, evaluation on disjoint training divisors','matched shuffle preserves per-example regional update count but changes allocation, head updates identical in number','scratch training disables oracle and archive and uses no boundary reset; not an exact parent continuation','descriptive estimates, no independent-seed replication; causal credit of scheduler not established from correlation'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
