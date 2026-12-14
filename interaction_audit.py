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
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,mode,donor,region,impulse):')
once('inp[10:34]=public.reshape(24)/f(4);','inp[10:34]=public.reshape(24)/f(4) if mode!=1 and mode!=3 else np.zeros(24,np.float32);')
once('z[22:26]=remote[t,r,choice]','''z[22:26]=remote[t,r,choice]
            if mode==1 or mode==3:
                z[14:]=0
            elif mode==2:
                z[14:]=donor[t,r,14:]
            elif mode==4 and t==20 and r==region:
                z[14:]=donor[t,r,14:]
            elif mode==5 and t==20 and r==region:
                z[10:14]=donor[t,r,10:14]
            elif mode==6 and t==20 and r==region:
                z[10:]=donor[t,r,10:]
            if mode==3:
                z[10:14]=s[(r+5)%6]''')
once('sn[r]=f(.99)*s[r]+live','sn[r]=f(.99)*(s[(r+5)%6] if mode==3 else s[r])+live')
once('        S[t+33]=sn','''        if mode==7 and t==20:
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
def run(pair,st,mode=0,donor=zero,region=0,impulse=0.001):
    return probe(*inputs(pair,st),mode,donor,region,np.float32(impulse))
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
groups=('seen_pairs','unseen_divisors','larger_n','larger_m')
rng=np.random.default_rng(801)
rows=[];lineage=[];period=[];recomb=[]
for group in groups:
    pairs=data[group][rng.permutation(len(data[group]))[:32]]
    for i,p in enumerate(pairs):
        donor_pair=pairs[(i+1)%len(pairs)]
        for context in ('fresh','carried'):
            st=state(context);base=run(p,st);donor=run(donor_pair,st);z=tape(donor)[0];basez=logits(base);r=int(p[0])%int(p[1])
            for mode in (0,1,2,3):
                out=base if mode==0 else run(p,st,mode,z)
                zz=logits(out);s=tape(out)[8][33:]
                rows.append(dict(group=group,context=context,mode=mode,n=int(p[0]),m=int(p[1]),correct=int(pred(zz)==r),bce=float(F.binary_cross_entropy_with_logits(zz,target(*map(int,p)))),mae=abs(int(pred(zz))-r),logit_delta=float((zz-basez).norm()),state_delta=float(np.linalg.norm(s-tape(base)[8][33:]))))
                period.append(dict(group=group,context=context,mode=mode,lag2=float(np.mean(np.linalg.norm(s[2:]-s[:-2],axis=-1))),lag6=float(np.mean(np.linalg.norm(s[6:]-s[:-6],axis=-1))),lag1=float(np.mean(np.linalg.norm(s[1:]-s[:-1],axis=-1)))))
            if i<8 and context=='fresh':
                for region in range(6):
                    impulse=run(p,st,7,region=region)
                    a=tape(base)[8][33:];v=tape(impulse)[8][33:];dist=np.linalg.norm(v-a,axis=-1)
                    lineage.append(dict(group=group,n=int(p[0]),m=int(p[1]),source=region,delta=dist.tolist()))
                    oa,ob,oab=[run(p,st,j,z,region) for j in (5,4,6)]
                    la,lb,lab=[logits(o) for o in (oa,ob,oab)]
                    mix=lab-la-lb+basez
                    sa,sb,sab=[tape(o)[8][33:] for o in (oa,ob,oab)]
                    rec=dict(group=group,n=int(p[0]),m=int(p[1]),region=region,local_delta=float((la-basez).norm()),remote_delta=float((lb-basez).norm()),interaction=float(mix.norm()),joint_state_interaction=float(np.linalg.norm(sab-sa-sb+a)),base_correct=int(pred(basez)==r),joint_correct=int(pred(lab)==r),remote_correct=int(pred(lb)==r))
                    recomb.append(rec)
def summarize(rows,keys,fields):
    res=[]
    for key in sorted(set(tuple(r[k] for k in keys) for r in rows)):
        rs=[r for r in rows if tuple(r[k] for k in keys)==key]
        res.append(dict(zip(keys,key),count=len(rs),**{f:float(np.mean([r[f] for r in rs])) for f in fields}))
    return res
# Successor task: second radix digit. Matched optimizer/data; disrupt learned incoming-channel assignments only.
# This is a short acquisition stress test, not proof of an inherited algorithm.
train=data['train'][rng.permutation(len(data['train']))[:128]]
test=np.concatenate([data[x][:16] for x in groups])
def successor(m,p,st):
    n,d=map(int,p);draw,ex=randoms(8202,st['clock'],False)
    z,st,_=m.step(encode(n,d),st,packet(0),draw,ex,-1.,False)
    return z,st,target(n//d,d)
def score(m):
    with torch.no_grad():
        loss=hit=old=0
        for p in test:
            st=init_special(m.init_runtime());z,_,y=successor(m,p,st)
            n,d=map(int,p);loss+=float(F.binary_cross_entropy_with_logits(z,y));hit+=int(pred(z)==(n//d)%d);old+=int(pred(z)==n%d)
    return dict(bce=loss/len(test),exact=hit/len(test),old_exact=old/len(test))
learning={}
for condition in ('intact','channel_permuted'):
    torch.manual_seed(801);net=model()
    if condition=='channel_permuted':
        with torch.no_grad():
            for name in ('W','R'):
                p=getattr(net,name);p[:,14:26].copy_(p[:,14:26].clone().reshape(6,3,4,-1).roll(1,1).reshape_as(p[:,14:26]))
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.0003)
    learning[condition]=[dict(step=0,**score(net))]
    for j,p in enumerate(train,1):
        st=init_special(net.init_runtime());z,_,y=successor(net,p,st)
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(z,y);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if j in (32,64,128):learning[condition].append(dict(step=j,**score(net)))
out=root/'interaction_audit';out.mkdir(exist_ok=True)
for name,val in [('rows',rows),('lineage',lineage),('period',period),('recombination',recomb),('learning',learning)]:
    (out/(name+'.json')).write_text(json.dumps(val))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,conditions={'0':'intact','1':'remote zero plus generator isolation','2':'donor remote replay; live local and shared generator','3':'ring transport of local recurrence, no remote or shared-state generator'},performance=summarize(rows,['group','context','mode'],['correct','bce','mae','logit_delta','state_delta']),periodicity=summarize(period,['context','mode'],['lag1','lag2','lag6']),interaction=summarize(recomb,['group'],['local_delta','remote_delta','interaction','joint_state_interaction','base_correct','joint_correct','remote_correct']),learning=learning,lineage_trials=len(lineage),limitations=['lineage is impulse response, not proof of separable computational identity','transport control changes functional mapping; not an exactly matched learned permutation','recombination uses matched-tick donor states, not proven independently acquired functions','fresh versus carried tests context dependence, not persistence across learning ages','successor learning resets optimizer and per-example state; tests short transfer only'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
