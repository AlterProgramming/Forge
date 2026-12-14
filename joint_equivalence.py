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
once('sn[r]=f(.99)*s[r]+live','''if mode>=12 and mode<=14 and r==region and at<=t<at+8:
                zz=z.copy();zz[14:]=0
                native0,_,_,_=contribution(zz,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                if mode==14:
                    live=native0
                else:
                    dd=z.copy();dd[:14]=donor[t,r,:14]
                    if mode==13:dd[14:]=donor[t,r,14:]
                    donor_live,_,_,_=contribution(dd,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                    dd[14:]=0
                    d0,_,_,_=contribution(dd,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                    live=live+((donor_live-d0)-(live-native0))
            if mode==15 and donor[t,r,25]>0:
                # Transfer the context-conditioned map, retaining receiver's actual input
                # and zero-message contribution. Flags stored outside used donor columns.
                zz=z.copy();zz[14:]=0
                native_zero,_,_,_=contribution(zz,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                alt=z.copy();alt[:14]=donor[t,r,:14]
                alt_live,_,_,_=contribution(alt,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                alt[14:]=0
                alt_zero,_,_,_=contribution(alt,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)
                live=live+((alt_live-alt_zero)-(live-native_zero))
            sn[r]=f(.99)*(s[(r+5)%6] if mode==3 else s[r])+live''')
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
# Joint contextual operator equivalence: paired donor, mismatched donor, and factorial controls.
rng=np.random.default_rng(20261221)
pool=np.unique(np.concatenate([data[x] for x in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)];rng.shuffle(ds);split=len(ds)//2
assert len(ds)>=12
def cases(divs,count,seed):
    rr=np.random.default_rng(seed);out=[]
    for i in range(count):
        d=int(divs[i%len(divs)]);a,b=map(int,rr.choice(d,2,replace=False))
        q0,q1,q2=map(int,rr.choice(np.arange(1,9),3,replace=False))
        out.append(dict(id=i,m=d,a=a,b=b,q0=q0,q1=q1,q2=q2))
    return out
disc=cases(ds[:split],24,221);held=cases(ds[split:],128,222)
assert not set(x['m'] for x in disc)&set(x['m'] for x in held)
# Predefined adjacent/nearby time windows. Six directed ring edges in both directions.
sites=[(r,(r+j)%6,t,t+8) for t in (10,35,60) for r in range(6) for j in (1,5)]
def logit(o):return logits(o).numpy().reshape(-1).astype(float)
def loss(o,p):return float(F.binary_cross_entropy_with_logits(logits(o),target(*map(int,p))))
def prep(x):
    d,a,b,q0,q1,q2=[x[k] for k in ('m','a','b','q0','q1','q2')]
    st=state('fresh');p=(q0*d+a,d);base=run(p,st)
    donors=[tape(run((qq*d+y,d),st))[0].copy() for qq,y in ((q1,a),(q2,a),(q1,b),(q2,b))]
    return st,p,base,donors
def patch(sites):
    z=np.zeros_like(zero)
    for donor,r,t in sites:
        z[t:t+8,r,:14]=donor[t:t+8,r,:14]
        z[t:t+8,r,25]=1.
    return z
def evaluate(x,pp,site,full=False):
    st,p,base,ds0=pp;r,s,t,v=site
    g,h,w,y=ds0;l0=loss(base,p);z0=logit(base)
    def trial(parts):
        return run(p,st,15,patch(parts))
    # Both donor identities are same-remainder, so matched versus mismatched
    # is not a comparison of different arithmetic labels.
    def factorial(da,db):
        A=trial([(da,r,t)]);B=trial([(db,s,v)]);AB=trial([(da,r,t),(db,s,v)])
        aa,bb,ab=map(lambda o:loss(o,p),(A,B,AB))
        za,zb,zab=[logit(o)-z0 for o in (A,B,AB)]
        interaction=aa+bb-ab-l0
        # Positive recovery = joint intervention less harmful than either individual.
        recovery=min(aa,bb)-ab
        # Positive closeness = joint logit displacement smaller than either single.
        return dict(a_damage=aa-l0,b_damage=bb-l0,joint_damage=ab-l0,interaction=interaction,recovery=recovery,closeness=min(np.linalg.norm(za),np.linalg.norm(zb))-np.linalg.norm(zab),a_numeric=float(np.linalg.norm(za)),b_numeric=float(np.linalg.norm(zb)),joint_numeric=float(np.linalg.norm(zab)),mixed_numeric=float(np.linalg.norm(zab-za-zb)),joint_correct=int(pred(logits(AB))==x['a']),a_correct=int(pred(logits(A))==x['a']),b_correct=int(pred(logits(B))==x['a']))
    # Symmetric crossover balances donor identities exactly across arms.
    def avg(rows):return {key:float(np.mean([a[key] for a in rows])) for key in rows[0]}
    coherent=avg([factorial(g,g),factorial(h,h)])
    crossed=avg([factorial(g,h),factorial(h,g)])
    row={**{'coherent_'+k:v for k,v in coherent.items()},**{'crossed_'+k:v for k,v in crossed.items()}}
    row['coherence_advantage']=crossed['joint_damage']-coherent['joint_damage']
    row['interaction_advantage']=coherent['interaction']-crossed['interaction']
    row['recovery_advantage']=coherent['recovery']-crossed['recovery']
    row['base_exact']=int(pred(logits(base))==x['a'])
    row['base_loss']=l0
    if full:
        # Different-remainder donors use the same quotient pairing.
        wrong=avg([factorial(w,w),factorial(y,y)])
        wrong_cross=avg([factorial(w,y),factorial(y,w)])
        row.update({'wrong_'+k:v for k,v in wrong.items()})
        row['wrong_coherence_advantage']=wrong_cross['joint_damage']-wrong['joint_damage']
        row['task_specific_coherence']=row['coherence_advantage']-row['wrong_coherence_advantage']
        row['same_vs_wrong_joint']=wrong['joint_damage']-coherent['joint_damage']
        # Temporal relation control: reverse which region receives the early context,
        # holding regional identities and duration fixed. Not a pure timing-only control.
        a1=trial([(g,r,v),(g,s,t)]);a2=trial([(h,r,v),(h,s,t)])
        row['reverse_order_damage']=.5*(loss(a1,p)+loss(a2,p))-l0
        row['order_advantage']=row['reverse_order_damage']-coherent['joint_damage']
        native=trial([(tape(base)[0],r,t),(tape(base)[0],s,v)])
        assert np.allclose(logit(native),z0,rtol=1e-5,atol=1e-5),'native joint intervention changed baseline'
        # Quantify actual individual operator context changes vs coherent/crossed alignment.
        z=tape(base)[0]
        row['context_change_a']=float(.5*(np.linalg.norm(g[t:t+8,r,:14]-z[t:t+8,r,:14])+np.linalg.norm(h[t:t+8,r,:14]-z[t:t+8,r,:14])))
        row['context_change_b']=float(.5*(np.linalg.norm(g[v:v+8,s,:14]-z[v:v+8,s,:14])+np.linalg.norm(h[v:v+8,s,:14]-z[v:v+8,s,:14])))
    return dict(id=x['id'],m=x['m'],r=r+1,s=s+1,t=t+1,v=v+1,**row)
rows=[]
for x in disc:
    pp=prep(x)
    for site in sites:rows.append(evaluate(x,pp,site))
def rank(site):
    r,s,t,v=site;xs=[x for x in rows if (x['r'],x['s'],x['t'],x['v'])==(r+1,s+1,t+1,v+1)]
    return float(np.mean([x['coherence_advantage'] for x in xs]))
ordered=sorted(sites,key=rank,reverse=True);chosen=ordered[0]
print('DISCOVERY',json.dumps(dict(chosen=[i+1 for i in chosen],rank=[dict(site=[i+1 for i in s],score=rank(s)) for s in ordered])),flush=True)
valid=[evaluate(x,prep(x),chosen,True) for x in held]
def boot(key):
    a=np.asarray([x[key] for x in valid],float);d=np.array([x['m'] for x in valid]);blocks=[a[d==v] for v in np.unique(d)]
    rr=np.random.default_rng(221);samples=[]
    for _ in range(3000):
        ids=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(samples,.025)),hi=float(np.quantile(samples,.975)))
metrics={key:boot(key) for key in valid[0] if key not in ('id','m','r','s','t','v')}
gates={key:metrics[key]['lo']>0 for key in ('coherent_interaction','coherent_recovery','coherence_advantage','recovery_advantage','task_specific_coherence','same_vs_wrong_joint','order_advantage')}
out=pathlib.Path('joint_equivalence');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(valid))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,native_joint_equivalent=True,chosen=[i+1 for i in chosen],window=8,discovery_count=len(disc),validation_count=len(valid),validation_divisors=len(set(x['m'] for x in valid)),sites=len(sites),metrics=metrics,gates=gates,limitations=['adjacent directed region pair and consecutive eight-tick windows are candidate relationships, not verified direct causal transmission paths','coherent and crossed donor assignments balance marginal single interventions exactly, but donor context correlations and common operand encoding may explain coherence','operator replacement uses recorded donor local contexts with live recipient messages and zero-message anchoring; not autonomous learned operators','joint recovery may reflect cancellation or generic stability rather than useful composition; different-remainder and reverse-order controls are exploratory','native replay verifies implementation only','one selected pair per checkpoint, divisor-disjoint discovery/validation not certified unseen during parent training, no seed replication, pointwise clustered intervals'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
