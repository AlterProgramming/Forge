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
# Conditional response operators: identical weights, different local contexts.
rng=np.random.default_rng(20261216)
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
disc=cases(ds[:split],24,201);held=cases(ds[split:],96,202)
assert not set(x['m'] for x in disc)&set(x['m'] for x in held)
sites=[(r,t) for t in (10,20,35,60,80) for r in range(6)]
def logit(o):return logits(o).numpy().reshape(-1).astype(float)
def vec(a,d):return target(int(a),int(d)).detach().numpy().reshape(-1).astype(float)
def contrast(z,a,b,d):
    v=vec(a,d)-vec(b,d);return float(z@v/np.abs(v).sum())
def loss(o,p):return float(F.binary_cross_entropy_with_logits(logits(o),target(*map(int,p))))
def prepare(x):
    d,a,b,q0,q1,q2=[x[k] for k in ('m','a','b','q0','q1','q2')]
    st=state('fresh');p=(q0*d+a,d);base=run(p,st)
    donors=[run((qq*d+y,d),st) for qq,y in ((q1,a),(q1,b),(q2,a),(q2,b))]
    return st,p,base,donors
def op(z,r,t,clock):
    gate=arr(m.gates)[(clock+t)%105,r,0,0]
    zz=z.copy();zz[14:]=0
    v=k.contribution(z,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)[0]
    w=k.contribution(zz,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)[0]
    return v-w
def fingerprint(base,donors,r,t,clock):
    zs=[tape(o)[0] for o in (base,*donors)]
    sig=[]
    for srcz in zs:
        out=[]
        for j in range(t,t+8):
            for probez in zs:
                z=srcz[j,r].copy();z[14:]=probez[j,r,14:]
                out.extend(op(z,r,j,clock).tolist())
        sig.append(np.asarray(out,float))
    ref=sig[0];den=np.linalg.norm(ref)+1e-8
    distances=[float(np.linalg.norm(v-ref)/den) for v in sig[1:]]
    return dict(fp_same=.5*(distances[0]+distances[2]),fp_wrong=.5*(distances[1]+distances[3]),fp_advantage=.5*(distances[1]+distances[3]-distances[0]-distances[2]),fp_norm=float(den))
def trial(x,prep,r,t,full=False):
    st,p,base,donors=prep;d,a,b=x['m'],x['a'],x['b'];z0=logit(base);l0=loss(base,p)
    groups=[donors[:2],donors[2:]] if full else [donors[:2]]
    vals=[]
    for good,wrong in groups:
        gz,wz=tape(good)[0],tape(wrong)[0]
        ag=run(p,st,12,gz,r,at=t);aw=run(p,st,12,wz,r,at=t)
        rg=run(p,st,13,gz,r,at=t);rw=run(p,st,13,wz,r,at=t)
        la,lb,lr,ls=map(lambda o:loss(o,p),(ag,aw,rg,rw))
        ai=contrast(logit(ag)-logit(aw),a,b,d);ri=contrast(logit(rg)-logit(rw),a,b,d)
        row=dict(adaptive_identity=ai,replay_identity=ri,adaptive_identity_advantage=ai-ri,adaptive_loss_advantage=lb-la,replay_loss_advantage=ls-lr,adaptive_loss_interaction=(lb-la)-(ls-lr),same_adaptive_vs_replay=lr-la,adaptive_same_damage=la-l0,adaptive_wrong_damage=lb-l0,replay_same_damage=lr-l0,base_loss=l0,base_exact=int(pred(logits(base))==a),adaptive_same_exact=int(pred(logits(ag))==a),adaptive_wrong_exact=int(pred(logits(aw))==a),replay_same_exact=int(pred(logits(rg))==a),adaptive_numeric=float(np.linalg.norm(logit(ag)-z0)),replay_numeric=float(np.linalg.norm(logit(rg)-z0)))
        if full:
            sh=gz.copy();sh[t:t+8,r,:14]=gz[t:t+8,r,:14][::-1].copy()
            shuf=run(p,st,12,sh,r,at=t)
            row['adaptive_vs_time_shuffle']=loss(shuf,p)-la
            row['time_shuffle_damage']=loss(shuf,p)-l0
        vals.append(row)
    row={key:float(np.mean([v[key] for v in vals])) for key in vals[0]}
    if full:
        native=run(p,st,12,tape(base)[0],r,at=t)
        assert np.allclose(logit(native),z0,rtol=1e-5,atol=1e-5),'native operator replacement not equivalent'
        cut=run(p,st,14,region=r,at=t);row['ablation_damage']=loss(cut,p)-l0
        row['adaptive_recovery']=row['ablation_damage']-row['adaptive_same_damage']
        row['replay_recovery']=row['ablation_damage']-row['replay_same_damage']
        row['adaptive_exact_gain']=row['adaptive_same_exact']-row['base_exact']
        row['adaptive_identity_exact']=row['adaptive_same_exact']-row['adaptive_wrong_exact']
        row.update(fingerprint(base,donors,r,t,st['clock']))
    return dict(id=x['id'],m=d,region=r+1,tick=t+1,**row)
rows=[]
for x in disc:
    pp=prepare(x)
    for r,t in sites:rows.append(trial(x,pp,r,t))
def rank(s):
    a=[v for v in rows if (v['region'],v['tick'])==(s[0]+1,s[1]+1)]
    return float(np.mean([v['adaptive_loss_advantage'] for v in a]))
ranked=sorted(sites,key=rank,reverse=True);chosen=ranked[0]
print('DISCOVERY',json.dumps(dict(chosen=[chosen[0]+1,chosen[1]+1],rank=[dict(region=r+1,tick=t+1,score=rank((r,t))) for r,t in ranked])),flush=True)
valid=[trial(x,prepare(x),*chosen,True) for x in held]
def boot(key):
    a=np.asarray([x[key] for x in valid],float);d=np.array([x['m'] for x in valid]);blocks=[a[d==v] for v in np.unique(d)]
    rr=np.random.default_rng(201);samples=[]
    for _ in range(3000):
        ids=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(samples,.025)),hi=float(np.quantile(samples,.975)))
metrics={key:boot(key) for key in valid[0] if key not in ('id','m','region','tick')}
gates={key:metrics[key]['lo']>0 for key in ('adaptive_loss_advantage','adaptive_identity','adaptive_loss_interaction','same_adaptive_vs_replay','adaptive_recovery','fp_advantage','adaptive_vs_time_shuffle')}
out=pathlib.Path('local_operator');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(valid))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,native_operator_equivalent=True,chosen_region=chosen[0]+1,chosen_tick=chosen[1]+1,window=8,discovery_count=len(disc),validation_count=len(valid),validation_divisors=len(set(x['m'] for x in valid)),metrics=metrics,gates=gates,limitations=['operator swap changes local input context of existing shared weights, not an independently learned operator','zero-message anchoring isolates nonlinear response to incoming communication but is an intervention definition, not a natural decomposition into computations','frozen donor contexts supplied for eight ticks; live receiver message varies but donor context does not adapt','time reversal is a native-context sham, not matched in output displacement; input/fingerprint similarity may reflect operand encoding','same divisor donor pairs match quotient; validation divisors held out from discovery but not certified unseen during parent training','one selected site per checkpoint, exploratory pointwise clustered intervals, no independently learned successor'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
