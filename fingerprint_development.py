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
# Development of task-associated local response fingerprints.
# No fitting, learning, or parent mutation. Fixed previously selected sites.
from oracle_train import setup
import itertools
rng=np.random.default_rng(20261219)
pool=np.unique(np.concatenate([data[x] for x in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)]
rng.shuffle(ds);ds=ds[len(ds)//2:]
assert len(ds)>=12
sites=[(4,80),(5,10)]
primary=(4,80) if q['rate']==0 else (5,10)
late=model().eval()
ancestor=torch.load('run/checkpoint.pt',weights_only=True,map_location='cpu')
assert ancestor['step']==567000 and ancestor['runtime']['clock']==59535000
torch.manual_seed(11)
early=setup(src,ancestor)[0].eval()
# Preserve inherited generator/rhythm, parameter shapes and per-region marginal distributions.
# These are weight-shuffled controls, not recovered tick-zero checkpoints.
def shuffle(net,seed):
    out=copy.deepcopy(net);rr=np.random.default_rng(seed)
    with torch.no_grad():
        for name in ('W','b','V','c','R','rb','A','ab'):
            par=getattr(out,name)
            for j in range(6):
                v=par[j].detach().clone().reshape(-1)
                inds=torch.from_numpy(rr.permutation(v.numel()))
                par[j].copy_(v[inds].reshape_as(par[j]))
    return out.eval()
models={'ancestor_59M':early,'late':late}
for seed in (41,42,43):models['shuffled_'+str(seed)]=shuffle(late,seed)
# Independent artificial baseline: same architecture, fixed shared generator and rhythm;
# randomized regional weights sampled with each trained region/tensor's mean and variance.
def random_moment(net,seed):
    out=copy.deepcopy(net);rr=np.random.default_rng(seed)
    with torch.no_grad():
        for name in ('W','b','V','c','R','rb','A','ab'):
            par=getattr(out,name)
            for j in range(6):
                v=par[j].detach().cpu().numpy()
                sample=rr.normal(float(v.mean()),float(v.std()),size=v.shape).astype(np.float32)
                par[j].copy_(torch.from_numpy(sample))
    return out.eval()
models['moment_random']=random_moment(late,44)
def bind(net):
    global m,g,W,b,V,c,R,rb,A,ab
    m=net;g=m.generator
    W,b,V,c,R,rb,A,ab=map(arr,[getattr(m,n) for n in ('W','b','V','c','R','rb','A','ab')])
def raw(n,d):return arr(encode(n,d)).reshape(-1)
def makecases(count):
    rr=np.random.default_rng(19219);xs=[]
    for i in range(count):
        d=int(ds[i%len(ds)]);a=int(rr.integers(d))
        q0,q1,q2=map(int,rr.choice(np.arange(1,9),3,replace=False))
        n=q0*d+a;good=q1*d+a
        raw0=raw(n,d);base_dist=float(np.linalg.norm(raw(good,d)-raw0))
        wrongs=[q1*d+b for b in range(d) if b!=a]
        rr.shuffle(wrongs)
        # Matched donor quotient and raw input displacement; random tie break.
        diffs=[abs(float(np.linalg.norm(raw(w,d)-raw0))-base_dist) for w in wrongs]
        wrong=wrongs[int(np.argmin(diffs))]
        random_wrong=wrongs[0]
        # Context matching pool contains the raw match, a random foil and up to 14 more natural candidates.
        candidates=list(dict.fromkeys([wrong,random_wrong]+wrongs[:14]))
        probe_ns=[q2*d+int(v) for v in rr.choice(d,min(d,5),replace=False)]
        xs.append(dict(id=i,m=d,n=n,good=good,wrong=wrong,random_wrong=random_wrong,candidates=candidates,probe_ns=probe_ns,
            raw_same=base_dist,raw_wrong=float(np.linalg.norm(raw(wrong,d)-raw0)),
            raw_random=float(np.linalg.norm(raw(random_wrong,d)-raw0))))
    return xs
cases=makecases(128)
# Cross-model common natural message probes; separate donor quotient, no chosen labels.
bind(late)
common={}
for x in cases:
    st=state('fresh')
    common[x['id']]=[tape(run((n,x['m']),st))[0].copy() for n in x['probe_ns']]
def ctx_dist(z0,z,r,t):
    return float(np.linalg.norm(z[t:t+8,r,:14]-z0[t:t+8,r,:14]))
def sig(z,zref,probes,r,t,clock,variant,rawvec):
    out=[]
    for j in range(t,t+8):
        gate=arr(m.gates)[(clock+j)%105,r,0,0]
        for p in probes:
            v=z[j,r].copy()
            if variant=='self_only':
                v[:10]=zref[j,r,:10]
            elif variant=='input_only':
                v[10:14]=zref[j,r,10:14]
            elif variant=='raw_only':
                v[:10]=rawvec;v[10:14]=zref[j,r,10:14]
            v[14:]=p[j,r,14:]
            zz=v.copy();zz[14:]=0
            u=k.contribution(v,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)[0]
            w=k.contribution(zz,W[r],b[r,0],V[r],c[r,:,0,:],R[r],rb[r,0],gate)[0]
            out.extend((u-w).tolist())
    return np.asarray(out,float)
def dist(a,b):return float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-8))
def cosine(a,b):return float(1-(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
rows=[]
for name,net in models.items():
    bind(net)
    for x in cases:
        d=x['m'];st=state('fresh')
        ns=list(dict.fromkeys([x['n'],x['good']]+x['candidates']+x['probe_ns']))
        outs={n:run((n,d),st) for n in ns}
        zs={n:tape(o)[0] for n,o in outs.items()}
        z0=zs[x['n']];zg=zs[x['good']]
        raw0=raw(x['n'],d);rawg=raw(x['good'],d)
        for r,t in sites:
            dc=ctx_dist(z0,zg,r,t)
            # Match evolved local context distance, while penalizing raw-input imbalance.
            # Same pool for all models; matching can choose different wrong operands per model.
            def matchcost(n):
                rawdist=float(np.linalg.norm(raw(n,d)-raw0))
                return abs(ctx_dist(z0,zs[n],r,t)-dc)/(dc+1e-6)+abs(rawdist-x['raw_same'])/(x['raw_same']+1e-6)
            cw=min(x['candidates'],key=matchcost)
            row=dict(model=name,id=x['id'],m=d,region=r+1,tick=t+1,raw_same=x['raw_same'],raw_wrong=x['raw_wrong'],raw_random=x['raw_random'],raw_context_wrong=float(np.linalg.norm(raw(cw,d)-raw0)),context_same=dc,context_wrong=ctx_dist(z0,zs[x['wrong']],r,t),context_matched_wrong=ctx_dist(z0,zs[cw],r,t),base_exact=int(pred(logits(outs[x['n']]))==x['n']%d))
            for variant in ('full','self_only','input_only','raw_only'):
                # Same fixed bank across all models, unrelated to same-vs-different selection.
                probes=common[x['id']]
                v0=sig(z0,z0,probes,r,t,st['clock'],variant,raw0)
                vg=sig(zg,z0,probes,r,t,st['clock'],variant,rawg)
                dg=dist(v0,vg)
                row[variant+'_same']=dg
                for label,wn in [('matched',x['wrong']),('random',x['random_wrong']),('context',cw)]:
                    vw=sig(zs[wn],z0,probes,r,t,st['clock'],variant,raw(wn,d))
                    row[variant+'_'+label]=dist(v0,vw)-dg
                    if variant=='full':row['cosine_'+label]=cosine(v0,vw)-cosine(v0,vg)
                if variant=='full':row['reference_norm']=float(np.linalg.norm(v0))
            # In-distribution sensitivity: model's own bank instead of fixed late-model bank.
            probes=[zs[n] for n in x['probe_ns']]
            v0=sig(z0,z0,probes,r,t,st['clock'],'full',raw0)
            vg=sig(zg,z0,probes,r,t,st['clock'],'full',rawg)
            vw=sig(zs[x['wrong']],z0,probes,r,t,st['clock'],'full',raw(x['wrong'],d))
            row['native_matched']=dist(v0,vw)-dist(v0,vg)
            row['raw_imbalance']=abs(row['raw_wrong']-row['raw_same'])
            row['context_imbalance']=abs(row['context_matched_wrong']-row['context_same'])
            rows.append(row)
    print('PROGRESS',name,len(rows),flush=True)
def boot(a,d):
    a=np.asarray(a,float);d=np.asarray(d);blocks=[a[d==v] for v in np.unique(d)]
    rr=np.random.default_rng(19220);samples=[]
    for _ in range(2000):
        ids=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(samples,.025)),hi=float(np.quantile(samples,.975)))
metrics={}
keys=('full_random','full_matched','full_context','self_only_matched','self_only_context','input_only_matched','raw_only_matched','cosine_matched','native_matched','reference_norm','raw_imbalance','context_imbalance','raw_same','raw_wrong','raw_random','context_same','context_wrong','context_matched_wrong','base_exact')
for r,t in sites:
    site=str(r+1)+':'+str(t+1)
    ss={name:sorted([x for x in rows if x['model']==name and x['region']==r+1 and x['tick']==t+1],key=lambda v:v['id']) for name in models}
    metrics[site]={name:{key:boot([x[key] for x in s],[x['m'] for x in s]) for key in keys} for name,s in ss.items()}
    rr=[ss['shuffled_'+str(k)] for k in (41,42,43)]
    contrasts={}
    for key in ('full_random','full_matched','full_context','self_only_matched','self_only_context','input_only_matched','raw_only_matched','cosine_matched','native_matched'):
        l=np.asarray([x[key] for x in ss['late']]);e=np.asarray([x[key] for x in ss['ancestor_59M']]);sh=np.mean([[x[key] for x in a] for a in rr],axis=0);mo=np.asarray([x[key] for x in ss['moment_random']]);d=[x['m'] for x in ss['late']]
        contrasts[key]=dict(late_minus_ancestor=boot(l-e,d),late_minus_shuffle=boot(l-sh,d),late_minus_moment_random=boot(l-mo,d),ancestor_minus_shuffle=boot(e-sh,d))
    metrics[site]['contrasts']=contrasts
out=pathlib.Path('fingerprint_development');out.mkdir(exist_ok=True)
(out/'rows.json').write_text(json.dumps(rows))
summary=dict(ticks=q['runtime']['clock'],ancestor_ticks=ancestor['runtime']['clock'],rate=q['rate'],baseline_exact=True,primary_site=[primary[0]+1,primary[1]+1],fixed_sites=[[r+1,t+1] for r,t in sites],cases=len(cases),divisors=len(set(x['m'] for x in cases)),models=list(models),metrics=metrics,limitations=['ancestor is an actual learned 59.535M-tick checkpoint; original tick-zero and intermediate checkpoints not included','ancestor router expanded using original oracle_train.setup, including its seeded initialization; architecture adaptation and ancestry confound age','shuffled and moment-random regional tensors retain inherited generator and gates; controls are not actual initialization','raw encoding distance matching and evolved context distance matching do not remove every operand or quotient confound','fixed late-model natural probe bank may be off-distribution for earlier/random weights; native bank comparison changes probes across models','same-remainder fingerprint association is not proof of causal reuse or composition; no task or successor training','fixed previously selected sites, new synthetic cases, cluster bootstrap by divisor, exploratory pointwise comparisons'])
(out/'summary.json').write_text(json.dumps(summary,indent=2))
# Keep log compact: full metrics in artifact, all primary comparisons in log.
summary['metrics']={site:{name:{key:v for key,v in values.items() if key in ('full_random','full_matched','full_context','self_only_matched','self_only_context','input_only_matched','raw_only_matched','cosine_matched','native_matched','raw_imbalance','context_imbalance','base_exact')} for name,values in s.items()} for site,s in metrics.items()}
print('RESULT',json.dumps(summary),flush=True)
