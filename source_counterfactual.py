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
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,mode,donor,region,impulse,at,xcf,until):')
once('inp[10:34]=public.reshape(24)/f(4);','inp[10:34]=public.reshape(24)/f(4) if mode!=1 and mode!=3 else np.zeros(24,np.float32);')
once('z[22:26]=remote[t,r,choice]','''z[22:26]=remote[t,r,choice]
            if mode==16 or mode==17:
                # Clamp the external-input channel to each recipient's original trace.
                # Only the source receives a counterfactual operand, and only in its window.
                z[:10]=donor[t,r,:10]
                if r==region and at<=t<until:
                    z[:10]=np.minimum(f(1),np.maximum(f(-1),xcf+f(.5)*np.tanh(affine(h,gx,gxb))))
                # Block propagation by clamping ALL other regions' incoming messages.
                # Their own local state and transformations still evolve normally.
                if mode==17 and r!=region:
                    z[14:]=donor[t,r,14:]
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
def run(pair,st,mode=0,donor=zero,region=0,impulse=0.001,at=20,xcf=None,until=105):
    if xcf is None:xcf=arr(encode(*map(int,pair)))
    return probe(*inputs(pair,st),mode,donor,region,np.float32(impulse),at,xcf,until)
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
# Source-specific natural counterfactuals with recipient input and path controls.
rng=np.random.default_rng(20261223)
pool=np.unique(np.concatenate([data[x] for x in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)];rng.shuffle(ds);split=len(ds)//2
assert len(ds)>=12
def raw(n,d):return arr(encode(int(n),int(d))).copy()
def cases(divs,count,seed):
    rr=np.random.default_rng(seed);out=[]
    for i in range(count):
        d=int(divs[i%len(divs)]);a,b,c=map(int,rr.choice(d,3,replace=False))
        q0,q1,q2=map(int,rr.choice(np.arange(1,9),3,replace=False))
        n=q0*d+a
        # Two counterfactual labels, two distinct quotient contexts.
        # Same-label control matched to alternative raw-input displacement.
        same_ns=[qq*d+a for qq in range(1,9) if qq!=q0]
        def norm(nn):return float(np.linalg.norm(raw(nn,d)-raw(n,d)))
        alts=[]
        for qq,bb in ((q1,b),(q2,c)):
            nn=qq*d+bb
            sham=min(same_ns,key=lambda s:abs(norm(s)-norm(nn)))
            alts.append(dict(n=nn,b=bb,sham=sham,raw_dist=norm(nn),sham_dist=norm(sham)))
        out.append(dict(id=i,m=d,n=n,a=a,alts=alts))
    return out
disc=cases(ds[:split],24,231);held=cases(ds[split:],128,232)
assert not set(x['m'] for x in disc)&set(x['m'] for x in held)
sites=[(r,start,end) for r in range(6) for start,end in ((0,105),(0,35),(35,70),(70,105))]
def logit(o):return logits(o).numpy().reshape(-1).astype(float)
def vec(a,d):return target(int(a),int(d)).detach().numpy().reshape(-1).astype(float)
def contrast(z,a,b,d):
    v=vec(a,d)-vec(b,d);return float(z@v/np.abs(v).sum())
def head(x):return m.head(torch.from_numpy(x.copy())).detach().numpy().reshape(-1).astype(float)
def hybrid(o,base,r,other=True):
    # Original source contribution held fixed when measuring receiving regions.
    a=public(base).copy();b=public(o)
    if other:
        a[:,:4*r]=b[:,:4*r];a[:,4*(r+1):]=b[:,4*(r+1):]
    else:a[:,4*r:4*(r+1)]=b[:,4*r:4*(r+1)]
    return a
def decode(z):return int(pred(torch.from_numpy(z.astype(np.float32)).reshape(1,-1)))
def prepare(x):
    st=state('fresh');p=(x['n'],x['m']);base=run(p,st)
    globals_=[run((a['n'],x['m']),st) for a in x['alts']]
    return st,p,base,globals_
def evalsite(x,pp,site,full=False):
    st,p,base,glob=pp;r,start,end=site;d,a=x['m'],x['a'];bz=tape(base)[0];z0=logit(base)
    rows=[]
    for j,alt in enumerate(x['alts']):
        b=alt['b']
        def trial(nn,mode):
            return run(p,st,mode,bz,r,at=start,xcf=raw(nn,d),until=end)
        changed=trial(alt['n'],16);sham=trial(alt['sham'],16)
        c_other=head(hybrid(changed,base,r));s_other=head(hybrid(sham,base,r))
        c_source=head(hybrid(changed,base,r,False))
        # Verify exact clamping, independent of output.
        mask=np.arange(6)!=r
        assert np.array_equal(tape(changed)[0][:,mask,:10],bz[:,mask,:10]),'recipient input not fixed'
        assert np.array_equal(tape(sham)[0][:,mask,:10],bz[:,mask,:10]),'sham recipient input not fixed'
        row=dict(receiver_shift=contrast(c_other-z0,b,a,d),receiver_sham=contrast(s_other-z0,b,a,d),receiver_vs_sham=contrast(c_other-s_other,b,a,d),source_shift=contrast(c_source-z0,b,a,d),full_shift=contrast(logit(changed)-z0,b,a,d),global_shift=contrast(logit(glob[j])-z0,b,a,d),receiver_numeric=float(np.linalg.norm(c_other-z0)),source_numeric=float(np.linalg.norm(c_source-z0)),receiver_cf_exact=int(decode(c_other)==b),sham_cf_exact=int(decode(s_other)==b),base_cf_exact=int(decode(z0)==b),global_cf_exact=int(decode(logit(glob[j]))==b),base_exact=int(decode(z0)==a),receiver_original_exact=int(decode(c_other)==a),raw_dist=alt['raw_dist'],sham_dist=alt['sham_dist'],raw_imbalance=abs(alt['raw_dist']-alt['sham_dist']))
        if full:
            cut=trial(alt['n'],17);cut_z=head(hybrid(cut,base,r))
            assert np.array_equal(tape(cut)[0][:,mask,:10],bz[:,mask,:10]),'cut recipient input not fixed'
            assert np.array_equal(tape(cut)[0][:,mask,14:],bz[:,mask,14:]),'cut messages not fixed'
            assert np.allclose(public(cut).reshape(6,4)[mask],public(base).reshape(6,4)[mask],rtol=1e-5,atol=1e-5),'non-source state changed under path clamp'
            row['cut_shift']=contrast(cut_z-z0,b,a,d)
            row['mediated_shift']=contrast(c_other-cut_z,b,a,d)
            row['cut_cf_exact']=int(decode(cut_z)==b)
            row['receiver_cf_gain']=row['receiver_cf_exact']-row['base_cf_exact']
            row['receiver_cf_vs_sham']=row['receiver_cf_exact']-row['sham_cf_exact']
            # Direct receiver-specific contributions to the fixed linear head.
            for s in range(6):
                h=public(base).copy();h[:,4*s:4*(s+1)]=public(changed)[:,4*s:4*(s+1)]
                zz=head(h)
                row['r'+str(s+1)+'_shift']=contrast(zz-z0,b,a,d)
            # Actual timing of propagation into each non-source region, not a fitted decoder.
            S0=tape(base)[8][33:];S1=tape(changed)[8][33:]
            for s in range(6):
                v=np.linalg.norm(S1[:,s]-S0[:,s],axis=1)
                nz=np.flatnonzero(v>1e-5)
                row['r'+str(s+1)+'_first_change']=float(nz[0]+1) if len(nz) else 106.
                row['r'+str(s+1)+'_state_norm']=float(np.linalg.norm(v))
        rows.append(row)
    out={key:float(np.mean([row[key] for row in rows])) for key in rows[0]}
    if full:
        native=run(p,st,16,bz,r,at=start,xcf=raw(*p),until=end)
        assert np.allclose(public(native),public(base),rtol=1e-5,atol=1e-5),'native source intervention differs'
    return dict(id=x['id'],m=d,region=r+1,start=start+1,end=end,**out)
rows=[]
for x in disc:
    pp=prepare(x)
    for site in sites:rows.append(evalsite(x,pp,site))
def rank(site):
    r,start,end=site
    a=[x['receiver_vs_sham'] for x in rows if (x['region'],x['start'],x['end'])==(r+1,start+1,end)]
    return float(np.mean(a))
ordered=sorted(sites,key=rank,reverse=True);chosen=ordered[0]
print('DISCOVERY',json.dumps(dict(chosen=[chosen[0]+1,chosen[1]+1,chosen[2]],rank=[dict(site=[r+1,s+1,e],score=rank((r,s,e))) for r,s,e in ordered])),flush=True)
valid=[evalsite(x,prepare(x),chosen,True) for x in held]
def boot(key):
    a=np.asarray([x[key] for x in valid],float);d=np.array([x['m'] for x in valid]);blocks=[a[d==v] for v in np.unique(d)]
    rr=np.random.default_rng(231);samples=[]
    for _ in range(3000):
        ids=rr.integers(len(blocks),size=len(blocks));samples.append(np.concatenate([blocks[i] for i in ids]).mean())
    return dict(mean=float(a.mean()),lo=float(np.quantile(samples,.025)),hi=float(np.quantile(samples,.975)))
metrics={key:boot(key) for key in valid[0] if key not in ('id','m','region','start','end')}
gates={key:metrics[key]['lo']>0 for key in ('receiver_shift','receiver_vs_sham','mediated_shift','receiver_cf_gain','receiver_cf_vs_sham')}
out=pathlib.Path('source_counterfactual');out.mkdir(exist_ok=True)
(out/'discovery.json').write_text(json.dumps(rows));(out/'validation.json').write_text(json.dumps(valid))
summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],baseline_exact=True,native_equivalent=True,receiver_input_clamp_verified=True,path_clamp_verified=True,chosen=[chosen[0]+1,chosen[1]+1,chosen[2]],sites=len(sites),discovery_count=len(disc),validation_count=len(valid),counterfactuals_per_case=2,validation_divisors=len(set(x['m'] for x in valid)),metrics=metrics,gates=gates,limitations=['changes source operand channel while holding other external input traces fixed; source state evolves naturally conditional on hybrid context, not an unmodified standalone run','shared generator may affect source via its own changed public state; non-source external inputs clamped throughout','path control clamps ALL nonsource incoming messages to native trace, not a single edge; source direct linear head contribution excluded for receiver score','same-remainder control matches raw encoding norm approximately, not all operand features','receiver effect may be raw operand information relayed and processed downstream, not source remainder computation; separate source algorithm not established','source-only assay adapted from toy calibration; real-network positive control not yet constructed; synthetic divisor split not certified unseen in training','one selected site per checkpoint, exploratory pointwise clustered intervals'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('RESULT',json.dumps(summary),flush=True)
