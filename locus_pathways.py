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
once('initial_memory,initial_mailbox):','initial_memory,initial_mailbox,mode,donor,region,impulse,at,xcf,until,links,baseS,baseH,baseC):')
once('inp[10:34]=public.reshape(24)/f(4);','inp[10:34]=public.reshape(24)/f(4) if mode!=1 and mode!=3 else np.zeros(24,np.float32);\n            if mode==18:inp[10:34]=baseS[t+32].reshape(24)/f(4)\n            ')
once('z[22:26]=remote[t,r,choice]','''z[22:26]=remote[t,r,choice]
            if mode==16 or mode==17 or mode==18:
                # Clamp the external-input channel to each recipient's original trace.
                # Only the source receives a counterfactual operand, and only in its window.
                z[:10]=donor[t,r,:10]
                if r==region and at<=t<until:
                    z[:10]=np.minimum(f(1),np.maximum(f(-1),xcf+f(.5)*np.tanh(affine(h,gx,gxb))))
                # Block propagation by clamping ALL other regions' incoming messages.
                # Their own local state and transformations still evolve normally.
                if mode==17 and r!=region:
                    z[14:]=donor[t,r,14:]
                if mode==18:
                    # Fixed native channel schedule; only selected edges carry live sender states.
                    # All other channels (including all incoming source edges) follow native trace.
                    z[14:]=donor[t,r,14:]
                    if r!=region:
                        if links[l,r]:
                            z[14:18]=S[baseH[t,r,0],l]
                        if links[rr,r]:
                            z[18:22]=S[baseH[t,r,1],rr]
                        route0=baseC[t,r]
                        if 1<=route0<=3:
                            sender0=(r+route0+1)%6
                            if links[sender0,r]:
                                z[22:26]=public[sender0]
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
def run(pair,st,mode=0,donor=zero,region=0,impulse=0.001,at=20,xcf=None,until=105,links=None,base=None):
    if xcf is None:xcf=arr(encode(*map(int,pair)))
    if links is None:links=np.zeros((6,6),np.bool_)
    if base is None:
        bs=np.zeros((138,6,4),np.float32);bh=np.zeros((105,6,2),np.int64);bc=np.zeros((105,6),np.int64)
    else:
        tp=tape(base);bs=tp[8];bh=tp[4].astype(np.int64);bc=tp[6].astype(np.int64)
    return probe(*inputs(pair,st),mode,donor,region,np.float32(impulse),at,xcf,until,links,bs,bh,bc)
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
def main():
    # Fixed source R5 and receiving loci R1, R6, no discovery selection.
    # Balanced 2x2 quotient/remainder design on synthetic same-divisor operand groups.
    rng=np.random.default_rng(20261224)
    pool=np.unique(np.concatenate([data[x] for x in ('seen_pairs','unseen_divisors','larger_n','larger_m')]),axis=0)
    ds=np.unique(pool[:,1]);ds=ds[(ds>=7)&(ds<=200)];rng.shuffle(ds)
    ds=ds[len(ds)//2:];assert len(ds)>=12
    source_region=4
    start=0 if q['rate']==0 else 70
    def raw(n,d):return arr(encode(int(n),int(d))).copy()
    def logit(o):return logits(o).numpy().reshape(-1).astype(float)
    def vec(a,d):return target(int(a),int(d)).detach().numpy().reshape(-1).astype(float)
    def contrast(z,a,b,d):
        v=vec(a,d)-vec(b,d);return float(z@v/np.abs(v).sum())
    def regional(o,base,r):
        z=public(base).copy();z[:,4*r:4*(r+1)]=public(o)[:,4*r:4*(r+1)]
        return m.head(torch.from_numpy(z)).detach().numpy().reshape(-1).astype(float)
    def mask(edges):
        x=np.zeros((6,6),np.bool_)
        for a,b in edges:x[a,b]=True
        return x
    # Link masks use sender, receiver; baseline timing and routed sender held fixed.
    all_links=mask([(a,b) for a in range(6) for b in range(6) if a!=b and b!=source_region])
    direct=mask([(4,0)])
    via6=mask([(4,5),(5,0)])
    via4=mask([(4,3),(3,0)])
    direct6=mask([(4,5)])
    all_except_direct=all_links.copy();all_except_direct[4,0]=False
    all_except_via6=all_links.copy();all_except_via6[5,0]=False
    all_except_via4=all_links.copy();all_except_via4[3,0]=False
    arms={'closed':mask([]),'direct_5_1':direct,'via_6':via6,'via_4':via4,'direct_5_6':direct6,'all_fixed':all_links,'all_minus_5_1':all_except_direct,'all_minus_6_1':all_except_via6,'all_minus_4_1':all_except_via4}
    rows=[]
    for i in range(128):
        d=int(ds[i%len(ds)]);a,b=map(int,rng.choice(d,2,replace=False));q0,q1=map(int,rng.choice(np.arange(1,9),2,replace=False))
        p=(q0*d+a,d);st=state('fresh');base=run(p,st);bz=tape(base)[0];z0=logit(base)
        # q0,b changes remainder only at fixed quotient. q1,a changes quotient only.
        # Compare a->b in both quotient contexts, subtracting a-matched response.
        conditions={'q0a':q0*d+a,'q0b':q0*d+b,'q1a':q1*d+a,'q1b':q1*d+b}
        results={}
        for arm,links in arms.items():
            results[arm]={}
            for cname,n in conditions.items():
                o=run(p,st,18,bz,source_region,at=start,xcf=raw(n,d),until=105,links=links,base=base)
                assert np.array_equal(tape(o)[0][:,[0,1,2,3,5],:10],bz[:,[0,1,2,3,5],:10])
                if cname=='q0a':
                    assert np.allclose(public(o),public(base),rtol=1e-5,atol=1e-5),'native edge schedule differs'
                if arm=='closed':
                    assert np.allclose(public(o).reshape(6,4)[[0,1,2,3,5]],public(base).reshape(6,4)[[0,1,2,3,5]],rtol=1e-5,atol=1e-5),'closed edges leak'
                results[arm][cname]=o
        results['natural']={name:run(p,st,16,bz,source_region,at=start,xcf=raw(n,d),until=105) for name,n in conditions.items()}
        row=dict(id=i,m=d,a=a,b=b,q0=q0,q1=q1)
        # Actual baseline opportunities for source->receiver via the selected routed channel.
        C=tape(base)[6];H=tape(base)[4]
        row['direct_opportunities']=int(np.sum(C[start:,0]==3))
        row['r6_to_r1_delayed_opportunities']=105-start
        for arm,outs in results.items():
            for rr in (0,4,5):
                zz={name:regional(o,base,rr) for name,o in outs.items()}
                key=arm+'_r'+str(rr+1)
                rem0=contrast(zz['q0b']-zz['q0a'],b,a,d)
                rem1=contrast(zz['q1b']-zz['q1a'],b,a,d)
                row[key+'_remainder']=.5*(rem0+rem1)
                row[key+'_quotient']=.5*(abs(contrast(zz['q1a']-zz['q0a'],b,a,d))+abs(contrast(zz['q1b']-zz['q0b'],b,a,d)))
                row[key+'_specificity']=row[key+'_remainder']-row[key+'_quotient']
                row[key+'_both_positive']=float(rem0>0 and rem1>0)
                row[key+'_numeric']=float(.5*(np.linalg.norm(zz['q0b']-zz['q0a'])+np.linalg.norm(zz['q1b']-zz['q1a'])))
            # source state trajectory invariance: same remainder across quotient vs different remainder
            ss={name:tape(o)[8][33:,4] for name,o in outs.items()}
            row[arm+'_source_state_remainder']=float(.5*(np.linalg.norm(ss['q0b']-ss['q0a'])+np.linalg.norm(ss['q1b']-ss['q1a'])))
            row[arm+'_source_state_quotient']=float(.5*(np.linalg.norm(ss['q1a']-ss['q0a'])+np.linalg.norm(ss['q1b']-ss['q0b'])))
        for name in ('5_1','6_1','4_1'):
            row['necessity_'+name]=row['all_fixed_r1_remainder']-row['all_minus_'+name+'_r1_remainder']
        row['fixed_vs_natural_r1']=row['all_fixed_r1_remainder']-row['natural_r1_remainder']
        rows.append(row)
        if (i+1)%32==0:print('PROGRESS',i+1,flush=True)
    def boot(key):
        a=np.asarray([x[key] for x in rows],float);d=np.asarray([x['m'] for x in rows]);blocks=[a[d==v] for v in np.unique(d)]
        rr=np.random.default_rng(241);bs=[]
        for _ in range(2000):
            ids=rr.integers(len(blocks),size=len(blocks));bs.append(np.concatenate([blocks[i] for i in ids]).mean())
        return dict(mean=float(a.mean()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)))
    metrics={key:boot(key) for key in rows[0] if key not in ('id','m','a','b','q0','q1')}
    summary=dict(ticks=q['runtime']['clock'],rate=q['rate'],source=5,receiver=1,start=start+1,end=105,cases=len(rows),divisors=len(set(x['m'] for x in rows)),baseline_exact=True,native_and_closed_controls_verified=True,metrics=metrics,limitations=['fixed native schedule restricts routing and delays, baseline generator public trace removes dynamic generator feedback; not natural unconstrained dynamics','open link reads live sender state at native delay or native routed selection; blocked links retain native messages; no changed weights','source incoming messages clamped for fixed-schedule arms; natural arm retains feedback; contrasts are not pure path effects in original dynamics','quotient/remainder factorial balances arithmetic labels but raw input changes differ; positive specificity is not proof of source computation, receiver may compute from operand information','R5 and R1 selected from prior experiment; no new site search; 128 synthetic cases, 61 divisor clusters expected, exploratory pointwise intervals'])
    out=pathlib.Path('locus_pathways');out.mkdir(exist_ok=True);(out/'rows.json').write_text(json.dumps(rows));(out/'summary.json').write_text(json.dumps(summary,indent=2))
    summary['metrics']={key:v for key,v in metrics.items() if '_r1_' in key or '_r6_remainder' in key or key.startswith('necessity_') or key.endswith('opportunities') or key.startswith('fixed_vs') or key in ('natural_source_state_remainder','natural_source_state_quotient','all_fixed_source_state_remainder','all_fixed_source_state_quotient')}
    print('RESULT',json.dumps(summary),flush=True)

if __name__=='__main__':main()
