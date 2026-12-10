"""Two extra regions: rare answer pulse at 13, answer latch at 17. Same six-region core and data."""
import argparse, hashlib, json, math, pathlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train import detach
from org_advance import encode, target, pred, digest, verify as verify_parent
from oracle_kernel import FastNetwork
P=pathlib.Path(__file__).resolve().parent
START=567000; TARGET=952381
REG=('W','b','V','c','R','rb','A','ab')
GROUPS=('seen_pairs','unseen_divisors','larger_n','larger_m')
FIELDS=('eligible','skipped','requests','grants','failures','policy_requests','explore_requests','successful_reads','memory_reads','memory_writes','first_grant_tick_sum','nonempty_memory_reads')

def packet(v):return np.array([((int(v)>>(2*j))&3)+1 for j in range(4)],np.float32)*np.float32(.5)
def randoms(seed,clock,exploration):
    # One independent stream per example; a separate stream for evaluation. Never depends on answer.
    rng=np.random.default_rng(np.random.SeedSequence([seed,clock//105]))
    return rng.random(105,dtype=np.float32), rng.random((105,6),dtype=np.float32) if exploration else np.ones((105,6),np.float32)
def setup(src,q):
    template=dict(src);template['model']=dict(q['model']);template['model']['W']=q['model']['W'][:,:22];template['model']['R']=q['model']['R'][:,:22]
    m=FastNetwork(template,False);m.head=nn.Linear(24,10)
    w=dict(q['model']);w['A']=torch.cat([w['A'],torch.zeros(6,7,2)],2);w['ab']=torch.cat([w['ab'],torch.full((6,2),-1.)],1)
    m.load_state_dict(w);mom={k:[v.clone() for v in vs] for k,vs in q['mom'].items()}
    for k in ('A','ab'):mom[k]=[torch.cat([v,torch.zeros_like(w[k][...,-2:])],-1) for v in mom[k]]
    opt=torch.optim.Adam(m.head.parameters(),lr=.0003);opt.load_state_dict(q['head_optimizer']);return m,mom,opt

def verify(q,src,d,rate,parent_sha):
    assert q['parent_sha']==parent_sha and q['digest']==digest(d) and q['rate']==rate
    assert START<=q['step']<=TARGET and q['step']*105==q['runtime']['clock'] and q['position']==q['step']%4096
    assert torch.equal(q['model']['gates'],src['model']['gates']) and all(torch.equal(q['model']['generator.'+k],v) for k,v in src['generator'].items())
    assert q['routes'].shape==(6,6) and q['routes'].sum(1).eq((q['step']-START)*105).all()
    s=q['stats'];assert s[2]==s[3]+s[4] and s[2]<=s[0] and s[5]+s[6]==int(q['routes'][:,4].sum()) and (rate!=0 or s[3]==s[7]==s[9]==s[11]==0)
    assert q['items'][:,0].sum()==q['step']-START
    for dd in (q['model'],q['runtime']):assert all(torch.isfinite(v).all() for v in dd.values() if torch.is_tensor(v) and v.is_floating_point())

@torch.no_grad()
def evaluate(m,pairs,rate,mem=True,sham=False):
    st=m.init_runtime();st['cooldown']=0;hit=loss=mae=invalid=0;tot=np.zeros(12,np.int64);helped=hit_helped=hit_unhelped=0
    for n,div in pairs:
        r=int(n)%int(div);draw,ex=randoms(8202,st['clock'],False)
        v=(r+1+int(n)*17) % int(div) if sham else r
        if sham and v==r:v=(r+1)%int(div)
        z,st,_=m.step(encode(n,div),st,packet(v),draw,ex,rate,mem);p=pred(z);ok=p==r;hit+=ok;loss+=F.binary_cross_entropy_with_logits(z,target(n,div)).item();mae+=abs(p-r);invalid+=int(p>=int(div))
        stats=st['stats'].numpy().copy();g=stats[3]>0;helped+=g;hit_helped+=g and ok;hit_unhelped+=(not g) and ok;tot+=stats
    return dict(count=len(pairs),correct=int(hit),exact=hit/len(pairs),bce=loss/len(pairs),mae=mae/len(pairs),invalid=invalid/len(pairs),grant_examples=int(helped),correct_grant=int(hit_helped),correct_no_grant=int(hit_unhelped),stats=dict(zip(FIELDS,tot.tolist())))

def smoke(m,q):
    st=m.init_runtime();draw=np.ones(105,np.float32);ex=np.zeros((105,6),np.float32);x=encode(339,6)
    # All regions forced to request at allowed opportunities, all rejected: ticks 13,39,65,91.
    a,sa,_=m.step(x,st,packet(3),draw,ex,0.03);b,sb,_=m.step(x,st,packet(55),draw,ex,0.03)
    assert torch.equal(a,b) and torch.equal(sa['s'],sb['s']) and sa['stats'][2:5].tolist()==[4,0,4] and sa['stats'][1]==4
    m.zero_grad(set_to_none=True);a.sum().backward();ga=[p.grad.clone() for p in m.parameters() if p.requires_grad];m.zero_grad(set_to_none=True);b.sum().backward();assert all(torch.equal(g,p.grad) for g,p in zip(ga,[p for p in m.parameters() if p.requires_grad]))
    draw[:]=0;z,ss,_=m.step(x,st,packet(3),draw,ex,.03);assert ss['stats'][3]==8 and ss['stats'][9]>0 and ss['stats'][7]>0 and torch.isfinite(z).all()
    # Denied answers never enter normal states or gradients; successful packets do.
    z2,_,_=m.step(x,st,packet(55),draw,ex,.03);assert not torch.equal(z,z2)
    print(json.dumps(dict(smoke='pass',denial_stats=sa['stats'].tolist(),grant_stats=ss['stats'].tolist())),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--rate',type=float,choices=[0.,.03],required=True);p.add_argument('--target',type=int,default=TARGET);p.add_argument('--out',default='oracle_run');p.add_argument('--smoke',action='store_true');p.add_argument('--quick',action='store_true',help='Local smoke only: truncate evaluation');a=p.parse_args();assert START<a.target<=TARGET;torch.set_num_threads(1);torch.manual_seed(11)
    src=torch.load(P/'inherited_core.pt',weights_only=True);parent=P/'run/checkpoint.pt';parent_sha=hashlib.sha256(parent.read_bytes()).hexdigest();q0=torch.load(parent,weights_only=True)
    with np.load(P/'dataset.npz') as f:d={k:f[k] for k in f.files}
    verify_parent(q0,src,d);assert q0['step']==START
    if a.quick:
        for k in GROUPS:d[k]=d[k][:4]
        # verify against full original data, not truncated smoke evaluations
        with np.load(P/'dataset.npz') as f:d_full={k:f[k] for k in f.files}
    else:d_full=d
    m,mom,opt=setup(src,q0);st=detach(q0['runtime']);st['cooldown']=0;cnt=q0['cnt'].clone();first=START;position=q0['position'];routes=torch.zeros(6,6,dtype=torch.long);stats=torch.zeros(12,dtype=torch.long)
    # item columns: attempts, hits, grant episodes, hits with grant, hits without grant after prior grant, hits without grant before prior grant, prior-grant no-help attempts, pre-grant no-help attempts
    items=torch.zeros(4096,8,dtype=torch.long);coverage=torch.zeros(4096,dtype=torch.bool);inherited=q0['online_coverage']|q0['audit_coverage'];out=P/a.out;out.mkdir(exist_ok=True);cp=out/'checkpoint.pt'
    if a.smoke:smoke(m,q0);return
    if cp.exists():
        q=torch.load(cp,weights_only=True);verify(q,src,d_full,a.rate,parent_sha);m.load_state_dict(q['model']);mom=q['mom'];opt.load_state_dict(q['optimizer']);st=q['runtime'];cnt=q['cnt'];first=q['step'];position=q['position'];routes=q['routes'];stats=q['stats'];items=q['items'];coverage=q['coverage']
    else:
        smoke(m,q0)
    assert first<=a.target
    # Recover log if previous process died between checkpoint commit and append.
    lp=out/'log.jsonl'
    if cp.exists():
        rows=[json.loads(l) for l in lp.read_text().splitlines()] if lp.exists() else []
        rows=[r for r in rows if r['step']<=first];
        if not rows or rows[-1]['step']<first:rows.append(q['metrics'])
        lp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    win=torch.zeros(12,dtype=torch.long);correct=window=loss_sum=grant_examples=grant_hits=0;start=time.monotonic()
    for i in range(first+1,a.target+1):
        item=position;n,div=d['train'][item];position=(position+1)%4096;r=int(n)%int(div);draw,ex=randoms(19419,st['clock'],True)
        z,st,drive=m.step(encode(n,div),st,packet(r),draw,ex,a.rate);y=target(n,div);loss=F.binary_cross_entropy_with_logits(z,y);m.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        with torch.no_grad():
            proposal=st['phase']+src['alpha']*src['scale']*drive;due=proposal>=1;st['phase']=proposal-due.float();cnt+=due.long()
            for name in REG:
                par=getattr(m,name);ma,sq=mom[name]
                for j in due.nonzero().flatten().tolist():
                    g=par.grad[j];ma[j].mul_(.9).add_(g,alpha=.1);sq[j].mul_(.999).addcmul_(g,g,value=.001);t=int(cnt[j]);den=sq[j].sqrt()/math.sqrt(1-.999**t)+1e-8;par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))
            opt.step()
        hit=pred(z)==r;g=int(st['stats'][3])>0;prior=bool(items[item,2]);items[item,0]+=1;items[item,1]+=hit;items[item,2]+=g;items[item,3]+=g and hit;items[item,4]+=(not g) and prior and hit;items[item,5]+=(not g) and (not prior) and hit;items[item,6]+=(not g) and prior;items[item,7]+=(not g) and (not prior)
        coverage[item]|=hit;routes+=st['routes'];v=st['stats'].clone();v[10]=int(st["stats"][10]);stats+=v;win+=v;st=detach(st);correct+=hit;window+=1;loss_sum+=loss.item();grant_examples+=g;grant_hits+=g and hit
        if i%1000==0 or i==a.target:
            metrics=dict(step=i,ticks=st['clock'],rate=a.rate,online=dict(exact=correct/window,bce=loss_sum/window,count=window,grant_examples=grant_examples,correct_grant=grant_hits,correct_no_grant=correct-grant_hits),coverage=dict(branch_unique=int(coverage.sum()),combined_unique=int((coverage|inherited).sum()),new_since_fork=int((coverage&~inherited).sum()),total=4096),window_stats=dict(zip(FIELDS,win.tolist())),stats=dict(zip(FIELDS,stats.tolist())),routes=routes.tolist(),state_l2=st['s'].norm().item(),regional_updates=cnt.tolist(),elapsed=round(time.monotonic()-start,2))
            # Same four fixed held-out sets, all evaluated without label access.
            if i%5000==0 or i==a.target:metrics['oracle_off']={k:evaluate(m,d[k],0.) for k in GROUPS}
            if i==a.target:
                dprobe={**{k:d[k] for k in GROUPS},'train_probe':d['train'][:4 if a.quick else 256]}
                metrics['interventions']={mode:{k:evaluate(m,pairs,rate,mem,sham) for k,pairs in dprobe.items()} for mode,rate,mem,sham in [('oracle_off',0.,True,False),('oracle_on',.03,True,False),('no_memory',.03,False,False),('wrong_answer',.03,True,True)]}
            metrics=json.loads(json.dumps(metrics)) # built-in scalars only, safe weights_only resume
            q=dict(model=m.state_dict(),mom=mom,optimizer=opt.state_dict(),runtime=st,cnt=cnt,step=i,position=position,rate=a.rate,parent_sha=parent_sha,digest=digest(d_full),routes=routes,stats=stats,items=items,coverage=coverage,metrics=metrics)
            verify(q,src,d_full,a.rate,parent_sha);torch.save(q,out/'checkpoint.tmp');(out/'checkpoint.tmp').replace(cp)
            with lp.open('a') as f:f.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics),flush=True);(out/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n');window=correct=grant_examples=grant_hits=0;loss_sum=0;win.zero_()
    assert st['clock']==a.target*105
    np.save(out/'item_history.npy',items.numpy());np.savetxt(out/'state.csv',st['s'].reshape(6,4).numpy(),delimiter=',');print('VERIFIED',a.rate,a.target*105,hashlib.sha256(cp.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
