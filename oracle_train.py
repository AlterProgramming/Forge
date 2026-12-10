"""Independent oracle requests with requester-local blackout and boundary-only persistent memory."""
import argparse, hashlib, json, math, pathlib, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train import detach
from org_advance import encode, target, pred, digest, verify as verify_parent
from oracle_kernel import FastNetwork
from extension import PERIOD,PREP,SAMPLES,STRIDE,collect,blocks,append,restore
P=pathlib.Path(__file__).resolve().parent
START=567000; TARGET=952381; RESET=3*4096; CAPACITY=32
REG=('W','b','V','c','R','rb','A','ab')
GROUPS=('seen_pairs','unseen_divisors','larger_n','larger_m')
FIELDS=('eligible_region_opportunities','unavailable_region_opportunities','requests','grants','failures','greedy_agree_requests','sampled_nongreedy_requests','successful_reads','memory_reads','memory_writes','first_grant_tick_sum','nonempty_memory_reads')

def packet(v):return np.array([((int(v)>>(2*j))&3)+1 for j in range(4)],np.float32)*np.float32(.5)
def randoms(seed,clock,exploration):
    # One independent stream per example; a separate stream for evaluation. Never depends on answer.
    rng=np.random.default_rng(np.random.SeedSequence([seed,clock//105]))
    return rng.random((105,6),dtype=np.float32), rng.random((105,6),dtype=np.float32) if exploration else np.ones((105,6),np.float32)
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
    s=q['stats'];assert s[2]==s[3]+s[4] and s[2]<=s[0] and s[5]+s[6]==int(q['routes'][:,4].sum()) and (rate!=0 or s[3]==s[7]==0)
    assert q['items'][:,0].sum()==q['step']-START
    assert q['model']['V'].shape[1]==7+(q['step']-START)//PERIOD and len(q['extensions'])==(q['step']-START)//PERIOD
    assert q['reset_count']==(q['step']-START)//RESET and q['write_count']<=q['reset_count']<=CAPACITY
    st=q['runtime'];assert st['special_memory'].shape==(CAPACITY,4) and st['cooldown'].shape==(6,) and st['special_mailbox'].shape==(6,)
    assert int(st['special_mailbox'].sum())<=6 and q['region_events'][0].sum()==s[2] and q['region_events'][1].sum()==s[4] and q['region_events'][2].sum()==s[3]
    assert q['region_events'][3].sum()<=13*s[4]+17*s[8] and q['region_events'][4].sum()==s[8]
    for dd in (q['model'],q['runtime']):assert all(torch.isfinite(v).all() for v in dd.values() if torch.is_tensor(v) and v.is_floating_point())

@torch.no_grad()
def evaluate(m,pairs,rate,mem=True,sham=False,archive=None):
    st=m.init_runtime();st['cooldown']=torch.zeros(6,dtype=torch.long);st['special_memory']=archive.clone() if archive is not None else torch.zeros(CAPACITY,4);hit=loss=mae=invalid=0;tot=np.zeros(12,np.int64);helped=hit_helped=hit_unhelped=0
    for n,div in pairs:
        r=int(n)%int(div);draw,ex=randoms(8202,st['clock'],False)
        v=(r+1+int(n)*17) % int(div) if sham else r
        if sham and v==r:v=(r+1)%int(div)
        z,st,_=m.step(encode(n,div),st,packet(v),draw,ex,rate,mem);p=pred(z);ok=p==r;hit+=ok;loss+=F.binary_cross_entropy_with_logits(z,target(n,div)).item();mae+=abs(p-r);invalid+=int(p>=int(div))
        stats=st['stats'].numpy().copy();g=stats[3]>0;helped+=g;hit_helped+=g and ok;hit_unhelped+=(not g) and ok;tot+=stats
    return dict(count=len(pairs),correct=int(hit),exact=hit/len(pairs),bce=loss/len(pairs),mae=mae/len(pairs),invalid=invalid/len(pairs),grant_examples=int(helped),correct_grant=int(hit_helped),correct_no_grant=int(hit_unhelped),stats=dict(zip(FIELDS,tot.tolist())))

def init_special(st):
    st['cooldown']=torch.zeros(6,dtype=torch.long);st['special_memory']=torch.zeros(CAPACITY,4);st['special_mailbox']=torch.zeros(6,dtype=torch.long);return st

def boundary(m,st,write_count,step):
    # Only one possible append per reset. The router's learned memory preference competes with a no-write option.
    # No label enters this selection; no overwrite, and no gradient from the next interval into this write.
    feat=torch.zeros(6,7);feat[:,:4]=st['s'].reshape(6,4)/4
    for j,p in enumerate((3,5,7)):feat[:,4+j]=2*((st['clock']-1)%p)/(p-1)-1
    with torch.no_grad():
        score=torch.einsum('ri,rij->rj',feat,m.A)+m.ab;score=score[:,5]-score[:,:4].max(1).values;score[st['cooldown']>st['clock']]=-1e9
        prob=torch.softmax(torch.cat([torch.zeros(1),score]),0).numpy();rng=np.random.default_rng(np.random.SeedSequence([6143,step]));choice=int(rng.choice(7,p=prob.astype(np.float64)/prob.astype(np.float64).sum()))-1
    archive=st['special_memory'].clone();written=False
    if choice>=0 and write_count<CAPACITY:
        v=st['s'].reshape(6,4)[choice].detach().clone()
        if v.abs().sum()>0:
            archive[write_count]=v;write_count+=1;written=True
    next_st=init_special(m.init_runtime());next_st['clock']=st['clock'];next_st['phase']=st['phase'];next_st['cooldown']=st['cooldown'];next_st['special_memory']=archive
    return next_st,write_count,dict(step=step,region=choice,written=written,entries=write_count)

def smoke(m,q):
    st=init_special(m.init_runtime());draw=np.ones((105,6),np.float32);ex=np.ones((105,6),np.float32);x=encode(339,6)
    # Force only R1 to choose the oracle at tick 13; suppress further eligible choices with a deterministic sample.
    A=m.A.detach().clone();ab=m.ab.detach().clone()
    with torch.no_grad():m.A.zero_();m.ab.zero_();m.ab[:,4:]=-10;m.ab[0,4]=10
    st['clock']=0
    a,sa,_=m.step(x,st,packet(3),draw,ex,0.03);b,sb,_=m.step(x,st,packet(55),draw,ex,0.03)
    assert torch.equal(a,b) and torch.equal(sa['s'],sb['s']) and sa['requests'].tolist()==[8,0,0,0,0,0] and sa['failures'].tolist()==[8,0,0,0,0,0] and sa['blackout'].tolist()==[93,0,0,0,0,0]
    assert sa['cooldown'].tolist()==[117,0,0,0,0,0] and torch.count_nonzero(sa['hist'][0,-1,:4])==0
    m.zero_grad(set_to_none=True);a.sum().backward();ga=[p.grad.clone() for p in m.parameters() if p.requires_grad];m.zero_grad(set_to_none=True);b.sum().backward();assert all(torch.equal(g,p.grad) for g,p in zip(ga,[p for p in m.parameters() if p.requires_grad]))
    draw[:,0]=0;z,ss,_=m.step(x,st,packet(3),draw,ex,.03);assert ss['grants'].tolist()==[8,0,0,0,0,0] and ss['blackout'].sum()==0 and ss['stats'][7]==8 and torch.isfinite(z).all()
    z2,_,_=m.step(x,st,packet(55),draw,ex,.03);assert not torch.equal(z,z2)
    # Independent draws at the same opportunity; R1 succeeds, R2 fails.
    with torch.no_grad():m.ab[1,4]=10
    z,ss,_=m.step(x,st,packet(3),draw,ex,.03);assert ss['grants'].tolist()==[8,0,0,0,0,0] and ss['failures'].tolist()==[0,8,0,0,0,0] and ss['blackout'][1]==93
    with torch.no_grad():m.ab[:,4:]=-10;m.ab[0,5]=10
    st['special_memory'][0]=torch.tensor([1.,2.,3.,4.]);z,ss,_=m.step(x,st,packet(3),draw,ex,-1.);assert ss['mem_reads'].tolist()==[1,0,0,0,0,0] and ss['blackout'][0]==17 and torch.equal(ss['special_memory'],st['special_memory'])
    z,ss2,_=m.step(x,ss,packet(3),draw,ex,-1.);assert ss2['mem_reads'].sum()==0
    # Boundary reset retains clock, memory and cooldown, clears recurrent state and quota.
    reset,w,info=boundary(m,ss2,1,START+RESET);assert reset['clock']==ss2['clock'] and torch.equal(reset['special_memory'][0],st['special_memory'][0]) and torch.count_nonzero(reset['s'])==0 and reset['special_mailbox'].sum()==0
    with torch.no_grad():m.A.copy_(A);m.ab.copy_(ab)
    print(json.dumps(dict(smoke='pass',independent_requests=True,denial_blackout=93,memory_blackout=17,archive_persistent=True)),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['prepared','shuffled'],required=True);p.add_argument('--rate',type=float,choices=[0.,.03],required=True);p.add_argument('--target',type=int,default=TARGET);p.add_argument('--out',default='oracle_run');p.add_argument('--smoke',action='store_true');p.add_argument('--quick',action='store_true',help='Local smoke only: truncate evaluation');a=p.parse_args();assert START<a.target<=TARGET;torch.set_num_threads(1);torch.manual_seed(11)
    src=torch.load(P/'inherited_core.pt',weights_only=True);parent=P/'run/checkpoint.pt';parent_sha=hashlib.sha256(parent.read_bytes()).hexdigest();q0=torch.load(parent,weights_only=True)
    with np.load(P/'dataset.npz') as f:d={k:f[k] for k in f.files}
    verify_parent(q0,src,d);assert q0['step']==START
    if a.quick:
        for k in GROUPS:d[k]=d[k][:4]
        # verify against full original data, not truncated smoke evaluations
        with np.load(P/'dataset.npz') as f:d_full={k:f[k] for k in f.files}
    else:d_full=d
    m,mom,opt=setup(src,q0);st=init_special(detach(q0['runtime']));baseline=.3;reset_count=write_count=0;region_events=torch.zeros(5,6,dtype=torch.long);boundary_events=[];cnt=q0['cnt'].clone();first=START;position=q0['position'];routes=torch.zeros(6,6,dtype=torch.long);stats=torch.zeros(12,dtype=torch.long)
    # item columns: attempts, hits, grant episodes, hits with grant, hits without grant after prior grant, hits without grant before prior grant, prior-grant no-help attempts, pre-grant no-help attempts
    items=torch.zeros(4096,8,dtype=torch.long);coverage=torch.zeros(4096,dtype=torch.bool);inherited=q0['online_coverage']|q0['audit_coverage'];out=P/a.out;out.mkdir(exist_ok=True);cp=out/'checkpoint.pt'
    if a.smoke:smoke(m,q0);return
    records=[];extensions=[]
    if cp.exists():
        q=torch.load(cp,weights_only=True);verify(q,src,d_full,a.rate,parent_sha);assert q['kind']==a.kind;records=q['records'];extensions=q['extensions'];restore(m,mom,q['model']['V'].shape[1]);m.load_state_dict(q['model']);mom=q['mom'];opt.load_state_dict(q['optimizer']);st=q['runtime'];cnt=q['cnt'];first=q['step'];position=q['position'];routes=q['routes'];stats=q['stats'];items=q['items'];coverage=q['coverage'];baseline=q['baseline'];reset_count=q['reset_count'];write_count=q['write_count'];region_events=q['region_events'];boundary_events=q['boundary_events']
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
    current_epoch=-1;perm=None
    for i in range(first+1,a.target+1):
        epoch=(i-START-1)//4096
        if epoch!=current_epoch:perm=np.random.default_rng(np.random.SeedSequence([7021,epoch])).permutation(4096);current_epoch=epoch
        item=int(perm[(i-START-1)%4096]);n,div=d['train'][item];position=(position+1)%4096;r=int(n)%int(div);draw,ex=randoms(19419,st['clock'],True)
        z,st,drive=m.step(encode(n,div),st,packet(r),draw,ex,a.rate);y=target(n,div);loss=F.binary_cross_entropy_with_logits(z,y);m.zero_grad(set_to_none=True);loss.backward();adv=max(-1.,min(1.,loss.item()-baseline));baseline=.995*baseline+.005*loss.item()
        # Score-function estimator for special-access decisions, using the existing task loss only.
        # BPTT remains truncated at 105 ticks; no later-block credit to the archive write.
        m.A.grad.add_(st['policy_A'],alpha=adv);m.ab.grad.add_(st['policy_b'],alpha=adv);torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        with torch.no_grad():
            proposal=st['phase']+src['alpha']*src['scale']*drive;due=proposal>=1;st['phase']=proposal-due.float();cnt+=due.long()
            for name in REG:
                par=getattr(m,name);ma,sq=mom[name]
                for j in due.nonzero().flatten().tolist():
                    g=par.grad[j];ma[j].mul_(.9).add_(g,alpha=.1);sq[j].mul_(.999).addcmul_(g,g,value=.001);t=int(cnt[j]);den=sq[j].sqrt()/math.sqrt(1-.999**t)+1e-8;par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))
            opt.step()
        hit=pred(z)==r;g=int(st['stats'][3])>0;prior=bool(items[item,2]);items[item,0]+=1;items[item,1]+=hit;items[item,2]+=g;items[item,3]+=g and hit;items[item,4]+=(not g) and prior and hit;items[item,5]+=(not g) and (not prior) and hit;items[item,6]+=(not g) and prior;items[item,7]+=(not g) and (not prior)
        coverage[item]|=hit;routes+=st['routes'];region_events+=torch.stack([st[k] for k in ('requests','failures','grants','blackout','mem_reads')]);v=st['stats'].clone();v[10]=int(st["stats"][10]);stats+=v;win+=v;st=detach(st);correct+=hit;window+=1;loss_sum+=loss.item();grant_examples+=g;grant_hits+=g and hit
        phase=(i-START)%PERIOD
        if phase==0 or (phase>PERIOD-PREP and (phase-(PERIOD-PREP))%STRIDE==0):
            records.append(collect(st,encode(n,div)))
        if phase==0:
            assert len(records)==SAMPLES
            # Paired, frozen immediate comparison from this parent; no selection using evaluation.
            probe=np.concatenate([d[k][:4 if a.quick else 128] for k in ('seen_pairs','unseen_divisors')])
            old=evaluate(m,probe,-1.,False);b=blocks(records,a.kind,i)
            before={k:getattr(m,k).detach().clone() for k in REG};oldmom={k:[v.clone() for v in mom[k]] for k in REG};oldk=m.k
            def trial(kind,seed):
                append(m,mom,blocks(records,kind,seed));result=evaluate(m,probe,-1.,False)
                for k in before:setattr(m,k,nn.Parameter(before[k].clone()));mom[k]=[v.clone() for v in oldmom[k]]
                m.k=oldk;return result
            prepared=trial('prepared',i);null=[trial('shuffled',i+j) for j in range(3 if a.quick else 19)]
            # Commit only the preassigned proposal; no held-out selection.
            append(m,mom,b);own=prepared if a.kind=='prepared' else null[0]
            other=null[0] if a.kind=='prepared' else prepared
            rank_p=(1+sum(r['bce']<=prepared['bce'] for r in null))/(1+len(null))
            for k in before:
                dim=2 if k in ('W','b','R','rb') else 1;assert torch.equal(getattr(m,k).detach().narrow(dim,0,before[k].shape[dim]),before[k])
            extensions.append(dict(step=i,ticks=i*105,kind=a.kind,modules=m.k,params=m.params(),parent=old,own=own,other=other,prepared=prepared,shuffled_null=null,rank_p_bce=rank_p,records_sha=hashlib.sha256(torch.stack(records).numpy().tobytes()).hexdigest()));records=[]
        if (i-START)%RESET==0:
            st,write_count,info=boundary(m,st,write_count,i);reset_count+=1;boundary_events.append(info);stats[9]=write_count;win[9]+=int(info['written'])
        if i%1000==0 or i==a.target:
            metrics=dict(step=i,ticks=st['clock'],rate=a.rate,kind=a.kind,modules=m.k,parameters=m.params(),extensions=extensions,preparation_records=len(records),online=dict(exact=correct/window,bce=loss_sum/window,count=window,grant_examples=grant_examples,correct_grant=grant_hits,correct_no_grant=correct-grant_hits),coverage=dict(branch_unique=int(coverage.sum()),combined_unique=int((coverage|inherited).sum()),new_since_fork=int((coverage&~inherited).sum()),total=4096),window_stats=dict(zip(FIELDS,win.tolist())),stats=dict(zip(FIELDS,stats.tolist())),routes=routes.tolist(),state_l2=st['s'].norm().item(),regional_updates=cnt.tolist(),region_events=region_events.tolist(),reset_count=reset_count,write_count=write_count,boundary_events=boundary_events,archive=st['special_memory'][:write_count].tolist(),elapsed=round(time.monotonic()-start,2))
            # Same four fixed held-out sets, all evaluated without label access.
            if i%5000==0 or i==a.target:metrics['oracle_off']={k:evaluate(m,d[k],-1.,False) for k in GROUPS}
            if i==a.target:
                dprobe={**{k:d[k] for k in GROUPS},'train_probe':d['train'][:4 if a.quick else 256]}
                metrics['interventions']={mode:{k:evaluate(m,pairs,rate,mem,sham,st['special_memory']) for k,pairs in dprobe.items()} for mode,rate,mem,sham in [('oracle_off',-1.,False,False),('archive_only',-1.,True,False),('oracle_on',.03,True,False),('no_memory',.03,False,False),('all_denied',0.,True,False),('wrong_answer',.03,True,True)]}
            if i==a.target and m.k>7:
                # Knock out the added modules, without changing old weights or using oracle/archives.
                with torch.no_grad():
                    vv=m.V.clone();cc=m.c.clone();m.V[:,7:].zero_();m.c[:,7:].zero_()
                    metrics['extension_ablation']={k:evaluate(m,pairs,-1.,False) for k,pairs in dprobe.items()}
                    m.V.copy_(vv);m.c.copy_(cc)
            metrics=json.loads(json.dumps(metrics)) # built-in scalars only, safe weights_only resume
            q=dict(kind=a.kind,records=records,extensions=extensions,model=m.state_dict(),mom=mom,optimizer=opt.state_dict(),runtime=st,cnt=cnt,step=i,position=position,rate=a.rate,parent_sha=parent_sha,digest=digest(d_full),routes=routes,stats=stats,items=items,coverage=coverage,metrics=metrics,baseline=baseline,reset_count=reset_count,write_count=write_count,region_events=region_events,boundary_events=boundary_events)
            verify(q,src,d_full,a.rate,parent_sha);torch.save(q,out/'checkpoint.tmp');(out/'checkpoint.tmp').replace(cp)
            with lp.open('a') as f:f.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics),flush=True);(out/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n');window=correct=grant_examples=grant_hits=0;loss_sum=0;win.zero_()
    assert st['clock']==a.target*105
    np.save(out/'item_history.npy',items.numpy());np.savetxt(out/'state.csv',st['s'].reshape(6,4).numpy(),delimiter=',');print('VERIFIED',a.rate,a.target*105,hashlib.sha256(cp.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
