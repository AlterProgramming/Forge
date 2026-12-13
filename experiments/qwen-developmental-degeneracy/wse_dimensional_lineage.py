"""Causal acquisition of a second operator using an independently acquired Qwen-readable operator.
Controlled scaffold: phase A receives explicit state-transition targets. Phase B receives only
terminal outcomes, not latent labels. This is a mechanistic sufficiency test, not autonomous discovery.
"""
import argparse,copy,hashlib,json,math,random,resource,time
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
p=argparse.ArgumentParser()
p.add_argument("--seed",type=int,required=True)
p.add_argument("--a-steps",type=int,default=240)
p.add_argument("--b-steps",type=int,default=160)
p.add_argument("--batch",type=int,default=12)
p.add_argument("--model",default="Qwen/Qwen3-0.6B")
p.add_argument("--new-steps",type=int,default=120)
args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed)
started=time.perf_counter()
import os
with open("previous/composition_results.json") as ff: previous_meta=json.load(ff)
revision=previous_meta.get("model_commit")
q=AutoModelForCausalLM.from_pretrained(args.model,revision=revision,torch_dtype=torch.float32).eval()
for p in q.parameters():p.requires_grad_(False)
tok=AutoTokenizer.from_pretrained(args.model,revision=revision)
ids=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
assert all(len(x)==1 for x in ids),ids
E=q.get_input_embeddings().weight.detach()[[x[0] for x in ids]].clone()
D=E.shape[-1];scale=float(E[:4].square().mean().sqrt())
def rms(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
# Anchors calibrated to actual native token embeddings, not task answer vectors supplied at inference.
anchors=rms(E[:4])
perms=torch.tensor([[1,2,3,0],[1,0,2,3],[0,2,1,3],[0,1,3,2]])
counts={"A_reads":0,"B_reads":0,"positions":0}
def read(parts,kind):
    x=torch.stack(parts,1)
    counts[kind+"_reads"]+=1;counts["positions"]+=x.shape[0]*x.shape[1]
    return rms(q.model(inputs_embeds=x,use_cache=False).last_hidden_state[:,-1].float())
class A(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(2*D,128);self.up=nn.Linear(128,D)
        self.head=nn.Linear(D,4)
    def step(self,z,e):
        h=read([E[5].expand_as(z),z*scale,E[e]],"A")
        return rms(self.up(F.silu(self.down(torch.cat([z,h],-1))))+.1*z)
    def decode(self,z):
        h=read([E[5].expand_as(z),z*scale,E[7].expand_as(z)],"A")
        return self.head(h)
def canonical(z):return z@anchors.T/D
def a_labels(s,ev):
    ys=[]
    for e in ev.T:s=perms[e,s];ys.append(s)
    return torch.stack(ys,1)
def a_batch(n,L,g):
    s=torch.randint(0,4,(n,),generator=g);ev=torch.randint(0,4,(n,L),generator=g)
    return s,ev,a_labels(s,ev)
# Phase A training uses only 1--3 operations. Held-out sequences are fixed by separate generator,
# and A evaluation uses exhaustive one-step transitions or novel lengths >=4.
g=torch.Generator().manual_seed(371000)
a_tests={}
s=torch.arange(4).repeat_interleave(4);e=torch.arange(4).repeat(4)[:,None]
a_tests["1"]=(s,e,a_labels(s,e))
for L in (4,8,16):a_tests[str(L)]=a_batch(48,L,g)
def effrank(z):
    v=torch.linalg.svdvals((z-z.mean(0)).float())
    p=v.square();p=p/p.sum().clamp_min(1e-12)
    return float(torch.exp(-(p*p.clamp_min(1e-12).log()).sum()))
@torch.no_grad()
def inspect_A(m):
    out={}
    for L,(s,ev,y) in a_tests.items():
        z=anchors[s];states=[]
        for k in range(ev.shape[1]):z=m.step(z,ev[:,k]);states.append(z)
        Z=torch.stack(states,1);pred=canonical(z).argmax(-1);native=m.decode(z)
        # Store exact 16-transition fingerprint for comparing persistence of the operator.
        out[L]={"anchor_correct":int((pred==y[:,-1]).sum()),"qwen_correct":int((native.argmax(-1)==y[:,-1]).sum()),"n":len(y),
          "transition_correct_by_tick":(canonical(Z).argmax(-1)==y).sum(0).tolist(),
          "variance_by_tick":Z.var(0,unbiased=False).mean(-1).tolist(),
          "effective_rank":effrank(z),"qwen_nll":float(F.cross_entropy(native,y[:,-1]))}
        if L=="1":out[L]["fingerprint"]=z.cpu().tolist()
    return out



# Fixed subspaces fitted only on calibration trajectories, never on evaluation
# examples or on future checkpoints for training interventions.
# PCA directions are descriptive axes, not assumed to be computational modules.
import itertools
R=3
arms=("preserve","early_suppress","orthogonal_sham","recent_suppress")
conditions=("prior_rollout","teacher_reset","noisy_rollout")
def ckpt(cond,i):
    return torch.load(f"previous/composition_{cond}_{i}.pt",map_location="cpu",weights_only=True)
def load(cond,i):
    m=A();m.load_state_dict(ckpt(cond,i)["model"]);return m
cg=torch.Generator().manual_seed(411202612)
eg=torch.Generator().manual_seed(822202612)
# Separate exact sequences, including initial states. No test trajectory used
# for fitting directions. Reject duplicates explicitly.
seen=set()
def unique(n,L,g):
    S=[];Evs=[]
    while len(S)<n:
        s=int(torch.randint(0,4,(1,),generator=g));ev=tuple(torch.randint(0,4,(L,),generator=g).tolist())
        k=(s,ev)
        if k in seen:continue
        seen.add(k);S.append(s);Evs.append(ev)
    s=torch.tensor(S);ev=torch.tensor(Evs);return s,ev,a_labels(s,ev)
cal=unique(64,8,cg)
held={str(L):unique(32,L,eg) for L in (8,16,32)}
# The first 80 continuation minibatches match the original exposure after step
# 120. The preserve arm is therefore a reproducibility control at step 200.
tg=torch.Generator().manual_seed(93000+args.seed)
orders=[a_batch(args.batch,4,tg) for _ in range(120+args.new_steps)][120:]
with open("lineage_splits.json","w") as ff:
    json.dump({"cal":[v.tolist() for v in cal],"held":{k:[v.tolist() for v in x] for k,x in held.items()},
               "continuation":[[v.tolist() for v in x] for x in orders]},ff)
@torch.no_grad()
def trajectory(m,data):
    s,e,y=data;z=anchors[s];out=[]
    for t in range(e.shape[1]):z=m.step(z,e[:,t]);out.append(z)
    return torch.stack(out,1)
def pca(Z):
    X=Z.reshape(-1,D);mu=X.mean(0);_,sing,V=torch.linalg.svd(X-mu,full_matrices=False)
    return mu,V.T.contiguous(),sing
def energy(x):return float(x.square().mean())
def rank(x):
    X=x.reshape(-1,D);s=torch.linalg.svdvals(X-X.mean(0));w=s.square();w=w/w.sum().clamp_min(1e-12)
    return float(torch.exp(-(w*w.clamp_min(1e-12).log()).sum()))
def proj(x,U):return (x@U)@U.T
def residual(x,U):return x-proj(x,U)
def align(U,V):return torch.linalg.svdvals(U.T@V).tolist()
def conditional(Z,y,U):
    # Between-state and within-state dispersion. Same terminal abstract state
    # can have different histories; a collapse can reduce both.
    X=Z.reshape(-1,D);Y=y.reshape(-1);X=X-X.mean(0)
    if U is not None:X=X@U
    total=X.square().sum()
    between=sum((Y==i).sum()*(X[Y==i].mean(0).square().sum()) for i in range(4) if (Y==i).any())
    return {"between_fraction":float(between/total.clamp_min(1e-12)),
            "total_variance":float(total/X.shape[0]),"between_variance":float(between/X.shape[0])}
def describe(Z,y,mu,U,V):
    X=Z.reshape(-1,D);X=X-X.mean(0)
    N=residual(X,U)
    return {"rank":rank(X),"terminal_rank":rank(Z[:,-1]),"residual_rank":rank(N),
      "old_fraction":energy(proj(X,U))/max(energy(X),1e-12),
      "new_fraction":energy(N)/max(energy(X),1e-12),
      "recent_fraction":energy(proj(X,V))/max(energy(X),1e-12),
      "old_variance":energy(proj(X,U)),"outside_old_variance":energy(N),
      "old_conditional":conditional(Z,y,U),"recent_conditional":conditional(Z,y,V),
      "all_conditional":conditional(Z,y,None),
      "mean_drift_rms":float((Z.reshape(-1,D).mean(0)-mu).square().mean().sqrt())}
def random_basis(U,V):
    gen=torch.Generator().manual_seed(6121200+args.seed)
    X=torch.randn(D,R,generator=gen);X=X-U@(U.T@X);X=X-V@(V.T@X)
    return torch.linalg.qr(X).Q
def perturb(z,mode,mu,U,V,W):
    c=z-mu;old=proj(c,U);n=old.norm(dim=-1,keepdim=True)
    if mode=="preserve":return z
    if mode=="early_suppress":return z-old
    # Equal displacement energy and rank, orthogonal to old/recent bases.
    # Scale detached to avoid introducing a gradient through the energy matching.
    direction=proj(c,W if mode=="orthogonal_sham" else V)
    d=direction.norm(dim=-1,keepdim=True)
    return z-direction*(n/d.clamp_min(1e-8)).detach()
@torch.no_grad()
def causal(m,data,mu,U,V,W):
    s,e,y=data
    result={}
    base=trajectory(m,data)
    for mode in ("early_suppress","orthogonal_sham","recent_suppress"):
        z=anchors[s];diff=[];read=[];actual=[];k0=3
        for k in range(e.shape[1]):
            if k==k0:
                pz=perturb(z,mode,mu,U,V,W)
                actual.append(float((pz-z).square().mean().sqrt()));z=pz
            z=m.step(z,e[:,k])
            if k>=k0:diff.append(float((z-base[:,k]).square().mean().sqrt()))
            if k in (k0,e.shape[1]-1):
                h=m.decode(z);h0=m.decode(base[:,k]);read.append({"tick":k+1,"logit_rms":float((h-h0).square().mean().sqrt()),
                 "prediction_change":float((h.argmax(-1)!=h0.argmax(-1)).float().mean())})
        result[mode]={"input_displacement_rms":actual[0],"delayed_state_rms":diff,"readout":read}
    return result
r={"seed":args.seed,"model":args.model,"model_commit":getattr(q.config,"_commit_hash",None),"args":vars(args),
   "torch":torch.__version__,"rank_cutoff":R,"previous_archive_id":os.environ.get("PREVIOUS_ARTIFACT"),
   "previous_checkpoint_sha256":{f"{c}_{i}":hashlib.sha256(open(f"previous/composition_{c}_{i}.pt","rb").read()).hexdigest() for c in conditions for i in (40,120,200)},
   "splits_sha256":hashlib.sha256(open("lineage_splits.json","rb").read()).hexdigest(),"historical":{},"continuation":[],
   "limitations":["PCA subspaces are descriptive, not uniquely identifiable learned operators.",
    "Earlier subspace rank fixed at 3 before observing this experiment; rotation and drift may appear as novelty.",
    "Orthogonal sham matches displacement norm, not semantic content or gradient pathways; all Qwen call counts are matched in training.",
    "Recent suppression is along a fitted residual direction with displacement norm matched to early suppression, not a pure projection.",
    "Training remains explicitly transition-supervised; not proof of autonomous acquisition.",
    "Historical checkpoint 200 is used for retrospective measurements only, not to choose interventions."]}
def save():
    r.update(seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counts=counts)
    with open("lineage_results.json","w") as ff:json.dump(r,ff,indent=2)
bases={}
for cond in conditions:
    m40=load(cond,40);m120=load(cond,120)
    Z40=trajectory(m40,cal);Z120=trajectory(m120,cal)
    mu,Uall,sv=pca(Z40);U=Uall[:,:R]
    m2,Vall,sv2=pca(residual(Z120.reshape(-1,D)-mu,U));V=Vall[:,:R]
    V=torch.linalg.qr(V-U@(U.T@V)).Q
    W=random_basis(U,V)
    bases[cond]=(mu,U,V,W)
    rec={}
    for i in (40,120,200):
        m=load(cond,i);C=trajectory(m,cal);_,Q,S=pca(C)
        out={}
        for key,data in held.items():
            Z=trajectory(m,data);out[key]=describe(Z,data[2],mu,U,V)
            if key=="16":out[key]["causal"]=causal(m,data,mu,U,V,W)
        rec[str(i)]={"early_subspace_cosines":align(U,Q[:,:R]),"spectrum":S[:16].tolist(),"held":out}
        print("LINEAGE",cond,i,json.dumps({k:{j:v[j] for j in ("rank","terminal_rank","old_fraction","new_fraction","residual_rank")} for k,v in out.items()}),flush=True)
    r["historical"][cond]=rec;save()
torch.save({c:{"mean":a,"early":b,"recent":d,"sham":e} for c,(a,b,d,e) in bases.items()},"lineage_bases.pt")
# Continue only the ordinary lineage. Same paired checkpoint and optimizer,
# fixed interventions throughout learning, all interventions OFF during tests.
mu,U,V,W=bases["prior_rollout"]
initial=ckpt("prior_rollout",120)
for arm in arms:
    m=A();m.load_state_dict(initial["model"])
    opt=torch.optim.AdamW(m.parameters(),lr=.0003);opt.load_state_dict(copy.deepcopy(initial["optimizer"]))
    row={"arm":arm,"snapshots":{},"loss":[]};r["continuation"].append(row)
    c0=counts.copy();fw=bw=0.;st=time.perf_counter()
    def snapshot(i):
        vals={}
        for key,data in held.items():
            Z=trajectory(m,data);v=describe(Z,data[2],mu,U,V)
            with torch.no_grad():
                h=m.decode(Z[:,-1]);v["read_correct"]=int((h.argmax(-1)==data[2][:,-1]).sum());v["n"]=len(h)
                v["nll"]=float(F.cross_entropy(h,data[2][:,-1]))
            if key=="16":v["causal"]=causal(m,data,mu,U,V,W)
            vals[key]=v
        row["snapshots"][str(i)]=vals
        row["cost"]={"forward_seconds":fw,"backward_optimizer_seconds":bw,"wall_seconds":time.perf_counter()-st,**{k:counts[k]-c0[k] for k in counts}}
        save()
        print("DEVELOPMENT",arm,i,json.dumps({k:{j:v[j] for j in ("rank","old_fraction","new_fraction","residual_rank","outside_old_variance","read_correct","nll")} for k,v in vals.items()}),flush=True)
    snapshot(0)
    for i,(s,e,y) in enumerate(orders,1):
        opt.zero_grad(set_to_none=True);tt=time.perf_counter();z=anchors[s];loss=0.;ds=[]
        for k in range(e.shape[1]):
            if k:
                zz=perturb(z,arm,mu,U,V,W);ds.append(float((zz-z).detach().square().mean().sqrt()));z=zz
            z=m.step(z,e[:,k])
            loss=loss+F.cross_entropy(12*canonical(z),y[:,k])+.5*(z-anchors[y[:,k]]).square().mean()
        loss=loss/e.shape[1]+F.cross_entropy(m.decode(z),y[:,-1])
        fw+=time.perf_counter()-tt;tt=time.perf_counter();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();bw+=time.perf_counter()-tt
        row["loss"].append({"loss":float(loss.detach()),"displacement_rms":ds})
        if i in (40,80,args.new_steps):
            snapshot(i);torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"step":120+i},f"lineage_{arm}_{120+i}.pt")
    save()
