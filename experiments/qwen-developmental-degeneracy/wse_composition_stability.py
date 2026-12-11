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
args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed)
started=time.perf_counter()
q=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float32).eval()
for p in q.parameters():p.requires_grad_(False)
tok=AutoTokenizer.from_pretrained(args.model)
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


# Continuation from the exact acquired A checkpoint. Fresh optimizer for all arms
# because the previous artifact did not save its optimizer. Same 4-step examples,
# same losses, parameter counts and Qwen calls. Only state feeding differs.
import os
assert os.path.isfile("previous/acquired_A.pt")
a=A()
a.load_state_dict(torch.load("previous/acquired_A.pt",map_location="cpu",weights_only=True))
initial=copy.deepcopy(a.state_dict())
g=torch.Generator().manual_seed(93000+args.seed)
orders=[a_batch(args.batch,4,g) for _ in range(args.a_steps)]
# Novel fixed trajectories and paired histories with common true intermediate state.
# These measurements are never used as training objectives.
tg=torch.Generator().manual_seed(80812)
held={}
for L in (4,8,16,32,64):
    held[str(L)]=a_batch(32,L,tg)
# Construct distinct prefixes ending at same abstract state, then a common suffix.
s0=torch.arange(4).repeat_interleave(8)
p0=torch.randint(0,4,(32,4),generator=tg)
p1=torch.randint(0,4,(32,4),generator=tg)
end=a_labels(s0,p0)[:,-1]
# Find the initial state of the other prefix by exhaustive inversion.
starts=torch.arange(4)[:,None].expand(4,32)
ends=starts.clone()
for k in range(4): ends=perms[p1[:,k][None,:],ends]
s1=(ends==end[None,:]).long().argmax(0)
suffix=torch.randint(0,4,(32,32),generator=tg)
testpack={"held":{k:[v.tolist() for v in vv] for k,vv in held.items()},"same_state_pairs":[x.tolist() for x in (s0,p0,s1,p1,suffix)]}
with open("composition_splits.json","w") as f:json.dump(testpack,f)
def delta(a,b):return float((a-b).square().mean().sqrt())
@torch.no_grad()
def diagnostics(m):
    out={}
    for key,(s,e,y) in held.items():
        z=anchors[s];reset=z.clone();pert=z.clone();prev=z.clone();zs=[];correct=[];resetdist=[];perturb=[];motion=[];target=[];readcorrect=[]
        for k in range(e.shape[1]):
            z=m.step(z,e[:,k])
            reset=m.step(anchors[s if k==0 else y[:,k-1]],e[:,k])
            pert=m.step(pert,e[:,k])
            if k==0:
                # Fixed perturbation, unrelated to labels, applied once.
                noise=torch.randn(pert.shape,generator=torch.Generator().manual_seed(8881))
                pert=rms(pert+.10*rms(noise))
            zs.append(z);correct.append(int((canonical(z).argmax(-1)==y[:,k]).sum()))
            resetdist.append(delta(z,reset));perturb.append(delta(z,pert));motion.append(delta(z,prev));target.append(delta(z,anchors[y[:,k]]));prev=z
            if k+1 in (1,4,8,16,32,64):readcorrect.append([k+1,int((m.decode(z).argmax(-1)==y[:,k]).sum())])
        Z=torch.stack(zs,1)
        out[key]={"n":len(s),"anchor_correct_by_tick":correct,"qwen_read_correct":readcorrect,
                  "closed_loop_vs_reset_rms":resetdist,"single_perturbation_rms":perturb,"motion_rms":motion,"target_rms":target,
                  "variance_by_tick":Z.var(0,unbiased=False).mean(-1).tolist(),"rank_final":effrank(z)}
    z0=anchors[s0];z1=anchors[s1]
    for k in range(4):z0=m.step(z0,p0[:,k]);z1=m.step(z1,p1[:,k])
    d=[delta(z0,z1)];ag=[float((canonical(z0).argmax(-1)==canonical(z1).argmax(-1)).float().mean())]
    for k in range(suffix.shape[1]):
        z0=m.step(z0,suffix[:,k]);z1=m.step(z1,suffix[:,k])
        d.append(delta(z0,z1));ag.append(float((canonical(z0).argmax(-1)==canonical(z1).argmax(-1)).float().mean()))
    out["same_state_different_histories"]={"latent_rms":d,"anchor_agreement":ag}
    return out
r={"seed":args.seed,"model":args.model,"model_commit":getattr(q.config,"_commit_hash",None),"args":vars(args),"previous_checkpoint_sha256":hashlib.sha256(open("previous/acquired_A.pt","rb").read()).hexdigest(),"test_sha256":hashlib.sha256(open("composition_splits.json","rb").read()).hexdigest(),"training_batch_seed":93000+args.seed,"rows":[],"limitations":["A uses explicit state labels, not autonomous discovery.","Same-state convergence alone may be collapse; inspect transition identity and distinct-state variance together.","Fresh optimizer in all continuation arms; prior optimizer unavailable.","No phase B training in this run; tests prerequisite for developmental reuse."]}
def save():
    r.update(seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counts=counts)
    with open("composition_results.json","w") as f:json.dump(r,f,indent=2)
r["initial"]=diagnostics(a);save()
for arm in ("prior_rollout","teacher_reset","noisy_rollout"):
    m=A();m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.0003)
    row={"arm":arm,"loss":[],"snapshots":{},"params":sum(p.numel() for p in m.parameters())}
    r["rows"].append(row);c0=counts.copy();fw=bw=0.;st=time.perf_counter()
    ng=torch.Generator().manual_seed(70000+args.seed)
    for i,(s,e,y) in enumerate(orders,1):
        opt.zero_grad(set_to_none=True);tt=time.perf_counter();z=anchors[s];loss=0.
        for k in range(e.shape[1]):
            if k:
                if arm=="teacher_reset":z=anchors[y[:,k-1]]
                if arm=="noisy_rollout":z=rms(z+.10*rms(torch.randn(z.shape,generator=ng)))
            z=m.step(z,e[:,k])
            loss=loss+F.cross_entropy(12*canonical(z),y[:,k])+.5*(z-anchors[y[:,k]]).square().mean()
        loss=loss/e.shape[1]+F.cross_entropy(m.decode(z),y[:,-1])
        fw+=time.perf_counter()-tt;tt=time.perf_counter();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();bw+=time.perf_counter()-tt
        row["loss"].append(float(loss.detach()))
        if i in (40,120,args.a_steps):
            # Full held-out diagnostics and model fingerprint, identical in all arms.
            row["snapshots"][str(i)]=diagnostics(m)
            row["operator_fingerprint"]=inspect_A(m)["1"]
            row["cost"]={"train_forward_seconds":fw,"train_backward_optimizer_seconds":bw,"wall_seconds":time.perf_counter()-st,**{k:counts[k]-c0[k] for k in counts}}
            torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"step":i},f"composition_{arm}_{i}.pt")
            save()
            print("DEVELOPMENT",arm,i,json.dumps({k:{"terminal_target_rms":v["target_rms"][-1],"reset_rms":v["closed_loop_vs_reset_rms"][-1],"perturbation_rms":v["single_perturbation_rms"][-1],"rank":v["rank_final"],"read_correct":v["qwen_read_correct"][-1]} for k,v in row["snapshots"][str(i)].items() if k!="same_state_different_histories"}),flush=True)
save()
