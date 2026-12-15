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
p.add_argument("--restore",type=int,default=80)
args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed)
started=time.perf_counter()
import os
with open("previous/lineage_results.json") as ff: previous_meta=json.load(ff)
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


# A is the exact previously developed WSE operator. No future-task labels used to
# train or select it. Each event is an independent one-step transform; this avoids
# conflating A's known self-composition failure with the new inheritance test.
path="previous/lineage_preserve_240.pt"
a=A();a.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
a.eval();a.requires_grad_(False)
with torch.no_grad():
    ss=torch.arange(4).repeat_interleave(4);ee=torch.arange(4).repeat(4);yy=perms[ee,ss]
    zz=a.step(anchors[ss],ee);hh=a.decode(zz)
    a_check={"n":16,"anchor_correct":int((canonical(zz).argmax(-1)==yy).sum()),"qwen_correct":int((hh.argmax(-1)==yy).sum()),"true":yy.tolist(),"read":hh.argmax(-1).tolist(),"fingerprint":zz.tolist()}
# B sees every raw start state and event, plus A's actual latent output.
# Its two new tasks are sum mod 4 and bitwise XOR of independent transformations.
# Both can in principle be solved without A. A is not a forced bottleneck.
def examples(task,L,n,seed,seen):
    g=random.Random(seed);rows=[]
    while len(rows)<n:
        ss=tuple(g.randrange(4) for _ in range(L));ee=tuple(g.randrange(4) for _ in range(L))
        if (ss,ee) in seen:continue
        seen.add((ss,ee));out=[int(perms[e,s]) for s,e in zip(ss,ee)]
        y=0
        for v in out:y=(y+v)%4 if task==0 else y^v
        rows.append((task,ss,ee,y))
    return rows
train={};test={}
for task in range(2):
    seen=set()
    for L,n in ((2,160),(3,512)):train[task,L]=examples(task,L,n,100201+task*100+L,seen)
    for L in (2,4,8):test[task,L]=examples(task,L,64,200301+task*100+L,seen)
def pack(x):return {str(k):v for k,v in x.items()}
groups={L:train[0,L]+train[1,L] for L in (2,3)}
rng=random.Random(31800+args.seed)
orders=[rng.sample(groups[2+i%2],args.batch) for i in range(args.b_steps)]
with open("inheritance_splits.json","w") as f:json.dump({"train":pack(train),"test":pack(test),"batches":orders},f)
def batch(rows):return [torch.tensor([r[i] for r in rows],dtype=torch.long) for i in range(4)]
class B(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(3*D,128);self.up=nn.Linear(128,D);self.head=nn.Linear(D,4)
    def step(self,z,v,t,s,e,indirect=False):
        h=read([E[8+t],z*scale,v*scale,E[s],E[e]],"B")
        return rms(z+.2*self.up(F.silu(self.down(torch.cat((z,h,torch.zeros_like(v) if indirect else v),-1)))))
    def decode(self,z,t):
        return self.head(read([E[8+t],z*scale,E[7].expand_as(z)],"B"))
def run(m,t,s,e,mode="preserve",one_tick=False):
    z=anchors[torch.zeros_like(t)];states=[];ac=[]
    for k in range(s.shape[1]):
        with torch.no_grad():
            v=a.step(anchors[s[:,k]],e[:,k]);ac.append(v)
            if not one_tick or k==0:
                if mode=="bypass":v=torch.zeros_like(v)
                elif mode=="shuffle":v=v.roll(1,0)
        z=m.step(z,v,t,s[:,k],e[:,k],mode=="indirect");states.append(z)
    return m.decode(z,t),torch.stack(states,1)
@torch.no_grad()
def inspect(m,rows,mode="preserve",causal=False):
    pp=[];yy=[];loss=0.;states=[];delta=[];logits=[]
    for j in range(0,len(rows),args.batch):
        t,s,e,y=batch(rows[j:j+args.batch]);o,z=run(m,t,s,e,mode)
        pp+=o.argmax(-1).tolist();yy+=y.tolist();loss+=float(F.cross_entropy(o,y,reduction="sum"));states.append(z);logits.append(o)
        if causal:
            p,w=run(m,t,s,e,"shuffle",one_tick=True)
            delta.append((z-w).square().mean(-1).cpu())
    Z=torch.cat(states);O=torch.cat(logits)
    out={"n":len(yy),"nll":loss/len(yy),"correct":sum(p==y for p,y in zip(pp,yy)),"pred":pp,"labels":yy,
        "logits":O.tolist(),"state_rank":effrank(Z[:,-1]),"state_variance_by_tick":Z.var(0,unbiased=False).mean(-1).tolist()}
    if causal:out["single_tick_A_shuffle_rms_by_delay"]=torch.cat(delta).mean(0).sqrt().tolist()
    return out
r={"seed":args.seed,"args":vars(args),"model_commit":getattr(q.config,"_commit_hash",None),"A_quality":a_check,
   "A_checkpoint_sha256":hashlib.sha256(open(path,"rb").read()).hexdigest(),"splits_sha256":hashlib.sha256(open("inheritance_splits.json","rb").read()).hexdigest(),
   "frozen_params":sum(v.numel() for v in q.parameters()),"rows":[],
   "limitations":["A has imperfect one-step competence; absence of inheritance is not a universal null.",
   "A is an explicitly trained operator in a frozen Qwen workspace, not autonomous discovery.",
   "Shuffled A outputs preserve marginal batch activity but alter conditional information. B receives raw events in all arms.",
   "Equal Qwen calls do not imply equal backward costs; all timings are recorded.",
   "No claim of developmental degeneracy unless new-function acquisition is impaired and recovery tested."]}
def save():
    r.update(seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counts=counts)
    with open("inheritance_results.json","w") as f:json.dump(r,f,indent=2)
print("A_QUALITY",json.dumps({k:v for k,v in a_check.items() if k!="fingerprint"}),flush=True)
torch.manual_seed(7100+args.seed);initial=copy.deepcopy(B().state_dict())
for arm in ("preserve","bypass","shuffle","indirect"):
    m=B();m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    row={"arm":arm,"snapshots":{},"loss":[],"params":sum(v.numel() for v in m.parameters())};r["rows"].append(row)
    c0=counts.copy();st=time.perf_counter();fw=bw=0.
    def snapshot(i):
        # All measurements use restored A, even during the intervention phase.
        out={}
        for t in range(2):
            for L in ((2,4,8) if i in (0,args.restore,args.b_steps) else (2,)):
                rr=test[t,L];v=inspect(m,rr,causal=True);sh=inspect(m,rr,"shuffle")
                p0=torch.tensor(v["logits"]);p1=torch.tensor(sh["logits"])
                v["all_tick_A_shuffle_logit_rms"]=float((p0-p1).square().mean().sqrt());v["shuffled_nll"]=sh["nll"];out[str((t,L))]=v
        row["snapshots"][str(i)]=out
        row["cost"]={"train_forward_seconds":fw,"train_backward_optimizer_seconds":bw,"wall_seconds":time.perf_counter()-st,**{k:counts[k]-c0[k] for k in counts}}
        save()
        print("INHERITANCE",arm,i,json.dumps({k:{j:v[j] for j in ("nll","correct","n","state_rank","all_tick_A_shuffle_logit_rms","single_tick_A_shuffle_rms_by_delay")} for k,v in out.items()}),flush=True)
    snapshot(0)
    for i,rows in enumerate(orders,1):
        t,s,e,y=batch(rows);mode=arm if i<=args.restore or arm=="indirect" else "preserve"
        opt.zero_grad(set_to_none=True);tt=time.perf_counter();o,z=run(m,t,s,e,mode);loss=F.cross_entropy(o,y);fw+=time.perf_counter()-tt
        tt=time.perf_counter();loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();bw+=time.perf_counter()-tt
        row["loss"].append([float(loss.detach()),float(gn)])
        if i in (20,40,args.restore,args.restore+1,100,120,args.b_steps):
            snapshot(i)
            if i in (args.restore,args.b_steps):torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"step":i},f"B_{arm}_{i}.pt")
    save()
