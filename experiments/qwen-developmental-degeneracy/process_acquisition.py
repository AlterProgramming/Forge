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

# Phase B learns two new relations on pairs of independent event streams.
# B receives both raw streams in every arm, so acquired A is not a forced bottleneck.
# Same exact examples in all arms and seeds; disjoint train/test examples, including new lengths.
def examples(task,L,n,seed,seen):
    r=random.Random(seed);rows=[]
    while len(rows)<n:
        s=r.randrange(4);a=tuple(r.randrange(4) for _ in range(L));b=tuple(r.randrange(4) for _ in range(L))
        key=(s,a,b)
        if key in seen:continue
        seen.add(key);u=s
        for x in a:u=int(perms[x,u])
        v=sum(b)%4;target=(u+v)%4 if task==0 else u^v
        rows.append((task,s,a,b,target))
    return rows
train={};test={}
for task in range(2):
    seen=set()
    for L in (2,3,4):train[task,L]=examples(task,L,256,500100+task*100+L,seen)
    for L in (2,4,8,16):test[task,L]=examples(task,L,48,600100+task*100+L,seen)
splits={"A_test":{k:[v.tolist() for v in x] for k,x in a_tests.items()},
        "B_train":{str(k):v for k,v in train.items()},"B_test":{str(k):v for k,v in test.items()}}
with open("splits.json","w") as f:json.dump(splits,f)
groups={L:train[0,L]+train[1,L] for L in (2,3,4)}
def batch(rows):
    return [torch.tensor([r[i] for r in rows],dtype=torch.long) for i in range(5)]
class B(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(2*D,128);self.up=nn.Linear(128,D);self.head=nn.Linear(D,4)
    def step(self,z,s,t,e,f):
        h=read([E[8+t],s*scale,z*scale,E[e],E[f]],"B")
        return rms(z+.2*self.up(F.silu(self.down(torch.cat([z,h],-1)))))
    def decode(self,z,t):
        # The final answer read cannot see A directly; any influence must have entered B.
        h=read([E[8+t],z*scale,E[7].expand_as(z)],"B");return self.head(h)
def run_B(m,op,t,s,ea,eb,mode="preserve",patch=-1,trace=False):
    za=anchors[s];zb=anchors[s];zs=[];as_=[];deltas=[]
    # All modes execute exactly one A update and one B update per event.
    for k in range(ea.shape[1]):
        with torch.no_grad():
            candidate=op.step(za,ea[:,k]);za=candidate
            if mode=="bypass":sup=torch.zeros_like(za)
            elif mode=="shuffle":sup=za.roll(1,0)
            else:sup=za
            # Restore a single acquired intermediate state at an explicit tick.
            if k==patch:sup=za
        new=m.step(zb,sup,t,ea[:,k],eb[:,k])
        if trace:deltas.append(float((new-zb).square().mean().sqrt()))
        zb=new;zs.append(zb);as_.append(za)
    return m.decode(zb,t),torch.stack(zs,1),torch.stack(as_,1),deltas
@torch.no_grad()
def inspect_B(m,op,rows,mode,patch=-1):
    pp=[];yy=[];zs=[];aa=[];nll=0.;delta=[]
    for j in range(0,len(rows),args.batch):
        t,s,e,f,y=batch(rows[j:j+args.batch])
        o,z,a,d=run_B(m,op,t,s,e,f,mode,patch,True)
        pp+=o.argmax(-1).tolist();yy+=y.tolist();zs.append(z);aa.append(a);delta.append(d)
        nll+=float(F.cross_entropy(o,y,reduction="sum"))
    Z=torch.cat(zs);AZ=torch.cat(aa)
    return {"n":len(yy),"correct":sum(x==y for x,y in zip(pp,yy)),"pred":pp,"labels":yy,"nll":nll/len(yy),
       "state_variance_by_tick":Z.var(0,unbiased=False).mean(-1).tolist(),"A_variance_by_tick":AZ.var(0,unbiased=False).mean(-1).tolist(),
       "state_rank":effrank(Z[:,-1]),"state_change_by_tick":[sum(v)/len(delta) for v in zip(*delta)]}
@torch.no_grad()
def coupling(m,op,rows):
    # Direct counterfactual trajectory perturbation, same weights/input; not an accuracy metric.
    t,s,e,f,y=batch(rows[:args.batch])
    p,z,a,_=run_B(m,op,t,s,e,f,"preserve")
    b,w,_,_=run_B(m,op,t,s,e,f,"bypass")
    c,v,_,_=run_B(m,op,t,s,e,f,"shuffle")
    d,u,_,_=run_B(m,op,t,s,e,f,"bypass",patch=e.shape[1]//2)
    return {"bypass_delta_by_tick":(z-w).square().mean((0,2)).sqrt().tolist(),
        "shuffle_delta_by_tick":(z-v).square().mean((0,2)).sqrt().tolist(),
        "single_patch_delta_vs_bypass_by_tick":(u-w).square().mean((0,2)).sqrt().tolist(),
        "patch_delta_vs_preserve_by_tick":(u-z).square().mean((0,2)).sqrt().tolist(),
        "bypass_logit_rms":float((p-b).square().mean().sqrt()),
        "shuffle_logit_rms":float((p-c).square().mean().sqrt()),
        "patch_logit_rms_vs_bypass":float((d-b).square().mean().sqrt())}
r={"seed":args.seed,"args":vars(args),"model_commit":getattr(q.config,"_commit_hash",None),"torch":torch.__version__,
   "frozen_params":sum(v.numel() for v in q.parameters()),"split_sha256":hashlib.sha256(open("splits.json","rb").read()).hexdigest(),
   "A":{},"B":[],"limitations":["A receives explicit transition labels and anchor supervision; no claim of autonomous acquisition.",
   "B learns outcome-only with independent raw events in every arm; A frozen during B to isolate its contribution.",
   "All intervention arms have matched forward read calls but not necessarily identical hardware/backward costs.",
   "Only two synthetic relation families; no assertion of general capability. B bypass does not remove A compute, only its availability.",
   "B shuffled A preserves batch diversity but swaps sample identity; not proof of latent equivalence."]}
def save():
    r.update(elapsed_seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counts=counts)
    with open("results.json","w") as f:json.dump(r,f,indent=2)
a=A();fresh=copy.deepcopy(a);opt=torch.optim.AdamW(a.parameters(),lr=.001);g=torch.Generator().manual_seed(8800+args.seed)
r["A"]["initial"]=inspect_A(a);r["A"]["loss"]=[]
save()
for i in range(args.a_steps):
    s,ev,y=a_batch(args.batch,1+i%3,g);z=anchors[s];loss=0
    for k in range(ev.shape[1]):
        z=a.step(z,ev[:,k])
        # Explicit transition target only in A to establish an acquired operator.
        loss=loss+F.cross_entropy(12*canonical(z),y[:,k])+(.5*(z-anchors[y[:,k]]).square().mean())
    loss=loss/ev.shape[1]+F.cross_entropy(a.decode(z),y[:,-1])
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),1);opt.step()
    r["A"]["loss"].append(float(loss.detach()))
    if i+1 in (40,120,240,args.a_steps):
        r["A"][str(i+1)]=inspect_A(a);save()
        print("A",i+1,{k:(v["anchor_correct"],v["qwen_correct"],v["n"]) for k,v in r["A"][str(i+1)].items()},flush=True)
torch.save(a.state_dict(),"acquired_A.pt");torch.save(fresh.state_dict(),"initial_A.pt")
for op in (a,fresh):
    op.eval()
    for p in op.parameters():p.requires_grad_(False)
initial=copy.deepcopy(B().state_dict());rg=random.Random(7800+args.seed)
orders=[rg.sample(groups[2+i%3],args.batch) for i in range(args.b_steps)]
for arm in ("preserve","bypass","shuffle","fresh"):
    m=B();m.load_state_dict(initial);opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    op=fresh if arm=="fresh" else a;mode="preserve" if arm=="fresh" else arm
    row={"arm":arm,"loss":[],"snapshots":{},"eval":{},"params":sum(p.numel() for p in m.parameters())}
    r["B"].append(row);fw=0.;bw=0.;c0=counts.copy();st=time.perf_counter()
    def snapshot(step):
        # Same restored A for every B checkpoint: isolates acquisition history from current access.
        row["snapshots"][str(step)]={}
        for t in range(2):
            rows=test[t,4]
            row["snapshots"][str(step)][str(t)]={"restored":inspect_B(m,a,rows,"preserve"),"native":inspect_B(m,op,rows,mode),
                "coupling":coupling(m,a,rows)}
        save()
    snapshot(0)
    for i,rows in enumerate(orders,1):
        t,s,e,f,y=batch(rows);opt.zero_grad(set_to_none=True)
        tt=time.perf_counter();o,z,az,_=run_B(m,op,t,s,e,f,mode);loss=F.cross_entropy(o,y);fw+=time.perf_counter()-tt
        tt=time.perf_counter();loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();bw+=time.perf_counter()-tt
        row["loss"].append([float(loss.detach()),float(gn)])
        if i in (16,64,args.b_steps):
            snapshot(i);torch.save(m.state_dict(),f"B_{arm}_{i}.pt")
            print("B",arm,i,[(k,v["restored"]["nll"],v["native"]["nll"]) for k,v in row["snapshots"][str(i)].items()],flush=True)
    for key,rows in test.items():
        row["eval"][str(key)]={"native":inspect_B(m,op,rows,mode),"restored":inspect_B(m,a,rows,"preserve")}
        if key[1] in (4,8):row["eval"][str(key)]["coupling"]=coupling(m,a,rows)
        save()
    row["cost"]={"forward_seconds":fw,"backward_optimizer_seconds":bw,"wall_seconds":time.perf_counter()-st,**{k:counts[k]-c0[k] for k in counts}}
    save()
    print("RESULT",arm,json.dumps({k:{"restored_nll":v["restored"]["nll"],"native_nll":v["native"]["nll"],"n":v["restored"]["n"]} for k,v in row["eval"].items()}),flush=True)
save()
