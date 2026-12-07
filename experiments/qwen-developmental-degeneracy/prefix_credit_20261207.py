"""Outcome-only persistent workspace, actual frozen Qwen readback at every operation.
No task state is exposed to the model. Exact split generation and all arm budgets are logged.
"""
import argparse, copy, hashlib, json, os, random, resource, time
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

p=argparse.ArgumentParser()
p.add_argument("--model",default="Qwen/Qwen3-0.6B")
p.add_argument("--steps",type=int,default=120)
p.add_argument("--seeds",type=int,default=2)
p.add_argument("--batch",type=int,default=12)
p.add_argument("--test",type=int,default=64)
p.add_argument("--out",default="rewrite_results.json")
a=p.parse_args()
torch.set_num_threads(4)
started=time.perf_counter()
tok=AutoTokenizer.from_pretrained(a.model)
q=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float32).eval()
for param in q.parameters(): param.requires_grad_(False)
D=q.config.hidden_size
# Use native single-token embeddings, not hidden features or an external proxy.
ids=[tok.encode(s,add_special_tokens=False) for s in ["0","1","2","3","4","5","6","7","8"]]
assert all(len(x)==1 for x in ids),ids
E=q.get_input_embeddings().weight.detach()[[x[0] for x in ids]].clone()
scale=float(E[:4].square().mean().sqrt())
def rms(x): return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
# Two separate outcome-only sequence tasks, same alphabet and four classes.
# 0: accumulate mod 4. 1: compose two noncommuting permutations.
# No arithmetic or permutation rules are given to the network.
perms=((1,2,3,0),(1,0,2,3),(0,2,1,3),(0,1,3,2))
def label(task,events):
    s=0
    for e in events:
        if e==4: continue
        s=(s+e)%4 if task==0 else perms[e][s]
    return s
# Independent exact sequence sets. Test length 3 uses all available unique
# sequences per task partitioned before training (64 total possible).
# Longer tests use independent seed and reject training duplicates.
def examples(task,L,n,rng,seen):
    rows=[]
    for _ in range(200000):
        ev=tuple(rng.randrange(4) for _ in range(L))
        if ev in seen: continue
        seen.add(ev); rows.append((task,list(ev),label(task,ev)))
        if len(rows)==n: return rows
    raise RuntimeError("insufficient unique sequences")
train=[]; tests={}
for task in range(2):
    seen=set()
    for L in (3,4,5):
        n={3:40,4:160,5:640}[L]
        train+=examples(task,L,n,random.Random(81000+task*10+L),seen)
    for L in (3,6,9):
        tests[str(task)+":"+str(L)]=examples(task,L,min(a.test,24) if L==3 else a.test,random.Random(92000+task*10+L),seen)
# Record exact splits including labels, and all batches are deterministic.
with open("rewrite_splits.json","w") as f: json.dump({"train":train,"test":tests},f)
split_sha=hashlib.sha256(open("rewrite_splits.json","rb").read()).hexdigest()
groups={L:[r for r in train if len(r[1])==L] for L in (3,4,5)}
counts={"qwen_forward":0,"qwen_token_positions":0}
class Rewrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(2*D,128)
        self.up=nn.Linear(128,D)
        self.gate=nn.Linear(128,D)
        self.head=nn.Linear(D,4)
    def read(self,z,t,e):
        # Three positions, causal read at final event/answer position.
        inp=torch.stack((E[5+t],z*scale,E[e]),dim=1)
        counts["qwen_forward"]+=1
        counts["qwen_token_positions"]+=inp.shape[0]*inp.shape[1]
        h=q.model(inputs_embeds=inp,use_cache=False).last_hidden_state[:,-1,:]
        return rms(h.float())
    def update(self,z,t,e,arm):
        source=torch.zeros_like(z) if arm=="blind" else z
        h=self.read(source,t,e)
        v=F.silu(self.down(torch.cat((source,h),-1)))
        cand=rms(self.up(v)); gate=torch.sigmoid(self.gate(v))
        # Every arm computes the same projections and same number of Qwen reads.
        # Replacement retains dependence via h, not through a direct state residual.
        carry=source if arm=="rewrite" else torch.zeros_like(source)
        return rms((1-gate)*carry+gate*cand)
    def forward(self,t,ev,arm,ablation="none",idle=0,return_prefix=False):
        prefix=[]
        z=torch.zeros((len(t),D))
        for k in range(ev.shape[1]):
            v=self.update(z,t,ev[:,k],arm)
            if ablation=="shuffle" and k==ev.shape[1]//2: v=v.roll(1,0)
            if ablation=="erase" and k==ev.shape[1]//2: v=torch.zeros_like(v)
            z=v
            if return_prefix: prefix.append(self.head(self.read(z,t,torch.full_like(t,7))))
        pre=z
        for k in range(idle):
            v=self.update(z,t,torch.full_like(t,4),arm)
            if ablation=="bypass_idle": v=z
            z=v
        # Restore identical pre-idle state after spending identical extra calls.
        if ablation=="restore_idle": z=pre
        final=self.head(self.read(z,t,torch.full_like(t,7)))
        return (final,prefix) if return_prefix else final
def tensors(rows):
    return torch.tensor([r[0] for r in rows]),torch.tensor([r[1] for r in rows]),torch.tensor([r[2] for r in rows])
def evaluate(m,rows,arm,ablation="none",idle=0):
    st=time.perf_counter(); acc=0; loss=0.; pred=[]
    with torch.no_grad():
        for j in range(0,len(rows),a.batch):
            t,e,y=tensors(rows[j:j+a.batch])
            logits=m(t,e,arm,ablation,idle)
            pp=logits.argmax(-1)
            acc+=int((pp==y).sum());loss+=float(F.cross_entropy(logits,y,reduction="sum"))
            pred+=pp.tolist()
    return {"correct":acc,"n":len(rows),"nll":loss/len(rows),"predictions":pred,"seconds":time.perf_counter()-st}
results={"model":a.model,"model_commit":getattr(q.config,"_commit_hash",None),"torch":torch.__version__,"args":vars(a),"split_sha256":split_sha,"frozen_params":sum(v.numel() for v in q.parameters()),"dtype":"float32","rows":[],"scale":scale,"train_lengths":[3,4,5],"test_lengths":[3,6,9],"train_seed_base":1000}
def save():
    results["elapsed_seconds"]=time.perf_counter()-started
    results["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(a.out,"w") as f: json.dump(results,f,indent=2)
for seed in range(a.seeds):
    torch.manual_seed(seed)
    initial=copy.deepcopy(Rewrite().state_dict())
    rng=random.Random(1000+seed)
    orders=[]
    for step in range(a.steps):
        L=3+step%3
        # Train no-op idle tokens on a quarter of batches (same for all arms).
        orders.append((rng.sample(groups[L],a.batch),int(step%4==0)))
    for policy in ("outcome","prefix","fade"):
        arm="rewrite"
        m=Rewrite();m.load_state_dict(initial)
        opt=torch.optim.AdamW(m.parameters(),lr=0.0005,weight_decay=0.01)
        row={"seed":seed,"arm":arm,"policy":policy,"params":sum(x.numel() for x in m.parameters()),"loss":[],"eval":{},"cost":{}}
        results["rows"].append(row)
        before=dict(counts);st=time.perf_counter();cpu=time.process_time()
        fwd=0.;back=0.
        # Initial control measurement at identical seed and same held-out length.
        row["initial"]={str(t):evaluate(m,tests[str(t)+":3"],arm) for t in range(2)}
        for step,(rows,idle) in enumerate(orders,1):
            t,e,y=tensors(rows)
            opt.zero_grad(set_to_none=True)
            tt=time.perf_counter()
            logits,prefix=m(t,e,arm,idle=idle,return_prefix=True)
            targets=[torch.tensor([label(r[0],r[1][:k+1]) for r in rows]) for k in range(e.shape[1])]
            aux=torch.stack([F.cross_entropy(v,target) for v,target in zip(prefix,targets)]).mean()
            weight=0.0 if policy=="outcome" else 1.0 if policy=="prefix" else max(0.,1.-step/(a.steps*.65))
            loss=F.cross_entropy(logits,y)+weight*aux
            fwd+=time.perf_counter()-tt
            tt=time.perf_counter();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();back+=time.perf_counter()-tt
            row["loss"].append(float(loss.detach()))
            if step%20==0:
                print(seed,arm,step,row["loss"][-1],flush=True)
                row["cost"]={"train_forward_seconds":fwd,"train_backward_and_optimizer_seconds":back}
                save()
        for key,rows in tests.items(): row["eval"][key]=evaluate(m,rows,arm)
        for task in range(2):
            rows=tests[str(task)+":6"]
            for ab in ("shuffle","erase"):
                row["eval"][str(task)+":6:"+ab]=evaluate(m,rows,arm,ab)
            # Counterfactual idle operations use equal numbers of Qwen calls.
            for ab in ("none","bypass_idle","restore_idle"):
                row["eval"][str(task)+":6:idle2:"+ab]=evaluate(m,rows,arm,ab,idle=2)
        row["cost"]={"train_forward_seconds":fwd,"train_backward_and_optimizer_seconds":back,"wall_seconds":time.perf_counter()-st,"cpu_seconds":time.process_time()-cpu,**{k:counts[k]-before[k] for k in counts}}
        torch.save(m.state_dict(),f"rewrite_seed{seed}_{policy}.pt")
        save()
        print(json.dumps({"seed":seed,"arm":arm,"policy":policy,"eval":{k:(v["correct"],v["n"]) for k,v in row["eval"].items()},"cost":row["cost"]}),flush=True)
save()
