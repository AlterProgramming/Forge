"""Qwen latent channel intervention: matched early vs late residual write, with causal controls.
All training is outcome-only, using actual frozen Qwen at every operation.
"""
import argparse,copy,hashlib,json,random,resource,time
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
p=argparse.ArgumentParser()
p.add_argument("--seed",type=int,required=True)
p.add_argument("--steps",type=int,default=100)
p.add_argument("--batch",type=int,default=12)
p.add_argument("--model",default="Qwen/Qwen3-0.6B")
a=p.parse_args()
torch.set_num_threads(4)
start=time.perf_counter()
tok=AutoTokenizer.from_pretrained(a.model)
tok.padding_side="left"
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
q=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float32).eval()
for p in q.parameters(): p.requires_grad_(False)
D=q.config.hidden_size
ids=[tok.encode(str(i),add_special_tokens=False) for i in range(9)]
assert all(len(x)==1 for x in ids)
E=q.get_input_embeddings().weight.detach()[[x[0] for x in ids]].clone()
scale=float(E[:4].square().mean().sqrt())
layer=18
assert len(q.model.layers)>layer
def rms(x): return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
def norm(x): return x.square().mean(-1,keepdim=True).sqrt()
perms=((1,2,3,0),(1,0,2,3),(0,2,1,3),(0,1,3,2))
def label(t,ev):
    s=0
    for e in ev:
        if e==4: continue
        s=(s+e)%4 if t==0 else perms[e][s]
    return s
def sample(t,L,n,seed,seen):
    rng=random.Random(seed); rows=[]
    for _ in range(200000):
        e=tuple(rng.randrange(4) for _ in range(L))
        if e in seen: continue
        seen.add(e); rows.append((t,list(e),label(t,e)))
        if len(rows)==n:return rows
    raise RuntimeError("insufficient sequences")
train=[];tests={};prior={}
for t in range(2):
    seen=set()
    for L,n in [(3,40),(4,160),(5,640)]:
        train+=sample(t,L,n,81000+t*10+L,seen)
    # Reproduce and exclude previous held-out examples before making new primary tests.
    for L in (3,6,9):
        prior[f"{t}:{L}"]=sample(t,L,24 if L==3 else 64,92000+t*10+L,seen)
    for L in (6,9,12):
        tests[f"{t}:{L}"]=sample(t,L,64,700100+t*100+L,seen)
groups={L:[r for r in train if len(r[1])==L] for L in (3,4,5)}
splitpath=f"channel_splits_seed{a.seed}.json"
with open(splitpath,"w") as f:json.dump(dict(train=train,excluded_prior=prior,test=tests),f)
counts=dict(forwards=0,token_positions=0)
def read(z,t,e,arm,all_hidden=False):
    # Matched three-position input. Late injection changes one residual slot
    # at decoder layer 18, rather than passing an input embedding through 18 layers.
    early=z*scale if arm=="early" else E[8].expand_as(z)
    inp=torch.stack((E[5+t],early,E[e]),1)
    def hook(mod,args,kwargs):
        hs=args[0] if args else kwargs["hidden_states"]
        old=hs[:,1,:]
        if arm in ("late","late_blind"):
            # Scale against the placeholder's RMS; retain gradients through z.
            val=z*norm(old).detach()
            hs=torch.cat((hs[:,:1],val[:,None,:],hs[:,2:]),dim=1)
        if args:return (hs,*args[1:]),kwargs
        return args,dict(kwargs,hidden_states=hs)
    handle=q.model.layers[layer].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        counts["forwards"]+=1;counts["token_positions"]+=inp.shape[0]*inp.shape[1]
        out=q.model(inputs_embeds=inp,use_cache=False,output_hidden_states=all_hidden)
    finally:handle.remove()
    h=rms(out.last_hidden_state[:,-1,:].float())
    return (h,out.hidden_states) if all_hidden else h

# Direct channel calibration, separate from training, same event and distinct states.
g=torch.Generator().manual_seed(10001)
z=rms(torch.randn(16,D,generator=g));t=torch.zeros(16,dtype=torch.long);e=torch.ones_like(t)
cal={}
for arm in ("early","late"):
    with torch.no_grad():
        h,hs=read(z,t,e,arm,True);hp,hsp=read(z.roll(1,0),t,e,arm,True)
        cal[arm]={"readout_rms_delta":float(norm(h-hp).mean()),
          "layer_event_relative_delta":[float((norm(v[:,-1]-w[:,-1])/(norm(v[:,-1])+1e-8)).mean()) for v,w in zip(hs,hsp)],
          "layer_workspace_relative_delta":[float((norm(v[:,1]-w[:,1])/(norm(v[:,1])+1e-8)).mean()) for v,w in zip(hs,hsp)]}
    v=z.clone().requires_grad_()
    h=read(v,t,e,arm)
    direction=rms(torch.randn(h.shape,generator=torch.Generator().manual_seed(10002)))
    grad=torch.autograd.grad((h*direction).mean(),v)[0]
    cal[arm]["input_gradient_l2"]=float(grad.norm())
print("CALIBRATION",json.dumps(cal),flush=True)

class Workspace(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(2*D,128)
        self.up=nn.Linear(128,D)
        self.gate=nn.Linear(128,D)
        self.head=nn.Linear(D,4)
    def update(self,z,t,e,arm):
        source=torch.zeros_like(z) if arm=="late_blind" else z
        h=read(source,t,e,arm)
        v=F.silu(self.down(torch.cat((source,h),-1)))
        cand=rms(self.up(v)); gate=torch.sigmoid(self.gate(v))
        return rms((1-gate)*source+gate*cand)
    def forward(self,t,ev,arm,ab="none",idle=0,diagnose=False):
        z=torch.zeros((len(t),D));d=[]
        for k in range(ev.shape[1]):
            z=self.update(z,t,ev[:,k],arm)
            if diagnose:
                d.append(float(norm(z-z.roll(1,0)).mean()))
            if k==ev.shape[1]//2-1:
                if ab=="shuffle":z=z.roll(1,0)
                if ab=="erase":z=torch.zeros_like(z)
                pre=z
                for j in range(idle):
                    v=self.update(z,t,torch.full_like(t,4),arm)
                    if ab!="bypass":z=v
                if ab=="restore":z=pre
        h=read(torch.zeros_like(z) if arm=="late_blind" else z,t,torch.full_like(t,7),arm)
        return self.head(h),d

def tensors(rows):
    return torch.tensor([r[0] for r in rows]),torch.tensor([r[1] for r in rows]),torch.tensor([r[2] for r in rows])
def evaluate(m,rows,arm,ab="none",idle=0):
    s=time.perf_counter();pp=[];yy=[];loss=0.;div=[]
    with torch.no_grad():
        for j in range(0,len(rows),a.batch):
            t,e,y=tensors(rows[j:j+a.batch]);h,d=m(t,e,arm,ab,idle,True)
            pp+=h.argmax(-1).tolist();yy+=y.tolist();div.append(d)
            loss+=float(F.cross_entropy(h,y,reduction="sum"))
    return dict(correct=sum(p==y for p,y in zip(pp,yy)),n=len(yy),nll=loss/len(yy),pred=pp,labels=yy,
                state_diversity_by_step=[sum(x)/len(div) for x in zip(*div)],seconds=time.perf_counter()-s)

# Native Qwen full-context baseline; rules supplied in natural language, unlike trained
# workspace arms. Restricted next digit, no CoT; separate non-budget-matched comparator.
def native(rows):
    pp=[]; yy=[];st=time.perf_counter();tokens=0
    with torch.no_grad():
        for j in range(0,len(rows),a.batch):
            rr=rows[j:j+a.batch];prompts=[]
            for t,ev,y in rr:
                rule=("Start at 0. Add each event number, taking the remainder modulo 4 after each addition."
                      if t==0 else "Start at state 0. For each event, replace the current state using its mapping. Event 0 maps 0,1,2,3 to 1,2,3,0; event 1 maps to 1,0,2,3; event 2 maps to 0,2,1,3; event 3 maps to 0,1,3,2.")
                prompts.append(rule+" Events: "+",".join(map(str,ev))+". Final state (one digit):")
            b=tok(prompts,return_tensors="pt",padding=True)
            h=q.model(**b,use_cache=False).last_hidden_state[:,-1,:]
            w=q.get_output_embeddings().weight[[x[0] for x in ids[:4]]]
            pp+=(h@w.T).argmax(-1).tolist();yy += [r[2] for r in rr]
            tokens+=b.input_ids.numel()
    return dict(correct=sum(p==y for p,y in zip(pp,yy)),n=len(yy),pred=pp,labels=yy,seconds=time.perf_counter()-st,padded_token_positions=tokens)

results=dict(args=vars(a),model_commit=getattr(q.config,"_commit_hash",None),torch=torch.__version__,
    frozen_params=sum(p.numel() for p in q.parameters()),scale=scale,layer=layer,calibration=cal,
    split_sha256=hashlib.sha256(open(splitpath,"rb").read()).hexdigest(),rows=[],native={})
out=f"channel_results_seed{a.seed}.json"
def save():
    results.update(elapsed_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,counts=counts)
    with open(out,"w") as f:json.dump(results,f,indent=2)
save()
for key,rows in tests.items():
    results["native"][key]=native(rows);save()
torch.manual_seed(a.seed)
initial=copy.deepcopy(Workspace().state_dict())
rng=random.Random(1000+a.seed)
orders=[(rng.sample(groups[3+i%3],a.batch),int(i%4==0)) for i in range(a.steps)]
for arm in ("early","late","late_blind"):
    m=Workspace();m.load_state_dict(initial)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01)
    row=dict(arm=arm,params=sum(p.numel() for p in m.parameters()),loss=[],grad=[],eval={},cost={})
    results["rows"].append(row)
    before=dict(counts);st=time.perf_counter();cpu=time.process_time();fwd=0.;back=0.
    row["initial"]={str(t):evaluate(m,tests[f"{t}:6"],arm) for t in range(2)}
    for step,(rows,idle) in enumerate(orders,1):
        t,e,y=tensors(rows);opt.zero_grad(set_to_none=True)
        tt=time.perf_counter();h,_=m(t,e,arm,idle=idle);loss=F.cross_entropy(h,y);fwd+=time.perf_counter()-tt
        tt=time.perf_counter();loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step();back+=time.perf_counter()-tt
        row["loss"].append(float(loss.detach()));row["grad"].append(float(gn))
        if step%10==0:
            row["cost"]=dict(train_forward_seconds=fwd,train_backward_optimizer_seconds=back)
            save();print("TRAIN",a.seed,arm,step,row["loss"][-1],row["grad"][-1],flush=True)
    for key,rows in tests.items():
        row["eval"][key]=evaluate(m,rows,arm);save()
    for t in range(2):
        key=f"{t}:6";rows=tests[key]
        for ab in ("shuffle","erase"):
            row["eval"][key+":"+ab]=evaluate(m,rows,arm,ab);save()
        for ab in ("none","bypass","restore"):
            row["eval"][key+":idle2:"+ab]=evaluate(m,rows,arm,ab,2);save()
    row["cost"]=dict(train_forward_seconds=fwd,train_backward_optimizer_seconds=back,wall_seconds=time.perf_counter()-st,cpu_seconds=time.process_time()-cpu,**{k:counts[k]-before[k] for k in counts})
    torch.save(m.state_dict(),f"channel_seed{a.seed}_{arm}.pt")
    save();print("RESULT",a.seed,arm,json.dumps({k:v["correct"] for k,v in row["eval"].items()}),flush=True)
save()
