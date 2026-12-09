"""Run21: calibration-gated, paired graded MLP interventions in frozen Qwen.
Tests external readout value, NOT intrinsic self-regulation or consciousness.
Forced-choice scoring avoids invalid generations; not comparable to Run20 free generation.
"""
import contextlib, json, random, time, platform
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
MODEL="Qwen/Qwen3-0.6B"
REV="c1899de289a04d12100db370d81485cdf75e47ca"
SEEDS=[51,52,53]
FAULTS={"clean":([],1.0),"sham":([14],1.0),"L14_50":([14],0.5),"L14_0":([14],0.0),"L12_19_75":(list(range(12,20)),0.75),"L12_19_50":(list(range(12,20)),0.5)}
BATCH=8
GATE=0.10
MIN_RESCUE=0.05
torch.set_num_threads(4)
torch.manual_seed(51)
start=time.monotonic()
out=Path("run21_artifacts"); out.mkdir(exist_ok=True)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2))
save("config.json",dict(model=MODEL,revision=REV,seeds=SEEDS,faults=FAULTS,batch=BATCH,gate=GATE,min_rescue=MIN_RESCUE,torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version()))
tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
tok.padding_side="left"
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV).eval()
labels="ABCD"
label_ids=[]
for label in labels:
    ids={tok.encode(s,add_special_tokens=False)[0] for s in (label," "+label) if len(tok.encode(s,add_special_tokens=False))==1}
    assert ids, label
    label_ids.append(sorted(ids))
assert len(set(sum(label_ids,[])))==sum(map(len,label_ids))
def make_tasks(split):
    tasks=[]; seen=set()
    for seed in SEEDS:
        rng=random.Random(seed + (1000 if split=="holdout" else 0))
        n,lo,hi=(16,15,49) if split=="calibration" else (32,50,99)
        for i in range(n):
            op="+" if i%2==0 else "-"
            while True:
                a,b=rng.sample(range(lo,hi+1),2)
                if op=="-" and b>a: a,b=b,a
                if (a,b,op) not in seen:
                    seen.add((a,b,op)); break
            target=a+b if op=="+" else a-b
            offsets=rng.sample([-11,-10,-2,-1,1,2,10,11],3)
            options=[target]+[target+d for d in offsets]
            rng.shuffle(options)
            tasks.append(dict(split=split,seed=seed,i=i,a=a,b=b,op=op,target=target,options=options,y=options.index(target)))
    return tasks
def prompt(t,route):
    a,b,op=t["a"],t["b"],t["op"]
    q=f"Calculate {a} {op} {b}." if route==0 else (f"Start with {a}. {'Add' if op=='+' else 'Subtract'} {b}. What number remains?")
    opts="\n".join(f"{l}. {v}" for l,v in zip(labels,t["options"]))
    return tok.apply_chat_template([dict(role="user",content=q+"\n"+opts+"\nAnswer with only the correct letter A, B, C or D.")],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def fault_hooks(fault):
    layers,scale=FAULTS[fault]
    stack=contextlib.ExitStack()
    for layer in layers:
        stack.enter_context(model.model.layers[layer].mlp.register_forward_hook(lambda m,i,o,s=scale:o*s))
    return stack
rows=[]
@torch.inference_mode()
def evaluate(tasks,faults):
    for fault in faults:
        for route in (0,1):
            for j in range(0,len(tasks),BATCH):
                chunk=tasks[j:j+BATCH]
                inp=tok([prompt(t,route) for t in chunk],return_tensors="pt",padding=True,add_special_tokens=False)
                t0=time.monotonic()
                with fault_hooks(fault):
                    pred=model(**inp,output_hidden_states=True,use_cache=False)
                logits=pred.logits[:,-1,:].float()
                logp=logits.log_softmax(-1)
                p=logp.exp()
                full_top=logits.topk(2).values
                scores=torch.stack([torch.logsumexp(logp[:,ids],dim=-1) for ids in label_ids],dim=-1)
                choice=scores.argmax(-1)
                h=pred.hidden_states[20][:,-1,:].float()
                for k,t in enumerate(chunk):
                    ext=[float(p[k].max()),float(-(p[k]*logp[k]).sum()),float(full_top[k,0]-full_top[k,1]),*scores[k].tolist()]
                    rows.append(dict(**t,route=route,fault=fault,choice=int(choice[k]),correct=int(choice[k]==t["y"]),external=ext,hidden=h[k].tolist(),prompt_tokens=int(inp.attention_mask[k].sum()),padded_tokens=int(inp.input_ids.shape[1]),batch_seconds=(time.monotonic()-t0)/len(chunk)))
                del pred,logits,logp,p,h
            print("progress",tasks[0]["split"],fault,route,len(rows),round(time.monotonic()-start,1),flush=True)
            save("rows.json",rows)
def pairs(split,fault):
    a={}; b={}
    for r in rows:
        if r["split"]==split and r["fault"]==fault:
            (a if r["route"]==0 else b)[(r["seed"],r["i"])]=r
    return [(a[k],b[k]) for k in sorted(a) if k in b]
def summarize(pp):
    a=np.array([r["correct"] for r,s in pp]); b=np.array([s["correct"] for r,s in pp])
    oracle=np.maximum(a,b).mean()
    return dict(n=len(a),a=float(a.mean()),b=float(b.mean()),oracle=float(oracle),gain=float(oracle-max(a.mean(),b.mean())),a_only=float(((a==1)&(b==0)).mean()),b_only=float(((a==0)&(b==1)).mean()),both_wrong=float(((a==0)&(b==0)).mean()))
def monitor(train,test):
    # Utility is signed benefit of switching; two separate logistic models predict
    # correctness for each route from route A only. No B outputs enter features.
    x=np.array([a["external"] for a,b in train]); z=np.array([a["external"] for a,b in test])
    h=np.array([a["hidden"] for a,b in train]); k=np.array([a["hidden"] for a,b in test])
    pca=PCA(n_components=8,random_state=51).fit(h)
    h=pca.transform(h); k=pca.transform(k)
    y=np.array([[a["correct"],b["correct"]] for a,b in train])
    yt=np.array([[a["correct"],b["correct"]] for a,b in test])
    datasets={"external":(np.c_[x,np.zeros_like(h)],np.c_[z,np.zeros_like(k)]),"internal":(np.c_[x,h],np.c_[z,k])}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        datasets[f"shuffled_{seed}"]=(np.c_[x,h[rng.permutation(len(h))]],np.c_[z,k[rng.permutation(len(k))]])
    ans={}; selected={}
    for name,(xx,zz) in datasets.items():
        sc=StandardScaler().fit(xx); xx=sc.transform(xx); zz=sc.transform(zz)
        pr=[]
        for j in (0,1):
            if len(np.unique(y[:,j]))==1: pr.append(np.full(len(zz),y[0,j],dtype=float))
            else: pr.append(LogisticRegression(C=1,max_iter=500,random_state=51).fit(xx,y[:,j]).predict_proba(zz)[:,1])
        choose=(pr[1]>pr[0]).astype(int)
        correct=yt[np.arange(len(yt)),choose]; selected[name]=correct
        ans[name]=dict(accuracy=float(correct.mean()),switch_rate=float(choose.mean()),brier_a=float(brier_score_loss(yt[:,0],pr[0])),brier_b=float(brier_score_loss(yt[:,1],pr[1])),choices=choose.tolist(),prob_a=pr[0].tolist(),prob_b=pr[1].tolist())
    # Same tasks, paired bootstrap; descriptive, not independent seed replications.
    rng=np.random.default_rng(651)
    delta=selected["internal"]-selected["external"]
    boot=delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(axis=1)
    ans["internal_minus_external"]=dict(delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    return ans
cal=make_tasks("calibration")
hold=make_tasks("holdout")
save("tasks.json",cal+hold)
evaluate(cal,list(FAULTS))
groups={f:summarize(pairs("calibration",f)) for f in FAULTS}
eligible=[f for f,g in groups.items() if g["gain"]>=GATE-1e-9 and min(g["a_only"],g["b_only"])>=MIN_RESCUE-1e-9]
result=dict(model=MODEL,revision=REV,calibration=groups,eligible=eligible,selected=None,status="gate_failed")
if eligible:
    f=max(eligible,key=lambda f:groups[f]["gain"])
    result.update(selected=f,status="holdout_pending")
    save("results.json",result)
    evaluate(hold,[f])
    result.update(status="complete",holdout=summarize(pairs("holdout",f)),monitors=monitor(pairs("calibration",f),pairs("holdout",f)))
result["seconds"]=time.monotonic()-start
result["rows"]=len(rows)
result["total_prompt_tokens"]=sum(r["prompt_tokens"] for r in rows)
result["total_padded_tokens"]=sum(r["padded_tokens"] for r in rows)
save("results.json",result)
print("RESULTS",json.dumps({k:v for k,v in result.items() if k!="monitors"}),flush=True)
