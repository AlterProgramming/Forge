"""Frozen Qwen3 behavioral context compression; no adapter or model training."""
import argparse, json, math, random, time, pathlib
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

p=argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B")
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--steps", type=int, default=24)
p.add_argument("--records", type=int, default=128)
p.add_argument("--output", default="reverie_results")
a=p.parse_args()
out=pathlib.Path(a.output); out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(min(4,torch.get_num_threads()))
tok=AutoTokenizer.from_pretrained(a.model)
model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
model.requires_grad_(False)
emb=model.get_input_embeddings()
vocab=emb.weight.detach()
def ids(s): return torch.tensor(tok.encode(s,add_special_tokens=False),dtype=torch.long)
def decode(t): return tok.decode(t.tolist())
counter={"forward_calls":0,"forward_positions":0,"backward_calls":0,"backward_positions":0}
def logits(prefix,q,answer,soft=False,grad=False):
    # Predict first answer token and every subsequent teacher-forced answer token.
    suffix=torch.cat([q,answer[:-1]])
    z=torch.cat([prefix if soft else emb(prefix),emb(suffix)],dim=0).unsqueeze(0)
    counter["forward_calls"]+=1
    counter["forward_positions"]+=z.shape[1]
    if grad:
        counter["backward_calls"]+=1
        counter["backward_positions"]+=z.shape[1]
    return model(inputs_embeds=z,use_cache=False,logits_to_keep=len(answer)).logits[0].float()
def kl(student,teacher):
    return F.kl_div(student.log_softmax(-1),teacher.exp(),reduction="batchmean")
def nearest(x):
    # cosine projection, chunked to bound memory
    x=F.normalize(x.detach(),dim=-1)
    best=torch.full((len(x),),-float("inf")); ix=torch.zeros(len(x),dtype=torch.long)
    for start in range(0,len(vocab),4096):
        score=x@F.normalize(vocab[start:start+4096],dim=-1).T
        val,ind=score.max(dim=1)
        use=val>best; best[use]=val[use]; ix[use]=ind[use]+start
    return ix
def build(seed):
    rng=random.Random(seed)
    keys=[f"K{i:02d}" for i in range(12)]
    choices=["red","blue","green","yellow"]
    records=[]; truth={}
    for _ in range(a.records):
        k=rng.choice(keys); v=rng.choice(choices)
        records.append((k,v));truth[k]=v
    assert len(truth)==len(keys)
    head="Record log. The last record for each key is authoritative. Answer using its current color.\n"
    line=lambda k,v:f"Key {k}: {v}.\n"
    full=ids(head+"".join(line(k,v) for k,v in records))
    compact=ids(head+"".join(line(k,truth[k]) for k in sorted(keys)))
    questions=[]
    for i,k in enumerate(keys):
        for variant in range(2):
            q=ids(f"\nWhat is the current color of {k}? Answer:" if variant==0 else f"\nUsing the final entry for {k}, give its color:")
            ans=ids(" "+truth[k]+".")
            split="train" if i<6 and variant==0 else ("paraphrase" if i<6 else "unseen_key")
            questions.append({"key":k,"variant":variant,"split":split,"q":q,"answer":ans})
    return full,compact,questions
def snap():return dict(counter)
def diff(start):return {k:counter[k]-start[k] for k in counter}
def evaluate(name,prefix,soft,questions,teachers,seed,budget):
    start=snap(); t=time.perf_counter(); rows=[]
    with torch.no_grad():
        for q,teacher in zip(questions,teachers):
            s=logits(prefix,q["q"],q["answer"],soft)
            rows.append({"seed":seed,"budget":budget,"method":name,"split":q["split"],"key":q["key"],"variant":q["variant"],"prefix_positions":len(prefix),"kl":kl(s,teacher).item(),"top1_agreement":(s.argmax(-1)==teacher.argmax(-1)).float().mean().item(),"first_token_agreement":int(s[0].argmax()==teacher[0].argmax()),"ground_truth_first_token":int(s[0].argmax()==q["answer"][0]),"ground_truth_sequence_teacher_forced":int(torch.equal(s.argmax(-1),q["answer"]))})
    return rows,{"seed":seed,"budget":budget,"method":name,"phase":"evaluation","seconds":time.perf_counter()-t,**diff(start)}
rows=[]; costs=[]; meta=[]
for seed in range(a.seeds):
    torch.manual_seed(12345+seed)
    rng=random.Random(987+seed)
    full,compact,questions=build(20261129+seed)
    t=time.perf_counter(); start=snap()
    with torch.no_grad():
        teachers=[logits(full,q["q"],q["answer"]).log_softmax(-1).detach() for q in questions]
    costs.append({"seed":seed,"phase":"teacher","seconds":time.perf_counter()-t,**diff(start)})
    train=[i for i,q in enumerate(questions) if q["split"]=="train"]
    meta.append({"seed":seed,"original_positions":len(full),"structural_positions":len(compact),"train_queries":len(train),"total_queries":len(questions)})
    # Full-context ground truth is a reference, not assumed correct.
    for q,teacher in zip(questions,teachers):
        rows.append({"seed":seed,"budget":None,"method":"teacher","split":q["split"],"key":q["key"],"variant":q["variant"],"prefix_positions":len(full),"kl":0.0,"top1_agreement":1.0,"first_token_agreement":1,"ground_truth_first_token":int(teacher[0].argmax()==q["answer"][0]),"ground_truth_sequence_teacher_forced":int(torch.equal(teacher.argmax(-1),q["answer"]))})
    rr,cc=evaluate("structural_unbounded",compact,False,questions,teachers,seed,None);rows+=rr;costs.append(cc)
    for budget in [16,64]:
        for name,hard in [("tail",full[-budget:]),("head",full[:budget]),("structural_truncated",compact[-budget:])]:
            rr,cc=evaluate(name,hard,False,questions,teachers,seed,budget);rows+=rr;costs.append(cc)
        # Same initialization and held-out isolation across budgets.
        x=emb(full[-budget:]).detach().clone().requires_grad_(True)
        opt=torch.optim.Adam([x],lr=0.015)
        start=snap();t=time.perf_counter();trace=[]
        for step in range(a.steps):
            i=rng.choice(train); q=questions[i]
            opt.zero_grad(set_to_none=True)
            s=logits(x,q["q"],q["answer"],True,True)
            loss=kl(s,teachers[i])
            loss.backward();torch.nn.utils.clip_grad_norm_([x],1.0);opt.step()
            trace.append(float(loss.detach()))
        costs.append({"seed":seed,"budget":budget,"method":"soft","phase":"optimization","seconds":time.perf_counter()-t,**diff(start),"train_loss":trace})
        torch.save(x.detach(),out/f"soft_{seed}_{budget}.pt")
        rr,cc=evaluate("soft",x.detach(),True,questions,teachers,seed,budget);rows+=rr;costs.append(cc)
        t=time.perf_counter();hard=nearest(x)
        costs.append({"seed":seed,"budget":budget,"method":"projected_hard","phase":"projection","seconds":time.perf_counter()-t,"cosine_dot_products":len(x)*len(vocab)})
        (out/f"hard_{seed}_{budget}.json").write_text(json.dumps({"ids":hard.tolist(),"decoded":decode(hard)},indent=2))
        rr,cc=evaluate("projected_hard",hard,False,questions,teachers,seed,budget);rows+=rr;costs.append(cc)
        for name,obj in [("results",rows),("costs",costs),("metadata",meta)]:
            (out/f"{name}.json").write_text(json.dumps(obj,indent=2))
        print(json.dumps({"seed":seed,"budget":budget,"original_positions":len(full),"rows":len(rows),"cost":costs[-1]}),flush=True)
groups={}
for r in rows:
    key=(r["method"],r["budget"],r["split"])
    groups.setdefault(key,[]).append(r)
summary=[{"method":k[0],"budget":k[1],"split":k[2],"n":len(v),**{m:sum(x[m] for x in v)/len(v) for m in ["kl","top1_agreement","first_token_agreement","ground_truth_first_token","ground_truth_sequence_teacher_forced"]}} for k,v in groups.items()]
(out/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
