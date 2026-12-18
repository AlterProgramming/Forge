"""Diagnose competence vs imitation in frozen Qwen; paired counterfactual records."""
import json, pathlib, random, time, collections
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
torch.manual_seed(20261129)
out=pathlib.Path("competence_results");out.mkdir(exist_ok=True)
name="Qwen/Qwen3-0.6B"
tok=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="sdpa").eval()
m.requires_grad_(False)
emb=m.get_input_embeddings()
def ids(s):return torch.tensor(tok.encode(s,add_special_tokens=False),dtype=torch.long)
colors=["red","blue","green","yellow"]
keys=[f"K{i:02d}" for i in range(12)]
def variants(s):
    v=set()
    for x in [s," "+s]:
        t=ids(x)
        if len(t)==1:v.add(int(t[0]))
    assert v,s
    return sorted(v)
labelids=[variants(c) for c in "ABCD"]
colorids=[variants(c) for c in colors]
assert len(set(sum(labelids,[])))==sum(map(len,labelids))
counter=collections.Counter()
def run(prefix,suffix,soft=False,grad=False):
    z=torch.cat([prefix if soft else emb(prefix),emb(suffix)],0)[None]
    counter["calls"]+=1;counter["positions"]+=z.shape[1]
    if grad:counter["backward_calls"]+=1;counter["backward_positions"]+=z.shape[1]
    return m(inputs_embeds=z,use_cache=False,logits_to_keep=1).logits[0,-1].float()
def choice(z,groups=labelids):
    return torch.stack([torch.logsumexp(z[g],0) for g in groups])
def chat_parts(question):
    marker="RECORDBLOCKZZ"
    rendered=tok.apply_chat_template([{"role":"user","content":marker+"\n"+question}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    a,b=rendered.split(marker)
    return ids(a),ids(b)
def question(k,v):
    return (f"What is the current color of {k}?" if v==0 else f"Using the final entry for {k}, give its color.")+" Choose one letter only. A=red, B=blue, C=green, D=yellow."
head="Record log. The last record for each key is authoritative. Answer using its current color.\n"
def render(records):return head+"".join(f"Key {k}: {colors[c]}.\n" for k,c in records)
rng=random.Random(20261129)
base=[(rng.choice(keys),rng.randrange(4)) for _ in range(104)]
# Preserve token multiset and every key's history except the order of its final two records.
pairs={k:(i%4,(i+1)%4) for i,k in enumerate(keys)}
worlds=[]
for side in [0,1]:
    records=base+[(k,pairs[k][side]) for k in keys]+[(k,pairs[k][1-side]) for k in keys]
    truth={k:c for k,c in records}
    worlds.append((records,truth))
rows=[];costs=[];teachers={};examples=[]
def add(world,method,k,v,z,groups,truth,positions,teacher=None):
    c=choice(z,groups)
    top=int(c.argmax())
    row=dict(world=world,method=method,key=k,variant=v,split="train" if keys.index(k)<6 and v==0 else ("paraphrase" if keys.index(k)<6 else "unseen_key"),truth=truth,pred=top,correct=int(top==truth),chance=0.25,choice_prob=float(c.softmax(0)[truth]),choice_margin=float(c[truth]-torch.cat([c[:truth],c[truth+1:]]).max()),top_token=tok.decode([int(z.argmax())]),positions=positions)
    if teacher is not None:
        row["choice_kl"]=float(F.kl_div(c.log_softmax(0),choice(teacher,groups).softmax(0),reduction="sum"))
        row["full_kl"]=float(F.kl_div(z.log_softmax(0),teacher.softmax(0),reduction="sum"))
    rows.append(row)
def save():
    (out/"rows.json").write_text(json.dumps(rows,indent=2))
    (out/"costs.json").write_text(json.dumps(costs,indent=2))
    g=collections.defaultdict(list)
    for r in rows:g[(r["method"],r["split"])].append(r)
    summary=[{"method":k[0],"split":k[1],"n":len(v),"accuracy":sum(x["correct"] for x in v)/len(v),"mean_margin":sum(x["choice_margin"] for x in v)/len(v),**({"choice_kl":sum(x["choice_kl"] for x in v)/len(v),"full_kl":sum(x["full_kl"] for x in v)/len(v)} if "choice_kl" in v[0] else {})} for k,v in g.items()]
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    # Paired accuracy requires responding correctly to BOTH different true answers.
    both=collections.defaultdict(dict)
    for r in rows:both[(r["method"],r["key"],r["variant"])][r["world"]]=r
    grouped=collections.defaultdict(list)
    for (method,k,v),p in both.items():
        if len(p)==2:grouped[method].append((int(p[0]["pred"]!=p[1]["pred"]),p[0]["correct"]*p[1]["correct"]))
    paired=[{"method":k,"n":len(v),"answer_changed":sum(x[0] for x in v)/len(v),"both_correct":sum(x[1] for x in v)/len(v)} for k,v in grouped.items()]
    (out/"paired.json").write_text(json.dumps(paired,indent=2))
    print("SUMMARY",json.dumps(summary),flush=True)
    print("PAIRED",json.dumps(paired),flush=True)
for world,(records,truth) in enumerate(worlds):
    fulltext=render(records)
    compacttext=render([(k,truth[k]) for k in keys])
    wrongtext=render(worlds[1-world][0])
    for k in keys:
        for v in [0,1]:
            a,b=chat_parts(question(k,v))
            pre=torch.cat([a,ids(fulltext)])
            with torch.no_grad():
                target=run(pre,b).detach()
                teachers[world,k,v]=target
                add(world,"chat_full",k,v,target,labelids,truth[k],len(pre)+len(b))
                for meth,txt in [("chat_compact",compacttext),("chat_empty",head),("chat_wrong_world",wrongtext),("chat_query_evidence",render([(k,truth[k])])),("chat_tail64",None)]:
                    pre2=torch.cat([a,ids(txt) if txt is not None else ids(fulltext)[-64:]])
                    z=run(pre2,b)
                    add(world,meth,k,v,z,labelids,truth[k],len(pre2)+len(b),target)
                q=ids(("\nWhat is the current color of "+k+"? Answer:") if v==0 else ("\nUsing the final entry for "+k+", give its color:"))
                z=run(ids(fulltext),q)
                add(world,"raw_full_color_choice",k,v,z,colorids,truth[k],len(ids(fulltext))+len(q))
                if v==0 and keys.index(k)<2:
                    print("RAW_TOP",world,k,truth[k],repr(tok.decode([int(z.argmax())])),flush=True)
    # Preserve the chat control tokens; optimize only document embeddings.
    for budget in [16,64]:
        for objective in (["full_kl","choice_kl","truth_half","truth_all"] if budget==16 else ["truth_all"]):
            x=emb(ids(fulltext)[-budget:]).detach().clone().requires_grad_(True)
            opt=torch.optim.Adam([x],lr=.015)
            pool=keys if objective=="truth_all" else keys[:6]
            steps=48 if objective=="truth_all" else 24
            t=time.perf_counter();before=counter.copy();trace=[]
            for step in range(steps):
                k=pool[step%len(pool)]
                a,b=chat_parts(question(k,0))
                opt.zero_grad(set_to_none=True)
                z=run(torch.cat([emb(a),x]),b,soft=True,grad=True)
                teacher=teachers[world,k,0]
                c=choice(z)
                if objective=="full_kl":loss=F.kl_div(z.log_softmax(0),teacher.softmax(0),reduction="sum")
                elif objective=="choice_kl":loss=F.kl_div(c.log_softmax(0),choice(teacher).softmax(0),reduction="sum")
                else:loss=-c.log_softmax(0)[truth[k]]
                loss.backward();torch.nn.utils.clip_grad_norm_([x],1.0);opt.step()
                trace.append(float(loss.detach()))
            method=f"soft{budget}_{objective}"
            costs.append(dict(world=world,method=method,seconds=time.perf_counter()-t,counts=dict(counter-before),loss=trace))
            torch.save(x.detach(),out/f"{world}_{method}.pt")
            with torch.no_grad():
                for k in keys:
                    for v in [0,1]:
                        a,b=chat_parts(question(k,v))
                        z=run(torch.cat([emb(a),x.detach()]),b,soft=True)
                        add(world,method,k,v,z,labelids,truth[k],len(a)+budget+len(b),teachers[world,k,v])
            print("DONE",world,method,flush=True)
            save()
save()
(out/"total_cost.json").write_text(json.dumps(dict(counter)))
