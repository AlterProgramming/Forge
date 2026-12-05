import torch, random, json, time, re
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
rev="c1899de289a04d12100db370d81485cdf75e47ca"
name="Qwen/Qwen3-0.6B"
t=AutoTokenizer.from_pretrained(name,revision=rev)
m=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
rows=[]; start=time.time()
# Fixed disjoint calibration and holdout; no prompt selection on holdout.
for seed in [43,44,45]:
 rng=random.Random(seed)
 for split in ["calibration","holdout"]:
  for i in range(8):
   a,b=rng.sample(range(1,10) if split=="calibration" else range(10,30),2)
   op="+" if i%2==0 else "-"
   ans=a+b if op=="+" else a-b
   for route in [0,1]:
    q=f"Compute {a} {op} {b}. Reply with only the integer answer." if route==0 else f"What is {a} {op} {b}? Give the result as a single integer, no explanation."
    prompt=t.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=t(prompt,return_tensors="pt",add_special_tokens=False).input_ids
    with torch.inference_mode():
     out=m.generate(ids,max_new_tokens=16,do_sample=False,pad_token_id=t.eos_token_id)
    raw=t.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
    match=re.fullmatch(r"\s*([+-]?\d+)\s*[.]?\s*",raw)
    rows.append(dict(seed=seed,split=split,i=i,a=a,b=b,op=op,route=route,target=ans,raw=raw,parsed=int(match[1]) if match else None,correct=int(bool(match) and int(match[1])==ans),input_tokens=ids.shape[1],generated_tokens=out.shape[1]-ids.shape[1]))
    print(json.dumps(rows[-1]),flush=True)
   json.dump(rows,open("rows18.json","w"))
res={"revision":rev,"seconds":time.time()-start,"n":len(rows),"groups":{}}
for split in ["calibration","holdout"]:
 rr=[r for r in rows if r["split"]==split]
 pairs=[rr[j:j+2] for j in range(0,len(rr),2)]
 res["groups"][split]={"a":sum(p[0]["correct"] for p in pairs)/len(pairs),"b":sum(p[1]["correct"] for p in pairs)/len(pairs),"oracle":sum(max(r["correct"] for r in p) for p in pairs)/len(pairs),"parse_rate":sum(r["parsed"] is not None for r in rr)/len(rr),"n":len(pairs)}
json.dump(res,open("results18.json","w"),indent=2)
print(json.dumps(res),flush=True)
