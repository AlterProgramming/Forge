import torch, random, json, time
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
rev="c1899de289a04d12100db370d81485cdf75e47ca"
name="Qwen/Qwen3-0.6B"
t=AutoTokenizer.from_pretrained(name,revision=rev)
m=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
rows=[]; start=time.time()
# Exact next-token numeric completion, no letter mapping. Paired routes and faults.
with torch.inference_mode():
 for seed in [40,41,42]:
  rng=random.Random(seed)
  for i in range(40):
   a,b=rng.randrange(1,5),rng.randrange(1,5)
   op="+" if i<20 else "*"
   if op=="*": b=rng.randrange(1,3)
   ans=a+b if op=="+" else a*b
   for route in [0,1]:
    prompt=(f"1 {op} 2 = {3 if op=='+' else 2}\n2 {op} 2 = 4\n{a} {op} {b} =" if route==0 else f"Calculate: {a}{op}{b}=")
    ids=t(prompt,return_tensors="pt").input_ids
    suffix=" "+str(ans) if route==0 else str(ans)
    full=t(prompt+suffix,return_tensors="pt").input_ids
    assert torch.equal(full[:,:ids.shape[1]],ids) and full.shape[1]==ids.shape[1]+1
    target=int(full[0,-1])
    for fault in ["clean","zero","matched"]:
     def hook(mod,inp,out):
      if fault=="zero": return out*0
      if fault=="matched": return out.roll(1,dims=-1)
      return out
     h=m.model.layers[14].mlp.register_forward_hook(hook)
     o=m(ids,use_cache=False);h.remove()
     logits=o.logits[0,-1].float()
     rows.append(dict(seed=seed,i=i,a=a,b=b,op=op,route=route,fault=fault,correct=int(logits.argmax()==target),nll=float(-logits.log_softmax(-1)[target]),prediction=t.decode([int(logits.argmax())]),target=suffix,tokens=ids.shape[1]))
json.dump(rows,open("rows16.json","w"))
res={"revision":rev,"n":len(rows),"seconds":time.time()-start,"groups":{}}
for op in ["+","*"]:
 for f in ["clean","zero","matched"]:
  rr=[r for r in rows if r["op"]==op and r["fault"]==f]
  pairs=[rr[j:j+2] for j in range(0,len(rr),2)]
  res["groups"][op+f]={"a":sum(p[0]["correct"] for p in pairs)/len(pairs),"b":sum(p[1]["correct"] for p in pairs)/len(pairs),"oracle":sum(max(r["correct"] for r in p) for p in pairs)/len(pairs),"discordance":sum(p[0]["correct"]!=p[1]["correct"] for p in pairs)/len(pairs),"nll":sum(r["nll"] for r in rr)/len(rr)}
json.dump(res,open("results16.json","w"),indent=2);print(res)
