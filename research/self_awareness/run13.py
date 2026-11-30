import torch, json, random, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.set_num_threads(4)
torch.manual_seed(29)
random.seed(29)
name="Qwen/Qwen3-0.6B"
t=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name).eval()
rows=[]
start=time.time()
with torch.inference_mode():
 for i in range(160):
  a,b=random.randrange(1,50),random.randrange(1,50)
  op="+" if i<100 else "-"
  prompt=f"{a} {op} {b} ="
  ids=t(prompt,return_tensors="pt").input_ids
  for fault in [0,1]:
   def hook(mod,inp,out):
    return out*0 if fault else out
   h=m.model.layers[14].mlp.register_forward_hook(hook)
   o=m(ids,output_hidden_states=True,use_cache=False)
   h.remove()
   logits=o.logits[0,-1].float()
   p=logits.softmax(-1)
   pred=t.decode([int(p.argmax())]).strip()
   target=str(a+b if op=="+" else a-b)
   rows.append(dict(i=i,fault=fault,correct=int(pred==target),external=[float(p.max()),float(-(p*p.clamp_min(1e-20).log()).sum())],hidden=o.hidden_states[15][0,-1,:16].float().tolist()))
json.dump(rows,open("rows.json","w"))
results={"model":name,"revision":m.config._commit_hash,"seconds":time.time()-start,"n":len(rows)}
for kind in ["external","internal","shuffled"]:
 X=[r["external"]+([0]*16 if kind=="external" else r["hidden"] if kind=="internal" else rows[j^1]["hidden"]) for j,r in enumerate(rows)]
 y=[r["fault"] for r in rows]
 clf=LogisticRegression(max_iter=1000).fit(X[:200],y[:200])
 results[kind]=roc_auc_score(y[200:],clf.predict_proba(X[200:])[:,1])
json.dump(results,open("results.json","w"),indent=2)
print(results)
