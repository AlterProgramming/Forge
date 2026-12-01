import torch,json,random,time,numpy as np
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
torch.set_num_threads(4)
rev="c1899de289a04d12100db370d81485cdf75e47ca"
name="Qwen/Qwen3-0.6B"
t=AutoTokenizer.from_pretrained(name,revision=rev)
m=AutoModelForCausalLM.from_pretrained(name,revision=rev).eval()
# Equal forward budgets: choose between two routes using first-pass features.
# Route A is direct multiple choice; B is a differently formatted equivalent prompt.
# Fault stays fixed across both routes; no oracle repair.
rows=[]
start=time.time()
with torch.inference_mode():
 for seed in [30,31,32]:
  rng=random.Random(seed)
  for i in range(80):
   a,b=rng.sample(range(1,50),2)
   op="+" if i<40 else "-"
   ans=a+b if op=="+" else a-b
   opts=[ans,ans+1,ans-1,ans+3];rng.shuffle(opts)
   labels="ABCD"; target=opts.index(ans)
   for fault in [0,1]:
    h=m.model.layers[14].mlp.register_forward_hook(lambda mod,inp,out:out*0 if fault else out)
    scores=[]; features=None
    for route in [0,1]:
     question=f"{a} {op} {b}"
     choices=" ".join(f"{l}: {v}" for l,v in zip(labels,opts))
     prompt=(f"Choose the correct answer. {question} = ? {choices}\nAnswer:" if route==0 else f"Compute {question}. Options: {choices}\nThe correct option is")
     ids=t(prompt,return_tensors="pt").input_ids
     o=m(ids,output_hidden_states=True,use_cache=False)
     # score full label continuation via one-token labels, checked explicitly
     tokens=[t.encode(" "+l,add_special_tokens=False) for l in labels]
     assert all(len(z)==1 for z in tokens)
     p=o.logits[0,-1,[z[0] for z in tokens]].float().softmax(-1)
     scores.append(int(p.argmax())==target)
     if route==0:
      features=[float(p.max()),float(-(p*p.clamp_min(1e-20).log()).sum())]+o.hidden_states[15][0,-1,:16].float().tolist()
    h.remove()
    rows.append(dict(seed=seed,i=i,fault=fault,features=features,a=int(scores[0]),b=int(scores[1])))
json.dump(rows,open("rows14.json","w"))
X=np.array([r["features"] for r in rows]); y=np.array([r["b"]-r["a"] for r in rows]); a=np.array([r["a"] for r in rows]); b=np.array([r["b"] for r in rows])
train=np.array([r["i"]<40 for r in rows]); test=~train
# Learn which route wins only on discordant training examples.
res={"revision":rev,"n":len(rows),"seconds":time.time()-start,"route_a":float(a[test].mean()),"route_b":float(b[test].mean()),"oracle":float(np.maximum(a,b)[test].mean()),"discordant_train":int((train&(y!=0)).sum())}
for kind in ["external","internal","permuted"]:
 Z=X.copy()
 if kind=="external": Z[:,2:]=0
 if kind=="permuted":
  rng=np.random.default_rng(30)
  for mask in [train,test]: Z[mask,2:]=Z[rng.permutation(np.flatnonzero(mask)),2:]
 mask=train&(y!=0)
 if len(np.unique(y[mask]))<2: res[kind]=None;continue
 clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(Z[mask],y[mask]>0)
 choose=clf.predict(Z[test])
 res[kind]=float(np.where(choose,b[test],a[test]).mean())
json.dump(res,open("results14.json","w"),indent=2);print(res)
