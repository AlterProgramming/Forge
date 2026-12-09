import json, math, time, copy
import numpy as np
import torch
from scipy.optimize import nnls
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import transformers.models.qwen3.modeling_qwen3 as qm

torch.set_num_threads(4)
torch.manual_seed(42)
name="Qwen/Qwen3-0.6B"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager").eval()
for p in model.parameters(): p.requires_grad_(False)
original=qm.eager_attention_forward
capture=False
queries={}
biases=None
def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    if capture:
        queries[module.layer_idx]=query.detach().cpu()
    if biases is None:
        return original(module,query,key,value,attention_mask,scaling,dropout=dropout,**kwargs)
    k=qm.repeat_kv(key,module.num_key_value_groups)
    v=qm.repeat_kv(value,module.num_key_value_groups)
    weights=(query @ k.transpose(-2,-1))*scaling
    if attention_mask is not None:
        weights=weights+attention_mask[:,:,:,:k.shape[-2]]
    b=biases[module.layer_idx].repeat_interleave(module.num_key_value_groups,dim=1)
    n=b.shape[-1]
    weights[...,:n]+=b[:,:,None,:].to(weights)
    probs=torch.softmax(weights,dim=-1,dtype=torch.float32).to(query.dtype)
    return (probs @ v).transpose(1,2).contiguous(),probs
qm.eager_attention_forward=attention

def make_cache(pairs):
    c=DynamicCache()
    for i,(k,v) in enumerate(pairs): c.update(k.clone(),v.clone(),i)
    return c
def pairs_of(c):
    return [(k.detach().clone(),v.detach().clone()) for k,v in c]
def compact(pairs,qs,m,method):
    out=[]; bs=[]; mass_errors=[]; value_errors=[]
    for l,(K,V) in enumerate(pairs):
        kk=[]; vv=[]; bb=[]
        for h in range(K.shape[1]):
            k=K[0,h].numpy().astype(np.float64)
            v=V[0,h].numpy().astype(np.float64)
            g=qs[l].shape[1]//K.shape[1]
            q=qs[l][0,h*g:(h+1)*g,-128:,:].reshape(-1,k.shape[-1]).numpy().astype(np.float64)
            a=q@k.T/math.sqrt(k.shape[-1]); a-=a.max(axis=1,keepdims=True)
            exp=np.exp(a); p=exp/exp.sum(axis=1,keepdims=True)
            target=p@v
            # Choose one high-mass representative per disjoint position block.
            idx=np.array([s[np.argmax(p[:,s].mean(axis=0))] for s in np.array_split(np.arange(len(k)),m)])
            f=p[:,idx]
            if method=="matched":
                # NNLS fits the original partition function, ridge LS fits attention output.
                w,_=nnls(f,np.ones(len(q)),maxiter=10*m)
                w=np.maximum(w,1e-6)
                mass=f@w
                design=f*w[None,:]/mass[:,None]
                ridge=1e-3
                vs=np.linalg.solve(design.T@design+ridge*np.eye(m),design.T@target+ridge*v[idx])
                b=np.log(w)
            else:
                w=np.ones(m); mass=f@w; design=f/mass[:,None]; vs=v[idx]; b=np.zeros(m)
            mass_errors.append(np.mean(abs(mass-1)))
            value_errors.append(np.linalg.norm(design@vs-target)/(np.linalg.norm(target)+1e-9))
            kk.append(torch.tensor(k[idx],dtype=K.dtype))
            vv.append(torch.tensor(vs,dtype=V.dtype))
            bb.append(torch.tensor(b,dtype=K.dtype))
        out.append((torch.stack(kk)[None],torch.stack(vv)[None]))
        bs.append(torch.stack(bb)[None])
    return out,bs,float(np.mean(mass_errors)),float(np.mean(value_errors))

def step(cache,token,pos):
    return model(input_ids=torch.tensor([[token]]),past_key_values=cache,position_ids=torch.tensor([[pos]]),use_cache=True)
@torch.no_grad()
def run():
    global capture,queries,biases
    contexts=[
      ("retrieval", "A research notebook contains the following records.\n"+"\n".join(f"Record {i}: the laboratory access code is {1000+i*73}. The instrument name is unit {i}." for i in range(80)), "\nQuestion: What is the laboratory access code in record 5? Answer:"),
      ("prose", ("A traveler walked through the old town. The narrow streets were lined with trees, and the library stood near the fountain. Inside, books recorded the history of the town and its inhabitants. ")*45,"\nContinue the story in detail:"),
      ("arithmetic", "\n".join(f"Example: {i} plus {2*i} equals {3*i}. Subtracting {i} from {3*i} gives {2*i}." for i in range(1,100)), "\nExample: 35 plus 70 equals")]
    results=[]
    for label,body,anchor in contexts:
        start=time.time()
        ids=tok(body,add_special_tokens=False,return_tensors="pt").input_ids[:,:512]
        n=ids.shape[1]
        capture=True; queries={}; biases=None
        base=model(input_ids=ids,use_cache=True)
        capture=False
        pairs=pairs_of(base.past_key_values)
        # Preserve absolute positions, and keep the last prompt segment outside the compacted prefix.
        a=tok(anchor,add_special_tokens=False).input_ids
        def begin(ps,b):
            global biases
            biases=b
            c=make_cache(ps)
            for i,t in enumerate(a):
                r=step(c,t,n+i); c=r.past_key_values
            return c,r.logits[0,-1].float()
        c,z=begin(pairs,None)
        teacher=[]; logits=[]
        for i in range(32):
            t=int(z.argmax()); teacher.append(t); logits.append(z.clone())
            r=step(c,t,n+len(a)+i); c=r.past_key_values; z=r.logits[0,-1].float()
        for ratio in (2,10):
            m=math.ceil(n/ratio)
            for method in ("delete","matched"):
                cp,b,me,ve=compact(pairs,queries,m,method)
                # Teacher-forced comparison on original continuation, independent of fitting queries.
                c,z=begin(cp,b if method=="matched" else None)
                agree=[]; kls=[]; maxerrs=[]
                for i,t in enumerate(teacher):
                    p=logits[i].log_softmax(-1); q=z.log_softmax(-1)
                    kls.append(float((p.exp()*(p-q)).sum()))
                    maxerrs.append(float((logits[i]-z).abs().max()))
                    agree.append(int(z.argmax())==t)
                    r=step(c,t,n+len(a)+i); c=r.past_key_values; z=r.logits[0,-1].float()
                # True greedy sequence identical until first mismatch, so no second rollout needed.
                prefix=next((i for i,x in enumerate(agree) if not x),len(agree))
                item=dict(context=label,original=n,compact=m,method=method,exact_greedy_prefix=prefix,teacher_top1_agreement=sum(agree),steps=len(agree),mean_kl=float(np.mean(kls)),max_logit_error=max(maxerrs),fit_mass_relative_error=me,fit_attention_relative_error=ve,baseline_text=tok.decode(teacher))
                results.append(item); print("RESULT "+json.dumps(item),flush=True)
                with open("kv-results.json","w") as f: json.dump(results,f,indent=2)
        print("CONTEXT_SECONDS",label,time.time()-start,flush=True)
    biases=None
if __name__=="__main__": run()
