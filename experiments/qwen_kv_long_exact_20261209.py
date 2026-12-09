import json, math, time
import numpy as np
import torch
from scipy.linalg import qr
import qwen_kv_compaction_20261209 as base

model,tok=base.model,base.tok
def collect(buf):
    for l,q in base.queries.items(): buf.setdefault(l,[]).append(q)
def combine(buf):
    return {l:torch.cat(qs,dim=2) for l,qs in buf.items()}

def fit(pairs,qs,m,method):
    out=[]; biases=[]; errors=[]
    for l,(K,V) in enumerate(pairs):
        ks=[]; vs=[]; bs=[]
        for h in range(K.shape[1]):
            k=K[0,h].numpy().astype(np.float64); v=V[0,h].numpy().astype(np.float64)
            n,d=k.shape; g=qs[l].shape[1]//K.shape[1]
            q=qs[l][0,h*g:(h+1)*g].reshape(-1,d).numpy().astype(np.float64)
            a=q@k.T/math.sqrt(d); a-=a.max(1,keepdims=True)
            p=np.exp(a); p/=p.sum(1,keepdims=True)
            keep=min(32,m//4); fixed=np.r_[np.arange(min(4,keep)),np.arange(n-max(0,keep-min(4,keep)),n)]
            others=np.setdiff1d(np.arange(n),fixed)
            # Pivoted QR selects columns spanning the observed attention patterns.
            _,_,order=qr(p[:,others],mode="economic",pivoting=True)
            idx=np.sort(np.r_[fixed,others[order[:m-len(fixed)]]])
            f=p[:,idx]
            if method=="delete":
                w=np.ones(m); newv=v[idx]
            else:
                # Fit normalization with positive weights; fit unnormalized value numerator.
                # Ridge regularization avoids extreme extrapolation.
                from scipy.optimize import lsq_linear
                w=lsq_linear(f,np.ones(len(q)),bounds=(1e-4,100.),method="bvls",max_iter=60,tol=1e-8).x
                design=f*w
                ridge=1e-5 if method=="oracle" else 1e-3
                old=v[idx]
                target=p@v-design@old
                # Dual form avoids large matrix inversion for mild compression.
                newv=old+design.T@np.linalg.solve(design@design.T+ridge*np.eye(len(q)),target)
            mass=f@w
            pred=(f*w)@newv/mass[:,None]
            errors.append((np.mean(abs(mass-1)),np.linalg.norm(pred-p@v)/(np.linalg.norm(p@v)+1e-12)))
            ks.append(torch.tensor(k[idx],dtype=K.dtype)); vs.append(torch.tensor(newv,dtype=V.dtype)); bs.append(torch.tensor(np.log(w),dtype=K.dtype))
        out.append((torch.stack(ks)[None],torch.stack(vs)[None]))
        biases.append(torch.stack(bs)[None])
    return out,biases,np.mean(errors,axis=0).tolist()

@torch.no_grad()
def run():
    results=[]
    problems=[
        ("multi_step_arithmetic","A warehouse has 37 crates with 24 bottles each. Three eighths of the bottles are sold at $7 each, 42 bottles break, and the rest are sold at $4 each. The total initial cost was $1300, shipping costs $184, and there is a 12% tax on positive profit. Calculate final profit after tax. Work carefully and verify each intermediate result."),
        ("logic_chain","Six people A, B, C, D, E, F sit in six numbered seats in a row. A is not at either end. C is immediately to the left of D. E is somewhere to the right of B. F is exactly two seats away from A. B is not adjacent to C. Enumerate all arrangements satisfying these constraints, explaining a systematic method and checking each condition.")]
    for label,problem in problems:
        t0=time.time()
        messages=[{"role":"user","content":problem+" Show a detailed, step-by-step solution and verification."}]
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
        n=ids.shape[-1]; base.biases=None; base.capture=True
        r=model(input_ids=ids,use_cache=True); c=r.past_key_values; z=r.logits[0,-1].float()
        past={}; collect(past); prefix=[]
        # Generate 192 reasoning tokens, then compact before processing the final generated token.
        for i in range(192):
            t=int(z.argmax()); prefix.append(t)
            if i==191: break
            r=base.step(c,t,n+i); c=r.past_key_values; z=r.logits[0,-1].float(); collect(past)
        pairs=base.pairs_of(c); n0=n+191; pivot=prefix[-1]
        pastq={l:q[:,:,-128:,:] for l,q in combine(past).items()}
        future={}; teacher=[]; logits=[]; c=base.make_cache(pairs)
        t=pivot
        for i in range(128):
            r=base.step(c,t,n0+i); c=r.past_key_values; collect(future)
            z=r.logits[0,-1].float(); logits.append(z.clone()); t=int(z.argmax()); teacher.append(t)
        futureq=combine(future); base.capture=False
        print("BASELINE "+json.dumps(dict(context=label,cache=n0,prefix_generated=192,continuation=128,first_eos=next((i for i,t in enumerate(teacher) if t==tok.eos_token_id),None))),flush=True)
        tests=[("identity",n0),("matched",math.ceil(n0/1.1)),("matched",math.ceil(n0/1.25)),("matched",math.ceil(n0/2)),("delete",math.ceil(n0/2)),("matched",math.ceil(n0/10)),("oracle",math.ceil(n0/2)),("oracle",math.ceil(n0/10))]
        for method,m in tests:
            start=time.time()
            if method=="identity": cp,b,e=pairs,None,[0,0]
            else: cp,b,e=fit(pairs,futureq if method=="oracle" else pastq,m,method)
            base.biases=b if method not in ("identity","delete") else None
            c=base.make_cache(cp); t=pivot; agree=[]; kls=[]; margins=[]
            for i,y in enumerate(teacher):
                r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
                p=logits[i].log_softmax(-1); q=z.log_softmax(-1)
                agree.append(int(z.argmax())==y); kls.append(float((p.exp()*(p-q)).sum()))
                top=logits[i].topk(2).values; margins.append(float(top[0]-top[1]))
                t=y
            ep=next((i for i,x in enumerate(agree) if not x),128)
            item=dict(context=label,method=method,original=n0,compact=m,exact_prefix=ep,exact_128=ep==128,teacher_agreement=sum(agree),mean_kl=float(np.mean(kls)),fit_mass_error=e[0],fit_attention_error=e[1],first_mismatch_margin=None if ep==128 else margins[ep],seconds=time.time()-start,uses_future_queries=method=="oracle")
            results.append(item); print("RESULT "+json.dumps(item),flush=True)
            with open("kv-long-results.json","w") as f: json.dump(results,f,indent=2)
        print("CONTEXT_SECONDS",label,time.time()-t0,flush=True)
    base.biases=None
if __name__=="__main__": run()
