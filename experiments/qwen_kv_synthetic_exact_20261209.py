import json, math, time
import numpy as np
import torch
from scipy.linalg import qr
from scipy.optimize import lsq_linear
import qwen_kv_compaction_20261209 as base

model,tok=base.model,base.tok
torch.manual_seed(42)
def collect(buf):
    for l,q in base.queries.items(): buf.setdefault(l,[]).append(q.detach().clone())
def combine(buf):
    return {l:torch.cat(qs,dim=2) for l,qs in buf.items()}

def probe_queries(q,nh,augment):
    # Only observed queries, plus position-shifted counterfactuals.
    q=q[0,:,-192:,:].contiguous()
    nhead,t,d=q.shape
    g=nhead//nh
    def group(x): return x.reshape(nh,g,x.shape[1],d).reshape(nh,-1,d)
    raw=group(q)
    if not augment: return raw
    parts=[raw]
    theta=float(model.config.rope_theta)
    inv=theta**(-torch.arange(0,d,2,dtype=q.dtype)/d)
    for shift in (8,32,128,256):
        angles=shift*inv
        cos=torch.cat([angles.cos(),angles.cos()])
        sin=torch.cat([angles.sin(),angles.sin()])
        sampled=q[:,-96::3,:]
        rotated=torch.cat([-sampled[...,d//2:],sampled[...,:d//2]],dim=-1)
        parts.append(group(sampled*cos+rotated*sin))
    # Local interpolation tests small content changes, not actual future queries.
    mixed=.8*q[:,-96::3,:]+.2*q[:,-95::3,:]
    parts.append(group(mixed))
    return torch.cat(parts,dim=1)

def fit(pairs,qs,m,method):
    out=[]; biases=[]; fit_errors=[]
    for l,(K,V) in enumerate(pairs):
        k=K[0].float(); v=V[0].float(); nh,n,d=k.shape
        q=probe_queries(qs[l],nh,method=="rotary_synthetic")
        full_logits=q@k.transpose(-1,-2)/math.sqrt(d)
        target_logz=full_logits.logsumexp(-1)
        p=full_logits.softmax(-1)
        target=p@v
        keep=min(24,max(4,m//4))
        fixed=np.r_[np.arange(4),np.arange(n-(keep-4),n)] if keep>4 else np.arange(4)
        others=np.setdiff1d(np.arange(n),fixed)
        idxs=[]; vs=[]; bs=[]
        for h in range(nh):
            ph=p[h].numpy().astype(np.float64)
            _,_,order=qr(ph[:,others],mode="economic",pivoting=True)
            idx=np.r_[fixed,others[order[:m-len(fixed)]]]
            f=ph[:,idx]
            w=lsq_linear(f,np.ones(len(f)),bounds=(1e-4,100.),method="bvls",tol=1e-7,max_iter=50).x
            design=f*w
            vh=v[h].numpy().astype(np.float64)
            # Fit unnormalized numerator and keep a regularized solution.
            old=vh[idx]
            ridge=1e-4
            newv=old+np.linalg.solve(design.T@design+ridge*np.eye(m),design.T@(ph@vh-design@old))
            idxs.append(torch.tensor(idx)); vs.append(torch.tensor(newv,dtype=k.dtype)); bs.append(torch.tensor(np.log(w),dtype=k.dtype))
        idx=torch.stack(idxs)
        k0=k.gather(1,idx[:,:,None].expand(-1,-1,d))
        v0=torch.stack(vs); b0=torch.stack(bs)
        if method=="matched":
            k1,v1,b1=k0,v0,b0
        else:
            # Only replacement cache parameters are optimized. No model gradients.
            with torch.enable_grad():
                k1=k0.clone().requires_grad_()
                v1=v0.clone().requires_grad_()
                b1=b0.clone().requires_grad_()
                opt=torch.optim.Adam([{"params":[k1],"lr":0.018},{"params":[v1],"lr":0.015},{"params":[b1],"lr":0.025}])
                scale=target.square().mean(dim=(1,2),keepdim=True).clamp_min(1e-5)
                kscale=k0.square().mean().clamp_min(1e-5)
                vscale=v0.square().mean().clamp_min(1e-5)
                for i in range(120):
                    opt.zero_grad(set_to_none=True)
                    a=q@k1.transpose(-1,-2)/math.sqrt(d)+b1[:,None,:]
                    z=a.logsumexp(-1)
                    pred=a.softmax(-1)@v1
                    loss=((pred-target).square()/scale).mean()+.4*(z-target_logz).square().mean()
                    loss+=.0005*((k1-k0).square().mean()/kscale+(v1-v0).square().mean()/vscale)
                    loss.backward()
                    # Protect the first attention-sink and most recent keys/values against drift.
                    k1.grad[:,:keep].zero_()
                    opt.step()
                k1,v1,b1=k1.detach(),v1.detach(),b1.detach()
        a=q@k1.transpose(-1,-2)/math.sqrt(d)+b1[:,None,:]
        pred=a.softmax(-1)@v1
        fit_errors.append([float((a.logsumexp(-1)-target_logz).abs().mean()),float((pred-target).norm()/target.norm().clamp_min(1e-9))])
        out.append((k1[None].contiguous(),v1[None].contiguous()))
        biases.append(b1[None].contiguous())
    return out,biases,np.mean(fit_errors,axis=0).tolist()

@torch.no_grad()
def main():
    results=[]
    problems=[
       ("arithmetic","A warehouse starts with 37 crates of 24 bottles each. Sell three eighths at $7 each, discard 42 broken bottles, and sell the rest at $4 each. Initial cost is $1300 and shipping is $184. Apply 12% tax to positive profit. Then compute the outcome if the initial number of crates doubles but all fixed costs stay unchanged, explain the assumptions, and independently verify both outcomes."),
       ("logic","Six people A,B,C,D,E,F sit in six seats. A is not at an end. C is immediately left of D. E is right of B. F is exactly two seats from A. B is not adjacent to C. Enumerate all arrangements with a systematic case analysis, verify the enumeration independently, and explain how it changes if B and C must instead be adjacent."),
       ("algorithm","Trace Dijkstra's algorithm from A on an undirected graph with weighted edges AB=7, AC=9, AF=14, BC=10, BD=15, CD=11, CF=2, DE=6, EF=9. Show the priority queue and distances after each step, prove the shortest paths, then recompute if CF changes from 2 to 20 and explain the differences.")
    ]
    for label,problem in problems:
        base.biases=None; base.capture=True
        ids=tok.apply_chat_template([{"role":"user","content":problem+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
        n=ids.shape[-1]
        r=model(input_ids=ids,use_cache=True); c=r.past_key_values; z=r.logits[0,-1].float()
        observed={}; collect(observed); generated=[]
        for i in range(384):
            t=int(z.argmax()); generated.append(t)
            if t==tok.eos_token_id: break
            if i==383: break
            r=base.step(c,t,n+i); c=r.past_key_values; z=r.logits[0,-1].float(); collect(observed)
        if len(generated)<384:
            print("SKIP_EARLY_EOS",label,len(generated),flush=True); continue
        pairs=base.pairs_of(c); n0=n+383; pivot=generated[-1]
        qs=combine(observed); base.capture=False
        # Build all compact states before generating any reference continuation.
        tests=[("identity",n0),("matched",math.ceil(n0/2)),("synthetic",math.ceil(n0/2)),("rotary_synthetic",math.ceil(n0/2)),("matched",math.ceil(n0/10)),("synthetic",math.ceil(n0/10)),("rotary_synthetic",math.ceil(n0/10))]
        candidates=[]
        for method,m in tests:
            t0=time.time()
            if method=="identity": cp,b,e=pairs,None,[0,0]
            else: cp,b,e=fit(pairs,qs,m,method)
            candidates.append((method,m,cp,b,e,time.time()-t0))
            print("FIT "+json.dumps(dict(context=label,method=method,compact=m,fit_errors=e,seconds=time.time()-t0)),flush=True)
        del qs,observed
        # Actual autoregressive greedy reference, no teacher-forcing for candidate rollouts.
        base.biases=None; c=base.make_cache(pairs); t=pivot; teacher=[]; logits=[]
        for i in range(256):
            r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
            t=int(z.argmax()); teacher.append(t); logits.append(z.clone())
            if t==tok.eos_token_id: break
        print("BASELINE "+json.dumps(dict(context=label,cache=n0,reference_length=len(teacher),reference_eos=teacher[-1]==tok.eos_token_id)),flush=True)
        for method,m,cp,b,e,fit_sec in candidates:
            base.biases=b; c=base.make_cache(cp); t=pivot; actual=[]; kls=[]; exact_prefix=0
            for i,y in enumerate(teacher):
                r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
                p=logits[i].log_softmax(-1); q=z.log_softmax(-1)
                kls.append(float((p.exp()*(p-q)).sum()))
                t=int(z.argmax()); actual.append(t)
                if t!=y: break
                exact_prefix+=1
            item=dict(context=label,method=method,original=n0,compact=m,reference_length=len(teacher),exact_prefix=exact_prefix,exact_match=exact_prefix==len(teacher),mean_kl_until_divergence=float(np.mean(kls)),fit_log_mass_error=e[0],fit_attention_error=e[1],fit_seconds=fit_sec,uses_future_queries=False)
            results.append(item); print("RESULT "+json.dumps(item),flush=True)
            with open("kv-synthetic-results.json","w") as f: json.dump(results,f,indent=2)
    base.biases=None
if __name__=="__main__": main()
