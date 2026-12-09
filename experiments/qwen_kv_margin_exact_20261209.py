import argparse, json, math, time
import numpy as np
import torch
from scipy.linalg import qr
from scipy.optimize import lsq_linear
import qwen_kv_compaction_20261209 as base

model,tok=base.model,base.tok
torch.manual_seed(42)
problems={
"arithmetic":"A warehouse starts with 37 crates of 24 bottles each. Sell three eighths at $7 each, discard 42 broken bottles, and sell the rest at $4 each. Initial cost is $1300 and shipping is $184. Apply 12% tax to positive profit. Then compute the outcome if the initial number of crates doubles but all fixed costs stay unchanged, explain the assumptions, and independently verify both outcomes.",
"logic":"Six people A,B,C,D,E,F sit in six seats. A is not at an end. C is immediately left of D. E is right of B. F is exactly two seats from A. B is not adjacent to C. Enumerate all arrangements with a systematic case analysis, verify the enumeration independently, and explain how it changes if B and C must instead be adjacent.",
"algorithm":"Trace Dijkstra's algorithm from A on an undirected graph with weighted edges AB=7, AC=9, AF=14, BC=10, BD=15, CD=11, CF=2, DE=6, EF=9. Show the priority queue and distances after each step, prove the shortest paths, then recompute if CF changes from 2 to 20 and explain the differences."
}
def call(pairs,b,tokens,start):
    base.biases=b
    return model(input_ids=torch.tensor([tokens]),past_key_values=base.make_cache(pairs),
                 position_ids=torch.arange(start,start+len(tokens))[None],use_cache=True)

def collect(buf):
    for l,q in base.queries.items(): buf.setdefault(l,[]).append(q.detach().clone())

@torch.no_grad()
def fit(pairs,qs,m,sensitivity=None):
    cp=[]; bs=[]
    for l,(K,V) in enumerate(pairs):
        kk=[]; vv=[]; bb=[]
        for h in range(K.shape[1]):
            k=K[0,h].numpy().astype(np.float64); v=V[0,h].numpy().astype(np.float64)
            g=qs[l].shape[1]//K.shape[1]; d=k.shape[-1]
            q=qs[l][0,h*g:(h+1)*g,-152:,:].reshape(-1,d).numpy().astype(np.float64)
            a=q@k.T/math.sqrt(d); a-=a.max(1,keepdims=True)
            p=np.exp(a); p/=p.sum(1,keepdims=True)
            keep=min(12,max(4,m//5))
            fixed=np.r_[np.arange(4),np.arange(len(k)-(keep-4),len(k))]
            others=np.setdiff1d(np.arange(len(k)),fixed)
            score=np.ones(len(k))
            if sensitivity is not None:
                s=sensitivity[l][0,h].numpy()
                score=1+4*np.clip(s/(np.quantile(s,.9)+1e-12),0,3)
            _,_,order=qr(p[:,others]*score[others],mode="economic",pivoting=True)
            idx=np.r_[fixed,others[order[:m-len(fixed)]]]
            f=p[:,idx]
            w=lsq_linear(f,np.ones(len(f)),bounds=(1e-4,100.),method="bvls",tol=1e-7,max_iter=50).x
            design=f*w; old=v[idx]; ridge=1e-4
            newv=old+np.linalg.solve(design.T@design+ridge*np.eye(m),design.T@(p@v-design@old))
            kk.append(torch.tensor(k[idx],dtype=K.dtype)); vv.append(torch.tensor(newv,dtype=V.dtype)); bb.append(torch.tensor(np.log(w),dtype=K.dtype))
        cp.append((torch.stack(kk)[None],torch.stack(vv)[None]))
        bs.append(torch.stack(bb)[None])
    return cp,bs

def sensitivity(pairs,cal,start,teacher):
    # Sensitivity to per-entry attention mass, measured only on already observed tokens.
    b=[torch.zeros(K.shape[:3],requires_grad=True) for K,V in pairs]
    with torch.enable_grad():
        out=call(pairs,b,cal,start).logits[0].float()
        target=teacher.argmax(-1)
        runner=teacher.topk(2,dim=-1).indices[:,1]
        margin=out.gather(1,target[:,None]).squeeze(1)-out.gather(1,runner[:,None]).squeeze(1)
        losses=torch.nn.functional.softplus(-margin)
        accum=[torch.zeros_like(x) for x in b]
        for j,part in enumerate(losses.chunk(4)):
            grad=torch.autograd.grad(part.sum(),b,retain_graph=j<3)
            accum=[a+g.detach().abs() for a,g in zip(accum,grad)]
    base.biases=None
    return accum

def optimize(cp,bs,cal,start,teacher,steps,objective):
    # Optimize synthetic cache tensors only. The Qwen model is frozen.
    with torch.enable_grad():
        cp0=[(k.clone(),v.clone()) for k,v in cp]
        b0=[b.clone() for b in bs]
        cp=[(k.clone().requires_grad_(),v.clone().requires_grad_()) for k,v in cp]
        bs=[b.clone().requires_grad_() for b in bs]
        params=[x for p in cp for x in p]+bs
        opt=torch.optim.Adam(params,lr=.008)
        targets=teacher.argmax(-1)
        top=teacher.topk(32,dim=-1).indices
        tz=teacher.gather(1,top)
        teacher_prob=teacher.softmax(-1)
        best=None; best_key=None
        for i in range(steps+1):
            opt.zero_grad(set_to_none=True)
            z=call(cp,bs,cal,start).logits[0].float()
            logp=z.log_softmax(-1)
            kl=(teacher_prob*(teacher.log_softmax(-1)-logp)).sum(-1).mean()
            selected=z.gather(1,top)
            target=z.gather(1,targets[:,None])
            competitor=z.masked_fill(torch.nn.functional.one_hot(targets,z.shape[-1]).bool(),-float("inf")).max(-1).values
            margin=target.squeeze(1)-competitor
            tm=tz[:,0]-tz[:,1]
            # Preserve a positive margin, especially where the teacher's decision is fragile.
            required=torch.minimum(tm,torch.ones_like(tm)*2)
            violation=torch.relu(required-margin)
            mloss=(violation.square()/(tm.clamp_min(.05)+.5)).mean()
            centered=((selected-selected[:,0:1])-(tz-tz[:,0:1])).square().mean()
            reg=sum(((k-a).square().mean()+(v-c).square().mean()) for (k,v),(a,c) in zip(cp,cp0))/len(cp)
            loss=kl+.02*centered+.002*reg
            if objective=="margin": loss=loss+2*mloss
            agreement=int((z.argmax(-1)==targets).sum())
            key=(agreement,-float(violation.mean().detach()),-float(kl.detach()))
            if best_key is None or key>best_key:
                best_key=key; best=([(k.detach().clone(),v.detach().clone()) for k,v in cp],[b.detach().clone() for b in bs])
            if i%10==0 or i==steps:
                print("CALIBRATION "+json.dumps(dict(objective=objective,iteration=i,agreement=agreement,total=len(cal),kl=float(kl.detach()),margin_violation=float(violation.mean().detach()))),flush=True)
            if i==steps: break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        base.biases=None
    return best[0],best[1],best_key[0]

@torch.no_grad()
def run(label):
    starttime=time.time()
    ids=tok.apply_chat_template([{"role":"user","content":problems[label]+" Provide detailed reasoning, step-by-step calculations and verification."}],tokenize=True,add_generation_prompt=True,return_tensors="pt",enable_thinking=True)
    n=ids.shape[-1]; base.biases=None; base.capture=True
    r=model(input_ids=ids,use_cache=True); c=r.past_key_values; z=r.logits[0,-1].float()
    generated=[]; obs={}; collect(obs); earlier=None
    for i in range(384):
        t=int(z.argmax()); generated.append(t)
        if t==tok.eos_token_id: raise RuntimeError("Early EOS before pivot")
        if i==383: break
        r=base.step(c,t,n+i); c=r.past_key_values; z=r.logits[0,-1].float(); collect(obs)
        if i==358: earlier=base.pairs_of(c)
    full=base.pairs_of(c); n0=n+383; cut=n+359; pivot=generated[-1]
    cal=generated[359:383]
    qs={l:torch.cat(q,dim=2) for l,q in obs.items()}
    base.capture=False
    ref=call(earlier,None,cal,cut).logits[0].float().detach()
    s=sensitivity(earlier,cal,cut,ref)
    candidates=[("identity",n0,full,None,len(cal),0.)]
    for ratio in (2,10):
        budget=math.ceil(n0/ratio); m=budget-len(cal)
        for method in ("matched","sensitive","sensitive_kl","sensitive_margin"):
            t0=time.time()
            cp,b=fit(earlier,qs,m,None if method=="matched" else s)
            if method.endswith("_kl") or method.endswith("_margin"):
                cp,b,acc=optimize(cp,b,cal,cut,ref,40,"margin" if method.endswith("_margin") else "kl")
            # Replay calibration suffix from compressed prefix and keep newly computed KV.
            out=call(cp,b,cal,cut)
            acc=int((out.logits[0].argmax(-1)==ref.argmax(-1)).sum())
            final=base.pairs_of(out.past_key_values)
            assert final[0][0].shape[2]==budget
            candidates.append((method,budget,final,b,acc,time.time()-t0))
            print("BUILT "+json.dumps(dict(context=label,method=method,budget=budget,cal_agreement=acc,seconds=time.time()-t0)),flush=True)
    # No candidate sees queries from this future sequence.
    base.biases=None; c=base.make_cache(full); t=pivot; teacher=[]; logits=[]
    for i in range(256):
        r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
        t=int(z.argmax()); teacher.append(t); logits.append(z.clone())
        if t==tok.eos_token_id: break
    results=[]
    for method,budget,cp,b,acc,seconds in candidates:
        base.biases=b; c=base.make_cache(cp); t=pivot; exact=0; kls=[]; margins=[]
        for i,y in enumerate(teacher):
            r=base.step(c,t,n0+i); c=r.past_key_values; z=r.logits[0,-1].float()
            p=logits[i].log_softmax(-1); q=z.log_softmax(-1)
            kls.append(float((p.exp()*(p-q)).sum()))
            t=int(z.argmax())
            if t!=y:
                top=logits[i].topk(2).values; margins.append(float(top[0]-top[1])); break
            exact+=1
        item=dict(context=label,method=method,original=n0,compact=budget,exact_prefix=exact,reference_length=len(teacher),exact_match=exact==len(teacher),calibration_agreement=acc,calibration_length=len(cal),mean_kl_until_divergence=float(np.mean(kls)),first_mismatch_margin=margins[0] if margins else None,fit_seconds=seconds,uses_future_queries=False)
        results.append(item); print("RESULT "+json.dumps(item),flush=True)
        with open("kv-margin-results-"+label+".json","w") as f: json.dump(results,f,indent=2)
    print("TOTAL_SECONDS",time.time()-starttime,flush=True)
    base.biases=None
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--problem",choices=problems,required=True); run(parser.parse_args().problem)
