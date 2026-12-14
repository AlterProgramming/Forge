import json, math, time, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
torch.manual_seed(42)
threshold=.01
pulse=.20
active_ticks=128
total_ticks=192
cooldown=4
name="Qwen/Qwen3-0.6B"
model=AutoModelForCausalLM.from_pretrained(name,revision="c1899de289a04d12100db370d81485cdf75e47ca",torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
tok=AutoTokenizer.from_pretrained(name,revision="c1899de289a04d12100db370d81485cdf75e47ca")
def enc(s): return tok(s,add_special_tokens=False).input_ids
def one(s):
    ids=enc(str(s))
    assert len(ids)==1,(s,ids)
    return ids
def prompt(a,b): return enc("A = ")+one(a)+enc("\nB = ")+one(b)+enc("\nA + B =")
pairs=[(a,b) for a in (1,2,3,4) for b in (1,2)]+[(a,b) for a in (1,2,3,4) for b in (3,4)]
N=len(pairs)
# Wrong donor is a matched permutation of the same digit set.
wrong=[((a+1)%4+1,b) for a,b in pairs]
ids=torch.tensor([prompt(a,"?") for a,b in pairs+wrong]+[prompt("?",b) for a,b in pairs+pairs])
oracle_ids=torch.tensor([prompt(a,b) for a,b in pairs])
digits={str(i): sorted(set(enc(str(i))[-1:] + enc(" "+str(i))[-1:])) for i in range(1,9)}
def digitmass(p,d): return float(p[digits[str(d)]].sum())
def score(p,truth,alternative):
    v=digitmass(p,truth);w=digitmass(p,alternative)
    return dict(prob=v,wrong_prob=w,log_margin=math.log(max(v,1e-30))-math.log(max(w,1e-30)),top_digit=max(digits,key=lambda d:digitmass(p,d)))
@torch.inference_mode()
def main():
    t0=time.perf_counter()
    core=model.model
    layer=core.layers[14]
    h=model(ids,use_cache=False,output_hidden_states=True).hidden_states[14].float()
    h=h.reshape(2,2*N,h.shape[-2],h.shape[-1])
    B,T,D=h.shape[1:]
    pos=torch.arange(T).unsqueeze(0).expand(2*B,-1)
    mask=torch.full((2*B,1,T,T),float("-inf")).triu(1)
    pe=core.rotary_emb(h.reshape(2*B,T,D),pos)
    target=h.square().mean().sqrt()
    def norm(x): return x*target/x.square().mean(dim=(-2,-1),keepdim=True).sqrt().clamp_min(1e-12)
    h=norm(h)
    def apply(x):
        y=layer(x.reshape(2*B,T,D),attention_mask=mask,position_ids=pos,use_cache=False,position_embeddings=pe)
        return norm((y[0] if isinstance(y,tuple) else y).reshape(2,B,T,D))
    def read(x):
        def inject(mod,args,kwargs):
            v=x.reshape(2*B,T,D)
            if args:return (v,*args[1:]),kwargs
            return args,{**kwargs,"hidden_states":v}
        hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
        try: return model(ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float().softmax(-1).reshape(2,B,-1)
        finally:hook.remove()
    oracle=model(oracle_ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float().softmax(-1)
    oracle_rows=[score(oracle[i],a+b,wrong[i][0]+b) for i,(a,b) in enumerate(pairs)]
    print("ORACLE",json.dumps(oracle_rows),flush=True)
    from pathlib import Path
    from statistics import mean
    old=json.loads(Path("original/adaptive_report.json").read_text())
    assert old["revision"]==model.config._commit_hash
    assert old["pairs"]==[list(x) for x in pairs]
    events=torch.tensor(old["arms"]["adaptive"]["events"],dtype=torch.bool).T
    idx=pairs.index((2,1)); assert idx==2
    mode=os.environ["MODE"]
    original=next(x for x in old["arms"]["adaptive"]["records"] if x["tick"]==64)["rows"][idx]["correct_donor"]["prob"]
    import hashlib, gzip
    from itertools import combinations
    root=Path("provenance");root.mkdir(exist_ok=True)
    run_id="forge-49350091590"
    events=torch.cat([events,torch.zeros((192-events.shape[0],N),dtype=torch.bool)],0)
    def rms(x):return float(x.square().mean().sqrt()/target)
    def pointer(i,condition,t,src,dst):
        return f"{run_id}/c{i:02d}/{condition}/t{t:06d}/r{src}-r{dst}"
    def bundle(i,condition,t):
        return f"{run_id}/c{i:02d}/{condition}/t{t:06d}/bundle"
    def step(s,e):
        return apply((1-e)*s+e*s.flip(0))
    def coeff(t):
        return torch.cat([events[t-1],events[t-1]]).float()[None,:,None,None].expand(2,-1,-1,-1).clone()*pulse
    def metrics(p,i):
        a,b=pairs[i];y=a+b;w=wrong[i][0]+b
        v=digitmass(p,y);alt=digitmass(p,w);dm=sum(digitmass(p,k) for k in range(1,9))
        return dict(p=v,conditional=v/max(dm,1e-30),margin=math.log(max(v,1e-30)/max(alt,1e-30)),
            digit_mass=dm,rank=int((p>p[digits[str(y)]].max()).sum())+1,
            top=tok.decode([int(p.argmax())]))
    def log(tag,x):print(tag,json.dumps(x,allow_nan=False),flush=True)
    def append(f,x):f.write(json.dumps(x,allow_nan=False)+"\n")
    def sha(path):
        digest=hashlib.sha256()
        with open(path,"rb") as f:
            for block in iter(lambda:f.read(1<<20),b""):digest.update(block)
        return digest.hexdigest()
    # A single intervention on the recipient; use the original schedule afterward.
    # Gradients target the readout, not the final spike. No parameters updated.
    ages=(8,12,16,20,24,32)
    s=h.clone();z=h.clone();snap={};abl={};base={}
    checkpoints=set(ages)|{0,5,9,13,17,21,25,40,48,53,56,60,62,64,66,68,72,80,96}
    for t in range(97):
        if t:
            e=coeff(t);ea=e.clone()
            if t==5:ea[:,idx]=0
            s=step(s,e);z=step(z,ea)
        if t in checkpoints:
            snap[t]=s.clone();abl[t]=z.clone()
            pp=read(s);qq=read(z)
            base[t]=dict(original=metrics(pp[1,idx],idx),ablated=metrics(qq[1,idx],idx))
    actual=base[64]["original"]["p"];removed=base[64]["ablated"]["p"]
    gate=.8<=actual/original<=1.25 and removed<actual/1000
    log("SUPPRESSION_BASELINE",dict(gate=gate,original=actual,ablated=removed,early={t:base[t] for t in ages}))
    if not gate:raise RuntimeError("reproduction gate failed")
    report=dict(mode=mode,pointer=bundle(idx,"correct",5),gate=gate,baseline=base,records=[],
        limitations=["one selected source trajectory; no claim of generalization",
        "suppression defined relative to a readout, not an independent latent mechanism",
        "intervening on readout-sensitive directions can change other latent properties",
        "fixed schedule; does not measure effects of altered adaptive firing",
        "gradient is local; realized immediate readout is measured for every intervention"])
    def save():Path("suppression_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    def unit(x):return x/x.square().mean().sqrt().clamp_min(1e-12)
    def project(x,d):return x-(x*d).sum()/d.square().sum().clamp_min(1e-20)*d
    def grad_direction(state,objective):
        # Clone inside inference_mode(False), because inference tensors cannot
        # save intermediate values for backward. Only the state is differentiated.
        with torch.inference_mode(False),torch.enable_grad():
            v=state.detach().clone().requires_grad_(True)
            def inject(mod,args,kwargs):
                q=v.reshape(2*B,T,D)
                if args:return (q,*args[1:]),kwargs
                return args,{**kwargs,"hidden_states":q}
            hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
            try:
                logits=model(ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float().reshape(2,B,-1)
                p=logits[1,idx]
                y=sum(pairs[idx]);w=wrong[idx][0]+pairs[idx][1]
                m=torch.logsumexp(p[digits[str(y)]],0)
                if objective=="margin":m=m-torch.logsumexp(p[digits[str(w)]],0)
                else:m=m-torch.logsumexp(p,0)
                g=torch.autograd.grad(m,v)[0][1,idx].detach().clone()
            finally:hook.remove()
        return g
    def batch(age,variants,kind):
        for off in range(0,len(variants),N-1):
            v=variants[off:off+N-1]
            q=snap[age].clone()
            # Slot 0 is an unmodified replay check.
            q[:,0]=snap[age][:,idx]
            for j,(label,scale,initial) in enumerate(v,1):q[:,j]=initial
            rows=[[] for _ in v]
            for t in range(age,97):
                if t>age:
                    e=coeff(t)
                    for j in range(len(v)+1):e[:,j]=pulse*float(events[t-1,idx])
                    q=step(q,e)
                if t in snap and rms(q[:,0]-snap[t][:,idx])>1e-4:
                    raise RuntimeError("unmodified replay mismatch")
                if t in checkpoints or t==age:
                    p=read(q)
                    for j in range(len(v)):
                        rows[j].append(dict(tick=t,**metrics(p[1,j+1],idx)))
            for j,(label,scale,initial) in enumerate(v):
                rec=dict(age=age,kind=kind,arm=label,scale=scale,
                    perturbation_rms=rms(initial-snap[age][:,idx]),records=rows[j])
                report["records"].append(rec)
                log("SUPPRESSION_TEST",rec)
            save()
    if mode.startswith("age_"):
        age=int(mode.split("_")[1])
        state=snap[age];a=state[:,idx].clone();b=abl[age][:,idx].clone()
        d=a[1]-b[1];dn=d.square().mean().sqrt()
        # Gradient direction orthogonal to the original-vs-ablated difference:
        # changes immediate readout while retaining projection onto that difference.
        gm=grad_direction(state,"margin");gp=grad_direction(state,"logp")
        gmo=project(gm,d);gpo=project(gp,d)
        directions=[("toward_ablated",-unit(d)),("margin_gradient",unit(gm)),
            ("logp_gradient",unit(gp)),("margin_orthogonal_to_delta",unit(gmo)),
            ("logp_orthogonal_to_delta",unit(gpo))]
        for seed in (17,53,91,127):
            r=torch.randn(d.shape,generator=torch.Generator().manual_seed(seed))
            directions.append((f"random_orthogonal_{seed}",unit(project(r,d))))
        variants=[("original",0.,a),("ablated_recipient",1.,torch.stack([a[0],b[1]])),("ablated_both",1.,b)]
        for label,g in directions:
            for lam in (-1.,-.5,-.25,-.1,.1,.25,.5,1.):
                q=a.clone();q[1]+=lam*dn*g
                variants.append((label,lam,q))
        batch(age,variants,"single_tick")
    elif mode.startswith("window_"):
        objective=mode.split("_")[1]
        # Repeated steering: choose direction based only on original state's local
        # readout gradient, not on the endpoint. Match signed perturbations and
        # include random directions projected off the tick-5 causal difference.
        window=(8,12,16,20,24)
        directions={}
        for t in window:
            d=snap[t][1,idx]-abl[t][1,idx]
            g=project(grad_direction(snap[t],objective),d)
            directions[t]=dict(steer=unit(g)*d.square().mean().sqrt())
            for seed in (17,53,91,127):
                r=torch.randn(d.shape,generator=torch.Generator().manual_seed(seed+t*1000))
                directions[t][f"random_{seed}"]=unit(project(r,d))*d.square().mean().sqrt()
        variants=[(label,lam) for label in ("steer","random_17","random_53","random_91","random_127") for lam in (-.25,-.1,.1,.25)]+[("steer",0.)]
        for off in range(0,len(variants),N-1):
            v=variants[off:off+N-1];q=snap[8].clone()
            for j in range(len(v)+1):q[:,j]=snap[8][:,idx]
            rows=[[] for _ in v]
            for t in range(8,97):
                if t>8:
                    e=coeff(t)
                    for j in range(len(v)+1):e[:,j]=pulse*float(events[t-1,idx])
                    q=step(q,e)
                if t in window:
                    for j,(label,lam) in enumerate(v,1):q[1,j]+=lam*directions[t][label]
                if t in checkpoints:
                    p=read(q)
                    for j in range(len(v)):rows[j].append(dict(tick=t,**metrics(p[1,j+1],idx)))
            for j,(label,lam) in enumerate(v):
                rec=dict(age=8,kind="window_"+objective,arm=label,scale=lam,records=rows[j])
                report["records"].append(rec);log("SUPPRESSION_TEST",rec)
            save()
    else:raise ValueError(mode)
    log("SUPPRESSION_COMPLETE",dict(mode=mode,conditions=len(report["records"]),seconds=time.perf_counter()-t0))
main()
