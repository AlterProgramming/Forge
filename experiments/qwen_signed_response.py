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
    def step(s,t,ev):
        fire=ev[t-1]
        e=torch.cat([fire,fire]).float()[None,:,None,None]*pulse
        return apply((1-e)*s+e*s.flip(0))
    def rms(x):return x.square().mean(dim=(-2,-1),keepdim=True).sqrt()
    def match(x,d):return x*rms(d)/rms(x).clamp_min(1e-12)
    def detail(p,y,w):
        masses=torch.tensor([digitmass(p,k) for k in range(1,9)])
        v=float(masses[y-1]);alt=float(masses[w-1]);mass=float(masses.sum())
        return dict(p=v,conditional=v/max(mass,1e-30),digit_mass=mass,margin=math.log(max(v,1e-30)/max(alt,1e-30)),
            top_digit=int(masses.argmax())+1,rank=int((p>p[digits[str(y)]].max()).sum())+1,
            digits=masses.tolist())
    events=torch.cat([events,torch.zeros((192-events.shape[0],N),dtype=torch.bool)],0)
    # The ablation applies to all cases independently; only actual tick-5 exchanges count.
    ablated=events.clone();ablated[4,:]=False
    eligible=[i for i in range(N) if bool(events[4,i])]
    ages=(5,9,13,21,32,40,53,64,70,80,96,112,128,144,160,176,192)
    s=h.clone();z=h.clone();states={}
    for t in range(193):
        if t:s=step(s,t,events);z=step(z,t,ablated)
        if t in ages:states[t]=(s.clone(),z.clone())
    actual=detail(read(states[64][0])[1,idx],3,5)["p"]
    base=detail(read(states[64][1])[1,idx],3,5)["p"]
    gate=.8<=actual/original<=1.25 and base<actual/1000
    print("REPRODUCTION",json.dumps(dict(original=original,reproduced=actual,ablated=base,gate=gate,eligible=eligible,pairs=pairs)),flush=True)
    report=dict(mode=mode,revision=model.config._commit_hash,gate=gate,eligible=eligible,records=[],limitations=[
        "selected discovery case 2+1; remaining eligible cases are same original task family, not external test",
        "cross-age vector transplantation is not natural evolution",
        "original readout weak; signed log margin and digit-normalized probability are not solved tasks",
        "same case control uses identical recipient, dose, direction norm, horizon and frozen forward passes",
        "selection of ages and endpoints follows earlier discovery; report every tested condition"])
    def save():Path("signed_response.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    if not gate:return
    modeparts=mode.split("_")
    family=modeparts[0];dest=int(modeparts[1])
    group=int(modeparts[2]) if len(modeparts)>2 else 0
    # Evaluate fixed recipient age and all source ages (discovery case), or
    # three disjoint groups of remaining eligible cases at prespecified ages.
    if family=="spike":
        case_ids=[idx]
        source_ages=ages[group::3]
        scales=(-1.,-.75,-.5,-.25,-.1,0.,.1,.25,.5,.75,1.)
        seeds=(17,53,91,127)
    else:
        case_ids=[i for i in eligible if i!=idx][group::3]
        source_ages=(32,64,96,128,160,192)
        scales=(-1.,-.5,-.1,0.,.1,.5,1.)
        seeds=(17,53,91)
    # Fixed same-case destination norm. Compare sign on the same random direction.
    # Random controls independent of source age are repeated exactly, not new trials.
    dg,da=states[dest]
    horizons=(0,1,4,8,16,32) if dest==32 else (0,1,4,8,11,16,32)
    for i in case_ids:
        a,b=pairs[i];y=a+b;w=wrong[i][0]+b
        ref=dg[1,i]-da[1,i]
        if float(rms(ref))<1e-12:continue
        bstate=da[:,i].clone()
        def build(v):return torch.stack([bstate[0],bstate[1]+v])
        directions=[]
        for age in source_ages:
            sg,sa=states[age]
            d=sg[1,i]-sa[1,i]
            wd=sg[1,N+i]-sa[1,N+i]
            if float(rms(d))<1e-12:continue
            directions.append((age,"causal",match(d,ref),float(rms(d)/target)))
            if float(rms(wd))>=1e-12:directions.append((age,"wrong",match(wd,ref),float(rms(wd)/target)))
        directions.append((dest,"same_age",ref,float(rms(ref)/target)))
        for seed in seeds:
            noise=torch.randn(ref.shape,generator=torch.Generator().manual_seed(seed+1000*i))
            directions.append((-1,f"random_{seed}",match(noise,ref),None))
        variants=[(age,label,lam,raw,build(lam*d)) for age,label,d,raw in directions for lam in scales]
        # Preserve original batch shape; independent case slots carry interventions.
        for offset in range(0,len(variants),N):
            v=variants[offset:offset+N];q=da.clone()
            for j,(_,_,_,_,initial) in enumerate(v):q[:,j]=initial
            rows=[[] for _ in v]
            for k in range(max(horizons)+1):
                if k:q=apply(q)
                if k in horizons:
                    p=read(q)
                    for j in range(len(v)):rows[j].append(dict(horizon=k,**detail(p[1,j],y,w)))
            for j,(age,label,lam,raw,initial) in enumerate(v):
                rec=dict(case=i,a=a,b=b,source_age=age,destination_age=dest,direction=label,dose=lam,
                    raw_source_rms=raw,matched_delta_rms=float(rms(ref)/target),records=rows[j])
                report["records"].append(rec)
                print("SIGNED",json.dumps(rec),flush=True)
            save()
    print("SIGNED_COMPLETE",json.dumps(dict(mode=mode,conditions=len(report["records"]),cases=case_ids,seconds=time.perf_counter()-t0)),flush=True)
main()
