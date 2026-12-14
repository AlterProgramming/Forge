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
    snapshots={}
    selected_ticks={0,16,32,40,48,52,53,54,56,60,62,63,64,65,66,68,70,72,76,80,83,84,88,96,112,128}
    pulse_ticks=[i+1 for i in range(64) if events[i,idx]]
    # Retain exact full-batch source states prior to each original exchange.
    pre={}
    def step(s,t,ev):
        fire=ev[t-1]
        e=torch.cat([fire,fire]).float()[None,:,None,None]*pulse
        return apply((1-e)*s+e*s.flip(0))
    def detail(prob,y=3,alt=5):
        m=sum(digitmass(prob,d) for d in range(1,9))
        p=digitmass(prob,y)
        return dict(p=p,conditional=p/max(m,1e-30),digit_mass=m,
            alt=digitmass(prob,alt),source_copy=digitmass(prob,3),top_digit=max(digits,key=lambda k:digitmass(prob,int(k))),
            top_token=tok.decode([int(prob.argmax())]),rank=int((prob>prob[digits[str(y)]].max()).sum())+1,
            digits={k:digitmass(prob,int(k)) for k in digits})
    s=h.clone(); iso=h.clone()
    trace=[]
    for t in range(129):
        if t:
            if t in pulse_ticks:pre[t]=s.clone()
            s=step(s,t,events);iso=apply(iso)
        if t in selected_ticks or 40<=t<=96:
            p=read(s);q=read(iso)
            row=dict(tick=t,correct=detail(p[1,idx]),wrong=detail(p[1,N+idx]),isolated=detail(q[1,idx]),
                contrast=float((s[0,idx]-s[1,idx]).square().mean().sqrt()/target),
                communicated=bool(t and events[t-1,idx]))
            trace.append(row)
            if mode=="trace":print("SPIKE_TRACE",json.dumps(row),flush=True)
        if t in (16,32,48,64,80,96,128):
            snapshots[t]=(s[1,idx].clone(),s[1,N+idx].clone(),iso[1,idx].clone())
    observed=next(r["correct"]["p"] for r in trace if r["tick"]==64)
    ratio=observed/original
    reproduced=.8<=ratio<=1.25
    print("REPRODUCTION",json.dumps(dict(expected=original,actual=observed,ratio=ratio,pass_gate=reproduced,pulse_ticks=pulse_ticks)),flush=True)
    out=dict(mode=mode,revision=model.config._commit_hash,trace=trace,original_probability=original,reproduction_ratio=ratio,reproduced=reproduced,
        limitations=["replay exact event schedule from immutable original artifact, not adaptive rediscovery",
        "single selected outlier, exploratory post-selection; no generalization claim",
        "frozen one-layer recurrence, original weak readout; correct digit is not unrestricted generation",
        "relay uses normalized state differences, not an established computation representation"])
    def save():
        Path("spike_report.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    save()
    if not reproduced:return
    if mode.startswith("ablate"):
        group=int(mode[-1]);out["ablations"]=[]
        for t in pulse_ticks[group::3]:
            # Remove one pulse on the target case only. Retain all other event times.
            ev=events.clone();ev[t-1,idx]=False
            z=pre[t].clone()
            rows=[]
            for j in range(t,97):
                z=step(z,j,ev)
                if j in (48,56,60,62,64,66,68,72,80,96):
                    p=read(z)
                    rows.append(dict(tick=j,correct=detail(p[1,idx]),wrong=detail(p[1,N+idx])))
            row=dict(removed_tick=t,records=rows)
            out["ablations"].append(row)
            print("ABLATION",json.dumps(row),flush=True)
            save()
    if mode=="relay":
        # Independent C receives source-specific difference, with an unrelated
        # local operand. Test the downstream sum (3+c), not copying digit 3.
        # Exact original shape and batch size are retained.
        cs=(1,2,3)
        base_ids=torch.tensor([prompt("?",c) for c in cs])
        full_ids=torch.tensor([prompt(3,c) for c in cs])
        wrong_ids=torch.tensor([prompt(5,c) for c in cs])
        native=model(input_ids=full_ids,use_cache=False,logits_to_keep=1).logits[:,-1].float().softmax(-1)
        oracle=[detail(native[i],3+c,5+c) for i,c in enumerate(cs)]
        out["relay_oracle"]=oracle
        print("RELAY_ORACLE",json.dumps(oracle),flush=True)
        cstate=norm(model(input_ids=base_ids,use_cache=False,output_hidden_states=True,logits_to_keep=1).hidden_states[14].float())
        out["relay"]=[]
        for age,(good,bad,ind) in snapshots.items():
            for eps in (.02,.10):
                rng=torch.Generator().manual_seed(17)
                raw={"blocked":torch.zeros_like(good),"correct":good-ind,"wrong":bad-ind,
                    "random":torch.randn(good.shape,generator=rng),"copy_only":good,
                    "isolated_source":ind}
                vals=[];labels=[]
                for label,d in raw.items():
                    d=d*eps*target/d.square().mean().sqrt().clamp_min(1e-12)
                    for k,c in enumerate(cs):vals.append(cstate[k]+d);labels.append((label,c))
                # Pad to exact original recurrent batch; no coupling between rows.
                z=torch.stack(vals+[vals[0]]*(2*B-len(vals))).reshape(2,B,T,D)
                for k in range(9):
                    if k:
                        z=apply(z)
                    if k not in (0,1,2,4,8):continue
                    p=read(z).reshape(2*B,-1)
                    rows=[dict(arm=label,c=c,**detail(p[i],3+c,5+c)) for i,(label,c) in enumerate(labels)]
                    rec=dict(source_age=age,pulse=eps,horizon=k,rows=rows)
                    out["relay"].append(rec)
                    print("RELAY",json.dumps(rec),flush=True)
                save()
    print("SPIKE_COMPLETE",json.dumps(dict(mode=mode,reproduced=reproduced,seconds=time.perf_counter()-t0)),flush=True)
main()
