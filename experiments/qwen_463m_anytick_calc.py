"""Revisit the historical 0/16 CALC benchmark, inherited checkpoint only.
Exact historical prompts and 13 single-digit targets, all 105 ticks.
Gold answers are used only by readout diagnostics, never by recurrent updates.
"""
import argparse, json, hashlib
from pathlib import Path
import torch
import numpy as np
from qwen_six_rhythm_inherited import (
    model,tok,layer,runtime,weights,trace,P,B,cp,adapter_sha,rms,math
)
SYSTEM="You exchange compact machine-readable messages. Reply with the exact required value and nothing else."
TASKS=[(i,j) for i in range(8) for j in range(8) if (i+j)%4==0 and i+j<10]
assert len(TASKS)==13
OUT=Path("anytick_results");OUT.mkdir(exist_ok=True)
assert hashlib.sha256(cp.read_bytes()).hexdigest()=="9b7eccb86f0aaefdda8abae53329e4808371c508b2dcc3cde3e7a583c17c65fd"
DIGITS=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
assert all(len(x)==1 for x in DIGITS)
DIGITS=torch.tensor([x[0] for x in DIGITS])
def score(z,target):
    lp=z.log_softmax(-1);p=lp.exp()
    target_id=int(DIGITS[target]);v=p[:,target_id]
    ix=z.argmax(-1)
    rank=1+(z>z[:,target_id,None]).sum(-1)
    restricted=z[:,DIGITS]
    digit_rank=1+(restricted>restricted[:,target,None]).sum(-1)
    top_p,top_id=p.topk(20,dim=-1)
    return dict(target_p=v.tolist(),rank=rank.tolist(),top1_id=ix.tolist(),
       top1=[tok.decode([int(k)]) for k in ix],digit_rank=digit_rank.tolist(),
       digit_p=p[:,DIGITS].tolist(),digit_conditional_p=restricted.softmax(-1).tolist(),
       top20_ids=top_id.tolist(),top20_p=top_p.tolist(),
       entropy=(-(p*lp).sum(-1)).tolist())
@torch.no_grad()
def case(i,j):
    prompt=f"ROLE: CALCULATE\nVALUES: X={i},Y={j}\nOPERATION: SUM\nANSWER:"
    target=i+j
    ids=tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
       tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors="pt")
    ids=ids.repeat(6,1)
    saved={}
    def capture(mod,args,kwargs):saved.update(args=args,kwargs=kwargs.copy())
    hook=layer.register_forward_pre_hook(capture,with_kwargs=True)
    def logits():
        return model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
    try:z=logits()
    finally:hook.remove()
    args,kw=saved["args"],saved["kwargs"]
    h0=(args[0] if args else kw["hidden_states"]).detach().clone()
    scale=h0.square().mean().sqrt().clamp_min(1e-5)
    def block(h):
        o=layer(h,*args[1:],**kw) if args else layer(**{**kw,"hidden_states":h})
        return o[0] if isinstance(o,(tuple,list)) else o
    def read(h):
        def inject(mod,a,k):
            return ((h,*a[1:]),k) if a else (a,{**k,"hidden_states":h})
        hook=layer.register_forward_pre_hook(inject,with_kwargs=True)
        try:return logits()
        finally:hook.remove()
    assert torch.equal(read(h0),z)
    x=torch.tanh((h0[0,-1]@P)/scale)
    states,active,isolated,counts=trace(x,False)
    assert states.shape[0]==105
    s=torch.zeros_like(h0)
    baseline=score(z,target);baseline.update(tick=0)
    records=[]
    for t in range(105):
        bridge=(torch.tanh(states[t]/4)@B)*math.sqrt(1024/4)*scale*.05
        bridge=bridge[:,None,:].expand_as(h0)
        public=active[t]&~isolated[t]
        neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
        neighbor=neighbor*public[:,None,None]
        g=weights["gates"][(int(runtime["clock"])+t)%105].reshape(6).float()
        h=h0+s+.25*neighbor+bridge
        d=block(h)-h
        d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*scale
        s=torch.where(active[t][:,None,None],.99*s+g[:,None,None]*d,s)
        za=read(h0+.05*s)
        assert torch.isfinite(za).all()
        m=score(za,target);m.update(tick=t+1,state_rms=rms(s),active=active[t].tolist(),isolated=isolated[t].tolist())
        records.append(m)
        if (t+1)%21==0:print("PROGRESS",i,j,t+1,flush=True)
    candidates=[(m["target_p"][r],m["tick"],r+1,m["rank"][r]) for m in records for r in range(6)]
    best=max(candidates,key=lambda x:x[0])
    rank_best=min(candidates,key=lambda x:x[3])
    def hits(k):
        return [(m["tick"],r+1) for m in records for r in range(6) if m["rank"][r]<=k]
    summary=dict(x=i,y=j,target=target,baseline_p=baseline["target_p"][0],baseline_rank=baseline["rank"][0],
        baseline_top1=baseline["top1"][0],baseline_digit_rank=baseline["digit_rank"][0],
        best_p=best[0],best_p_tick=best[1],best_p_region=best[2],rank_at_best_p=best[3],
        best_rank=rank_best[3],best_rank_tick=rank_best[1],best_rank_region=rank_best[2],
        first_top1=hits(1)[0] if hits(1) else None,first_top5=hits(5)[0] if hits(5) else None,
        first_top20=hits(20)[0] if hits(20) else None,top1_observations=len(hits(1)),
        top1_ticks=len(set(t for t,r in hits(1))),top1_regions=sorted(set(r for t,r in hits(1))),
        digit_top1_observations=sum(k==1 for m in records for k in m["digit_rank"]),
        tick105_p=records[-1]["target_p"],tick105_rank=records[-1]["rank"],
        observations=630)
    (OUT/f"case-{i}-{j}.json").write_text(json.dumps(dict(prompt=prompt,system=SYSTEM,ids=ids[0].tolist(),target=target,baseline=baseline,ticks=records,summary=summary),allow_nan=False))
    torch.save(dict(states=states,active=active,isolated=isolated,counts=counts),OUT/f"case-{i}-{j}-source.pt")
    print("CASE",json.dumps(summary),flush=True)
    return summary
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);a=p.parse_args()
    assert 0<=a.shard<3
    rows=[]
    for i,j in TASKS[a.shard::3]:
        rows.append(case(i,j))
        (OUT/"summary.json").write_text(json.dumps(dict(shard=a.shard,checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),adapter_sha256=adapter_sha,source_artifact=16522559795,prior_run=43657885404,prior_strict_calc=0,prior_cases=16,selected_single_digit_cases=13,ticks=105,regions=6,intermediate_tokens=0,rows=rows,limitations=["single-token accessibility not full greedy completion","retrospective answer-aware maximum is not a deployed readout","one-way unchanged checkpoint bridge","three multi-digit targets excluded","no comparison arm beyond tick zero"]),indent=2))
