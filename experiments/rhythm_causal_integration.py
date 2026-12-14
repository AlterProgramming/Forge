"""Causal integration: test where an operand representation can enter a new
computation without overwriting its result. Native frozen Qwen2.5 only.
No recurrent ticks, no learned bridge, no answer-bearing donor context.
"""
import argparse,json,time
from pathlib import Path
import torch
from rhythm_latent_succession import prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary

A=tuple(range(7));B=(1,2,3);LAYERS=(0,6,12,18,23)
SITES=("operand","delimiter","terminal")
ARMS=("true","wrong","random")
def donor_text(a,family,form):
    v=str(a) if form==0 else WORDS[a]
    text=f"First digit: {v}\nThis is the first record." if family==0 else f"A sealed label contains {v}.\nIdentify the digit on this label."
    mark=text.index(v,text.index(":")+1 if family==0 else text.index("contains")+len("contains"))
    return text,(mark,mark+len(v))
def receiver_text(b,task,a=None):
    v="?" if a is None else str(a)
    text=f"First digit: {v}\nSecond digit: {b}\n"
    text+=("What is their sum? Return only one digit." if task=="sum" else "Return only the second digit.")
    start=text.index(":")+2
    return text,(start,start+len(v))
def encode(r,text,span):
    rendered=prompt(r,text);start=rendered.index(text);lo,hi=[start+i for i in span]
    e=r.tok(rendered,add_special_tokens=False,return_tensors="pt",return_offsets_mapping=True)
    ids=e.input_ids;off=e.offset_mapping[0].tolist()
    hits=[i for i,(a,b) in enumerate(off) if a<hi and b>lo]
    assert hits and hits[-1]+1<ids.shape[1]-1,(rendered,span,off)
    pos=dict(operand=hits[-1],delimiter=hits[-1]+1,terminal=ids.shape[1]-1)
    return ids,pos
def inspect(r,ids,layers=None):
    z=r.model(input_ids=ids,use_cache=False,output_hidden_states=layers is not None,logits_to_keep=1)
    p=z.logits[0,-1].float().softmax(-1)
    return p,({l:z.hidden_states[l][0].float().clone() for l in layers} if layers is not None else None)
def patched(r,core,ids,layer,pos,vector):
    def change(mod,args,kw):
        h=(args[0] if args else kw["hidden_states"]).clone()
        h[:,pos]=vector.to(h.dtype)
        return ((h,*args[1:]),kw) if args else (args,{**kw,"hidden_states":h})
    handle=core.layers[layer].register_forward_pre_hook(change,with_kwargs=True)
    try:return inspect(r,ids)[0]
    finally:handle.remove()
def tv(a,b):return float((a-b).abs().sum()/2)
def metrics(rows):
    return dict(target=summary([r["target"] for r in rows]),
        donor_copy=summary([r["donor_copy"] for r in rows]),
        other_operand=summary([r["other_operand"] for r in rows]),
        wrong_sum=summary([r["wrong_sum"] for r in rows]),
        mean_tv=sum(r["tv"] for r in rows)/len(rows),
        direct_correct_subset_n=sum(r["oracle_correct"] for r in rows),
        direct_correct_subset_hits=sum(r["oracle_correct"] and r["target"]["alias_correct"] for r in rows))
@torch.no_grad()
def main(family,form):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session("Return one digit.","round_robin",105)
    reset(sess,"tail_bf16");r=sess.rings[3];core,_=decoder(r)
    alias=aliases(r);donors={}
    for a in A:
        ids,pos=encode(r,*donor_text(a,family,form));p,h=inspect(r,ids,LAYERS)
        donors[a]=dict(ids=ids,pos=pos,hidden=h,score=score(r,p,alias,a))
    receiver={};controls={};oracle_p={}
    for task in ("sum","second"):
        baseline=[];oracle=[]
        for b in B:
            ids,pos=encode(r,*receiver_text(b,task));p,h=inspect(r,ids,LAYERS)
            receiver[task,b]=dict(ids=ids,pos=pos,p=p,hidden=h)
            for a in A:
                gold=a+b if task=="sum" else b
                actual,ap=encode(r,*receiver_text(b,task,a))
                q,_=inspect(r,actual)
                oracle_p[task,a,b]=q
                baseline.append(score(r,p,alias,gold));oracle.append(score(r,q,alias,gold))
        controls[task]=dict(oracle=summary(oracle),missing_operand=summary(baseline))
    print("INTEGRATION_CONTROL",json.dumps(dict(family=family,form=form,source=summary([x["score"] for x in donors.values()]),controls=controls),allow_nan=False),flush=True)
    report=[];checks=[];raw=[]
    for task in ("sum","second"):
        for layer in LAYERS:
            for site in SITES:
                rows={a:[] for a in ARMS}
                for a in A:
                    wrong=A[(a+3)%len(A)];donor=donors[a];other=donors[wrong]
                    v=donor["hidden"][layer][donor["pos"][site]]
                    w=other["hidden"][layer][other["pos"][site]]
                    for b in B:
                        rec=receiver[task,b];pos=rec["pos"][site];base=rec["hidden"][layer][pos]
                        gold=a+b if task=="sum" else b
                        othergold=wrong+b if task=="sum" else b
                        oracle=oracle_p[task,a,b]
                        rng=torch.Generator().manual_seed(9011+family*100000+form*10000+layer*100+a)
                        noise=torch.randn(base.shape,generator=rng);noise*=float((v-base).norm())/noise.norm().clamp_min(1e-12)
                        for arm,patch in (("true",v),("wrong",w),("random",base+noise)):
                            p=patched(r,core,rec["ids"],layer,pos,patch)
                            row=dict(a=a,b=b,target=score(r,p,alias,gold),donor_copy=score(r,p,alias,a),
                                other_operand=score(r,p,alias,b),wrong_sum=score(r,p,alias,othergold),
                                tv=tv(p,rec["p"]),oracle_correct=score(r,oracle,alias,gold)["alias_correct"])
                            rows[arm].append(row)
                            if family==0 and form==0 and layer==0 and site=="operand" and arm=="true":
                                actual,_=encode(r,*receiver_text(b,task,a))
                                aligned=actual.shape==rec["ids"].shape and int((actual!=rec["ids"]).sum())==1 and int(actual[0,pos])==int(donor["ids"][0,donor["pos"][site]])
                                if aligned:checks.append(tv(p,oracle))
                for arm in ARMS:
                    result=dict(family=family,form=form,task=task,layer=layer,site=site,arm=arm,**metrics(rows[arm]))
                    report.append(result);raw.append(dict(**result,rows=rows[arm]))
                    print("INTEGRATION_CASE",json.dumps(result,allow_nan=False),flush=True)
    if family==0 and form==0:
        assert len(checks)>0,"no aligned embedding positive controls"
        assert max(checks)<.08,("embedding control differs materially from direct input",max(checks))
    out=Path("causal_integration_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(family=family,form=form,controls=controls,rows=raw,
       embedding_control_n=len(checks),embedding_control_max_tv=max(checks) if checks else None,
       limitations=["only Qwen2.5, chosen for positive earlier transfer",
        "donor includes first operand alone, not second operand or joint answer",
        "native single-pass forward diagnostic, zero lifetime ticks",
        "aligned layer-zero numeric transplant is a token substitution positive control, not latent composition evidence",
        "other contexts and word forms may differ in positional encoding and tokenization",
        "random perturbation matches displacement norm per recipient; wrong donor tests causal label dependence",
        "two fixed tasks; restricted digit and raw token correctness measured separately",
        "no shared emissions, new weights, or learned communication"]),indent=2,allow_nan=False))
    print("INTEGRATION_COMPLETE",json.dumps(dict(family=family,form=form,cases=len(report),
        patched_forwards=len(report)*len(A)*len(B),embedding_control_n=len(checks),
        embedding_control_max_tv=max(checks) if checks else None,native_ticks=0,seconds=time.perf_counter()-started),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--family",type=int,required=True);p.add_argument("--form",type=int,required=True);a=p.parse_args();main(a.family,a.form)
