"""Causal late-layer state transplant and recurrent placement audit.
Within each backbone, transplant terminal residuals into a fixed unknown context.
No cross-backbone dimension alignment, training, or shared emitted text.
"""
import argparse,json,time
from pathlib import Path
import torch
from rhythm_latent_succession import step,prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,cached_read
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_transmission_gate import classify

# From prior audit; validation uses different prompt wording.
LATE=(25,24,27,23,25,28)
TIMES=(0,2625,5250,10500)
UNKNOWN="A private record is held elsewhere. It contains one decimal digit. What digit does it contain? Return only the digit."
def operand(d,f):
    return f"A document lists exactly one digit: {d}. Which digit is listed?" if f==0 else f"The label on the file is '{WORDS[d]}'. Identify the decimal digit written on the label."
def fullprob(r,ids,patch=None):
    hook=None
    if patch is not None:
        def change(mod,args,kw):
            h=(args[0] if args else kw["hidden_states"]).clone()
            h[:,-1]=patch.to(h.dtype)
            return ((h,*args[1:]),kw) if args else (args,{**kw,"hidden_states":h})
        hook=r.layer.register_forward_pre_hook(change,with_kwargs=True)
    try:
        z=r.model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        return z.softmax(-1).mean(0)
    finally:
        if hook is not None:hook.remove()
def tv(a,b):return float((a-b).abs().sum()/2)
def rms(a):return float(a.float().square().mean().sqrt())
@torch.no_grad()
def main(k):
    torch.set_num_threads(2);start=time.perf_counter()
    sess=Session(UNKNOWN,"round_robin",105)
    r=sess.rings[k];core,_=decoder(r);original=sess.layer_indices[k]
    assert LATE[k]<len(core.layers)
    result={};out=Path("late_state_results");out.mkdir(exist_ok=True)
    for placement,index in (("original",original),("late",LATE[k])):
        r.layer=core.layers[index];sess.layer_indices[k]=index
        for rr in sess.rings:rr.prefix=prompt(rr,UNKNOWN)
        reset(sess,"tail_bf16")
        root=snapshot(sess);prefix=[rr.prefix for rr in sess.rings];x0=sess.x.clone()
        recipient_ids=r.ids.clone();baseline=fullprob(r,recipient_ids)
        alias=aliases(r);base_rows=[score(r,baseline,alias,d) for d in range(10)]*2
        features={t:{n:[[],[]] for n in ("state","combined","message","prediction","patched_prediction")} for t in TIMES}
        records={t:[] for t in TIMES};native=[];identity=[]
        for f in (0,1):
            for d in range(10):
                restore(sess,root)
                for rr,p in zip(sess.rings,prefix):rr.prefix=p
                r.prefix=prompt(r,operand(d,f));shared_bind(r,"",False)
                sess.sent[k]=r.message(torch.ones(6,dtype=torch.bool))
                source_ids=r.ids.clone()
                p0=fullprob(r,source_ids);native.append(score(r,p0,alias,d))
                identity.append(tv(p0,fullprob(r,source_ids,r.h0[:,-1])))
                prev=0
                for t in TIMES:
                    if t:step(sess,t-prev,None)
                    prev=t
                    assert sess.ticks==t and sess.out=="" and sess.emissions==0 and torch.equal(sess.x,x0)
                    h=r.h0+.05*r.s
                    p=cached_read(r,h).float().softmax(-1).mean(0)
                    pp=fullprob(r,recipient_ids,h[:,-1])
                    unchanged=fullprob(r,recipient_ids,r.h0[:,-1])
                    feats=dict(state=r.s[:,-1],combined=h[:,-1],message=sess.sent[k],prediction=p,patched_prediction=pp)
                    for n,v in feats.items():features[t][n][f].append(v.float().flatten().clone())
                    records[t].append(dict(form=f,digit=d,source=score(r,p,alias,d),
                        patched=score(r,pp,alias,d),wrong_label=score(r,pp,alias,(d+5)%10),
                        static_patch=score(r,unchanged,alias,d),patch_tv=tv(pp,baseline),
                        recurrence_patch_tv=tv(pp,unchanged),recurrent_rms=rms(r.s[:,-1])))
                print("LATE_TRAJECTORY",json.dumps(dict(model=k,placement=placement,form=f,digit=d,
                      final=records[TIMES[-1]][-1]),allow_nan=False),flush=True)
        rows=[]
        for t in TIMES:
            a=records[t]
            rows.append(dict(ticks=t,source=summary([v["source"] for v in a]),
                patched=summary([v["patched"] for v in a]),wrong_label=summary([v["wrong_label"] for v in a]),
                static_patch=summary([v["static_patch"] for v in a]),
                patch_tv=sum(v["patch_tv"] for v in a)/20,
                recurrence_patch_tv=sum(v["recurrence_patch_tv"] for v in a)/20,
                recurrent_rms=sum(v["recurrent_rms"] for v in a)/20,
                features={n:classify(v,"prediction" if n.endswith("prediction") else "state") for n,v in features[t].items()}))
        result[placement]=dict(layer=index,native=summary(native),baseline=summary(base_rows),
            identity_patch_max_tv=max(identity),identity_patch_mean_tv=sum(identity)/20,checkpoints=rows)
        print("LATE_CASE",json.dumps(dict(model=k,name=r.name,placement=placement,**result[placement]),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(model=k,name=r.name,results=result,
          limitations=["within-backbone transplant of full terminal hidden vectors, not actual cross-model message transfer",
            "late layer selected on previous fixed digit audit, evaluated on two new templates for same ten digits",
            "recipient text context differs from donor; patch may not be meaningful at all layers",
            "restricted digit and raw token correctness measured separately, not complete generation",
            "wrong-label control is a balanced relabeling of transplanted outputs; no new weights or training",
            "recurrence uses same original normalization and gates at different layer depths, BF16 approximations"]),indent=2,allow_nan=False))
    print("LATE_COMPLETE",json.dumps(dict(model=k,trajectories=40,native_ticks=420000,layer_calls=4000,emissions=0,seconds=time.perf_counter()-start)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=int,required=True);a=p.parse_args();main(a.model)
