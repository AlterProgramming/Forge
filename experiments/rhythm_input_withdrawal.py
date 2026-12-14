"""Input withdrawal with matched native-clock forks; no fitted alignment.
Acquire a recurrent increment in one prompt, then rebind the same frozen
backbone to a different prompt with the original digit absent. Erase all
donor-specific pretrained working states, including the centering residual.
Only the explicitly transplanted increment may carry donor information.
"""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from rhythm_latent_succession import prompt
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,full_read
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_causal_integration import donor_text,receiver_text,encode,inspect,patched
from rhythm_location_factorial import bind,read,message,invalidate,changed_layers,tv
from rhythm_temporal_channel import advance,normalized

SOURCE=3
A=(0,2,4,6);B=(1,3)
ORIGINS=(630,1260,5250,10500);DWELLS=(0,1260,5250)
ARMS=("retained","wrong","erased","random")
def hash_tensor(x):
    return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()
def center(r,p,mode):
    if mode!="centered":return None
    return normalized(changed_layers(r,r.h0,"rec_bank",[r.layer],p)[:,:1].float()-r.h0[:,p:p+1],r).clone()
def positions_for(sess,p):
    positions=[rr.ids.shape[1]-1 for rr in sess.rings];positions[SOURCE]=p
    return positions
def clean_bind(sess,text,span):
    r=sess.rings[SOURCE]
    for k in ("_prefix_ids","_prefix_h","_prefix_cache","rec_bank","suffix_bank","decode_cache","s"):
        if hasattr(r,k):delattr(r,k)
    pos=bind(r,text,span)["operand"]
    sess.sent[SOURCE]=message(r,pos)
    sess.history[SOURCE]=[]
    assert torch.count_nonzero(r.s)==0
    return pos
def stats(q):
    return dict(target=summary([v["target"] for v in q]),
        counterfactual=summary([v["counterfactual"] for v in q]),
        source_copy=summary([v["copy"] for v in q]),
        mean_rms=sum(v["rms"] for v in q)/len(q),
        mean_target_prob=sum(v["target"]["target_alias"] for v in q)/len(q))
@torch.no_grad()
def main(family,form,mode):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session("Return one digit.","round_robin",105)
    for k,r in enumerate(sess.rings):
        core,_=decoder(r);idx=len(core.layers)//4;r.layer=core.layers[idx];sess.layer_indices[k]=idx
        r.prefix=prompt(r,"A record is unavailable. Return its digit if known.")
    reset(sess,"tail_bf16");root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    r=sess.rings[SOURCE];core,_=decoder(r);layer=sess.layer_indices[SOURCE];alias=aliases(r)
    acquired={};common={};other_hash={};direct={};missing={};positive=[];oracle=[];base=[]
    # Each source is presented alone. No arithmetic answer enters the donor.
    for a in A:
        restore(sess,root)
        for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
        text,span=donor_text(a,family,form);p=clean_bind(sess,text,span)
        positions=positions_for(sess,p);d0=center(r,p,mode)
        direct[a]=r.h0[0,p].clone();prev=0
        for t in ORIGINS:
            advance(sess,t-prev,positions,SOURCE,mode,d0);prev=t
            assert sess.ticks==t and sess.calls==t//105 and sess.out=="" and sess.emissions==0 and torch.equal(sess.x,x0)
            acquired[a,t]=r.s[:,p:p+1].clone()
            hashes=[hash_tensor(rr.s) for k,rr in enumerate(sess.rings) if k!=SOURCE]
            if a==A[0]:
                common[t]=snapshot(sess);other_hash[t]=hashes
            else:assert hashes==other_hash[t],"donor leaked to another region"
            q,_=read(r,p)
            print("WITHDRAW_ACQUIRED",json.dumps(dict(family=family,form=form,mode=mode,a=a,ticks=t,
                source=score(r,q,alias,a),rms=float(acquired[a,t].square().mean().sqrt()/r.scale))),flush=True)
    for b in B:
        ids,pp=encode(r,*receiver_text(b,"sum"))
        p,h=inspect(r,ids,[layer]);missing[b]=p
        for a in A:
            actual,_=encode(r,*receiver_text(b,"sum",a));q,_=inspect(r,actual)
            oracle.append(score(r,q,alias,a+b));base.append(score(r,p,alias,a+b))
            positive.append(score(r,patched(r,core,ids,layer,pp["operand"],direct[a]),alias,a+b))
    print("WITHDRAW_CONTROL",json.dumps(dict(family=family,form=form,mode=mode,oracle=summary(oracle),
        missing=summary(base),full_native_transplant=summary(positive))),flush=True)
    assert summary(oracle)["raw_hits"]==len(oracle),"receiver failed direct-text oracle"
    reports=[];raw=[];ntr=0;new_ticks=0
    out=Path("input_withdrawal_results");out.mkdir(exist_ok=True)
    for origin in ORIGINS:
        rows={arm:{t:[] for t in DWELLS} for arm in ARMS};probs={};neutral_hash={}
        for b in B:
            for a in A:
                wrong=A[(A.index(a)+2)%len(A)]
                for arm in ARMS:
                    restore(sess,common[origin])
                    for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
                    # Every arm has precisely the same new input and clock.
                    # Old donor prompt, cached prefix, activations, centering
                    # residual, and state history are all discarded.
                    p=clean_bind(sess,*receiver_text(b,"sum"))
                    positions=positions_for(sess,p);d0=center(r,p,mode)
                    stamp=(hash_tensor(r.ids),hash_tensor(r.h0),hash_tensor(r.scale),
                           hash_tensor(d0) if d0 is not None else "")
                    if b in neutral_hash:assert stamp==neutral_hash[b]
                    else:neutral_hash[b]=stamp
                    s=acquired[a,origin]
                    if arm=="wrong":s=acquired[wrong,origin]
                    elif arm=="erased":s=torch.zeros_like(s)
                    elif arm=="random":
                        gen=torch.Generator().manual_seed(701+origin+13*a+31*b)
                        z=torch.randn(s.shape,generator=gen)
                        s=z*(s.square().mean(-1,keepdim=True).sqrt()/z.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12))
                    r.s[:,p:p+1]=s
                    sess.sent[SOURCE]=message(r,p)
                    actual=wrong if arm=="wrong" else a
                    prev=0;trace=[]
                    for t in DWELLS:
                        if t:advance(sess,t-prev,positions,SOURCE,mode,d0)
                        prev=t
                        assert sess.ticks==origin+t and sess.calls==(origin+t)//105 and torch.equal(sess.x,x0) and sess.out=="" and sess.emissions==0
                        q,err=read(r,p,validate=t in (0,DWELLS[-1]))
                        # Stronger state amplitude is an offline sensitivity
                        # control; it does not change recurrence or its readout.
                        strong=full_read(r,r.h0+r.s).float().softmax(-1).mean(0) if t==0 else None
                        row=dict(a=a,b=b,actual=actual,ticks=t,target=score(r,q,alias,a+b),
                            counterfactual=score(r,q,alias,actual+b),copy=score(r,q,alias,actual),
                            strong_target=score(r,strong,alias,a+b) if strong is not None else None,
                            strong_counterfactual=score(r,strong,alias,actual+b) if strong is not None else None,
                            rms=float(r.s[:,p].square().mean().sqrt()/r.scale),
                            state_sha=hash_tensor(r.s),pred_sha=hash_tensor(q),cache_tv=err)
                        rows[arm][t].append(row);trace.append(row);probs[arm,a,b,t]=q.clone()
                    raw.append(dict(origin=origin,arm=arm,a=a,b=b,trace=trace))
                    ntr+=1;new_ticks+=DWELLS[-1]
        for t in DWELLS:
            for b in B:
                z=[v for v in rows["erased"][t] if v["b"]==b]
                assert len({v["state_sha"] for v in z})==1 and len({v["pred_sha"] for v in z})==1,"original input leaked after erasure"
        for arm in ARMS:
            for t in DWELLS:
                q=rows[arm][t]
                z=dict(family=family,form=form,mode=mode,origin=origin,arm=arm,dwell=t,**stats(q),
                    mean_tv_from_erased=sum(tv(probs[arm,a,b,t],probs["erased",a,b,t]) for a in A for b in B)/len(q))
                if t==0:
                    z["strong_target"]=summary([v["strong_target"] for v in q])
                    z["strong_counterfactual"]=summary([v["strong_counterfactual"] for v in q])
                reports.append(z);print("WITHDRAW_CASE",json.dumps(z,allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(family=family,form=form,mode=mode,origins=ORIGINS,dwells=DWELLS,
            oracle=summary(oracle),missing=summary(base),native_positive=summary(positive),results=reports,rows=raw,
            limitations=["within Qwen2.5 only; no cross-model alignment or transmission",
            "source donor operand explicitly localized by text span, not autonomously discovered",
            "all other backbones scheduled but isolated; native clock and x fixed; no text emitted",
            "full original donor prefix and hidden state removed; only acquired local increment copied; shared native state from matched first-donor fork",
            "centering baseline recomputed on new input so it cannot carry original digit",
            "standard readout h0+0.05s; h0+s sensitivity only at withdrawal",
            "per-region norm-matched random control; counterfactual and erased controls",
            "one operand plus new downstream task, not acquisition of a new algorithm"]),indent=2,allow_nan=False))
    print("WITHDRAW_COMPLETE",json.dumps(dict(family=family,form=form,mode=mode,acquisition_trajectories=len(A),
        withdrawal_trajectories=ntr,native_ticks=len(A)*ORIGINS[-1]+new_ticks,layer_calls=(len(A)*ORIGINS[-1]+new_ticks)//105,
        emissions=0,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--family",type=int,choices=(0,1),required=True);p.add_argument("--form",type=int,choices=(0,1),required=True);p.add_argument("--mode",choices=("original","centered"),required=True);a=p.parse_args();main(a.family,a.form,a.mode)
