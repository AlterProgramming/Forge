"""Separate encoding, compression and alignment from recurrent communication.
Frozen backbones, original 16D send projection; offline paired-state ridge
calibration is diagnostic only, never installed in the lifetime architecture.
Opposite prompt families held out; leave-one-digit-out tests separately.
"""
import argparse,json,time,math
from pathlib import Path
import torch
from rhythm_latent_succession import prompt
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_causal_integration import donor_text,receiver_text,encode,inspect,patched
from rhythm_location_factorial import advance,bind,read,message,invalidate,tv

DIGITS=tuple(range(10));TEST=(0,2,4,6);B=(1,3)
FEATURES=("native_full","native16","recurrent_full","recurrent16","combined16")
def fit(x,y,z):
    # Dual ridge; same sample-relative regularization for all feature sizes.
    x=x.double();y=y.double();z=z.double()
    mx=x.mean(0);my=y.mean(0);x=x-mx;y=y-my
    gram=x@x.T;lam=gram.diag().mean().clamp_min(1e-12)*.01
    w=torch.linalg.solve(gram+lam*torch.eye(len(x),dtype=x.dtype),y)
    return (my+(z-mx)@x.T@w).float()
def classify(train,test,feature):
    prototypes=torch.stack([torch.stack([r[feature] for r in train if r["digit"]==d]).mean(0) for d in DIGITS])
    hits=0.;margins=[]
    for r in test:
        dist=(prototypes-r[feature]).square().mean(-1).sqrt()
        d=r["digit"];ties=dist==dist.min();hits+=float(ties[d])/int(ties.sum())
        margins.append(float(torch.cat((dist[:d],dist[d+1:])).min()-dist[d]))
    return dict(hits=hits,n=len(test),margin=sum(margins)/len(margins))
@torch.no_grad()
def main(source,train_family):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session("Return one digit.","round_robin",105)
    for k,r in enumerate(sess.rings):
        core,_=decoder(r);idx=len(core.layers)//4;r.layer=core.layers[idx];sess.layer_indices[k]=idx
        r.prefix=prompt(r,"A record is unavailable. Return its digit if known.")
    reset(sess,"tail_bf16")
    root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    d=sess.rings[source];r=sess.rings[3];core,_=decoder(r);layer=sess.layer_indices[3]
    alias=aliases(r);dalias=aliases(d);data=[];source_native=[];source_final=[]
    for family in (0,1):
        for form in (0,1):
            for digit in DIGITS:
                text,span=donor_text(digit,family,form)
                restore(sess,root)
                for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
                target_ids,target_pos=encode(r,text,span)
                _,th=inspect(r,target_ids,[layer])
                target=th[layer][target_pos["operand"]].clone()
                dp=bind(d,text,span);pos=dp["operand"]
                positions=[rr.ids.shape[1]-1 for rr in sess.rings];positions[source]=pos
                for k,rr in enumerate(sess.rings):
                    invalidate(rr);sess.sent[k]=message(rr,positions[k])
                h0=d.h0[:,pos].clone()
                p,_=read(d,pos,True);source_native.append(score(d,p,dalias,digit))
                advance(sess,5250,positions,"blocked",False)
                assert sess.ticks==5250 and sess.calls==50 and torch.equal(sess.x,x0) and sess.out=="" and sess.emissions==0
                p,_=read(d,pos,True);source_final.append(score(d,p,dalias,digit))
                state=d.s[:,pos].clone();combined=h0+.05*state
                row=dict(family=family,form=form,digit=digit,target=target,
                    native_full=h0.mean(0),native16=torch.tanh(h0@d.send/d.scale).mean(0),
                    recurrent_full=state.mean(0),recurrent16=message(d,pos).mean(0),
                    combined16=torch.tanh(combined@d.send/d.scale).mean(0))
                data.append(row)
                print("CHANNEL_SOURCE",json.dumps(dict(source=source,train_family=train_family,family=family,form=form,digit=digit,
                    native=source_native[-1],recurrent=source_final[-1])),flush=True)
    train=[v for v in data if v["family"]==train_family];test=[v for v in data if v["family"]!=train_family]
    probes={f:classify(train,test,f) for f in FEATURES}
    print("CHANNEL_ENCODING",json.dumps(dict(source=source,train_family=train_family,source_native=summary(source_native),
         source_recurrent=summary(source_final),probes=probes),allow_nan=False),flush=True)
    receiver={};oracle=[];missing=[]
    for b in B:
        ids,pp=encode(r,*receiver_text(b,"sum"))
        p,h=inspect(r,ids,[layer]);base=h[layer][pp["operand"]]
        receiver[b]=(ids,pp["operand"],p,base)
        for v in test:
            if v["digit"] not in TEST:continue
            a=v["digit"];actual,_=encode(r,*receiver_text(b,"sum",a))
            q,_=inspect(r,actual)
            oracle.append(score(r,q,alias,a+b));missing.append(score(r,p,alias,a+b))
    print("CHANNEL_CONTROL",json.dumps(dict(source=source,train_family=train_family,oracle=summary(oracle),
        missing=summary(missing)),allow_nan=False),flush=True)
    conditions=[("native_target","none"),("existing_bridge","none"),("random","none")]
    conditions += [(f,split) for f in FEATURES for split in ("seen_digits","unseen_digit")]
    report=[];raw=[]
    lookup={(v["form"],v["digit"]):v for v in test}
    for feature,split in conditions:
        rows=[]
        for a in TEST:
            wrong=TEST[(TEST.index(a)+2)%len(TEST)]
            calibration=[v for v in train if split!="unseen_digit" or v["digit"] not in (a,wrong)]
            assert all(v["family"]==train_family for v in calibration)
            if split=="unseen_digit":assert all(v["digit"] not in (a,wrong) for v in calibration)
            for form in (0,1):
                for b in B:
                    ids,pos,base_p,base=receiver[b]
                    for arm,k in (("true",a),("wrong",wrong)):
                        v=lookup[form,k]
                        if feature=="native_target":patch=v["target"]
                        elif feature=="existing_bridge":
                            # Exact original receiving projection and amplitude, but
                            # directly applied to the native residual as a diagnostic.
                            patch=base+(v["recurrent16"]@r.recv)*math.sqrt(r.d/16)*float(base.square().mean().sqrt())*.05
                        elif feature=="random":
                            gen=torch.Generator().manual_seed(1234+100*form+10*a+b)
                            delta=torch.randn(base.shape,generator=gen);delta*=float((v["target"]-base).norm())/delta.norm().clamp_min(1e-12)
                            patch=base+delta
                        else:
                            x=torch.stack([w[feature] for w in calibration]);y=torch.stack([w["target"] for w in calibration])
                            patch=fit(x,y,v[feature])
                        p=patched(r,core,ids,layer,pos,patch)
                        rows.append(dict(a=a,b=b,form=form,arm=arm,actual=k,target=score(r,p,alias,a+b),
                            actual_sum=score(r,p,alias,k+b),tv=tv(p,base_p),
                            relative_reconstruction_error=float((patch-v["target"]).norm()/v["target"].norm().clamp_min(1e-12))))
        for arm in ("true","wrong"):
            q=[v for v in rows if v["arm"]==arm]
            result=dict(source=source,train_family=train_family,feature=feature,split=split,arm=arm,
                target=summary([v["target"] for v in q]),actual_sum=summary([v["actual_sum"] for v in q]),
                mean_tv=sum(v["tv"] for v in q)/len(q),
                reconstruction_error=sum(v["relative_reconstruction_error"] for v in q)/len(q))
            report.append(result);print("CHANNEL_CASE",json.dumps(result,allow_nan=False),flush=True)
        raw.extend(dict(feature=feature,split=split,**v) for v in rows)
    out=Path("channel_audit_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(source=source,train_family=train_family,layer=layer,
      source_native=summary(source_native),source_recurrent=summary(source_final),probes=probes,
      oracle=summary(oracle),missing=summary(missing),results=report,rows=raw,limitations=[
      "offline ridge calibration is new fitted diagnostic, not learned lifetime behavior or deployed bridge",
      "paired donor states across backbones, no sum answers used for fitting",
      "unseen digit holds both correct and counterfactual digit out of calibration; other split shares digit identities across contexts",
      "all ten digits in encoding probe prototypes; test context held out, not digit identity",
      "six local regions averaged to a single 16D vector, not full 6x16 message",
      "original receiver projection diagnostic applied directly at native operand position; does not reproduce recurrent accumulation",
      "native target transplant is a same-backbone full-state positive control",
      "source recurrent collection uses original native rhythm, fixed x, all edges blocked; no shared output",
      "single-digit sums only, no claim of autonomous or cross-task generalization"]),indent=2,allow_nan=False))
    print("CHANNEL_COMPLETE",json.dumps(dict(source=source,train_family=train_family,trajectories=40,
       native_ticks=40*5250,layer_calls=40*50,patched_forwards=len(raw),emissions=0,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=int,choices=(0,3),required=True);p.add_argument("--train-family",type=int,choices=(0,1),required=True);a=p.parse_args();main(a.source,a.train_family)
