"""Temporal representation/participation audit at early operand position.
Frozen weights, original native clock and six regional groups. Compare
original, bounded, centered and held recurrent updates; no online alignment.
"""
import argparse,json,time,math
from pathlib import Path
import torch
import rhythm_persistent_tick_session as ps
from rhythm_multirate_ticks import events
from rhythm_latent_succession import prompt
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_causal_integration import donor_text,receiver_text,encode,inspect,patched
from rhythm_location_factorial import bind,read,message,invalidate,changed_layers,update
from rhythm_channel_audit import fit,classify,DIGITS,TEST,B

TIMES=(0,630,1260,2625,5250,10500)
PATCH_TIMES=(0,1260,5250,10500)
MODES=("original","bounded","centered","held")
FEATURES=("native_full","native16","state_full","state16","state96","combined_full","combined16","combined96","active_full")
PATCH_FEATURES=("state_full","state16","state96","combined_full","combined16","combined96")
def normalized(d,r):
    return d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*r.scale
def clip(r,p):
    s=r.s[:,p:p+1];n=s.square().mean(dim=(1,2),keepdim=True).sqrt()
    s.mul_((.5*r.scale/n.clamp_min(1e-12)).clamp_max(1.))
def advance(sess,n,positions,source,mode,d0):
    for _ in range(n//105):
        (states,active,isolated,route,delays),new=events(sess.x,sess.st,105)
        t=104;k=sess.calls%6;r=sess.rings[k];p=positions[k]
        g=ps.weights["gates"][(int(sess.st["clock"])+t)%105].reshape(6).float()
        m=torch.zeros_like(sess.sent[k])
        if k!=source or mode in ("original","bounded","held"):
            old=r.s[:,p:p+1].clone() if k==source and mode=="held" else None
            update(r,p,states[t],active[t],isolated[t],g,m)
            if old is not None:r.s[:,p:p+1].copy_(old)
            if k==source and mode=="bounded":clip(r,p)
        else:
            public=active[t]&~isolated[t];s=r.s[:,p:p+1]
            neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
            neighbor=neighbor*public[:,None,None]
            bridge=(torch.tanh(states[t]/4)@r.bridge)*math.sqrt(r.d/4)*r.scale*.05
            h=r.h0+r.s
            h[:,p:p+1]=h[:,p:p+1]+.25*neighbor+bridge[:,None,:]
            v=changed_layers(r,h,"rec_bank",[r.layer],p)
            d=normalized(v[:,:1].float()-h[:,p:p+1],r)
            r.s[:,p:p+1]=torch.where(active[t][:,None,None],.99*s+g[:,None,None]*(d-d0),s)
            clip(r,p)
        sess.calls+=1;sess.selected[k]+=1;sess.last[k]=sess.ticks+t
        sess.sent[k]=message(r,p);sess.st=new
def feat(r,p):
    h=r.h0[:,p].float();s=r.s[:,p].float();c=h+.05*s;u=torch.tanh(s@r.send/r.scale);v=torch.tanh(c@r.send/r.scale)
    return dict(native_full=h.mean(0).clone(),native16=torch.tanh(h@r.send/r.scale).mean(0).clone(),
        state_full=s.mean(0).clone(),state16=u.mean(0).clone(),state96=u.flatten().clone(),
        combined_full=c.mean(0).clone(),combined16=v.mean(0).clone(),combined96=v.flatten().clone(),active_full=(h+s).mean(0).clone())
def stats(rows):
    return dict(n=len(rows),state_rms=sum(v["rms"] for v in rows)/len(rows),
      native_readout=summary([v["native"] for v in rows]),
      saturated_fraction=sum(v["saturated"] for v in rows)/len(rows),
      cosine_to_native=sum(v["cos"] for v in rows)/len(rows))
@torch.no_grad()
def main(source,mode):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session("Return one digit.","round_robin",105)
    for k,r in enumerate(sess.rings):
        core,_=decoder(r);idx=len(core.layers)//4;r.layer=core.layers[idx];sess.layer_indices[k]=idx
        r.prefix=prompt(r,"A record is unavailable. Return its digit if known.")
    reset(sess,"tail_bf16");root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    d=sess.rings[source];r=sess.rings[3];core,_=decoder(r);layer=sess.layer_indices[3]
    alias=aliases(r);dalias=aliases(d);data={t:[] for t in TIMES}
    for family in (0,1):
        for form in (0,1):
            for digit in DIGITS:
                text,span=donor_text(digit,family,form)
                restore(sess,root)
                for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
                target_ids,target_pos=encode(r,text,span)
                _,th=inspect(r,target_ids,[layer]);target=th[layer][target_pos["operand"]].clone()
                dp=bind(d,text,span);pos=dp["operand"];positions=[rr.ids.shape[1]-1 for rr in sess.rings];positions[source]=pos
                for k,rr in enumerate(sess.rings):
                    invalidate(rr);sess.sent[k]=message(rr,positions[k])
                d0=None
                if mode=="centered":
                    d0=normalized(changed_layers(d,d.h0,"rec_bank",[d.layer],pos)[:,:1].float()-d.h0[:,pos:pos+1],d).clone()
                prev=0
                for t in TIMES:
                    if t:advance(sess,t-prev,positions,source,mode,d0)
                    prev=t
                    assert sess.ticks==t and sess.calls==t//105 and torch.equal(sess.x,x0) and sess.out=="" and sess.emissions==0
                    p,err=read(d,pos,True if t in (0,TIMES[-1]) else False)
                    if mode=="held":assert torch.count_nonzero(d.s)==0
                    f=feat(d,pos)
                    data[t].append(dict(family=family,form=form,digit=digit,target=target,**f,
                        native=score(d,p,dalias,digit),rms=float(d.s[:,pos].square().mean().sqrt()/d.scale),
                        saturated=float((message(d,pos).abs()>.98).float().mean()),
                        cos=float(torch.nn.functional.cosine_similarity(f["native_full"],f["combined_full"],dim=0))))
                print("TEMPORAL_TRAJECTORY",json.dumps(dict(source=source,mode=mode,family=family,form=form,digit=digit,
                    final=data[TIMES[-1]][-1]["native"]),allow_nan=False),flush=True)
    encoding=[]
    for t in TIMES:
        for fold in (0,1):
            tr=[v for v in data[t] if v["family"]==fold];te=[v for v in data[t] if v["family"]!=fold]
            z=dict(source=source,mode=mode,ticks=t,fold=fold,**stats(te),probes={f:classify(tr,te,f) for f in FEATURES})
            encoding.append(z);print("TEMPORAL_ENCODING",json.dumps(z,allow_nan=False),flush=True)
    receiver={};oracle=[];missing=[]
    for b in B:
        ids,pp=encode(r,*receiver_text(b,"sum"));p,h=inspect(r,ids,[layer]);receiver[b]=(ids,pp["operand"],p,h[layer][pp["operand"]])
        for a in TEST:
            actual,_=encode(r,*receiver_text(b,"sum",a));q,_=inspect(r,actual)
            oracle.append(score(r,q,alias,a+b));missing.append(score(r,p,alias,a+b))
    print("TEMPORAL_CONTROL",json.dumps(dict(source=source,mode=mode,oracle=summary(oracle),missing=summary(missing))),flush=True)
    results=[];raw=[]
    for t in PATCH_TIMES:
        for fold in (0,1):
            tr=[v for v in data[t] if v["family"]==fold];tr0=[v for v in data[0] if v["family"]==fold]
            lookup={(v["form"],v["digit"]):v for v in data[t] if v["family"]!=fold}
            # Fixed zero-tick alignment asks whether the original geometry still
            # works. Time-matched refits ask whether usable information was
            # transformed into a different geometry instead of lost.
            conditions=[(f,"refit") for f in PATCH_FEATURES]+[(f,"fixed") for f in ("combined_full","combined16")]+[("native_target","control")]
            for feature,policy in conditions:
                for split in ("seen","unseen"):
                    if feature=="native_target" and (split=="unseen" or t!=0):continue
                    rows=[]
                    for a in TEST:
                        wrong=TEST[(TEST.index(a)+2)%len(TEST)]
                        train=tr0 if policy=="fixed" else tr
                        train=[v for v in train if split=="seen" or v["digit"] not in (a,wrong)]
                        if policy!="control":
                            x=torch.stack([v[feature] for v in train]);y=torch.stack([v["target"] for v in train])
                        for form in (0,1):
                            # Alternate the second operand, matched across
                            # checkpoints and interventions, to bound cost.
                            b=B[form];ids,pos,base_p,base=receiver[b]
                            for arm,k in (("true",a),("wrong",wrong)):
                                v=lookup[form,k]
                                patch=v["target"] if policy=="control" else fit(x,y,v[feature])
                                p=patched(r,core,ids,layer,pos,patch)
                                rows.append(dict(a=a,b=b,form=form,arm=arm,actual=k,target=score(r,p,alias,a+b),actual_sum=score(r,p,alias,k+b),
                                    recon=float((patch-v["target"]).norm()/v["target"].norm().clamp_min(1e-12))))
                    for arm in ("true","wrong"):
                        rr=[v for v in rows if v["arm"]==arm]
                        z=dict(source=source,mode=mode,ticks=t,fold=fold,feature=feature,policy=policy,split=split,arm=arm,
                            target=summary([v["target"] for v in rr]),actual_sum=summary([v["actual_sum"] for v in rr]),
                            error=sum(v["recon"] for v in rr)/len(rr))
                        results.append(z);print("TEMPORAL_CASE",json.dumps(z,allow_nan=False),flush=True)
                    raw.extend(dict(ticks=t,fold=fold,feature=feature,policy=policy,split=split,**v) for v in rows)
    out=Path("temporal_channel_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(source=source,mode=mode,encoding=encoding,results=results,rows=raw,
       oracle=summary(oracle),missing=summary(missing),limitations=[
        "blocked edges; only donor update variant differs, native scheduling unchanged",
        "centered residual subtracts zero-state normalized response and caps magnitude at half source scale",
        "held executes original layer but discards donor update",
        "state96 and combined96 concatenate six original 16D messages for offline diagnostic, not new online bandwidth",
        "fixed alignment fitted at tick zero; refit trained on opposite context at each checkpoint; both exclude tested digits in unseen split",
        "state probes test cross-context recoverability, not information-theoretic absence",
        "one second operand per form reduces intervention count; no training on arithmetic answers",
        "full causal transplant offline, not autonomous communication; one designated operand position"]),indent=2,allow_nan=False))
    print("TEMPORAL_COMPLETE",json.dumps(dict(source=source,mode=mode,trajectories=40,native_ticks=40*10500,
        layer_calls=40*100,extra_centering_calls=40 if mode=="centered" else 0,patched_forwards=len(raw),emissions=0,
        seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=int,choices=(0,3),required=True);p.add_argument("--mode",choices=MODES,required=True);a=p.parse_args();main(a.source,a.mode)
