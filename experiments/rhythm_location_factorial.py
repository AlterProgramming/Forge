"""Matched depth x position experiment using existing 16D cross-backbone messages.
One mutable position per local region; causal prefix caching excludes that position.
No new weights, adapters, model count, or target-guided communication.
"""
import argparse,json,time,math,hashlib
from pathlib import Path
import torch
from transformers import DynamicCache
import rhythm_persistent_tick_session as ps
from rhythm_multirate_ticks import events
from rhythm_latent_succession import prompt
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,block,crop,full_read
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_causal_integration import donor_text,receiver_text,encode

D,R=0,3
A=(0,2,4,6);B=(1,3)
TIMES=(0,2625,5250,10500)
ARMS=("connected","wrong","blocked")
def sha(t):return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()
def tv(a,b):return float((a-b).abs().sum()/2)
def message(r,p):
    return torch.tanh((r.s[:,p]@r.send)/r.scale)
def invalidate(r):
    for k in ("rec_bank","suffix_bank"):
        if hasattr(r,k):delattr(r,k)
def changed_layers(r,h,bank,layers,p):
    # Cache only the causal prefix strictly before the mutable position.
    # All positions p..end are recomputed at every invocation, every layer.
    if not hasattr(r,bank):setattr(r,bank,(DynamicCache(),0))
    cache,n=getattr(r,bank)
    assert 0<=n<=p<h.shape[1]
    if n<p:
        v=h[:,n:p]
        for b in layers:v=block(r,b,v,n,cache)
        n=p
        setattr(r,bank,(cache,n))
    v=h[:,p:]
    for b in layers:v=block(r,b,v,p,cache)
    crop(cache,p)
    assert all(l.get_seq_length()<=p for l in cache.layers)
    return v
def update(r,p,source,active,isolated,g,m):
    public=active&~isolated;s=r.s[:,p:p+1]
    neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1)[:,None,None])*.5
    neighbor=neighbor*public[:,None,None]
    bridge=(torch.tanh(source/4)@r.bridge)*math.sqrt(r.d/4)*r.scale*.05
    cross=(m@r.recv)*math.sqrt(r.d/16)*r.scale*.05*public[:,None]
    h=r.h0+r.s
    h[:,p:p+1]=h[:,p:p+1]+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
    v=changed_layers(r,h,"rec_bank",[r.layer],p)
    d=v[:,:1].float()-h[:,p:p+1]
    d=d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*r.scale
    r.s[:,p:p+1]=torch.where(active[:,None,None],.99*s+g[:,None,None]*d,s)
    return h.shape[1]-p
def read(r,p,validate=False):
    h=r.h0+.05*r.s
    v=changed_layers(r,h,"suffix_bank",list(r._core.layers[r._idx:]),p)
    z=r.head(r.norm(v))[:,-1,:].float()
    prob=z.softmax(-1).mean(0)
    err=None
    if validate:
        ref=full_read(r,h).softmax(-1).mean(0)
        err=tv(prob,ref)
        assert err<.12,("cached recomputation differs materially from full read",r.name,p,err)
    return prob,err
def advance(sess,n,positions,arm,connected):
    work=0;edges=0
    assert n%105==0
    for _ in range(n//105):
        (states,active,isolated,route,delays),new=events(sess.x,sess.st,105)
        t=104;k=sess.calls%6;public=active[t]&~isolated[t]
        incoming=torch.zeros_like(sess.sent[k])
        if connected and k==R and arm!="blocked":
            incoming=sess.sent[D]*public[:,None]/3.
            sess.edges[k,D]+=1;edges+=1
        g=ps.weights["gates"][(int(sess.st["clock"])+t)%105].reshape(6).float()
        work+=update(sess.rings[k],positions[k],states[t],active[t],isolated[t],g,incoming)
        sess.calls+=1;sess.selected[k]+=1;sess.last[k]=sess.ticks+t
        sess.sent[k]=message(sess.rings[k],positions[k])
        sess.st=new
    return work,edges
def bind(r,text,span):
    ids,pos=encode(r,text,span);r.prefix=prompt(r,text)
    shared_bind(r,"",False);invalidate(r)
    assert torch.equal(r.ids[:1],ids)
    return pos
@torch.no_grad()
def main(depth,site,form):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session("Return one digit.","round_robin",105)
    for k,r in enumerate(sess.rings):
        core,_=decoder(r);idx=depth*len(core.layers)//4
        r.layer=core.layers[idx];sess.layer_indices[k]=idx
        r.prefix=prompt(r,"A record is unavailable. Return its digit if known.")
    reset(sess,"tail_bf16")
    root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    alias=aliases(sess.rings[R]);dalias=aliases(sess.rings[D])
    oracle=[]
    for a in A:
        for b in B:
            r=sess.rings[R];ids,_=encode(r,*receiver_text(b,"sum",a))
            p=r.model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float().softmax(-1)
            oracle.append(score(r,p,alias,a+b))
    print("LOCATION_CONTROL",json.dumps(dict(depth=depth,site=site,form=form,oracle=summary(oracle),
        layers=sess.layer_indices),allow_nan=False),flush=True)
    rows={arm:{t:[] for t in TIMES} for arm in ARMS}
    probs={arm:{} for arm in ARMS}
    records=[];work=0;edge_count=0;validation=[]
    for arm in ARMS:
        for a in A:
            actual=A[(A.index(a)+2)%len(A)] if arm=="wrong" else a
            for b in B:
                restore(sess,root)
                for r,pr in zip(sess.rings,prefix):r.prefix=pr
                d=sess.rings[D];r=sess.rings[R]
                dp=bind(d,*donor_text(actual,1,form))
                rp=bind(r,*receiver_text(b,"sum"))
                positions=[rr.ids.shape[1]-1 for rr in sess.rings]
                if site=="operand":positions[D]=dp["operand"];positions[R]=rp["operand"]
                for k,rr in enumerate(sess.rings):
                    invalidate(rr)
                    sess.sent[k]=message(rr,positions[k])
                assert torch.equal(sess.x,x0)
                prev=0;trace=[];pseq=[]
                for t in TIMES:
                    if t:
                        w,e=advance(sess,t-prev,positions,arm,connected=t<=5250)
                        work+=w;edge_count+=e
                    prev=t
                    assert sess.ticks==t and sess.calls==t//105 and sess.out=="" and sess.emissions==0 and torch.equal(sess.x,x0)
                    for k,rr in enumerate(sess.rings):
                        pos=positions[k]
                        assert torch.count_nonzero(rr.s[:,:pos])==0 and torch.count_nonzero(rr.s[:,pos+1:])==0
                    p,err=read(r,positions[R],validate=t in (0,TIMES[-1]))
                    q,_=read(d,positions[D])
                    if err is not None:validation.append(err)
                    row=dict(a=a,b=b,actual=actual,ticks=t,target=score(r,p,alias,a+b),
                        actual_sum=score(r,p,alias,actual+b),donor_copy=score(r,p,alias,actual),
                        source=score(d,q,dalias,actual),
                        state_sha=sha(r.s),pred_sha=sha(p),message_rms=float(sess.sent[D].square().mean().sqrt()),
                        source_position=positions[D],receiver_position=positions[R],cache_tv=err)
                    rows[arm][t].append(row);trace.append(row);pseq.append(p.clone())
                probs[arm][a,b]=pseq;records.append(dict(arm=arm,a=a,b=b,trace=trace))
                print("LOCATION_TRAJECTORY",json.dumps(dict(depth=depth,site=site,form=form,arm=arm,final=trace[-1]),allow_nan=False),flush=True)
    for t in TIMES:
        for b in B:
            control=[v for v in rows["blocked"][t] if v["b"]==b]
            assert len({v["state_sha"] for v in control})==1
            assert len({v["pred_sha"] for v in control})==1
    report={}
    for arm in ARMS:
        checkpoints=[]
        for i,t in enumerate(TIMES):
            q=rows[arm][t]
            checkpoints.append(dict(ticks=t,target=summary([v["target"] for v in q]),
                actual_sum=summary([v["actual_sum"] for v in q]),donor_copy=summary([v["donor_copy"] for v in q]),
                source=summary([v["source"] for v in q]),message_rms=sum(v["message_rms"] for v in q)/len(q),
                mean_tv_from_blocked=sum(tv(probs[arm][a,b][i],probs["blocked"][a,b][i]) for a in A for b in B)/len(q)))
        report[arm]=checkpoints
        print("LOCATION_CASE",json.dumps(dict(depth=depth,site=site,form=form,arm=arm,checkpoints=checkpoints),allow_nan=False),flush=True)
    out=Path("location_factorial_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(depth=depth,site=site,form=form,oracle=summary(oracle),
        layers=sess.layer_indices,report=report,records=records,cache_check_max_tv=max(validation),
        recurrent_suffix_token_positions=work,delivered_edge_calls=edge_count,limitations=[
        "Qwen3 to Qwen2.5 fixed edge; all six backbones remain loaded and scheduled; no other edges",
        "one designated operand position on donor and receiver, selected by experimental text spans rather than learned routing",
        "same original random 16D recurrent-increment projections; no pretrained hidden-state transmission or alignment training",
        "early-position cache recomputes full affected suffix, not equal wall cost",
        "cache check threshold .12 TV is a numerical gate, not exact equality",
        "wrong donor changes source text only; blocked control exact receiver hashes",
        "eight sums per form, repeated across arms; no shared text emitted; native input fixed"]),indent=2,allow_nan=False))
    print("LOCATION_COMPLETE",json.dumps(dict(depth=depth,site=site,form=form,trajectories=24,native_ticks=24*10500,
        layer_calls=24*100,emissions=0,recurrent_suffix_token_positions=work,delivered_edge_calls=edge_count,
        cache_check_max_tv=max(validation),seconds=time.perf_counter()-started),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--depth",type=int,choices=(1,3),required=True);p.add_argument("--site",choices=("terminal","operand"),required=True);p.add_argument("--form",type=int,choices=(0,1),required=True);a=p.parse_args();main(a.depth,a.site,a.form)
