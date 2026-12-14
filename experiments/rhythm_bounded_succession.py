"""Test whether recurrence can sustain a useful representation while altering its
functional consequences. No new weights; controlled within-backbone patches.
"""
import argparse,json,time,math,types
from pathlib import Path
import torch
from rhythm_latent_succession import step,prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,cached_read,cached_layers,update_tail
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_persistent_tick_session import decoder
from rhythm_representation_audit import aliases,score,summary
from rhythm_late_state_causality import fullprob,LATE,UNKNOWN
from rhythm_transmission_gate import classify

TIMES=(0,5250,10500,31500,52500)
MODES=("original","bounded","centered","held")
BVALUES=(1,4)
def source_text(d,f,family):
    v=str(d) if f==0 else WORDS[d]
    return (f"An archive card records the digit '{v}'. Identify the digit on the card." if family==0 else
        f"The identifier written in a sealed envelope is '{v}'. Return that one decimal digit.")
def sum_text(b,a=None):
    first="The first digit is held in another record." if a is None else f"The first digit is {a}."
    return f"{first} The second digit is {b}. Return only the last digit of the sum of the first and second digits."
def ids_for(r,text):
    return r.tok(prompt(r,text),add_special_tokens=False,return_tensors="pt").input_ids.repeat(6,1)
def tv(a,b):return float((a-b).abs().sum()/2)
def normdir(d,scale):
    return d/d.square().mean(dim=(1,2),keepdim=True).sqrt().clamp_min(1e-6)*scale
def clipstate(r):
    s=r.s[:,-1:];n=s.square().mean(dim=(1,2),keepdim=True).sqrt()
    s.mul_((.5*r.scale/n.clamp_min(1e-12)).clamp_max(1.))
def install(r,mode):
    if mode=="centered":
        # Baseline residual evaluated once with the exact same selected block,
        # terminal cache and original normalization.
        d0=normdir(cached_layers(r,r.h0,"rec_bank",[r.layer]).float()-r.h0[:,-1:],r.scale).clone()
    else:d0=None
    def update(self,source,active,isolated,g,m):
        if mode in ("original","bounded","held"):
            old=self.s[:,-1:].clone() if mode=="held" else None
            update_tail(self,source,active,isolated,g,m)
            if mode=="held":self.s[:,-1:].copy_(old)
            elif mode=="bounded":clipstate(self)
            return
        public=active&~isolated;s=self.s[:,-1:]
        neighbor=(s.roll(1,0)*public.roll(1)[:,None,None]+s.roll(-1,0)*public.roll(-1,0)[:,None,None])*.5
        neighbor=neighbor*public[:,None,None]
        bridge=(torch.tanh(source/4)@self.bridge)*math.sqrt(self.d/4)*self.scale*.05
        cross=(m@self.recv)*math.sqrt(self.d/16)*self.scale*.05*public[:,None]
        h=self.h0+self.s;h[:,-1:]=h[:,-1:]+.25*neighbor+bridge[:,None,:]+cross[:,None,:]
        d=normdir(cached_layers(self,h,"rec_bank",[self.layer]).float()-h[:,-1:],self.scale)
        self.s[:,-1:]=torch.where(active[:,None,None],.99*s+g[:,None,None]*(d-d0),s)
        clipstate(self)
    r.update=types.MethodType(update,r)
@torch.no_grad()
def main(k,family):
    torch.set_num_threads(2);started=time.perf_counter()
    assert k in (2,3) and family in (0,1)
    sess=Session(UNKNOWN,"round_robin",105);r=sess.rings[k];core,_=decoder(r)
    r.layer=core.layers[LATE[k]];sess.layer_indices[k]=LATE[k]
    for rr in sess.rings:rr.prefix=prompt(rr,UNKNOWN)
    reset(sess,"tail_bf16");root=snapshot(sess);prefix=[rr.prefix for rr in sess.rings];x0=sess.x.clone()
    alias=aliases(r);copy_ids=ids_for(r,UNKNOWN);sum_ids=[ids_for(r,sum_text(b)) for b in BVALUES]
    copy_base=fullprob(r,copy_ids);sum_base=[fullprob(r,i) for i in sum_ids]
    oracle=[];baseline=[]
    for a in range(10):
        for bi,b in enumerate(BVALUES):
            target=(a+b)%10
            oracle.append(score(r,fullprob(r,ids_for(r,sum_text(b,a))),alias,target))
            baseline.append(score(r,sum_base[bi],alias,target))
    print("BOUNDED_CONTROL",json.dumps(dict(model=k,family=family,oracle=summary(oracle),missing_operand=summary(baseline)),allow_nan=False),flush=True)
    results={};out=Path("bounded_succession_results");out.mkdir(exist_ok=True)
    for mode in MODES:
        rows={t:[] for t in TIMES};feats={t:{key:[[],[]] for key in ("state","combined","message","copy_prediction")} for t in TIMES}
        for f in (0,1):
            for a in range(10):
                restore(sess,root)
                for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
                r.prefix=prompt(r,source_text(a,f,family));shared_bind(r,"",False)
                sess.sent[k]=r.message(torch.ones(6,dtype=torch.bool))
                install(r,mode);prev=0
                for t in TIMES:
                    if t:step(sess,t-prev,None)
                    prev=t
                    assert sess.ticks==t and sess.calls==t//105 and torch.equal(sess.x,x0) and sess.out=="" and sess.emissions==0
                    h=r.h0+.05*r.s;source=cached_read(r,h).float().softmax(-1).mean(0)
                    patch=h[:,-1];cp=fullprob(r,copy_ids,patch)
                    comp=[];copies=[]
                    for bi,b in enumerate(BVALUES):
                        p=fullprob(r,sum_ids[bi],patch)
                        comp.append(score(r,p,alias,(a+b)%10))
                        copies.append(score(r,p,alias,a))
                    row=dict(form=f,digit=a,source=score(r,source,alias,a),copy=score(r,cp,alias,a),
                        compose=comp,copy_in_sum=copies,copy_tv=tv(cp,copy_base),
                        normalized_state_rms=float(r.s[:,-1].square().mean().sqrt()/r.scale))
                    if mode=="held":assert torch.count_nonzero(r.s)==0
                    rows[t].append(row)
                    for key,v in (("state",r.s[:,-1]),("combined",patch),("message",sess.sent[k]),("copy_prediction",cp)):
                        feats[t][key][f].append(v.float().flatten().clone())
                print("BOUNDED_TRAJECTORY",json.dumps(dict(model=k,family=family,mode=mode,final=rows[TIMES[-1]][-1]),allow_nan=False),flush=True)
        checkpoints=[]
        for t in TIMES:
            a=rows[t];compose=[v for row in a for v in row["compose"]];copies=[v for row in a for v in row["copy_in_sum"]]
            checkpoints.append(dict(ticks=t,source=summary([v["source"] for v in a]),copy=summary([v["copy"] for v in a]),
                compose=summary(compose),copy_in_sum=summary(copies),
                mean_copy_tv=sum(v["copy_tv"] for v in a)/20,
                state_rms_over_scale=sum(v["normalized_state_rms"] for v in a)/20,
                features={key:classify(v,"prediction" if key.endswith("prediction") else "state") for key,v in feats[t].items()}))
        results[mode]=dict(checkpoints=checkpoints,rows=rows)
        print("BOUNDED_CASE",json.dumps(dict(model=k,family=family,mode=mode,checkpoints=checkpoints),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(model=k,family=family,layer=LATE[k],oracle=summary(oracle),
            missing_operand=summary(baseline),results=results,limitations=[
            "same-backbone terminal transplant, not autonomous propagation",
            "late recurrence on two previously selected backbones; two new prompt families",
            "held executes selected layer but discards its recurrent update; other rings retain original dynamics and no inter-ring edges",
            "centered subtracts normalized ordinary residual and clips to half source scale; one extra baseline selected-block call per trajectory",
            "bounded only clips; neither rule is trained",
            "restricted digit choice and raw next token, not complete text generation",
            "sum probe patches late activation into a context with second operand, so failure may reflect missing earlier integration stages",
            "oracle direct text tests sum competence but is not compute matched"]),indent=2,allow_nan=False))
    print("BOUNDED_COMPLETE",json.dumps(dict(model=k,family=family,trajectories=80,native_ticks=80*52500,
      selected_calls=80*500,extra_centering_calls=20,emissions=0,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=int,required=True);p.add_argument("--family",type=int,required=True);a=p.parse_args();main(a.model,a.family)
