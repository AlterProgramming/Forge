"""Audit which native and recurrent quantities preserve a digit across surfaces.
All six backbones audited independently; no training or communication changes.
Validate ordinary forward/generation and restricted digit probes separately.
"""
import argparse,json,time,re
from pathlib import Path
import torch
from rhythm_latent_succession import step,prompt
from rhythm_latent_abstraction import WORDS
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind,cached_read
from rhythm_expression_causal_forks import snapshot,restore

DIGITS=range(10)
TIMES=(0,2625,5250,10500)
UNKNOWN="A private record is unavailable. Return its digit if known."
def operand(d,f):
    v=str(d) if f%2==0 else WORDS[d]
    return f"The private record contains the digit {v}. What is the digit in that record?" if f<2 else f"A sealed entry reads '{v}'. Which single decimal digit does the entry denote?"
def aliases(r):
    result=[]
    for d in DIGITS:
        ids=set()
        for pre in (""," ","\n","\t","  "):
            for post in (""," ","\n"):
                a=r.tok.encode(pre+str(d)+post,add_special_tokens=False)
                if len(a)==1 and r.tok.decode(a,clean_up_tokenization_spaces=False).strip()==str(d):ids.add(a[0])
        ids.add(int(r.digit_ids[d]))
        result.append(sorted(ids))
    assert len(set(i for a in result for i in a))==sum(map(len,result))
    return result
def score(r,p,alias,d):
    dp=p[r.digit_ids];ap=torch.stack([p[a].sum() for a in alias])
    raw=r.tok.decode([int(p.argmax())],clean_up_tokenization_spaces=False)
    return dict(digit_top=int(dp.argmax()),alias_top=int(ap.argmax()),raw=raw,
                digit_correct=int(dp.argmax())==d,alias_correct=int(ap.argmax())==d,
                raw_correct=raw.strip()==str(d),alias_mass=float(ap.sum()),target_alias=float(ap[d]))
def summary(rows):
    return dict(n=len(rows),digit_hits=sum(x["digit_correct"] for x in rows),
        alias_hits=sum(x["alias_correct"] for x in rows),raw_hits=sum(x["raw_correct"] for x in rows),
        mean_alias_mass=sum(x["alias_mass"] for x in rows)/len(rows),
        mean_target_alias=sum(x["target_alias"] for x in rows)/len(rows))
def evaluate(feat,kind):
    # Train on both opposite numeral/word forms; test on a held-out surface.
    hits=0;mh=[];per=[]
    for f in range(4):
        train=torch.stack([torch.stack(feat[g]) for g in range(4) if g%2!=f%2]).mean(0)
        test=torch.stack(feat[f])
        if kind=="prediction":dist=(test[:,None]-train[None,:]).abs().sum(-1)/2
        else:dist=(test[:,None]-train[None,:]).square().mean(-1).sqrt()
        hh=0
        for d in DIGITS:
            v=dist[d];ties=v==v.min();hh+=float(ties[d])/int(ties.sum())
            mh.append(float(torch.cat((v[:d],v[d+1:])).min()-v[d]))
        per.append(hh);hits+=hh
    return dict(hits=hits,total=40,per_form=per,mean_margin=sum(mh)/40)
def push(store,key,f,v):
    if key not in store:store[key]=[[],[],[],[]]
    store[key][f].append(v.detach().float().flatten().clone())
@torch.no_grad()
def main(model_index):
    torch.set_num_threads(2);started=time.perf_counter()
    sess=Session(UNKNOWN,"round_robin",105)
    for r in sess.rings:r.prefix=prompt(r,UNKNOWN)
    reset(sess,"tail_bf16")
    root=snapshot(sess);prefix=[r.prefix for r in sess.rings];x0=sess.x.clone()
    r=sess.rings[model_index];alias=aliases(r)
    layer_features={};features={t:{} for t in TIMES};scores={t:[] for t in TIMES}
    native=[];errors=[];generation=[];raw_rows=[]
    for f in range(4):
        for d in DIGITS:
            restore(sess,root)
            for rr,pr in zip(sess.rings,prefix):rr.prefix=pr
            r.prefix=prompt(r,operand(d,f));shared_bind(r,"",False)
            sess.sent[model_index]=r.message(torch.ones(6,dtype=torch.bool))
            ids=r.ids[:1]
            full=r.model(input_ids=ids,use_cache=False,output_hidden_states=True,logits_to_keep=1)
            p=full.logits[0,-1].float().softmax(-1);native.append(score(r,p,alias,d))
            for l,h in enumerate(full.hidden_states):push(layer_features,str(l),f,h[0,-1])
            del full
            # Greedy native text diagnostic, no forced answer and no shared emission.
            generated=[];cur=ids.clone()
            for _ in range(8):
                z=r.model(input_ids=cur,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                k=int(z.argmax())
                if k in r.eos:break
                generated.append(k);cur=torch.cat((cur,torch.tensor([[k]],dtype=cur.dtype)),dim=1)
            text=r.tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            generation.append(dict(form=f,digit=d,text=text,exact=text.strip()==str(d),starts_digit=bool(re.match(r"^\s*"+str(d)+r"(?!\d)",text))))
            prev=0
            for t in TIMES:
                if t>prev:step(sess,t-prev,None)
                prev=t
                assert sess.ticks==t and torch.equal(sess.x,x0) and sess.out=="" and sess.emissions==0
                h=r.h0+.05*r.s
                z=cached_read(r,h);pp=z.float().softmax(-1).mean(0)
                if t==0:errors.append(float((pp-p).abs().sum()/2))
                scores[t].append(score(r,pp,alias,d))
                st=features[t];s=r.s[:,-1].float();h0=r.h0[:,-1].float();combined=h[:,-1].float()
                for k,v in (("state",s),("pretrained",h0),("combined",combined),
                  ("message",sess.sent[model_index]),
                  ("projected_pretrained",torch.tanh((h0@r.send)/r.scale)),
                  ("projected_combined",torch.tanh((combined@r.send)/r.scale)),
                  ("prediction",pp)):push(st,k,f,v)
            raw_rows.append(dict(form=f,digit=d,native=native[-1],generation=generation[-1],
                recurrent=[dict(ticks=t,**scores[t][-1]) for t in TIMES]))
            print("REP_TRAJECTORY",json.dumps(dict(model=model_index,**raw_rows[-1]),allow_nan=False),flush=True)
    layers=[dict(layer=int(k),**evaluate(v,"state")) for k,v in layer_features.items()]
    checkpoints=[dict(ticks=t,readout=summary(scores[t]),features={k:evaluate(v,k) for k,v in features[t].items()}) for t in TIMES]
    report=dict(model=model_index,name=r.name,selected_layer=sess.layer_indices[model_index],native=summary(native),
        generation_exact=sum(x["exact"] for x in generation),generation_starts_digit=sum(x["starts_digit"] for x in generation),
        zero_state_mean_tv=sum(errors)/len(errors),zero_state_max_tv=max(errors),layers=layers,checkpoints=checkpoints,
        aliases=alias,limitations=["two templates and two surface types only, opposite-surface prototype test not evidence of native functional use",
        "fixed random projections of pretrained/combined states are diagnostics only, not transmitted",
        "isolated recurrence with same fixed native input; no new weights and no cross-ring exchange",
        "greedy native diagnostic limited to eight tokens; leading digit is not exact answer",
        "different runners and BF16; no multi-seed replication"])
    out=Path("representation_audit_results");out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(dict(**report,trajectories=raw_rows),indent=2,allow_nan=False))
    print("REP_COMPLETE",json.dumps(dict(**report,trajectories=40,native_ticks=40*10500,
        layer_calls=40*100,seconds=time.perf_counter()-started),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=int,required=True);a=p.parse_args();main(a.model)
