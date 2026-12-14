"""Cross-surface latent abstraction probe, no emitted text or trained weights.
Within each job, two meanings x four surface forms x three link controls.
Probe held-out surface forms using train-only prototypes and contrast alignment.
"""
import argparse,hashlib,json,time,itertools
from pathlib import Path
import torch
from rhythm_latent_succession import (PAIRS,DONOR,RECEIVER,RELAY,PHASE,INTERVAL,
    RECEIVER_TEXT,prompt,step,link,observe)
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,shared_bind
from rhythm_expression_causal_forks import snapshot,restore
WORDS=["zero","one","two","three","four","five","six","seven","eight","nine"]
FORMS=("record_numeral","record_word","entry_numeral","entry_word")
ARMS=("blocked","direct_then_relay","sham_relay")
NAMES=("source","receiver","relay")
INDICES=(DONOR,RECEIVER,RELAY)
FEATURES=("state","message","prediction")
def text_for(d,f):
    val=str(d) if f%2==0 else WORDS[d]
    return (f"The private record contains the digit {val}. What is the digit in that record?"
        if f<2 else f"A sealed entry reads '{val}'. Which single decimal digit does the entry denote?")
def collect(sess,labels):
    rec,probs=observe(sess,labels)
    feats=[]
    for k in INDICES:
        r=sess.rings[k]
        feats.append({"state":r.s[:,-1].float().flatten().clone(),
                      "message":sess.sent[k].float().flatten().clone(),
                      "prediction":probs[k].float().clone()})
    return rec,feats
def dist(a,b,name):
    return float((a-b).abs().sum()/2) if name=="prediction" else float((a-b).square().mean().sqrt())
def cos(a,b):
    den=float(a.norm()*b.norm())
    return float(torch.dot(a,b)/den) if den>1e-25 else None
def summary(feat,name):
    # feat[form][meaning], all in the same model's coordinate system.
    same=[];different=[];aligned=[];folds=[];cross=[]
    for f,g in itertools.combinations(range(4),2):
        # identical weighting of surface-pair nuisance for same/different meaning
        s=(dist(feat[f][0],feat[g][0],name)+dist(feat[f][1],feat[g][1],name))/2
        d=(dist(feat[f][0],feat[g][1],name)+dist(feat[f][1],feat[g][0],name))/2
        c=cos(feat[f][0]-feat[f][1],feat[g][0]-feat[g][1])
        same.append(s);different.append(d)
        if c is not None:aligned.append(c)
        if f%2!=g%2:cross.append(dict(forms=[FORMS[f],FORMS[g]],same=s,different=d,contrast_cos=c))
    for f in range(4):
        train=[g for g in range(4) if g!=f]
        proto=[torch.stack([feat[g][d] for g in train]).mean(0) for d in range(2)]
        # No use of held-out labels to fit the prototypes or normalize the state.
        scores=[[dist(feat[f][d],proto[k],name) for k in range(2)] for d in range(2)]
        hits=sum(1 if q[d]<q[1-d] else .5 if q[d]==q[1-d] else 0 for d,q in enumerate(scores))
        # stronger split: train only on opposite surface type (numeral vs word)
        train2=[g for g in range(4) if g%2!=f%2]
        proto2=[torch.stack([feat[g][d] for g in train2]).mean(0) for d in range(2)]
        scores2=[[dist(feat[f][d],proto2[k],name) for k in range(2)] for d in range(2)]
        hits2=sum(1 if q[d]<q[1-d] else .5 if q[d]==q[1-d] else 0 for d,q in enumerate(scores2))
        folds.append(dict(form=FORMS[f],hits=hits,opposite_surface_hits=hits2,distances=scores,opposite_distances=scores2))
    sm=sum(same)/6;dm=sum(different)/6
    return dict(same_mean=sm,different_mean=dm,margin=dm-sm,
        relative_margin=(dm-sm)/(dm+sm) if dm+sm>0 else 0.,
        within_form_digit_distance=sum(dist(x[0],x[1],name) for x in feat)/4,
        contrast_cos_mean=sum(aligned)/len(aligned) if aligned else None,
        cross_surface_pairs=cross,heldout_hits=sum(f["hits"] for f in folds),
        opposite_surface_hits=sum(f["opposite_surface_hits"] for f in folds),total=8,folds=folds)
@torch.no_grad()
def main(case):
    torch.set_num_threads(2)
    labels=PAIRS[case];out=Path("latent_abstraction_results");out.mkdir(exist_ok=True)
    sess=Session(RECEIVER_TEXT,"round_robin",105)
    for r in sess.rings:r.prefix=prompt(r,RECEIVER_TEXT)
    reset(sess,"tail_bf16")
    base=snapshot(sess);base_prefix=[r.prefix for r in sess.rings];base_x=sess.x.clone()
    reports={};started=time.perf_counter()
    for arm in ARMS:
        traces=[];features=[]
        for f in range(4):
            traces.append([]);features.append([])
            for digit in labels:
                restore(sess,base)
                for r,p in zip(sess.rings,base_prefix):r.prefix=p
                source=sess.rings[DONOR];source.prefix=prompt(source,text_for(digit,f))
                shared_bind(source,sess.out,False)
                sess.sent[DONOR]=source.message(torch.ones(6,dtype=torch.bool))
                assert torch.equal(sess.x,base_x) and sess.out==""
                rec,feat=collect(sess,labels);trace=[rec];series=[feat]
                for phase in range(3):
                    for _ in range(PHASE//INTERVAL):
                        step(sess,INTERVAL,link(arm,phase))
                        assert torch.equal(sess.x,base_x) and sess.out=="" and sess.emissions==0
                        rec,feat=collect(sess,labels);trace.append(rec);series.append(feat)
                assert sess.ticks==31500 and sess.calls==300
                traces[f].append(trace);features[f].append(series)
                print("ABSTRACTION_TRAJECTORY",json.dumps(dict(case=case,arm=arm,form=FORMS[f],digit=digit,
                      source_digit_top=[x["models"][DONOR]["digit_top"] for x in trace],
                      ticks=sess.ticks,calls=sess.calls)),flush=True)
        checkpoints=[]
        for t in range(7):
            models={}
            for j,k in enumerate(INDICES):
                models[NAMES[j]]={}
                for name in FEATURES:
                    fdata=[[features[f][d][t][j][name] for d in range(2)] for f in range(4)]
                    a=summary(fdata,name)
                    if arm=="blocked" and k!=DONOR or arm=="sham_relay" and k!=DONOR:
                        assert a["within_form_digit_distance"]==0 and a["same_mean"]==0 and a["different_mean"]==0,(arm,k,name,t)
                    if arm=="direct_then_relay" and k==RELAY and t<=2:
                        assert a["within_form_digit_distance"]==0 and a["same_mean"]==0 and a["different_mean"]==0
                    models[NAMES[j]][name]=a
                models[NAMES[j]]["digit_top_hits"]=sum(traces[f][d][t]["models"][k]["digit_top"]==labels[d] for f in range(4) for d in range(2))
                models[NAMES[j]]["binary_hits"]=sum((traces[f][d][t]["models"][k]["binary_prob_first"]>.5 if d==0 else traces[f][d][t]["models"][k]["binary_prob_first"]<.5) for f in range(4) for d in range(2))
            checkpoints.append(dict(ticks=t*5250,models=models))
        reports[arm]=dict(checkpoints=checkpoints,traces=traces)
        compact=[dict(ticks=x["ticks"],models={m:{**{n:{k:y[k] for k in ("same_mean","different_mean","margin","relative_margin","within_form_digit_distance","contrast_cos_mean","heldout_hits","opposite_surface_hits","total")} for n,y in v.items() if n in FEATURES},"digit_top_hits":v["digit_top_hits"],"binary_hits":v["binary_hits"]} for m,v in x["models"].items()}) for x in checkpoints]
        print("ABSTRACTION_CASE",json.dumps(dict(case=case,labels=labels,arm=arm,checkpoints=compact),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,labels=labels,forms=FORMS,arms=reports,
            limitations=["two meanings per runner, four fixed surface forms, only digit/word and template changes",
            "held-out form prototypes are external diagnostic probes, not native decoding or learning",
            "same versus different distances can be influenced by surface similarity; contrast alignment and opposite-surface tests are complementary",
            "untrained message projections and imposed paths; no emitted text, matched native ticks and selected layer calls",
            "source may fail to preserve intended digit, especially at later times"]),indent=2,allow_nan=False))
    print("ABSTRACTION_COMPLETE",json.dumps(dict(case=case,trajectories=24,emissions=0,
          total_native_ticks=24*31500,total_layer_calls=24*300,seconds=time.perf_counter()-started)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);a=p.parse_args();main(a.case)
