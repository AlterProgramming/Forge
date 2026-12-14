"""Within-run causal forks from an identical pre-emission computational state.
No answers used for candidate selection; no penalties for repetition.
Compare immediate expression intervention with holding regional recurrence.
"""
import argparse,copy,json,time,collections,hashlib
from pathlib import Path
import torch
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,pool
from rhythm_whole_system import EOS,canonical
from rhythm_expressibility import surface_map,char_choice,advance,audit
from rhythm_collapse_audit import read_problem
from rhythm_accelerated_math import static_advance
from standard_math import SUFFIX,grade

SESSION=("st","out","calls","selected","edges","last","history","emissions","readouts",
         "native_seconds","layer_seconds","readout_seconds","bind_seconds","x","sent")
REGION=("ids","h0","s","scale","_prefix_ids","_prefix_h","_prefix_cache","_common",
        "rec_bank","suffix_bank","decode_cache")
def snapshot(sess):
    return copy.deepcopy(({k:getattr(sess,k) for k in SESSION},
        [{k:getattr(r,k) for k in REGION if hasattr(r,k)} for r in sess.rings]))
def restore(sess,snap):
    a,b=copy.deepcopy(snap)
    for k,v in a.items():setattr(sess,k,v)
    for r,d in zip(sess.rings,b):
        for k in REGION:
            if k in d:setattr(r,k,d[k])
            elif hasattr(r,k):delattr(r,k)
def agreement(sess,zs):
    """Equal backbone votes using ranks rather than incompatible confidence scales.
    Original anchor restriction retained here to isolate aggregation changes."""
    rank=collections.defaultdict(float);support=collections.defaultdict(int);raw={}
    ac={};anchor=sess.rings[3].tok
    for r,z in zip(sess.rings,zs):
        p=z.float().softmax(-1).mean(0)
        v,ix=p.topk(64);seen=set()
        for j,i in enumerate(ix.tolist()):
            k=canonical(r,i,anchor,ac)
            if k is None or k in seen:continue
            seen.add(k);rank[k]+=1/(j+1);support[k]+=int(j<8)
        raw[r.name]=[(r.tok.decode([int(i)],clean_up_tokenization_spaces=False),float(w)) for i,w in zip(ix[:5],v[:5])]
    ordered=sorted(rank,key=lambda k:(-rank[k],k))
    return ordered[0] if ordered else EOS,[(k,rank[k],support[k]) for k in ordered[:8]],raw
def novelty(tokens):
    seen=set();rep=[]
    for i in range(len(tokens)):
        if i<7:rep.append(False);continue
        s=tuple(tokens[i-7:i+1]);rep.append(s in seen);seen.add(s)
    n=len(tokens)
    lags=[(sum(tokens[i]==tokens[i-l] for i in range(l,n))/max(n-l,1),l) for l in range(1,min(32,n//2)+1)]
    best=max(lags,key=lambda x:(x[0],-x[1])) if lags else (0.,0)
    return dict(repeated_8gram_fraction=sum(rep)/max(n-7,1),unique_tokens=len(set(tokens)),
                best_period=best[1],best_period_match=best[0])
@torch.no_grad()
def main(case,manifest,extra):
    torch.set_num_threads(2)
    f=json.loads(Path("experiments/expressibility_fixtures.json").read_text())[case]
    name,index,row=read_problem(f["shard"],manifest)
    arm=f["arm"];pivot=f["pivot"]
    sess=Session(row["problem"]+SUFFIX,"round_robin" if arm=="round_robin" else "routed",105)
    reset(sess,"tail_bf16");maps=[surface_map(r) for r in sess.rings]
    match=0
    for i in range(pivot+1):
        advance(sess,arm);zs,d=pool(sess,"tail_bf16")
        match+=int(d["choice"]==f["records"][i]["token"])
        if i<pivot:sess.emit(dict(choice=f["records"][i]["token"]))
    snap=snapshot(sess);base_out=sess.out;origin=sess.ticks
    basezs=[z.clone() for z in zs]
    vote,rank,raw=agreement(sess,zs)
    prefix=char_choice(zs,maps)
    second=d["top"][1][0]
    first=d["choice"]
    print("FORK_ROOT",json.dumps(dict(case=case,step=pivot,replay_matches=match,replay_count=pivot+1,original=d,rank=rank,raw=raw,prefix_choice=prefix,runnerup=second)),flush=True)
    result=[];out=Path("causal_fork_results");out.mkdir(exist_ok=True)
    policies=("original","runnerup_once","prefix_once","rank_once","rank_continuous","hold_recurrence")
    for policy in policies:
        restore(sess,snap)
        # Identical tensors, cache, native state and message history must reproduce logits.
        z0,d0=pool(sess,"tail_bf16")
        maxerr=max(float((a-b).abs().max()) for a,b in zip(basezs,z0))
        assert maxerr==0.,("fork restore logits differ",policy,maxerr)
        assert d0["choice"]==first and sess.out==base_out and sess.ticks==origin
        emitted=[];trace=[];beg=time.perf_counter()
        for t in range(extra):
            if t:
                if policy=="hold_recurrence":static_advance(sess,525)
                else:advance(sess,arm)
                z0,d0=pool(sess,"tail_bf16")
            chosen=d0["choice"];ranks=None
            if t==0:
                if policy=="runnerup_once":chosen=second
                elif policy=="prefix_once":chosen=prefix
                elif policy=="rank_once":chosen=vote
            if policy=="rank_continuous":chosen,ranks,_=agreement(sess,z0)
            trace.append(dict(step=t,token=chosen,greedy=d0["choice"],margin=d0["margin"],
                top=d0["top"],rank=ranks,ticks=sess.ticks,calls=sess.calls))
            if chosen==EOS:break
            emitted.append(chosen);sess.emit(dict(choice=chosen))
        continuation=sess.out[len(base_out):]
        a=dict(case=case,policy=policy,root_verified_max_logit_error=maxerr,
            replay_matches=match,replay_count=pivot+1,first=trace[0]["token"],continuation=continuation,
            emissions=len(emitted),terminated=bool(trace and trace[-1]["token"]==EOS),
            native_ticks_added=sess.ticks-origin,layer_calls_added=sess.calls-snap[0]["calls"],
            seconds=time.perf_counter()-beg,**novelty(emitted),trace=trace)
        result.append(a)
        print("FORK_CASE",json.dumps({k:v for k,v in a.items() if k!="trace"},allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,root=d,rank=rank,raw=raw,
            results=result,limitations=["fixed reconstructed root, not original hardware identity",
            "one-step expression interventions versus continued rank aggregation and holding recurrence",
            "no gold or repetition penalties in selection; short continuations are not proof of math competence",
            "holding recurrence still advances native arithmetic and carries existing regional state at emissions"]),indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);p.add_argument("--manifest",required=True);p.add_argument("--extra",type=int,default=96);a=p.parse_args();main(a.case,a.manifest,a.extra)
