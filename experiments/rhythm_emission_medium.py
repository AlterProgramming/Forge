"""Causal lifecycle probe: emission versus silence at matched native ticks.
Two independent, norm-matched state pulses; factorial interaction and random controls.
No training, gold-guided choices, repetition penalties or additional model weights.
"""
import argparse,json,time
from pathlib import Path
import torch
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,pool
from rhythm_whole_system import EOS
from rhythm_expressibility import advance
from rhythm_expression_causal_forks import snapshot,restore
from rhythm_collapse_audit import read_problem
from rhythm_accelerated_math import static_advance
from standard_math import SUFFIX

TIMES=(0,105,525,1050,5250,10500,21000,31500,52500)
PULSES=("none","A","B","AB","RA","RB","RAB")
def rms(x):return float(x.float().square().mean().sqrt())
def cosine(x,y):
    x=x.float().flatten();y=y.float().flatten()
    n=float(x.norm()*y.norm())
    return float(torch.dot(x,y)/n) if n>1e-25 else None
def recent_state(sess):return [r.s[:,-1].clone() for r in sess.rings]
def capture(sess,zs):
    return dict(state=recent_state(sess),
                message=[r.message(torch.ones(6,dtype=torch.bool)).clone() for r in sess.rings],
                prediction=[z.float().softmax(-1).mean(0).clone() for z in zs])
def compare(a,b,name):
    if name=="prediction":return float((a-b).abs().sum()/2)
    return rms(a-b)
def magnitude(x,name):return float(x.abs().sum()/2) if name=="prediction" else rms(x)
def inject(sess,chosen,pulses):
    for k,v in chosen:
        r=sess.rings[k];r.s[:,-1].add_(v)
        # Synchronize the existing sender state and history, exactly once.
        sess.sent[k]=r.message(torch.ones(6,dtype=torch.bool))
        sess.history[k].append((sess.ticks-1,sess.sent[k].clone()))

@torch.no_grad()
def main(case,manifest):
    torch.set_num_threads(2)
    f=json.loads(Path("experiments/expressibility_fixtures.json").read_text())[case]
    name,index,row=read_problem(f["shard"],manifest)
    arm=f["arm"];pivot=f["pivot"]
    sess=Session(row["problem"]+SUFFIX,"round_robin" if arm=="round_robin" else "routed",105)
    reset(sess,"tail_bf16")
    matches=0;previous=None
    for i in range(pivot+1):
        if i==pivot:previous=recent_state(sess)
        advance(sess,arm);zs,d=pool(sess,"tail_bf16")
        matches+=int(d["choice"]==f["records"][i]["token"])
        if i<pivot:sess.emit(dict(choice=f["records"][i]["token"]))
    assert d["choice"]!=EOS
    root=snapshot(sess);base_out=sess.out;origin=sess.ticks;calls=sess.calls
    root_z=[z.clone() for z in zs];root_capture=capture(sess,zs)
    # Pick the two strongest recent changes normalized by the backbone scale.
    # Selection is made before any branch and never uses an outcome or answer.
    deltas=[a-b for a,b in zip(recent_state(sess),previous)]
    selected=sorted(range(6),key=lambda k:(-rms(deltas[k])/float(sess.rings[k].scale),k))[:2]
    rng=torch.Generator().manual_seed(72163+case)
    pulse=[];random=[];sources=[]
    for k in selected:
        r=sess.rings[k];delta=deltas[k];noise=torch.randn(delta.shape,generator=rng)
        source="recent_natural_increment"
        if rms(delta)<1e-10:
            delta=torch.randn(delta.shape,generator=rng);source="random_fallback_static"
        scale=.05*float(r.scale)
        pulse.append((k,delta*(scale/max(rms(delta),1e-12))))
        random.append((k,noise*(scale/max(rms(noise),1e-12))))
        sources.append(dict(model=r.name,index=k,direction=source,amplitude_rms=scale,
                            natural_random_cos=cosine(pulse[-1][1],random[-1][1])))
    variants={"none":[],"A":pulse[:1],"B":pulse[1:],"AB":pulse,
              "RA":random[:1],"RB":random[1:],"RAB":random}
    token=d["choice"];out=Path("emission_medium_results");out.mkdir(exist_ok=True)
    print("MEDIUM_ROOT",json.dumps(dict(case=case,arm=arm,replay_matches=matches,
        replay_count=pivot+1,origin_ticks=origin,token=token,sources=sources)),flush=True)
    all_data={};reports={};started=time.perf_counter()
    for policy in ("silent","emit","sham"):
        captures={};rows={}
        for variant in (PULSES if policy!="sham" else ("none","AB")):
            restore(sess,root);z0,d0=pool(sess,"tail_bf16")
            err=max(float((x-y).abs().max()) for x,y in zip(z0,root_z))
            assert err==0. and sess.out==base_out and sess.ticks==origin
            inject(sess,variants[variant],pulse)
            # Same externally chosen token for all perturbations: no selection confound.
            # Silence means no binding change. Sham rebinds identical text and refreshes messages.
            if policy=="emit":assert sess.emit(dict(choice=token))
            elif policy=="sham":
                sess.rebind(True)
                sess.sent=[r.message(torch.ones(6,dtype=torch.bool)) for r in sess.rings]
                for k,v in enumerate(sess.sent):sess.history[k].append((sess.ticks-1,v.clone()))
            rec=[];series=[];prev=0
            for t in TIMES:
                n=t-prev
                if n:
                    if arm=="static":static_advance(sess,n)
                    else:sess.advance(n)
                prev=t;zs,m=pool(sess,"tail_bf16")
                series.append(capture(sess,zs))
                assert sess.ticks==origin+t and sess.out==base_out+(token if policy=="emit" else "")
                rec.append(dict(ticks=t,choice=m["choice"],score=m["score"],margin=m["margin"],
                    top=m["top"],calls=sess.calls-calls,state_rms=[rms(r.s[:,-1]) for r in sess.rings],
                    prediction_entropy=[float(-(p*p.clamp_min(1e-30).log()).sum()) for p in series[-1]["prediction"]]))
            assert sess.calls-calls==(0 if arm=="static" else TIMES[-1]//105)
            captures[variant]=series;rows[variant]=rec
            print("MEDIUM_TRAJECTORY",json.dumps(dict(case=case,policy=policy,variant=variant,
              root_error=err,trace=rec),allow_nan=False),flush=True)
        all_data[policy]=captures
        comparisons=[]
        for i,t in enumerate(TIMES):
            result={}
            for name in ("state","message","prediction"):
                baseline=captures["none"][i][name]
                metrics=[]
                for k,base in enumerate(baseline):
                    delta={v:captures[v][i][name][k]-base for v in captures if v!="none"}
                    z=dict(model=sess.rings[k].name,
                           response={v:magnitude(x,name) for v,x in delta.items()})
                    if "A" in delta:
                        for label,keys in (("natural",("A","B","AB")),("random",("RA","RB","RAB"))):
                            a,b,ab=[delta[q] for q in keys];interaction=ab-a-b
                            denominator=magnitude(a,name)+magnitude(b,name)
                            z[label]=dict(interaction=magnitude(interaction,name),
                              relative_interaction=magnitude(interaction,name)/max(denominator,1e-12),
                              cosine_AB_to_sum=cosine(ab,a+b),
                              AB_response=magnitude(ab,name))
                    # Track the shape of the joint response relative to its first state
                    # at the same emission condition; coordinate comparison is local to one backbone.
                    first=captures["AB"][0][name][k]-captures["none"][0][name][k]
                    z["AB_cos_to_initial"]=cosine(delta["AB"],first)
                    metrics.append(z)
                result[name]=metrics
            comparisons.append(dict(ticks=t,metrics=result))
        reports[policy]=dict(trajectories=rows,comparisons=comparisons)
        print("MEDIUM_POLICY",json.dumps(dict(case=case,policy=policy,comparisons=comparisons),allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,root_token=token,sources=sources,policies=reports,
          limitations=["pulse directions are recent local changes, not proven independent computational structures",
            "static root uses random fallback rather than measured increment",
            "terminal state comparison across emission conditions changes token position; within-condition factorial differences remove baseline shift but not all positional confounds",
            "nonlinear interaction alone is not useful computation; no functional task tested",
            "one forced emission, not a trained or adaptive emission policy",
            "recurrent arms use frozen historical positions and BF16"]),indent=2,allow_nan=False))
    # Matched comparison of perturbation response under emission versus silence,
    # not subtraction of unmatched absolute terminal states.
    summary=[]
    for i,t in enumerate(TIMES):
        m={}
        for name in ("state","message","prediction"):
            vals=[]
            for k in range(6):
                x={}
                for p in all_data:
                    c=all_data[p];x[p]=magnitude(c["AB"][i][name][k]-c["none"][i][name][k],name)
                vals.append(dict(model=sess.rings[k].name,**x))
            m[name]=vals
        summary.append(dict(ticks=t,metrics=m))
    print("MEDIUM_COMPLETE",json.dumps(dict(case=case,arm=arm,trajectories=16,
        native_ticks=16*TIMES[-1],layer_calls=0 if arm=="static" else 16*TIMES[-1]//105,
        seconds=time.perf_counter()-started,summary=summary),allow_nan=False),flush=True)
    (out/"matched_response.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);p.add_argument("--manifest",required=True)
    a=p.parse_args();main(a.case,a.manifest)
