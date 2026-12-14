"""Test transition between processes without repetition penalties or answer hints.
Identical reconstructed roots and six-backbone recurrent computation.
Separate no-expression dwell from temporary single-backbone expression.
"""
import argparse,json,time,collections
from pathlib import Path
import torch
from rhythm_long_math_lifetime import Session
from rhythm_wse_accelerator import reset,pool
from rhythm_whole_system import EOS,add_evidence,pick
from rhythm_expressibility import advance
from rhythm_expression_causal_forks import snapshot,restore,novelty
from rhythm_collapse_audit import read_problem
from rhythm_accelerated_math import static_advance
from standard_math import SUFFIX,grade

def distribution(z):
    return z.float().softmax(-1).mean(0)
def own_choice(sess,zs,k):
    p={};add_evidence(p,sess.rings[k],zs[k],1.,sess.rings[3].tok,{})
    token,score,margin,top=pick(p)
    return dict(choice=token,score=score,margin=margin,top=top)
def diag(sess,zs,decision,basezs,base_states):
    rows=[]
    for k,(r,z,zbase,sbase) in enumerate(zip(sess.rings,zs,basezs,base_states)):
        p=distribution(z);q=distribution(zbase)
        s=r.s[:,-1]
        rows.append(dict(model=r.name,choice=own_choice(sess,zs,k)["choice"],
            top_score=float(p.max()),entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
            tv_from_root=float((p-q).abs().sum()/2),
            state_rms=float(s.square().mean().sqrt()),
            state_delta_rms=float((s-sbase).square().mean().sqrt())))
    return dict(ticks=sess.ticks,calls=sess.calls,choice=decision["choice"],
        margin=decision["margin"],top=decision["top"],models=rows)
@torch.no_grad()
def main(case,manifest,extra,donor_steps,dwell):
    assert dwell%5250==0 and extra>donor_steps
    torch.set_num_threads(2)
    f=json.loads(Path("experiments/expressibility_fixtures.json").read_text())[case]
    name,index,row=read_problem(f["shard"],manifest)
    arm=f["arm"];pivot=f["pivot"]
    sess=Session(row["problem"]+SUFFIX,"round_robin" if arm=="round_robin" else "routed",105)
    reset(sess,"tail_bf16");matches=0
    for i in range(pivot+1):
        advance(sess,arm);zs,d=pool(sess,"tail_bf16")
        matches+=int(d["choice"]==f["records"][i]["token"])
        if i<pivot:sess.emit(dict(choice=f["records"][i]["token"]))
    root=snapshot(sess);base_out=sess.out;origin=sess.ticks;root_calls=sess.calls
    basezs=[z.clone() for z in zs];base_states=[r.s[:,-1].clone() for r in sess.rings]
    root_diag=diag(sess,zs,d,basezs,base_states)
    print("SUCCESSION_ROOT",json.dumps(dict(case=case,replay_matches=matches,replay_count=pivot+1,**root_diag)),flush=True)
    out=Path("succession_results");out.mkdir(exist_ok=True)
    policies=["original","silent_active","silent_hold"]+["donor_"+str(k) for k in range(6)]
    results=[]
    for policy in policies:
        restore(sess,root);started=time.perf_counter()
        zs,d=pool(sess,"tail_bf16")
        error=max(float((x-y).abs().max()) for x,y in zip(basezs,zs))
        assert error==0. and sess.out==base_out and sess.ticks==origin,(policy,error)
        dwell_trace=[];trace=[];emitted=[];after=[]
        donor=int(policy.split("_")[-1]) if policy.startswith("donor_") else None
        if policy.startswith("silent_"):
            for _ in range(dwell//5250):
                if policy=="silent_active":static_advance(sess,5250) if arm=="static" else sess.advance(5250)
                else:static_advance(sess,5250)
                zs,d=pool(sess,"tail_bf16")
                q=diag(sess,zs,d,basezs,base_states);dwell_trace.append(q)
                print("SUCCESSION_DWELL",json.dumps(dict(case=case,policy=policy,**q),allow_nan=False),flush=True)
            assert sess.out==base_out and sess.ticks==origin+dwell
        for t in range(extra):
            if t:
                advance(sess,arm);zs,d=pool(sess,"tail_bf16")
            own=own_choice(sess,zs,donor) if donor is not None and t<donor_steps else None
            choice=own["choice"] if own else d["choice"]
            trace.append(dict(step=t,token=choice,collective=d["choice"],
                 collective_margin=d["margin"],collective_top=d["top"],donor=own,
                 ticks=sess.ticks,calls=sess.calls))
            if choice==EOS:break
            emitted.append(choice)
            if t>=donor_steps:after.append(choice)
            sess.emit(dict(choice=choice))
        continuation=sess.out[len(base_out):]
        r=dict(case=case,policy=policy,donor_model=sess.rings[donor].name if donor is not None else None,
            root_verified_max_logit_error=error,replay_matches=matches,replay_count=pivot+1,
            first=trace[0]["token"],continuation=continuation,
            first_phase="".join(emitted[:donor_steps]),post_handoff="".join(after),
            emitted=len(emitted),terminated=bool(trace and trace[-1]["token"]==EOS),
            native_ticks_added=sess.ticks-origin,layer_calls_added=sess.calls-root_calls,
            elapsed=time.perf_counter()-started,whole_novelty=novelty(emitted),
            post_handoff_novelty=novelty(after),post_handoff_emissions=len(after),
            dwell_trace=dwell_trace,trace=trace)
        # Grade only completed text after generation; never use result for decisions.
        if r["terminated"]:r["grade"]=grade(sess.out,row["gold"])
        results.append(r)
        print("SUCCESSION_CASE",json.dumps({k:v for k,v in r.items() if k not in ("trace","dwell_trace")},allow_nan=False),flush=True)
        (out/"report.json").write_text(json.dumps(dict(case=case,root=root_diag,results=results,
          limitations=["four selected failure roots, not independent benchmark samples",
          "silent hold advances native state but omits regional model updates",
          "temporary donor selects anchor-compatible strings from its own regional distribution; all six backbones keep running",
          "static arm has no regional updates by definition",
          "96 emissions cannot establish general succession or correctness",
          "novelty is a descriptive proxy, not semantic progress"]),indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--case",type=int,required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--extra",type=int,default=96);p.add_argument("--donor-steps",type=int,default=16);p.add_argument("--dwell",type=int,default=52500)
    a=p.parse_args();main(a.case,a.manifest,a.extra,a.donor_steps,a.dwell)
