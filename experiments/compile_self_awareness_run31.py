"""Run31 aggregation: paired seed-level contrasts, no imputation of failed jobs."""
import json,random
from collections import Counter
from pathlib import Path
from statistics import mean
ds={}
for path in Path("wave-results").rglob("run31-*.json"):
    d=json.loads(path.read_text())
    if d.get("complete"):ds[d["seed"]]=d
out=dict(completed=sorted(ds),missing=sorted(set(range(171,187))-ds.keys()),conditions=[],paired=[],acquisition=[],cost={})
def ci(xs):
    if not xs:return None
    r=random.Random(301);n=len(xs)
    z=sorted(mean(r.choices(xs,k=n)) for _ in range(5000))
    return [z[125],z[4874]]
for mode in ["archive","dense"]:
    for ri in range(4):
        rr=[v for d in ds.values() for v in d["acquisitions"] if v["mode"]==mode and v["representation"]==ri and v["task"]>=8]
        out["acquisition"].append(dict(mode=mode,representation=ri,correct=sum(v["correct"] for v in rr),n=len(rr)))
    for policy in ["authentic","counterfactual","shuffled","neutral","empirical_argmax","confidence","agreement","confidence_shuffled","confidence_argmax","agreement_argmax"]:
        rr=[v for d in ds.values() for v in d["rows"] if v["mode"]==mode and v["policy"]==policy]
        informative=[v for v in rr if v["informative"]]
        out["conditions"].append(dict(mode=mode,policy=policy,sessions=len(rr),heldout_success=sum(v["heldout_success"] for v in rr),heldout_n=sum(v["heldout_n"] for v in rr),regret=sum(v["regret"] for v in rr),uniform_expected=sum(v["heldout_uniform_expected"] for v in rr),oracle_success=sum(v["heldout_best"] for v in rr),calibration_argmax=sum(v["argmax_calibration"] for v in informative),informative_sessions=len(informative),representation_counts=dict(Counter(v["representation"] for v in rr))))
    for control in ["counterfactual","shuffled","neutral","empirical_argmax","confidence","agreement","confidence_shuffled","confidence_argmax","agreement_argmax"]:
        delta=[];changed=0;n=0;informative_delta=[]
        for d in ds.values():
            rows={(v["session"],v["policy"]):v for v in d["rows"] if v["mode"]==mode}
            pairs=[(rows[s,"authentic"],rows[s,control]) for s in [0,1]]
            assert all(a["holdout"]==b["holdout"] and a["profile"]==b["profile"] for a,b in pairs)
            delta.append(mean((a["heldout_success"]-b["heldout_success"])/a["heldout_n"] for a,b in pairs))
            vals=[(a["heldout_success"]-b["heldout_success"])/a["heldout_n"] for a,b in pairs if a["informative"]]
            if vals:informative_delta.append(mean(vals))
            changed+=sum(a["chosen"]!=b["chosen"] for a,b in pairs);n+=len(pairs)
        if delta:out["paired"].append(dict(mode=mode,contrast="authentic minus "+control,seeds=len(delta),mean_delta=mean(delta),bootstrap95=ci(delta),positive_seeds=sum(v>0 for v in delta),negative_seeds=sum(v<0 for v in delta),tie_seeds=sum(v==0 for v in delta),changed_selections=changed,sessions=n,informative_seed_delta=mean(informative_delta) if informative_delta else None))
out["cost"]=dict(runner_seconds=sum(d["elapsed_seconds"] for d in ds.values()),archive_build_seconds=sum(b["stats"]["seconds"] for d in ds.values() for b in d["builds"]),archive_bytes_written=sum(b["stats"]["bytes"] for d in ds.values() for b in d["builds"]),model_queries=sum(len(v["stats"]["calls"]) for d in ds.values() for v in d["acquisitions"]+d["selections"]),model_query_tokens=sum(v["stats"]["query_tokens"] for d in ds.values() for v in d["acquisitions"]+d["selections"]))
Path("wave-report").mkdir(exist_ok=True)
Path("wave-report/summary.json").write_text(json.dumps(out,indent=2))
lines=["# Run 31: outcome-conditioned representation selection",f"Completed {len(ds)}/16 seeds.","","| Mode | Policy | Held-out successes | Regret | Calibration argmax (informative only) |","|---|---|---:|---:|---:|"]
for r in out["conditions"]:
    lines.append(f'| {r["mode"]} | {r["policy"]} | {r["heldout_success"]}/{r["heldout_n"]} | {r["regret"]} | {r["calibration_argmax"]}/{r["informative_sessions"]} |')
lines+=["","Paired contrasts use seed as the resampling unit. Sessions share held-out tasks. The empirical argmax is a classical control; the held-out oracle is retrospective. Outcomes and alternative representations are externally supplied. This is a test of functional regulation, not subjective awareness."]
Path("wave-report/report.md").write_text("\n".join(lines)+"\n")
print("WAVE_RESULT",json.dumps(out),flush=True)
