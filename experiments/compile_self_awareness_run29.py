import json
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean
ds={}
for path in Path("wave-results").rglob("run29-*.json"):
    d=json.loads(path.read_text())
    if d.get("complete"):ds[d["seed"]]=d
groups=defaultdict(list)
for seed,d in ds.items():
    for row in d["rows"]:groups[tuple(row[k] for k in ["mode","semantic","polarity","notation","labels"])].append((seed,row))
out=dict(completed=sorted(ds),missing=sorted(set(range(131,147))-ds.keys()),groups=[],paired=[],historical={})
for key,rows in sorted(groups.items()):
    g=dict(zip(["mode","semantic","polarity","notation","labels"],key))
    g.update(n=len(rows),acquired_exact=sum(r["correct"] for s,r in rows),selection_counts=dict(Counter(r["selected"] for s,r in rows)),policies={})
    for policy in ["acquired","classical","wrong_dual"]:
        p=[v for s,r in rows for v in r["policies"] if v["policy"]==policy]
        tr=[x for v in p for x in v["trajectories"]];steps=[s for t in tr for s in t["trace"]];pr=[x for v in p for x in v["programs"]]
        g["policies"][policy]=dict(trajectories=len(tr),trajectory_exact=sum(t["exact"] for t in tr),final_exact=sum(t["final_exact"] for t in tr),steps=len(steps),step_exact=sum(t["exact"] for t in steps),false_retained=sum(t["false_retained"] for t in steps),false_removed=sum(t["false_removed"] for t in steps),reactivated=sum(t["reactivated"] for t in steps),unexpected_loss=sum(t["unexpected_loss"] for t in steps),programs=len(pr),program_exact=sum(t["program_exact"] for t in pr),program_coverage=sum(t["covered"] for t in pr),holdout_correct=sum(t["holdout_correct"] for t in pr),holdout_n=sum(t["holdout_n"] for t in pr))
    out["groups"].append(g)
for mode in ["archive","dense"]:
    for sem in ["AND","OR"]:
        for notation in ["bits","sets"]:
            for labels in ["named","neutral"]:
                a=dict(groups.get((mode,sem,"included",notation,labels),[]));b=dict(groups.get((mode,sem,"excluded",notation,labels),[]))
                delta=[int(b[s]["correct"])-int(a[s]["correct"]) for s in a.keys()&b.keys()]
                if delta:out["paired"].append(dict(mode=mode,semantic=sem,notation=notation,labels=labels,contrast="excluded minus included",n=len(delta),mean_delta=mean(delta),better=sum(v>0 for v in delta),worse=sum(v<0 for v in delta),ties=sum(v==0 for v in delta)))
    h=[d["historical"][mode] for d in ds.values()]
    out["historical"][mode]=dict(n=len(h),correct=sum(v["correct"] for v in h),selection_counts=dict(Counter(v["selected"] for v in h)),program_exact=sum(t["program_exact"] for v in h for t in v["programs"]),programs=sum(len(v["programs"]) for v in h))
out["runner_seconds"]=sum(d["elapsed_seconds"] for d in ds.values())
out["archive_build_seconds"]=sum(b["stats"]["seconds"] for d in ds.values() for b in d["builds"])
out["archive_bytes_written"]=sum(b["stats"]["bytes"] for d in ds.values() for b in d["builds"])
out["model_queries"]=sum(len(r["selection"]["calls"]) for d in ds.values() for r in d["rows"])+sum(len(h["selection"]["calls"]) for d in ds.values() for h in d["historical"].values())
out["model_query_tokens"]=sum(r["selection"]["query_tokens"] for d in ds.values() for r in d["rows"])+sum(h["selection"]["query_tokens"] for d in ds.values() for h in d["historical"].values())
Path("wave-report").mkdir(exist_ok=True)
Path("wave-report/summary.json").write_text(json.dumps(out,indent=2))
lines=["# Run29: representation-controlled elimination",f"Completed {len(ds)}/16 seeds","","| Mode | Semantic | Polarity | Notation | Labels | Rule exact | Trajectory exact | Program exact |","|---|---|---|---|---|---:|---:|---:|"]
for g in out["groups"]:
    p=g["policies"]["acquired"]
    lines.append("| "+" | ".join(str(v) for v in [g["mode"],g["semantic"],g["polarity"],g["notation"],g["labels"],f'{g["acquired_exact"]}/{g["n"]}',f'{p["trajectory_exact"]}/{p["trajectories"]}',f'{p["program_exact"]}/{p["programs"]}'])+" |")
lines+=["","Paired polarity changes preserve semantic computation while changing physical operator; supplied evidence and finite interpreter remain external. No claim of subjective awareness."]
Path("wave-report/report.md").write_text("\n".join(lines)+"\n")
print("WAVE_RESULT",json.dumps(out),flush=True)
