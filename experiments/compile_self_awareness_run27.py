"""Aggregate completed Run27 artifacts without imputing missing passes."""
import json
from pathlib import Path
from itertools import product
root=Path("wave-results")
data={}
for p in root.rglob("run27-pass-*.json"):
    d=json.loads(p.read_text())
    if "summary" in d:data[d["pass_id"]]=d
methods=["single","rotate4","verify4","pair4"]
feedback=["observation","own_prediction","other_prediction","all_predictions"]
out={"completed":sorted(data),"missing":sorted(set(range(1,17))-set(data)),"passes":{},"paired_contrasts":[]}
for pid,d in sorted(data.items()):
    out["passes"][pid]={k:d[k] for k in ["method","feedback","summary","elapsed_seconds"]}
    out["passes"][pid]["archive_build_seconds"]=sum(b["seconds"] for b in d["builds"])
    out["passes"][pid]["archive_bytes_written"]=sum(b["bytes"] for b in d["builds"])
for mi,m in enumerate(methods):
    for a,b in [(1,0),(1,2),(3,0)]:
        i,j=1+mi+4*a,1+mi+4*b
        if i not in data or j not in data:continue
        for mode in ["archive","dense"]:
            def rows(pid):
                return {r["case"]:r for r in data[pid]["rows"] if r["mode"]==mode and r["stage"]=="revised"}
            x,y=rows(i),rows(j);common=sorted(x.keys()&y.keys())
            assert all(x[k]["target"]==y[k]["target"] and x[k]["initial"]==y[k]["initial"] and x[k]["feedback"]==y[k]["feedback"] for k in common),"pairing failure"
            for metric in ["first_exact","program_exact","holdout_correct"]:
                delta=[int(x[k][metric])-int(y[k][metric]) for k in common]
                out["paired_contrasts"].append(dict(method=m,mode=mode,contrast=feedback[a]+" minus "+feedback[b],metric=metric,n=len(delta),mean_delta=sum(delta)/len(delta),better=sum(z>0 for z in delta),worse=sum(z<0 for z in delta),ties=sum(z==0 for z in delta)))
Path("wave-report").mkdir(exist_ok=True)
Path("wave-report/summary.json").write_text(json.dumps(out,indent=2))
lines=["# Run 27: developmental Working State",f"Completed passes: {len(data)}/16", "", "| Pass | Method | Feedback | WSE first exact | WSE full program exact | Dense full program exact |", "|---:|---|---|---:|---:|---:|"]
for pid,d in sorted(data.items()):
    a=d["summary"]["archive_revised"];b=d["summary"]["dense_revised"]
    lines.append(f'| {pid} | {d["method"]} | {d["feedback"]} | {a["first_exact"]}/{a["n"]} | {a["program_exact"]}/{a["n"]} | {b["program_exact"]}/{b["n"]} |')
lines+=["","Interpretation boundary: external execution of a supplied grammar; candidate-specific feedback does not establish subjective experience. Cross-method compute varies. Same-method feedback contrasts use paired cases and model calls but may differ in context content."]
Path("wave-report/report.md").write_text("\n".join(lines)+"\n")
print(json.dumps(out))
