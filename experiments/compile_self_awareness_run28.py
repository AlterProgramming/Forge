"""Compile Run28; aggregate seeds, count abstentions as incorrect, preserve contrasts."""
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
data={}
for p in Path("wave-results").rglob("run28-*.json"):
    d=json.loads(p.read_text())
    if "summary" in d:data[d["seed"]]=d
out={"completed":sorted(data),"missing":sorted(set(range(111,127))-set(data)),"summary":{},"acquisition":{},"transfer":{},"paired":{}}
for mode in ("archive","dense"):
    rr=[r for d in data.values() for r in d["rows"] if r["mode"]==mode]
    out["acquisition"][mode]={"n":sum(len(d["acquisitions"][mode]) for d in data.values()),"correct":sum(k==v for d in data.values() for k,v in d["acquisitions"][mode].items()),"intersection_correct":sum(d["acquisitions"][mode]["AND (intersection)"]=="AND (intersection)" for d in data.values()),"seeds":len(data),"confusion":{k:[d["acquisitions"][mode][k] for d in data.values()] for k in ["AND (intersection)","OR (union)","XOR (symmetric difference)","REPLACE (new mask)"]}}
    out["transfer"][mode]={k:sum(d["transfers"][mode][k] for d in data.values()) for k in ["learned_correct","classical_correct","corrupted_correct","n"]}
    for pol in sorted({r["policy"] for r in rr}):
        rows=[r for r in rr if r["policy"]==pol]
        out["summary"][mode+"_"+pol]={k:sum(int(r[k]) for r in rows) for k in ["first_exact","program_exact","covered","holdout_correct","holdout_n"]}|{"n":len(rows)}
    for a,b in [("learned_exact_evidence","learned_neural_evidence"),("learned_exact_evidence","classical_exact"),("learned_exact_evidence","shuffled_evidence"),("prediction_table","prior_raw")]:
        delta=[]
        for d in data.values():
            rows={(r["case"],r["policy"]):r for r in d["rows"] if r["mode"]==mode}
            delta.append(mean(int(rows[i,a]["program_exact"])-int(rows[i,b]["program_exact"]) for i in range(4)))
        if delta:out["paired"][mode+"_"+a+"_minus_"+b]={"mean_delta":mean(delta),"positive_seeds":sum(x>0 for x in delta),"negative_seeds":sum(x<0 for x in delta),"tie_seeds":sum(x==0 for x in delta)}
out["total_runner_seconds"]=sum(d["elapsed_seconds"] for d in data.values())
out["archive_build_seconds"]=sum(b["stats"]["seconds"] for d in data.values() for b in d["builds"])
out["archive_bytes_written"]=sum(b["stats"]["bytes"] for d in data.values() for b in d["builds"])
out["query_calls"]=sum(len(x["detail"].get("calls",[x])) for d in data.values() for x in d["calls"])
Path("wave-report").mkdir(exist_ok=True)
Path("wave-report/summary.json").write_text(json.dumps(out,indent=2))
lines=["# Run 28: correction as executable Working State",f"Completed seeds: {len(data)}/16","","| Condition | Exact programs | Coverage | Numerical checks correct |","|---|---:|---:|---:|"]
for k,v in sorted(out["summary"].items()):
    lines.append(f'| {k} | {v["program_exact"]}/{v["n"]} | {v["covered"]}/{v["n"]} | {v["holdout_correct"]}/{v["holdout_n"]} |')
lines+=["","The exact-evidence path receives externally evaluated candidate consistency masks; its result does not establish autonomous correction. Inference costs differ across policies. Subjective awareness is unverified."]
Path("wave-report/report.md").write_text("\n".join(lines)+"\n")
print("WAVE_RESULT",json.dumps(out),flush=True)
