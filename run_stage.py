#!/usr/bin/env python3
"""Run unchanged trainer to an absolute stage target; verify, summarize and save state."""
import argparse, json, pathlib, subprocess, sys, hashlib, csv, math
import torch
import numpy as np
from org_advance import verify, TARGET
p=argparse.ArgumentParser()
p.add_argument("--target",type=int,required=True)
a=p.parse_args()
assert 567000 <= a.target <= TARGET
root=pathlib.Path(__file__).resolve().parent
cp=root/"run/checkpoint.pt"
def checked():
    q=torch.load(cp,map_location="cpu",weights_only=True)
    src=torch.load(root/"inherited_core.pt",map_location="cpu",weights_only=True)
    with np.load(root/"dataset.npz") as d:
        verify(q,src,{k:d[k] for k in d.files})
    assert q["metrics"]["ticks"]==q["runtime"]["clock"]
    assert q["metrics"]["step"]==q["step"]
    return q
q=checked()
start=q["step"]
assert start<=a.target
if start<a.target:
    subprocess.run([sys.executable,"-u",str(root/"org_advance.py"),"--steps",str(a.target-start)],check=True,cwd=root)
q=checked()
assert q["step"]==a.target and q["runtime"]["clock"]==105*a.target
out=root/"run"
(out/"verified.json").write_text(json.dumps(q["metrics"],indent=2)+"\n")
with (out/"state.csv").open("w") as f:
    w=csv.writer(f); w.writerow(["region","s1","s2","s3","s4"])
    for i,row in enumerate(q["runtime"]["s"].reshape(6,4).tolist(),1):w.writerow([i,*row])
rows=[json.loads(l) for l in (out/"log.jsonl").read_text().splitlines() if l.strip()]
rows=[r for r in rows if r.get("online") and r["step"]<=q["step"]]
comparable=[r for r in rows if r["online"]["count"]==1000]
summary=dict(start_step=start,final_step=q["step"],ticks=q["runtime"]["clock"],checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),coverage=q["metrics"]["coverage"],latest=q["metrics"],lifetime_records=dict(min_bce=min(r["online"]["bce"] for r in comparable),max_online=max(r["online"]["exact"] for r in comparable),max_eval={k:max(r["eval"][k]["exact"] for r in rows) for k in ("unseen_divisors","larger_n","larger_m","seen_pairs")}),target_reached=q["step"]==TARGET)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary),flush=True)
