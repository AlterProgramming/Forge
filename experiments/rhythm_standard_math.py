"""Bounded CPU smoke test of the existing collective generator on official test rows.
Not a reproduction of the published thinking-mode scores.
"""
import argparse,json,time,hashlib
from pathlib import Path
from standard_math import grade
from rhythm_whole_system import generate,Ring,load_small,model,tok,layer,MODELS,PROBES,cp,runtime
def main(shard,manifest,calibration,budget):
    root=Path(manifest);m=json.loads((root/"manifest.json").read_text())
    tasks=[]
    for name,v in m.items():
        path=root/(name+".jsonl")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==v["sha256"]
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        tasks.extend((name,i,rows[i]) for i in v["smoke_indices"])
    name,index,row=tasks[shard]
    cal=json.loads(Path(calibration).read_text())
    assert cal["models"]==MODELS and cal["probes"]==PROBES and cal["calibration_examples"]==25
    rings=[Ring(model,tok,layer,MODELS[0],1001)]+[load_small(n,1001+k) for k,n in enumerate(MODELS[1:],1)]
    prompt=row["problem"]+"\nReturn only your final mathematical answer within \\boxed{}."
    out=Path("standard_math_results");out.mkdir(exist_ok=True)
    record=dict(dataset=name,index=index,id=row["id"],subject=row["subject"],level=row["level"],gold=row["gold"],checkpoint_ticks=int(runtime["clock"]),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),protocol="cpu-smoke-greedy-nothink-box-only",max_tokens=budget,arms={})
    for mode in ("single","static","disconnected","connected"):
        started=time.perf_counter()
        a=generate(rings,mode,prompt,budget,cal)
        a.update(grade(a["output"],row["gold"]))
        a["seconds"]=time.perf_counter()-started
        record["arms"][mode]=a
        (out/"case.json").write_text(json.dumps(record,indent=2,allow_nan=False))
        print("MATH_CASE",json.dumps(dict(dataset=name,index=index,id=row["id"],mode=mode,output=a["output"],gold=row["gold"],correct=a["correct"],extracted=a["extracted"],grade_error=a["grade_error"],terminated=a["terminated"],emitted_tokens=a["emitted_tokens"],seconds=a["seconds"],sync=a["synchronization_max_error"])),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True);p.add_argument("--manifest",required=True);p.add_argument("--calibration",required=True);p.add_argument("--budget",type=int,default=24);a=p.parse_args();main(a.shard,a.manifest,a.calibration,a.budget)
