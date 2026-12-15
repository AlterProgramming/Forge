"""Read-only observation capture/replay qualification.
Exact same numeric observation function, candidate grid, snapshot boundaries.
Separate capture from evaluation; compare serial replay against three slot shards.
"""
import time
START=time.perf_counter()
import argparse, json, sys, math
from pathlib import Path
import torch
import rhythm_answer_availability as src
import rhythm_persistent_tick_session as ps
PROMPT="Amber, Micah, and Ahito ran 52 miles in total. Amber ran 8 miles. Micah ran 3.5 times what Amber ran. How many miles did Ahito run? Explain your reasoning."

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def capture():
    snapshots=[]
    # These probes are diagnostics only: original code never consumes their return.
    # Skip only construction and evaluation, not the scheduled invocation or state.
    original_probe=src.NumericProbe
    original_snapshot=src.numeric_snapshot
    def record(rings,probes,tick,offset,index):
        snapshots.append(dict(tick=tick,offset=offset,token_index=index,
                     states=[r.s[:,-1:].detach().cpu().clone() for r in rings]))
    try:
        src.NumericProbe=lambda *a: None
        src.numeric_snapshot=record
        sys.argv=[sys.argv[0],"--shard","1","--arm","rhythmic","--ticks-per-token","105","--tokens","24","--wall-cap","240"]
        src.main()
    finally:
        src.NumericProbe=original_probe;src.numeric_snapshot=original_snapshot
    report=json.loads((src.OUT/"report.json").read_text())
    assert len(snapshots)==report["probe_count"] and snapshots
    dest=Path("observation_capture");dest.mkdir(exist_ok=True)
    torch.save(dict(prompt=PROMPT,models=ps.MODELS,source_clock=report["source_clock"],snapshots=snapshots),dest/"states.pt")
    dump(dest/"capture.json",dict(ticks=report["native_ticks"],tokens=report["emitted_tokens"],
        observations=len(snapshots),positions=[{k:v for k,v in s.items() if k!="states"} for s in snapshots],
        probe_capture_seconds=report["probe_seconds"],recurrence_and_capture_seconds=report["seconds"],
        elapsed_seconds=time.perf_counter()-START,finish_reason=report["finish_reason"],
        diagnostic_only=True,source_clock=report["source_clock"]))
    print("OBS_CAPTURE", (dest/"capture.json").read_text(),flush=True)

@torch.inference_mode()
def replay(mode):
    torch.set_num_threads(2)
    data=torch.load("observation_capture/states.pt",map_location="cpu",weights_only=True)
    assert data["prompt"]==PROMPT and list(data["models"])==list(ps.MODELS)
    assert data["source_clock"]==int(ps.runtime["clock"])
    rings=[ps.Ring(ps.model,ps.tok,ps.layer,ps.MODELS[0],1001)]+[ps.load_small(n,1001+k) for k,n in enumerate(ps.MODELS[1:],1)]
    for k,r in enumerate(rings):
        r.index=k;src.bind_one(r,PROMPT)
    indices=list(range(len(src.SLOTS))) if mode=="serial" else [int(mode)]
    slots=list(src.SLOTS);gold=list(src.GOLD)
    src.SLOTS=[slots[i] for i in indices];src.GOLD=[gold[i] for i in indices]
    src.OUT=Path("observation_replay")/mode;src.OUT.mkdir(parents=True,exist_ok=True)
    probes=[[src.NumericProbe(r,slot) for slot in src.SLOTS] for r in rings]
    setup=time.perf_counter()-START
    rows=[];seconds=0
    for snap in data["snapshots"]:
        for r,s in zip(rings,snap["states"]):
            assert s.shape==r.s[:,-1:].shape and s.dtype==r.s.dtype
            r.s[:,-1:]=s
        t=time.perf_counter()
        rec=src.numeric_snapshot(rings,probes,snap["tick"],snap["offset"],snap["token_index"])
        seconds+=time.perf_counter()-t
        # numeric_snapshot labels slots by local index; recover original labels.
        for original,q in zip(indices,rec["quantities"]):
            q["slot"]=original
        rows.append(rec)
        dump(src.OUT/"rows.json",rows)
    dump(src.OUT/"timing.json",dict(mode=mode,observations=len(rows),slots=indices,setup_seconds=setup,
        probe_seconds=seconds,elapsed_seconds=time.perf_counter()-START))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["capture","serial","0","1","2"])
    a=p.parse_args()
    if a.mode=="capture":capture()
    else:replay(a.mode)
