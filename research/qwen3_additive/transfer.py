"""Second reserved set for the specified addition-only interface."""
import argparse
import json
import random
import re
import os
from pathlib import Path

import torch
from addition import ADAPTER, METHODS, Qwen, recovery, solve


def fresh():
    splits = json.loads((ADAPTER/"splits.json").read_text())
    seen = {(38,47),(47,38)}
    for rows in splits.values():
        for family,system,q,a in rows:
            if family in ("sum","large"):
                x,y = map(int,re.findall("[0-9]+",q))
                seen.update([(x,y),(y,x)])
    rng = random.Random(150612)
    for name,lo,hi in [("medium",12,29),("larger",30,99)]:
        i = 0
        while i<16:
            x,y = rng.randint(lo,hi),rng.randint(lo,hi)
            if (x,y) not in seen:
                seen.update([(x,y),(y,x)])
                yield name,x,y
                i += 1


def run(shard):
    torch.set_num_threads(2)
    net = Qwen(ADAPTER)
    records = []
    inputs = [("protocol",x,y) for x,y in recovery.PAIRS]+list(fresh())
    assert len(inputs)==48
    for i in range(shard,len(inputs),4):
        family,x,y = inputs[i]
        handoff = net.handoff(x,y) if family=="protocol" else None
        values = handoff["values"] if handoff else [x,y]
        outputs = {k:solve(net,*values,k) if values else None for k in METHODS}
        valid = not handoff or (handoff["signal"]==recovery.A[x]+"|"+recovery.B[y] and values==[x,y])
        scores = {k:bool(valid and o and o["answer"]==str(x+y)) for k,o in outputs.items()}
        records.append(dict(index=i,group=family,x=x,y=y,handoff=handoff,valid=valid,
                            outputs=outputs,scores=scores))
        print("ADD", i, family, scores, flush=True)
        Path(f"transfer-{shard}.json").write_text(json.dumps(dict(
            commit=os.getenv("GITHUB_SHA"),records=records),allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=int,choices=range(4),required=True)
    run(p.parse_args().shard)
