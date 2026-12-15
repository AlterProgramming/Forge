"""Matched free generation. No answer-based retries or corrections."""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import torch
from engine import Qwen, recovery, SYSTEM
from train import rows
from verify import CASES, exact

ADAPTER = Path(__file__).resolve().parents[2]/"models/qwen3-0.6b-answer-lora-v1"


def evaluate(shard):
    torch.set_num_threads(2)
    start = time.perf_counter()
    fit = json.loads((ADAPTER/"fit.json").read_text())
    sha = hashlib.sha256((ADAPTER/"adapter_model.safetensors").read_bytes()).hexdigest()
    assert sha == fit["sha256"]
    net = Qwen(ADAPTER)
    assert net.net.config._commit_hash == fit["base_revision"]
    assert net.sha == fit["communication_sha"]
    # Check every saved tensor actually made it into the expected module.
    from safetensors.torch import load_file
    named = dict(net.net.named_parameters())
    saved = load_file(str(ADAPTER/"adapter_model.safetensors"))
    for k,v in saved.items():
        assert torch.equal(v, named[k.replace(".weight", ".answer.weight")]), k
    train, val, test = rows()
    assert json.loads((ADAPTER/"splits.json").read_text()) == json.loads(json.dumps(
        dict(train=train,validation=val,test=test)))
    assert not ({r[2] for r in test} & {r[2] for r in train+val})
    data = dict(shard=shard, weights=sha, commit=os.getenv("GITHUB_SHA"),
                load_seconds=time.perf_counter()-start, records=[])
    print("RESTORED", data, flush=True)

    def save(group, family, index, truth, outputs, handoff=None, ok=True):
        scores = {k:ok and exact(v,truth) for k,v in outputs.items()}
        data["records"].append(dict(group=group, family=family, index=index, truth=truth,
                                    handoff=handoff, valid=ok, outputs=outputs, scores=scores))
        data["seconds"] = time.perf_counter()-start
        data["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        Path(f"evaluation-{shard}.json").write_text(json.dumps(data,allow_nan=False))
        print("CASE", group, family, index, truth, {k:v["text"] if v else None for k,v in outputs.items()},
              flush=True)

    for i in range(shard,len(recovery.PAIRS),8):
        x,y = recovery.PAIRS[i]
        rec = net.handoff(x,y)
        ok = rec["values"] == [x,y] and rec["signal"] == recovery.A[x]+"|"+recovery.B[y]
        outputs = {}
        for name, adapter in [("original",None),("trained",ADAPTER)]:
            net.answer_adapter = adapter
            for mode in ("base","full"):
                outputs[name+"_"+mode] = net.calculate(rec, mode)
            if rec["values"] is not None:
                a,b = rec["values"]
                outputs[name+"_verbal"] = net.generate(
                    f"How much is {a} plus {b}? Answer with a single numerical value.",
                    "base", 24, system=recovery.SYSTEM)
        save("protocol", "sum", i, str(x+y), outputs, rec, ok)

    for i in range(shard,len(test),8):
        family,system,prompt,answer = test[i]
        outputs = {}
        for name,adapter in [("original",None),("trained",ADAPTER)]:
            net.answer_adapter = adapter
            for mode in ("base","full"):
                outputs[name+"_"+mode] = net.generate(prompt,mode,8,system=system)
        save("unseen",family,i,answer,outputs)

    for i in range(shard,len(CASES),8):
        family,prompt,answer = CASES[i]
        outputs = {}
        for mode in ("base","full","silent"):
            outputs["trained_"+mode] = net.generate(prompt,mode,24,system=SYSTEM)
        save("diagnostic",family,i,answer,outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard",type=int,choices=range(8),required=True)
    evaluate(parser.parse_args().shard)
