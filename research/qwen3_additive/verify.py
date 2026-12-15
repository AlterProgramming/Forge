"""Score only after generation. Every response, including failures, is retained."""
import argparse
import json
import os
import resource
import time
from pathlib import Path

import torch
import clock
import wse
from engine import MODEL, MODES, SYSTEM, Qwen, Session, recovery, route

CASES = [
    ("arithmetic", "Calculate 38 + 47. Reply with the integer only.", "85"),
    ("ordering", "Lia finished before Rio. Tess finished after Rio. Who finished last? Only the name.", "Tess"),
    ("modulo", "What is the remainder when 73 is divided by 8? Output the integer only.", "1"),
    ("logic", "Every dor is blue. Nothing blue is square. Could a dor be square? Answer yes or no.", "no"),
    ("arithmetic", "Subtract 19 from 52. Return only the integer.", "33"),
    ("ordering", "Kit is taller than Mona but shorter than Val. Who is tallest? Only the name.", "Val"),
    ("modulo", "Find the remainder of 94 divided by 7. Give only the number.", "3"),
    ("logic", "Some wugs are red. All red things are round. Must at least one wug be round? Answer yes or no.", "yes"),
    ("arithmetic", "Multiply 6 by 8, then subtract 13. Respond with the integer only.", "35"),
    ("ordering", "Ola ran after Pat and before Vic. Who ran first? Just the name.", "Pat"),
    ("modulo", "What is 125 modulo 9? Return only the integer.", "8"),
    ("logic", "All rils are tiny. All tiny things are quiet. Are all rils quiet? Answer yes or no.", "yes"),
    ("arithmetic", "Add 17 to twice 14. Return only the integer.", "45"),
    ("ordering", "Ali arrived before Bea, but after Jin. Who arrived second? Just the name.", "Ali"),
    ("modulo", "Compute 57 modulo 11. Only the integer.", "2"),
    ("logic", "No pens are fruit. All pears are fruit. Can a pear be a pen? Answer yes or no.", "no"),
]


@torch.inference_mode()
def check(net):
    # Delayed delivery, private senders, and private receivers.
    visible = torch.ones(6, dtype=torch.bool)
    visible[2] = False
    old = torch.ones(6, 1024)
    history = [(10, visible, old), (17, visible, 2*old)]
    msg, edges = route(history, visible, [0]*6, torch.full((6, 2), 28), 3, 20)
    assert edges and all(e[1] == 10 and e[0] != 2 and e[2] != 2 for e in edges)
    assert msg[0, 0] == 1 and msg[2, 0] == 0
    with net.net.disable_adapter():
        ids = net.encode(SYSTEM, "Return only 3.")
        r = Session(net.net, "full").r
        wse.shared_bind(r, ids, False)
        dense = net.net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        cached = wse.cached_read(r, r.h0)
        error = float((cached-dense).abs().max())
        assert cached.argmax(-1).eq(dense.argmax()).all() and error < .01, error
        # Cached tail and uncached suffix must agree after a real update and append.
        s = Session(net.net, "full")
        token, a = s.step(ids)
        nxt = torch.cat((ids, torch.tensor([[token]])), dim=1)
        _, b = s.step(nxt)
        assert b["clock"] == a["clock"] + 105 == 463365210
        h = s.r.h0 + .05*s.r.s
        gap = float((wse.full_read(s.r, h)-wse.cached_read(s.r, h)).abs().max())
        assert gap < .01, gap
        assert any(e["edges"] for e in b["events"])
        assert all(edge[1] <= edge[3] < e["tick"] for e in b["events"] for edge in e["edges"])
        again = Session(net.net, "full").step(ids)
        assert again == (token, a)
        return dict(initial_max_error=error, continued_max_error=gap, replay=True)


def exact(row, gold):
    return bool(row and row["ended"] and row["text"].casefold() == str(gold).casefold())


def run(shard):
    torch.set_num_threads(2)
    start = time.perf_counter()
    net = Qwen()
    data = dict(model=MODEL, revision=net.net.config._commit_hash, adapter=net.sha,
                checkpoint=clock.digest, shard=shard, commit=os.getenv("GITHUB_SHA"),
                load_seconds=time.perf_counter()-start, checks=check(net), pairs=[], cases=[])
    print("GATE", json.dumps(data), flush=True)
    def save():
        data["wall_seconds"] = time.perf_counter()-start
        data["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        Path(f"trace-{shard}.json").write_text(json.dumps(data, allow_nan=False))
    for i, j in recovery.PAIRS[shard::4]:
        record = net.handoff(i, j)
        outputs = {mode: net.calculate(record, mode) for mode in ("calc", "base", "wse", "full")}
        valid = record["signal"] == recovery.A[i]+"|"+recovery.B[j] and record["values"] == [i, j]
        scores = {k: valid and exact(o, i+j) for k, o in outputs.items()}
        data["pairs"].append(dict(x=i, y=j, handoff=record, outputs=outputs, valid=valid, scores=scores))
        print("PAIR", i, j, valid, scores, flush=True)
        save()
    for n in range(shard, len(CASES), 4):
        family, prompt, answer = CASES[n]
        rows = {mode: net.generate(prompt, mode, limit=24) for mode in MODES}
        scores = {k: exact(o, answer) for k, o in rows.items()}
        data["cases"].append(dict(index=n, family=family, gold=answer, outputs=rows, scores=scores))
        print("CASE", n, json.dumps({k:o["text"] for k,o in rows.items()}), flush=True)
        save()
    print("SCORES", json.dumps({group:{k:sum(r["scores"][k] for r in data[group])
          for k in data[group][0]["scores"]} for group in ("pairs", "cases")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, choices=range(4), required=True)
    run(p.parse_args().shard)
