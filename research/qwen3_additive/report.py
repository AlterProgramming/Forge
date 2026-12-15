"""Recompute paired scores and timing from the four Actions traces, stdlib only."""
import json
import statistics
import sys
from pathlib import Path


def score(output, answer):
    return bool(output and output["ended"] and output["text"].casefold() == str(answer).casefold())


def report(folder):
    data = [json.loads(p.read_text()) for p in Path(folder).rglob("trace-*.json")]
    assert sorted(d["shard"] for d in data) == list(range(4))
    data.sort(key=lambda d: d["shard"])
    report = {}
    for name in ("model", "revision", "commit", "adapter", "checkpoint"):
        values = {d[name] for d in data}
        assert len(values) == 1
        report[name] = values.pop()
    report["max_rss_KiB"] = max(d["peak_kib"] for d in data)
    report["wall_seconds_per_shard"] = [round(d["wall_seconds"], 2) for d in data]
    report["checks"] = [d["checks"] for d in data]
    for group in ("pairs", "cases"):
        rows = sum((d[group] for d in data), [])
        if group == "pairs":
            assert sorted((r["x"], r["y"]) for r in rows) == [
                (x, y) for x in range(8) for y in range(8) if (x+y) % 4 == 0]
            report["valid_handoffs"] = sum(r["valid"] for r in rows)
        else:
            assert sorted(r["index"] for r in rows) == list(range(16))
        stats = report[group] = {}
        for mode in rows[0]["outputs"]:
            answers = [r["outputs"][mode] for r in rows]
            for r, a in zip(rows, answers):
                ok = (r["valid"] and score(a, r["x"]+r["y"])) if group == "pairs" else score(a, r["gold"])
                assert ok == r["scores"][mode]
                if a:
                    assert a["ticks"] == len(a["trace"])*105
                    assert all(t["clock"] == 463365000+105*(i+1) for i,t in enumerate(a["trace"]))
            valid = [a for a in answers if a]
            stats[mode] = dict(correct=sum(r["scores"][mode] for r in rows),
                ended=sum(a["ended"] for a in valid),
                ticks=sum(a["ticks"] for a in valid),
                token_count=sum(len(a["ids"]) for a in valid),
                median_seconds=round(statistics.median(a["seconds"] for a in valid), 4) if valid else None,
                full_wins=sum(r["scores"]["full"] and not r["scores"][mode] for r in rows),
                full_losses=sum(not r["scores"]["full"] and r["scores"][mode] for r in rows))
    stats = report["message_test"] = dict(changed_text=0, changed_support=0, edges=0, cases=0)
    for row in rows:
        full, silent = [row["outputs"][mode] for mode in ("full", "silent")]
        stats["cases"] += 1
        stats["changed_text"] += full["text"] != silent["text"]
        stats["changed_support"] += full["trace"][0]["support"] != silent["trace"][0]["support"]
        stats["edges"] += sum(len(e["edges"]) for t in full["trace"] for e in t["events"])
    return report


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), indent=2, allow_nan=False))
