"""Validate artifact coverage and report matched exact and relaxed results."""
import json
import re
import sys
from pathlib import Path


def compare(path):
    jobs = [json.loads(f.read_text()) for f in Path(path).rglob("evaluation-*.json")]
    assert sorted(x["shard"] for x in jobs) == list(range(8))
    assert len({x["weights"] for x in jobs}) == len({x["commit"] for x in jobs}) == 1
    summary = dict(commit=jobs[0]["commit"], weights=jobs[0]["weights"],
                   max_rss_kib=max(j["peak_kib"] for j in jobs),
                   worker_seconds=sum(j["seconds"] for j in jobs))
    for group,n in [("protocol",16),("unseen",40),("diagnostic",16)]:
        records = [r for j in jobs for r in j["records"] if r["group"] == group]
        assert sorted(r["index"] for r in records) == list(range(n))
        if group == "protocol":
            summary["valid_handoffs"] = sum(r["valid"] for r in records)
        for r in records:
            for mode,row in r["outputs"].items():
                assert r["scores"][mode] == bool(r["valid"] and row and row["ended"]
                        and row["text"].casefold() == r["truth"].casefold())
                if row and mode.endswith(("_full","_silent")):
                    assert len(row["ids"])*105 == row["ticks"]
        stats = summary[group] = {}
        for name in ["all"] + sorted({r["family"] for r in records}):
            sub = [r for r in records if name == "all" or r["family"] == name]
            stats[name] = dict(n=len(sub))
            for mode in sub[0]["outputs"]:
                valid = [r for r in sub if r["outputs"][mode]]
                completed = [r for r in valid if r["outputs"][mode]["ended"]]
                relaxed = 0
                for r in completed:
                    s = r["outputs"][mode]["text"].casefold().strip().rstrip(".")
                    if group == "protocol":
                        x,y = r["handoff"]["values"]
                        m = re.fullmatch(rf"{x}\s*\+\s*{y}\s*=\s*(\d+)",s)
                        if m:
                            s = m[1]
                    relaxed += r["valid"] and s == r["truth"].casefold()
                stats[name][mode] = dict(exact=sum(r["scores"][mode] for r in sub),
                    relaxed=relaxed, ended=len(completed),
                    seconds=round(sum(r["outputs"][mode]["seconds"] for r in valid),2),
                    full_wins=sum(r["scores"]["trained_full"] and not r["scores"][mode] for r in sub),
                    full_losses=sum(not r["scores"]["trained_full"] and r["scores"][mode] for r in sub))
    return summary


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1]),indent=2))
