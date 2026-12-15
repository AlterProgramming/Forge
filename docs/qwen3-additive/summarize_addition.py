"""Check and summarize the 48 addition transfers from the four worker traces."""
import json
import sys
from pathlib import Path


def summarize(root):
    jobs = [json.loads(path.read_text()) for path in Path(root).rglob("transfer-*.json")]
    rows = sorted((r for d in jobs for r in d["records"]),key=lambda r:r["index"])
    assert len(jobs) == 4 and len({d['commit'] for d in jobs}) == 1
    assert [r["index"] for r in rows] == list(range(48))
    assert len({(min(r["x"],r["y"]),max(r["x"],r["y"])) for r in rows[16:]}) == 32
    answer = {"commit": jobs[0]["commit"], "valid_handoffs":sum(r["valid"] for r in rows[:16])}
    for name,items in (("protocol",rows[:16]), ("medium",rows[16:32]),
                       ("larger",rows[32:]), ("new",rows[16:])):
        answer[name] = {}
        for method in ("continue","trained","verbal"):
            exact = ended = success = 0
            seconds = 0.
            errors = []
            for r in items:
                pred = r["outputs"][method]
                target = str(r["x"]+r["y"])
                ok = bool(r["valid"] and pred and pred["answer"]==target)
                assert ok == r["scores"][method]
                if pred:
                    assert pred["ticks"] == len(pred["ids"])*105
                    assert pred["answer_adapter"] == (method=="trained")
                    if method == "continue":
                        operands = r["handoff"]["values"] if r["handoff"] else (r["x"],r["y"])
                        assert pred["prefix"] == f"{operands[0]} + {operands[1]} = "
                    seconds += pred["seconds"]
                    ended += pred["ended"]
                    exact += r["valid"] and pred["ended"] and pred["text"] == target
                if not ok:
                    errors.append(r["index"])
                success += ok
            answer[name][method] = dict(n=len(items), complete=ended, exact=exact,
                                        parsed_correct=success, failed=errors, seconds=round(seconds,3))
    return answer


if __name__=="__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
