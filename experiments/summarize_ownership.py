#!/usr/bin/env python3
"""Aggregate the ownership-scale matrix into a GitHub Actions job summary."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

OWNERS = ("r1", "pooled", "span16")
DATASETS = ("math500", "gsm8k")


def load_reports(root):
    rows, errors = [], []
    for path in sorted(root.glob("**/report.json")):
        try:
            row = json.loads(path.read_text())
            parent = path.parent.name
            m = re.fullmatch(r"ownership-report-(r1|pooled|span16)-(math500|gsm8k)-(\d+)", parent)
            if not m:
                errors.append(f"{path}: unexpected artifact directory name {parent!r}")
                continue
            owner, dataset, shard = m.groups()
            row["_owner"] = owner
            row["_dataset"] = str(row.get("dataset", dataset)).lower()
            row["_shard"] = int(row.get("shard", shard))
            row["_key"] = f"{row['_dataset']}/{row.get('case_id') or 'shard-' + shard}"
            rows.append(row)
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    return rows, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", type=Path)
    ap.add_argument("--expected-per-dataset", type=int, default=32)
    ap.add_argument("--jobs-file", type=Path)
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()

    rows, errors = load_reports(args.reports)
    by_owner = defaultdict(list)
    by_key = defaultdict(dict)
    for row in rows:
        owner = row["_owner"]
        by_owner[owner].append(row)
        by_key[row["_key"]][owner] = row

    expected = args.expected_per_dataset * len(DATASETS)
    matched_keys = sorted(k for k, vals in by_key.items() if all(o in vals for o in OWNERS))
    exclusive = {o: [] for o in OWNERS}
    solved_counts = defaultdict(int)
    for key in matched_keys:
        solved = [o for o in OWNERS if bool(by_key[key][o].get("correct"))]
        for o in solved:
            solved_counts[o] += 1
        if len(solved) == 1:
            exclusive[solved[0]].append((key, by_key[key][solved[0]].get("gold", "")))

    job_rows = []
    if args.jobs_file and args.jobs_file.exists():
        for line in args.jobs_file.read_text().splitlines():
            if line.strip():
                try:
                    job_rows.append(json.loads(line))
                except json.JSONDecodeError:
                    errors.append("Could not parse one job-status API record.")
    failed_jobs = [j for j in job_rows if j.get("conclusion") not in (None, "success", "skipped")]
    incomplete_jobs = [j for j in job_rows if j.get("conclusion") is None]

    lines = [
        "# Ownership-scale aggregate",
        "",
        f"Expected **{expected * len(OWNERS)}** matrix jobs ({expected} cases per method). "
        f"Found **{len(rows)}** readable result reports; **{len(matched_keys)}** case IDs have results from all three methods.",
        "",
        "## Overall by method",
        "",
        "| Method | Reports / expected | Correct | Accuracy | EOS finish | Mean emitted tokens | Mean native ticks | Mean layer calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for owner in OWNERS:
        vals = by_owner[owner]
        n = len(vals)
        correct = sum(bool(v.get("correct")) for v in vals)
        eos = sum(v.get("finish_reason") == "eos" or v.get("terminated") is True for v in vals)

        def mean(field):
            xs = [float(v[field]) for v in vals if isinstance(v.get(field), (int, float))]
            return f"{sum(xs) / len(xs):.1f}" if xs else "—"

        if n:
            lines.append(f"| {owner} | {n}/{expected} | {correct}/{n} | {100*correct/n:.1f}% | "
                         f"{eos}/{n} ({100*eos/n:.1f}%) | {mean('emitted_tokens')} | "
                         f"{mean('native_ticks')} | {mean('layer_calls')} |")
        else:
            lines.append(f"| {owner} | 0/{expected} | 0/0 | — | 0/0 | — | — | — |")

    lines += [
        "",
        "## By dataset",
        "",
        "| Dataset | Method | Reports / expected | Correct | Accuracy |",
        "|---|---|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for owner in OWNERS:
            vals = [r for r in by_owner[owner] if r["_dataset"] == dataset]
            correct = sum(bool(v.get("correct")) for v in vals)
            n = len(vals)
            if n:
                lines.append(f"| {dataset} | {owner} | {n}/{args.expected_per_dataset} | {correct}/{n} | "
                             f"{100*correct/n:.1f}% |")
            else:
                lines.append(f"| {dataset} | {owner} | 0/{args.expected_per_dataset} | 0/0 | — |")

    lines += [
        "",
        "## Matched cases and exclusive solves",
        "",
        f"Matched denominator: **{len(matched_keys)}** cases with a report from every method. "
        "Exclusive solve means exactly one method was correct on that same case.",
        "",
        "| Method | Correct on matched cases | Exclusive solves | Exclusive case IDs (gold answer) |",
        "|---|---:|---:|---|",
    ]
    for owner in OWNERS:
        solved = solved_counts[owner]
        cases = exclusive[owner]
        rendered = "<br>".join(f"{k} ({g})" for k, g in cases) if cases else "—"
        lines.append(f"| {owner} | {solved}/{len(matched_keys)} | {len(cases)} | {rendered} |")

    lines += ["", "## Missing or failed work", ""]
    report_keys = {(r["_owner"], r["_dataset"], r["_shard"]) for r in rows}
    missing = []
    for owner in OWNERS:
        for dataset in DATASETS:
            for shard in range(args.expected_per_dataset):
                if (owner, dataset, shard) not in report_keys:
                    missing.append(f"{owner}/{dataset}/{shard}")
    lines.append(f"Missing reports: **{len(missing)}** / {expected*len(OWNERS)}.")
    if missing:
        lines.append("")
        lines.append(", ".join(f"**{x}**" for x in missing))
    lines.append(f"Failed/cancelled matrix jobs reported by GitHub: **{len(failed_jobs)}**; "
                 f"still incomplete: **{len(incomplete_jobs)}**.")
    if failed_jobs:
        lines += [""] + [f"- {j.get('name', 'unnamed job')}: {j.get('conclusion')}" for j in failed_jobs]
    if incomplete_jobs:
        lines += [""] + [f"- {j.get('name', 'unnamed job')}: {j.get('status')}" for j in incomplete_jobs]
    if errors:
        lines += ["", "Report parsing issues:", *[f"- {e}" for e in errors]]

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text("\n".join(lines) + "\n")

    out = Path("aggregate_results")
    out.mkdir(exist_ok=True)
    (out / "aggregate.json").write_text(json.dumps({
        "expected_per_method": expected,
        "reports": len(rows),
        "matched_case_ids": matched_keys,
        "methods": {
            o: {
                "reports": len(by_owner[o]),
                "correct": sum(bool(v.get("correct")) for v in by_owner[o]),
                "exclusive_solves": [k for k, _ in exclusive[o]],
            } for o in OWNERS
        },
        "missing": missing,
        "failed_jobs": failed_jobs,
        "incomplete_jobs": incomplete_jobs,
        "parse_errors": errors,
    }, indent=2) + "\n")
    with (out / "aggregate.csv").open("w", newline="") as f:
        fields = ["owner", "dataset", "shard", "case_id", "correct", "finish_reason",
                  "emitted_tokens", "native_ticks", "layer_calls", "seconds", "gold", "output"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["_owner"], x["_dataset"], x["_shard"])):
            w.writerow({"owner": r["_owner"], "dataset": r["_dataset"], "shard": r["_shard"],
                        **{k: r.get(k) for k in fields if k in r}})


if __name__ == "__main__":
    main()
