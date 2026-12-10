import csv,glob,json,os,statistics
from pathlib import Path

HISTORY = """# Compact computational state in frozen Qwen3-0.6B

## Research question

Can a frozen language model retain and reuse its historical computation with substantially less sequence-dependent storage, without relying on future queries or changing its weights? Can the model subsequently choose and combine stored information at runtime?

This report is generated from the completed final-wave artifacts and a manually transcribed summary of verified earlier GitHub Actions logs. It distinguishes persistent storage, tracked temporary tensors, total process RSS, exact finite continuation, task accuracy and the ability to choose information. It is not a claim of universal equivalence or a new trained model.

## Evidence accumulated before the final wave

| Investigation | Measured outcome | Important limitation |
|---|---|---|
| Direct synthetic KV fitting | 2x and 10x tests failed to reproduce full held-out continuations | Fitting historical or future queries is not evidence of general equivalence |
| Lossless factorization / byte compression | All 672 tested key and 672 value head matrices had numerical rank 128 at relative 1e-5; lossless byte shuffle reduced bytes by about 14.4% | Low-rank truncation changed outputs |
| Reconstruction wave 1 | 16/16 exact finite continuations; 2 strict tests bitwise equal; 10x+ persistent reduction on every test; fastest 11x slower | Replayed historical positions, not fewer attention positions |
| Reconstruction wave 2 | 6-bit stored layer inputs plus verification: 128/128 at 10.61x persistent reduction, 4.09x slowdown; long test 256/256 at 10.62x, 7.12x slowdown | Full temporary draft cache could exceed dense cache size |
| Temporary-memory audit | 10/10 exact 128-token continuations; streamed algorithm test 32.81 MB tracked peak vs 112.39 MB original cache; 7.02x slowdown | Tracked tensors are not full process RSS |
| Waves 3 and 4 | 16/16 exact 128-token continuations; 4-bit storage 15.61x, algorithm peak 28.03 MB; fastest partial retention about 5.17x slower | Same two reasoning trajectories; no universal guarantee |
| Application ladder | 44/44 turns and 229/229 generated tokens agreed with ordinary Qwen; strict task accuracy 18/44 for both (20/44 if valid JSON code fences are accepted; corrected from earlier misaggregation); 22/22 byte-identical save/restore events | In-process reload, not proven independent-process restart; restored branches duplicated shared state |
| Runtime context | 100,034 independently processed positions in 1.470 GB on disk vs 22.945 GB FP32 KV equivalent (15.60x); 12/18 correct unrestricted first tokens, 14/18 forced choices | Full 64K/100K greedy answers failed; no continuous 100K baseline |
| Runtime selective loading | 7/8 unrestricted answers correct from a 100K library; selected documents given by test harness | No autonomous discovery; one adaptive test never expanded |

Historical sources:
- [Synthetic fitting](https://github.com/AlterProgramming/Forge/actions/runs/48387291727)
- [Factorization](https://github.com/AlterProgramming/Forge/actions/runs/48442156858)
- [Reconstruction wave 1, longest test](https://github.com/AlterProgramming/Forge/actions/runs/48465345256)
- [Wave 2](https://github.com/AlterProgramming/Forge/actions/runs/48472792611)
- [Temporary-memory audit](https://github.com/AlterProgramming/Forge/actions/runs/48474322253)
- [Wave 3](https://github.com/AlterProgramming/Forge/actions/runs/48478612134)
- [Wave 4](https://github.com/AlterProgramming/Forge/actions/runs/48478615858)
- [Application ladder](https://github.com/AlterProgramming/Forge/actions/runs/48486347314)
- [Runtime context wave](https://github.com/AlterProgramming/Forge/actions/runs/48495797169)

### Repeated queries on stored continuous context

| Historical positions | Archive query | Rebuild from text | Ratio |
|---:|---:|---:|---:|
| 8,192 | 8.22 s | 91.33 s | 11.1x |
| 16,384 | 14.11 s | 275.38 s | 19.5x |
| 32,000 | 37.93 s | 1,269.62 s | 33.5x |

The reference rebuilt layers in chunks on CPU. This is not a comparison against an already populated dense KV cache or an optimized production inference engine. Archive creation was separately expensive. Four-bit and six-bit stored inputs are approximate, and the archive-only query path is not the exact verification path used in the earlier continuation experiments.

### Mechanism

Store token IDs and packed normalized historical layer inputs. At query time, reconstruct one block's keys and values by applying the frozen projections and position rotation, accumulate attention with numerically stable running softmax statistics, and discard the block. The earlier exact verifier instead reconstructed historical state from the original token history, using the compact state to propose several tokens before checking them. These are different execution modes. Independent document states omit cross-document dependencies; combining them is not mathematically identical to processing a concatenated history.

## Final-wave protocol

Four matched synthetic tasks, four document-loading policies per task, four questions per execution. Documents are created before the questions and encoded independently. The same corpus and question set are used across policies within a task. The catalog contains titles, not answers. The lexical control chooses two titles by word overlap; the fixed Qwen control ranks document choices once and selects two; the adaptive controller chooses up to four documents sequentially and may select STOP after the first; the oracle gets the required documents from ground truth and is a diagnostic, not a deployed capability. Routing and final choices use constrained single-letter logits; raw greedy correctness is measured separately. Every final answer also has a same-selected-document, same-order FP32 text-rebuild reference. All four tasks use approximately 100K stored token positions, including matched unrelated documents; the final task includes explicitly unestablished facts. No weight training or future question conditioning of the archives occurs.

"""

def fmt(x):return f"{x:.2f}"
def ratio(a,b):return a/b if b else 0
def sumk(rows,k):return sum(r.get(k,0) for r in rows)
files=sorted(glob.glob("results/**/kv-final-*.json",recursive=True))
rows={}
for f in files:
    r=json.loads(Path(f).read_text());rows[r["pass_id"]]=r
rs=[rows[k] for k in sorted(rows)]
out=[HISTORY,"## Final-wave measured results\n",f"Result files available: **{len(rs)}/16**. Missing passes: {', '.join(str(i) for i in range(1,17) if i not in rows) or 'none'}. Missing files are not counted as successes or as zero-accuracy observations.\n"]
out.append("| Pass | Task | Policy | Correct / n | Greedy correct | Evidence complete | FP32 reference correct | Choice matches | Mean docs | Mean query s | Storage ratio |\n|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rs:
    out.append("| {pass_id} | {scenario} | {policy} | {correct}/{queries} | {greedy_correct} | {evidence_complete} | {reference_correct} | {choice_matches} | {mean_documents:.2f} | {mean_query_seconds:.2f} | {storage_ratio:.2f}x |".format(**r))
out.append("\n### Policy totals\n")
out.append("| Policy | Questions | Correct | Evidence complete | Raw greedy correct | Unknown correct | Mean docs | Mean query s |\n|---|---:|---:|---:|---:|---:|---:|---:|")
for policy in ["lexical_fixed","qwen_fixed","qwen_adaptive","oracle"]:
    s=[r for r in rs if r["policy"]==policy];n=sumk(s,"queries")
    if not n:continue
    out.append(f"| {policy} | {n} | {sumk(s,'correct')}/{n} | {sumk(s,'evidence_complete')}/{n} | {sumk(s,'greedy_correct')}/{n} | {sumk(s,'unknown_correct')}/{sumk(s,'unknown_queries')} | {sum(r['mean_documents']*r['queries'] for r in s)/n:.2f} | {sum(r['mean_query_seconds']*r['queries'] for r in s)/n:.2f} |")
out.append("\n### Matched adaptive versus fixed comparisons\n")
for scenario in ["direct","linked","revision","large_library_unknown"]:
    by={r["policy"]:r for r in rs if r["scenario"]==scenario}
    if "qwen_adaptive" not in by:continue
    a=by["qwen_adaptive"]
    out.append(f"- **{scenario}:** adaptive {a['correct']}/{a['queries']} correct, {a['evidence_complete']}/{a['queries']} evidence-complete, {a['model_stops']} model-selected stops, {a['mean_documents']:.2f} documents per question.")
    for k in ("lexical_fixed","qwen_fixed","oracle"):
        if k in by:
            b=by[k];out.append(f"  - Compared with {k}: accuracy difference {ratio(a['correct'],a['queries'])-ratio(b['correct'],b['queries']):+.2f}; evidence-completion difference {ratio(a['evidence_complete'],a['queries'])-ratio(b['evidence_complete'],b['queries']):+.2f}; query time difference {a['mean_query_seconds']-b['mean_query_seconds']:+.2f} s.")
out.append("\n### Errors and evidence\n")
for r in rs:
    for x in r["results"]:
        if not x["answer"]["correct"] or not x["evidence_complete"] or not x["choice_equal"]:
            out.append(f"- Pass {r['pass_id']}, question {x['index']+1}: {x['task']['question']} Expected {x['task']['expected']} ({x['task']['expected_text']}); archive {x['answer']['choice']}; FP32 selected-text reference {x['reference_answer']['choice']}; evidence complete: {x['evidence_complete']}; selected: {', '.join(x['selected_titles'])}.")
out.append("\n## Interpretation and usage boundaries\n")
if rs:
    n=sumk(rs,"queries")
    out.append(f"The final wave produced {n} question observations (matched across policies, not independent samples). Constrained correct: {sumk(rs,'correct')}/{n}; raw greedy correct: {sumk(rs,'greedy_correct')}/{n}. Evidence completion: {sumk(rs,'evidence_complete')}/{n}; same-selected-text first-token matches: {sumk(rs,'first_token_matches')}/{n}. The oracle is included in these descriptive totals, so they are not a measure of autonomous deployment performance.")
    a=[r for r in rs if r["policy"]=="qwen_adaptive"];f=[r for r in rs if r["policy"]=="qwen_fixed"];l=[r for r in rs if r["policy"]=="lexical_fixed"]
    matched=[r["scenario"] for r in a if any(t["scenario"]==r["scenario"] for t in f) and any(t["scenario"]==r["scenario"] for t in l)]
    if matched:
        aa=[r for r in a if r["scenario"] in matched];ff=[r for r in f if r["scenario"] in matched];ll=[r for r in l if r["scenario"] in matched]
        ac=ratio(sumk(aa,"correct"),sumk(aa,"queries"));fc=ratio(sumk(ff,"correct"),sumk(ff,"queries"));lc=ratio(sumk(ll,"correct"),sumk(ll,"queries"))
        out.append(f"On the {len(matched)} fully matched non-oracle scenarios, adaptive constrained accuracy was {ac:.1%}, fixed Qwen {fc:.1%}, and lexical {lc:.1%}. {'Adaptive loading led both controls on this small suite.' if ac>max(fc,lc) else 'Adaptive loading did not beat both controls on this small suite.'} This is a descriptive result, not a statistically established improvement.")
out.extend(["The reusable implementation is an experimental archive reader and a bounded controller. A conservative application can retain immutable document archives, use a simple title index or a stronger externally validated search system, load selected blocks at runtime, and compare output to a reliable source when correctness matters. Do not treat the archive as a universally exact substitute for dense KV. Do not treat constrained answer scores as unconstrained generation ability. A useful working memory library is not the same as a continuous native context window. The final tests use synthetic tasks, one small frozen model, CPU runners, four questions per scenario, and catalog titles that may make routing easier than real-world documents. Timing varies across runners, and peak tracked tensors exclude opaque allocations. No further wave is requested.","\n## Reproduction\n","Repository: AlterProgramming/Forge, branch research/qwen-final-adaptive-context. Run: python -u experiments/qwen_final_adaptive_context.py --pass-id N (N=1..16), with torch 2.6.0 CPU, transformers 4.51.3, scipy 1.15.3. Use the final workflow artifacts for all per-question results. The report compiler is deterministic and needs no model download."])
Path("report").mkdir(exist_ok=True)
Path("report/Qwen-Compact-State-Final-Report.md").write_text("\n".join(out)+"\n")
Path("report/final-wave-results.json").write_text(json.dumps(rs,indent=2))
with open("report/final-wave-summary.csv","w",newline="") as f:
    fields=["pass_id","scenario","policy","queries","correct","greedy_correct","reference_correct","evidence_complete","choice_matches","first_token_matches","unknown_queries","unknown_correct","model_stops","mean_documents","mean_query_seconds","mean_reference_seconds","mean_final_read_seconds","library_positions","archive_bytes","storage_ratio","archive_build_seconds","mean_disk_bytes_read","peak_named_work_bytes","process_peak_rss_kib"]
    w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rs)
print("REPORT "+json.dumps(dict(results=len(rs),missing=[i for i in range(1,17) if i not in rows],questions=sumk(rs,"queries"),correct=sumk(rs,"correct"),path="report/Qwen-Compact-State-Final-Report.md")))
