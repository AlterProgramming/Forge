# Computational Tick Lineage

[Read the paper](../computational-tick-lineage.md) · [Open the PDF](../computational-tick-lineage.pdf) · [Previous draft and its addendum](https://github.com/AlterProgramming/Forge/blob/d60f3a3645b09c257c5110b57dbae5cb8ac466f4/research/papers/computational-tick-lineage.md)

This directory accompanies working paper 0.2. It preserves the measurements used for the paper and distinguishes the original experiments from subsequent analysis of the archived states. The 384 paired trajectories cover 645,120 paired ticks.

## Reproduce the tables and figures offline

The compact data are included here. The checks require NumPy and pandas. Figure generation also needs Matplotlib. The analysis used Python 3.12 and the versions in [requirements.txt](requirements.txt). After installing those dependencies, run the following commands from this directory.

```
python3 verify.py
python3 figures.py
```

The first command recomputes event order, conditional medians, distance thresholds, regional growth counts, one-tick replay distances, decoded answer changes, training overlap and loss contrasts. It also checks the two cases illustrated in Figures 1 and 4. The second regenerates the four plots in PDF and PNG formats. To regenerate the paper from the Markdown, run `python3 make_pdf.py` with XeLaTeX, Latin Modern Math, Lato and P052 or TeX Gyre Pagella installed. The checked PDF used P052.

## Rebuild from the original inputs

The [manifest](manifest.json) records each of the 24 GitHub Actions archives by name, numeric ID, SHA-256 digest, size, run and exact commit. The unmodified [native workflow](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/.github/workflows/modulo-tick-lineage.yml) contains the original training archive identifiers, SHA-256 checks and runtime dependencies. For a complete extraction from the original output archives, use a fresh checkout with access to Actions artifacts and an authenticated GitHub CLI.

```
python3 acquire.py /tmp/forge-lineage-archives
python3 extract.py /tmp/forge-lineage-archives
python3 assay.py /tmp/forge-lineage-archives
python3 verify.py
python3 figures.py
```

`acquire.py` combines the ten seed parts from this checkout, then downloads the two checkpoint archives and the result archives. All inputs are checked against fixed SHA-256 digests. If files have expired, supply verified copies under the same names. Extraction and the post hoc assay rewrite the compact data in this directory. The original checkpoint archives and full trajectory archives are external dependencies for that step. The included data suffice for the offline checks and figures.

| Evidence | Native source | Rows | What the original job measured |
|:---|:---|---:|:---|
| [E1](https://github.com/AlterProgramming/Forge/actions/runs/49428323270) | [tick_lineage.py](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/tick_lineage.py) | 384 | State pairs, route IDs and two read indices per region per tick |
| [E2](https://github.com/AlterProgramming/Forge/actions/runs/49422163998) | [temporal_specificity.py](https://github.com/AlterProgramming/Forge/blob/9bcea623e1c5cb7d703efdb4c01d6373985c72a0/temporal_specificity.py) | 2,688 | Crossed remainder comparisons |
| [E3](https://github.com/AlterProgramming/Forge/actions/runs/49420848656) | [temporal_yield.py](https://github.com/AlterProgramming/Forge/blob/c9800516f230c2e8f1ec060d107a6d3c83bf272f/temporal_yield.py) | 3,072 | Matched-order, unrelated and reset comparisons |

The [initial failed run](https://github.com/AlterProgramming/Forge/actions/runs/49427979525) is excluded. [The correction](https://github.com/AlterProgramming/Forge/commit/253f540f6a8b361f709d45bc459b0bf138b56511) renamed diagnostic variables. E1 used Python 3.13.5, CPU PyTorch 2.10.0, NumPy 2.3.5, Numba 0.65.1 and llvmlite 0.47.0. In the native job, repeated baseline states, choices, indices and router probabilities matched bitwise. Those control traces were compared by the job before archiving. They are not independent replicates.

## Measurement guide

The zero-based row of [pairs.csv](data/pairs.csv) is the foreign key `pair` in the other E1 tables. Preserve the row order. `cp` is the checkpoint's training clock in ticks. A is 651,000,000 and B is 632,730,000. Cases are zero-based and regions are one-based. `amp` is blank for natural histories. Each local starting condition has five amplitudes with one shared direction. All suffix ticks are one-based. A blank first-event field means no event was observed by tick 1,680.

| Quantity | Definition and units | Evidence and boundary |
|:---|:---|:---|
| State distance | Euclidean distance over 24 public coordinates, in state units. `d0` is the realized initial norm. `peak` uses ticks 1 through 1,680. | [Compact tick series](data/ticks) include the total norm at every tick. They do not expose the full recurrent state. |
| Attenuation and growth | `gain` is the maximum post-boundary distance divided by `d0`. `end` is the final distance. | No ratio is formed from a zero trough. [Zero window](data/zero_window.npz) contains the first 35 ticks for pair 307, including routes and indices. |
| Dispersion and direction | `H1` through `H1680` are normalized entropy at selected ticks. `cosine` averages adjacent directions for nonzero norms. Both are dimensionless. | A zero total norm has undefined entropy. In B at the smallest scale, tick 21 has 31 defined values with mean 0.81256. The old zero-filled mean was 0.7872. |
| Local growth during contraction | A step qualifies when the total norm falls and any regional norm rises. Both absolute changes must exceed the given threshold. | In each tick file, `movement` has axes threshold, pair, transition. Thresholds are 0, 0.00001, 0.001, 0.01. Index 0 along the last axis compares ticks 1 and 2. |
| Choice displacement | `nR` counts differing routes and `nH` counts differing neighbor slots. `tR` and `tH` are the first mismatch ticks. Within a block both copies use the same offset. | In tick files the counts are per tick. In the CSV they are totals. `R4R:23>24` means that region 4 read its right neighbor at lag 23 in baseline and lag 24 in the alternative. |
| Receiver share | Fraction of squared distance at the first mismatch held by all regions with a changed read. | [Receiver table](data/receivers.csv). Pair 47 is the exception to receiver dominance. |
| Native throughput | Executed ordinary ticks divided by elapsed seconds. | [Job metadata](data/jobs.csv). Initialization, trace analysis and compression are outside the ordinary timer. |
| Phase dependence and interaction | Phase-stratified mismatch times and a four-condition finite difference, respectively. | No phase-shift experiment or joint perturbation was conducted. C1 and C4 remain open. |

## Retrospective analyses

**One-tick replay.** [assay.py](assay.py) uses archived public states as inputs to each evaluated update. The shared input generator begins at zero in this reconstruction. Its unobserved initial contribution decreases by a factor of two at each refresh. The analysis includes every local first-index mismatch later than tick 420. For each of the 23 pairs, the two original updates are evaluated again with the partner's selected history indices and the recipient's own buffer values. All other input coordinates are held fixed. Float64 evaluation of this single update differs slightly from the float32 native recurrence. The replay does not advance an edited trajectory to the end of the suffix.

The [replay data](data/replay.csv) follow the same row order as the [replay inputs and outputs](data/replay_inputs.npz). Within those files only, A and B refer to the two copies, baseline and perturbed. The `cp` key from the pair table identifies the checkpoint. `replay` compares both unconstrained reconstructions. `restored_B` compares reconstructed baseline with the perturbed copy using baseline indices. `transplanted_A` measures the reverse. `err_A` and `err_B` quantify distance from the corresponding archived state. Components 14 through 21 of each 26-vector, indexed from zero, hold the delayed messages. The verification checks that only those coordinates can change.

**Answers.** The [readout table](data/readout.csv) contains all 6,144 paired block endpoints. [Input checks](data/input_checks.csv) cover each of the 64 local baseline suffixes once, at all 16 endpoints. The assay reconstructs all draws using the exact original NumPy version, including two initial instrumentation draws. It applies the original ten-bit readout to archived endpoint states, decodes positive logits as set bits and compares with the full dividend modulo the divisor. `min_margin` is the smallest absolute logit across the two copies. The changed-digit control modifies the lowest base-four dividend digit at the endpoint, retaining the original generator contribution. It tests agreement with the reconstructed inputs. Three of the 512 suffix positions have dividends above 1,023. Exact training membership refers only to the supplied 4,096-pair array.

**Loss controls.** [Specificity](data/specificity.csv) and [ordering](data/ordering.csv) retain individual repeated conditions. `age` counts 105-tick distractor blocks. `dose` counts related examples. All loss contrasts are oriented so positive is beneficial. Each checkpoint's means weight rows equally. A single matched query may occur in multiple conditions. Neither ticks nor conditions are treated as independent trials.

## Cases worth retaining

| Pair | Record | Counterexample or observation |
|---:|:---|:---|
| 271 | B, seed 832, case 5, norm 0.000001 | First changed index at 305, route at 376, answer at 630. The peak occurred at 867. |
| 307 | B, seed 833, case 3, norm 0.000001 | Nine identical public vectors followed by renewed separation with unchanged choices. |
| 47 | A, seed 831, case 7, norm 0.01 | The first receiver accounted for only 8.2% of the squared difference. |
| 322 and 323 | B, seed 833, case 5, norms 0.001 and 0.01 | The two corrections were repeats of the same problem at tick 1,260. |

Future records should retain the intervention, checkpoint, seed, case, units, numerical precision, conditions, counterexamples, trace location and code revision. Preserve earlier definitions when a statistic changes.
