# Six Qwen regions with depth feedback and an editable response

These are frozen inference tests on an isolated research branch. They extend the six-region WSE used in [the donor comparison](https://github.com/AlterProgramming/Forge/actions/runs/50533911391). No earlier checkpoint, continuation branch or weights were modified.

## Verified results

| Archived condition | Writer, first run | Writer, second run | Review, first run | Review, second run |
|---|---:|---:|---:|---:|
| No additional communication | 3/13 | 3/13 | 5/13 | 5/13 |
| 10% same depth | 6/13 | 5/13 | 7/13 | 7/13 |
| 10% only at block 21 | — | 3/13 | — | 5/13 |
| 10% at blocks 21–27 | — | 5/13 | — | 7/13 |
| 10% coordinate scramble | — | 3/13 | — | 5/13 |
| 10% noise control | — | 3/13 | — | 5/13 |
| 2.5% exchange plus delayed feedback | 4/13 | 4/13 | 6/13 | 7/13 |

Ordinary decoding on these prefixes and the mean probability pool without the added exchange each got 7/13 in both runs. On the rose digit, the initial run moved the target from rank 4 at 1.005% to rank 1 at 45.949% with 10% exchange. That decision and the intercept count repeated. The fuel digit failed to repeat. The two batches had different sizes and ran on different CPU workers. The cause of the variation is unresolved.

The 10% late-only and all-depth conditions reproduced the exact same recorded predictions and target probabilities across all accepted positions and fresh adapter-off prompts in the second run. Independent regional state enters at index 21. Earlier regions are identical until the delayed feedback path introduces a change. Direct measurable perturbations reached 7, 28 and 28 layers on successive sweeps in the delayed arm. The 10% arm reached 7, 7 and 7. It roughly halved mean terminal inter-region spread compared with silence on the archived subset.

On 16 new arithmetic prompts the regional writer finished with 0/16 at tick 105 and after review, with and without LoRA. Ordinary decoding scored 1/16 in each setting. In the 30 three-token trials across six prompts, 26 drafts changed and zero became correct. The controls are repeated exposures to the same problems. These results support influence on the writer when peers already propose a useful token. No gain over the pooled baseline or independent problem-solving improvement was demonstrated.

Artifacts verified by SHA256
- 17339585159 `0d516b7a3a3799481efdebfa8a1f14d73bba3ef44d0c38f72f666a05604b3862`
- 17339298588 `991880ba2e390527b7b5d5f87f973ad63bf5ca601bcc1355a9ddfca474f74aff`

These runs complement the earlier paired donor comparison. They do not supersede the donor states or existing retry jobs.

## Reproduction

- [Initial run](https://github.com/AlterProgramming/Forge/actions/runs/50560478963) at `233a1cbb0860e42228b5354b4a8b40ad4b428c95`, attempt 1. The first setup attempt in a separate run failed before inference because an extraction directory was missing.
- [Additional controls](https://github.com/AlterProgramming/Forge/actions/runs/50561152345) at `465bd797322879811b01414e523a261c6e631e45`, attempt 1.
- The reproduction entry points are `.github/workflows/depth-feedback.yml` and `.github/workflows/depth-controls.yml`. Use the exact checkout, donor hash checks and preparation steps in each workflow. These adapt earlier research modules to accept the 1B donor. The original scripts expect the working directory and artifacts created by these steps. Reproduction depends on the availability of the parent artifacts.
- Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`. Frozen communication LoRA SHA256 `4ea165d25f8e4e11f8a306ddee3d27558043051699e969cd13ad251db6e8143f`. The adapter-off comparison disables LoRA layers while retaining the regional router and generator. Recovery follows Forge's Qwen runbook and Command Center registries for the Working State Engine.
- Each artifact includes machine-readable traces, raw top candidates, six-region histories and compressed layer measurements. Sessions retain diagnostic states useful for further experiments. Bit-exact process resumption has not been tested. The 1,000,000,050 clock belongs to the rhythm donor. New Qwen instances start fresh.

## How information moves

All six regions use the same Qwen weights and separate states. A synchronous sweep advances all six at depth i before applying a message. The 10% condition adds 0.10 times the difference between the other five regions' mean output and the region's own output. Same-depth exchange therefore has zero effect while the regions are identical. The delayed arm combines 2.5% same-depth exchange with a 1% term scaled by the recipient's local residual RMS. The latter reads the previous sweep's normalized residuals from the next depth and the global depth mean across other regions. The final block wraps around to the first. The baseline retains the original regional messages. Silence means that the additional exchange is off.

The three measurements per layer are message RMS, across-region RMS spread after injection, and the fraction of coordinates changed by the injection after rounding to BF16. This last measure captures a direct numerical effect only. A downstream benefit requires a separate comparison.

## Evaluation rules

1. **Archived decisions.** Reconstruct the state at selected token positions from saved position histories. Require the six initial raw top choices to reproduce the original end-of-window preferences. Discard rose-1b-82 and graph-1b-100. No full autoregressive trajectory is replayed. The three sweeps reuse a fixed input and state, so memoryless arms repeat by construction. The later review borrows the next position's terminal state under the original continuation. It is a counterfactual diagnostic. A correct boxed digit only counts as a single token.
2. **Fresh responses.** Sixteen arithmetic prompts ask for exactly one digit. The output is the unrestricted top token. The native 3/5/7 periods repeat across six regions, holding this schedule fixed to isolate the extra depth pathway. The intermediate states at ticks 35, 70 and 105 are shared between arms. A further 105 ticks process the common draft from the first region with no added exchange. The review then rescores the original position. This is a controlled comparison with one common post-answer context.
3. **Closed-loop editing.** Six prompts request three digits. Run three unrestricted writes, revisit the position with lowest pooled support for the selected token, and accept the pooled top choice after one more window. Every position, including a review, gets 105 ticks. Rebuild affected causal context and retain evolving state. The delayed-feedback arm additionally returns the all-depth peer signal to the native regional state. The controller selects locations and operations. The model supplies token predictions. A separate 100-cell test verifies the edit operations only.

Gold labels are used for analysis. Interventions do not receive the desired token or know whether the draft is correct. The tests match native ticks and controlled depth sweeps. They do not match ordinary decoding in compute. Repeated cases, selected failures, small samples, one deterministic execution and multiple comparisons preclude a general capability claim.
