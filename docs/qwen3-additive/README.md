# Qwen3-0.6B additive research build

This branch combines the learned communication protocol, a six-region Working State Engine and a separately trained answer adapter on one Qwen3-0.6B. The original communication weights remain available. Use Python 3.11 on a CPU from the repository root. The first load downloads the pinned official base. The controller and both adapters are in Git.

```bash
python -m pip install -r research/qwen3_additive/requirements.txt
python research/qwen3_additive/addition.py 2 6 --handoff --trace handoff.json
python research/qwen3_additive/addition.py 43 98 --trace sum.json
python research/qwen3_additive/engine.py --prompt 'Calculate 66 + 67. Reply with the integer only.' --answer-adapter models/qwen3-0.6b-answer-lora-v1 --trace answer.json
python research/qwen3_additive/engine.py --prompt 'Explain how clouds form.' --mode full
```

The new adapter is opt-in for short answers. Omit the flag for the frozen answer baseline. For the learned pair task, the v2 adapter always encodes each attribute separately and decodes the actual combined message. Invalid receives fail closed. The answer stage switches weights using only the two received values. There is no calculator, gold retry or answer-key lookup in generation. A single model instance changes adapters serially and should not be shared across simultaneous requests.

## Addition by continuation

The [addition comparison](https://github.com/AlterProgramming/Forge/actions/runs/49636272737) kept the full tick system active in all three methods. The default in `addition.py` now places only the two actual operands, the plus sign and the equals sign in the assistant prefix. For example, after `43 + 98 = ` the model emitted `141` and ended. This path leaves the answer adapter disabled. For protocol inputs the operands come from the learned receiver.

| Method | 16 protocol pairs, bare answer | 16 protocol pairs, equations allowed | 32 new pairs, bare answer | 32 new pairs, equations allowed |
| --- | ---: | ---: | ---: | ---: |
| Continue the expression | 16 | 16 | 32 | 32 |
| Verbal question alone | 1 | 15 | 0 | 32 |
| Trained answer adapter with direct calculation prompt | 3 | 3 | 3 | 3 |

All 16 learned messages and receives passed. The new pairs used two-digit inputs in two ranges, 12–29 and 30–99. They exclude both orders of the addition pairs from fitting, validation and the earlier reserved split. For these new pairs, both unadapted methods gave correct arithmetic when complete matching equations were accepted. Continuation made the output usable directly. The trained method combines different weights and a different prompt. For the isolated effect of weights, see the matched comparison below. This test did not compare against ordinary Qwen given the same prefix, so no tick-specific arithmetic gain follows.

The trained short-answer weights are optional. For addition, use the continuation command. Keep the trained adapter away from open-ended answers unless evaluating it deliberately.

## What carries forward

| Source in Forge | Applied here |
| --- | --- |
| Main at `c63b110`, Git communication LoRA v2, run 43657885404 | Verify the original weights and reuse the learned atomic handoff. |
| Local silence kernel `e23e680`, artifact 16522559795 | Preserve the original 105-step forward kernel, trained controller and runtime at 463,365,000 ticks. Unused training imports and backward pass are omitted. |
| Persistent session `d4717cb` and WSE `2cb9ecc` | One frozen prefix and six mutable states. Cache completed positions separately for recurrence, reference and suffix. Bind emitted token IDs directly. |
| Expression boundary `241c04f` | Retain prior positions. Start only the new terminal position at zero. |
| Centered update `200d67e` and relative transfer `6060e2e` | Subtract the normalized unperturbed residual. Send the gated difference instead of copying an entire regional state. No 4B parameters are imported. |
| Message interventions `56d9c25` and provenance `a5eaaf5` | Log sender, send tick, receiver and requested tick for delivered differences. Compare against silencing these messages. These pointers describe transmission. An edge by itself does not prove causal importance. |

The controller is inherited from a modulo lifetime. Qwen begins each response with fresh language states. The checkpoint age belongs to the controller alone. One projected Qwen input drives each 105-tick native window. The six Qwen states share layer 21 and use 14 batched updates on the fixed offsets in `engine.py`. The 3/5/7 gates, delays, local silence and routing choices come from the native run. This is a new single-backbone schedule. It carries over mechanisms from the six-backbone work without claiming numerical equivalence.

| Mode | Change |
| --- | --- |
| base | Standard greedy Qwen with the selected answer weights |
| wse | Prior terminal update on the shared schedule, with neighbor coupling and tail copying |
| fresh | Clear the new tail only |
| centered | Also subtract the clean layer response |
| routed | Replace neighbor-state averaging with delayed and routed differences between regions |
| full | Pool the six next-token distributions at ticks 53 and 105 with equal weights |
| silent | Same as full with the Qwen message path muted. The native controller remains connected. |

## Save and restore

```bash
python research/qwen3_additive/stream.py --prompt 'Write a paragraph explaining how rainfall forms.' --tokens 4 --save state.pt
python research/qwen3_additive/stream.py --resume state.pt --tokens 12
```

This interface uses the frozen answer baseline. It saves only unfinished replies. Treat files as private because they contain prompt tokens. Restore trusted files in the same pinned environment. The loader reconstructs the prefix and attention banks, then continues from the saved deltas, pending messages and native state without reexecuting old ticks. Reconstruction time grows with the prefix. Run `python research/qwen3_additive/restart.py` to repeat the check.

## Training and evaluation

Run `python research/qwen3_additive/train.py` in a clean working directory with the script path adjusted to the checkout, or dispatch the training workflow on this branch. The script writes to `answer/` in the current directory. The committed answer adapter is separate. It changes the last block's down projection with a rank-16 LoRA. Earlier weights, the controller, and communication v2 remain fixed. The training examples include small additions, larger additions, remainders and synthetic logic. Only teacher-forced answer tokens and their end marker enter the loss.

The last projection is downstream of the final attention operation. This allows its input and the residual before final normalization to be cached once with the base model. Training uses target tokens, top frozen competitors and random vocabulary negatives. Full-vocabulary validation loss selects the epoch. The fit does not backpropagate through tick dynamics. Evaluation reloads the PEFT file, checks each tensor and tests transfer to the live tick system with unrestricted vocabulary.

Use `verify.py --shard N` for N from 0 to 3, then `report.py DIRECTORY` on the four baseline traces. Use `evaluate.py --shard N` for N from 0 to 7, then `compare.py DIRECTORY` on the eight trained comparison traces. The baseline, training and comparison workflows expose these entry points. The addition workflow runs transfer.py in four shards. Run the scripts from this directory or include the full repository-relative path. Scores require an ended response that matches the target after trimming and case folding. The secondary relaxed check also strips final periods and accepts a matching equation for a decoded pair. The 40 reserved examples have an eight-token budget for short answers. The protocol and 16 inspected diagnostics have 24. A cutoff counts as a failure.

## Evidence before training

The [baseline](https://github.com/AlterProgramming/Forge/actions/runs/49633652744) verified all 16 original protocol handoffs. The v2 direct CALCULATE prompt scored 0/16. Greedy Qwen and the full integration on a single symbolic prompt each produced 1/16 exact sums. Prior terminal recurrence produced 2/16. The earlier 15/16 historical result used different prompting, equation parsing and a correctness-conditioned retry. It is a separate reference.

On 16 short diagnostics, full and silent both achieved 1/16 strict matches. Removing regional messages changed initial token support in every case and output text in two. This motivates prioritizing the answer stage. It does not demonstrate that the messages help. Some formatting failures contain valid arithmetic, such as the equation ending in 85 for 38 + 47. The strict score measures contract fulfillment and arithmetic together.

All four replay checks passed. The largest logit gap against dense or uncached replay across the two checks was under 0.00005. The [first fixture](https://github.com/AlterProgramming/Forge/actions/runs/49633416240) used Python lists where the delay test expected matrix indexing. It failed before scoring and is superseded by the baseline.

## Fitting the answer stage

[Training and restore run](https://github.com/AlterProgramming/Forge/actions/runs/49634762723) used 288 examples and 37 validation cases. The 65,536 trainable parameters are in the last MLP down projection. At epoch 24, token validation loss fell from 3.072 to 1.016 and top-one rose from 52 to 72 of 96 teacher-forced positions, including end markers. The original v2 communication adapter and native checkpoint did not change. In the separate restart check, saving after four emissions and restoring reproduced 12 more tokens, all recorded decision data, and the regional state exactly in that run. Saved size was 511,817 bytes.

The 40 reserved examples use the same families and templates as training with distinct prompts, including 12 small sums, 8 larger sums, 12 remainder questions and 8 logic questions. The numeric operands in each ordered task were checked for overlap with training and validation. These are narrow generalization checks. The original protocol pairs and initial 16 diagnostic tasks have been inspected and are reported separately.

## What the new weights changed

[Matched evaluation](https://github.com/AlterProgramming/Forge/actions/runs/49635268733) loaded the Git adapter and compared each parameter against its saved tensor. The new answer weights improved short-answer compliance. The comparison does not establish a benefit from adding regional communication.

| 40 reserved prompts | Frozen greedy | Frozen full | Trained greedy | Trained full |
| --- | ---: | ---: | ---: | ---: |
| Small sums, 12 | 1 | 1 | 4 | 4 |
| Larger sums, 8 | 0 | 0 | 3 | 3 |
| Remainders, 12 | 0 | 0 | 0 | 0 |
| Logic, 8 | 0 | 0 | 5 | 4 |
| **Exact, 40** | **1** | **1** | **12** | **11** |
| Ignoring terminal periods, 40 | 5 | 5 | 12 | 11 |
| Reached an end token, 40 | 17 | 20 | 40 | 39 |

Against the frozen full path, trained full gained ten strict matches and lost zero. Against trained greedy it gained zero and lost one. The short eight-token cutoff penalized verbose frozen answers. The result concerns this answer contract. It cannot distinguish better calculation from learning to return just the answer. On the 16 previously inspected diagnostics the trained full path scored 2/16. It lost the earlier ordering success, sometimes giving a stray token such as `$val` instead of a name. This is why the adapter is optional.

The communication adapter retained 16/16 valid handoffs. With the original symbolic prompt, the full path improved from 1/16 to 3/16 exact sums. The frozen verbal greedy control was much stronger after accepting matching equations, scoring 15/16 versus only 1/16 bare answers. This prompted a separate evaluation of expression continuation. No output was retried based on correctness.

## Rechecking the results

The three compressed archives in this folder retain per-case outputs and regional traces. Each contains separate worker directories. The accompanying JSON summaries, [restart check](restart.json) and [source and weight register](provenance.json) remain usable after Actions artifacts expire. From the repository root, run these commands with an empty output directory.

```bash
mkdir -p replay
for file in docs/qwen3-additive/*.tar.gz
do
    tar -xzf "$file" -C replay
done
python research/qwen3_additive/report.py replay
python research/qwen3_additive/compare.py replay
python docs/qwen3-additive/summarize_addition.py replay
```

Wall times are runner observations. Worker runtimes include model loading and checks. Per-mode generation times exclude loading, shared protocol encoding and decoding, and setup outside the generation call. Initial tick inference includes native compilation. No throughput or production-readiness claim is implied.
