# Anchored Tick Readout

*A floor, a bound and a paired test for the six-backbone tick system*

Working note 0.1 · 14 December 2026 · branch `research/qwen-anchored-readout-20261214`

**Status.** The derivation and the code are complete and checked on small randomly initialised models. The six-backbone experiment of section 6 has not run. Section 11 reports the first run on a real model: one anchor (Qwen3-4B) with the tick system, a discriminator, and a trained generator, on exact-answer arithmetic.

## In short

- The six-backbone tick system has never finished a long mathematical answer. Its zero-tick control fails too, so the first break is in the readout and not in the ticks.
- Three causes follow from the code and the logs. The readout gives four small models the same vote as the strongest one. The tick state grows to about 100 times the hidden state it is added to. The cross-backbone messages are at most 1/2000 of that state.
- This note changes two things. The readout becomes the strongest backbone's own distribution, moved by the ticks only inside a stated distance. The state becomes a bounded running average.
- With zero ticks the new system is the anchor backbone, token for token. That is a floor the earlier readout did not have.
- Whether ticks then add anything is an open measurement. Section 6 fixes the cases and the decision rule before any run.
- First run on a real anchor (section 11): the generator was trained against a discriminator and swapped in, and answers did not change measurably, because the generator's output moves the anchor's output by about 0.1% of probability. With the discriminator picking among the plain and the tick-driven answers, 64 of 120 were right against the plain anchor's 55.
- Controls and a channel (section 12, 2026-12-15): the gain from picking does not need ticks. A second answer sampled from the plain anchor gives the discriminator as much (119 of 240 against 111 with tick answers; plain 100). A trained message from the anchor's own state, held to 10% of the hidden state's size, raises direct answers on two seeds (119 to 138 and 98 to 126 of 240), but the plain anchor given room to write its working scores higher (158 and 142). The two are right on different problems: one of them is right on 193 and 183.

## Contents

1. [What was measured before](#1-what-was-measured-before)
2. [Where it breaks](#2-where-it-breaks)
3. [The change](#3-the-change)
4. [What can be proved](#4-what-can-be-proved)
5. [Relation to *Computational Tick Lineage*](#5-relation-to-computational-tick-lineage)
6. [The experiment](#6-the-experiment)
7. [What has been checked](#7-what-has-been-checked)
8. [Limits and next levers](#8-limits-and-next-levers)
9. [Use by AgentBuilder](#9-use-by-agentbuilder)
10. [Experimental record](#10-experimental-record)
11. [First run on a real anchor: a trained generator](#11-first-run-on-a-real-anchor-a-trained-generator)
12. [Controls, a channel from the anchor's own state, and long replies](#12-controls-a-channel-from-the-anchors-own-state-and-long-replies)

## 1. What was measured before

All figures are from Forge Actions logs, on CPU runners with two threads.

| Run | What ran | Result |
|:---|:---|:---|
| [49139759324](https://github.com/AlterProgramming/Forge/actions/runs/49139759324) | 12 short-answer cases, calibrated pool weights (0.853 on Qwen2.5-0.5B) | single 4/12, static 4/12, disconnected 5/12, connected 5/12. Connected and disconnected gave the same output on all 12 cases. The tick arms differed from the single anchor on 3 cases, and one of those became correct. |
| [49152680421](https://github.com/AlterProgramming/Forge/actions/runs/49152680421) | 2 math problems, equal pool weights, 7 ticks per token | Tick modes stopped at the 7,200 s wall after 76 to 128 tokens, and static after 310 and 347, none with an answer. `native` solved GSM8K-1101 in 24.9 s and 320 tokens, and answered MATH-500 #431 wrongly in 34 s. |
| [49153113580](https://github.com/AlterProgramming/Forge/actions/runs/49153113580) | Carry the state across one token, or reset it | The next-token distribution moved by a total variation of 0.39 to 1.00. Carried state was 1.79 to 1.91 times the reset state on all six rings, in both cases. |
| [49174305238](https://github.com/AlterProgramming/Forge/actions/runs/49174305238) | 2 math problems, 2,048 tokens, 525 ticks per token, equal pool weights | 7 of 8 arms completed. None terminated and none was correct. One job failed. |

The last run in detail:

| Problem | Arm | Repeats from token | Wall, s | Kernel | Layer calls | Readout | Rebinding |
|:---|:---|---:|---:|---:|---:|---:|---:|
| GSM8K-1101 | static (zero layer calls) | 214 | 1,953 | 73 | 0 | 1,006 | 861 |
| GSM8K-1101 | routed | 151 | 2,656 | 73 | 222 | 1,385 | 959 |
| GSM8K-1101 | round robin | 114 | 3,726 | 94 | 299 | 2,389 | 922 |
| GSM8K-1101 | disconnected | 83 | 3,604 | 96 | 281 | 2,295 | 912 |
| MATH-500 #431 | static | none found | 1,939 | 64 | 0 | 1,170 | 680 |
| MATH-500 #431 | round robin | 79 | 3,049 | 79 | 263 | 1,691 | 981 |
| MATH-500 #431 | disconnected | 79 | 5,527 | 102 | 443 | 3,872 | 1,108 |

Two facts about `native` matter later. It is the anchor backbone alone (Qwen2.5-0.5B-Instruct) under `transformers` greedy generation. That call also applied the model's shipped repetition penalty of 1.1, which no pooled arm had.

## 2. Where it breaks

### 2.1 The readout is below its best member

The pooled readout adds the top 64 probabilities of each backbone, weighted, after mapping tokens through their text into the anchor's vocabulary. With the calibrated weights, the static arm gave the same output as the single anchor on 11 of the 12 short cases, and the same score. The math runs replaced those weights with 1/6 each. Four of the six backbones have 135 M or 360 M parameters. With equal votes the static arm, which makes no layer calls at all, was wrong on both problems and did not terminate.

The pooled readout also cannot follow the anchor's termination. It stops only when the pooled best token is an end token.

### 2.2 The state is about 100 times the signal it is added to

Write $\sigma$ for the root-mean-square size of the hidden state $h_0$ at the selected layer, $g$ for the native gate, and $\hat d$ for the layer's step scaled to size $\sigma$. The rule in `Ring.update` is

$$
s \leftarrow 0.99\,s + g\,\hat d, \qquad \text{layer input } h_0 + s + \ldots, \qquad \text{readout input } h_0 + 0.05\,s .
$$

If the step keeps one direction, $s$ after $n$ updates has size $|g|\,\sigma\,(1-0.99^n)/0.01$, which tends to $100\,|g|\,\sigma$. A random direction would give about $7\,|g|\,\sigma$.

The logs choose between these. Between 21 and 42 ticks a steady direction predicts growth by 1.81 and a random walk predicts 1.29. The measured ratio was 1.79 to 1.91 on every ring.

In run 49174305238 each backbone was invoked 1,706 or 1,707 times over 2,048 tokens, so the state was at its ceiling for most of the run.

| Updates of one ring | Tokens (0.83 updates per token) | State over hidden state, per unit gate | Readout injection over hidden state |
|---:|---:|---:|---:|
| 66 | 79 | 48 | 2.4 |
| 126 | 151 | 72 | 3.6 |
| 1,707 | 2,048 | 100 | 5.0 |

The first two rows are the tokens where the tick arms began to repeat. These ratios are derived from the rule and the measured growth. The runs did not record them, and the new code does.

Two consequences follow.

- **The prompt is a small part of what the layer sees.** Inside the recurrence the layer input is $h_0 + s$ with $s$ up to 100 times $h_0$.
- **The messages are smaller still.** The bridge and cross-backbone terms are each at most $0.05\,\sigma$ (their projections have orthonormal rows and their inputs are bounded by `tanh`). At the ceiling they are at most 1/2000 of the state. This matches connected and disconnected arms giving the same output on all 12 short cases. It is an inference, not a measured cause.

### 2.3 The time is not in the ticks

Readout and rebinding took 88 to 96 percent of the wall time in the table above. The native kernel took 2 to 4 percent. Several per-token steps also copy tensors as long as the whole sequence: the six-way copy of $h_0$, the new state tensor, and $h_0 + s$ at every update and every readout. The routed arm's median time per token rose from 0.62 s over the first 100 tokens to 2.20 s over the last 100.

## 3. The change

The native kernel, the checkpoint, the routing schedule and every pretrained weight are untouched. The code is `experiments/rhythm_anchored_readout.py`.

### 3.1 Anchored readout

Choose one backbone as the **anchor**. Here it is ring 3, Qwen2.5-0.5B-Instruct, the one the calibration weighted 0.853. For each token compute two distributions over the anchor's own vocabulary:

- $p^0$: the anchor with zero regional state. This is the anchor's ordinary next-token distribution.
- $p^1$: the mean of the anchor's six regional distributions with the tick state injected.

Emit from

$$
q_\beta \;\propto\; (p^0)^{1-\beta}\,(p^1)^{\beta}, \qquad \beta = \max\{\,b\in[0,1] : \mathrm{KL}(q_b\,\|\,p^0)\le\varepsilon\,\}.
$$

The other five backbones no longer vote. They act on the anchor only through the message channel, inside the recurrence. Tokens are the anchor's own ids, so its end tokens and markup apply unchanged.

### 3.2 Bounded state

Let $u = \rho\, g\, \hat d$ and let $n$ count the active updates of a region. The state becomes the bias-corrected running average of $u$:

$$
s \leftarrow s + a_n\,(u - s), \qquad a_n = \frac{1-\lambda}{1-\lambda^{\,n}}, \qquad \lambda = 0.99 .
$$

The recurrence and the readout both see $h_0 + s$. The separate 0.05 readout gain is gone.

The earlier rule tied two things together: a state that remembers 100 updates was 100 hidden states large. Here $\lambda$ sets how long the state remembers and $\rho$ sets how large it is. With $\rho = 0.1$ the state is at most a tenth of the hidden state.

Messages are read in the state's own units, $\tanh(s\cdot\text{send}/(\rho\,\sigma))$. The earlier $\tanh(s\cdot\text{send}/\sigma)$ would see a state ten times smaller than its range and send almost nothing. The cross-backbone term stays at most $0.05\,\sigma$, now against a state of at most $0.1\,\sigma$ instead of $100\,\sigma$.

### 3.3 Tail-only working state

Frozen positions already live in the per-layer caches. The engine keeps $h_0$ and $s$ for the mutable tail position only, and moves each position into the caches once, when it freezes. No per-token tensor grows with the sequence. The policy is the terminal-mutable one of `rhythm_wse_accelerator.py`, unchanged: frozen positions keep the state they had.

## 4. What can be proved

**P1. Floor.** If $\beta = 0$, or if the state is zero, then $q = p^0$. Greedy generation is then the anchor's own greedy generation, token for token. *Proof.* $q_0 = p^0$ by definition. With zero state the six regional inputs equal $h_0$, so $p^1 = p^0$ and $q_\beta = p^0$ for every $\beta$.

**P2. Bounded departure.** $\mathrm{KL}(q_\beta\|p^0)$ is continuous and nondecreasing in $\beta$, so the bisection finds the largest admissible $\beta$ and the emitted distribution satisfies $\mathrm{KL}(q\|p^0)\le\varepsilon$. *Proof.* $q_\beta$ is an exponential family in $\beta$ with statistic $\log(p^1/p^0)$, and $\frac{d}{d\beta}\mathrm{KL}(q_\beta\|p^0) = \beta\,\mathrm{Var}_{q_\beta}[\log(p^1/p^0)] \ge 0$.

**P3. Ticks vote only where the anchor is unsure.** If the anchor's top probability exceeds its second by more than $\sqrt{2\varepsilon}$, the emitted token is the anchor's. *Proof.* By Pinsker, the total variation between $q$ and $p^0$ is at most $\sqrt{\varepsilon/2}$, so no single probability moves by more than that, and a margin above twice that survives. With $\varepsilon = 0.1$ the threshold is 0.447.

**P4. State bound.** Under 3.2, the size of $s$ is at most $\rho\,\max|g|\,\max\sigma$ at every tick, from the first one. *Proof.* Every $a_n$ lies in $(0,1]$, so $s$ is a convex combination of earlier values of $u$, each of size at most $\rho\,|g|\,\sigma$. Copying the terminal state to a new position does not change its size.

P1 to P3 hold for any anchor and any backbones. They say nothing about whether the departures help.

## 5. Relation to *Computational Tick Lineage*

The formal paper ([working paper 0.2](https://github.com/AlterProgramming/Forge/blob/84f02c6/research/papers/computational-tick-lineage.md), branch `research/modulo-temporal-yield-20261214`) studies the native kernel. This note carries its objects over to the language rings, part by part.

| In the paper | Here |
|:---|:---|
| Paired trajectory: two copies with the same future inputs and different pasts | For every token, the anchor with zero state (copy 0) and with the carried tick state (copy 1), on the same text |
| Projection $P$ onto 24 public coordinates; lineage $\Delta_t = P(z_t^1)-P(z_t^0)$ | Projection onto the anchor's next-token log-probabilities; $\Delta^{\text{out}} = \log p^1 - \log p^0$. The readout emits $p^0$ tilted by $\beta\,\Delta^{\text{out}}$ |
| Section 7: an internal difference need not reach an answer. Of 70 changed answers, 2 became correct, 4 became incorrect and 64 stayed wrong | The same three counts, per case, between the anchor arm and each tick arm |
| C5: a decisive test needs a state "whose removal abolishes the advantage and whose restoration recovers it" | $\beta = 0$ removes the state's effect on the output exactly and $\beta > 0$ restores it, on the same trajectory |
| Section 7: "A reset alone cannot distinguish a specific benefit from a generic effect of having a history" | Copy 0 is a reset. A gain over the anchor would therefore need the sham control in section 6 before it is called specific |

The paper's main finding is that a change in which past state is read comes before any change in routing, in all 108 pairs where both changed. This note does not use that result. It adds an output-side instrument to the same programme.

## 6. The experiment

### Arms

Each arm differs from the one above it in the stated way only. Greedy decoding, FP32, 525 native ticks per token, one layer call every 105 ticks, 768 new tokens at most.

| Arm | Ticks | State rule | Readout | Question |
|:---|:---|:---|:---|:---|
| `anchor` | none | none | anchor alone, cached path; then compared with `transformers` greedy on the same case | Is the floor exact? |
| `uniform` | native only | none | equal pool of six (the earlier static arm's code, here in FP32 with a 768-token budget) | How far below the anchor was the earlier readout? |
| `tick_legacy` | routed | earlier rule | anchored, $\varepsilon = 0.1$ | What does the earlier state do behind the new readout? |
| `tick_bounded` | routed | bounded, $\rho = 0.1$ | anchored, $\varepsilon = 0.1$ | Do bounded ticks add to the anchor? |
| `tick_free` | routed | bounded | $\beta = 1$ always | Is the trust region doing work? |
| `tick_solo` | routed | bounded, messages zeroed | anchored | Do the other five backbones matter? |

`anchor` and `tick_bounded` also run with the anchor's shipped repetition penalty of 1.1, to separate that setting from the readout.

A `gate` job runs first and the arms wait for it. It checks that the tail engine under the earlier rule reproduces `rhythm_wse_accelerator` on the real backbones, and records whether the anchor arm equals native generation. The arms do not start if the engine check fails.

### Cases

Fixed before any run: the first 16 GSM8K and the first 8 MATH-500 items of the evaluation manifest's own seed-0 shuffle, 24 in all. The first four of each were executed in earlier runs and are flagged `seen_before`. Results are reported with and without them. Answer keys are read only after generation.

### Decision rule

| Gate | Passes when | If it fails |
|:---|:---|:---|
| G0 floor | `anchor` equals native on every case | Report the first differing token and the anchor's margin there. The floor claim is withdrawn until it is explained |
| G1 no harm | `tick_bounded` loses at most 1 correct case and 1 terminated case against `anchor` | Lower $\varepsilon$, then $\rho$. The floor at $\beta=0$ still stands |
| G2 gain | Among cases where `anchor` and `tick_bounded` differ in correctness, a one-sided sign test gives $p \le 0.05$ | No gain shown at 24 cases. Go to the lever in section 8 |
| G3 bound | `tick_bounded` loses fewer correct cases than `tick_legacy` | The readout alone was the repair. Keep the bound for stability |
| G4 messages | `tick_bounded` and `tick_solo` differ in outcome on at least one case | The message channel is still too weak to matter. Its 0.05 gain is the next assumption to change |

If G2 passes, the claim is still only "a gain over reset". A sham arm then carries state built on a different problem at the same size. A gain that survives the sham is specific to the history.

Every arm records per token: the emitted and anchor tokens, $\beta$, the unconstrained and emitted KL, the anchor's margin, and the state size over the hidden state. It records per case: the natural step of each ring's layer over its hidden state, the first repeat, time by component, and tokens per second.

## 7. What has been checked

Checked on this branch's code, with small randomly initialised models on CPU. These checks cover the mechanics. They say nothing about quality on real backbones.

| Check | Result |
|:---|:---|
| Tail engine against `shared_bind`, `update_tail` and `cached_read`, 20 tokens with random updates, including 3 appends that re-tokenise the previous token, on a Qwen2-type and a Llama-type model | Largest relative difference $9\times10^{-7}$ in logits and state. Working tensors stayed one position long |
| Zero-state cache against a plain forward pass | Largest relative difference $9\times10^{-6}$, same top token at every step |
| Engine against the accelerator through the real `Session.advance` routing code with a synthetic event tape, 8 tokens | Total variation $4\times10^{-7}$, 6 of 6 regions agree at every step |
| `anchor` against `transformers` greedy, penalties 1.0, 1.1 and 1.3 | Identical over 48 and 96 tokens |
| Trust region, 200 random pairs | KL within $\varepsilon$, monotone in $\beta$, P3 held wherever its condition applied |
| State bound over 600 updates and 15 rebinds | Bounded rule peaked at 0.067 of the hidden state (bound 0.1). Earlier rule peaked at 48 |
| All arms end to end on two manifest cases | Completed. Emitted KL at most 0.036 against $\varepsilon = 0.1$ |
| Messages on against messages off, bounded rule, 4 tokens | The tick-state distribution moved by a total variation of 0.002 to 0.003. Ticks as a whole moved it 0.05 to 0.07 from the anchor. The channel is live and small |

Not yet checked: anything on the real backbones, the real kernel's event tape, speed, and every gate in section 6.

## 8. Limits and next levers

Each limit is given with how it is known, what it rests on, and the cheapest assumption to change.

| Limit | How known | Rests on | Cheapest assumption to change | Next lever |
|:---|:---|:---|:---|:---|
| 0 of 7 completed long math attempts correct or terminated | Measured, run 49174305238, two problems | Equal votes, text-mapped pooling, no anchor termination, state at 50 to 100 times the hidden state | The readout | The `anchor` and `tick_bounded` arms |
| The tick system is not above its best member anywhere at length | Measured on 2 problems; 5/12 against 4/12 on short cases | Random, untrained send, receive and bridge maps | That the maps stay random | Train those maps and the gain with all backbones frozen, starting from zero gain, so training starts at the floor |
| 0.4 to 0.8 tokens per second | Measured, two CPU threads | Six readouts per token, sequence-length copies | Read out the anchor only; tail-only state | This branch. Speed is unmeasured until the run |
| Each token can leave the anchor's choice only where the anchor's margin is under 0.447 | Derived (P3), for $\varepsilon = 0.1$. One changed token can still change a whole answer, so this caps single steps, not outcomes | The chosen $\varepsilon$ | $\varepsilon$ | Raise $\varepsilon$ once G1 holds; `tick_free` shows the uncapped case |
| The floor is only as high as the anchor | Measured for this anchor: a 0.5 B model, 19/40 on the production acceptance set (run 49138219780) | Which backbone is the anchor | The anchor | Use a stronger anchor. P1 to P3 do not depend on its size |

## 9. Use by AgentBuilder

What this change provides:

- **A floor.** With the anchored readout, the tick system at $\beta=0$ is its anchor. Running AgentBuilder on the tick version with AgentBuilder's own model as anchor would therefore start equal to the present system, and every departure is logged per token.
- **The anchor's own tokens.** Tool-call markup and end tokens are emitted by the anchor's vocabulary and template.
- **One long context.** Only the anchor must hold the whole conversation. The other backbones send 16 numbers from their tail position. Two of them have 2,048-token windows and two have 8,192, against capstone prompts of up to 25,975 tokens, so they need a sliding window before long prompts. That window is not built.

What is still missing, in order:

1. The Actions run of section 6.
2. A GPU port and an anchor of AgentBuilder's size. The code here is CPU, single session.
3. An OpenAI-compatible endpoint with concurrent sessions, isolation and fallback, as `docs/WORKING_STATE_ENGINE.md` requires.

## 10. Experimental record

| Item | Value |
|:---|:---|
| Branch | `research/qwen-anchored-readout-20261214`, from `research/qwen-accelerated-math-20261213` at `d7a3ff6` |
| Code | `experiments/rhythm_anchored_readout.py`, `.github/workflows/rhythm-anchored-readout.yml` |
| Kernel source, checkpoint, manifest | Unchanged: source ref `e23e680`, checkpoint artifact 16522559795 (463,365,000 ticks), manifest artifact 16687428335 |
| Run ID, commit SHA, results | Six-backbone experiment: none yet. Single-anchor generator training: section 11 |

## 11. First run on a real anchor: a trained generator

Run on 14 December 2026, 21:14 to 22:19, on one RTX 3090 shared with another service. Code: `experiments/tick_generator_train.py`. Anchor: Qwen3-4B-Instruct-2507 (block FP8 weights read as bfloat16), six regional copies, tick layer 27 of 36, 525 ticks per token, kernel checkpoint at 463,365,000 ticks. No other backbone was attached.

**What was built.**

- *Gradient to the generator.* The kernel's backward pass computes the gradient that reaches the shared input and discards it. A pinned copy returns it for each of the 105 ticks of a span. The generator is replayed in PyTorch from the recorded span and receives that gradient. The replay equals the compiled kernel to 6e-8. Against finite differences on the ten output biases the cosine is 0.80 and the norm is 14.5 against 39.8. That check did not pass: the gradient used for training is an approximation whose error is not yet explained. Two candidates are the feedback path that is not included (generator, regions, generator input) and discrete route or delay changes between the two finite-difference runs.
- *Discriminator.* A small head on the anchor's own hidden states reads a question with a candidate answer and says whether the answer is right. Trained by backpropagation on 958 rows from 240 problems.
- *Generator.* Trained so that the tick-driven anchor moves probability toward the candidates the discriminator accepts; in the second round the tick-driven anchor's own wrong answers are added as negatives.
- *Swap.* A new checkpoint in which only `generator.core.*` and `generator.x.*` differ; every other weight is identical.

**Task.** Arithmetic with exact answers of at most four digits, the reply begun with the expression and `=` so that the number comes next. Kinds kept were those on which the plain anchor is neither always right nor always wrong: `a mod b` with three- and four-digit `a` (17% and 13% right), whole division (67%), `a + b - c` (79%). 240 training, 60 development and 120 test problems.

**Results on the 120 test problems.**

| Arrangement | Right | Notes |
|:---|---:|:---|
| Plain anchor | 55 | |
| Ticks, generator from the checkpoint | 52 | rho 0.1, epsilon 0.1; 16 tokens differ from plain |
| Ticks, randomly initialised generator | 52 | the same 16 tokens differ |
| Ticks, trained generator and bridge | 54 | 85 steps of 8 problems in 24 minutes; the training loss did not fall (first five steps against last five: 2.83 to 2.66, then 2.72 to 2.93) |
| Ticks, trained generator, discriminator asks for three times the ticks when it rejects | 55 | 53 of 120 retried |
| Ticks at rho 0.3, epsilon 0.3, generator from the checkpoint | 51 | 29 tokens differ |
| Ticks at rho 0.3, epsilon 0.3, trained 6 minutes (22 steps; loss 2.15 to 2.92) | 52 | 28 tokens differ |
| The same, no trust region | 57 | 54 tokens differ |
| Discriminator picks among the plain answer and tick-driven answers (old generator) | 63 | right answer among the candidates in 67; 2.1 candidates per problem |
| Discriminator picks among the plain answer and tick-driven answers (trained generator) | 64 | right answer among the candidates in 67 |

Decoding is greedy, so each row is one deterministic score on one set of 120 problems; no row was repeated on a second set, and differences of a few problems between tick rows are not established. For the picking rows the logs give a bound: the right answer was among the candidates in 67 problems and the plain anchor had 55, so picking gained at most 12 problems and lost at most 3.

**Readings.**

1. *The generator does not reach the anchor's output, and the trained generator is inert.* Replacing the generator by one whose output is zero moves the first answer token's distribution by 0.0007 to 0.0019 in total variation; the whole tick state moves it by 0.017 to 0.037. The numerical floor of these distances was not measured (with no tick state the six-copy read and the plain read already differ by 0.28 in the largest logit, in bfloat16). A random generator gives the same score as the checkpoint's. The path is: generator, shared input, region state, a fixed random bridge at 5% of the hidden-state scale, then a step whose length is normalised. Training the bridge with the generator did not change this in 24 minutes (0.0016 after training).
2. *The discriminator works.* Area under the curve 0.97 on held-out problems, 0.99 on the anchor's own answers (by kind: 1.0, 1.0, 0.9, 1.0 on 12 to 19 answers each).
3. *A second answer plus a judge beats the plain anchor here*: 64 or 63 against 55 of 120. The tick-driven decodes supply a second answer on about every problem, and the discriminator picks the right one in 64 of the 67 cases where one is present. This does not yet show that ticks are what helps: no arm had the discriminator pick among the plain answer and a proposal made without ticks (a sampled plain answer, or a random state of the same size). That control is owed. The gain does not depend on the generator's weights.
4. *Speed.* 10.2 tokens per second with ticks against 27.3 plain, one request at a time. Per token: 35 ms for the plain step, 43 ms for the kernel's 525 ticks, 9 ms for the five tick-layer calls and 9 ms for the six-copy read of the upper nine layers. The kernel is now the largest tick cost.

**Limits of this run, each with its next lever.**

| Limit | Kind | Rests on | Next lever |
|:---|:---|:---|:---|
| Generator's reach 0.1% of probability | measured | fixed random bridge at 5% of scale, normalised step; training the bridge did not raise it | measure how far the region state at the end of a span moves between the checkpoint's generator and a zero-output one, to place the choke in the kernel or on the model side; then give the generator its own learned, zero-initialised output into the tick layer |
| Picking arm has no control without ticks | owed | no such arm was run | the discriminator picks among the plain answer and a sampled plain answer or a same-size random state |
| Gradient check: cosine 0.80, norm 2.7 times low | measured | truncated backward pass; possible discrete flips | compare the route and delay tapes of the two finite-difference runs; add the feedback path |
| 67 of 120 as the ceiling for picking | measured | 2.1 candidates per problem, two tick strengths | more tick strengths and tick counts, sampled proposals |
| 10.2 tokens per second | measured | compiled kernel at 8.7 ms per 105-tick span, one request at a time; the existing throughput and multirate code (`rhythm_tick_throughput.py`, `rhythm_multirate_ticks.py`) was not reused | reuse those two; compile the span with parallel regions; batch requests |
| Short prompts only | design of this script | the stored prefix is held once per regional copy | share one stored prefix across the six copies |
| One anchor, arithmetic only | scope of the run | time on the card | the other backbones as message partners; records of working and failing agent moves as data |

## 12. Controls, a channel from the anchor's own state, and long replies

Run on 2026-12-15 on the same anchor (Qwen3-4B-Instruct, served copy) and the same four kinds of exact-answer arithmetic as section 11. Code: `experiments/tick_generator_train.py` (`--mode control`, `--mode horizon`), `experiments/latent_channel.py`, `experiments/outrec.py`. All numbers are measured; each paragraph ends with what they rest on and the next lever.

### 12.1 The picking gain does not need ticks

Section 11 reported 64 of 120 when a discriminator picks among the plain answer and tick-driven answers, and had no control. The control gives the discriminator the same number of extra proposals made by the plain anchor without ticks: sampled at temperature 1, or greedy after the next-best first digit. Two problem sets of 120.

| Second answers made by | ρ 0.1, two proposals | ρ 0.3, three proposals |
|---|---|---|
| nobody (plain anchor alone) | 100 of 240 | 100 of 240 |
| plain anchor, sampled | 117 | 119 |
| plain anchor, next-best first digit | 110 | 108 |
| tick system, no trust region | 108 | 111 |

The discriminator is what gains. At neither coupling do tick-driven proposals lead sampled plain ones. Rests on: a discriminator trained without tick examples (section 11's was trained with them), two problem sets, one generator (the original). Next lever: none on this line until the tick state is shown to move the anchor's distribution on tokens where it is unsure (12.3).

### 12.2 A message from the anchor's own state

A linear writer reads the anchor's layer-27 input at the last prompt token and the prompt mean, squashes it to 64 numbers, and a linear reader (zero at the start, so the untrained channel is the plain anchor) adds the result to the layer-27 input at every answer position. The anchor is frozen; about 490,000 weights are trained on never-repeating problems (2,800 to 3,700 per arm, 8 minutes) with the loss of the right answer. The channel scored is the one with the most held-out answers right. Test: 240 problems.

The first version had no limit on the message and broke the anchor: 74 of 240 against 119 plain. Holding the message's root-mean-square to 10% of the hidden state's removed the damage:

| Arm | Seed A | Seed B |
|---|---|---|
| plain, answer read as the first number within 8 tokens | 119 | 98 |
| channel, limit 10%, same reading | 138 | 126 |
| channel fed another problem's message | 113 | 116 |
| plain with 80 tokens of room, answer read as the last number | 158 | 142 |
| channel with 80 tokens of room | 92 | 76 |
| limit 20% (seed A): direct / with room | 122 / 26 | |

What this shows. The message carries content about its own problem (138 against 113; 126 against 116). On problems where the plain anchor gave a finished answer the channel is level (seed A: 12 wrong answers corrected, 14 right ones broken); most of its gain is on problems where the plain anchor had started to write working and was cut off. Given room, the plain anchor does better than the channel's direct answer. With room, the channel's own replies degrade, because the message stays on for the whole reply and it was trained on answer positions only.

The two readings are right on different problems. On seed A the channel's direct answer is right on 35 problems where the plain anchor with room is wrong, and one of the two is right on 193 of 240 (seed B: 41 and 183). The plain anchor's own two readings (direct, with room) give 168 and 154. So the channel adds answers that neither plain reading has; a picker between the channel's direct answer and the plain worked answer has 193 and 183 as its ceiling against 158 and 142.

Rests on: one model, arithmetic, two seeds, a limit of 10% that was reached in every limited arm and is therefore untuned, and selection on 60 or 120 held-out problems. A keep-what-is-right term was tried once (114) and its arm was selected at a much earlier step, so nothing is concluded about it. Next levers, in order: train the discriminator on these two kinds of answer and measure the picked score against 158 and 142; switch the message off after the answer; then a second model's state as the source, which has to beat this channel.

**Relation to the same-checkpoint port on `research/qwen-4b-relative-innovation-20261215`** (Actions run 49607494728, same day, run independently of this branch). Part by part:

| Part | That branch | This section |
|---|---|---|
| Model | `Qwen/Qwen3-4B`, frozen, CPU | Qwen3-4B-Instruct (served copy), frozen, GPU |
| What the message is made from | the change in the layer-27 state when the model's own 16-token reasoning is appended, after three local ticks | the layer-27 input at the last prompt token and the prompt mean; no extra generation |
| Port | rank 8, residual on the relative difference, capped at 25% of hidden size, zero at the start | 64 numbers, capped at 10%, zero at the start |
| Trained on | 12 problems of three families, with a matched-against-wrong-donor margin | 2,800 to 3,700 never-repeating arithmetic problems, loss of the right answer |
| Read out as | probability of A against B at a fixed prompt, 12 held-out probes | the answer the model writes, 240 problems, two seeds |
| Result | 7 of 12 without a message, 10 of 12 with the trained port | 119 to 138 and 98 to 126 direct; below the plain model with room to work |
| Wrong-donor control | 10 of 12 as well, so no donor specificity is shown there; a random donor gives 7 | 113 and 116, so the message is specific to its problem here |

Neither supersedes the other. Both find that a capped, zero-start port on the same checkpoint leaves the anchor intact and moves answers; this section adds the specificity that the 12-probe run could not show, and the 12-probe run uses the tick recurrence itself, which this section's channel does not.

### 12.3 Long replies

Chains of 8 and 16 arithmetic steps, whole replies saved. At ρ 0.3 with no trust region the ticks changed 2 of 1,675 tokens with carried state and 14 of 1,444 with the state reset at every token; 2 of 8 final answers were right in every arm. At ρ 0.1 inside the trust region (25 items, including 10 GSM8K cases) they changed 12 to 18 of about 6,900. The question whether carried tick state helps a long reply is therefore still untested: where the anchor writes its working it is confident, and the tick state does not move it. Next lever: measure the tick state's size against the hidden state's token by token and find where the generator's signal is lost, before any further coupling.

### 12.4 What is recorded

From this date every run writes each reply whole, with its question, token ids and the top 8 candidates of every token (plain and tick-driven), and every pick of the discriminator with each candidate's score (`experiments/outrec.py`). Runs before it kept totals or truncated replies. The records themselves are not in this repository.

### 12.5 Record

Branch `research/qwen-anchored-readout-20261214`. Code at commit `f6c2945` and its parent `157a08a`. Runs were made on a local GPU server, not on Actions, so they carry labels in place of run IDs: `k1`-`k4` (controls), `c2`, `c3`, `c5`, `c6`, `c7` (channel), `h1`, `h2` (long replies), all dated 2026-12-15. Kernel checkpoint sha256 `9b7eccb8…c17c65fd` (unchanged). No model weights were altered; the trained channels are not committed. Supersedes: section 11's reading that the picking gain (64 against 55) came from tick-driven answers.

### Terms

- **Anchor**: the one backbone whose distribution is emitted.
- **Ring**: one backbone with six regional copies of its state.
- **Tick**: one transition of the native kernel. A layer call happens once every 105 ticks.
- **Trust region**: the set of distributions within KL distance $\varepsilon$ of the anchor's.
- **Floor**: the level the system cannot fall below when the ticks are given no weight.
- **Hidden state**: the vector a model holds for one token position between two of its layers.
- **Gate**: a number from the native kernel that scales each region's update at each tick.
- **KL distance**: Kullback-Leibler divergence, a measure of how far one probability distribution is from another. Zero means identical.
- **Total variation**: half the summed absolute difference between two distributions. It runs from 0 (identical) to 1 (no overlap).
- **Greedy**: at each step, emitting the single most probable token.
- **Discriminator**: a small network trained to tell a right answer from a wrong one.
- **Generator**: the kernel's small network that writes the input all six regions share.
