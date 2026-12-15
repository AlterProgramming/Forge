# Computational Rhythm as a Substrate of Learning

*Continuous state, cumulative development, and independently timed generation*

Working research manuscript · cumulative revision · 15 December 2026

## Abstract

We investigate a neural architecture in which prediction, state evolution, and learning are distinct events in an ongoing computation. Early modular-arithmetic pilots found that unconstrained state accumulation was unstable; leakage and six interacting regions restored substantial accuracy, but fixed soft clocks did not reliably improve acquisition. Subsequent experiments permit incremental module growth and introduce generation of synthetic training signals as an independently timed activity. During acquisition of a third task, the expanded network improved its earlier task accuracies by 4.69 and 3.13 percentage points (pp), although replay and growth confound causal backward transfer. A timing pilot with fixed generator weights found a +2.43 pp mean retention advantage for evenly spaced versus concentrated generation. A new crossed replication uses four primary checkpoints, three generator checkpoints, and matched activation counts: the periodic-minus-concentrated mean difference is +1.04 pp, with 4/12 positive pairs. Final weight and state trajectories differ despite identical starting weights and event counts. Timing is thus a causal variable in this implementation, not a demonstrated universally beneficial schedule. All autonomous learning arms remain limited; the results do not establish self-improvement or compute-matched superiority over dense networks. A subsequent frozen six-backbone generation experiment extends the distinction between state evolution and expression: removing terminal residual duplication reduces repetition on two mathematical problems, without restoring correct answers or voluntary termination. Temporal organization therefore concerns not only when activity occurs, but also which consequences of previous activity remain operative after an expression.

## 1. Introduction

The motivating premise is that what a machine has become may not be fully described by its weights, instructions, or stored values alone: its ongoing computational rhythm may also matter. This extends the earlier conceptual investigation of computational rhythm toward a trainable neural substrate. The present study concerns logical ticks, not changes in processor speed, biological consciousness, or a claim that periodicity is itself new. A conventional inference boundary often coincides with the initialization or disposal of intermediate activations. Here we separate three events: state evolution, expression of an output, and optimization. We ask whether a neural process can continue across these boundaries while learning a simple exact function, and whether fixed temporal organization or local interaction improves that process. The experiments retain a conventional arithmetic objective rather than constructing a task whose labels require a prescribed history. We separately test state continuity, temporal and spatial organization, cumulative task acquisition, and the timing of an internal learning-signal generator. This revision retains the original null results and adds a crossed, activation-matched temporal experiment. The distinction between a schedule-dependent trajectory and a beneficial schedule is central. We additionally distinguish persistence of state from persistence of causal influence. A process may leave information accessible while its contribution to subsequent computation diminishes. The later expression-boundary experiments examine this possibility without weight updates.

## 2. Architecture and training

### 2.1 Shared-state soft clock

The single-task model receives the ten least-significant-bit-first binary coordinates of an integer n ∈ {0,…,1023}, encoded as −1/+1. Three independently parameterized proposal networks each read the same input and the old 24-coordinate state. For p ∈ {3,5,7}, a biased 34 → 32 → 24 MLP uses tanh in its hidden layer and a linear final layer. All proposals are computed from the same old state and summed simultaneously.

gₚ(t) = 1 if p divides t; otherwise (t mod p)/p.

sₜ = ρsₜ₋₁ + 0.10 Σₚ gₚ(t) Fₚ(xₜ, sₜ₋₁).

Original experiments set ρ = 1; leaky variants use 0.99 or 0.999. All gates are positive: they modulate contributions rather than skipping network execution. The least common multiple of 3, 5, and 7 is 105, so the gate triple is (1,1,1) at each readout. Three biased linear heads of widths 3, 5, and 7 predict n mod 3, n mod 5, and n mod 7 from the updated state. Joint accuracy requires all three predictions to be correct. Uniform independent guessing yields 1/105 ≈ 0.95%.

### 2.2 State and learning boundaries

In reset runs, s is initialized to zero each beat. In carry runs, s persists while the current input is held for 105 ticks and then replaced. With a 105-tick gradient horizon, the numerical state is detached at each beat; two losses accumulate before an optimizer step every 210 ticks. With a 210-tick horizon, the second loss also differentiates through the previous beat. Detachment preserves values while truncating their computational history. Longer state lifetime does not imply a longer gradient graph. Similarly, preservation of state is not a guarantee of useful participation. For an expression event at tick t, the runtime may retain the output as input to a later computation while transforming the residual that contributed to it. The timing of emission and the transformation of retained state are distinct experimental variables.

L = (CE₃ + CE₅ + CE₇)/3; RMS(s) = √(Σⱼ sⱼ²/24).

The cued continual model adds two one-hot task coordinates, changes each MLP to 36 → 32 → 24, and uses separate banks of readouts. In that experiment state resets per example. Parameter counts below are independently recomputed from the biased affine layers.

| Architecture | Proposal parameters | Readout parameters | Total |
| --- | ---: | ---: | ---: |
| Shared, one task | 5,736 | 375 | 6,111 |
| Shared, two task cues | 5,928 | 750 | 6,678 |
| Six regions, one task | 5,208 | 375 | 5,583 |
| Plain cued MLP | 4,787 | 1,890 | 6,677 |

**Table 1.** Parameter counts. The plain cued reference is 12 → 63 tanh → 62 tanh. Parameter matching does not imply compute matching.

## 3. Fixed timing and acquisition

The initial reset-state experiments compare the soft ramp with a constant-gate control that matches each branch’s mean prefinal strength and pins the final gates to one. The feedforward plain model is a separate architectural reference. Three-seed means on the original 10-bit problem are summarized below.

| Model | 480 updates | 4,800 updates |
| --- | ---: | ---: |
| Soft ramp | 19.01% | 70.31% |
| Mean-matched flat | 20.83% | — |
| Plain reference | 42.71% | 86.46% |

**Table 2.** Reported joint test accuracy. Dash indicates an unreported extended endpoint, not zero.

Long training narrowed the ramp–plain gap from 23.70 to 16.15 percentage points (pp), a reduction of 7.55 pp. The best reported ramp endpoint was 77.34%; no original run attained 90% at a saved checkpoint. A separate 12-bit comparison increased unique training integers from 768 to 3,072 at equal optimizer steps and examples processed: plain rose from 7.42% to 78.12%, and ramp from 1.43% to 13.15%. Two larger-data plain seeds crossed 90% test at 4,560 steps; no ramp did. Thus the short budget understated acquisition, but additional training did not establish a clock advantage. An exclusive-write pilot instead allocated three eight-coordinate slices with full-state reads and hard periodic writes. At matched 71 writes, periodic and intact-row-shuffled schedules reached 2.86% and 2.08% joint accuracy (+0.78 pp, below a five-point threshold). Every-tick writes reached 10.68% using 315 writes. The period-5 slice was the strongest single-slice linear probe of mod 7 in all three seeds (72.92% mean); replacing that slice by its training mean reduced native mod-7 accuracy by 35.16 pp. This is evidence of decodability and readout reliance, not identification of the computation’s origin.

## 4. Continuous state and gradient horizon

For the current-integer task, the correct output does not depend on earlier integers. At 2,400 optimizer updates (504,000 recurrent ticks per training lane), the reported carry comparison produced the following results.

| Model | Mod 3 | Mod 5 | Mod 7 | Joint |
| --- | ---: | ---: | ---: | ---: |
| Reset each beat | 83.85% | 90.62% | 83.33% | 66.67% |
| Carry, 105-tick grad. | 33.59% | 15.62% | 13.28% | 1.30% |
| Carry, 210-tick grad. | 31.51% | 19.79% | 14.84% | 0.52% |

**Table 3.** Reported test means across seeds 11, 22, and 33.

All six carry runs crossed RMS 5,000 at saved checkpoints between 176,400 and 302,400 ticks; reset runs ended below 15. Changing the preceding 15 integers flipped predicted triplets in 69.53% and 61.07% of comparisons for the two carry arms, versus 0% for reset. The two horizons differ by only 0.78 pp, but both are near chance. Their similarity is therefore not evidence that gradient horizon is generally irrelevant.

## 5. Stabilizing continuous accumulation

The shared-state recurrence is additive; bounded hidden tanh activations imply bounded proposals at fixed weights, not a bounded sum over arbitrary time. If the fixed-weight aggregate increment has a finite coordinatewise bound M and 0 ≤ ρ < 1, then the leaky recurrence satisfies

‖sₜ‖∞ ≤ ρᵗ‖s₀‖∞ + M(1 − ρᵗ)/(1 − ρ).

This is a bound at fixed finite weights, not a guarantee of useful dynamics or training stability. During optimization, M can change. Direct retention is ρᵏ, but the total effect of history also depends on the learned Jacobian of the residual proposal. The pilot tested scalar and bit encodings while retaining additive updates.

| Input / update | Final train RMS | Joint test |
| --- | ---: | ---: |
| Bits / addition, carry | 4,879.50 | 0.78% |
| Bits / 0.99 retention, carry | 5.94 | 41.15% |
| Bits / reset each beat | 12.98 | 66.67% |
| Scalar / addition, carry | 8,140.15 | 0.52% |
| Scalar / 0.99 retention, carry | 0.25 | 1.04% |
| Scalar / 0.999 retention, carry | 0.26 | 1.04% |
| Scalar / 0.99 and reset | 0.19 | 1.04% |

**Table 4.** Reported leaky-state experiment. Scalar input was 2n/1023 − 1. Reset reference is the reported prior comparison.

For bits, 0.99 retention lowered RMS and raised joint accuracy by 40.37 pp; mod 7 reached 94.79%. A 25.52 pp gap to the reset reference remained. Scalar models failed even under reset: reducing state magnitude alone is insufficient. The two encodings preserve the same integer information, but expose distinct functions to learning. The experiment does not establish that state growth is the sole cause of the original accuracy failure. At 420 ticks, direct retention is 1.47% for 0.99 and 65.69% for 0.999. Yet changing an earlier integer had a smaller measured effect in the scalar 0.999 model than in the scalar 0.99 model. In the bit-input 0.99 arm, changing an earlier integer flipped 35.96% of triplets one beat later and 1.05% four beats later. The learned dynamics, not the retention coefficient alone, determine behavioral sensitivity.

### Interpretation

The leaky state makes the accumulation of computational consequences compatible with continued numerical operation without imposing a per-output reset. It does not imply useful retention: the present label function is independent of history, so the appropriate outcome is accurate prediction despite previous activity. Sensitivity is not evidence of beneficial memory. The later language experiments extend this observation: controlling the magnitude of an accumulated state and controlling its transfer at an output boundary are different interventions. The former can prevent accumulation from diverging; the latter can prevent a previous expression's residual from being duplicated into a newly bound representation.

## 6. Spatially distributed clocked recurrence

The final architecture partitions 24 state coordinates into six regions of four coordinates each. The periods 3, 5, and 7 repeat around a ring. Every region receives all ten raw input bits; there is no assigned bit group, task, or modulus. Each proposal MLP has shape 22 → 32 (tanh) → 4 (linear). Local regions read their own state and both immediate neighbors, and write only their own state.

sᵢ,ₜ = 0.99sᵢ,ₜ₋₁ + 0.10gᵢ(t) Fᵢ(xₜ, sₙ₍ᵢ₎,ₜ₋₁).

All updates use the previous tick, and the concatenated state is read globally every 105 ticks. The distributed control also reads 12 state coordinates: four from itself and eight from four other regions. It matches the ring’s parameter count and proposal width. Neither the global input nor the global decoder is constrained spatially, so locality applies specifically to recurrent state interactions. A local perturbation can travel at most one ring edge per tick; six regions have diameter three.

| Read topology | Mod 3 | Mod 5 | Mod 7 | Joint |
| --- | ---: | ---: | ---: | ---: |
| Local ring | 92.19% | 81.77% | 97.14% | 74.22% |
| Distributed | 93.49% | 86.72% | 89.84% | 72.66% |
| Ring − dist. (pp) | −1.30 | −4.95 | +7.30 | +1.56 |

**Table 5.** Reported endpoint means, 1,200 Adam updates per run. Six runs, three paired seeds; 5,583 parameters in each arm.

The per-seed joint differences were −25.78, +3.91, and +26.56 pp. The mean failed the registered +5 pp criterion. Mod 7 improved in all three seeds, whereas the joint effect was heterogeneous. The data support continuous operation of both architectures at nontrivial accuracy, not superiority of local order or evidence that a particular region acquired a predetermined arithmetic role. Replacing the 15 preceding integers changed 16.54% of ring predictions and 18.10% of distributed predictions; mean joint accuracy moved by less than 0.3 pp in either arm. Changing the input four beats earlier still perturbed the state, but changed no predicted triplet in the reported test. On frozen 1,680-tick replays, the highest RMS was 6.916 (ring, seed 11, tick 840). RMS ≥ 5 occurred on 1,576/0/506 ticks for ring and 192/837/20 for distributed (seeds 11/22/33). The observed trace of a past event is distinguishable from its usefulness for a present output. Compared with the 41.15% shared leaky carry result, both spatial arms performed considerably better in the reported studies. This is a cross-experiment observation, not an isolated causal effect of partitioning: architecture, training budgets, and implementation details differ.

## 7. Continual task acquisition

The earlier two-task protocol tests a different property: whether clocked shared weights retain an earlier task when trained on a later one. Task A is the raw modular arithmetic task. Task B uses the same raw bits but its labels are residues of a fixed bit permutation, with destination bits 0–9 taking source indices [4,1,6,3,7,2,8,9,5,0]. The task cue selects an independent readout bank and enters the shared proposals. Each run trains A for 3,600 optimizer updates, then B alone for 3,600; A heads are frozen, shared proposals and Adam moments are retained, and no replay is used. State is reset for each example. The 768/128/128 raw-ID split is shared by both tasks.

| Model | A before B | A after B | Final B |
| --- | ---: | ---: | ---: |
| Periodic | 48.18% | 1.30% | 25.00% |
| Intact-row shuffle | 57.55% | 0.78% | 43.75% |
| Plain | 84.90% | 4.43% | 59.90% |

**Table 6.** Reported joint test accuracy across three seeds. The shuffle preserves gate rows, simultaneous patterns, and compute, pinning the final row to (1,1,1).

The periodic arm started at lower A accuracy and learned B less well. The sole paired recurrent comparison in which both arms reached 30% B validation had 0% A test for both. Neither paired arm jointly reached 50% B validation. Retention failed its acquisition guards; the smaller absolute drop in periodic A cannot be interpreted as a protection against forgetting. This pilot does not test continual retention through persistent numerical state across tasks.

## 8. Cumulative acquisition and structural growth

The continuous ring was extended by adding local proposal modules, initially contributing zero, to each of its six regions. The original four-coordinate state, 3/5/7 soft clocks, neighboring-state reads and 105-tick output boundary were retained. New modules were optimized by ordinary gradient descent. The existing modules could remain frozen or continue adapting. The latter plastic configuration was stronger in the extended seed-11 study. Tasks B and C use the same ten-bit inputs and output residues as A, but permute the bits before computing the labels. B takes source indices [4,1,6,3,7,2,8,9,5,0]; C takes [8,3,0,6,9,1,4,7,2,5]. The 768/128/128 integer split is unchanged. Old tasks use frozen teacher-output tables and new tasks use correct labels.

| C-stage configuration | A | B | C |
| --- | ---: | ---: | ---: |
| Before C (two modules) | 67.97% | 46.88% | 0.78% |
| Inherited, two modules | 68.75% | 45.31% | 16.41% |
| Inherited, three modules | 72.66% | 50.00% | 25.00% |
| Fresh, two modules | 38.28% | 35.16% | 2.34% |
| Fresh, three modules | 26.56% | 7.03% | 7.81% |

**Table 8.** Single-seed C acquisition, 2,400 updates; fresh and inherited models at matched module count.

The expanded network gains six correct A and four correct B predictions out of 128. This corresponds to mean observed backward improvement of 3.91 pp. B has 22 wrong-to-right and 18 right-to-wrong changes; A has 13 and seven. The gain is therefore a reorganization of predictions, not unchanged retention. Since replay continued and capacity grew, a replay-only control is required to isolate the causal contribution of C. Removing the first, second, or third module group drops C accuracy to 1.56%, 7.81%, or 1.56%, respectively; ablation changes the recurrent states and does not identify reused operations.

### 8.1 Dense reference and growth budget

In a separate three-seed joint-training comparison, the 18,201-parameter clocked model reaches 14.58% mean task accuracy versus 9.55% for a fresh 18,189-parameter dense MLP after equal examples. At approximately matched forward matrix operations, the dense reference reaches 21.88%. The historical sequential dense comparison also differed in growth, replay and compute. Structural acquisition is a candidate advantage, not established efficiency. Bounded active capacity through WR-style archiving and reconstruction is a proposed future intervention; archive storage and reconstruction work must be counted.

## 9. Independently timed generation

The same existing synthetic-learning generator is inserted into the primary tick loop. Its 37-to-64-to-48 core consumes ten signed seed bits, 24 current state coordinates scaled by four, and a three-way task cue. An input head makes a soft perturbation of the seed; a target head makes a logit perturbation to form three normalized residue distributions. The generator has 11,113 parameters and is frozen at deployment. No new objective or trainable component is introduced. At an activation of the generator, let v = Gφ(x, s, task). The carried 48-coordinate state is set to v on its first activation and then integrated as h ← 0.5h + 0.5v. Between activations h is held. The primary input is recomputed from the seed and h at the boundary and on activation; the target is generated from h and final detached logits. A KL loss updates primary weights every 105 ticks with the original clipped gradient step ( η = 0.02); h and primary state are detached at that boundary. The generator core does not read h itself.

### 9.1 Original timing pilot

| Schedule | A | B | C | Mean |
| --- | ---: | ---: | ---: | ---: |
| Original (one call) | 17.97 | 18.75 | 5.99 | 14.24 |
| Concentrated | 18.23 | 18.75 | 6.25 | 14.41 |
| Period 11 | 22.66 | 19.79 | 8.07 | 16.84 |
| Period 11, phase 5 | 22.14 | 21.09 | 7.29 | 16.84 |

**Table 9.** Mean joint test percentages over three generator seeds on one primary checkpoint. All run 240 learning events.

The period-11 and concentrated controls each make 2,291 generator calls over 25,200 primary ticks. Their difference is +2.43 pp, driven mostly by seed 33 (+7.81 pp); the other two differences are −0.26 pp each. Same-objective, timing-specific recalibration reverses the average advantage: concentrated 10.33% versus period-11 8.94%. The original generator loses substantial accuracy under every schedule. The observation concerns temporal placement, not successful autonomous learning.

### 9.2 Why interleaving can matter

Let P denote one primary state transition and Q one generator activation, including its alteration of the input. Generally P(Q(s,h)) differs from Q(P(s,h)): Q observes the state produced by P, while P depends on the input determined by Q. Equal event counts do not imply equal compositions. The imposed schedule is not itself emergent; the resulting trajectory through state and weight space is an outcome of the interacting transitions. A conventional network with equivalent state and unrolled interleaving could reproduce it; the tick system exposes this interaction directly.

## 10. Crossed replication of generator timing

The protocol was fixed before the new runs. We cross the historical sequential primary checkpoint with three independently initialized 2,400-update joint-training checkpoints, and cross each with three existing generators (seeds 11, 22, 33). Every pair uses a fresh deployment stream (seed + 20,000), the same primary checkpoint, task order, 8 lanes, 240 weight updates, and 25,200 primary ticks per lane. No true labels are used for deployed updates. No endpoint is selected on held-out accuracy. The primary contrast is period-11 versus concentrated activity, with exactly equal per-interval call counts. An irregular control selects the same number of distinct ticks per interval by fixed seeded sampling, isolating regular spacing from distributed activity. Phase 5 is also evaluated on the historical checkpoint (same total calls, but potentially different counts per interval). All 39 conditions have 2,291 generator activations. Projection refreshes differ, so full FLOPs are not exactly matched. The generator and primary weights start identically within each pair.

### 10.1 Final held-out accuracy

| Primary | Initial | Burst | Period 11 | Irregular | Δ vs burst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 49.22 | 12.93 | 16.49 | 17.01 | +3.56 |
| Joint seed 11 | 5.47 | 0.87 | 0.95 | 0.95 | +0.09 |
| Joint seed 22 | 16.67 | 5.73 | 5.21 | 4.86 | -0.52 |
| Joint seed 33 | 21.61 | 4.77 | 5.82 | 5.30 | +1.04 |
| Overall | 23.24 | 6.08 | 7.12 | 7.03 | +1.04 |

**Table 10.** Mean joint task accuracy (%); three generator seeds per primary checkpoint. Δ in pp.

The primary contrast is +1.04 pp across the 12 matched pairs (4 wins, 4 ties, 4 losses); the irregular control contrast is +0.09 pp. On the historical checkpoint alone the new-stream difference is +3.56 pp, compared with +2.43 pp in the previous stream. Shifting the period-11 phase by five ticks changes mean historical endpoint accuracy by -0.17 pp. These are descriptive crossed comparisons, not 12 statistically independent primary models.

### 10.2 Consequences beyond aggregate accuracy

For the periodic versus concentrated schedule, the final primary weight-vector L2 difference ranges from 0.09953 to 0.46210 (mean 0.22152); final carried state L2 difference ranges from 4.25175 to 55.62460. These are differences between endpoints initialized identically, not distances from the initial model. In particular, a tie in accuracy need not imply the same acquired machine. A first-event audit starts both arms with identical weights, carried state and seed. After exactly ten calls and 105 ticks, all 12 periodic–concentrated pairs already differ in their updated weights (L2 range 0.00115– 0.00276). The intervention changes the state, the generated target and the gradient before any earlier learning divergence can accumulate.

### 10.3 Paired results and audit

| Primary / generator | Burst | Period 11 | Irregular | Δ vs burst | Weight L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential / 11 | 12.76 | 11.20 | 10.94 | -1.56 | 0.17969 |
| Sequential / 22 | 11.98 | 11.98 | 13.80 | +0.00 | 0.19974 |
| Sequential / 33 | 14.06 | 26.30 | 26.30 | +12.24 | 0.40789 |
| Joint seed 11 / 11 | 0.52 | 0.52 | 0.52 | +0.00 | 0.15394 |
| Joint seed 11 / 22 | 1.04 | 1.04 | 1.30 | +0.00 | 0.46210 |
| Joint seed 11 / 33 | 1.04 | 1.30 | 1.04 | +0.26 | 0.14493 |
| Joint seed 22 / 11 | 5.47 | 5.47 | 5.21 | +0.00 | 0.12566 |
| Joint seed 22 / 22 | 3.91 | 3.65 | 3.65 | -0.26 | 0.09953 |
| Joint seed 22 / 33 | 7.81 | 6.51 | 5.73 | -1.30 | 0.20667 |
| Joint seed 33 / 11 | 1.56 | 1.30 | 1.30 | -0.26 | 0.25556 |
| Joint seed 33 / 22 | 5.99 | 6.77 | 6.25 | +0.78 | 0.21263 |
| Joint seed 33 / 33 | 6.77 | 9.38 | 8.33 | +2.60 | 0.20995 |

**Table 11.** Every matched pair; percentages except differences (pp) and L2. Generator seeds are reused across primary checkpoints.

Independent per-region and per-module inference replay verified 39 endpoint checkpoints, 117 task panels and 14,976 held-out residue triplets. Each test panel uses 15 same-task warmup beats from the training IDs followed by the 128 held-out IDs. The replay verifies endpoint predictions, not a second full training run. The paired parameter differences, curves, raw predictions, source checkpoints and frozen protocol accompany this manuscript. Limitations: the same split is shared across all checkpoints, and the generators were originally trained against the historical network, not the joint-training checkpoints. A poor result on a joint checkpoint can therefore reflect transfer of the generator to an unfamiliar primary state. Timing effects cannot be equated to reliable learning gains. The test does not compare against a different architecture implementing an equivalent interleaved transition system; it does not establish uniqueness of ticks, autonomous scheduling, or a beneficial optimum period.

### 10.4 Additional cadence and cost observations from the subsequent manuscript

The later experimental revision records the period-2 generator pilot: 12,600 calls versus 2,291 for period 11. On the expanded checkpoint both schedules ended at 20.66% mean validation accuracy; mean test accuracy changed from 16.49% to 16.67%, with paired changes of −1.82, +0.26 and +2.08 pp. This extends the phase study to 42 runs. The first burst of ten deterministic calls sees the same seed, task and primary state; after initialization the remaining nine leave the averaged generator state unchanged. Evenly spaced calls observe states that have evolved since earlier generator activity.

A change in period also changes effective memory in tick units. With a per-call averaging coefficient of 0.5, direct retention has a half-life of eleven ticks at period 11 but two ticks at period 2. Matching direct decay would use a retained fraction of approximately 0.882 per period-2 call, which remains untested. The primary state can preserve earlier influence indirectly through feedback. The timing intervention is not an isolated test of period independent of memory.

The 12-pair mean timing gain is sensitive to one +12.24 pp pair: excluding it leaves approximately +0.024 pp. In the equal-example dense comparison, the clocked model uses approximately 989,040 forward matrix multiply–accumulates per example versus 14,688 for the dense model, even with cached input projections. The approximately compute-matched dense comparison uses 161,607 updates versus 2,400 for the clocked model. These figures are forward-work proxies, not complete FLOP or wall-time accounting.

### 10.5 Expression as an independently timed transition

The foregoing experiments vary when practice signals act on a learner. A separate later experimental series asks what must survive when the learner expresses information. The six-backbone language system inherits a 463,365,000-tick checkpoint, uses a 3/5/7-based scheduler, and emits a shared text fragment every 525 native ticks. Unlike Sections 9–10, these experiments hold model weights fixed. They do not demonstrate learning.

Let a scheduled event advance the state by a transition F, and let an emission event have two parts: readout e = R(S) and a rebind B(S,e). The shared text becomes part of the input to subsequent computation. In the accelerated language implementation, historical regional positions are frozen and the old terminal residual is duplicated into newly created or retokenized positions. The original state transfer is compared with a fresh-terminal policy that zeros residuals only at newly bound positions and a full-reset control that removes all regional residuals. The text prefix, frozen weights, routing, readout and native cadence remain unchanged; full reset invalidates the affected caches. No repetition penalty or answer-conditioned intervention is introduced.

| Problem and boundary policy | Repeated 8-gram fraction | First short cycle (ticks) |
|---|---:|---:|
| Trigonometry, carry | 67.47% | 45,675 |
| Trigonometry, fresh terminal | 49.40% | None detected |
| Arithmetic, carry | 35.74% | 96,075 |
| Arithmetic, fresh terminal | 15.26% | 114,450 |
| Arithmetic, full reset | 15.26% | 114,450 |

**Table 12.** Five completed trajectories at the initial inspection of the boundary experiment. Each ran 256 expression decisions, 134,400 native ticks and 1,280 transformer layer invocations. Repeated 8-gram fraction is one minus distinct contiguous eight-fragment windows divided by total windows. A short cycle is four successive identical blocks of 1–16 fragments. Sentence-level repetition can occur beyond this criterion. The trigonometry full-reset arm had not completed at this inspection and is excluded.

All five answers were incorrect and none terminated naturally. The arithmetic fresh-terminal trajectory constructed and simplified an equation before reporting 24 rather than the correct 16, then repeated newlines. The original carry condition repeatedly reported 68. Maximum sampled mean native end-of-generation probability across six backbones rose from 0.218% to 2.722% (fresh terminal) and 2.865% (full reset). These are sampled maxima, not termination rates. Fresh-terminal and full-reset arithmetic emitted identical sequences over all 256 decisions despite different historical residual states.

In the earlier eight-run expression audit, all trajectories developed short cycles, including disconnected arms. In the 24-trajectory causal-fork study, suspending recurrent invocations left the next 96 expression decisions unchanged in two otherwise recurrent cases. These controls distinguish the continuation of internal activity from its contribution to expression. They do not establish that the historical state is devoid of information, nor that the system has learned when to remove it.

## 11. Discussion

The architectural distinction is between output boundaries and computational boundaries. Leakage constrains accumulation; partitioned state and incremental modules change how computational consequences propagate. The new generator occupies its own logical temporal slot and can influence primary state within a prediction interval. Its effects on subsequent weights depend on when it acts, even when its parameters, number of activations, and learning rule remain fixed. This is an operational form of emergent interaction: the schedule is imposed, but the resulting learning trajectory is not separately prescribed. It does not imply that an equivalent transition system cannot be implemented in a feedforward unrolling or another recurrent architecture. The periodic schedule did not reliably improve the original acquisition pilots, and the new temporal results do not resolve the problem of destructive generated learning. Backward transfer, resource-bounded growth, and generation remain distinct empirical questions. The expression experiments extend the original separation of state evolution, prediction and optimization: a completed output can become an input to the next process without requiring the previous terminal residual to be reproduced. A proposed fourth distinction is between retained information and continuing functional influence. Selective dissolution denotes the loss of a specified task-relevant causal contribution, not necessarily erasure of its underlying state. The companion paper [Computational Tick Lineage](https://github.com/AlterProgramming/Forge/blob/104c9d27a0324aca46d27aa51b4eda3781c59ce4/research/papers/computational-tick-lineage.md) develops operational measures of that influence. Here the question is how event placement, rebind policy and ongoing recurrence jointly organize the conditions for new computational activity. We conjecture that useful temporal organization may enable formation, participation, transformation and dissolution of computational structures. The experiments do not establish the existence of autonomous selection among these phases.

## 12. Reproducibility and independent reconstruction

The originating Mac workspace was not accessible to this authoring environment. The empirical values in Tables 2–6 come from the experiment handoffs, not from independent replay of the original checkpoints. The originating reports state that replay checked 756 long-training checkpoints, 297 continual checkpoints, 189 continuity checkpoints and 3,456 predictions, 231 leaky-state checkpoints, and 66 spatial validation checkpoints with 36 held-out panels. These are reported provenance, not newly verified counts. An independent arithmetic audit recomputed all architecture parameter counts, the clock period (105), uniform chance (0.9524%), the 7.55 pp long-training gap reduction, and direct retention values. Conditional on 128 test integers per seed, the spatial means correspond to 285/384 versus 279/384 joint predictions and 373/384 versus 345/384 mod-7 predictions. The three joint differences are consistent with −33, +5, and +34 correct predictions; their mean is 1.5625 pp. These inferred counts are not a substitute for raw predictions. The accompanying reconstruction implements the six-region recurrence with 5,583 parameters, 105-tick reads and detached gradients, 210-tick Adam updates, 96 lanes, 0.003 learning rate, and gradient clip 1.0. The original split generator, distributed coordinate map, initialization and stream were not available. Independent choices were a seeded 768/128/128 split and a seeded training stream; the distributed control takes two coordinates from each of four other regions. Evaluation uses 15 prior training IDs and a final held- out ID. It is an independent implementation, not bitwise replay. All six independently reconstructed 1,200-update runs completed. Their test means are below. The original figures should not be treated as independently reproduced unless the endpoint agreement and protocol match are established.

| Reconstruction | Mod 3 | Mod 5 | Mod 7 | Joint |
| --- | ---: | ---: | ---: | ---: |
| Ring | 76.04% | 91.67% | 94.79% | 66.67% |
| Distributed | 72.92% | 78.39% | 95.83% | 61.72% |

**Table 7.** Newly executed independent reconstruction; not the originating runs.

The ring–distributed gap is +4.95 pp (below five points), with seed differences of −14.84, +35.16, and −5.47 pp. Ring and distributed endpoints are 7.55 and 10.94 pp below the reported original means, respectively. The reported mod-7 advantage did not replicate (−1.04 pp here). Explicit per-region replay reproduced all six endpoint accuracy vectors, with RMS differences below 0.000001. This verifies our reconstruction’s saved endpoints, not the originating checkpoints.

### Limits and scope

These experiments use small integer domains and a shared data split; they do not establish exact arithmetic on unseen bit lengths or language generalization. The new primary checkpoints include three independently initialized joint-training runs and one historical sequential checkpoint, not four independent curricula. Generator seeds cross these checkpoints and are not independent observations within each group. The generator uses externally supplied task cues and training IDs; its activation period and update cadence are externally fixed. Archive/reconstruction and autonomous scheduling are untested. The expression studies are exploratory, frozen-weight tests of two problems in a distinct six-backbone architecture; native ticks are not equivalent to transformer layer invocations. A stronger follow-up would cross state transfer with emission cadence under matched tick and actual layer-call budgets, at verified common-prefix roots. Compare relative-difference transport, localized removal, sham and restoration; measure meaningful intermediate computations, completion, causal effects and final correctness, not just lower repetition. Such a design can separate a timing effect from a state-rebinding effect.

## 13. Conclusion

We have separated prediction, numerical state evolution, and optimization, and have integrated generation as another timed computational activity. The earlier ring experiments establish viable continuous computation, not a universal clocking advantage. The structural-growth pilot shows improvement of old tasks during new-task acquisition. The temporal follow-up establishes that matched amounts of generated computation can lead to different learning trajectories; across 12 matched pairs, the periodic-versus-burst endpoint mean is +1.04 pp. This does not establish a robust accuracy advantage or autonomous improvement. The research direction is bounded cumulative development: determine when existing computations should be reused, extended, archived and reconstructed, while allowing generation to interact with the same ongoing runtime. These proposals are not yet results. The present evidence supports treating temporal placement as a controllable causal factor alongside weights, state, structure, and learning objectives. The additional expression evidence motivates a complementary principle: a system may need to continue computing without indefinitely reproducing the conditions that generated its last expression. The relevant temporal organization includes both the persistence of useful information and the changing influence of the processes that produced it. This is an additive research hypothesis, not an established mechanism for self-improvement.

## References

[1] Koutník, J., et al. (2014). A Clockwork RNN. Proceedings of the 31st International Conference on Machine Learning, PMLR 32. https://proceedings.mlr.press/v32/koutnik14.html

[2] Darlow, L., et al. (2025). Continuous Thought Machines. Advances in Neural Information Processing Systems. https://papers.nips.cc/paper_files/paper/2025/hash/1f1628d502c62ef3725fb3b0b8eb4219- Abstract-Conference.html Clockwork RNNs [1] provide precedent for recurrent modules at different rates. Continuous Thought Machines [2] provide precedent for an internal computational time dimension and synchronization-based readout. This work uses externally fixed, positive soft gates and a recurrent state carried across output boundaries; it does not claim priority for multi-rate recurrence or internal time.

## Additional experimental evidence and cumulative record

- [Six-model expression audit, run 49587434416](https://github.com/AlterProgramming/Forge/actions/runs/49587434416).
- [Expression causal forks, run 49183792296](https://github.com/AlterProgramming/Forge/actions/runs/49183792296).
- [Expression boundary state transfer, run 49611092398](https://github.com/AlterProgramming/Forge/actions/runs/49611092398); [source](https://github.com/AlterProgramming/Forge/blob/241c04f99c5b58128186530d7ccc3e49efc923dd/experiments/rhythm_expression_boundary.py).
- Original manuscript: Computational_Rhythm_Revised.docx (3 December 2026). Subsequent manuscript: Computational_Rhythm_Revised_v2.docx (An Experimental Study of Multirate Recurrent Computation, Persistent State, and Incremental Learning). Both remain archived in their original forms. This Markdown edition restores the original title and subtitle and retains the detailed originating experimental tables while integrating later cadence, cost and expression findings. Figures in the later Word manuscript are not reproduced in this text edition.

## Originating experiment records

The following paths are relative to the user’s local modulo_research/ directory and identify the reported evidence. They were provided in the session handoffs and have not been independently opened here. ramp_clock_pilot/REPORT.md; plain_arithmetic_pilot/REPORT.md state_slice_pilot/REPORT.md; variable_pace_pilot/REPORT.md; ramp_rate_length_pilot/REPORT.md long_training_pilot/REPORT.md; results/thresholds.csv continual_pilot/REPORT.md; results/verification.json; results/paired_attainment.csv state_continuity_pilot/REPORT.md; results/state_magnitude.csv; results/test_predictions.csv leaky_state_pilot/REPORT.md; results/rms_thresholds.csv spatial_clock_pilot/REPORT.md; results/test_rms_by_tick.csv; run.py Companion records: Clocked_Recurrence_Reconstruction.zip; Module_Acquisition_Experiment.zip; Third_Task_Acquisition_Experiment.zip; Clocked_Dense_Comparison.zip; Rollout_Generation_Experiment.zip; Temporal_Generation_Experiment.zip; Temporal_Timing_Replication.zip. The new replication archive includes the frozen protocol, executable code, source checkpoints, per-run logs, final weights and independent inference replay. Author and venue fields remain unspecified.