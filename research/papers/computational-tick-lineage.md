# Computational Tick Lineage: A Provisional Theory of the Evolution of Differences in Persistent Neural Dynamics

Working paper 0.5 · 15 December 2026

**Status:** Living theoretical formulation and cumulative empirical research record; not a peer-reviewed or completed theory.

[PDF of version 0.2](computational-tick-lineage.pdf) · [Data and reproduction guide](computational-tick-lineage/README.md)

### Abstract

A persistent computational system admits two distinct objects of study: the outputs it produces and the evolving processes from which those outputs emerge. Computational tick lineage is a provisional framework for studying the latter at native temporal resolution. We ask how differences between computational histories evolve, participate in subsequent transitions, and cease to participate, and whether that evolving organization can eventually constitute a productive resource complementary to parameter capacity. When two executions of a neural network receive identical future inputs, how does a difference in their past reach a later answer? We follow that difference through 1,680 native ticks in two frozen checkpoints of a modular-arithmetic network. Of 320 local perturbations, 108 altered both the choice of a past state and the choice of a communication route. In every one of those pairs, the history index changed first. The route changed a median of 102.5 ticks later. In 23 late events, restoring the original index in a one-tick reconstruction reduced the median distance between the two regional states from 0.01575 to $7.97\times10^{-7}$. Only 48 of the 108 pairs produced a different decoded answer. Of 70 changed answers, two became correct and four became incorrect. A further 64 paired histories show how local differences can grow during global contraction. We call the measured trajectory of a difference its **computational tick lineage**. The evidence links a history read to an immediate state change and leaves its contribution to useful computation open. A separate language-generation assay shows that removing copied terminal residuals reduces repetition without restoring correctness. We introduce functional dissolution as a conjecture about the selective loss of causal influence, distinct from erasing retained information.

## 1. Research position

The tick-based architecture is the experimental substrate of this research program. Its recurrence is not an intermediate implementation to be discarded when a particular output metric is disappointing. The task is to understand, characterize, and ultimately improve the processes it realizes. This is a methodological commitment, not a claim that the architecture is optimal.

We distinguish observation (what transformations and interactions occur), characterization (their temporal, geometric, statistical and causal properties), and exploitation (whether those properties can be organized into useful capabilities). Output prediction is a legitimate observable but does not exhaust the first two objectives. A difference of magnitude $10^{-6}$ is neither intrinsically important nor intrinsically negligible: its subsequent trajectory, reproducibility and consequences determine the warranted interpretation.

The long-term motivation is to understand whether computational time can complement parameter capacity, particularly under fixed training-data exposure. Equal epochs, equal parameter count and equal compute are distinct comparison regimes. A claim of computational efficiency additionally requires resource accounting; a claim about arithmetic transfer requires verified data splits. We do not infer parameter substitution or autonomous learning from the observations in this paper.

<!-- page -->

### A difference that took 630 ticks to reach an answer

We perturbed the four-coordinate state of region 6 by a distance of $9.76\times10^{-7}$. For 304 ticks, the perturbed network and its unperturbed copy chose the same communication routes and the same history indices. At tick 305, region 4 read its right neighbor at lag 24 instead of 23. The distance between the two networks rose from $7.26\times10^{-7}$ to 0.01039 in one update. Their routes still agreed.

![State distance for the highlighted pair, with its first changed read, route and answer.](computational-tick-lineage/figures/01-trajectory.png)

**Figure 1.** Checkpoint B, seed 832, case 5. The vertical axis is logarithmic. This pair had the largest peak gain at the smallest perturbation scale. We selected it to illustrate the timing of events.

The first route changed at tick 376. At tick 630, the sixth answer changed from 46 to 44. The problem was $733\bmod 113$. The correct answer was 55. Accuracy alone would miss the entire sequence.

<!-- page -->

## 2. A provisional dynamical formulation and lineage measurements

The question is whether a difference introduced at one time can affect which computation occurs later. To answer it, we need to distinguish the state the network exposes, the decisions it makes during an update, and the answer it eventually returns.

### A paired trajectory

Let $z_t$ include the regional vectors, history buffers, delay variables, generator state and other quantities needed for the next update. The external input is $x_t$, the clock features are $\phi_t$, and $\xi_t$ denotes any supplied randomness. The parameters $\theta$ remain fixed.

$$
z_{t+1}=F_\theta(z_t,x_t,\phi_t,\xi_t), \qquad s_t=P(z_t)=(s_t^1,\ldots,s_t^6).
$$

The projection $P$ exposes four coordinates per region in the modulo implementation, but the framework does not require that dimensionality or a particular readout. Its complete state includes the buffers and controller variables needed to determine subsequent transitions; equality in the public projection does not imply equality of complete state. At the boundary $t=0$, two copies differ by a specified intervention or a preceding input. We then match their external inputs, clock schedules and random draws. The internal signals that each network derives from these inputs remain free to differ.

$$
\Delta_t=P(z_t^1)-P(z_t^0), \qquad \mathcal L_{[0,T]}=(\Delta_0,\Delta_1,\ldots,\Delta_T).
$$

A **computational tick lineage** is this ordered difference under a stated intervention, projection and continuation. The same earlier histories can yield different lineages under different future inputs. A lineage therefore belongs to the comparison. We make no assumption that a particular concept or algorithm persists inside either copy.

A schematic regional transition in the modulo system is

$
s_{t+1}^r=\alpha s_t^r+G_\theta^r(s_t^r,x'_t,m_t^r,\phi_t),
$

where $\alpha=0.99$ in ordinary active regions and $m_t^r$ includes delayed neighboring vectors and a selected route. This is an abstraction, not a replacement for the native kernel. The 3-, 5- and 7-tick phases and the 11-tick generator schedule distinguish the temporal organization from a single 105-tick block. A block boundary is not a reset.

Where the transition is differentiable and the perturbation remains sufficiently small, the complete-state difference approximately follows

$
\delta z_{t+k}\approx J_{t+k-1}\cdots J_t\delta z_t,
$

where $J_t$ is the local derivative of the complete transition with respect to state. Routing, rounded delays and finite-precision arithmetic can invalidate this local approximation; a perturbation may change the very transition sequence through which it evolves. Norm growth is not evidence of learning or chaos. A closed, deterministic, finite-state system eventually repeats under fixed transition conditions, but this does not imply short periods; a driven system can exhibit changing activity. Bounded magnitudes do not imply unbounded independent memory.

<!-- page -->

### Magnitude, distribution and direction

Write $d_t=\lVert\Delta_t\rVert_2$ and $d_{t,r}=\lVert\Delta_t^r\rVert_2$. The ratio $d_t/d_0$ measures attenuation or growth relative to the realized initial difference. We report the absolute peak alongside the peak ratio. For $d_t>0$, define

$$
p_{t,r}=\frac{d_{t,r}^2}{d_t^2}, \qquad H_t=-\frac{\sum_{r=1}^6 p_{t,r}\log p_{t,r}}{\log 6}.
$$

Dispersion $H_t$ ranges from zero for one region to one for equal shares. We take $0\log 0=0$ and leave $H_t$ undefined when the entire difference vanishes. The cosine of consecutive nonzero differences measures directional continuity. A trajectory may spread or turn even as its magnitude falls.

### Measurement vocabulary and its extensions

Historical divergence, dispersion, directional continuity and attenuation describe paired differences. Regional arrival is the first crossing of a declared regional-distance threshold, not a causal edge. Routing and delay displacement count mismatches in discrete choices. Phase-conditioned measurements describe associations with the native schedule until phase interventions establish causality. Renewal describes regrowth from a trough; report absolute regrowth and zero intervals separately rather than divide by an artificial floor. Native throughput is the number of ordinary executed ticks per measured wall-clock second, not the magnitude or value of a lineage.

Additional measurements include local transition yield (the distribution of first crossings and choice changes per tick and perturbation scale), lineage recurrence (similarity to an earlier direction or subspace under magnitude-matched null trajectories), cross-lineage interaction (the four-run contrast in C4), and counterfactual dependence graphs (candidate edges tested by interventions rather than correlated arrival).

These measures do not require a prediction change. They are provisional working definitions, not claims of priority over existing dynamical-systems concepts.

<!-- page -->

### Functional lifetime and expression

We extend the lineage framework with a distinction between physical persistence, informational availability and causal participation. A retained difference may lose its influence on one readout while continuing to affect another. Conversely, a repeated state may impede the formation of a useful successor. We call the conjectured reduction of a structure's task-relevant causal influence **functional dissolution**. It need not mean erasure of the underlying values.

For a specified localized state intervention $U$, matched continuation and future observable $Y$, define an effect at horizon $h$ by

$
A_U(t,h;Y)=D\big(Y_{t+h}^{\mathrm{intact}},Y_{t+h}^{\mathrm{intervened}}\big).
$

Here $D$ is a declared distance or task-relevant contrast. The intervention and observable define the claim; a zero effect for one observable is not evidence of global absence. With a numerical tolerance and a prespecified horizon window, we can identify intervals of measurable influence and subsequent loss of influence. Restoration and matched sham interventions are needed to distinguish genuine loss of participation from an insensitive readout.

An expression is both an observable event and a new input to future computation. A useful computational lineage may exhibit formation, participation, transformation and dissolution, without those phases necessarily occurring in a fixed order. The information produced by a computation may remain available in text or internal history after the computational process that produced it loses its influence. The expression experiments in Section 8 provide an initial intervention on this distinction; autonomous selective dissolution is not established.

### Computational reorganization under architectural invariance

A persistent system may reorganize the use of existing computational resources without adding or removing them. Architectural capacity and realized computational organization are distinct. Let \(G_t\) be an effective interaction graph estimated over a fixed observation window at lifetime tick \(t\), using matched inputs, phase and intervention protocols. Define

$
\mathcal R(t,\Delta)=\frac{d(G_t,G_{t+\Delta})}{\Delta}.
$

For a first implementation, use the mean absolute difference of aligned, normalized intervention-effect edge weights; report absolute effect magnitudes separately so normalization cannot hide global attenuation. Compare independent repeated windows at the same checkpoint to estimate the measurement noise floor. Match reset position, input distribution, observation duration and perturbation scale. Distinguish frozen-checkpoint comparisons from within-lifetime learning.

Five forms of reorganization are proposed: recruitment (increased participation of existing resources), specialization (differentiation of regional roles), consolidation (persistence of formerly transient interactions), recomposition (participation of established computations in later computations), and dissolution (loss of established structures). Effective participation and pathway counts are descriptive proxies, not causal graphs. A pathway requires controlled intervention evidence; recomposition requires a test of the dependence of a later computation on an earlier one.

Historical reports from the Original lifetime motivate this hypothesis: effective modules per region reportedly increased from 3.79 to 4.25, effective pathways from 12.77 to 16.75, and two-step chains by 27.2%, with unchanged architectural size. These figures are provisional until the source artifacts, definitions and matched-window controls are independently recovered. They are not new results of this paper.

The fixed-shape continuation policy provides a prospective test: preserve each arm's existing dimensions and compare successive checkpoints within that arm. Across arms, control for size and intervention policy; do not treat the growth-policy boundary as an unchanged learning rule. A blinded fingerprint assay should test whether anonymous held-out windows can be assigned to their lifetime above chance using organizational features, excluding architecture size, clock and checkpoint identifiers. Split by checkpoint and input seed to avoid leakage.

### Relation to earlier work

Transient network states can support readout of earlier inputs [1]. Echo-state analyses ask when the effects of initial conditions vanish under continued driving [2]. Here we examine a finite interval and a partial observation. We use finite perturbations at several scales [3] and record discrete choices alongside state distances. These measurements complement local linear analysis of recurrent networks [4]. They do not estimate a Lyapunov exponent or establish asymptotic convergence.

<!-- page -->

## 3. Experimental design

Each network processes a dividend and divisor for 105 ticks. At each tick, a region receives its own state, a shared input signal, two delayed neighbors and an optional message from another region. A read index specifies **when** to sample a neighbor. A route specifies **which** additional source to use, including the option of no additional message. These are separate decisions.

Each neighbor has a continuous delay variable. The kernel rounds it to a lag from 0 to 32 ticks. It selects a route by the highest eligible score. A small change can therefore leave both decisions intact for many updates. Gate schedules repeat over 105 ticks, with regional periods of 3, 5 and 7. The shared generator updates every 11 ticks. Input boundaries preserve the state.

### Frozen checkpoints and matched continuations

| Checkpoint | Training ticks | Seeds | Local pairs | History pairs |
|:---|---:|---:|---:|---:|
| A | 651,000,000 | 831–834 | 160 | 32 |
| B | 632,730,000 | 831–834 | 160 | 32 |

**Table 1.** Training ticks identify the inherited weights. Each case began with a fresh runtime. The four seeds index evaluation inputs and perturbations. The checkpoints share an architecture and are the only two weight sets tested.

For each checkpoint and seed, we sampled eight cases. Four examples with a common divisor established the initial state. In every case, a matched suffix of 16 examples with a different divisor supplied 1,680 further ticks.

**Local perturbation.** We added a scaled unit vector to one region and copied its new value into the current history slot. We left earlier slots intact. Five amplitudes shared the same initial state, suffix, region and direction. Cases cycled through the six regions, so regions 1 and 2 were sampled twice per seed. The 320 local pairs represent 64 starting conditions.

**History contrast.** From the common initial state, each copy received one more example. The divisor and quotient matched, while the remainder differed. The two copies then received the same suffix. Their history buffers and delay variables could already differ at its start. We analyze these 64 pairs separately.

### What the experiment recorded

Let $\tau_D$ denote the first suffix tick with any unequal history index and $\tau_R$ the first tick with any unequal route. We index ticks from 1. Each pair provides 20,160 index comparisons and 10,080 route comparisons. If no mismatch occurs by tick 1,680, we treat the observation as right-censored. These event times concern decisions. A continuous variable may have begun to drift much earlier.

The original jobs [E1] used the native float32 recurrence, with oracle and special-memory access disabled. Repeated baseline traces were bitwise identical. We recomputed state differences in float64 from both archived trajectories. The following event-order, replay and answer analyses are retrospective.

<!-- page -->

## 4. History access changed before routing

Of the 320 local pairs, 108 differed in both decisions and 212 differed in neither during the observation window. We checked membership and first-event times in each trace. **In all 108 pairs, the first history-index mismatch preceded the first route mismatch.** The median interval was 102.5 ticks, with a range of 11 to 294. These 108 pairs came from 61 starting conditions.

| Nominal norm | A / 32 | B / 32 | Both / 64 | First read | Route lag | Answer changed |
|:---|---:|---:|---:|---:|---:|---:|
| $10^{-6}$ | 5 | 3 | 8 | 1,103 | 132 | 1 |
| $10^{-5}$ | 2 | 4 | 6 | 481 | 104.5 | 3 |
| $10^{-4}$ | 3 | 6 | 9 | 657 | 99 | 3 |
| $10^{-3}$ | 13 | 12 | 25 | 202 | 104 | 8 |
| $10^{-2}$ | 28 | 32 | 60 | 47.5 | 96.5 | 33 |

**Table 2.** A and B count pairs with both mismatches. Each checkpoint contributes 32 pairs per amplitude. First read gives the median $\tau_D$ and route lag gives median $\tau_R-\tau_D$, in ticks among affected pairs. The last column counts pairs with at least one changed answer in 16 comparisons.

All 108 distances fell below their own starting value at least once before the first index mismatch. One tick before the mismatch, 104 were below it. In 105 pairs, distance reached 0.1 before the first route mismatch. The other three reached it on that tick. The threshold is descriptive. At thresholds of 0.01 and 0.2, the corresponding counts strictly before the route change were 108 and 84.

![First history and route differences in all eight affected pairs at the smallest scale.](computational-tick-lineage/figures/02-first-events.png)

**Figure 2.** At $10^{-6}$, the earliest index mismatch occurred at tick 305. Stopping after the first 105-tick example would have missed all eight. Across all amplitudes, 45 of 108 first index mismatches fell beyond that first example.

### Two very different outcomes at the smallest scale

In the 56 pairs with unchanged decisions, the largest peak distance was $5.29\times10^{-6}$. In the other eight, peaks ranged from 0.881 to 2.628. Across all 64 pairs the median peak gain was 2.36, while the maximum was about 2.69 million. Eight of the 64 starting conditions lost a mismatch at a larger amplitude after showing one at a smaller amplitude. A single threshold in perturbation size would miss this behavior.

<!-- page -->

## 5. What changed in the first divergent update?

The event ordering leaves a question about mechanism. A change in the read index could accompany a jump caused elsewhere in the state. To isolate the immediate contribution of the read, we reconstructed that update and changed only the selected index.

### Localizing the difference

At the first mismatch, 107 of the 108 pairs differed at one neighbor read. One pair differed at two. In 107 pairs, a region with a changed read also had the largest regional distance after the update. The exception is informative. At checkpoint A, seed 831, case 7, the receiver accounted for only 8.2% of the squared distance at tick 17. Reading a different slot need not make a region the largest contributor.

### A one-tick exchange

We used every first mismatch after tick 420. These 23 pairs span 13 starting conditions. The archive omits the initial hidden state of the shared generator. Reconstructing it from recorded regional states for four blocks gives at least 38 refreshes. Each halves the contribution of the unknown starting value. We held the recorded routes fixed and evaluated the regional update in float64, first with the original indices and then with the baseline indices in the perturbed copy. The copied indices addressed that copy's own buffer.

![Distance before and after restoring the baseline history index for 23 one-tick replays.](computational-tick-lineage/figures/03-replay.png)

**Figure 3.** Each line joins two evaluations of the same update. Crosses show the larger of the two distances between reconstructed and recorded states under the original indices. Several restored distances are as small as the reconstruction error.

The median distance fell from 0.01575 to $7.97\times10^{-7}$. Every restored distance was below 0.026% of its paired original distance. Conversely, giving the baseline copy the perturbed index brought it within a median of $7.99\times10^{-7}$ of the reconstructed perturbed state. The largest unmodified one-step reconstruction error was $1.03\times10^{-6}$.

The exchange follows the logic of interchange interventions [5]. It isolates the read's immediate contribution in the reconstructed updates. It leaves two questions open. What drove the delay across its rounding boundary? Would correcting that one read also prevent the later route or answer change? The replay ends after one tick.

<!-- page -->

## 6. What remains as histories converge?

The 64 history contrasts began with different experiences. All differed in a read index at the first common tick. In 29, a route differed on that same tick. The strict ordering in Section 4 therefore depends on how the difference was introduced.

| Checkpoint | Boundary | Tick 21 | Tick 105 | Tick 420 | Tick 1,680 |
|:---|---:|---:|---:|---:|---:|
| A | 8.751 | 3.306 | 0.831 | 0.360 | 0.268 |
| B | 8.551 | 3.540 | 0.611 | 0.364 | 0.276 |

**Table 3.** Mean distance across 32 paired histories per checkpoint. The final distance was smaller than the boundary distance in all 64 pairs. Intermediate distances could rise.

### Local growth during global contraction

Across 107,456 adjacent-tick comparisons, the total distance fell 63,696 times. At least one regional distance grew on 58,025 of those steps (91.1%). Requiring both changes to exceed 0.001 in absolute magnitude left 55,579 such steps. This establishes coexistence of local growth and global contraction. It does not identify a transfer between two regions.

The local probes show a related distinction. At $10^{-6}$ the mean dispersion rose from 0.011 to 0.820 in A and from 0.031 to 0.819 in B between ticks 1 and 105. No pair at that scale changed an index during those ticks. A small difference can spread well before the network changes which history it reads.

![The public state vectors agree bit for bit on ticks 18 through 26 and separate on tick 27.](computational-tick-lineage/figures/04-equal-states.png)

**Figure 4.** Checkpoint B, seed 833, case 3, region 4 perturbed at $10^{-6}$. The public vectors agree bit for bit on ticks 18 through 26. At tick 27, region 5 reads region 4 at lag 26, the perturbed boundary slot. Only region 5 differs after this update. Neither copy changes its choices relative to the other during the full suffix.

### A limit on what the visible state can tell us

If the next visible state were a deterministic function of the current visible state, input and clock alone, equality at tick 26 would force equality at tick 27. The observed distance of $1.33\times10^{-7}$ rules out that description for this pair. At tick 27, both copies read the same address, which held different values. This observation also corrects the earlier renewal measure. Dividing by a zero trough with an artificial floor produced a ratio near $10^{294}$. We instead report a zero interval and the subsequent absolute peak of $2.54\times10^{-6}$.

<!-- page -->

## 7. When does an internal difference matter for prediction?

We applied each checkpoint's frozen ten-bit readout to the archived states at the end of every 105-tick block. We reconstructed the operands from the sampling code and the original seeds. This gives 16 paired answers per suffix. The original traces record states and choices. The answer comparisons below come from this separate decoding step.

| Local pairs | Pairs | Pairs changing an answer | Changed answers | Corrected | Lost |
|:---|---:|---:|---:|---:|---:|
| Both choices changed | 108 | 48 | 70 / 1,728 | 2 | 4 |
| Neither changed | 212 | 0 | 0 / 3,392 | 0 | 0 |

**Table 4.** Each comparison uses the same problem in both executions. Corrected counts wrong-to-right changes. Lost counts right-to-wrong changes. Amplitude repeats share a baseline.

Of the 70 changes, 64 replaced one wrong answer with another. Three answers differed before any route mismatch. Both corrections arose on $37\bmod 9$ at the same checkpoint, seed, case and tick. Two perturbation scales changed the answer from 5 to 1. Across 5,120 comparisons, exact matches numbered 555 at baseline and 553 after perturbation. The 64 history contrasts yielded 73 changed answers in 1,024 comparisons.

### The comparison set matters

The 512 suffix positions per checkpoint include 25 exact operand pairs from the supplied training split. Both baselines solved all 25. Among the remaining 487, A solved 28 and B solved 33. Restricting those remaining positions to dividends below 512 and divisors represented among the 25 overlaps left 167 positions, with 13 and 19 correct respectively. This descriptive gap warrants a controlled test of memorization. Overlap, difficulty and operand coverage vary together.

### Did a related history confer a specific advantage?

Two further protocols examined this question [E2, E3]. In the first, histories had the same divisor and quotients but different remainders. We scored each on both remainders at a quotient excluded from exposure. If $L_{ij}$ is mean binary cross-entropy for history $i$ and query $j$, specificity is $S=(L_{12}+L_{21}-L_{11}-L_{22})/2$. Positive values favor matched histories. The second protocol reordered the same inputs to move relevant examples closer to the query.

| Mean binary loss contrast | A | B |
|:---|---:|---:|
| Matched history gain over reset | +0.078250 | −0.003049 |
| Crossed remainder specificity $S$ | +0.003460 | −0.012249 |
| Recent gain over remote, same examples | +0.005503 | −0.000203 |
| Recent gain over unrelated, same duration | +0.000741 | +0.003784 |
| Recent gain over reset | −0.022355 | +0.042456 |

**Table 5.** The first two rows summarize 2,688 repeated conditions. The last three summarize 3,072. Gains equal comparator loss minus focal loss. The sign of remainder specificity differed across checkpoints. A reset alone cannot distinguish a specific benefit from a generic effect of having a history.

<!-- page -->

## 8. Expression and the selective dissolution of computation

The preceding assays follow differences that persist, spread or reappear. A complementary question is whether a difference must sometimes cease to influence a later computation. A state can be retained without remaining an effective cause of every subsequent transition.

### An expression boundary

We examined a separate six-backbone language system driven by the inherited 463,365,000-tick checkpoint [E4–E6]. Its accelerated implementation updates terminal token positions while freezing historical regional positions. At an emission, the shared text prefix is retokenized for each backbone, and the old terminal regional residual is copied into newly created or retokenized positions. If $c$ is the length of the unchanged token prefix and $s^-$ is the pre-emission residual, the carry policy assigns $s^+_j=s^-_{\mathrm{last}}$ for $j\ge c$. The frozen backbone subsequently reads the updated text and its regional residual.

We compared carry with a fresh-terminal policy, which sets $s^+_j=0$ for $j\ge c$ while preserving residuals at unchanged positions, and a full-reset control, which removes all regional residuals at each emission. All three retain the textual prefix, native scheduler, model weights, routed update policy and greedy pooling. Full reset also invalidates caches for the changed historical residuals. The interventions do not use the answer, modify the vocabulary readout, or penalize repetition.

### Observations

In eight prior audits of two problems, each trajectory reached 512 expression decisions and developed a short repeated suffix, including the four disconnected runs [E4]. In a separate fork assay, suspending recurrent layer calls left the next 96 expression decisions unchanged in two cases that ordinarily invoked those layers [E5]. These findings distinguish continuing internal activity from an observable contribution to expression.

| Problem and policy | Repeated 8-grams | First short cycle (tick) |
|:---|---:|---:|
| Trigonometry, carry | 67.47% | 45,675 |
| Trigonometry, fresh terminal | 49.40% | None detected |
| Arithmetic, carry | 35.74% | 96,075 |
| Arithmetic, fresh terminal | 15.26% | 114,450 |
| Arithmetic, full reset | 15.26% | 114,450 |

**Table 6.** Five completed trajectories from E6, as inspected on 15 December. Each reached 256 emitted fragments, 134,400 native ticks and 1,280 transformer layer invocations. Repeated 8-gram fraction is one minus the number of distinct contiguous eight-fragment windows divided by the number of windows. A short cycle is four consecutive identical blocks of one to sixteen fragments. The sixth job (trigonometry, full reset) was still running at inspection.

The fresh-terminal arithmetic trajectory formed an equation, substituted values, attempted simplification, and concluded with 24 miles instead of the correct 16. It then repeated newlines. Carry instead repeatedly asserted a total of 68. The maximum sampled six-backbone mean native end-of-generation probability rose from 0.218% under carry to 2.722% under fresh terminal and 2.865% under full reset. None terminated naturally, and none of the five completed trajectories answered correctly. The trigonometry fresh-terminal condition repeated an erroneous sentence despite avoiding the short-cycle criterion.

Fresh-terminal and full-reset arithmetic trajectories produced identical emitted fragment sequences across the 256 decisions. Retaining historical residuals therefore did not distinguish these outputs under this intervention. This does not establish that those residuals contain no information or have no causal effects on internal states.

<!-- page -->

### Implications for the lifetime of computation

The expression-boundary results are an instance of the broader distinction between persistence, availability and participation defined in Section 2. They do not show that a particular useful computational structure has been identified or selectively exhausted. They motivate examining the succession of computational effects alongside their survival.

A stronger test would compare preserving a measured state difference, transporting that difference into the newly bound representation, selectively removing it and restoring it. The experimental roots must share the same emitted prefix, tick phase, future inputs and caches where valid. Gold answers should be used only after generation. Measure effects on subsequent token distributions, task-relevant intermediate results, answer accessibility and termination alongside state distances. A useful intervention must improve meaningful continuation, not merely exchange one repetition pattern for another.

<!-- page -->

## 9. Seven conjectures and their tests

### C1. Temporal heterogeneity

All local probes began after 420 ticks. Their shared phase leaves the effect of starting time unresolved. Shift the 3-, 5-, 7- and 11-tick schedules separately while preserving the starting buffers, inputs and update budget. Compare first-event distributions, including censored pairs. Stable distributions would weigh against phase sensitivity.

### C2. Redistribution

Section 6 shows that a regional difference can grow as the global difference shrinks. To identify a pathway, repeat a candidate transition with one neighbor message fixed to its baseline value, then restore the perturbed value. Compare with a change of equal magnitude on another edge. The shared generator is a competing explanation.

### C3. Delayed transition displacement

Restoring a read index largely removed the immediate gap in the 23 reconstructed updates. The next test should record the continuous distance to the rounding boundary, force the baseline index for one tick in the native kernel, then release it. Compare later choices and answers with an untouched run and a sham intervention. Repeat at higher precision to assess sensitivity to rounding.

### C4. Interaction between lineages

For two interventions $U$ and $V$, hold the initial state and continuation fixed and evaluate four trajectories. Define the interaction by

$$
I_t=P(z_t^{UV})-P(z_t^U)-P(z_t^V)+P(z_t^0).
$$

An additive response gives $I_t=0$. A reproducible departure above numerical error would establish nonadditivity in the observed coordinates. Test whether it exceeds responses to matched random directions and whether it predicts a specific later choice. The joint intervention remains untested.

### C5. Temporal capability

An earlier computation may help the frozen network perform a different, related computation. A decisive test needs held-out task families, matched exposure and compute, and a candidate state whose removal abolishes the advantage and whose restoration recovers it. Neither the observed timing nor the mixed specificity results establish that capability.

### C6. Functional dissolution

A computational difference may need to cease influencing an expression boundary while leaving its useful information accessible. Test a matched set of localized removal, relative-difference transfer, sham and restoration interventions at verified pre-emission roots. Compare subsequent expression and task-specific causal effects over a fixed native-tick budget. If selective removal only changes surface repetition, or if restoration fails to recover a lost useful effect, the proposed mechanism is not established.

### C7. Reorganization under architectural invariance

A persistent neural system can develop differentiated computational organization within a fixed architectural substrate. Test whether matched-checkpoint graph distances exceed within-checkpoint variability, whether changes persist across independent input seeds, and whether intervention-defined pathways predict later computational dependencies. Failure to exceed the noise floor, or disappearance under matched controls, weakens the conjecture.

### Cumulative development of the theory

The conjectures are separable: an experiment that does not support temporal capability can still characterize redistribution, history access or dissolution. A prediction improvement alone does not establish a lineage mechanism.

Each characterized phenomenon belongs in a durable registry with its operational definition, units, conditions, trace identifiers, counterexamples, precision limits and links to code and evidence. When an observation recurs, extend its record rather than treating it as a new discovery. A later experiment may refine or overturn a claim, but must retain the evidence and explain the correction. Negative and positive contrasts should accumulate together. The purpose of mathematical formulation is to make an intuition inspectable, comparable and correctable, not to demand a finished theory before observing a system.

## 10. Conclusion

A network can change which past state it reads, diverge substantially, and still return the same answer. It can also expose identical vectors for nine ticks while retaining different histories. Measuring these paths tells us where to intervene next. The separate expression assay also suggests that persistence alone is an insufficient objective: the conditions under which an earlier computation ceases to participate warrant direct causal measurement.

**The fundamental experimental unit is the native tick. The object of study is the evolving organization of computation, not merely its output.** Computational tick lineage provides a vocabulary for following differences across time, regions and transitions, including their formation, propagation, interaction, recurrence and possible loss of functional influence. Its immediate objective is a reproducible account of these dynamics. Its eventual objective is to establish whether their organization can be engineered into capabilities that complement parameter-based learning. No claim of scientific priority, competitive superiority or autonomous accumulation of new algorithms is made at this stage.

<!-- page -->

## Evidence and reproducibility

### Experimental record

**[E1]** [Native tick lineage, run 49428323270](https://github.com/AlterProgramming/Forge/actions/runs/49428323270). [Trace code](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/tick_lineage.py) and [kernel](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/oracle_kernel.py). Eight jobs, 384 paired trajectories and 645,120 paired ticks. The original failed run contributed no observations. The corrected script removed a bias-variable naming collision. It preserved the native recurrence.

**[E2]** [Crossed histories, run 49422163998](https://github.com/AlterProgramming/Forge/actions/runs/49422163998). [Protocol](https://github.com/AlterProgramming/Forge/blob/9bcea623e1c5cb7d703efdb4c01d6373985c72a0/temporal_specificity.py). Seeds 721–724, 12 cases per job, exposure counts 1, 2, 4, 8, 16, 32 and 64, followed by 0, 1, 4 or 16 unrelated examples. Quotient exclusion applies to the exposure history only.

**[E3]** [History ordering, run 49420848656](https://github.com/AlterProgramming/Forge/actions/runs/49420848656). [Protocol](https://github.com/AlterProgramming/Forge/blob/c9800516f230c2e8f1ec060d107a6d3c83bf272f/temporal_yield.py). Seeds 611–614, eight cases and four queries per job. Related and distractor blocks had equal length, drawn from 1, 4, 16 or 64 examples. Suffix lengths were 0, 4 or 16. The clock-aligned reset received no history computation.

**[E4]** [Six-model expression audit, run 49587434416](https://github.com/AlterProgramming/Forge/actions/runs/49587434416). [Audit source](https://github.com/AlterProgramming/Forge/blob/a7404acc57c45d9e0c77cfac79d7e6f2c36d1c4f/experiments/rhythm_expression_audit.py). Eight trajectories, two mathematical problems, routed and disconnected arms, original and centered residual variants. Each used 512 decisions and 525 native ticks per decision.

**[E5]** [Expression causal forks, run 49183792296](https://github.com/AlterProgramming/Forge/actions/runs/49183792296). [Fork source](https://github.com/AlterProgramming/Forge/blob/5a14563e62089e942885e10e15910b761a42e242/experiments/rhythm_expression_causal_forks.py). Four reconstructed roots, six policies, 96 continuation decisions per policy. Root logit equality was verified across policies; historical prefix replay was imperfect in two cases. These are local counterfactuals, not independent task trials.

**[E6]** [Expression boundary state transfer, run 49611092398](https://github.com/AlterProgramming/Forge/actions/runs/49611092398). [Intervention source](https://github.com/AlterProgramming/Forge/blob/241c04f99c5b58128186530d7ccc3e49efc923dd/experiments/rhythm_expression_boundary.py). Five of six jobs completed at inspection. Job IDs 152780297151 (trigonometry carry), 152780297736 (trigonometry fresh terminal), 152780298066 (arithmetic carry), 152780297681 (arithmetic fresh terminal), and 152780297841 (arithmetic full reset). Table 6 is calculated from WSE_MATH_EMIT log records; native end-of-generation probabilities are taken from sampled BOUNDARY records. The remaining job, 152780297698, is not included. The expression results are exploratory observations from two problems and one inherited checkpoint, and are not pooled with the modulo results.

### Revision record

- **0.5 (15 December 2026):** Integrated computational reorganization rate, five organizational processes, matched-window controls, blinded lifetime fingerprint assay and conjecture C7. Preserved prior evidence and title; no new empirical claim or regenerated PDF.

Version 0.1 established the provisional theory and research position. Version 0.2 added native-trace measurements and one-tick interventions ([commit 84f02c6](https://github.com/AlterProgramming/Forge/commit/84f02c6d0f868a277ff5b68b3ea615e7445704c1)). Version 0.3 added expression-boundary evidence ([commit bb57d41](https://github.com/AlterProgramming/Forge/commit/bb57d41c003c7449d110369780ce4823c63b48b5)). Version 0.4 restores the original full title and research position and incorporates functional dissolution into the foundational formulation. Existing evidence and limitations remain part of the cumulative record. The linked PDF is an archived version 0.2, not the current manuscript.

### Verification and limits

The [companion record](https://github.com/AlterProgramming/Forge/tree/research/modulo-temporal-yield-20261214/research/papers/computational-tick-lineage) includes the analysis code, per-pair results, compact tick series and archive checksums. All 24 original result archives passed SHA-256 checks. Recomputed distances and event totals agreed with the saved summaries. Parameters stayed fixed in each job. Shared cases, repeated inputs and correlated ticks limit inference. All reported counts and medians describe these runs.

**Readout checks.** Matrix and sequential float32 decoding agreed with float64 signs. Across 1,024 baseline block-end checks, one-step reconstruction errors were below 0.001. Changing one encoded dividend digit while holding the generator signal fixed produced errors above 0.80. The encoder retains ten bits per operand. Three of 512 suffix positions exceeded its dividend range. Removing them leaves all 70 local answer changes intact. The test of training overlap uses the supplied 4,096-pair split.

**Case registry.** The companion record identifies each observation by checkpoint, seed, zero-based case and amplitude. Its measurement guide records units, numerical conventions and counterexamples so later experiments can revise a claim without discarding the evidence behind it.

**Throughput.** Each job timed 13,440 ordinary ticks using one thread on Ubuntu 24.04. Observed speed was 13,120 to 18,575 ticks/s, including encoding and wrapper work. Initialization and trace analysis were excluded. The timed portion of the full assay, including diagnostics, lasted 9.28 to 13.06 seconds per job. The summaries do not identify CPU models.

### References

[1] W. Maass, T. Natschläger and H. Markram (2002). [Real-time computing without stable states](https://doi.org/10.1162/089976602760407955). *Neural Computation* 14, 2531–2560.

[2] I. B. Yildiz, H. Jaeger and S. J. Kiebel (2012). [Re-visiting the echo state property](https://doi.org/10.1016/j.neunet.2012.07.005). *Neural Networks* 35, 1–9.

[3] E. Aurell, G. Boffetta, A. Crisanti, G. Paladin and A. Vulpiani (1997). [Predictability in the large](https://doi.org/10.1088/0305-4470/30/1/003). *Journal of Physics A* 30, 1–26.

[4] D. Sussillo and O. Barak (2013). [Opening the black box](https://doi.org/10.1162/NECO_a_00409). *Neural Computation* 25, 626–649.

[5] A. Geiger, H. Lu, T. Icard and C. Potts (2021). [Causal abstractions of neural networks](https://proceedings.neurips.cc/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html). *Advances in Neural Information Processing Systems* 34.
