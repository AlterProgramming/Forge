# Computational Tick Lineage: A Provisional Theory of the Evolution of Differences in Persistent Neural Dynamics

**Working research paper — version 0.1, 14 December 2026**  
**Status:** conceptual formulation with preliminary observations; not a peer-reviewed or completed empirical paper.

## Abstract

A persistent computational system admits two distinct objects of study: the outputs it produces and the evolving processes from which those outputs emerge. We develop an operational framework for the latter in a bounded, tick-based neural architecture with interacting regions, periodic modulation, and access to recent regional states. The elementary object of measurement is the difference between two computational histories under controlled subsequent inputs. Such differences can attenuate, rotate, disperse, recur, or alter the selection of later transformations. We propose computational tick lineage as a family of measurements for characterizing these phenomena at native temporal resolution. The framework does not require an immediate improvement in task performance to justify observing a phenomenon; it does require reproducible evidence before attributing functional, semantic, or causal significance. Preliminary experiments on two inherited modular-arithmetic checkpoints show rapid attenuation of regional state differences and persistent nonzero residual differences under common input, without consistent accumulation of remainder-specific predictive advantage. A new instrumentation protocol extends these observations to individual ticks, route choices, delay indices, perturbation scales, and native throughput. The broader conjecture is that the evolving organization of computation may constitute a productive resource complementary to parameter capacity. This paper establishes a vocabulary and an experimental program for studying that conjecture, rather than asserting its truth.

## 1. Research position

The tick-based architecture is the experimental substrate of this research program. Its recurrence is not an intermediate implementation to be discarded when a particular output metric is disappointing. The task is to understand, characterize, and ultimately improve the processes it realizes. This is a methodological commitment, not a claim that the architecture is optimal.

We distinguish three objectives:

1. **Observation:** determine what transformations and interactions occur.
2. **Characterization:** establish their temporal, geometric, statistical, and causal properties.
3. **Exploitation:** determine how those properties can be organized to realize useful capabilities.

Output prediction is a legitimate observable, but it does not exhaust the first two objectives. A difference of magnitude 10^-6 is neither intrinsically important nor intrinsically negligible. Its subsequent trajectory, reproducibility, and consequences determine the warranted interpretation.

The long-term motivation is to understand whether computational time can complement parameter capacity, particularly under fixed training-data exposure. Equal epochs, equal parameter count, and equal compute are distinct comparison regimes. The first is legitimate independently of the others. A claim of computational efficiency additionally requires resource accounting; a claim about arithmetic transfer requires verified data splits. We do not infer a thousandfold parameter substitution from the observations in this paper.

## 2. A provisional dynamical formulation

Let t be an integer tick, x_t an external input, theta a parameter set, and z_t the complete computational state at the tick boundary. Define

    z_(t+1) = F_theta(z_t, x_t, phi_t, xi_t)

where phi_t is the rhythm or phase vector and xi_t contains any externally supplied randomness. In a frozen deterministic assay xi is fixed and theta is unchanged. A particular implementation uses periodic gates, local recurrence, delayed regional messages, a shared input generator, routing decisions, and dynamic delay indices. The complete state includes the buffers and controller variables required to determine the subsequent transition; the public regional vector is only a projection:

    s_t = P(z_t) = (s_t^1, ..., s_t^R).

For the present compiled implementation R = 6 and each public regional vector has four coordinates. The 105-tick gate period and phase features with periods 3, 5, and 7 are known components; the generator also updates on an 11-tick schedule. Thus the combined temporal organization should not be reduced to the 105-tick phase alone. Input examples are processed in 105-tick blocks, but a block boundary is not synonymous with a reset.

One schematic regional equation is

    s_(t+1)^r = alpha s_t^r + G_theta^r(s_t^r, x'_t,
                                      m_t^r, phi_t),

with alpha = 0.99 in ordinary active regions, and m_t^r including delayed neighboring vectors and a selected route. The actual native kernel is the authoritative implementation. The schematic equation omits important details (including dynamic message ages and controller state) and is not an exact replacement.

Bounded state magnitude and finite representational capacity are different properties. A deterministic closed finite-precision system eventually repeats if all state, phase, and input-generator conditions repeat; this does not imply short periods. A driven system can sustain changing activity under continued inputs. We do not assume unbounded independent memory in a finite implementation.

## 3. Computational lineage

Consider two executions A and B with the same parameters. Their histories differ until a reference tick t0. Their subsequent external inputs and random draws are matched.

    Delta_t = P(z_t^B) - P(z_t^A)
    d_t = ||Delta_t||_2
    d_(t,r) = ||Delta_t^r||_2.

We call the time-indexed family of differences the *observed computational lineage*. This is an operational term for a paired trajectory, not an assertion that a uniquely identifiable semantic object exists within the state.

Two complementary interventions are used:

- Natural historical contrast: the two runs receive distinct preceding input histories.
- Local perturbation: a chosen regional vector receives a controlled small displacement at a boundary. Its corresponding current public history slot is synchronized; earlier buffers and weights are unchanged.

All subsequent inputs are matched. Natural contrasts may differ in multiple hidden state components; local perturbations are narrower but artificial. The native implementation and a no-intervention repeatability test serve as controls.

Where the transition is differentiable and perturbations remain small,

    delta z_(t+k) approximately J_(t+k-1) ... J_t delta z_t,

where J_t is the local derivative of the complete transition with respect to state. Routing argmax operations, rounded delay indices and floating-point arithmetic make this approximation piecewise and sometimes invalid. A perturbation can alter the future transition sequence itself. A norm increase alone is not evidence of learning or of chaotic dynamics.

## 4. Measurement vocabulary

The following names are proposed working definitions, not claims of priority over existing concepts in dynamical systems.

| Quantity | Definition or observation | Interpretation boundary |
|---|---|---|
| Historical divergence | d_t | Distance between matched-history trajectories; not information content |
| Regional dispersion | H_t = -sum_r p_(t,r) log(p_(t,r)) / log(R), with p_(t,r) = d_(t,r)^2 / sum_j d_(t,j)^2 | Spatial distribution of squared differences; undefined at zero total energy (implementation reports zero convention) |
| Directional continuity | cosine(Delta_t, Delta_(t-1)) | Orientation of paired differences, not identity of a semantic computation |
| Regional arrival | first tick at which d_(t,r) >= threshold | Threshold-crossing event, not an isolated causal edge |
| Attenuation | d_t/d_t0 | Relative difference magnitude, not proportion of knowledge retained |
| Renewal | d_t / max(epsilon, min_(1<=s<=t) d_s) | Regrowth from an earlier trough; not proof of reactivation of the original structure |
| Routing displacement | number of differing categorical route choices at tick t | Observable change in transition selection |
| Delay displacement | number of differing rounded history-access indices | Observable change in historical access |
| Phase-conditioned dynamics | distribution of d_t and route changes conditioned on native phase | Association; not an isolated effect of rhythm |
| Native throughput | number of ordinary executed ticks / measured wall-clock seconds | Runtime cost of exploring the system, distinct from properties of a lineage |

For zero differences, record exact zeros and use explicit numerical conventions for ratios and cosine. Renewal is sensitive to near-zero denominators; report absolute magnitude alongside it, and do not interpret an arbitrarily large ratio in isolation.

Additional proposed quantities for later work:

- **Local transition yield:** the distribution of first crossings and route changes per native tick and per injected perturbation scale.
- **Cross-lineage interaction:** given four otherwise matched runs (baseline, perturbation A, perturbation B, both), I_t = P(z_t^AB) - P(z_t^A) - P(z_t^B) + P(z_t^0). Nonzero interaction measures nonadditivity, not necessarily compositional learning.
- **Lineage recurrence:** similarity to an earlier direction or subspace after a separation in time, conditional on magnitude and matched null trajectories.
- **Counterfactual dependence graph:** test specific candidate regional edges by clamping an incoming message to the baseline value, while preserving remaining native transitions. A directed dependency requires such an intervention, not just correlated arrival.

These quantities can be studied whether or not the prediction changes.

## 5. Preliminary empirical basis

The following numbers are aggregate observations from completed Forge runner logs. The two inherited checkpoints are at 651,000,000 and 632,730,000 training ticks, respectively. These are two model histories, not independent architecture replications. Evaluation runs use frozen weights and disable oracle and special-memory access; the reported checkpoint training ages do not imply uninterrupted frozen-state activity for that many ticks.

### 5.1 Temporal yield

Eight successful jobs generated 3,072 repeated-condition evaluation rows. Histories containing recent same-divisor exposures were contrasted with reset, unrelated and remote-history states. Positive loss gain denotes reduced binary cross-entropy.

| Mean contrast | 651M | 632.73M |
|---|---:|---:|
| Recent vs reset | -0.022355 | +0.042456 |
| Recent vs unrelated | +0.000741 | +0.003784 |
| Recent vs remote | +0.005503 | -0.000203 |

The central observation is variation across histories and exposure durations, not consistent monotonic growth of predictive advantage. Ordering controls share the input multiset and tick count. A reset comparison does not match the computational work expended on the history. The results do not isolate phase causality.

Source: [completed temporal-yield run 49420848656](https://github.com/AlterProgramming/Forge/actions/runs/49420848656).

### 5.2 Temporal specificity

Eight successful jobs generated 2,688 crossed-history rows. Two histories shared a divisor and quotient sequence but differed in residue. Each was evaluated independently on both residue classes at a held-out exposure quotient. This construction tests whether a history preferentially changes predictions related to its own residue, controlling some generic history and query effects.

| Mean measurement | 651M | 632.73M |
|---|---:|---:|
| Crossed binary-loss specificity | +0.003460 | -0.012249 |
| Fraction with positive specificity | 0.497024 | 0.467262 |
| Matched history vs reset loss gain | +0.078250 | -0.003049 |

State distance averaged over exposure durations decreases from approximately 9–10 at the reference boundary to below 1 after 105 common-input ticks, and to approximately 0.3 after 1,680 ticks. This is attenuation of the measured regional projection, not disappearance of a corresponding fraction of knowledge. It motivates inspecting intermediate geometry, route decisions, and delay choices. Crossed predictive specificity is variable and not consistently positive.

Source: [completed temporal-specificity run 49422163998](https://github.com/AlterProgramming/Forge/actions/runs/49422163998).

The rows reuse seeds, divisors, histories, and evaluation conditions; they are not thousands of independent samples. Neither operand construction certifies disjointness from the original training corpus. Aggregate values are descriptive, not inferential significance tests.

## 6. Native tick-lineage experimental protocol

Use the existing compiled oracle_kernel.forward implementation, without altering its recurrence. Its trace returns regional states, route choices, history indices and route probabilities. Before collecting data, verify direct instrumentation against ordinary inference for multiple successive blocks and require exact repeated baseline trajectories.

Frozen checkpoints: the same two verified sources from Section 5. For each checkpoint use seeds 831–834 and eight cases per seed. Construct four-example initial histories. For the local perturbation, vary nominal magnitude over 10^-6, 10^-5, 10^-4, 10^-3 and 10^-2; record the actual representable injected norm. For the natural contrast use distinct preceding remainders. Follow both executions through identical 16-example suffixes (1,680 ticks). Archive raw paired trajectories and route and delay-index arrays, together with regional threshold crossings, checkpoints, phase summaries and native throughput. The planned total is 384 paired trajectories before any exclusions.

Native inference remains float32; calculate differences in float64. This does not undo float32 rounding. Repeatability is a necessary control but does not establish precision robustness. A future precision audit should independently implement equivalent higher-precision dynamics, measure the smallest realizable perturbations, and compare trajectories with norm- and direction-matched perturbations. The present study should report the actual executed cases, not just the matrix size.

Native throughput measures ordinary compiled inference including encoding and wrapper overhead, excluding diagnostic analysis and setup. Report CPU, thread count, version, measured ticks, elapsed wall time, and diagnostic overhead separately where available. Throughput is a standing metric rather than a replacement for the study of dynamics.

Implementation: [tick_lineage.py](https://github.com/AlterProgramming/Forge/blob/research/modulo-temporal-yield-20261214/tick_lineage.py).

Execution status at drafting: the initial eight jobs [49427979525](https://github.com/AlterProgramming/Forge/actions/runs/49427979525) failed before producing usable lineage artifacts. The diagnostic script reused the global variable b (the frozen bias tensor) for a residue integer. This shadowed the tensor and produced a Numba typing error. The correction changes diagnostic variable names only, preserving the kernel. Fix commit: [253f540](https://github.com/AlterProgramming/Forge/commit/253f540f6a8b361f709d45bc459b0bf138b56511). New results are not claimed here.

## 7. Conjectures and prospective tests

**C1: Temporal heterogeneity.** The evolution of a computational difference depends on the phase and regional context of its formation. Test via phase-stratified observations followed by controlled phase interventions at matched input and tick counts. Association alone is insufficient.

**C2: Redistribution.** A declining total difference may coexist with increases in selected components or increased spatial dispersion. Test with regional norm trajectories and matched controls; then intervene on candidate pathways to distinguish propagation from common generator effects.

**C3: Delayed transition displacement.** A small local perturbation can alter a subsequent routing or delay decision, even if its initial state norm diminishes. Test across perturbation magnitudes and directions, record the first changed choice and its margin, and repeat at higher numerical precision.

**C4: Interaction.** Two individually characterized lineages may interact nonadditively. Test with the four-run factorial contrast defined in Section 4; use matched controls for ordinary nonlinear response. Nonadditivity is not by itself evidence of a learned computation.

**C5: Temporal capability.** Some acquired computational organization may make new tasks easier at frozen parameters, beyond recency or generic state readiness. Test using held-out compositional tasks, history exchange, causal clamping, restoration, and matched non-temporal controls. This is a broader research ambition; Sections 5–6 do not establish it.

The conjectures are separable. An experiment that does not support C5 may still characterize C1–C4. Conversely, an apparent improvement in prediction does not establish a lineage mechanism.

## 8. Research record and cumulative development

Every subsequently characterized phenomenon should be entered into a durable registry with a descriptive name, operational definition, units, observed conditions, trace identifiers, counterexamples, precision limits, and links to the code and raw evidence. Distinguish observed, conjectured, and experimentally isolated mechanisms. When an observation recurs, extend its existing record rather than treating it as a new discovery. Retain negative and positive contrasts without allowing either to erase the phenomenon being measured.

The current paper is a living formulation. It is intentionally open to revision. The purpose of mathematics here is to make an intuition inspectable, comparable and correctable—not to demand a finished theory before observing a system.

## 9. Conclusion

The fundamental experimental unit is the native tick. The object of study is the evolving organization of computation, not merely its output. Computational tick lineage provides an initial language for following the evolution of differences across time, regions and transitions. Its immediate objective is to develop a reproducible account of these dynamics. Its eventual objective is to establish whether their organization can be engineered into capabilities that complement parameter-based learning.

No claim of scientific priority, competitive superiority, or autonomous accumulation of new algorithms is made at this stage. A literature positioning section connecting these measures to perturbation dynamics, finite-time stability, recurrent computation, and causal interventions remains to be developed with verified primary sources.


## 10. Empirical addendum: completed native tick-lineage wave

The corrected [run 49428323270](https://github.com/AlterProgramming/Forge/actions/runs/49428323270) completed all eight jobs successfully. Runner RESULT summaries were retrieved and aggregated across four seeds per checkpoint. Each job completed 48 paired trajectories, for 384 total (64 natural history contrasts, 320 local interventions), each observed for 1,680 ticks. All reported frozen weights and bitwise identical unperturbed repetitions. The native throughput ranged from 13,120 to 18,575 ticks/s per runner; this is ordinary inference throughput and not diagnostic trace throughput.

### 10.1 Transition displacement incidence

| Nominal local perturbation norm | Cases with route displacement | Cases with delay-index displacement | Maximum peak gain across checkpoints |
|---:|---:|---:|---:|
| 1e-6 | 8/64 | 8/64 | 2,693,408 |
| 1e-5 | 6/64 | 6/64 | 263,070 |
| 1e-4 | 9/64 | 9/64 | 26,279 |
| 1e-3 | 25/64 | 25/64 | 3,420 |
| 1e-2 | 60/64 | 60/64 | 404 |

The two incidence counts are separately aggregated and do not themselves establish identical case membership or event ordering. Peak gain uses the actual representable initial displacement, not a potentially tiny later trough. At 1e-6 the median peak gain was 2.417 (651M) and 2.323 (632.73M), while the maximum peak state norm reached 2.488 and 2.628 respectively. Means are heavily influenced by exceptional trajectories. The sample reuses initial states and directions across amplitudes; counts are descriptive, not independent estimates of population probabilities.

### 10.2 Natural-history lineages

All 64 natural contrasts exhibited changed route choices and history indices. Mean categorical route differences over 1,680 ticks were 109.59 and 104.31 (out of 10,080 region-tick choices); mean changed delay indices were 10,303.38 and 10,797.53 (out of 20,160 comparisons). Mean final regional distance was 0.2675 and 0.2757. Median maximum renewal ratios were 26.10 and 25.84. These results characterize continued divergence after attenuation, without asserting semantic retention.

### 10.3 Dispersion and a measurement correction

For 1e-6 interventions, mean normalized dispersion rose from 0.0112/0.0315 at tick 1 to 0.7546/0.7872 at tick 21, and 0.8198/0.8191 at tick 105 (651M/632.73M). This describes distribution of squared regional differences, including differences near numerical precision.

The renewal statistic exposed a numerical flaw: one group's reported maximum was approximately 2.54e294, driven by the artificial denominator floor 1e-300 after a zero observed regional norm. This ratio is not a physically interpretable amplification factor. Future reports must distinguish observed zero from nonzero troughs, report absolute regrowth, and use a declared resolution floor calibrated to numerical precision. Peak gain relative to actual initial perturbation does not use this trough denominator.

The principal observation is rare but large delayed divergence in the native float32 dynamics, accompanied in some runs by changes in discrete transitions. A precision audit and first-divergence intervention are needed to establish whether rounded delay choices, router decisions, or other state components initiate these events. The result does not establish learned semantic structures or a rhythm-specific causal effect. Raw paired trajectory artifacts were produced by the runner; this addendum summarizes runner logs and does not independently inspect every archived trajectory.
