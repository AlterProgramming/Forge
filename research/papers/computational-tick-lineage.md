# Computational Tick Lineage

*History access, routing, and prediction in a persistent neural network*

Working paper 0.2 · 14 December 2026

[PDF](computational-tick-lineage.pdf) · [Data and reproduction guide](computational-tick-lineage/README.md)

### Abstract

When two executions of a neural network receive identical future inputs, how does a difference in their past reach a later answer? We follow that difference through 1,680 native ticks in two frozen checkpoints of a modular-arithmetic network. Of 320 local perturbations, 108 altered both the choice of a past state and the choice of a communication route. In every one of those pairs, the history index changed first. The route changed a median of 102.5 ticks later. In 23 late events, restoring the original index in a one-tick reconstruction reduced the median distance between the two regional states from 0.01575 to $7.97\times10^{-7}$. Only 48 of the 108 pairs produced a different decoded answer. Of 70 changed answers, two became correct and four became incorrect. A further 64 paired histories show how local differences can grow during global contraction. We call the measured trajectory of a difference its **computational tick lineage**. The evidence links a history read to an immediate state change and leaves its contribution to useful computation open.

## 1. A difference that took 630 ticks to reach an answer

We perturbed the four-coordinate state of region 6 by a distance of $9.76\times10^{-7}$. For 304 ticks, the perturbed network and its unperturbed copy chose the same communication routes and the same history indices. At tick 305, region 4 read its right neighbor at lag 24 instead of 23. The distance between the two networks rose from $7.26\times10^{-7}$ to 0.01039 in one update. Their routes still agreed.

![State distance for the highlighted pair, with its first changed read, route and answer.](computational-tick-lineage/figures/01-trajectory.png)

**Figure 1.** Checkpoint B, seed 832, case 5. The vertical axis is logarithmic. This pair had the largest peak gain at the smallest perturbation scale. We selected it to illustrate the timing of events.

The first route changed at tick 376. At tick 630, the sixth answer changed from 46 to 44. The problem was $733\bmod 113$. The correct answer was 55. Accuracy alone would miss the entire sequence.

<!-- page -->

## 2. What a lineage measures

The question is whether a difference introduced at one time can affect which computation occurs later. To answer it, we need to distinguish the state the network exposes, the decisions it makes during an update, and the answer it eventually returns.

### A paired trajectory

Let $z_t$ include the regional vectors, history buffers, delay variables, generator state and other quantities needed for the next update. The external input is $x_t$, the clock features are $\phi_t$, and $\xi_t$ denotes any supplied randomness. The parameters $\theta$ remain fixed.

$$
z_{t+1}=F_\theta(z_t,x_t,\phi_t,\xi_t), \qquad s_t=P(z_t)=(s_t^1,\ldots,s_t^6).
$$

The projection $P$ exposes four coordinates per region. At the boundary $t=0$, two copies differ by a specified intervention or a preceding input. We then match their external inputs, clock schedules and random draws. The internal signals that each network derives from these inputs remain free to differ.

$$
\Delta_t=P(z_t^1)-P(z_t^0), \qquad \mathcal L_{[0,T]}=(\Delta_0,\Delta_1,\ldots,\Delta_T).
$$

A **computational tick lineage** is this ordered difference under a stated intervention, projection and continuation. The same earlier histories can yield different lineages under different future inputs. A lineage therefore belongs to the comparison. We make no assumption that a particular concept or algorithm persists inside either copy.

### Magnitude, distribution and direction

Write $d_t=\lVert\Delta_t\rVert_2$ and $d_{t,r}=\lVert\Delta_t^r\rVert_2$. The ratio $d_t/d_0$ measures attenuation or growth relative to the realized initial difference. We report the absolute peak alongside the peak ratio. For $d_t>0$, define

$$
p_{t,r}=\frac{d_{t,r}^2}{d_t^2}, \qquad H_t=-\frac{\sum_{r=1}^6 p_{t,r}\log p_{t,r}}{\log 6}.
$$

Dispersion $H_t$ ranges from zero for one region to one for equal shares. We take $0\log 0=0$ and leave $H_t$ undefined when the entire difference vanishes. The cosine of consecutive nonzero differences measures directional continuity. A trajectory may spread or turn even as its magnitude falls.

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

## 8. Five conjectures and their tests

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

## 9. Conclusion

A network can change which past state it reads, diverge substantially, and still return the same answer. It can also expose identical vectors for nine ticks while retaining different histories. Measuring these paths tells us where to intervene next.

**The fundamental experimental unit is the native tick. The object of study is the evolving organization of computation, not merely its output.**

<!-- page -->

## Evidence and reproducibility

### Experimental record

**[E1]** [Native tick lineage, run 49428323270](https://github.com/AlterProgramming/Forge/actions/runs/49428323270). [Trace code](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/tick_lineage.py) and [kernel](https://github.com/AlterProgramming/Forge/blob/253f540f6a8b361f709d45bc459b0bf138b56511/oracle_kernel.py). Eight jobs, 384 paired trajectories and 645,120 paired ticks. The original failed run contributed no observations. The corrected script removed a bias-variable naming collision. It preserved the native recurrence.

**[E2]** [Crossed histories, run 49422163998](https://github.com/AlterProgramming/Forge/actions/runs/49422163998). [Protocol](https://github.com/AlterProgramming/Forge/blob/9bcea623e1c5cb7d703efdb4c01d6373985c72a0/temporal_specificity.py). Seeds 721–724, 12 cases per job, exposure counts 1, 2, 4, 8, 16, 32 and 64, followed by 0, 1, 4 or 16 unrelated examples. Quotient exclusion applies to the exposure history only.

**[E3]** [History ordering, run 49420848656](https://github.com/AlterProgramming/Forge/actions/runs/49420848656). [Protocol](https://github.com/AlterProgramming/Forge/blob/c9800516f230c2e8f1ec060d107a6d3c83bf272f/temporal_yield.py). Seeds 611–614, eight cases and four queries per job. Related and distractor blocks had equal length, drawn from 1, 4, 16 or 64 examples. Suffix lengths were 0, 4 or 16. The clock-aligned reset received no history computation.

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
