# A1 — Correction plan v1.1

**Status:** proposal, 2026-12-03. Nothing here is adopted until the owner signs off; until then
spec v6.3, plan v4.3 and the `prereg-draft` tag remain the record of what was planned.
**Supersedes:** v1.0 of 2026-12-02 (in git history at `de13c2e`).
**Self-contained:** §1 restates the findings that motivate the plan. The review conversations
that produced them are not in the repo; Appendix A records what was checked and how.
**Scope of this document:** what to change in the science, how to add a Bayesian axis and a
real-retro-games tier, and what it costs in compute. By owner instruction it contains no
calendar; venue and schedule are out of scope here.

Labels used throughout: **Part A** = DeepSea, **Part B** = MinAtar, **Part C** = Atari 2600 (ALE).
Cell ids (`A1`, `B3`, `ALE-2`, …) are defined in the tables of §4–§6.

**Changes from v1.0.** v1.0 was checked externally on 2026-12-02 and that check was then
re-verified against the repo, the sources and this machine. The diagnosis and direction stood;
the new design did not. What changed:

1. No tuned parameter touches the primary contrast. The prior scale is fixed at bsuite's 3.0
   and its sweep becomes a sensitivity analysis (§4.7).
2. C-PROPAGATION is now a one-factor contrast against a new cell, A13 (§4.2, §4.5). The
   Bayesian last layer becomes descriptive.
3. The primary outcome moves to a log-time scale. The margin is re-derived as a factor of two
   in episodes-to-discovery, the equivalence guard is applied per size, and the test behind
   the Holm correction is named (§4.5).
4. The logging the outcome and diagnostics need is added to the code list (§4.6, §9.2). v1.0
   wrongly assumed it existed.
5. The compute section is replaced by timings of the real trainer on the local machine, and
   the machine description is corrected (§7).
6. Reversals of spec v6.3 are listed for explicit sign-off, and the gates and OSF mirror are
   mapped (§3.1, §8).
7. The "blind commitment" line is corrected to a uniform-random reference (§1, §4.2).
8. The comparison with the published scaling law is downgraded from a prediction check to a
   descriptive comparison (§4.9).
9. The neighbours EVE, Priors Matter and the paper version of the TU Delft thesis are added
   (§2, §12).
10. Smaller fixes: pilot ladder rule at 10 seeds, ε fixed instead of tuned, tuning sizes moved,
    a pass rule for the validation anchor, a cross-tier cell table, a definition of "the verdict
    holds", and new ids for the Part C cells.

---

## 0. Summary

1. **Fix Part A so it cannot fail for a boring reason.** The primary test moves from
   `prior=off` at sizes 22–50 (where the reference cell almost never finds the reward) to
   `prior=on` over a size ladder 6–40 that brackets every cell's breaking point. The outcome
   becomes time-to-discovery on a log scale instead of a yes/no at the budget.
2. **Keep the confirmatory contrasts clean.** Two of the three confirmatory contrasts involve no
   tuned parameter at all and differ in exactly one factor. The third (optimism) carries one
   declared exception.
3. **Stop spending confirmatory effort on what a neighbour already measured.** The ensemble-size
   axis is dropped (Knyazhitskiy 2025 covers prior × K with 32 seeds per configuration).
4. **Add "Bayesian" as a ladder of idealisations**, from an exact tabular posterior down to
   NoisyNet. New deep estimator: a Bayesian last-layer DQN, reported descriptively. New
   reference: tabular RLSVI, which costs seconds.
5. **Add "retro games" as a paired design.** MinAtar miniatures (Part B) and the original Atari
   titles (Part C) run identically configured cells, so "does the miniature's verdict hold on
   the real game?" has a defined answer. Part C is small (150 runs at 10M frames) and capped.
6. **Compute is about three weeks of unattended time on the local laptop**, measured for Parts A
   and B and unmeasured for Part C. This is not the same envelope as the old plan: Part A grows
   at least fivefold in agent steps, Part B shrinks by about half, and Part C is new.
7. **Run an open pilot before freezing anything.** The old draft froze twenty items without one
   learning curve from the methods under study.
8. **Part A alone is a complete paper.** Parts B and C extend it and are cut first.

---

## 1. Why the current design needs correcting

| # | Finding | Evidence |
|---|---|---|
| 1 | The primary contrast (C-COHERENCE at `prior=off`, K=10) sits where both arms score near zero. The frozen rule would then report "practically negligible effect", and the fixed sequence would strip every later test of confirmatory status. | Knyazhitskiy's fitted law gives ≈0.4% discovery on the default sizes and ≈2.4% on the down-shifted set for plain bootstrapped DQN at K=10. His fit is admittedly poor and his setup differs (§4.9), so this is a prior, not a prediction. |
| 2 | The "practically negligible" branch can only fire at floor or ceiling. | With 20 seeds × 5 sizes the 95% half-width at mid-range rates is ±0.14, wider than the ±0.10 margin. |
| 3 | The closest neighbour was recorded as "not located". | `protocol/positioning.md` §3.4. It is a TU Delft thesis with public code and a workshop-paper version; see §12. |
| 4 | The backbone tuning objective measured luck. | `logs/search/backbone/search_record.json`: 12 of 72 ε-greedy runs found the reward, none at N=20; the winner led by 0.008 IQM. |
| 5 | Part A is called a replication but departs from every reference setup at once. | Shared trunk instead of separate networks; per-row instead of per-cell action mapping; K=10 instead of 20; 2,000 episodes in dev configs against 10,000 (bsuite). |
| 6 | Part B cannot speak to exploration. | Of MinAtar's five source titles, Taïga et al. name Asterix, Seaquest and Space Invaders as easy-exploration and Freeway as the hard one; Breakout is not in their hard set. No mechanism cells run there. |

**Why temporally-extended ε-greedy is not a DeepSea cell.** An earlier suggestion was to add it
as a "commitment without uncertainty" arm. On DeepSea the action mapping is random per cell, so
repeating an action index does not produce a persistent behaviour. v1.0 said such an arm is
therefore equal to uniform-random exploration. That was wrong: it is worse. Under a fixed
mapping, action repeats concentrate on a subset of paths, and by exact computation they reach
the reward with probability 0.47 against 0.86 for uniform-random actions (N=10, 2,000 episodes,
zeta-distributed repeat lengths with μ=2). The arm could only lose, for a reason unrelated to
uncertainty. The commitment-versus-uncertainty question is asked on the game tiers, where
action persistence means something.

---

## 2. The corrected question

**Working question:** when value-based agents explore by sampling from an approximate posterior,
which ingredient buys the exploration — the quality of the posterior, the temporal commitment to
a sample, or neither — and does the answer found on a ground-truth chain hold on retro games?

Three sub-questions, one per part:

- **Q-A (mechanism, DeepSea, confirmatory).** Given an uncertainty estimate, how much does the
  use rule matter (commit, resample, be optimistic)? Given a use rule, how much does the
  estimator matter, and at which idealisation is the benefit of exact posterior sampling lost?
- **Q-B (retro miniatures, MinAtar, pre-registered descriptive).** Do the same contrasts show up
  on small dense-reward games, and can action repeats substitute for uncertainty there?
- **Q-C (retro originals, Atari, pre-registered descriptive).** Does each MinAtar verdict hold on
  the original title at a low frame budget? "Holds" is defined in §5.

**What remains new after the neighbours are counted** (phrased as "we did not identify"):

- A use-rule study on DeepSea at many seeds that crosses the rule with several estimators,
  includes an optimism rule and a dose of commitment, and has ground truth. The neighbours:
  Knyazhitskiy varies only the estimator and samples per episode throughout. O'Donoghue et al.
  2020 vary the rule and, as far as we have checked, report performance only. EVE (Schmitt et
  al. 2023) ablates the acting rule and the bootstrap target inside its one method and uses
  DeepSea as a capability test (per `protocol/positioning.md` §3.1; the ablations themselves
  were not re-read).
- An account of Knyazhitskiy's fitted parameter ψ. The thesis and the code README leave it
  unexplained, and the README lists its theoretical analysis as open. **This claim is
  conditional:** the paper version (§12) has not been read in full by anyone on this project.
- The idealisation ladder from exact tabular posterior to NoisyNet under one protocol.
- Per-step versus per-episode sampling on real Atari. Osband et al. 2016 define "Thompson DQN"
  and "Ensemble DQN" and evaluate them on the chain only (§5.1 and Appendix C.1 of that paper);
  their Atari tables contain Bootstrapped DQN, DQN and DDQN.
- A paired miniature-versus-original evaluation of identically configured cells.

---

## 3. What is kept, changed and dropped

| Item in spec v6.3 | Decision | Replacement |
|---|---|---|
| C-COHERENCE at `prior=off`, K=10 as the single primary | **Changed** | Primary at `prior=on` (cell A1 vs A2); the `prior=off` pair is descriptive |
| Fixed-sequence gatekeeping over four tests | **Changed** | Holm correction over three confirmatory contrasts (§4.5) |
| Discovery probability at budget as primary outcome | **Changed** | Log-time discovery score; probability at budget and the linear AUC of staged Fix #4 are secondary |
| SESOI Δ=0.10 in discovery probability | **Changed** | Δ = a factor of two in episodes-to-discovery (0.075 on the score scale) |
| Three confirmatory size sets + selection rule | **Dropped** | One ladder of eight sizes, set by a pilot rule (§4.4) |
| C-K: K ∈ {5,10,20}, four extra cells | **Dropped** | Cite Knyazhitskiy; descriptive comparison with his law (§4.9) |
| C-USE, C-PRIOR | **Kept** | As labelled replications, descriptive |
| Backbone tuned on ε-greedy DDQN (winner c01) | **Dropped** | bsuite published hyperparameters, fixed; the sweep is disclosed as exploratory and unused |
| Shared trunk on DeepSea; per-row action mapping | **Changed** | Separate networks; per-cell mapping (§4.1) |
| RQ2-L (marginal alignment vs time-to-success) | **Demoted** | Secondary. Primary mechanism analysis is the path-hazard decomposition (§4.6) |
| Diagnostics 1–7 | **Kept** | Secondary, already implemented |
| MinAtar "canonical four", K_shared rule, 240 + 800 tuning runs, cap X | **Dropped** | Seven cells, fixed backbone, one 4-candidate search per method family (§5) |
| QR-DQN exploratory follow-up (~300 runs) | **Dropped** | The July 2026 audit paper (arXiv:2607.11607) covers that ground |
| MiniGrid, Classic Control, PSRL ceiling items | **Dropped** | Tabular RLSVI enters as a reference (§4.3) |
| RNG derivation, CSV schema, C11/C13 audits | **Kept** | Unchanged. Every confirmatory contrast is built to pass them |
| Diagnostics substrate | **Kept, extended** | Same stored raw samples; new snapshot schedule and draw counts (§4.6) |
| Two-stage freeze, amendment policy, confirmatory-integrity rule, Gates A and B, OSF mirror | **Kept** | Mapped onto the new order of work in §8 |

### 3.1 Reversals of spec v6.3 that need explicit sign-off

Each item below contradicts a stated rule of the spec. Adopting this plan means signing each.

| # | Spec v6.3 says | This plan does | Fallback if not signed |
|---|---|---|---|
| R1 | "no ALE" (out of scope) | Adds Part C on six Atari games | Part C is not run |
| R2 | "no formal transfer claim"; no "transfer" in claims | Q-B and Q-C compare verdicts across tiers. Wording rule: the paper reports pre-registered directional predictions and how many held. It does not claim that DeepSea results cause or guarantee game results | Parts B and C report per-tier results only, with no scorecard |
| R3 | UCB is an exploratory ceiling item behind Gate B | UCB (cell A4) enters the confirmatory family as C-OPTIMISM | C-OPTIMISM is descriptive; Holm runs over two contrasts |
| R4 | Staged Fix #4: the tuning objective "must not be used as a confirmatory outcome" | Honoured for C-COHERENCE and C-PROPAGATION (no tuned parameter in any of their cells). One declared exception: β in A4, tuned on sizes and seeds disjoint from the confirmatory ones | As R3 |
| R5 | Class-1 backbone is tuned; equal-tuning audit C9 | Backbone is literature-fixed for every cell; C9 applies to method parameters only | — |
| R6 | "Never cut: the six-cell `use_rule × prior` core at K=10" | Five of the six remain; mean-ε at `prior=off` is dropped, as are all K≠10 cells | Add that cell back (one more ensemble cell, ≈0.4 day) |
| R7 | Primary outcome is terminal discovery probability; Δ=0.10; fixed sequence | Log-time score; Δ = factor of two; Holm | — |
| R8 | Class-2 table: shared trunk, mask Ber(0.5) everywhere; freeze item 14: 30 NoisyNet draws | DeepSea: separate networks, mask Ber(0.5). Games: shared trunk, mask p=1 (Osband 2016). 1,000 draws for sample-based diagnostics of non-ensemble estimators | — |
| R9 | Development and confirmatory sizes are kept apart; pilots touch no confirmatory size | The open pilot runs on the ladder itself and the design is frozen after it has been seen. The confirmatory runs then use fresh seeds, and so fresh action mappings, at the same sizes | Pilot only on interleaved sizes (7, 10, 13, 18, 22, 28, 36) and place the ladder by interpolation |

---

## 4. Part A — DeepSea

### 4.1 Fidelity fixes

1. **Action mapping per cell** (N×N Bernoulli(0.5)), as in bsuite and Osband et al. 2018,
   replacing the per-row mapping. Move cost 0.01/N per right move and goal reward +1 are as in
   bsuite's code already and do not change.
2. **Ensemble members are separate networks** on DeepSea, as in Osband 2018, bsuite and
   Knyazhitskiy. The shared-trunk network stays for Parts B and C.
3. **Episode budget 10,000 at every size** (bsuite), replacing the 2,000 in the dev configs.
4. **Backbone fixed to bsuite's `boot_dqn` defaults for every cell:** MLP [50, 50], Adam 1e-3,
   batch 128, replay 10,000, minimum replay 128, target update every 4 steps, discount 0.99,
   bootstrap mask Ber(0.5). Nothing in the backbone is tuned. K = 10 throughout (K = 20 only in
   the anchor run, §4.8).
5. **Prior scale fixed at 3.0** (bsuite default) wherever priors are on.
6. **ε on top of the use rule: none in the study cells.** bsuite's default agent adds
   ε_t = 10/(10+t), about a hundred random actions over a whole run. The study cells omit it so
   the use rule is the only source of exploration; this is a stated deviation. The anchor run
   keeps it. The two ε-greedy cells (A5, A12) use bsuite's DQN default, constant ε = 0.05.

### 4.2 Cells

Thirteen deep cells. "Sample" means act greedily on one posterior draw; the use rule says how
often a new draw is taken.

| Id | Estimator | Use rule | Role |
|---|---|---|---|
| A1 | Ensemble + randomised priors | Sample per episode | Canonical cell |
| A2 | Ensemble + randomised priors | Sample per step | Coherence comparator |
| A3 | Ensemble + randomised priors | Sample every ⌈N/2⌉ steps | Validates the dose curve of §4.6 |
| A4 | Ensemble + randomised priors | UCB: greedy on mean + β·std, every step | Optimism without commitment |
| A5 | Ensemble + randomised priors | ε-greedy on ensemble mean | Capacity-matched undirected control |
| A6 | Ensemble, no priors | Sample per episode | Prior replication |
| A7 | Ensemble, no priors | Sample per step | Prior replication |
| A8 | Bayesian last layer | Sample per episode | New Bayesian estimator (descriptive) |
| A9 | Bayesian last layer | Sample per step | New Bayesian estimator (descriptive) |
| A10 | NoisyNet | Noise drawn per episode | Learned-noise control |
| A11 | NoisyNet | Noise drawn per step (standard) | Learned-noise control |
| A12 | Double DQN | ε-greedy | Baseline |
| A13 | Ensemble + randomised priors, **shared mean target** | Sample per episode | Propagation ablation |

**A13, pinned.** Identical to A1 in networks, priors, masks, optimiser and use rule. The one
difference is the regression target. In A1 each member k bootstraps from its own target
network: `y_k = r + γ·Q̄_k(s′, argmax_a Q_k(s′, a))`. In A13 every member regresses on the same
target, built from the ensemble mean: `y = r + γ·mean_j Q̄_j(s′, a*)` with
`a* = argmax_a mean_j Q_j(s′, a)`. Members still differ through their priors, initialisation
and masks, but a member's beliefs about later states no longer reach its own values at earlier
states.

**Reference line, not a cell.** Every figure carries the *uniform-random reference*
`1 − (1 − 2^−N)^E`, the chance that independent uniform actions reach the reward within E
episodes. It is a reference, not a bound on undirected methods in either direction: action
repeats fall well below it (§1), and so did the ε-greedy Double DQN of the retired backbone
sweep (12 of 36 runs at N=10 and 2,000 episodes, against 0.86). At N ≤ 12 the reference
exceeds 0.9 within the 10,000-episode budget, so discovery alone says little at those sizes;
the log-time score still separates fast from lucky, and the reference's expected score is
reported beside every cell.

### 4.3 The Bayesian ladder

Each rung removes one idealisation from the rung above. Rungs R1 and R2 are tabular and cost
seconds per run.

| Rung | Agent | What is given up relative to the rung above |
|---|---|---|
| R1 | Tabular RLSVI, fresh posterior sample each episode | — (exact posterior sampling in the linear-Gaussian model) |
| R2 | Tabular ensemble of 10 persistently updated samples | An unlimited supply of fresh samples |
| A1 | Deep ensemble + randomised priors | Exact tabular representation |
| A6 | Deep ensemble, no priors | The prior |
| A8 | Bayesian last layer | A joint posterior over the whole network: only the last-layer weights are uncertain, independently per action, and targets use the posterior mean |
| A10/A11 | NoisyNet | Any posterior; noise scale is learned by gradient descent |
| A12 | ε-greedy | Any uncertainty estimate |

R1 and R2 are also run under the per-step rule, which shows whether the coherence effect is a
property of posterior sampling itself or of its approximations. They supply the "ideal" value
of every diagnostic in §4.6. The ladder is descriptive; its confirmatory content is the two
contrasts that sit on it (C-COHERENCE, C-PROPAGATION).

**Bayesian last layer, pinned.** Features from the Double-DQN trunk; per-action Gaussian
posterior over last-layer weights by Bayesian linear regression on a replay sample; regression
targets use the posterior mean and the target network; the posterior is refreshed on a fixed
period. This follows Azizzadenesheli & Anandkumar (2018). The ratio of prior to noise variance
is its one tuned parameter.

**What the literature predicts for A8.** Janz et al. (2019) report that this family failed to
beat uniform exploration on a sparse binary tree while bootstrapped DQN succeeded. They do not
blame missing uncertainty propagation, which they call "neither sufficient nor necessary" for
exploration under posterior sampling. They point to a different property, which they name
posterior sampling policy matching: factorised per-state distributions cannot produce a sample
that is jointly right along a path. The pre-registered expectation is that A8 fails on DeepSea
with healthy per-state diagnostics and a joint path fraction near zero (§4.6).

**Cited, not run.** EVE (Schmitt et al. 2023) keeps one network, a Gaussian posterior over all
its parameters, one sample per episode for acting and targets built from sampled parameters. It
sits between the ensembles and the last layer. EVE and Langevin DQN are the only pre-approved
later additions to the ladder, and only after Part A is analysed.

### 4.4 Sizes, seeds and compute rules

- **Default ladder:** N ∈ {6, 9, 12, 16, 20, 25, 32, 40}. **Tuning sizes:** {8, 11, 14},
  disjoint from the ladder.
- **Pilot ladder rule.** The pilot runs A1 and A2 on 10 seeds at the four largest sizes
  (3 seeds elsewhere). Three seeds cannot carry this rule: a cell that truly discovers 30% of
  the time shows 0 of 3 a third of the time.
  - *Top of the ladder:* the smallest size at which A1 discovers in at most 1 of 10 pilot
    seeds. If A1 discovers in 2 or more of 10 at N=40, sizes 50 and then 64 are piloted and
    appended.
  - *Transition sizes:* the ladder must contain at least two sizes at which A1 or A2 discovers
    in 2–8 of 10 pilot seeds. If not, midpoint sizes around the breaking point are inserted.
  - Sizes above the top are dropped. The final ladder has eight sizes: it is brought back to
    eight by inserting midpoints around the breaking point or dropping the smallest sizes, and
    it never contains a tuning size.
- **Seeds:** 20 per cell and size; 30 if the pilot projects a 95% half-width above Δ/2 = 0.038
  on the primary contrast.
- **Early stop:** a run ends after 200 consecutive optimal-return episodes. The discovery
  episode is logged at that point (§9.2), so the primary outcome is untouched; later
  bad-episode counts are recorded as zero and flagged.
- **Futility skip:** a cell is not run at a size if it scored zero discoveries at both of the
  two next-smaller sizes. Skipped runs are recorded as "no discovery, assumed by monotonicity"
  and counted in the paper.

### 4.5 Outcome, contrasts and statistics

**Primary outcome per run: the log-time discovery score**

    S = 1 − ln(T) / ln(B)

where T is the episode (1…B) in which positive reward is first obtained and B = 10,000 is the
budget; `S = 0` if the reward is never found. Discovery at episode 10, 100, 1,000 and 10,000
scores 0.75, 0.50, 0.25 and 0. A tenfold difference in time is 0.25 at any speed; a twofold
difference is 0.075. It needs no censoring model: a run that just misses the budget and a run
that finds the reward in the last episode score the same.

v1.0 used the linear score `1 − T/B`. On that scale discovery at episode 100 and at episode
1,000 score 0.99 and 0.90, so a tenfold speed difference is smaller than the old margin.

**Estimand per contrast:** the difference in mean S between two cells, averaged with equal
weight over the eight ladder sizes.

**Interval:** 95% stratified percentile bootstrap, seeds resampled within cell and size, 10,000
resamples.

**Test:** two-sided stratified permutation test. Cell labels are permuted within each size;
the statistic is the estimand; 100,000 permutations.

**Smallest effect of interest:** Δ = ln 2 / ln B = 0.075, a factor of two in
episodes-to-discovery on average over the ladder. This replaces the inherited ±0.10.

**Confirmatory family** (Holm correction at α = 0.05 over the three permutation p-values):

| Contrast | Cells | Question | Tuned parameters involved |
|---|---|---|---|
| C-COHERENCE | A1 − A2 | Does committing to a sample for the episode matter? | None. One factor differs: resampling period |
| C-PROPAGATION | A1 − A13 | Must each member bootstrap from its own beliefs? | None. One factor differs: target construction |
| C-OPTIMISM | A4 − A2 | Can per-step optimism do what per-step sampling cannot? | β in A4 (declared exception, R4) |

C-OPTIMISM compares a cell with one selected parameter against a cell with none. Its claim is
worded accordingly: "UCB at the best of four pre-listed β". If A2 wins, the result is strong.
If A4 wins, it holds for the selected β and the sensitivity curve is shown beside it.

**Descriptive, with intervals and no test language:**

- A4 − A1 (is optimism as good as commitment?).
- A1 − A8 and A2 − A9 (the Bayesian last layer). These are whole-method comparisons: the cells
  differ in estimator family, network count, priors, masks and a tuned ratio, so they cannot
  pass the C11/C13 audits and are labelled as such.
- C-USE (A1 − A5), C-PRIOR (A1 − A6), the `prior=off` coherence pair (A6 − A7), both NoisyNet
  cells, and the ladder ordering of §4.3.
- Secondary outcomes for every cell: discovery probability at budget (the old primary,
  comparable with bsuite), the linear discovery AUC of staged Fix #4 at exact-episode
  resolution, bsuite's bad-episode count, and the breaking-point size (where discovery
  probability crosses 50%, by interpolation over the ladder).

**Equivalence guard, per size.** On the log-time scale a size where every seed discovers still
carries information (speed), so the only uninformative case is the floor. For a pair of cells,
a ladder size is *informative* if at least one of the two discovers in at least 10% of seeds
there.

- "Practically negligible" may be written only if the interval lies inside ±Δ **and** the pair
  has at least two informative sizes.
- If the interval lies inside ±Δ with fewer than two informative sizes, the wording is
  "indistinguishable at the resolution of this ladder". That is a statement about the ladder,
  not an equivalence claim.

**Power, illustrative.** Assume three sizes in transition (per-run standard deviation of S
about 0.2), three where every seed discovers (about 0.08) and two at the floor. Then the
standard error of a contrast is about 0.015 with 20 seeds, the 95% half-width about 0.03, and
the smallest detectable difference at 80% power about 0.04–0.05, a factor of roughly 1.5 in
time. Equivalence is then reachable. These are assumptions, not measurements; the pilot's
minimum-detectable-effect note replaces them, and the seed rule of §4.4 acts on it.

### 4.6 Diagnostics: the path-hazard decomposition

For a snapshot with M value samples and the optimal path `s_0 … s_{N−1}`:

- `h_episode` = fraction of samples whose greedy action is optimal at **every** path state.
  This is the chance that the per-episode rule finds the reward in the next episode.
- `h_step` = product over path states of the fraction of samples that are optimal **at that
  state**. This is the same chance under the per-step rule.
- `h_commit(m)` = the same with samples held for blocks of m steps. Computed for every m, this
  is a dose-response curve that costs no runs; cell A3 checks one point of it.
- `h_mean`, `h_ucb` = whether the greedy policy on the mean, or on mean + β·std, follows the path.

What this buys:

1. **A within-run counterfactual.** At any snapshot of an A1 run, `h_step` is the hazard the
   per-step rule would have had *with the same estimator state*. Between-cell comparisons
   cannot give this, because the cells' data diverge.
2. **A self-check.** Observed discovery times must be consistent with the hazard sequence of the
   rule that actually ran. A mismatch is a pipeline bug.
3. **An account of ψ.** Knyazhitskiy's law, `P = 1 − (1 − ψ^N)^K`, reads as "at least one of K
   members is optimal at all N path states, each with probability ψ". The per-state fraction
   above is that probability, measured. Pre-registered secondary analysis: fit ψ on our own A1
   and A6 cells and compare it with the geometric mean of the measured per-state fractions
   before discovery. This uses our data only and does not depend on matching his setup.
4. **The last-layer question.** If A8 fails with healthy per-state fractions but
   `h_episode ≈ 0`, the failure is in the joint structure across states, which is what Janz et
   al. argue.
5. **The propagation question.** A13 shows what the hazards look like when targets are shared.

Two Q*-referenced additions: the fraction of samples with `Q_m(s, a*) ≥ Q*(s, a*)` at each path
state (the stochastic-optimism quantity in the RLSVI analysis), and its joint version along the
path. Diagnostics 1–7 stay as secondary.

**What has to change in the recording** (v1.0 assumed none of this was needed):

- *When.* The trainer snapshots at 20 evenly spaced checkpoints, most of which fall after
  discovery. New schedule: 40 geometrically spaced episodes from 1 to B, plus one snapshot at
  the first discovery.
- *How many samples.* For ensembles M = K and the hazards are exact, because the agent really
  does pick one of K members. For the Bayesian last layer and NoisyNet the current M = 30 is
  too few; M = 1,000 draws. A joint fraction then resolves down to 0.001. `h_step` is a product
  of per-state fractions and resolves far lower.

### 4.7 Tuning

**Rule.** No cell in a confirmatory contrast carries a parameter tuned on the outcome, with the
one declared exception of β in A4. A parameter shared by two compared cells is tuned on both,
pooled, never on one.

**Fixed, not tuned:** the backbone; the prior scale (3.0); ε for A5 and A12 (0.05). ε is fixed
because tuning it would repeat finding #4: ε-greedy has no signal beyond the smallest sizes, so
a handful of lucky runs would choose.

**Tuned, each with four pre-listed candidates on the tuning sizes {8, 11, 14}:**

| Parameter | Cells | Runs |
|---|---|---|
| UCB β | A4 | 4 candidates × 3 sizes × 5 seeds = 60 |
| Last-layer variance ratio | A8 and A9, pooled | 4 × 3 × (3 + 3 seeds) = 72 |
| NoisyNet initial σ | A10 and A11, pooled | 4 × 3 × (3 + 3 seeds) = 72 |

Objective: mean log-time score over the candidate's runs; ties go to the lower candidate index.
If every candidate scores zero at a size, that size is dropped from the objective and the fact
is reported. If every candidate scores zero everywhere, the source paper's default is used and
the method is reported as "no signal in tuning".

**Prior-scale sensitivity (exploratory).** A1 and A2 at prior scale 1, 5 and 10, on the tuning
sizes with 3 seeds: 54 runs. bsuite's 3.0 was chosen by its authors for per-episode sampling,
so a residual advantage for A1 cannot be excluded. The sweep shows how far C-COHERENCE moves
with the scale, on both arms.

### 4.8 Validation anchors (before any confirmatory run)

- **V1.** bsuite's default `boot_dqn` configuration exactly (K = 20, prior scale 3, its ε
  schedule) on N ∈ {10, 20, 30, 40, 50}, 10 seeds. Pass rule:
  - Per-size reference values are written into the pre-registration **before V1 runs**, for
    two quantities: discovery within budget and bsuite's own bad-episode count. They are taken
    from bsuite's published per-size results. If those cannot be extracted, bsuite's reference
    implementation is run on three sizes to produce them.
  - V1 passes if no size has an observed discovery count outside the central 95% binomial
    range for its reference rate, and the bad-episode counts overlap the reference range.
  - Discovery alone is not a usable check at N=10: uniform-random actions find the reward
    there within 10,000 episodes almost surely. That is why the bad-episode count is included.

  V1 checks the absolute performance of one reference agent. It does not condition on a
  ranking of studied cells, so rule C0 is respected.
- **V2.** Tabular RLSVI solves every ladder size and its learning time grows polynomially in N.
- **V3.** The hazard self-check of §4.6 passes on pilot data.

A failed anchor stops everything until explained.

### 4.9 Relation to the published scaling law

v1.0 called the comparison with Knyazhitskiy's law an out-of-sample prediction that we check
for free. That overclaimed. We run one ensemble size, so only the dependence on N at K=10 is
comparable, and his setup differs from ours in ways that each move discovery rates:

| | His code | This plan |
|---|---|---|
| ε on top of the ensemble | Annealed from 1.0 to 0.05 over the first half of training | None |
| Episodes per run | 50,000 in the sweeps | 10,000 |
| Bootstrap mask | p = 1 (no masking) | Ber(0.5) |
| Parallel environments | 24 | 1 |
| Learning rate, batch | 2e-4, 64 | 1e-3, 128 |
| "Discovery" | Any episode with return ≥ 0.95 | First positive reward |

The comparison is therefore reported descriptively: his fitted curve is drawn beside our A1 and
A6 data, with the table above. A mismatch is not evidence against his law. The analysis of ψ
in §4.6 is separate and stands on our own data.

---

## 5. Part B — MinAtar (retro miniatures)

Seven cells.

| Id | Cell | Why it is here |
|---|---|---|
| B1 | Double DQN, ε-greedy | Baseline |
| B2 | Double DQN, εz-greedy (action repeats, zeta-distributed durations, μ = 2) | Commitment without uncertainty |
| B3 | Ensemble, sample per episode | Commitment with uncertainty |
| B4 | Ensemble, sample per step | Uncertainty without commitment |
| B5 | Ensemble, ε-greedy on the mean | Ensembling without directed exploration |
| B6 | Bayesian last layer, sample per episode | Bayesian estimator |
| B7 | NoisyNet | Learned-noise control |

**What "the same cells" means across tiers.** The use-rule contrast is the same everywhere. The
ensemble underneath is the locally standard one, and Parts B and C are configured identically
so that the miniature-versus-original comparison is clean.

| | Part A (DeepSea) | Part B (MinAtar) | Part C (Atari) |
|---|---|---|---|
| Members | 10 separate MLPs | 10 heads on a shared conv trunk | 10 heads on a shared conv trunk |
| Bootstrap mask | Ber(0.5) (bsuite) | p = 1 (Osband 2016) | p = 1 (Osband 2016) |
| Trunk gradient scaling | not applicable | 1/K | 1/K |
| Targets | per member | per head | per head |
| Prior scale | 3.0, fixed | one value for B3–B5, selected as below | carried from Part B unchanged |
| Tuning | none in the ensemble cells | one pooled search | none |

- **Prior scale on games.** One value is shared by B3, B4 and B5. It is chosen from
  {0, 1, 3, 10} by a search pooled over all three cells, so no arm of a contrast is favoured.
  Zero is a candidate, so "no prior" is nested and C-PRIOR on games is read off the curve.
- **Games:** tuning on Breakout and Asterix; evaluation on Freeway, Seaquest and Space Invaders.
- **Budget:** 1M steps, checkpoints at 100k / 500k / 1M; 10 seeds; sticky actions as pinned.
- **Backbone:** fixed to the published MinAtar DQN settings (Young & Tian 2019).
- **Tuning:** one 4-candidate parameter per method family, 3 seeds × 2 tuning games at 500k.
  B1: final ε. B2: final ε (μ fixed at 2). B3–B5: prior scale, pooled. B6: variance ratio.
  B7: initial σ. Candidates are ranked within each game by the IQM of mean online return over
  the run; the score is the mean rank; ties go to the lower index.
- **Runs:** 168 tuning (24 + 24 + 72 + 24 + 24) + 210 evaluation, about 294M agent steps.

**Pre-registered game contrasts** (per game, bootstrap intervals, probability of improvement, no
test language): G-COHERENCE = B3 − B4; G-UNCERTAINTY = B3 − B2; G-ENSEMBLE = B3 − B5;
G-BAYES = B6 − B1 and B3 − B1.

**Definitions used by the scorecard and by Q-C.**

- *Verdict* of a contrast on a game: **positive** or **negative** if the 95% bootstrap interval
  of the difference in final-checkpoint mean return excludes zero, otherwise **unresolved**.
- *A directional prediction is a hit* if the point estimate has the predicted sign. It is
  *supported* if the verdict also has that sign. A prediction of "no difference" is a hit if
  the verdict is unresolved and the probability of improvement lies within 0.35–0.65.
- *A miniature's verdict holds on the original* if the Atari point estimate has the same sign
  as a resolved MinAtar verdict. Unresolved MinAtar verdicts are not scored.
- Results are reported as counts with the full list. With 10 seeds on MinAtar and 5 on Atari,
  no per-game significance is claimed, and "unresolved" is the expected outcome for small
  effects.

**Prediction scorecard.** After Part A is analysed and before any Part B evaluation run, each
contrast gets a written directional prediction per game class (hard, easy). The paper reports
hits and misses.

**Limits of this tier.** Both tuning games are easy-exploration titles, and Freeway is the only
hard one in the evaluation set. Tuning on easy games may select low-exploration settings (a
prior scale of zero, a small ε); that is reported, not corrected. Part B alone cannot establish
an exploration benefit. It can show whether the DeepSea contrasts leave any trace on dense
games, and it sets up the pairing with Part C.

---

## 6. Part C — Atari 2600 (retro originals)

Five cells. Each is configured as its Part B counterpart in everything the method defines
(table in §5); the backbone is the standard Atari one.

| Id | Cell | Part B counterpart |
|---|---|---|
| ALE-1 | Double DQN, ε-greedy | B1 |
| ALE-2 | Double DQN, εz-greedy | B2 |
| ALE-3 | Ensemble, sample per episode | B3 |
| ALE-4 | Ensemble, sample per step | B4 |
| ALE-5 | Bayesian last layer, sample per episode | B6 |

Six games in two groups:

| Group | Games | Purpose |
|---|---|---|
| Paired with Part B | Freeway, Seaquest, Space Invaders | Does the miniature's verdict hold on the original? |
| Hard exploration, dense reward | Frostbite, H.E.R.O., Ms. Pac-Man | Where the literature expects exploration gains early |

- **Budget:** 10M frames per run (20M if the measured cost allows it inside the cap), checkpoints
  at 2M / 5M / 10M; 5 seeds; sticky actions 0.25 as in Taïga et al.; replay 250k transitions.
- **No tuning on Atari.** Backbone from the standard Double-DQN settings; method parameters
  carried from Part B unchanged. Stated as a limitation.
- **Runs:** 150.
- **Gate:** no Part C run before Pong is solved by ALE-1 inside the budget. The Pong run also
  supplies the missing throughput measurement (§7).
- **Same contrasts, definitions and scorecard as Part B**, with predictions written after Part B.

**Game groups.** The grouping is Bellemare et al. (2016) as reproduced in Table 1 of Taïga et
al. Freeway is in the hard, sparse-reward group; Frostbite, H.E.R.O. and Ms. Pac-Man are in the
hard, dense-reward group; Seaquest and Space Invaders are in the two easy groups. The table's
column layout was lost in the text we fetched and was reconstructed from the row order; the
sparse column matches the seven games named in the paper's text. Glance at the PDF before
freezing.

Honest limits of this tier:

- Montezuma's Revenge, Pitfall!, Private Eye, Solaris, Venture and Gravitar are out of reach at
  this budget and are not attempted.
- Five seeds on six games is a small-sample check, not a benchmark-grade Atari result.

One outcome worth naming in advance: Azizzadenesheli & Anandkumar report early sample-efficiency
gains for the Bayesian last layer on Atari, while Janz et al. report it failing on a sparse
tree. If ALE-5 helps on Atari while A8 fails on DeepSea, the paper can say that the gain on
games is not deep exploration.

---

## 7. Compute

**The machine.** A laptop: AMD Ryzen 7 PRO 4750U, 8 physical cores (16 threads), 30 GB RAM, no
GPU. v1.0 called it 16 cores; that was the thread count. The timing files already in the repo
(`compute/benchmarks/RESULTS.md`, `logs/search/backbone/*.compute.json`) come from a different
and much slower box, and `RESULTS.md` times bare gradient steps of proxy networks. v1.0 built
its estimates on those proxies. This section replaces them.

**Measured on 2026-12-02** with the repo's real trainer at `de13c2e` and the existing agents
(one torch thread per process; batch 128 on DeepSea, 32 on MinAtar; bursts of 30–60 seconds):

| Workload | ms per step, alone | 8 runs in parallel | 16 in parallel |
|---|---:|---:|---:|
| DeepSea N=20, Double DQN | 1.7 | 3.5 | — |
| DeepSea N=20, K=10 ensemble | 4.5 | 7.0 | 16.8 |
| DeepSea N=40, K=10 ensemble | 6.6 | — | — |
| MinAtar Breakout, Double DQN | 3.5 | 7.9 | — |
| MinAtar Breakout, K=10 ensemble | 7.4 | 14.8 | — |

Readings: eight single-thread workers is the right setting. Sixteen are slower in total than
eight, and more threads per process gave nothing. For comparison, the old box logged about
22 ms per step per worker for single-head Double DQN on DeepSea.

**Load and estimate per tier** (8 workers; size effects scaled from the N=20 and N=40 timings):

| Tier | Runs | Agent steps | Estimate on this machine |
|---|---:|---:|---|
| A — confirmatory (13 cells × 8 sizes × 20 seeds) | 2,080 | 416M | ≈3.9 days |
| A — pilot, tuning, sensitivity, anchor | 676 | 122M | ≈1.3 days |
| **A — total** | 2,756 | 538M | **≈5 days at burst speed, before the early-stop and futility rules; allow 5–7** |
| **B — MinAtar** | 378 | 294M | **≈5 days at burst speed; allow 5–7** |
| **C — Atari** | 150 | 150 × 10M frames | **not measured. Capped at 8 days locally or 100 GPU-hours on a free lane** |
| Tabular references | — | — | minutes |

**Total: about three weeks of unattended compute, no paid GPU.**

What the "allow" ranges cover, none of it measured yet:

- The new cells (separate-network ensembles, the last-layer posterior refresh, 1,000-draw
  diagnostics) do not exist and may cost more per step than the agents timed above.
- The timings are short bursts on a 15-watt laptop chip. Days of sustained load will run
  slower by an unknown amount.
- Other MinAtar games may be slower than Breakout.

**Part C is the weak number.** Rough arithmetic, not a measurement, says the full 150 runs need
about the whole 8-day cap on this CPU, so the descope ladder will probably fire unless a free
GPU lane is used. Published single-GPU DQN speeds imply 0.45–1.25 GPU-hours per 10M-frame run,
i.e. 70–190 GPU-hours for the tier.

**Against the old plan.** This is not the same envelope. Runs: about 3,280 against the old
2,500–3,000 plus ~300 for QR-DQN. Part A is at least five times the old Part A in agent steps
(old forecast: 1,100 runs at 20k–100k steps each), mostly because of the 10,000-episode budget.
Part B is about half the old 640M. Part C is new.

**Gate 0** repeats these timings for every new cell type, adds a two-hour sustained run, and
times Atari. Its numbers replace this section before the freeze.

**Optional accelerator.** Training all seeds of a cell in one process (stacked parameters,
`torch.func.vmap`) should remove much of the per-step framework overhead on these small
networks. The gain is unmeasured and is not required for the plan to fit.

**Descope ladder** (applied in this order, only by measured projection, before the affected runs
start). Part A's thirteen cells, eight sizes and seed count are never cut.

1. Part C frames stay at 10M (no upgrade to 20M).
2. Part C games 6 → 5 (drop Space Invaders).
3. Part C seeds 5 → 4.
4. Part C drops ALE-5 (Bayesian last layer on Atari).
5. Part B tuning candidates 4 → 3.
6. Part B evaluation seeds 10 → 7.
7. Part C is not run and is reported as descoped.
8. Part B is not run. Part A alone is the paper.

---

## 8. Order of work and gates

The spec's integrity machinery is kept: two-stage freeze, amendment policy,
confirmatory-integrity rule, Gates A and B, OSF mirror. Mapped onto the new order:

1. **Paperwork corrections** (§9.1). No compute.
2. **Build deltas for Part A** (§9.2), then **Gate 0** (§7).
3. **Validation anchors V1–V3** (§4.8).
4. **Open pilot**, explicitly labelled exploratory: all thirteen cells × the ladder × 3 seeds,
   the 10-seed ladder block of §4.4, the tuning searches and the prior-scale sensitivity.
   Outputs: where each cell breaks, pilot variance, the minimum-detectable-effect note, the
   final ladder and seed count.
5. **Freeze Part A** (pre-registration v2): valued draft, then **Gate A** (advisor protocol
   review) plus at least one external methodological read, then the final tag and **OSF
   mirror**. The TU Delft group behind the thesis and Priors Matter is the closest to this work.
6. **Part A confirmatory runs** on fresh seed indices, analysis, hazard decomposition.
7. **Gate B** (advisor results review). It shapes interpretation only; nothing enters the
   confirmatory family after it.
8. **Part B:** write predictions, freeze them as an addendum (tag + OSF), tune, evaluate.
9. **Part C:** write predictions, freeze (tag + OSF), Pong gate, evaluate under the cap.
10. Manuscript.

The pilot comes before the freeze on purpose. A frozen rule fed by a measurement that has not
been taken yet is how the size-selection problem of §1 arose.

**Fallback.** Part A alone is a complete paper: the use-rule contrasts, the propagation
ablation, the ladder and the hazard decomposition. Parts B and C extend it and are the first
things cut.

---

## 9. Changes to the repository

### 9.1 Documents

- `protocol/positioning.md`: replace §3.4 with the located thesis and its paper version;
  correct the §A.5 null about MinAtar comparisons; add the neighbours of §12 that are missing;
  extend the search protocol beyond arXiv and OpenAlex to general web search, OpenReview,
  Semantic Scholar and university repositories; rewrite the claim table to match §2.
- Spec v7.0 and plan v5.0 written from this document once adopted, carrying the reversals of
  §3.1 as signed.
- `protocol/preregistration.md`: superseded by a v2 draft after the pilot. `prereg-draft` was
  never finalised, so this is a new draft, not an amendment. A short history note discloses that
  the backbone sweep was run and seen, and that it no longer influences any configuration.
- `README.md`, `STATUS.md`, `protocol/advisor_onepager.md`: one question, stated once (§2).

### 9.2 Code

| Where | Change | Needed for |
|---|---|---|
| `src/utils/conventions.py`, `src/deep_sea.py` | Per-cell action mapping; Q* solver indexes `[row, col]` | A |
| `src/networks.py` | Batched independent-member MLP ensemble (DeepSea only) | A |
| `src/bdqn.py` | Use rules `ucb` and `commit_m`; shared-mean-target option (A13); mask p=1 option for games | A, B, C |
| `src/noisynet.py` | Per-episode noise option | A |
| `src/bll.py` (new) | Bayesian last-layer agent on the Double-DQN trunk | A, B, C |
| `src/tabular_rlsvi.py` (new) | R1 and R2 reference agents | A |
| `src/trainer.py` | **Log the exact first-discovery episode and step** as metric rows (today: a 0/1 flag at 20 checkpoints); log bad-episode counts; early-stop and futility rules; pin one torch thread per process | A |
| `src/diagnostics/recorder.py`, `samplers.py` | Geometric snapshot schedule plus a snapshot at discovery; 1,000 draws for non-ensemble estimators | A |
| `src/diagnostics/path_hazard.py` (new) | §4.6 reducers over the stored samples | A |
| `src/search.py`, `src/config.py` | Retire the backbone search; pooled objective and zero-signal rule; `estimator` and `use_rule` enums | A, B |
| `analysis/hierarchy/` | Log-time estimand, stratified bootstrap and permutation test, Holm, per-size equivalence guard, verdict and scorecard definitions | A, B, C |
| `src/ddqn.py` | εz-greedy option | B, C |
| `src/atari_env.py` (new), `src/networks.py` | ALE adapter with sticky actions; Nature-CNN trunk | C |
| Trainer (optional) | Seed-batched lane | A, B |

Existing tests that pin the per-row mapping, the shared-trunk DeepSea path and the 20-checkpoint
snapshot schedule will need updating; the RNG derivation scheme and CSV schema do not change
(new quantities enter as metric rows).

---

## 10. Risks

| Risk | What happens |
|---|---|
| Anchor V1 fails | Stop and debug. Nothing downstream is interpretable without it. |
| Every contrast in Part A is 0-versus-1 at every size | The pilot ladder rule exists to prevent this. If it still happens, the tests remain valid and the result is worded "at the resolution of this ladder". |
| A13 does not behave as an ablation (for instance, shared targets destabilise learning) | Caught in the pilot. If A13 fails to learn even at the smallest sizes, C-PROPAGATION is demoted to descriptive before the freeze and the reason is reported. |
| The Bayesian last layer needs more care than one tuned ratio | It is a known-fragile method and is descriptive here. If the pilot shows it is broken rather than weak, it is reported as "did not train under the fixed backbone". |
| Part C shows nothing at 10M frames | Reported as such, with the 2M/5M/10M curves. The claim is then limited to Parts A and B. |
| The paper version of the thesis already covers use rules or explains ψ | "A Simple Scaling Model for Bootstrapped DQN" (Knyazhitskiy, van der Vaart) is on OpenReview: rejected by TMLR, and listed as an EWRL 2026 poster. Abstracts and README show no use-rule axis and no account of ψ, but nobody here has read the body. Read the PDF before the freeze; contact the authors. |
| The laptop cannot sustain three weeks of full load | Gate 0's sustained run measures this. Parts B and C can move to the free lanes described in `compute/A1-compute-cost-and-free-tier-execution-plan-v1.1.md`. |
| Scope creep | The cut list of §3 is closed. EVE and Langevin DQN are the only pre-approved later additions to the ladder, and only after Part A is analysed. |

---

## 11. Decisions the owner should confirm

1. **The reversals R1–R9 of §3.1**, each individually.
2. **Smallest effect of interest:** a factor of two in episodes-to-discovery.
3. **UCB in the confirmatory family** with the restricted wording, or descriptive (R3).
4. **Stack:** stay in PyTorch and add an optional seed-batched lane, rather than port Part A to
   JAX. (Knyazhitskiy's JAX code is MIT-licensed and fast, but reusing it would turn any
   comparison with his results into a self-comparison and discard the existing audits.)
5. **Part C lane and cap:** local CPU capped at 8 days, or the free GPU lanes at 100 GPU-hours.
6. **Cuts:** the K axis, QR-DQN, the 800-run tuning tier, MiniGrid and Classic Control.
7. **Bayesian additions:** tabular RLSVI as reference and the Bayesian last layer as the one new
   deep estimator; EVE and Langevin DQN deferred.
8. **Title.** A candidate that matches §2: *"Commitment, Optimism, or Posterior Quality? What
   Buys Exploration from DeepSea to Atari."*

---

## 12. References

**Read or checked for this plan (December 2026).** "Partly" means the opening sections were read
verbatim and the rest only through an automatic summary; check an exact number against the
paper before reusing it.

- Knyazhitskiy, *A Unified Scaling Law for Bootstrapped DQNs*, TU Delft BSc thesis, June 2025.
  <https://repository.tudelft.nl/record/uuid:6fb011b5-c2dc-429f-8ae8-e68ecc7d1680> ·
  code <https://github.com/knyazer/bootstrapped-dqn-scaling> (README and `main.py` read)
- Knyazhitskiy & van der Vaart, *A Simple Scaling Model for Bootstrapped DQN*. OpenReview
  `OpfrMFep8B` (TMLR, rejected) and `I5mtpx96DA` (EWRL 2026 poster). **Metadata and abstracts
  only; body not read.**
- Osband, Aslanides, Cassirer, *Randomized Prior Functions for Deep RL*, NeurIPS 2018. arXiv:1806.03335
- Osband et al., *Deep Exploration via Bootstrapped DQN*, NeurIPS 2016. arXiv:1602.04621 (read in full)
- bsuite `boot_dqn` and `dqn` default agents, DeepSea environment and sweep.
  <https://github.com/google-deepmind/bsuite> (source files read)
- Dabney, Ostrovski, Barreto, *Temporally-Extended ε-Greedy Exploration*, ICLR 2021. arXiv:2006.01782 (partly)
- Azizzadenesheli, Anandkumar, *Efficient Exploration through Bayesian Deep Q-Networks*. arXiv:1802.04412
- Janz et al., *Successor Uncertainties*, NeurIPS 2019. arXiv:1810.06530 (partly; the quoted sentence is verbatim from §1)
- Schmitt, Shawe-Taylor, van Hasselt, *Exploration via Epistemic Value Estimation* (EVE). arXiv:2303.04012 (partly)
- Taïga et al., *On Bonus-Based Exploration Methods in the ALE*, ICLR 2020. arXiv:2109.11052
- O'Donoghue, Osband, Ionescu, *Making Sense of RL and Probabilistic Inference*, ICLR 2020. arXiv:2001.00805
- Osband et al., *Approximate Thompson Sampling via Epistemic Neural Networks*, UAI 2023. arXiv:2302.09205
- Dwaracherla et al., *Ensembles for Uncertainty Estimation: Benefits of Prior Functions and Bootstrapping*, TMLR 2023. arXiv:2206.03633
- Lin et al., *The Curse of Diversity in Ensemble-Based Exploration*, ICLR 2024. arXiv:2405.04342
- *Value Bonuses using Ensemble Errors for Exploration*, arXiv:2602.12375 · *DP-DQN*, arXiv:2610.27570 · *EUBRL*, arXiv:2512.15405
- Ishfaq et al., *More Efficient Randomized Exploration via Approximate Sampling*, RLC 2024. arXiv:2406.12241
- Zhang & van Hoof, *Deep Coherent Exploration for Continuous Control*, ICML 2021

**Taken from `protocol/positioning.md` or the external check; not re-read:**

- *Priors Matter: Misspecification in Bayesian Deep Q-Learning*, arXiv:2508.21488 (positioning
  §3.2). Reported by the external check as by van der Vaart, Yorke-Smith and Spaan, the group
  behind the thesis.
- *Auditing the Risk Claims of Distributional RL*, arXiv:2607.11607 (positioning §3.3). The
  "July 2026 audit paper" of §3.

**Cited from memory; verify before use:**

- Bellemare et al. 2016, *Unifying Count-Based Exploration and Intrinsic Motivation* (original of the game table)
- Chen et al. 2017, *UCB Exploration via Q-Ensembles* (arXiv:1706.01502)
- Lu & Van Roy 2017, *Ensemble Sampling*
- Osband et al. 2019, *Deep Exploration via Randomized Value Functions* (tabular RLSVI)
- Machado et al. 2018, *Revisiting the Arcade Learning Environment* (sticky actions)
- Young & Tian 2019, *MinAtar* (DQN settings)
- Plappert et al. 2018, *Parameter Space Noise for Exploration*

---

## Appendix A — Check record, 2026-12-02

**Confirmed against the repo at `de13c2e`:**

- Staged Fix #4 (`protocol/decisions/staged_stage3_protocol_fixes.md`) states that the tuning
  objective must not be a confirmatory outcome, and defines its score at checkpoint resolution.
- `src/trainer.py` logs discovery as a 0/1 flag at 20 evenly spaced checkpoints and records
  diagnostics at the same points; `src/diagnostics/samplers.py` fixes NoisyNet draws at 30.
- Spec v6.3 lists "no ALE", bans transfer claims, and keeps UCB exploratory behind Gate B.
- The backbone sweep's timing files average about 22 ms per step per worker.
- `protocol/positioning.md` §3.1–3.3 already holds EVE, Priors Matter and the July 2026 audit.

**Confirmed at the source:** bsuite's `boot_dqn` default uses ε = 10/(10+t) and its `dqn`
default uses constant ε = 0.05; the thesis code's settings in §4.9; the Janz et al. sentence in
§4.3; EVE's posterior, sampling and target construction; the Osband 2016 variants being
chain-only.

**Computed:** the action-repeat figure in §1 (exact enumeration over all 2^10 required action
strings); the run and step counts in §7; the power illustration in §4.5.

**Measured:** the timings in §7.

**Not verified by this project:** the body of the scaling-model paper; EVE's ablations; the
authorship of Priors Matter; that every arXiv id in §12 resolves (reported by the external
check); bsuite's published per-size DeepSea results; Atari throughput; the entries listed as
"from memory".
