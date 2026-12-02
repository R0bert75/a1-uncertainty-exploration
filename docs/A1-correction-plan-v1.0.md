# A1 — Correction plan v1.0

**Status:** proposal, 2026-12-02. Nothing here is adopted until the owner signs off; until then
spec v6.3, plan v4.3 and the `prereg-draft` tag remain the record of what was planned.
**Builds on:** the December 2026 review of the repository at `53f6993`.
**Scope of this document:** what to change in the science, how to add a Bayesian axis and a
real-retro-games tier, and what it costs in compute. It deliberately contains no calendar.

Labels used throughout: **Part A** = DeepSea, **Part B** = MinAtar, **Part C** = Atari 2600 (ALE).
Cell ids (`A1`, `B3`, …) are defined in the tables of §4–§6.

---

## 0. Summary

1. **Fix Part A so it cannot fail for a boring reason.** The primary test moves from
   `prior=off` at sizes 22–50 (where the reference cell almost never finds the reward) to
   `prior=on` over a size ladder 6–40 that brackets every cell's breaking point. The outcome
   becomes time-to-discovery instead of a yes/no at the budget.
2. **Stop spending confirmatory effort on what a neighbour already measured.** The ensemble-size
   axis is dropped (Knyazhitskiy 2025 covers prior × K with 32 seeds per configuration). His
   scaling law becomes an out-of-sample prediction we check for free.
3. **Add "Bayesian" as a ladder of idealisations**, from an exact tabular posterior down to
   NoisyNet. Each rung removes one idealisation, so the study can say where the benefit of
   posterior sampling is lost. New deep estimator: a Bayesian last-layer DQN. New reference:
   tabular RLSVI, which costs seconds.
4. **Add "retro games" as a paired design.** MinAtar miniatures (Part B) and the original Atari
   titles (Part C) run the same cells, so the question "does the miniature's verdict hold on the
   real game?" has an answer. Part C is small (150 runs at 10M frames) and capped.
5. **Compute stays in the same envelope.** Roughly 10–18 days of unattended time on the local
   16-core machine with no paid GPU, against the old plan's 2,500–3,000 runs plus a 120 GPU-hour
   tuning tier. Part B's load shrinks by about 55%; the QR-DQN follow-up (≈300 runs) is cut.
6. **Run an open pilot before freezing anything.** The old draft froze twenty items without one
   learning curve from the methods under study.

---

## 1. Why the current design needs correcting

| # | Finding | Evidence |
|---|---|---|
| 1 | The primary contrast (C-COHERENCE at `prior=off`, K=10) sits where both arms score near zero. The frozen rule would then report "practically negligible effect", and the fixed sequence would strip every later test of confirmatory status. | Knyazhitskiy's fitted law gives ≈0.4% discovery on the default sizes and ≈2.4% on the down-shifted set for plain bootstrapped DQN at K=10. His fit is admittedly poor and his setup differs, so this is a prior, not a prediction. |
| 2 | The "practically negligible" branch can only fire at floor or ceiling. | With 20 seeds × 5 sizes the 95% half-width at mid-range rates is ±0.14, wider than the ±0.10 margin. |
| 3 | The closest neighbour was recorded as "not located". | `protocol/positioning.md` §3.4. It is a TU Delft thesis with public code; see §12. |
| 4 | The backbone tuning objective measured luck. | `logs/search/backbone/search_record.json`: 12 of 72 ε-greedy runs found the reward, none at N=20; the winner led by 0.008 IQM. |
| 5 | Part A is called a replication but departs from every reference setup at once. | Shared trunk instead of separate networks; per-row instead of per-cell action mapping; K=10 instead of 20; 2,000 episodes in dev configs against 10,000 (bsuite). |
| 6 | Part B cannot speak to exploration. | Of MinAtar's five source titles, Taïga et al. name Asterix, Seaquest and Space Invaders as easy-exploration and Freeway as the hard one; Breakout is not in their hard set. No mechanism cells run there. |

One piece of the December review is corrected here. It suggested adding temporally-extended
ε-greedy as a "commitment without uncertainty" arm on DeepSea. That does not work: with a
randomised action mapping, repeating an action index is the same as acting randomly, so the
arm collapses to ε-greedy by construction (Dabney et al. use the fixed-action variant in their
main text and report the randomised variant in an appendix). More generally, *any*
uncertainty-free commitment on DeepSea is a random deterministic policy, whose discovery
probability after E episodes is exactly `1 − (1 − 2^−N)^E`. So on DeepSea that control is a
reference curve we draw, not a cell we run, and the commitment-versus-uncertainty question is
asked on the game tiers, where action persistence means something.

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
  on small dense-reward games, and can blind commitment (action repeats) substitute for
  uncertainty there?
- **Q-C (retro originals, Atari, pre-registered descriptive).** Does each MinAtar verdict hold on
  the original title at a low frame budget?

**What remains new after the neighbours are counted** (phrased as "we did not identify"):

- A use-rule study on DeepSea at many seeds that includes an optimism rule and a dose of
  commitment, with ground truth. Knyazhitskiy varies only the estimator; O'Donoghue et al.
  2020 vary the rule and, as far as we have checked, report performance rather than
  ground-truth diagnostics.
- An explanation of Knyazhitskiy's fitted parameter ψ. He leaves "what does ψ capture?" open.
  §4.6 measures the quantity his law implies.
- The idealisation ladder from exact tabular posterior to NoisyNet under one protocol.
- Per-step versus per-episode sampling on real Atari. In the text of Osband et al. 2016 that we
  could read, those variants are reported on the chain only (verify against the full paper).
- A paired miniature-versus-original evaluation of the same cells.

---

## 3. What is kept, changed and dropped

| Item in spec v6.3 | Decision | Replacement |
|---|---|---|
| C-COHERENCE at `prior=off`, K=10 as the single primary | **Changed** | Primary at `prior=on` (cell A1 vs A2); `prior=off` pair kept as descriptive |
| Fixed-sequence gatekeeping over four tests | **Changed** | Holm correction over three confirmatory contrasts (§4.5) |
| Discovery probability at budget as primary outcome | **Changed** | Normalised discovery AUC (the quantity already defined in staged Fix #4) |
| Three confirmatory size sets + selection rule | **Dropped** | One ladder of eight sizes (§4.4) |
| SESOI Δ=0.10 with equivalence reading | **Kept, guarded** | Equivalence may be claimed only if a sensitivity precondition holds (§4.5) |
| C-K: K ∈ {5,10,20}, four extra cells | **Dropped** | Cite Knyazhitskiy; check his law out of sample |
| C-USE, C-PRIOR | **Kept** | As labelled replications, descriptive |
| Backbone tuned on ε-greedy DDQN (winner c01) | **Dropped** | bsuite published hyperparameters, fixed; the sweep is disclosed as exploratory |
| Shared trunk on DeepSea; per-row action mapping | **Changed** | Separate networks; per-cell mapping (§4.1) |
| RQ2-L (marginal alignment vs time-to-success) | **Demoted** | Secondary. Primary mechanism analysis is the path-hazard decomposition (§4.6) |
| Diagnostics 1–7 | **Kept** | Secondary, already implemented |
| MinAtar "canonical four", K_shared rule, 240 + 800 tuning runs, cap X | **Dropped** | Seven cells, fixed backbone, 4-candidate mini-search each (§5) |
| QR-DQN exploratory follow-up (~300 runs) | **Dropped** | The July 2026 audit paper covers that ground |
| MiniGrid, Classic Control, PSRL ceiling items | **Dropped** | Tabular RLSVI enters as a reference (§4.3) |
| RNG derivation, CSV schema, C11/C13 audits, diagnostics substrate | **Kept** | Unchanged; the stored raw samples are what make §4.6 cheap |

---

## 4. Part A — DeepSea

### 4.1 Fidelity fixes

1. **Action mapping per cell** (N×N Bernoulli), as in bsuite and Osband et al. 2018, replacing the
   per-row mapping. This is what makes published curves usable as anchors.
2. **Ensemble members are separate networks** on DeepSea, as in Osband 2018, bsuite and
   Knyazhitskiy. The shared-trunk network stays for Parts B and C, where it is the faithful
   choice (Osband 2016 Atari setup).
3. **Episode budget 10,000 at every size** (bsuite), replacing the 2,000 in the dev configs.
4. **Backbone fixed to bsuite's `boot_dqn` defaults:** MLP [50, 50], Adam 1e-3, batch 128, replay
   10,000, target update every 4 steps, discount 0.99, bootstrap mask Ber(0.5). Nothing in the
   backbone is tuned. K = 10 throughout (K = 20 only in the anchor run, §4.8).

### 4.2 Cells

Twelve deep cells. "Sample" means act greedily on one posterior draw; the use rule says how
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
| A8 | Bayesian last layer | Sample per episode | New Bayesian estimator |
| A9 | Bayesian last layer | Sample per step | New Bayesian estimator |
| A10 | NoisyNet | Noise drawn per episode | Learned-noise control |
| A11 | NoisyNet | Noise drawn per step (standard) | Learned-noise control |
| A12 | Double DQN | ε-greedy | Baseline |

Undirected commitment is not a cell: its discovery probability is `1 − (1 − 2^−N)^E` and is
drawn on every figure as the "blind commitment" line (see §1).

### 4.3 The Bayesian ladder

Each rung removes one idealisation from the rung above. Rungs R1 and R2 are tabular and cost
seconds per run.

| Rung | Agent | What is given up relative to the rung above |
|---|---|---|
| R1 | Tabular RLSVI, fresh posterior sample each episode | — (exact posterior sampling in the linear-Gaussian model) |
| R2 | Tabular ensemble of 10 persistently updated samples | An unlimited supply of fresh samples |
| A1 | Deep ensemble + randomised priors | Exact tabular representation |
| A6 | Deep ensemble, no priors | The prior |
| A8 | Bayesian last layer | Uncertainty carried through the Bellman backup (targets use the posterior mean) |
| A10/A11 | NoisyNet | Any posterior; noise scale is learned by gradient descent |
| A12 | ε-greedy | Any uncertainty estimate |

R1 and R2 are also run under the per-step rule, which shows whether the coherence effect is a
property of posterior sampling itself or of its approximations. They supply the "ideal" value
of every diagnostic in §4.6.

**Bayesian last layer, pinned.** Features from the Double-DQN trunk; per-action Gaussian
posterior over last-layer weights by Bayesian linear regression on a replay sample; regression
targets use the posterior mean and the target network; the posterior is refreshed on a fixed
period. This follows Azizzadenesheli & Anandkumar (2018). The ratio of prior to noise variance
is the one tuned parameter. Janz et al. (2019) report that this family failed to beat uniform
exploration on a sparse binary tree while bootstrapped DQN succeeded, so the pre-registered
expectation is that A8 fails on DeepSea. The interest is in *how* it fails (§4.6).

### 4.4 Sizes, seeds and compute rules

- **Ladder:** N ∈ {6, 9, 12, 16, 20, 25, 32, 40}. Tuning sizes are {8, 14, 22}, disjoint from
  the ladder. The open pilot (§8) may move the top of the ladder; the rule is "the largest size
  is the first at which the best cell discovers in fewer than 10% of pilot seeds".
- **Seeds:** 20 per cell and size; 30 if the pilot projects a CI half-width above 0.08 on the
  primary contrast.
- **Early stop (after the outcome is fixed):** a run ends after 200 consecutive optimal-return
  episodes. Discovery time is already recorded, so the primary outcome is untouched; remaining
  regret is recorded as zero and flagged.
- **Futility skip:** a cell is not run at a size if it scored zero discoveries at both of the two
  next-smaller sizes. Skipped runs are recorded as "no discovery, assumed by monotonicity" and
  counted in the paper.

The two rules concentrate compute near each cell's breaking point, which is where the
information is.

### 4.5 Outcome, contrasts and statistics

**Primary outcome per run:** normalised discovery AUC, `A = 1 − T/B`, where T is the episode of
first positive reward and B the budget; `A = 0` if the reward is never found. It needs no
censoring model and is the same quantity as staged Fix #4.

**Estimand per contrast:** the difference in mean A between two cells, averaged with equal weight
over the eight ladder sizes. 95% stratified bootstrap CI, seeds resampled within cell and size.

**Confirmatory family** (Holm correction at α = 0.05):

| Contrast | Cells | Question |
|---|---|---|
| C-COHERENCE | A1 − A2 | Does committing to a sample for the episode matter? |
| C-OPTIMISM | A4 − A2 | Can per-step optimism do what per-step sampling cannot? |
| C-PROPAGATION | A1 − A8 | Does the posterior have to be carried through the backup? |

**Descriptive, with CIs and no test language:** A4 − A1 (is optimism as good as commitment?),
C-USE (A1 − A5), C-PRIOR (A1 − A6), both NoisyNet cells, the `prior=off` coherence pair
(A6 − A7), the full ladder ordering of §4.3, and bsuite-style total regret for comparability.

**Equivalence guard.** "Practically negligible" may be written only if the CI lies inside ±0.10
*and* at least one of the two cells has mean A between 0.2 and 0.8. Otherwise the result is
"uninformative at these sizes".

**Power.** With 160 runs per cell and a per-run standard deviation near 0.45, the standard error
of a contrast is about 0.05. Differences of roughly 0.15 are detectable at 80% power. Expected
effects on DeepSea are several times larger.

### 4.6 Diagnostics: the path-hazard decomposition

The existing substrate stores raw value samples on the full state set at every checkpoint. From
those samples alone, for a checkpoint with M samples and the optimal path `s_0 … s_{N−1}`:

- `h_episode` = fraction of samples whose greedy action is optimal at **every** path state.
  This is the chance that the per-episode rule finds the reward in the next episode.
- `h_step` = product over path states of the fraction of samples that are optimal **at that
  state**. This is the same chance under the per-step rule.
- `h_commit(m)` = the same with samples held for blocks of m steps. Computed for every m, this
  is a dose-response curve that costs no runs; cell A3 checks one point of it.
- `h_mean`, `h_ucb` = whether the greedy policy on the mean, or on mean + β·std, follows the path.

What this buys:

1. **A within-run counterfactual.** At any checkpoint of an A1 run, `h_step` is the hazard the
   per-step rule would have had *with the same estimator state*. Between-cell comparisons
   cannot give this, because the cells' data diverge.
2. **A self-check.** Observed discovery times must be consistent with the hazard sequence of the
   rule that actually ran. A mismatch is a pipeline bug.
3. **An account of ψ.** Knyazhitskiy's law, `P = 1 − (1 − ψ^N)^K`, reads as "at least one of K
   members is optimal at all N path states, each with probability ψ". The per-state fraction
   above is that probability, measured. Pre-registered secondary analysis: fit ψ on our A1 and
   A6 cells and compare it with the geometric mean of the measured per-state fractions before
   discovery.
4. **The Bayesian last-layer question.** If A8 fails with healthy marginal diagnostics but
   `h_episode ≈ 0`, the failure is in the joint structure across states, which is what Janz et
   al. argue analytically and what the epistemic-neural-network line argues for joint
   predictions.

Two Q*-referenced additions: the fraction of samples with `Q_m(s, a*) ≥ Q*(s, a*)` at each path
state (the stochastic-optimism quantity in the RLSVI analysis), and its joint version along the
path. Diagnostics 1–7 stay as secondary.

### 4.7 Tuning

Five method-specific parameters, each with four candidates × three seeds × the three tuning
sizes: randomised-prior scale (shared by A1–A5), UCB β, ε schedule (A5 and A12), last-layer
variance ratio, NoisyNet initial σ. Objective: mean normalised discovery AUC over the nine
runs; ties by the cascade in staged Fix #4. Equal effort for every method; candidates and
results are published as sensitivity curves.

### 4.8 Validation anchors (before any confirmatory run)

- **V1.** bsuite's default `boot_dqn` configuration (K = 20, prior scale 3) on N ∈ {10, 20, 30,
  40, 50}, 10 seeds. Compared with bsuite's published result (numbers to be extracted during the
  build) and with Knyazhitskiy's curve. This checks absolute performance of one reference agent;
  it does not condition on a ranking of studied cells, so rule C0 is respected.
- **V2.** Tabular RLSVI solves every ladder size and its learning time grows polynomially in N.
- **V3.** The hazard self-check of §4.6 passes on pilot data.

---

## 5. Part B — MinAtar (retro miniatures)

Seven cells. The ensemble here uses the shared conv trunk with K = 10 heads.

| Id | Cell | Why it is here |
|---|---|---|
| B1 | Double DQN, ε-greedy | Baseline |
| B2 | Double DQN, εz-greedy (action repeats, zeta-distributed durations, μ = 2) | Commitment without uncertainty |
| B3 | Ensemble, sample per episode | Commitment with uncertainty |
| B4 | Ensemble, sample per step | Uncertainty without commitment |
| B5 | Ensemble, ε-greedy on the mean | Ensembling without directed exploration |
| B6 | Bayesian last layer, sample per episode | Bayesian estimator |
| B7 | NoisyNet | Learned-noise control |

- **Prior on games:** the randomised-prior scale is tuned with 0 among its four candidates, so
  "no prior" is nested in the search and C-PRIOR on games is read off the sensitivity curve.
- **Games:** tuning on Breakout and Asterix; evaluation on Freeway, Seaquest and Space Invaders,
  as before. Freeway is the hard-exploration title; the other two are easy.
- **Budget:** 1M steps, checkpoints at 100k / 500k / 1M; 10 seeds; sticky actions as pinned.
- **Backbone:** fixed to the published MinAtar DQN settings (Young & Tian 2019). Each cell tunes
  one method-specific parameter: 4 candidates × 3 seeds × 2 tuning games at 500k.
- **Runs:** 168 tuning + 210 evaluation, about 294M agent steps. The old plan's 240 + 800 + 120
  came to about 640M.

**Pre-registered game contrasts** (per game, bootstrap CIs, probability of improvement, no test
language): G-COHERENCE = B3 − B4; G-UNCERTAINTY = B3 − B2; G-ENSEMBLE = B3 − B5;
G-BAYES = B6 − B1 and B3 − B1.

**Prediction scorecard.** After Part A is analysed and before any Part B evaluation run, each
contrast gets a written directional prediction per game class (hard, easy). The paper reports
hits and misses. This is where the commitment-versus-uncertainty question is answered.

---

## 6. Part C — Atari 2600 (retro originals)

Five cells: **C1** Double DQN ε-greedy · **C2** εz-greedy · **C3** bootstrapped ensemble, per
episode (Osband 2016 Atari setup: K = 10, shared trunk, mask p = 1, 1/K gradient scaling) ·
**C4** the same ensemble, per step · **C5** Bayesian last layer, per episode.

Six games in two groups:

| Group | Games | Purpose |
|---|---|---|
| Paired with Part B | Freeway, Seaquest, Space Invaders | Does the miniature's verdict hold on the original? |
| Hard exploration, reachable | Frostbite, H.E.R.O., Ms. Pac-Man | Where the literature expects exploration gains early |

- **Budget:** 10M frames per run (20M if the measured cost allows it inside the cap), checkpoints
  at 2M / 5M / 10M; 5 seeds; sticky actions 0.25 as in Taïga et al.; replay 250k transitions.
- **No tuning on Atari.** Backbone from the standard Double-DQN settings; method parameters from
  the source papers or carried over from Part B by a stated rule. Stated as a limitation.
- **Runs:** 150.
- **Gate:** no Part C run before Pong is solved by C1 inside the budget.
- **Same contrasts and scorecard as Part B**, with predictions written after Part B.

Honest limits of this tier:

- Montezuma's Revenge, Pitfall!, Private Eye, Solaris, Venture and Gravitar are out of reach at
  this budget and are not attempted.
- Five seeds on six games is a small-sample transfer check, not a benchmark-grade Atari result.
- The hard/easy grouping follows Bellemare et al. 2016 as used by Taïga et al. Membership of
  Frostbite, H.E.R.O. and Ms. Pac-Man in the dense-reward hard group is from memory and must be
  checked against Table 1 of that paper before freezing.

One outcome worth naming in advance: Azizzadenesheli & Anandkumar report early sample-efficiency
gains for the Bayesian last layer on Atari, while Janz et al. report it failing on a sparse
tree. If C5 helps on Atari while A8 fails on DeepSea, the paper can say that the gain on games
is not deep exploration.

---

## 7. Compute

Local machine: 16 cores, 30 GB RAM, no GPU. Per-step costs below are the project's own
measurements in `compute/benchmarks/RESULTS.md` (4.8 ms per ensemble step on DeepSea, 5.3 ms per
DQN step on MinAtar, both CPU at 4 threads; 1.6 ms on an A10G for MinAtar). Everything else is
an estimate that Gate 0 replaces with a measurement.

| Tier | Nominal load | Local CPU, 4 jobs in parallel | Notes |
|---|---|---|---|
| A — DeepSea (incl. pilot, tuning, anchor) | ≈0.48 billion agent steps | ≈6–7 days as an upper bound; **≈2–4 days** expected with the two rules of §4.4 | Upper bound prices every cell as an ensemble |
| B — MinAtar | ≈0.29 billion agent steps | **≈4–6 days** | ≈130–160 A10G-hours if run unbatched on GPU, so CPU is the default lane |
| C — Atari | 150 runs × 10M frames | **capped at 8 days** (or 100 GPU-hours on a free lane) | Published single-GPU DQN speeds imply 0.45–1.25 GPU-hours per 10M-frame run, i.e. 70–190 GPU-hours uncapped |
| Tabular references | negligible | minutes | |

**Total: roughly 10–18 days of unattended local compute, no paid GPU.**

**Optional accelerator.** Training all seeds of a cell in one process (stacked parameters,
`torch.func.vmap`) removes most per-step framework overhead on these tiny networks. The
project's own benchmark found them too small to saturate the hardware. The expected gain is
roughly half the Part A and B wall-clock, unmeasured; it is not required for the plan to fit.

**Descope ladder** (applied in this order, only by measured projection, before the affected runs
start). Part A's twelve cells, eight sizes and seed count are never cut.

1. Part C frames stay at 10M (no upgrade to 20M).
2. Part C games 6 → 5 (drop Space Invaders).
3. Part C seeds 5 → 4.
4. Part C drops C5 (Bayesian last layer on Atari).
5. Part B tuning candidates 4 → 3.
6. Part B evaluation seeds 10 → 7.
7. Part C is not run and is reported as descoped.

---

## 8. Order of work and gates

1. **Paperwork corrections** (§9.1). No compute.
2. **Build deltas for Part A** (§9.2), then **Gate 0**: measure steps per second for every cell
   type and replace the estimates in §7.
3. **Validation anchors V1–V3** (§4.8). A failed anchor stops everything until explained.
4. **Open pilot**, explicitly labelled exploratory: all twelve cells × the ladder × 3 seeds,
   plus the mini-searches. Outputs: where each cell breaks, pilot variance, a minimum-detectable-
   effect note, the final ladder and seed count by the rules of §4.4.
5. **Freeze Part A** (pre-registration v2), with at least one human methodological read. The
   authors and supervisors of the TU Delft thesis are the closest group to this work.
6. **Part A confirmatory runs** on fresh seed indices, analysis, hazard decomposition.
7. **Write Part B predictions**, freeze them as an addendum, tune, evaluate.
8. **Write Part C predictions**, freeze, Pong gate, evaluate under the cap.
9. Manuscript.

The pilot comes before the freeze on purpose. A frozen rule fed by a measurement that has not
been taken yet is how the size-selection problem of §1 arose.

---

## 9. Changes to the repository

### 9.1 Documents

- `protocol/positioning.md`: replace §3.4 with the located thesis; correct the §A.5 null about
  MinAtar comparisons; add the neighbours in §12; extend the search protocol beyond arXiv and
  OpenAlex to general web search, OpenReview, Semantic Scholar and university repositories;
  rewrite the claim table to match §2.
- Spec v7.0 and plan v5.0 written from this document once adopted.
- `protocol/preregistration.md`: superseded by a v2 draft after the pilot. `prereg-draft` was
  never finalised, so this is a new draft, not an amendment. A short history note discloses that
  the backbone sweep was run and seen, and that it no longer influences any configuration.
- `README.md`, `STATUS.md`, `protocol/advisor_onepager.md`: one question, stated once (§2).

### 9.2 Code

| Where | Change | Needed for |
|---|---|---|
| `src/utils/conventions.py`, `src/deep_sea.py` | Per-cell action mapping; Q* solver indexes `[row, col]` | A |
| `src/networks.py` | Batched independent-member MLP ensemble (DeepSea only) | A |
| `src/bdqn.py` | Use rules `ucb` and `commit_m` | A |
| `src/noisynet.py` | Per-episode noise option | A |
| `src/bll.py` (new) | Bayesian last-layer agent on the Double-DQN trunk | A, B, C |
| `src/tabular_rlsvi.py` (new) | R1 and R2 reference agents | A |
| `src/diagnostics/path_hazard.py` (new) | §4.6 reducers over the existing substrate | A |
| `src/search.py`, `src/config.py` | Retire the backbone search; `estimator` and `use_rule` enums | A |
| `analysis/hierarchy/` | AUC estimand, Holm, equivalence guard | A |
| `src/ddqn.py` | εz-greedy option | B, C |
| `src/atari_env.py` (new), `src/networks.py` | ALE adapter with sticky actions; Nature-CNN trunk | C |
| Trainer | Early-stop and futility rules; optional seed-batched lane | A (B) |

Existing tests that pin the per-row mapping and the shared-trunk DeepSea path will need
updating; the RNG derivation scheme and CSV schema do not change.

---

## 10. Risks

| Risk | What happens |
|---|---|
| Anchor V1 fails | Stop and debug. Nothing downstream is interpretable without it. |
| Every contrast in Part A is 0-versus-1 at every size | Fine for the tests; the hazard decomposition and the ladder then carry the paper. |
| The Bayesian last layer needs more care than one tuned ratio | It is a known-fragile method. If the pilot shows it is broken rather than weak, it is reported as "did not train under the fixed backbone" and C-PROPAGATION is demoted to descriptive before the freeze. |
| Part C shows nothing at 10M frames | Reported as such, with the 2M/5M/10M curves. The claim is then limited to Parts A and B. |
| The thesis appears as a journal paper with a use-rule axis | A search result showed a possible TMLR submission, "A Simple Scaling Model for Bootstrapped DQN", that could not be opened. Re-check at the freeze and at submission; contact the authors. |
| Scope creep | The cut list of §3 is closed. Langevin DQN is the only pre-approved later addition to the ladder, and only after Part A is analysed. |

---

## 11. Assumptions the owner should confirm

1. **Stack:** stay in PyTorch and add an optional seed-batched lane, rather than port Part A to
   JAX. (Knyazhitskiy's JAX code is MIT-licensed and fast, but reusing it would turn the anchor
   into a self-comparison and discard the existing audits.)
2. **Part C lane and cap:** local CPU, capped at 8 days, with the free GPU lanes as an option.
3. **Cuts:** the K axis, QR-DQN, the 800-run tuning tier, MiniGrid and Classic Control.
4. **Bayesian additions:** tabular RLSVI as reference and the Bayesian last layer as the one new
   deep estimator; Langevin DQN deferred.
5. **Title.** A candidate that matches §2: *"Commitment, Optimism, or Posterior Quality? What
   Buys Exploration from DeepSea to Atari."*

---

## 12. References

**Read or checked for this plan (December 2026):**

- Knyazhitskiy, *A Unified Scaling Law for Bootstrapped DQNs*, TU Delft BSc thesis, June 2025.
  <https://repository.tudelft.nl/record/uuid:6fb011b5-c2dc-429f-8ae8-e68ecc7d1680> ·
  code <https://github.com/knyazer/bootstrapped-dqn-scaling>
- Osband, Aslanides, Cassirer, *Randomized Prior Functions for Deep RL*, NeurIPS 2018. arXiv:1806.03335
- Osband et al., *Deep Exploration via Bootstrapped DQN*, NeurIPS 2016. arXiv:1602.04621
- bsuite `boot_dqn` baseline and DeepSea sweep. <https://github.com/google-deepmind/bsuite>
- Dabney, Ostrovski, Barreto, *Temporally-Extended ε-Greedy Exploration*, ICLR 2021. arXiv:2006.01782
- Azizzadenesheli, Anandkumar, *Efficient Exploration through Bayesian Deep Q-Networks*. arXiv:1802.04412
- Janz et al., *Successor Uncertainties*, NeurIPS 2019. arXiv:1810.06530
- Taïga et al., *On Bonus-Based Exploration Methods in the ALE*, ICLR 2020. arXiv:2109.11052
- O'Donoghue, Osband, Ionescu, *Making Sense of RL and Probabilistic Inference*, ICLR 2020. arXiv:2001.00805
- Osband et al., *Approximate Thompson Sampling via Epistemic Neural Networks*, UAI 2023. arXiv:2302.09205
- Dwaracherla et al., *Ensembles for Uncertainty Estimation: Benefits of Prior Functions and Bootstrapping*, TMLR 2023. arXiv:2206.03633
- Lin et al., *The Curse of Diversity in Ensemble-Based Exploration*, ICLR 2024. arXiv:2405.04342
- *Value Bonuses using Ensemble Errors for Exploration*, arXiv:2602.12375 · *DP-DQN*, arXiv:2610.27570 · *EUBRL*, arXiv:2512.15405
- Ishfaq et al., *More Efficient Randomized Exploration via Approximate Sampling*, RLC 2024. arXiv:2406.12241
- Zhang & van Hoof, *Deep Coherent Exploration for Continuous Control*, ICML 2021

**Cited from memory; verify before use:**

- Bellemare et al. 2016, *Unifying Count-Based Exploration and Intrinsic Motivation* (Table 1 game groups)
- Chen et al. 2017, *UCB Exploration via Q-Ensembles* (arXiv:1706.01502)
- Lu & Van Roy 2017, *Ensemble Sampling*
- Osband et al. 2019, *Deep Exploration via Randomized Value Functions* (tabular RLSVI)
- Machado et al. 2018, *Revisiting the Arcade Learning Environment* (sticky actions)
- Young & Tian 2019, *MinAtar* (DQN settings)
- Plappert et al. 2018, *Parameter Space Noise for Exploration*
