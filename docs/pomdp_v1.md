# POMDP, planners and evaluation — v1

Builds on the simulator in `simulator_v1.md`. Decisions are tagged **[decided]** (chosen by the team) or **[default]** (filled in to make things work; open for discussion).

## 1. Observation model (`src/observation.jl`)

After every cycle the agent receives a `SwimObs`:

| Field | Meaning | Noise |
|---|---|---|
| `sighted` | whether it sighted this cycle (equals the action) | none |
| `bearing` | buoy bearing relative to its own heading, measured at the end of the cycle; `0.0` when not sighted | N(0, σo²), σo = 5° [decided; was 10°] |
| `range` | rough distance to the buoy, from its apparent size; `0.0` when not sighted | log-normal, σ = 0.20 (≈20% relative) [decided] |
| `offset` | lateral offset from the start–buoy line (the agent's y), from lining the buoy up with a landmark behind it; `0.0` when not sighted | N(0, 10 m²) [decided, added later] |
| `following` | whether it is on someone's feet | wrong with prob. 0.10 [decided] |
| `in_reach` | whether it is following, or a leader is in reach to follow | wrong with prob. 0.10 [decided] |

- Nothing else about the field is observed [decided]. The agent's own heading is hidden [decided].
- Observations without a sight have `bearing = range = offset = 0.0`, so identical ones compare equal and POMCPOW reuses tree branches.
- `SwimPOMDP` shares the transition with `SwimMDP`. `initialstate` is the true race-start distribution.

**Finding: without the offset cue, the current is only weakly observable.** A bearing-only sight reveals the cross-current only through how the bearing drifts as the agent approaches. Far from the buoy that drift is tiny: about 0.1° between sights for 0.3 m/s at 1500 m, against 10° noise. With bearing and distance only, the filter's current error fell just from 0.30 to about 0.18 m/s over a race. POMCPOW then compensated for a poorly known current, wobbled, and lost 10–30 s to the re-aim baseline in currents.

The team therefore added the offset cue and lowered σo to 5°. With them, the current error falls to about 0.12 m/s within 70 s and to about 0.05 m/s later in the race.

## 2. Belief (`src/belief.jl`)

- **Particles** [decided]: 1000 full race states, using the ParticleFilters.jl bootstrap filter with the true transition and the `SwimObsDist` likelihood.
- **Initial belief** [decided]:
  - known: start position and pace
  - drawn from the priors: initial heading ("aimed at the buoy" plus aim error), heading bias, the current, and everything about the field
- **Safeguards against collapse** [default; settings in `Rejuvenation`]:
  - **Prior weights restored.** ParticleFilters' reweighter returns raw likelihoods and drops the previous weights when a step doesn't resample. The filter multiplies them back in.
  - **Liu–West rejuvenation after each sight.** The current uses the Liu–West kernel with a = 0.98, which keeps the particle mean and spread unchanged while restoring diversity. Position and heading get small jitter. (A fixed-size jitter on the current had made the filter overconfident and wrong. The heading drift is handled exactly; see below.)
  - **Likelihood tempering.** If an observation would leave fewer than 10% effective particles, its likelihood is raised to the largest power α < 1 that keeps 10%. A surprising observation then moves the belief part of the way instead of collapsing it onto a few, possibly wrong, particles.
  - **After a collapse** (tempering was needed): position and heading jitter scaled to the belief's spread, at least 1 m and 1°.
  - **When a particle's draft ends**, it gets 5° of extra heading jitter and 1 m of position jitter. While it was following, its heading tracked an imagined leader, since the field isn't observed.
- **Draft releases the filter can't explain** [default; `release_hazard` ε = 0.003 per cycle]:
  - Each particle carries its own imagined field, which the agent hardly observes. The real draft can end when no particle's does: the leader starts drafting someone else, or the gap opens while the agent sights behind a fast leader.
  - A plain bootstrap filter then stays locked on the feet. The noisy "following" flag can't shift weight between particles that all disagree with it, and sights can't move particles pinned to their leaders. In the v3 comparison this "phantom draft" lasted up to 254 cycles and caused four of the five failed races (§8).
  - Fix: the release is a switching variable. Each particle's draft ends with its posterior probability given the flag, ε·p(flag | released) against (1 − ε)·p(flag | following). A released particle reruns its step with follow = false, and its leader moves just out of reach (`leader_out_of_reach`), so it can't latch straight back on.
  - ε is the measured rate at which the simulator ends drafts the agent wants to keep, about one per 350 cycles. After a real release, most of the belief is off the feet within two cycles; a single false "not following" flag moves well under 1% of it.
- **Heading drift by sufficient statistics** [default; as in Storvik's filter]:
  - The agent's heading drift is a static unknown. Resampling for unrelated reasons (a draft flag, a sight) kept copying a few particles' values until its spread collapsed. In one v3 race the belief settled on 0.03 ± 0.01°/s when the truth was −0.35°/s, after a 400 s draft in which the drift couldn't be observed at all.
  - Each particle now carries two numbers: H, its solo swimming time, and D, the heading change its turns don't explain. It redraws the drift every step from the exact Gaussian posterior given (H, D) (`SwimBelief`, `drift_posterior`).
  - The spread shrinks only as fast as the data allow (about 0.08°/s after 100 s of solo swimming, 0.03°/s after 1000 s), stays put while drafting, and comes back after any resampling bottleneck.
- **Recovering a lost agent** [default]:
  - The filter re-seeds if every particle has the agent already finished while the race goes on (it passed just outside the finish radius), or if a sighted distance is more than 5σ from every particle.
  - The threshold was 3σ at first. Once observations got sharper, that re-seeded healthy beliefs several times per race on ordinary noise outliers, putting the agent hundreds of meters off.
  - When it re-seeds after a sight, the agent goes at the observed distance and lateral offset (with their noise), with its heading set from the sighted bearing. Otherwise it goes on a ring just outside the finish radius.
  - Without this, the filter crashed, or collapsed onto the buoy while the agent swam away.
- **Calibration** with the offset cue and these safeguards (0.3 m/s current, a sight every 4 cycles): errors stay within the reported spread, slightly conservatively. The current error is about 0.03–0.08 m/s against a reported spread of 0.06–0.15, and position error is within about 1σ. Without tempering and the restored prior weights, the filter was about 2× overconfident on the current. An update takes about 11 ms. (Measured before the release and drift refinements above. The along-course current can still become confidently wrong; see §9.)
- **Diagnostics:** `belief_summary(b, s_true)` gives the errors and the reported spread of the current, position and heading.

## 3. Baselines (`src/policies/baselines.jl`)

- `SightEveryN(N; draft)` [decided]:
  - Sights every N cycles and re-aims by the observed bearing on the next cycle. Turns larger than δmax carry over to later cycles; without this, the swimmer circles the buoy after overshooting.
  - `draft = true` always asks to follow, and skips sighting while the `following` flag is on.
- N is tuned per condition on separate tuning seeds, for drafting never and drafting always [decided]: `experiments/tune_baselines.jl`. The grid is 1–24. It was first 1–8, but after the turn limit was raised the best N sat at 8 in most conditions. The tuned N is now 11–24 (median 16); 2 of the 54 tuned baselines sit at the grid's top, 24.
- `CompensatingAimPolicy` (fully observed): aims so the known current is cancelled, never sights, never drafts.
- `CertaintyEquivalentPolicy(N)` (belief-based, no search): sights every N cycles, using the never-draft baseline's tuned N, and steers every cycle to the current-compensating aim averaged over the particle filter's belief. It isolates what the belief is worth for steering.

## 4. Planners (`src/policies/planners.jl`, `src/policies/oracle.jl`)

**Defaults vs ablations:** `POMCPOWSpec`'s fields are grouped into the final design and the ablations kept to reproduce the table below. `sight_prob`, `follow_prob` and `first_aim` affect only `turn_mode = :search`, and the planner warns if they're set otherwise.

**Final POMCPOW design (default):** steer like a belief-based policy, leak-free, and search only over *when to sight* and *whether to draft*. Leaves are valued by a base policy whose sight schedule is derived from the noise model, and reward shaping removes particle-to-particle noise from the values. Each piece is described below, followed by the experiments that led here; §8 has the fixes made after the v2 and v3 comparisons.

POMCPOW and the DPW oracle share the action generator. Their leaf values follow the same rule: roll out a base policy that steers the way the planner itself steers, keeps an existing draft and never starts one. They differ in what that policy knows, and in how the leaf is computed (see "Oracle's leaf").
- **Root estimates** (`RootEstimates`, `set_estimates!`) [default]: before each search, `SwimPlanner` sets these from the real 1000-particle belief:
  - the current-compensation angle Δ, i.e. the compensating minus the naive heading correction;
  - the expected heading drift b̄ and its spread σb;
  - the expected current ĉ and its spread σc;
  - the sight schedule these imply (below).

  The generator, the leaf rollouts and the shaping potential use only these, never a node's own particles.
- **Action generator, `turn_mode = :observed`** [default]: each node proposes the four (sight, follow) pairs, ordered by how sensible they are. The turn is fixed per node:
  - **At the root:** the current-compensating aim averaged over all 1000 particles of the real belief, i.e. the certainty-equivalent steering.
  - **Below a sight:** re-aim by that node's *observed* bearing, plus the root belief's current-compensation angle.
  - **Below a cycle without a sight:** counter the drift predicted from the root belief's heading bias (−b̄·τ₀).
  - **Draft choices** use the observed flags. A "follow" action the agent believes is on the feet has turn 0: the leader sets the heading anyway, and if the belief is wrong and the draft has ended, holding course is the safe choice.
  - **Never from the node's particles.** A node below a sight holds a handful of particles that include the simulated true state, so a turn computed from them partly knows the truth.
  - **The oracle** (fully observed) uses the compensating aim from the true state.
- **Reward shaping** (`shaped = true`) [default]: inside the planner only, each reward becomes r + Φ(s′) − Φ(s), with Φ = −`remaining_time_estimate`, the base policy's closed-form remaining time (below). Over a return this telescopes to a per-particle constant, so the best action is unchanged.
  - Where the search stops at its depth limit, Φ is also the value it assumes for the rest of the race, so it must describe the same base policy as the leaf.
  - **Why it's needed:** different particles have remaining times that differ by ±100 s, far larger than the few seconds separating actions. With the default exploration constant (c = 10 s), the search committed to whichever action drew a lucky first particle. It put about 290 of 300 visits on one action, so "sight" won about a third of the time essentially at random.
  - Raising c to 100 did not fix this; removing the noise did.
- **Other turn modes, kept for comparison:**
  - `:search`: varied turn proposals around the naive or compensating correction, sighting with probability `sight_prob`.
  - `:ce`: the compensating aim from each node's own particles (leaky).
- **Planner-only observation bins** [default]: POMCPOW simulates sights rounded to about one noise σ (bearing σo, log-distance 0.2, offset 10 m), and weights particles by the probability of the whole bin.
  - Without bins, every simulated sight opens its own branch with 1–2 particles, so the search below a sight plans as if it knew the current exactly.
  - Bins roughly double the effective particles per sight branch. On their own they didn't measurably change finish times.
  - The filter and the real observations stay exact.
- **Base policy's sight schedule** [default; derived from the noise model, nothing tuned] (`sight_plan`, `next_sight`, `leg_loss` in `src/pomdp.jl`):
  - **The loss model.** After a re-aim, the heading error grows from the aim error (σo), the heading noise (σψ√t) and the drift left uncancelled (σb·t). The lateral offset is that error integrated over the swim, plus position noise and the current left uncompensated (σc·t). A sight costs τκ = 1 s. Not sighting costs time twice: swimming off line loses speed (θ²/2), and the offset y makes the way in from the next re-aim longer (about y²/2d at distance d).
  - **Far from the buoy**, it sights every `n_far` cycles, the interval that loses the least time per second. That is 27 cycles (about 88 m) at the prior spreads and 43 cycles (about 140 m) once the drift and the current are learned.
  - **Closer in**, it uses the interval that loses least given the distance left, short enough not to pass the start of the last leg even if the sighted range was 1.96σ long.
  - **The last leg** is a straight swim of at most `t_leg`, about 9–11 s (12–14 m): the longest that still ends inside the 3 m finish radius with 95% probability. The swimmer looks again only once it should have arrived even if the range was 1.96σ short.
  - **Why:** with a fixed 15-cycle interval, the rollout swam about 50 m between sights, often missed the finish radius and circled the buoy. The planner then sighted every 2 cycles to keep its leaves away from that.
- **Leaf value** [default] (`leaf_value_observed`): a rollout of the base policy, stopped at its first re-aim, then the same policy's closed-form remaining time (`remaining_time_estimate`).
  - **The rollout** acts only on simulated noisy sights and the root estimates. After a sight it re-aims at the observed bearing plus Δ; between sights it turns −b̄·τ₀ to cancel the expected drift; it sights on the schedule above.
  - **Where it stops.** The tail describes a swimmer that has just re-aimed. The heading error a leaf's state carries lasts only until the next re-aim, so:
    - a leaf whose observation was a sight stops after one cycle, which re-aims with it;
    - otherwise the rollout enters the schedule at a random cycle and stops after the re-aim that follows its first sight;
    - on a leader's feet, it stays there, sights as soon as the draft ends, and stops after that re-aim.

    The cap of 100 cycles binds only on the feet; solo legs are at most `n_far` cycles.
  - **Why stopping there is sound.** Stopping at a time the rollout itself decides adds no bias as long as the tail is the same policy's expected remaining time, and stopping as early as that allows keeps the variance low. A full 100-cycle rollout made the leaves too noisy for 300 queries to tell whether a 1 s sight pays. With no rollout at all, no sight ever seemed to.
  - **The tail** (`solo_tail`) is the swim itself (compensating for ĉ, and pushed into a pursuit curve by the rest of the current, c − ĉ) plus what the schedule costs (`schedule_loss`). It uses the same loss model the schedule minimizes.
  - **Checked against simulated base-policy races** (3000 races per case, from a fresh sight 1450, 1000, 500, 200 and 60 m from the buoy, at 0, 0.15 and 0.3 m/s; the true drift and current scattered about the estimates with the spreads the tail assumes):
    - With learned spreads (σb 0.03°/s, σc 0.03 m/s), the tail is 0–3 s short of the simulated mean everywhere. Far out, its error changes by about ±0.2% of the time left (0.3% in one case), and by −0.5% between 200 and 60 m.
    - The previous tail, without the schedule's losses, was about 25 s short.
    - With prior spreads (σc ≈ 0.10 m/s), it is 6–8 s pessimistic (−0.6 to −0.8% of the time left), from the current uncertainty. Early in a race this tilts each sight decision against sighting by roughly 0.3 s.
- **Drafting in the leaf value** [default]:
  - **Rollout:** the base policy keeps an existing draft. It asks to follow, doesn't sight or turn on the feet, and sights on the cycle after the draft ends. It never starts a draft, because "follow" from solo would grab any swimmer in reach, slower ones included. (Without drafting in the leaf, both planners drafted 0.05% of the race, because a draft at a leaf was released immediately and the tail ignored drafting.)
  - **Tail on the feet:** `time_to_go_draft`. A follower moves at min(leader speed, (1+β)v), where leader speed includes the leader's own sight pauses, and doesn't sight.
    - If it can hold the leader, it finishes with the leader: the leader's pursuit time (the leader doesn't compensate for the current, so the follower inherits its curved line) plus the gap.
    - Otherwise the draft breaks after (g_max − gap) / (gap opening rate), and the rest is one sight plus the solo tail.
    - There is no min with the solo estimate: on the feet, the base policy stays there.
  - **Why the rollout continues on the feet.** The closed form ignores the ways a draft ends early, chiefly the leader starting to draft someone else (about a third of draft ends). Early in a race it is 35–80 s pessimistic, and mid-race +2.5 / −7.7 s.
- **Oracle's leaf** (`leaf_value_informed`): 100 cycles steering by the true compensating aim, with no sights (how the oracle itself steers), then min(`time_to_go`, informed `time_to_go_draft`). Both planners' leaves match their own steering. The oracle's leaf keeps a fixed length because the oracle never sights, so there is no re-aim to stop at. Its drafting tail still takes the min with swimming solo, which POMCPOW's no longer does (§9). §8 explains why the oracle's leaf no longer sights.
- **Not modelled:** the agent can't seek a draft. It only observes the in-reach flag, not field positions, so it decides only after contact. The oracle sees the field, but the generator doesn't propose steering into draft zones either.
- **How we got here** (A/B on 20 tuning seeds, pace p50, K = 5; seconds gained against the tuned sight-every-N baseline at 0 / 0.15 / 0.3 m/s). These were measured with the leaf value of the time: a 100-cycle rollout that sighted every 3 cycles, with a naive closed-form tail. The bold row was the default then; §8 has the later changes.

  | Variant | 0 m/s | 0.15 m/s | 0.3 m/s | Sights per race |
  |---|---|---|---|---|
  | `:search`, `sight_prob` 0.3 (old default) | −5.8 | −20.9 | −15.6 | 26–46 |
  | `:search`, `sight_prob` 0.15, rollout sights every 10 | −6.7 | +0.3 | +10.1 | 19–28 |
  | `:ce` (leaky turns) | −26.0 | −95.7 | −98.2 | 67–169 |
  | `:observed`, no shaping | −26.9 | −101.1 | −92.5 | 69–164 |
  | `:observed`, c = 100 | −52.6 | −107.7 | −88.4 | 95–160 |
  | **`:observed` + shaping (default)** | **+6.5** | **+10.3** | **+36.4** | 29–33 |
  | Certainty-equivalent policy (no search) | +12.1 | +3.9 | +29.2 | 23–35 |

  Also tried, on 10 seeds with the old turn search:
  - Fewer observation branches: twice as many sights, about 100 s worse.
  - Choosing the final action by visit count: no gain.
  - Naive first aim: worse in a current.
  - Shaping with the turn search: under-sighted, no gain.
- **Diagnosis trail:**
  1. Sighting branches were thin (confirmed: 1–2 particles below a sight), but pooling them didn't help.
  2. With the turn search, POMCPOW's loss in a current came from a path about 30 m longer than the baseline's (wobble), mostly before the last 100 m.
  3. The certainty-equivalent policy beat the baseline, which showed the information was usable and the search was the bottleneck.
  4. Inspecting the root showed the search committing to one action on noisy first samples. Shaping fixed that.
- **Discount:** the model uses γ = 1. POMCPOW plans with γ = 1 − 1e-9, because its depth limit is undefined at γ = 1.
- **Planning time** at 300 queries: 0.056 s per decision on average for POMCPOW (at most 0.11 s) and 0.09 s for the oracle (at most 0.22 s). It was 0.14 s with 100-cycle rollouts.
- **Budget** [decided: 300 queries, after measuring]: `experiments/measure_budget.jl`. With the first leaf value, finish times flattened above 300 queries: about 1348 s at 100, 1330 at 300, 1335 at 1000 and 1333 at 3000, versus 1342 for the baseline. The cost was 0.01 / 0.03 / 0.08 / 0.22 s per decision. `results/budget.csv` predates the range cue, δmax = 90° and the current leaf value, so 300 may no longer be where returns flatten. Rerun it before quoting it (§9).
- **Fallback if too slow** [decided]: a coarser decision cycle, i.e. raise τ₀.

## 5. Model change made during this phase

- **δmax raised from 30° to 90° per cycle** [default, changed]. At 3.25 m per cycle, a 30° limit gives a turning radius of about 6.3 m, larger than the 3 m finish radius, so swimmers arriving beside the buoy could orbit it indefinitely. 90° gives about 2.3 m.

## 6. Evaluation (`src/evaluation.jl`, `experiments/`)

- **Grid** [decided]: current {0, 0.15, 0.3} m/s × agent pace at the field's {25th, 50th, 75th} percentile × K ∈ {0, 5, 10}, giving 27 conditions.
- **Seeds** [decided]: 20 per condition, paired across policies. Each seed fixes the initial race state and the simulation random stream. Tuning uses seeds 1001–1020.
- **Policies:** the two tuned baselines, the certainty-equivalent policy (on the never-draft baseline's sight schedule), POMCPOW, the oracle at the same budget, and the compensating heuristic.
- **Metrics:** finish time (= −total reward, including any time-cap penalty), finished or not, distance swum, number of sights, time drafting, largest offline distance, and planning time per decision.
- **Outputs:** `results/comparison.csv`. Figures come from `analysis/plot_results.jl` and `analysis/compare_policies.jl`, and are written to `docs/figures/`.
- **Partial reruns:** `run_comparison.jl … redo=family,...` drops those policy families from the checkpoint (backing it up) so only they rerun.
- **Resumable runs:** each finished race is appended to `results/comparison_q<queries>_checkpoint.csv`, and a rerun skips races already there. Races are recorded with `run_trace` (states, actions, rewards only). Recording full POMDPTools histories stored the 1000-particle belief at every step, about 0.6 GB per race, and throttled the threads.

## 7. Results: full comparison (v4)

`experiments/run_comparison.jl 300 20`: 27 conditions × 6 policies × 20 paired seeds, at 300 queries/iterations per decision, 3240 races in all.
- The baselines and the compensating heuristic are unchanged since v2.
- POMCPOW, the certainty-equivalent policy and the oracle were rerun on 2026-12-03 with the fixes in §8: 1620 races, 2.0 h on 10 threads.
- Every race finished.
- Data: `results/comparison.csv`.
- Figures, in `docs/figures/` as PDF and PNG:
  - from `analysis/plot_results.jl`: [`finish_times`](figures/finish_times.png), [`gaps`](figures/gaps.png) and [`behavior`](figures/behavior.png);
  - from `analysis/compare_policies.jl`: [`policy_paths`](figures/policy_paths.png) and [`policy_seeds`](figures/policy_seeds.png);
  - from `analysis/demo.jl`: [`demo.gif`](figures/demo.gif).

Seconds faster than the better of the two tuned baselines (chosen per condition by mean), paired by seed, mean ± s.e.:

| Current | POMCPOW | Certainty-equivalent | POMCPOW vs certainty-equivalent | Oracle's lead over POMCPOW |
|---|---|---|---|---|
| 0 m/s | +18.6 ± 4.4 (74% of races won) | +6.7 ± 4.9 | +11.9 ± 2.1 | 35.2 ± 1.0 |
| 0.15 m/s | +29.9 ± 3.2 (88%) | +7.4 ± 4.3 | +22.5 ± 3.5 | 36.8 ± 0.9 |
| 0.3 m/s | +53.4 ± 3.1 (96%) | +39.6 ± 3.3 | +13.8 ± 2.2 | 44.4 ± 1.5 |
| All | **+34.0 ± 2.2** (86%) | +17.9 ± 2.5 | +16.1 ± 1.5 | 38.8 ± 0.7 |

- **Per condition:** POMCPOW's mean beats the better baseline in all 27 conditions.
  - Tested one condition at a time (paired t-test over the 20 seeds), the gain is significant at p < 0.05 in 19 of 27, and in 14 after a Bonferroni correction.
  - Of the 8 that aren't significant, 7 are in calm water and 7 have a field. That is where the gain is smallest and the races noisiest; for example, calm, p75, K = 10 gives +58 ± 31 s.
  - By field size, the gain is +30.9 ± 2.5 s (K = 0), +31.4 ± 3.8 (K = 5) and +39.6 ± 4.7 (K = 10). By pace it is +29.4 ± 3.7 (p25), +33.8 ± 3.0 (p50) and +38.7 ± 4.4 (p75).
- **POMCPOW vs the certainty-equivalent policy:** POMCPOW is faster in 75% of races. It is significantly faster (p < 0.05) in 16 of 27 conditions, and the certainty-equivalent policy is significantly faster in none. The two steer the same way at the root and POMCPOW rarely drafts, so this is mostly the value of choosing when to sight.
- **Failures:**
  - No POMCPOW race is more than 300 s slower than the compensating heuristic, and 3 are more than 100 s slower. All 3 are at 0.3 m/s. Without them, the pooled gain is 34.4 ± 2.2 s.
  - The certainty-equivalent policy has one race 433 s over (0.15 m/s, p25, K = 0, seed 6).
  - All four share one filter failure (§9).
- **Sighting:** POMCPOW sights 19.7 times per race, about once a minute. The baselines and the certainty-equivalent policy sight 29–30 times, about 1.4 times a minute.
- **Drafting:** in races with a field, POMCPOW drafts 0.7% of the race, the oracle 3.7% and the always-draft baseline 32%. Why the planners draft so little is open (§9).
- **The oracle** is never meaningfully slower than the compensating heuristic: −0.9 ± 0.3 s on average, slower in 1% of races, and by at most 6 s. Its search adds almost nothing over the closed-form full-information policy. The value of information (38.8 s) is therefore essentially compensating − POMCPOW (37.9 s).
- **Planning time:** 0.056 s per decision for POMCPOW, 0.09 s for the oracle and 0.004 s for the certainty-equivalent policy.

**Earlier runs** (same grid, seeds and baselines; seconds faster than the better baseline):

| Run | POMCPOW | Conditions won | Races won | Certainty-equivalent | POMCPOW vs certainty-equivalent | Oracle − compensating | POMCPOW races > comp. + 300 s |
|---|---|---|---|---|---|---|---|
| v2 (2026-12-01) | +14.4 ± 4.5 | 22 / 27 | 74% | +17.8 ± 2.5 | −3.4 ± 4.2 | +28.3 | 4 |
| v3 (2026-12-02) | +18.2 ± 2.9 | 23 / 27 | 77% | +16.8 ± 2.4 | +1.4 ± 3.1 | +6.6 | 5 |
| **v4 (2026-12-03)** | **+34.0 ± 2.2** | **27 / 27** | **86%** | +17.9 ± 2.5 | **+16.1 ± 1.5** | **−0.9** | **0** |

POMCPOW sighted 32.6 / 30.6 / 19.7 times per race, and planned in 0.16 / 0.14 / 0.056 s per decision. The v3 → v4 change comes from all of the post-v3 fixes in §8 together; they weren't measured separately.

## 8. Fixes since the v2 comparison

### v2 → v3

**Filter collapse after drafting.** The worst POMCPOW race: calm, pace p50, K = 10, seed 6, 3215 s, 4111 m swum.
1. While following, the agent's true heading is the leader's, but each particle follows its own imagined field swimmer (the field isn't observed). After the draft ends, the belief's heading is off by about 33°.
2. A sight then shows a lateral offset about 5σ from most particles. The weights collapse onto a few particles: position spread 0.1 m and heading spread 0.2°, against true errors of 52 m and 18°.
3. POMCPOW, now confident, stops sighting and drifts (heading error up to 166°).
4. The certainty-equivalent policy survives the same collapse because it sights on a fixed schedule.
5. The two next-slowest POMCPOW races (1639 s and 1829 s) also involve long drafts.

**The fix** is the safeguards in §2: tempering, restored prior weights, spread-scaled jitter after a collapse, and heading jitter when a draft ends. Replayed with the new filter, seed 6 finishes in 1186.6 s, and its belief stays calibrated throughout.

**The oracle's search.** `oracle_planner` used the old random-turn search, while POMCPOW used the sight/draft search, and it lost to the compensating heuristic (by 28 s on average in v2). It now uses `turn_mode = :observed`: it steers by the compensating aim from the true state and searches only follow or don't. It never sights, since a sight can't help when the state is known; when sights were proposed, value noise picked them 15–29 times per race. Spot check (5 tuning seeds): equal to the compensating heuristic at 0.3 m/s, where drafting a naive leader doesn't pay, and +8.8 ± 8.8 s ahead in calm water with a field, drafting 20% of the race.

### v3 → v4

**Five failed races.** In v3, five POMCPOW races finished more than 300 s behind the compensating heuristic (1458–2119 s). Traced, two filter failures accounted for them:
- **Phantom drafts (four races).** The real draft had ended, but the whole belief stayed on the feet for 12–254 cycles. Meanwhile POMCPOW applied turns meant for a swimmer following a leader, up to 2468° in total. Fix: draft releases as a switching variable (§2).
- **Drift collapse (all five).** The belief's spread about the heading drift had fallen to zero while the drift was off by 0.17–0.48°/s. In the fifth race (calm, p75, K = 10, seed 6), which had no phantom draft, this alone was the cause. Fix: the drift by sufficient statistics (§2).

In v4 these five races finish in 1120–1386 s.

**The oracle drafted when it shouldn't.**
- In v3 the oracle was 6.6 s slower than the compensating heuristic on average, and 14.7 s slower with K = 10.
- Its leaf rollout then sighted every 3 cycles and aimed straight at the buoy. That is much clumsier solo swimming than the oracle's own, which steers by the true compensating aim. So "leave the draft" looked 30–45 s worse per rollout than it was.
- Fix: the oracle's leaf now steers the way the oracle does, with no sights (§4).
- In v4 the oracle is level with the compensating heuristic or ahead, and it drafts 30 s per race instead of 143 s.

**POMCPOW's leaf: a base policy derived from the noise model.**
- In v3, POMCPOW's leaf rolled out 100 cycles of a policy that sighted every 3 cycles, then used a closed-form tail. Sighting every 3 cycles is far more often than the planner itself sights, and the tail left out what sighting costs.
- The fix (§4) has three parts:
  - the base policy steers like the planner;
  - it sights on the schedule the noise model implies (`sight_plan`, `next_sight`);
  - its rollout stops at its first re-aim, with a closed-form tail for the same policy, including the schedule's losses.
- Before the full rerun, four smoke gates were set in advance, and all passed:

| Gate | Limit | Result |
|---|---|---|
| The 5 failed v3 races | within +100 s of compensating | worst +50 s |
| 4 K = 0 races vs v3 | at most +5 s | −5.2 ± 3.4 s |
| Drafting check (calm, p25, K = 10, seeds 1–10) | mean at most 1257 s | 1253 s (v3: 1269) |
| 12 ordinary field races vs v3 | at most +10 s | +7.6 ± 9.7 s |

## 9. Open issues and next steps

**The filter can be confidently wrong about the current along the course.**
- The current's direction is drawn within ±45° of cross-course (`simulator_v1.md` §9), so at 0.3 m/s up to about 0.2 m/s of it runs along the course. Only the range cue (±20%) observes that component, and only weakly.
- All four races in §7 that finish more than 100 s behind the compensating heuristic show the same failure:

| Race (current, pace, K, seed) | Policy | Behind compensating | Believed vs true along-course current (m/s) |
|---|---|---|---|
| 0.3, p25, 0, 4 | POMCPOW | +170 s | 0.09 vs 0.19 |
| 0.3, p50, 10, 17 | POMCPOW | +139 s | 0.10 vs 0.20 |
| 0.3, p75, 10, 11 | POMCPOW | +120 s | 0.00 vs 0.07 |
| 0.15, p25, 0, 6 | certainty-equivalent | +433 s | +0.06 vs −0.06 |

- In each, the belief's spread about the current falls to 0.001–0.016 m/s while it is 0.07–0.12 m/s off. Its position estimate then drifts 110–170 m along the course, and the swimmer overshoots the buoy by 37–50 m or circles it.
- These races don't change the comparison: without them the means move by under 1 s (§7). They do show that the filter's current spread isn't calibrated along the course.
- Next: a filter-only check. Run the filter along compensating-policy races, and compare its along-course current error with its reported spread across seeds. Then choose a fix.

**Why do the planners draft so little?**
- POMCPOW now drafts 5 s per race and the oracle 30 s (v3: 61 s and 143 s), while the always-draft baseline drafts 135–550 s per race in fields (32% of the race on average).
- Either drafting is worth little in this model, or the leaves undervalue it:
  - On the feet, POMCPOW's leaf rolls out at most 100 cycles (about 250 s). After that it falls back on the drafting closed form, which is 35–80 s pessimistic early in a race (§4).
  - The oracle's leaf also ends in that closed form after 100 cycles, but takes the min with swimming solo.
- Next: in the calm, p25, K = 10 races, measure how often on-feet leaves hit the cap while still drafting, and which way the closed form is off there. Until then, "drafting doesn't pay" is not a finding.

**Approximations left in POMCPOW's tail** (§4):
- 6–8 s pessimistic over a race while the current is still uncertain;
- −0.5% of the time left within 200 m of the buoy;
- the drafting closed form.

**Budget.** `results/budget.csv` is stale, and the 300-query budget was chosen with the first leaf value. Rerun the budget measurement before quoting budget results (about 1–1.5 h on 10 threads):
```bash
julia --project=. -t 10 experiments/measure_budget.jl
```

**Baseline tuning grid.** 2 of the 54 tuned baselines sit at N = 24, the top of the grid. A wider grid might make them slightly faster.
