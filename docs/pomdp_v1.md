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
- **Rejuvenation after each sight** [default]:
  - The current and the heading bias use the Liu–West kernel with a = 0.98. This keeps the particle mean and spread unchanged while restoring diversity.
  - Position and heading get small fixed jitter.
  - A fixed-size jitter on the current made the filter overconfident and wrong, so it was replaced.
- **Recovering a lost agent** [default]:
  - The filter re-seeds if every particle has the agent already finished while the race goes on (it passed just outside the finish radius), or if a sighted distance is more than 5σ from every particle.
  - The threshold was 3σ at first. Once observations got sharper, that re-seeded healthy beliefs several times per race on ordinary noise outliers, putting the agent hundreds of meters off.
  - When it re-seeds after a sight, the agent goes at the observed distance and lateral offset (with their noise), with its heading set from the sighted bearing. Otherwise it goes on a ring just outside the finish radius.
  - Without this, the filter crashed, or collapsed onto the buoy while the agent swam away.
- **Calibration** with the offset cue (0.3 m/s current, a sight every 4 cycles): position error tracks the reported spread to within about 2σ, and the current error is about 0.05–0.09 m/s against a reported spread of about 0.05. That's somewhat overconfident mid-race, but usable.
- **Diagnostics:** `belief_summary(b, s_true)` gives the errors and the reported spread of the current, position and heading.

## 3. Baselines (`src/policies/baselines.jl`)

- `SightEveryN(N; draft)` [decided]:
  - Sights every N cycles and re-aims by the observed bearing on the next cycle. Turns larger than δmax carry over to later cycles; without this, the swimmer circles the buoy after overshooting.
  - `draft = true` always asks to follow, and skips sighting while the `following` flag is on.
- N is tuned per condition on separate tuning seeds, for drafting never and drafting always [decided]: `experiments/tune_baselines.jl`. The grid is 1–16, widened from 1–8 because after the turn limit was raised the best N sat at 8 in most conditions. The optimum is now around 10–13.
- `CompensatingAimPolicy` (fully observed): aims so the known current is cancelled, never sights, never drafts.
- `CertaintyEquivalentPolicy(N)` (belief-based, no search): sights every N cycles, using the never-draft baseline's tuned N, and steers every cycle to the current-compensating aim averaged over the particle filter's belief. It isolates what the belief is worth for steering.
- `FieldRulePolicy` (fully observed): the field's own rule, used in the demo.

## 4. Planners (`src/policies/planners.jl`, `src/policies/oracle.jl`)

**Final POMCPOW design (default):** steer like a belief-based policy, leak-free, and search only over *when to sight* and *whether to draft*, with reward shaping to remove particle-to-particle noise from the values. Each piece is described below, followed by the experiments that led here.

POMCPOW and the DPW oracle share two pieces, the action generator and the leaf value, so the only difference between them is what they know.
- **Action generator, `turn_mode = :observed`** [default]: each node proposes the four (sight, follow) pairs, ordered by how sensible they are. The turn is fixed per node:
  - **At the root:** the current-compensating aim averaged over all 1000 particles of the real belief, i.e. the certainty-equivalent steering.
  - **Below a sight:** re-aim by that node's *observed* bearing, plus the root belief's current-compensation angle.
  - **Below a cycle without a sight:** counter the drift predicted from the root belief's heading bias (−b̄·τ₀).
  - **Draft choices** use the observed flags.
  - **Never from the node's particles.** A node below a sight holds a handful of particles that include the simulated true state, so a turn computed from them partly knows the truth.
  - **The oracle** (fully observed) uses the compensating aim from the true state.
- **Reward shaping** (`shaped = true`) [default]: inside the planner only, each reward becomes r + Φ(s′) − Φ(s), with Φ = −(remaining-time estimate). Over a return this telescopes to a per-particle constant, so the best action is unchanged.
  - **Why it's needed:** different particles have remaining times that differ by ±100 s, far larger than the few seconds separating actions. With the default exploration constant (c = 10 s), the search committed to whichever action drew a lucky first particle. It put about 290 of 300 visits on one action, so "sight" won about a third of the time essentially at random.
  - Raising c to 100 did not fix this; removing the noise did.
- **Other turn modes, kept for comparison:**
  - `:search`: varied turn proposals around the naive or compensating correction, sighting with probability `sight_prob`.
  - `:ce`: the compensating aim from each node's own particles (leaky).
- **Planner-only observation bins** [default]: POMCPOW simulates sights rounded to about one noise σ (bearing σo, log-distance 0.2, offset 10 m), and weights particles by the probability of the whole bin.
  - Without bins, every simulated sight opens its own branch with 1–2 particles, so the search below a sight plans as if it knew the current exactly.
  - Bins roughly double the effective particles per sight branch. On their own they didn't measurably change finish times.
  - The filter and the real observations stay exact.
- **Leaf value** [decided: rollout + closed form, made belief-aware; rollout lengthened from 20 to 100 cycles]: 100 cycles (about 4–5 minutes) of a sight-every-3 re-aim rollout, then a closed-form estimate for the rest of the race. With 20 cycles, the closed-form tail (which ignores heading error) dominated, so the search couldn't see the long-run cost of swimming off line. What the rollout and the tail know depends on the planner:
  - POMCPOW: the rollout turns only on simulated noisy sights, and the tail is `time_to_go_naive` (a pursuit curve without knowledge of the current, including sight costs).
  - Oracle: the rollout uses the true bearing, and the tail is `time_to_go` (distance ÷ ground speed of the compensating aim).
  - A first version gave POMCPOW the oracle's leaf. Its rollouts then fixed heading errors for free, and POMCPOW stopped sighting (79 → 21 sights per race as the budget grew).
- **Drafting in the leaf value** [default]:
  - **Rollout:** it keeps an existing draft. It asks to follow while following, doesn't sight or turn on the feet, and sights on the cycle after the draft ends. It never starts a draft, because "follow" from solo would grab any swimmer in reach, slower ones included.
  - **Tail:** min(solo estimate, `time_to_go_draft`), since the agent can always leave the draft.
  - **`time_to_go_draft`:** a follower moves at min(leader speed, (1+β)v), where leader speed includes the leader's own sight pauses, and doesn't sight.
    - If it can hold the leader, it finishes with the leader. That's the leader's pursuit time (the leader doesn't compensate for the current, so the follower inherits its curved line) plus the gap.
    - Otherwise the draft breaks after (g_max − gap) / (gap opening rate). The rest is swum solo: naive for POMCPOW, compensating for the oracle.
  - **What it fixed:** without this, both planners drafted 0.05% of the race, because a draft at a leaf was released immediately and the tail ignored drafting.
  - **Smoke check** (4 tuning seeds, slow agent, K = 10, 300 queries):
    - Calm water: POMCPOW now drafts 35% of the race and the oracle 56%.
    - 0.3 m/s current: 3% and 26%. Following a naive leader costs more in a current.
- **Not modelled:** the agent can't seek a draft. It only observes the in-reach flag, not field positions, so it decides only after contact. The oracle sees the field, but the generator doesn't propose steering into draft zones either.
- **How we got here** (A/B on 20 tuning seeds, pace p50, K = 5; seconds gained against the tuned sight-every-N baseline at 0 / 0.15 / 0.3 m/s):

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
- **Planning time** with 100-cycle rollouts: about 0.14 s per decision at 300 queries.
- **Budget** [decided: 300 queries, after measuring]: `experiments/measure_budget.jl`. With the first leaf value, finish times flattened above 300 queries: about 1348 s at 100, 1330 at 300, 1335 at 1000 and 1333 at 3000, versus 1342 for the baseline. The cost was 0.01 / 0.03 / 0.08 / 0.22 s per decision. `results/budget.csv` predates the range cue, the new leaf value and δmax = 90°, so rerun it before quoting it.
- **Fallback if too slow** [decided]: a coarser decision cycle, i.e. raise τ₀.

## 5. Model change made during this phase

- **δmax raised from 30° to 90° per cycle** [default, changed]. At 3.25 m per cycle, a 30° limit gives a turning radius of about 6.3 m, larger than the 3 m finish radius, so swimmers arriving beside the buoy could orbit it indefinitely. 90° gives about 2.3 m.

## 6. Evaluation (`src/evaluation.jl`, `experiments/`)

- **Grid** [decided]: current {0, 0.15, 0.3} m/s × agent pace at the field's {25th, 50th, 75th} percentile × K ∈ {0, 5, 10}, giving 27 conditions.
- **Seeds** [decided]: 20 per condition, paired across policies. Each seed fixes the initial race state and the simulation random stream. Tuning uses seeds 1001–1020.
- **Policies:** the two tuned baselines, the certainty-equivalent policy (on the never-draft baseline's sight schedule), POMCPOW, the oracle at the same budget, and the compensating heuristic.
- **Metrics:** finish time (= −total reward, including any time-cap penalty), finished or not, distance swum, number of sights, time drafting, largest offline distance, and planning time per decision.
- **Outputs:** `results/comparison.csv`. Plots come from `analysis/plot_results.jl` and `analysis/compare_policies.jl`.
- **Resumable runs:** each finished race is appended to `results/comparison_q<queries>_checkpoint.csv`, and a rerun skips races already there. Races are recorded with `run_trace` (states, actions, rewards only). Recording full POMDPTools histories stored the 1000-particle belief at every step, about 0.6 GB per race, and throttled the threads.

## 7. Results: full comparison (v2)

`experiments/run_comparison.jl 300 20`: 27 conditions × 6 policies × 20 paired seeds, 300 queries/iterations per decision, 3240 races in about 3.9 h on 10 threads. No failures; every race finished. Data: `results/comparison.csv`. Figures: `analysis/plot_results.jl` and `analysis/compare_policies.jl`.

Seconds faster than the better of the two tuned baselines (chosen per condition by mean), paired by seed:

| Current | POMCPOW | Certainty-equivalent | Oracle's lead over POMCPOW |
|---|---|---|---|
| 0 m/s | −1.9 ± 12.0 (one 3215 s race, see §8) | +6.8 ± 4.7 | 34 s |
| 0.15 m/s | +15.9 ± 3.7 | +8.7 ± 4.5 | 24 s |
| 0.3 m/s | +29.3 ± 4.9 | +38.0 ± 3.3 | 30 s |
| All | +14.4 ± 4.5 (74% of races won) | +17.8 ± 2.5 | 29 s |

- **Overall:** POMCPOW beats the best baseline in 22 of 27 conditions. The 5 it loses are all calm or 0.15 m/s, with a field of 5–10 swimmers and a slow or median agent, where drafting matters most.
- **POMCPOW vs the certainty-equivalent policy:** −3.4 ± 4.2 s overall. POMCPOW is ahead with no field (+13.4 s) and for the fast agent (+9.6 s), and behind in fields.
- **Drafting:** POMCPOW drafts 2–11% of the race, against 13–30% for the oracle and the always-draft baseline.
- **Planning time:** about 0.15 s per decision for POMCPOW, about 0.12 s for the oracle.
- **Caveat on the oracle:** the DPW oracle at the same budget is about 20 s slower than the plain `CompensatingAimPolicy`. The value-of-information gap is therefore a loose bound limited by planning quality; the compensating heuristic is the tighter full-information reference.

## 8. Known issues and next steps

**Filter collapse after drafting (to fix next).** The worst POMCPOW race: calm, pace p50, K = 10, seed 6, 3215 s, 4111 m swum.
1. While following, the agent's true heading is the leader's, but each particle follows its own imagined field swimmer (the field isn't observed). After the draft ends, the belief's heading is off by about 33°.
2. A sight then shows a lateral offset about 5σ from most particles. The weights collapse onto a few particles: position spread 0.1 m and heading spread 0.2°, against true errors of 52 m and 18°.
3. POMCPOW, now confident, stops sighting and drifts (heading error up to 166°).
4. The certainty-equivalent policy survives the same collapse because it sights on a fixed schedule.
5. The two next-slowest POMCPOW races (1639 s and 1829 s) also involve long drafts.

Proposed fix, in `belief.jl`:
- Rejuvenate whenever the weights become degenerate (low effective sample size), not only after sights.
- Scale the position and heading jitter with the belief's spread, with floors of about 1 m and 1°.
- Widen heading uncertainty when a draft ends.

Then rerun only the two filter-based policies, POMCPOW and certainty-equivalent. Delete their rows from `results/comparison_q300_checkpoint.csv` and rerun `run_comparison.jl`; the baselines, the oracle and compensating are kept. That takes about 1.5–2 h.

Other items:
- `results/budget.csv` predates the offset cue, 5° bearing noise, 100-cycle rollouts and the final POMCPOW design. Rerun `experiments/measure_budget.jl` before quoting budget results.
- The oracle could be strengthened (larger budget, or the compensating heuristic as its rollout) so the value-of-information bound is tighter.
