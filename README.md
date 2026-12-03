# OpenWaterPOMDP

Open-water swim race strategy (sight, draft, or swim blind?) as a POMDP. AA228/CS238 final project — Erika Hunting, Renee Nguyen, Ryan Wu.

## Setup

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

For development, use a REPL with Revise: `julia --project=.`, then `using Revise, OpenWaterPOMDP`.

Plotting lives in its own environment so the core package stays light:

```bash
julia --project=analysis -e 'using Pkg; Pkg.instantiate()'
julia --project=analysis analysis/demo.jl [seed] [output.gif]   # race animation → results/demo.gif
```

## Experiments

Run with threads (`-t auto`); everything writes to `results/`.

```bash
julia --project=. -t auto experiments/tune_baselines.jl          # best sight interval N per condition (~15 s)
julia --project=. -t auto experiments/measure_budget.jl          # POMCPOW / oracle vs search budget
julia --project=. -t auto experiments/run_comparison.jl [queries] [n_seeds] [quick] [redo=family,...]   # resumable; ~2–4 h at 300 on 10 threads
julia --project=analysis analysis/plot_results.jl                # figures from results/comparison.csv
julia --project=analysis -t auto analysis/compare_policies.jl   # all policies on the same races, 4 scenarios
```

Specs: `docs/simulator_v1.md` (dynamics) and `docs/pomdp_v1.md` (observations, belief, planners, evaluation, results).

## Results

Latest comparison (v4, `docs/pomdp_v1.md` §7): 27 conditions (current × agent pace × field size) × 20 paired seeds, at 300 queries per decision.

| | Seconds faster than the better tuned sight-every-N baseline |
|---|---|
| POMCPOW | **+34.0 ± 2.2** (86% of races) |
| Certainty-equivalent (belief-based steering, no search) | +17.9 ± 2.5 |
| Oracle (DPW on the true state) | +72.8 ± 2.1 |

- **POMCPOW** is ahead on average in all 27 conditions, but significantly ahead (p < 0.05, paired over 20 seeds) in only 19. Most of the other 8 are calm water with a field. Its gain grows with the current: +18.6 s in calm water, +29.9 s at 0.15 m/s and +53.4 s at 0.3 m/s.
- **POMCPOW vs certainty-equivalent:** POMCPOW beats it by 16.1 ± 1.5 s. Both steer the same way, so the gain comes mostly from choosing when to sight. POMCPOW sights about once a minute, against 1.4 times for the baselines.
- **Failures:** no POMCPOW race is more than 300 s behind the full-information compensating heuristic.
- **The oracle** matches the compensating heuristic (−0.9 ± 0.3 s). The value of information is therefore about 39 s.
- **Open issues** (§9): the particle filter can become confidently wrong about the along-course current, which explains the few slow races. And both planners draft very little, for reasons not yet established.

## Layout

```
src/                      the package (`using OpenWaterPOMDP`)
  OpenWaterPOMDP.jl       module entry point
  params.jl               model spec: all constants and priors
  types.jl                state / action / observation types
  dynamics.jl             single-swimmer motion, current, geometry
  drafting.jl             draft zone, leader following
  field.jl                rule-based field swimmers
  advance.jl              moves the whole race forward in time
  observation.jl          observation model (bearing on sight, noisy draft flags)
  pomdp.jl                SwimMDP / SwimPOMDP problem definitions, the base policy's sight schedule and remaining time
  belief.jl               particle filter
  policies/baselines.jl   sight-every-N baselines, certainty-equivalent policy, compensating heuristic
  policies/planners.jl    POMCPOW, shared action generator and leaf value
  policies/oracle.jl      DPW oracle on the fully observed problem
  metrics.jl              per-race statistics
  evaluation.jl           condition grid, policy specs, threaded paired evaluation
test/
experiments/              tuning, budget measurement, main comparison
analysis/                 demo animation and result plots (own environment)
docs/                     specs
sandbox/                  scratch work
results/                  outputs (gitignored)
```

Each `src` file's header describes what it is responsible for.
