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
julia --project=analysis analysis/demo.jl [seed] [output.gif]   # race animation → docs/figures/demo.gif
```

## Experiments

Run with threads (`-t auto`). Data goes to `results/` (gitignored), and figures to `docs/figures/`. Each figure is written as a vector PDF at journal column width plus a 300 dpi PNG. Their shared style (sizes, fonts, policy colours and markers) is in `analysis/style.jl`.

```bash
julia --project=. -t auto experiments/tune_baselines.jl          # best sight interval N per condition (~15 s)
julia --project=. -t auto experiments/measure_budget.jl          # POMCPOW / oracle vs search budget
julia --project=. -t auto experiments/run_comparison.jl [queries] [n_seeds] [quick] [redo=family,...]   # resumable; ~2–4 h at 300 on 10 threads
julia --project=analysis analysis/plot_results.jl                # finish times, gains, behaviour (from results/comparison.csv)
julia --project=analysis -t auto analysis/compare_policies.jl   # all policies on the same races, 4 scenarios (~2 min)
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

![POMCPOW's gain over the better tuned baseline (top) and the value of information (bottom), by field size K, agent pace and current; mean ± s.e. over 20 paired seeds](docs/figures/gaps.png)

![POMCPOW (vermillion) racing the tuned sight-every-N baseline (grey ghost) in a 0.3 m/s cross-current with 10 field swimmers, with its belief about its own position](docs/figures/demo.gif)

All figures, as PDF and PNG, are in [`docs/figures/`](docs/figures/).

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
analysis/                 demo animation and result plots (own environment); style.jl = shared figure style
docs/                     specs
docs/figures/             figures (PDF + PNG) and the demo animation
sandbox/                  scratch work
results/                  data outputs (gitignored)
```

Each `src` file's header describes what it is responsible for.
