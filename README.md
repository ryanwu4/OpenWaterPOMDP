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
julia --project=. -t auto experiments/run_comparison.jl [queries] [n_seeds] [quick]   # resumable; ~4 h at 300
julia --project=analysis analysis/plot_results.jl                # figures from results/comparison.csv
julia --project=analysis -t auto analysis/compare_policies.jl   # all policies on the same races, 4 scenarios
```

Specs: `docs/simulator_v1.md` (dynamics) and `docs/pomdp_v1.md` (observations, belief, planners, evaluation).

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
  pomdp.jl                SwimMDP / SwimPOMDP problem definitions
  belief.jl               particle filter
  policies/baselines.jl   sight-every-N baselines, full-information heuristics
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
