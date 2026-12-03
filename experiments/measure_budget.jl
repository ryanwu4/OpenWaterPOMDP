# measure_budget.jl — how POMCPOW and the oracle improve with search budget.
#
#   julia --project=. -t auto experiments/measure_budget.jl [n_seeds]
#
# Two conditions on tuning seeds (1001…), so the evaluation seeds stay untouched:
#   - 0.3 m/s cross-current, median pace, 5 field swimmers (where sighting matters)
#   - calm water, slow agent, 10 field swimmers (where drafting matters)
# Policies:
#   - POMCPOW and the DPW oracle, in their default (final) designs, at 100, 300 and 1000
#     tree queries / iterations per decision
#   - POMCPOW at 300 queries with exploration constants c ∈ {3, 30} (default 10)
#   - references: the tuned never-draft baseline, the certainty-equivalent policy on the
#     same sight schedule, and the current-compensating aim
# Resumable: races are appended to results/budget_checkpoint.csv (delete it to start
# over). Writes results/budget.csv (one row per race) and prints, per condition and
# policy, the mean finish time, the paired gain over the baseline and the planning time.
#
# Rough cost on 10 threads: POMCPOW ≈ 0.05 / 0.15 / 0.5 s per decision at
# 100 / 300 / 1000 queries, ~500 decisions per race; about 1–1.5 h for 10 seeds.

using OpenWaterPOMDP, CSV, DataFrames, Statistics, Printf

const N_SEEDS = parse(Int, get(ARGS, 1, "10"))
const SEEDS = 1001:(1000 + N_SEEDS)
const CONDITIONS = [RaceCondition(0.3, 50, 5), RaceCondition(0.0, 25, 10)]
const BUDGETS = (100, 300, 1000)
const RESULTS = joinpath(@__DIR__, "..", "results")

best = CSV.read(joinpath(RESULTS, "best_baselines.csv"), DataFrame)
best_N(c) = only(best[(best.current .== c.current) .& (best.pace_pct .== c.pace_pct) .&
                      (best.K .== c.K) .& (best.family .== "baseline"), :N])

# label each planner spec by its settings, so rows can be told apart in the checkpoint
struct Labeled{S<:PolicySpec} <: PolicySpec
    spec::S
    name::String
end
OpenWaterPOMDP.label(l::Labeled) = l.name
OpenWaterPOMDP.family(l::Labeled) = OpenWaterPOMDP.family(l.spec)
OpenWaterPOMDP.simulate_spec(l::Labeled, p, s0, seed) = OpenWaterPOMDP.simulate_spec(l.spec, p, s0, seed)

function specs(c)
    list = PolicySpec[BaselineSpec(best_N(c), false), CertaintyEquivalentSpec(best_N(c)), CompensatingSpec()]
    for q in BUDGETS
        push!(list, Labeled(POMCPOWSpec(tree_queries = q), "pomcpow_q$q"))
        push!(list, Labeled(OracleSpec(n_iterations = q), "oracle_q$q"))
    end
    for cc in (3.0, 30.0)
        push!(list, Labeled(POMCPOWSpec(tree_queries = 300, c = cc), "pomcpow_q300_c$(Int(cc))"))
    end
    return list
end

mkpath(RESULTS)
df = evaluate_policies(CONDITIONS, specs, SEEDS; checkpoint = joinpath(RESULTS, "budget_checkpoint.csv"))
CSV.write(joinpath(RESULTS, "budget.csv"), df)

for g in groupby(df, [:current, :pace_pct, :K])
    base = Dict(r.seed => r.time for r in eachrow(g) if r.family == "baseline")
    @printf("\ncurrent %.2f, pace p%d, K = %d (%d seeds)\n", g.current[1], g.pace_pct[1], g.K[1], length(base))
    for h in groupby(g, :policy; sort = true)
        d = [base[r.seed] - r.time for r in eachrow(h)]
        @printf("  %-20s time %7.1f   vs baseline %+6.1f ± %4.1f s   sights %5.1f   s/decision %.3f\n",
                h.policy[1], mean(h.time), mean(d), std(d) / sqrt(length(d)), mean(h.sights),
                mean(h.secs_per_decision))
    end
end
