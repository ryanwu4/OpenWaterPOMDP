# measure_budget.jl — how POMCPOW and the oracle improve with search budget.
#
#   julia --project=. -t auto experiments/measure_budget.jl
#
# One representative condition (0.3 m/s cross-current, median pace, 5 field swimmers)
# on tuning seeds, at several tree-query budgets and exploration constants. Writes
# results/budget.csv and prints mean finish time and planning time per decision.

using OpenWaterPOMDP, CSV, DataFrames, Statistics, Printf

const COND = RaceCondition(0.3, 50, 5)
const SEEDS = 1001:1008
const BUDGETS = (100, 300, 1000, 3000)
const CS = (3.0, 10.0, 30.0)

specs = PolicySpec[CompensatingSpec(), BaselineSpec(5, false)]
append!(specs, [POMCPOWSpec(tree_queries = q) for q in BUDGETS])
append!(specs, [POMCPOWSpec(tree_queries = 300, c = c) for c in CS if c != 10.0])
append!(specs, [OracleSpec(n_iterations = q) for q in BUDGETS])

df = evaluate([COND], specs, SEEDS)
# recover each row's spec settings from the job order (evaluate keeps it)
settings = [(s isa POMCPOWSpec ? (s.tree_queries, s.c) : s isa OracleSpec ? (s.n_iterations, s.c) : (0, 0.0))
            for s in specs for _ in SEEDS]
df.budget = first.(settings)
df.c = last.(settings)
mkpath(joinpath(@__DIR__, "..", "results"))
CSV.write(joinpath(@__DIR__, "..", "results", "budget.csv"), df)

s = combine(groupby(df, [:policy, :budget, :c]),
            :time => mean => :mean_time, :time => (x -> std(x) / sqrt(length(x))) => :se,
            :sights => mean => :sights, :secs_per_decision => mean => :secs_per_decision)
show(s, allrows = true)
println()
