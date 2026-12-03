# tune_baselines.jl — choose the best sight interval N per condition for each baseline.
#
#   julia --project=. -t auto experiments/tune_baselines.jl
#
# Baselines: sight every N ∈ 1:24 cycles, drafting never or always. Tuned on seeds
# 1001–1020, kept separate from the evaluation seeds (1–20) used in run_comparison.jl.
# Writes results/baseline_tuning.csv (every race) and results/best_baselines.csv (best N
# per condition and drafting rule, by mean finish time).

using OpenWaterPOMDP, CSV, DataFrames, Statistics

const NS = 1:24
const TUNING_SEEDS = 1001:1020

specs = [BaselineSpec(N, d) for N in NS for d in (false, true)]
df = evaluate_policies(condition_grid(), specs, TUNING_SEEDS)
mkpath(joinpath(@__DIR__, "..", "results"))
CSV.write(joinpath(@__DIR__, "..", "results", "baseline_tuning.csv"), df)

df.N = parse.(Int, replace.(df.policy, r"sight(\d+).*" => s"\1"))
summary = combine(groupby(df, [:current, :pace_pct, :K, :family, :N]), :time => mean => :mean_time)
best = combine(groupby(summary, [:current, :pace_pct, :K, :family])) do g
    g[argmin(g.mean_time), [:N, :mean_time]]
end
sort!(best, [:family, :K, :pace_pct, :current])
CSV.write(joinpath(@__DIR__, "..", "results", "best_baselines.csv"), best)
show(best, allrows = true)
println()
