# run_comparison.jl — the main evaluation: every policy on every condition, paired seeds.
#
#   julia --project=. -t auto experiments/run_comparison.jl [queries] [n_seeds] [quick] [redo=family,...]
#
#   queries  POMCPOW tree queries / oracle DPW iterations per decision (default 1000)
#   n_seeds  evaluation seeds 1..n_seeds (default 20)
#   quick    only 3 conditions (one per current strength, median pace, K = 5)
#
# Resumable: each finished race is appended to results/comparison_q<queries>_checkpoint.csv,
# and rerunning the same command skips races already there. Delete the checkpoint to
# start over, or rerun only some policies after changing them with
#   redo=pomcpow,oracle,certainty_equivalent   (policy families; the checkpoint is backed
#                                                up to *.bak first)
#
# Policies per condition: the two tuned baselines (best N from results/best_baselines.csv,
# drafting never / always; run experiments/tune_baselines.jl first), the
# certainty-equivalent policy (belief-based steering on the never-draft baseline's sight
# schedule), POMCPOW, the DPW oracle (same budget), and the current-compensating heuristic.
# Writes results/comparison.csv (one row per race) and prints mean finish times.

using OpenWaterPOMDP, CSV, DataFrames, Statistics, Printf

const REDO = [String(f) for a in ARGS if startswith(a, "redo=") for f in split(a[6:end], ",") if !isempty(f)]
const POS = [a for a in ARGS if !startswith(a, "redo=")]
const QUERIES = parse(Int, get(POS, 1, "1000"))
const N_SEEDS = parse(Int, get(POS, 2, "20"))
const QUICK = get(POS, 3, "") == "quick"
const RESULTS = joinpath(@__DIR__, "..", "results")

best = CSV.read(joinpath(RESULTS, "best_baselines.csv"), DataFrame)
best_N(c, fam) = only(best[(best.current .== c.current) .& (best.pace_pct .== c.pace_pct) .&
                           (best.K .== c.K) .& (best.family .== fam), :N])

conditions = QUICK ? [RaceCondition(cur, 50, 5) for cur in CURRENTS] : condition_grid()
specs(c) = PolicySpec[BaselineSpec(best_N(c, "baseline"), false),
                      BaselineSpec(best_N(c, "baseline_draft"), true),
                      CertaintyEquivalentSpec(best_N(c, "baseline")),
                      POMCPOWSpec(tree_queries = QUERIES),
                      OracleSpec(n_iterations = QUERIES),
                      CompensatingSpec()]

# Every finished race is appended to the checkpoint at once, so the run can be stopped
# and resumed: rerun the same command and finished races are skipped. Delete the
# checkpoint to start over (e.g. after changing a policy).
name = QUICK ? "comparison_quick" : "comparison"
checkpoint = joinpath(RESULTS, "$(name)_q$(QUERIES)_checkpoint.csv")
if !isempty(REDO) && isfile(checkpoint)        # rerun only these policy families
    old = CSV.read(checkpoint, DataFrame)
    keep = old[.!in.(old.family, Ref(Set(REDO))), :]
    @info "redo: dropping $(nrow(old) - nrow(keep)) races of $(join(REDO, ", ")) from the checkpoint"
    cp(checkpoint, checkpoint * ".bak"; force = true)
    CSV.write(checkpoint, keep)
end
@info "Running $(length(conditions)) conditions × 6 policies × $N_SEEDS seeds, $QUERIES queries"
df = evaluate_policies(conditions, specs, 1:N_SEEDS; checkpoint)
df = df[df.seed .<= N_SEEDS, :]
df.queries .= QUERIES
out = joinpath(RESULTS, "$name.csv")
CSV.write(out, df)

# Summary. The better baseline is chosen per condition by mean time (the same rule as
# analysis/plot_results.jl), and gains are paired by seed.
s = combine(groupby(df, [:current, :pace_pct, :K, :family]), :time => mean => :mean_time)
w = unstack(s, [:current, :pace_pct, :K], :family, :mean_time)
w.better = ifelse.(w.baseline .<= w.baseline_draft, "baseline", "baseline_draft")
w.best_baseline = min.(w.baseline, w.baseline_draft)
w.gain_vs_baseline = w.best_baseline .- w.pomcpow       # > 0: POMCPOW faster
w.value_of_info = w.pomcpow .- w.oracle                 # > 0: oracle faster
sort!(w, [:K, :pace_pct, :current])
show(w, allrows = true)
println()
races = unstack(df, [:current, :pace_pct, :K, :seed], :family, :time)
races = leftjoin(races, w[:, [:current, :pace_pct, :K, :better]], on = [:current, :pace_pct, :K])
gain = [r.better == "baseline" ? r.baseline - r.pomcpow : r.baseline_draft - r.pomcpow for r in eachrow(races)]
@printf("POMCPOW beats the better baseline in %d / %d conditions and %.0f%% of races; mean gain %.1f ± %.1f s; mean VOI %.1f s\n",
        count(>(0), w.gain_vs_baseline), nrow(w), 100mean(gain .> 0), mean(gain), std(gain) / sqrt(length(gain)),
        mean(w.value_of_info))
