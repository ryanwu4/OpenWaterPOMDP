# compare_policies.jl — every policy racing the same race, in a few representative scenarios.
#
#   julia --project=analysis -t auto analysis/compare_policies.jl
#
# For each scenario, one race is replayed for every policy with the same seed as in the
# main comparison (same start, same random streams, so the races match
# results/comparison.csv). The seed is the "typical" one: POMCPOW's gain over the
# baseline on it is closest to the median over the 20 seeds.
# Top row: the paths, with sights as dots and drafting as thick segments.
# Bottom row: all 20 seeds of that condition, finish time relative to the tuned
# never-draft baseline (paired), with the mean ± s.e. (black diamond); the y-range is
# clipped to 2.5 IQR beyond the quartiles, with off-scale points counted.
# Writes results/policy_comparison.png.

ENV["GKSwstype"] = "100"     # render off-screen: no GR window pops up
using OpenWaterPOMDP, POMDPs, CSV, DataFrames, Statistics, Plots, Printf, Random
const O = OpenWaterPOMDP
const RESULTS = joinpath(@__DIR__, "..", "results")

const SCENARIOS = [
    ("Calm water, no field", RaceCondition(0.0, 50, 0)),
    ("0.3 m/s cross-current, no field", RaceCondition(0.3, 50, 0)),
    ("Calm, slow agent, field of 10", RaceCondition(0.0, 25, 10)),
    ("0.3 m/s current, slow agent, field of 10", RaceCondition(0.3, 25, 10)),
]
const ORDER = ["baseline", "baseline_draft", "certainty_equivalent", "pomcpow", "oracle", "compensating"]
const NAMES = Dict("baseline" => "sight every N", "baseline_draft" => "sight every N + draft",
                   "certainty_equivalent" => "certainty-equivalent", "pomcpow" => "POMCPOW",
                   "oracle" => "oracle (DPW)", "compensating" => "compensating aim")
const COLORS = Dict("baseline" => :gray55, "baseline_draft" => :gray20, "certainty_equivalent" => :seagreen,
                    "pomcpow" => :crimson, "oracle" => :steelblue, "compensating" => :darkorange)

df = CSV.read(joinpath(RESULTS, "comparison.csv"), DataFrame)
best = CSV.read(joinpath(RESULTS, "best_baselines.csv"), DataFrame)
best_N(c, fam) = only(best[(best.current .== c.current) .& (best.pace_pct .== c.pace_pct) .&
                           (best.K .== c.K) .& (best.family .== fam), :N])
rows(c) = df[(df.current .== c.current) .& (df.pace_pct .== c.pace_pct) .& (df.K .== c.K), :]

function specs(c)
    N, Nd = best_N(c, "baseline"), best_N(c, "baseline_draft")
    q = first(rows(c).queries)
    return Dict("baseline" => BaselineSpec(N, false), "baseline_draft" => BaselineSpec(Nd, true),
                "certainty_equivalent" => CertaintyEquivalentSpec(N),
                "pomcpow" => POMCPOWSpec(tree_queries = q), "oracle" => OracleSpec(n_iterations = q),
                "compensating" => CompensatingSpec())
end

# the typical seed: POMCPOW's paired gain over the baseline closest to the median
function typical_seed(c)
    w = unstack(rows(c), :seed, :family, :time)
    d = w.baseline .- w.pomcpow
    return w.seed[argmin(abs.(d .- median(d)))]
end

# replay every policy on each scenario's typical seed, in parallel
jobs = [(i, f, typical_seed(c)) for (i, (_, c)) in enumerate(SCENARIOS) for f in ORDER]
traces = Dict{Tuple{Int,String},Any}()
lk = ReentrantLock()
Threads.@threads :dynamic for (i, f, seed) in jobs
    c = SCENARIOS[i][2]
    p = condition_params(c)
    s0 = rand(O.job_rng(seed, :init), initialstate(SwimMDP(p)))
    t = O.simulate_spec(specs(c)[f], p, s0, seed)
    lock(lk) do
        traces[(i, f)] = t
    end
end

# check the replays reproduce the comparison
for (i, (title, c)) in enumerate(SCENARIOS), f in ORDER
    seed = typical_seed(c)
    recorded = only(rows(c)[(rows(c).family .== f) .& (rows(c).seed .== seed), :time])
    replay = race_metrics(traces[(i, f)]).time
    abs(recorded - replay) < 1e-6 || @warn "replay differs from comparison.csv" title f seed recorded replay
end

function path_panel(i, title, c)
    seed = typical_seed(c)
    p = condition_params(c)
    s0 = first(traces[(i, "baseline")].states)
    cur = hypot(s0.c...)
    plt = plot(title = "$title\n(seed $seed" * (cur > 0 ? @sprintf(", current %.2f m/s toward %s)", cur, s0.c[2] > 0 ? "+y" : "−y") : ")"),
               titlefontsize = 9, ylabel = "y (m)   [x: 0 → 1500 m]", legend = :outerbottom,
               legendfontsize = 7, legend_columns = 2, grid = false)
    for f in ORDER
        t = traces[(i, f)]
        xs = [agent(s).x for s in t.states]; ys = [agent(s).y for s in t.states]
        m = race_metrics(t)
        plot!(plt, xs, ys, color = COLORS[f], lw = f in ("pomcpow", "certainty_equivalent") ? 2.2 : 1.4,
              label = @sprintf("%s  %.0f s", NAMES[f], m.time))
        fol = [following(agent(s)) for s in t.states]           # drafting as thick segments
        for k in 1:length(fol)-1
            fol[k] && plot!(plt, xs[k:k+1], ys[k:k+1], color = COLORS[f], lw = 5, alpha = 0.5, label = "")
        end
        sk = findall(a -> a.sight, t.actions)                   # sights as dots
        isempty(sk) || scatter!(plt, xs[sk .+ 1], ys[sk .+ 1], color = COLORS[f], ms = 2, msw = 0, label = "")
    end
    scatter!(plt, [p.L], [0.0], color = :orange, ms = 7, msc = :darkorange3, label = "")
    return plt
end

function spread_panel(c)
    w = unstack(rows(c), :seed, :family, :time)
    ds = [w[!, f] .- w.baseline for f in ORDER[2:end]]
    # Robust y-range: a seed where the reference baseline itself had a very slow race
    # shifts every policy's point for that seed; clip to 2.5 IQR beyond the quartiles and
    # show the clipped points as triangles at the edge, with a count.
    all_d = reduce(vcat, ds)
    q1, q3 = quantile(all_d, 0.25), quantile(all_d, 0.75)
    lo, hi = q1 - 2.5 * (q3 - q1), q3 + 2.5 * (q3 - q1)
    plt = plot(ylabel = "finish time vs sight-every-N (s)\n(below 0 = faster)", legend = false,
               grid = false, xticks = (1:length(ORDER)-1, [NAMES[f] for f in ORDER[2:end]]),
               xrotation = 25, xtickfontsize = 8, guidefontsize = 8, ylims = (lo, hi))
    hline!(plt, [0], color = :black, ls = :dash)
    rng = MersenneTwister(1)
    for (j, (f, d)) in enumerate(zip(ORDER[2:end], ds))
        x = j .+ 0.12 .* randn(rng, length(d))
        inside = lo .<= d .<= hi
        scatter!(plt, x[inside], d[inside], color = COLORS[f], ms = 3.5, msw = 0, alpha = 0.6)
        for (side, sel, mk) in ((hi, d .> hi, :utriangle), (lo, d .< lo, :dtriangle))
            n = count(sel)
            n == 0 && continue
            scatter!(plt, [j], [side - sign(side - (lo + hi) / 2) * 0.02 * (hi - lo)], marker = mk,
                     color = COLORS[f], ms = 6, msw = 0)
            annotate!(plt, j + 0.22, side - sign(side - (lo + hi) / 2) * 0.05 * (hi - lo), text("$n off-scale", 7, :left))
        end
        μ, se = mean(d), std(d) / sqrt(length(d))
        scatter!(plt, [j], [clamp(μ, lo, hi)], yerror = [se], color = :black, ms = 5, marker = :diamond)
    end
    return plt
end

tops = [path_panel(i, t, c) for (i, (t, c)) in enumerate(SCENARIOS)]
bottoms = [spread_panel(c) for (_, c) in SCENARIOS]
fig = plot(tops..., bottoms..., layout = grid(2, length(SCENARIOS), heights = [0.64, 0.36]),
           size = (2000, 1250), left_margin = 14Plots.mm, bottom_margin = 14Plots.mm,
           top_margin = 4Plots.mm)
out = joinpath(RESULTS, "policy_comparison.png")
savefig(fig, out)
println("wrote ", out)
