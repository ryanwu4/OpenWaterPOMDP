# plot_results.jl — figures from experiments/run_comparison.jl.
#
#   julia --project=analysis analysis/plot_results.jl [results/comparison.csv]
#
# Writes to results/:
#   finish_times.png  mean finish time (± s.e.) vs current, one panel per (K, pace)
#   gaps.png          POMCPOW's gain over the best baseline, and the value of
#                     information (POMCPOW − oracle), vs current
#   behavior.png      sights per minute and fraction of time drafting, by policy

ENV["GKSwstype"] = "100"     # render off-screen: no GR window pops up
using CSV, DataFrames, Statistics, Plots

const IN = get(ARGS, 1, joinpath(@__DIR__, "..", "results", "comparison.csv"))
const OUT = dirname(IN)
df = CSV.read(IN, DataFrame)

const ORDER = ["baseline", "baseline_draft", "certainty_equivalent", "pomcpow", "oracle", "compensating"]
const NAMES = Dict("baseline" => "sight every N", "baseline_draft" => "sight every N + draft",
                   "certainty_equivalent" => "certainty-equivalent",
                   "pomcpow" => "POMCPOW", "oracle" => "oracle (DPW)",
                   "compensating" => "compensating aim")
const COLORS = Dict("baseline" => :gray50, "baseline_draft" => :gray25,
                    "certainty_equivalent" => :seagreen, "pomcpow" => :crimson,
                    "oracle" => :steelblue, "compensating" => :darkorange)
se(x) = std(x) / sqrt(length(x))

s = combine(groupby(df, [:current, :pace_pct, :K, :family]),
            :time => mean => :t, :time => se => :t_se,
            [:sights, :time] => ((n, t) -> mean(60 .* n ./ t)) => :sights_per_min,
            [:draft_time, :time] => ((d, t) -> mean(d ./ t)) => :draft_frac)
Ks, paces = sort(unique(s.K)), sort(unique(s.pace_pct))

# 1. finish times
panels = map(Iterators.product(paces, Ks)) do (q, K)
    plt = plot(title = "K = $K, pace p$q", xlabel = "current (m/s)", ylabel = "finish time (s)",
               legend = false, titlefontsize = 9, guidefontsize = 8)
    for f in ORDER
        g = sort(s[(s.K .== K) .& (s.pace_pct .== q) .& (s.family .== f), :], :current)
        nrow(g) == 0 && continue
        plot!(plt, g.current, g.t, yerror = g.t_se, label = NAMES[f], color = COLORS[f],
              marker = :circle, ms = 3, lw = 2)
    end
    plt
end
legend_panel = plot(framestyle = :none, legend = :left, legendfontsize = 9)
for f in ORDER
    plot!(legend_panel, [NaN], [NaN], label = NAMES[f], color = COLORS[f], lw = 2)
end
savefig(plot(vec(panels)..., legend_panel, layout = (length(Ks) + 1 > 3 ? 4 : 3, 3),
             size = (1100, 1100)), joinpath(OUT, "finish_times.png"))

# 2. gaps per condition (paired by seed)
# The better baseline is chosen per condition (by mean time), not per seed: taking the
# per-seed minimum would credit the baselines with whichever got lucky on each race.
w = unstack(df, [:current, :pace_pct, :K, :seed], :family, :time)
better = combine(groupby(w, [:current, :pace_pct, :K]),
                 [:baseline, :baseline_draft] => ((a, b) -> mean(a) <= mean(b) ? :baseline : :baseline_draft) => :better)
w = leftjoin(w, better, on = [:current, :pace_pct, :K])
w.best_baseline = [r.better == :baseline ? r.baseline : r.baseline_draft for r in eachrow(w)]
w.gain = w.best_baseline .- w.pomcpow
w.voi = w.pomcpow .- w.oracle
g = combine(groupby(w, [:current, :pace_pct, :K]), :gain => mean => :gain, :gain => se => :gain_se,
            :voi => mean => :voi, :voi => se => :voi_se)
p1 = plot(title = "POMCPOW gain over best baseline", xlabel = "current (m/s)", ylabel = "seconds faster")
p2 = plot(title = "value of information (POMCPOW − oracle)", xlabel = "current (m/s)", ylabel = "seconds")
for K in Ks, q in paces
    h = sort(g[(g.K .== K) .& (g.pace_pct .== q), :], :current)
    plot!(p1, h.current, h.gain, yerror = h.gain_se, label = "K=$K p$q", marker = :circle, ms = 3)
    plot!(p2, h.current, h.voi, yerror = h.voi_se, label = "K=$K p$q", marker = :circle, ms = 3)
end
hline!(p1, [0], color = :black, ls = :dash, label = "")
savefig(plot(p1, p2, layout = (1, 2), size = (1200, 480), legendfontsize = 6,
             titlefontsize = 10, left_margin = 4Plots.mm, bottom_margin = 4Plots.mm),
        joinpath(OUT, "gaps.png"))

# 3. behavior
b = combine(groupby(s, [:current, :family]), :sights_per_min => mean => :spm)
d = combine(groupby(s, [:pace_pct, :family]), :draft_frac => mean => :df)
p3 = plot(title = "sights per minute", xlabel = "current (m/s)", legend = :topleft)
p4 = plot(title = "fraction of race drafting", xlabel = "agent pace percentile", legend = :topright)
for f in ORDER
    h = sort(b[b.family .== f, :], :current)
    plot!(p3, h.current, h.spm, label = NAMES[f], color = COLORS[f], marker = :circle, lw = 2)
    h = sort(d[d.family .== f, :], :pace_pct)
    plot!(p4, h.pace_pct, h.df, label = NAMES[f], color = COLORS[f], marker = :circle, lw = 2)
end
savefig(plot(p3, p4, layout = (1, 2), size = (1100, 450), legendfontsize = 7,
             left_margin = 4Plots.mm, bottom_margin = 4Plots.mm), joinpath(OUT, "behavior.png"))
println("wrote finish_times.png, gaps.png, behavior.png to ", OUT)
