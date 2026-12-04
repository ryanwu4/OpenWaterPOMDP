# plot_results.jl — figures from experiments/run_comparison.jl.
#
#   julia --project=analysis analysis/plot_results.jl [results/comparison.csv]
#
# Writes to docs/figures/ (PDF + 300 dpi PNG, styled by analysis/style.jl):
#   finish_times  mean finish time (± s.e. over seeds) vs current, one panel per
#                 (field size K, agent pace); full text width
#
# The figures show the policies in SHOWN (style.jl): the compensating aim is left out, as
# the oracle matches it.
#   gaps          POMCPOW's gain over the better tuned baseline (top row) and the value of
#                 information, POMCPOW − oracle (bottom row), vs current; one column per K,
#                 one line per agent pace; full text width
#   behavior      sights per minute vs current, and the share of the race spent drafting
#                 vs agent pace (races with a field only); full text width
#
# Points of a panel are dodged sideways a little so the error bars don't overlap; the
# conditions are at currents 0, 0.15 and 0.3 m/s.

include(joinpath(@__DIR__, "style.jl"))
using CSV, DataFrames, Statistics

const IN = get(ARGS, 1, joinpath(@__DIR__, "..", "results", "comparison.csv"))
df = CSV.read(IN, DataFrame)
se(x) = std(x) / sqrt(length(x))
dodge(j, n; w = 0.006) = (j - (n + 1) / 2) * w      # sideways offset of series j of n (m/s)

s = combine(groupby(df, [:current, :pace_pct, :K, :family]),
            :time => mean => :t, :time => se => :t_se,
            [:sights, :time] => ((n, t) -> mean(60 .* n ./ t)) => :sights_per_min,
            [:draft_time, :time] => ((d, t) -> mean(d ./ t)) => :draft_frac)
Ks, paces, currents = sort(unique(s.K)), sort(unique(s.pace_pct)), sort(unique(s.current))
pace_label(q) = "$(q)th-percentile pace"
const CURRENT_LABEL = "Current speed (m/s)"
xaxis_current = (xticks = currents, xlims = (minimum(currents) - 0.03, maximum(currents) + 0.03))

# --- 1. finish times -------------------------------------------------------------------
panels = Plots.Plot[]
for (r, K) in enumerate(Ks), (c, q) in enumerate(paces)
    plt = plot(; title = "K = $K, $(pace_label(q))", legend = false, xaxis_current...,
               xlabel = r == length(Ks) ? CURRENT_LABEL : "", ylabel = c == 1 ? "Finish time (s)" : "",
               xformatter = r == length(Ks) ? :auto : (_ -> ""))
    for (j, f) in enumerate(SHOWN)
        g = sort(s[(s.K .== K) .& (s.pace_pct .== q) .& (s.family .== f), :], :current)
        nrow(g) == 0 && continue
        errorline!(plt, g.current .+ dodge(j, length(SHOWN)), g.t, g.t_se; policy_style(f)...)
    end
    push!(panels, plt)
end
fig = plot(legend_panel(), plot(panels..., layout = (length(Ks), length(paces))),
           layout = grid(2, 1, heights = [0.045, 0.955]), size = figsize(COL2, 380))
save_figure(fig, "finish_times")

# --- 2. gain over the better baseline, and value of information (paired by seed) -------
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
for (col, what) in ((:gain, "gain"), (:voi, "value of information"))   # the numbers quoted in docs §7
    m = sort(combine(groupby(w, :current), col => mean => :m), :current)
    println(rpad(what * " by current:", 34), join([@sprintf("%.2f m/s %+.1f s", r.current, r.m) for r in eachrow(m)], ", "))
end

const PACE_COLORS = [colorant"#6BAED6", colorant"#2171B5", colorant"#08306B"]   # light → dark, ordinal
const PACE_MARKERS = [:circle, :rect, :utriangle]
pace_style(i) = (color = PACE_COLORS[i], marker = PACE_MARKERS[i], msc = PACE_COLORS[i], msw = MSW,
                 ms = MS, lw = LW, label = pace_label(paces[i]))
rows = Plots.Plot[]
for (r, (col, secol, ylab)) in enumerate(((:gain, :gain_se, "Gain over baseline (s)"),
                                          (:voi, :voi_se, "Value of information (s)")))
    for (c, K) in enumerate(Ks)
        plt = plot(; title = panel_title(3(r - 1) + c, "K = $K"), legend = false, xaxis_current...,
                   xlabel = r == 2 ? CURRENT_LABEL : "", ylabel = c == 1 ? ylab : "",
                   yformatter = c == 1 ? :auto : (_ -> ""))
        r == 1 && hline!(plt, [0]; color = :gray70, lw = lw(0.5), ls = :solid, label = "")
        for (i, q) in enumerate(paces)
            h = sort(g[(g.K .== K) .& (g.pace_pct .== q), :], :current)
            errorline!(plt, h.current .+ dodge(i, length(paces)), h[!, col], h[!, secol]; pace_style(i)...)
        end
        push!(rows, plt)
    end
end
leg = plot(; framestyle = :none, legend = :top, legend_columns = length(paces))
for i in eachindex(paces)
    plot!(leg, [NaN], [NaN]; pace_style(i)...)
end
fig = plot(leg, plot(rows..., layout = (2, length(Ks)), link = :y),
           layout = grid(2, 1, heights = [0.05, 0.95]), size = figsize(COL2, 320))
save_figure(fig, "gaps")

# --- 3. behaviour ----------------------------------------------------------------------
# Sights: the oracle knows the state and never sights, so it is left out. Drafting: only the policies that can draft, over races with a field (K > 0); the
# others never draft.
SIGHTERS = ["baseline", "baseline_draft", "certainty_equivalent", "pomcpow"]
DRAFTERS = ["baseline_draft", "pomcpow", "oracle"]
b = combine(groupby(s, [:current, :family]), :sights_per_min => mean => :spm)
d = combine(groupby(s[s.K .> 0, :], [:pace_pct, :family]), :draft_frac => mean => :df)
p3 = plot(; title = panel_title(1), legend = false, xaxis_current..., xlabel = CURRENT_LABEL,
          ylabel = "Sights per minute", ylims = (0, 1.08 * maximum(b.spm)), left_margin = 2Plots.mm,
          bottom_margin = 3Plots.mm)
for (j, f) in enumerate(SIGHTERS)
    h = sort(b[b.family .== f, :], :current)
    plot!(p3, h.current .+ dodge(j, length(SIGHTERS)), h.spm; policy_style(f)...)
end
p4 = plot(; title = panel_title(2), legend = false, xlabel = "Agent pace (percentile of the field)",
          ylabel = "Time drafting (% of race)", xticks = paces, xlims = (paces[1] - 8, paces[end] + 8),
          ylims = (0, 108 * maximum(d.df)), left_margin = 4Plots.mm, bottom_margin = 3Plots.mm)
for f in DRAFTERS
    h = sort(d[d.family .== f, :], :pace_pct)
    plot!(p4, h.pace_pct, 100 .* h.df; policy_style(f)...)
end
fig = plot(legend_panel(), plot(p3, p4, layout = (1, 2)),
           layout = grid(2, 1, heights = [0.09, 0.91]), size = figsize(COL2, 210))
save_figure(fig, "behavior")
