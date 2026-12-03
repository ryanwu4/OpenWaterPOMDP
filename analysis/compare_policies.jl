# compare_policies.jl — every policy racing the same race, in a few representative scenarios.
#
#   julia --project=analysis -t auto analysis/compare_policies.jl
#
# For each scenario, one race is replayed for every policy with the same seed as in the
# main comparison (same start, same random streams, so the races match
# results/comparison.csv). The seed is the "typical" one: POMCPOW's gain over the
# baseline on it is closest to the median over the 20 seeds.
#
# Writes to docs/figures/ (PDF + 300 dpi PNG, styled by analysis/style.jl), both full text
# width:
#   policy_paths  the replayed race of each scenario: every policy's path, with sights as
#                 dots and drafting as thick translucent segments; each panel's legend gives
#                 the finish times. The lateral axis is stretched: paths stray tens of
#                 metres over a 1500 m course. The oracle's path is mostly hidden under the
#                 compensating aim's: it swims that aim unless it is drafting.
#   policy_seeds  all 20 seeds of each scenario: finish time relative to the tuned
#                 never-draft baseline (paired by seed, below 0 = faster), with the mean ±
#                 s.e. (black diamond). The replayed seed is outlined in black. The x-range is clipped
#                 to 2.5 IQR beyond the quartiles; off-scale points are drawn as triangles
#                 at the edge, with a count.

include(joinpath(@__DIR__, "style.jl"))
using OpenWaterPOMDP, POMDPs, CSV, DataFrames, Statistics, Random
const O = OpenWaterPOMDP
const RESULTS = joinpath(@__DIR__, "..", "results")

const SCENARIOS = [RaceCondition(0.0, 50, 0), RaceCondition(0.3, 50, 0),
                   RaceCondition(0.0, 25, 10), RaceCondition(0.3, 25, 10)]
scenario_label(c; toward = "") = (c.current == 0 ? "Calm" : @sprintf("%.1f m/s current", c.current) * toward) *
                                 ", K = $(c.K), pace p$(c.pace_pct)"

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
jobs = [(i, f, typical_seed(c)) for (i, c) in enumerate(SCENARIOS) for f in ORDER]
traces = Dict{Tuple{Int,String},Any}()
lk = ReentrantLock()
Threads.@threads :dynamic for (i, f, seed) in jobs
    c = SCENARIOS[i]
    p = condition_params(c)
    s0 = rand(O.job_rng(seed, :init), initialstate(SwimMDP(p)))
    t = O.simulate_spec(specs(c)[f], p, s0, seed)
    lock(lk) do
        traces[(i, f)] = t
    end
end

# check the replays reproduce the comparison
for (i, c) in enumerate(SCENARIOS), f in ORDER
    seed = typical_seed(c)
    recorded = only(rows(c)[(rows(c).family .== f) .& (rows(c).seed .== seed), :time])
    replay = race_metrics(traces[(i, f)]).time
    abs(recorded - replay) < 1e-6 || @warn "replay differs from comparison.csv" c f seed recorded replay
end

# --- paths -------------------------------------------------------------------------------
function path_panel(i, c; first_col, last_row)
    seed = typical_seed(c)
    p = condition_params(c)
    s0 = first(traces[(i, "baseline")].states)
    toward = s0.c[2] > 0 ? "+y" : "−y"
    title = panel_title(i, scenario_label(c; toward = " toward $toward") * ", seed $seed")
    plt = plot(; title, legend = :outerbottom, legend_columns = 2, xticks = 0:500:1500,
               xlims = (-30, p.L + 40), xlabel = last_row ? "Distance along course (m)" : "",
               ylabel = first_col ? "Lateral position (m)" : "")
    for f in ORDER
        t = traces[(i, f)]
        xs = [agent(s).x for s in t.states]; ys = [agent(s).y for s in t.states]
        col = COLORS[f]
        fol = [following(agent(s)) for s in t.states]           # drafting as thick segments
        for k in 1:length(fol)-1
            fol[k] && plot!(plt, xs[k:k+1], ys[k:k+1]; color = col, lw = lw(3.5), alpha = 0.35, label = "")
        end
        plot!(plt, xs, ys; color = col, ls = STYLES[f], lw = f in ("pomcpow", "certainty_equivalent") ? LW : lw(0.8),
              label = @sprintf("%s  %.0f s", NAMES[f], race_metrics(t).time))
        sk = findall(a -> a.sight, t.actions)                   # sights as dots
        isempty(sk) || scatter!(plt, xs[sk .+ 1], ys[sk .+ 1]; color = col, ms = ms(1.8), msw = 0, label = "")
    end
    scatter!(plt, [p.L], [0.0]; color = BUOY_COLOR, ms = ms(5), msc = :black, msw = MSW, label = "")
    return plt
end

tops = [path_panel(i, c; first_col = isodd(i), last_row = i > 2) for (i, c) in enumerate(SCENARIOS)]
save_figure(plot(tops..., layout = (2, 2), size = figsize(COL2, 370)), "policy_paths")

# --- all seeds, paired against the baseline ----------------------------------------------
const OTHERS = ORDER[2:end]
function seeds_panel(i, c)
    w = unstack(rows(c), :seed, :family, :time)
    ds = [w[!, f] .- w.baseline for f in OTHERS]
    # Robust x-range: a seed where the reference baseline itself had a very slow race
    # shifts every policy's point for that seed; clip to 2.5 IQR beyond the quartiles and
    # show the clipped points as triangles at the edge, with a count.
    all_d = reduce(vcat, ds)
    q1, q3 = quantile(all_d, 0.25), quantile(all_d, 0.75)
    lo, hi = q1 - 2.5 * (q3 - q1), q3 + 2.5 * (q3 - q1)
    span = hi - lo
    step = span > 250 ? 100 : 50
    plt = plot(; title = panel_title(i, c.current == 0 ? "Calm, K = $(c.K)" : @sprintf("%.1f m/s, K = %d", c.current, c.K)),
               legend = false, xlims = (lo - 0.04span, hi + 0.04span), ylims = (0.4, length(OTHERS) + 0.6),
               yflip = true, yticks = (1:length(OTHERS), i == 1 ? [NAMES[f] for f in OTHERS] : fill("", length(OTHERS))),
               xticks = (step * ceil(lo / step)):step:hi, xlabel = "Δ finish time (s)",
               bottom_margin = 3Plots.mm)
    vline!(plt, [0]; color = :gray70, lw = lw(0.5), label = "")
    rng = MersenneTwister(1)
    k_seed = findfirst(==(typical_seed(c)), w.seed)
    for (j, (f, d)) in enumerate(zip(OTHERS, ds))
        y = j .+ 0.13 .* randn(rng, length(d))
        inside = lo .<= d .<= hi
        scatter!(plt, d[inside], y[inside]; color = COLORS[f], marker = MARKERS[f], ms = ms(2.8), msw = 0, alpha = 0.55)
        # the replayed seed: opaque and outlined (GR can't draw a hollow ring over the point)
        inside[k_seed] && scatter!(plt, [d[k_seed]], [y[k_seed]]; color = COLORS[f], marker = MARKERS[f],
                                   ms = ms(4), msc = :black, msw = lw(0.6))
        for (edge, sel, mk, side) in ((hi, d .> hi, :rtriangle, -1), (lo, d .< lo, :ltriangle, 1))
            n = count(sel)
            n == 0 && continue
            scatter!(plt, [edge + 0.02span * -side], [j]; marker = mk, color = COLORS[f], ms = ms(4), msw = 0)
            annotate!(plt, edge + 0.02span * -side, j - 0.3, text("$n", FS_TICK - 1, FONT, :center))
        end
        μ, se = mean(d), std(d) / sqrt(length(d))
        scatter!(plt, [clamp(μ, lo, hi)], [j]; xerror = [se], color = :black, msc = :black, marker = :diamond,
                 ms = ms(4.5), msw = MSW)
    end
    return plt
end

bottoms = [seeds_panel(i, c) for (i, c) in enumerate(SCENARIOS)]
save_figure(plot(bottoms..., layout = grid(1, 4, widths = [0.31, 0.23, 0.23, 0.23]), size = figsize(COL2, 150)),
            "policy_seeds")
