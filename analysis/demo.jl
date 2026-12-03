# demo.jl — animate POMCPOW racing, with its belief, against the tuned baseline.
#
#   julia --project=analysis analysis/demo.jl [seed] [output.gif]
#
# The race is condition (0.3 m/s cross-current, slow agent at the field's 25th pace
# percentile, 10 field swimmers) from the main comparison, replayed with the same seed and
# random streams, so it is exactly the race in results/comparison.csv. The default seed 4
# is a showcase rather than a typical race: POMCPOW wins clearly (1108 s against the
# baseline's 1189 s in the v4 comparison), with 29 sights and only a brief draft.
#
# Left panel: the whole course. POMCPOW's agent (vermillion) with its belief about its own
#   position (vermillion dots: particles), the field (sky blue), and the tuned
#   sight-every-N baseline swimming the same race (grey, dashed, "ghost" at the same race
#   time). Arrows: the true current (grey) and POMCPOW's believed current (vermillion).
# Right panel: a 30 m window following the agent: swimmers as stick figures (hollow head =
#   sighting), drafting pairs (bluish-green rings), the belief particles relative to the true
#   position, and the buoy (or an arrow to it).

ENV["GKSwstype"] = "100"     # render off-screen: no GR window pops up
using OpenWaterPOMDP, POMDPs, POMDPTools, ParticleFilters, CSV, DataFrames, Plots, Random, Printf
const O = OpenWaterPOMDP

const SEED = parse(Int, get(ARGS, 1, "4"))
const OUT = get(ARGS, 2, joinpath(@__DIR__, "..", "docs", "figures", "demo.gif"))
const COND = RaceCondition(0.3, 25, 10)
const N_CLOUD = 150            # belief particles drawn per frame

p = condition_params(COND)
best = CSV.read(joinpath(@__DIR__, "..", "results", "best_baselines.csv"), DataFrame)
N_base = only(best[(best.current .== COND.current) .& (best.pace_pct .== COND.pace_pct) .&
                   (best.K .== COND.K) .& (best.family .== "baseline"), :N])

# --- replay POMCPOW exactly as in the comparison, recording its belief -------------------
spec = POMCPOWSpec(tree_queries = 300)
m = SwimPOMDP(p)
s0 = rand(O.job_rng(SEED, :init), initialstate(SwimMDP(p)))
planner = pomcpow_planner(m; spec.tree_queries, spec.max_time, spec.max_depth, spec.c,
                          spec.sight_prob, spec.follow_prob, spec.obs_bins,
                          spec.k_observation, spec.alpha_observation, spec.final, spec.first_aim,
                          spec.shaped, spec.rollout_steps, spec.turn_mode,
                          rng = O.job_rng(SEED, :planner))
up = belief_updater(m; n = spec.n_particles, rng = O.job_rng(SEED, :filter))
b = initialize_belief(up, initial_belief(m, s0, spec.n_particles, O.job_rng(SEED, :belief)))
sim_rng, vis_rng = O.job_rng(SEED, :sim), MersenneTwister(0)   # the visual draws don't touch the race

cloud(b) = [(agent(q).x, agent(q).y) for q in (rand(vis_rng, b) for _ in 1:N_CLOUD)]
function mean_current(b)
    ws = weights(b); W = sum(ws)
    return (sum(w * q.c[1] for (q, w) in zip(particles(b), ws)) / W,
            sum(w * q.c[2] for (q, w) in zip(particles(b), ws)) / W)
end

states, acts, clouds, currents = [s0], SwimAction[], [cloud(b)], [mean_current(b)]
let s = s0, b = b
    while !isterminal(m, s)
        a = action(planner, b)
        s, o, r = @gen(:sp, :o, :r)(m, s, a, sim_rng)
        b = update(up, b, a, o)
        push!(states, s); push!(acts, a); push!(clouds, cloud(b)); push!(currents, mean_current(b))
    end
end

# --- the baseline on the same race (ghost) -----------------------------------------------
ghost = O.simulate_spec(BaselineSpec(N_base, false), p, s0, SEED)
gt = [g.t for g in ghost.states]
gx, gy = [agent(g).x for g in ghost.states], [agent(g).y for g in ghost.states]
ghost_index(t) = something(findlast(<=(t), gt), 1)

n, N = length(states), length(s0.swimmers)
X = [states[k].swimmers[i].x for k in 1:n, i in 1:N]
Y = [states[k].swimmers[i].y for k in 1:n, i in 1:N]
t_pomcpow, t_ghost = states[end].t, ghost.states[end].t
@printf("seed %d: POMCPOW %.1f s (%d sights, %.0f s drafting); baseline sight%d %.1f s\n", SEED,
        t_pomcpow, count(a -> a.sight, acts),
        sum(states[k+1].t - states[k].t for k in 1:n-1 if following(agent(states[k])); init = 0.0),
        N_base, t_ghost)

# colours match the figures (analysis/style.jl, Okabe–Ito): POMCPOW vermillion, the
# baseline grey, the buoy yellow; the field sky blue and drafting rings bluish green
const AGENT_COLOR = colorant"#D55E00"
const FIELD_COLOR = colorant"#56B4E9"
const GHOST_COLOR = colorant"#8C8C8C"
const BUOY_COLOR = colorant"#F0E442"
const DRAFT_COLOR = colorant"#009E73"
ylo, yhi = extrema([Y[:]; gy])
pad = 0.1 * max(yhi - ylo, 50)

function current_arrows!(plt, k)
    scale = 0.35 * (yhi - ylo + 2pad)                       # length of a 1 m/s arrow
    ox, oy = p.L - 420, yhi + pad * 0.6
    for (c, col, lab, dy) in ((s0.c, :gray30, "true current", 0.0),
                              (currents[k], AGENT_COLOR, "believed", -0.16 * (yhi - ylo + 2pad)))
        # x is stretched ×4 so the arrow's direction reads correctly on the squashed y-axis
        plot!(plt, [ox, ox + scale * c[1] * 4], [oy + dy, oy + dy + scale * c[2]], arrow = true, color = col, lw = 2)
        annotate!(plt, ox + 110, oy + dy + 0.5 * scale * c[2], text(@sprintf("%s %.2f m/s", lab, hypot(c...)), 8, :left, col))
    end
end

function course_panel(k)
    t = states[k].t
    plt = plot(xlims = (-30, p.L + 50), ylims = (ylo - pad, yhi + pad), legend = false,
               xlabel = "x (m)", ylabel = "y (m)", grid = false, titlefontsize = 10,
               title = "POMCPOW (vermillion) vs tuned sight-every-$N_base baseline (grey ghost)")
    for i in N:-1:2
        plot!(plt, X[1:k, i], Y[1:k, i], color = FIELD_COLOR, lw = 1, alpha = 0.35)
    end
    g = ghost_index(t)
    plot!(plt, gx[1:g], gy[1:g], color = GHOST_COLOR, lw = 2, ls = :dash)
    plot!(plt, X[1:k, AGENT], Y[1:k, AGENT], color = AGENT_COLOR, lw = 2.5)
    scatter!(plt, first.(clouds[k]), last.(clouds[k]), color = AGENT_COLOR, ms = 1.5, msw = 0, alpha = 0.35)
    scatter!(plt, X[k, 2:end], Y[k, 2:end], color = FIELD_COLOR, ms = 3, msw = 0)
    scatter!(plt, [gx[g]], [gy[g]], color = GHOST_COLOR, ms = 5, msw = 0)
    scatter!(plt, [X[k, AGENT]], [Y[k, AGENT]], color = AGENT_COLOR, ms = 5, msw = 0)
    scatter!(plt, [p.L], [0.0], color = BUOY_COLOR, msc = :black, ms = 9, marker = :circle)
    current_arrows!(plt, k)
    k == n && annotate!(plt, 30, ylo - pad * 0.4,
                        text(@sprintf("finish: POMCPOW %.0f s, baseline %.0f s", t_pomcpow, t_ghost), 9, :left, :black))
    return plt
end

const BODY = 2.0          # drawn body length, m (a little larger than life so it reads)

"""
Top-down stick figure with its head at (x, y), pointing along heading ψ.
Swimming: freestyle arms, one reaching forward and one pulling back, alternating with
`phase`. Sighting (`paused`): head up (hollow) and both arms sculling out to the sides.
"""
function stick_figure!(plt, x, y, ψ, paused, color; phase = 0.0, scale = BODY, lw = 2)
    u = (cos(ψ), sin(ψ))                       # forward
    v = (-u[2], u[1])                          # to the swimmer's left
    pt(f, l) = (x + scale * (f * u[1] + l * v[1]), y + scale * (f * u[2] + l * v[2]))
    segs = Tuple{Float64,Float64}[]
    seg!(a, b) = append!(segs, [pt(a...), pt(b...), (NaN, NaN)])
    seg!((-0.12, 0.0), (-0.65, 0.0))           # body: neck to hips
    seg!((-0.20, 0.16), (-0.20, -0.16))        # shoulders
    if paused
        seg!((-0.20, 0.16), (0.05, 0.42))      # arms sculling out to the sides
        seg!((-0.20, -0.16), (0.05, -0.42))
    else
        reach = 0.38 * cos(phase)              # freestyle: arms alternate
        seg!((-0.20, 0.16), (-0.20 + reach, 0.20))
        seg!((-0.20, -0.16), (-0.20 - reach, -0.20))
    end
    kick = 0.04 * sin(3phase)                  # flutter kick
    seg!((-0.65, 0.07), (-1.0, 0.10 + kick))
    seg!((-0.65, -0.07), (-1.0, -0.10 - kick))
    plot!(plt, first.(segs), last.(segs), color = color, lw = lw)
    θ = range(0, 2π, length = 16)               # head
    r = 0.1 * scale
    plot!(plt, Shape(x .+ r .* cos.(θ), y .+ r .* sin.(θ)),
          color = paused ? :white : color, linecolor = color, lw = lw)
    return plt
end

"""
Where to draw each swimmer in the close-up. A real draft gap (≥ 0.5 m) is shorter than a
drawn body, so followers are drawn behind their leader's feet: one body length plus the
actual gap behind the leader's drawn position. Everyone else is drawn where they are.
"""
function drawn_positions(s)
    pos = Dict{Int,Tuple{Float64,Float64}}()
    function place(i)
        haskey(pos, i) && return pos[i]
        sw = s.swimmers[i]
        if following(sw)
            l = s.swimmers[sw.leader]
            lx, ly = place(sw.leader)
            d = BODY + sw.gap
            pos[i] = (lx - d * cos(l.ψ), ly - d * sin(l.ψ))
        else
            pos[i] = (sw.x, sw.y)
        end
    end
    foreach(place, eachindex(s.swimmers))
    return pos
end

function ring!(plt, x, y, r)
    θ = range(0, 2π, length = 32)
    plot!(plt, x .+ r .* cos.(θ), y .+ r .* sin.(θ), color = DRAFT_COLOR, lw = 2.5)
end

"""Buoy in the close-up: drawn to scale when in view, otherwise an arrow at the edge."""
function buoy_marker!(plt, bx, by, w)
    if max(abs(bx), abs(by)) < w
        θ = range(0, 2π, length = 32)
        r = p.finish_radius
        plot!(plt, Shape(bx .+ r .* cos.(θ), by .+ r .* sin.(θ)), color = BUOY_COLOR,
              linecolor = :black, fillalpha = 0.35, lw = 2)
        scatter!(plt, [bx], [by], color = BUOY_COLOR, msc = :black, ms = 8)
    else
        d = (bx, by) ./ hypot(bx, by)
        e = d .* (0.88w / max(abs(d[1]), abs(d[2])))   # point on the edge of the view
        plot!(plt, [e[1] - 3d[1], e[1]], [e[2] - 3d[2], e[2]], arrow = arrow(:closed, :head, 1.2, 1.2),
              color = :black, lw = 3)
        annotate!(plt, e[1] - 5.5d[1], e[2] - 5.5d[2],
                  text(@sprintf("buoy %.0f m", hypot(bx, by)), 8, :black))
    end
end

function closeup_panel(k)
    s = states[k]
    ax, ay = X[k, AGENT], Y[k, AGENT]
    w = 15.0
    plt = plot(xlims = (-w, w), ylims = (-w, w), aspect_ratio = :equal, legend = false,
               grid = false, xticks = -15:5:15, yticks = -15:5:15,
               xlabel = "x from agent (m)", ylabel = "y from agent (m)")
    cx, cy = first.(clouds[k]) .- ax, last.(clouds[k]) .- ay   # belief, relative to the truth
    inside = (abs.(cx) .< w) .& (abs.(cy) .< w)
    scatter!(plt, cx[inside], cy[inside], color = AGENT_COLOR, ms = 2, msw = 0, alpha = 0.35)
    lo = max(1, k - 15)
    for i in 1:N                                       # short trails
        plot!(plt, X[lo:k, i] .- ax, Y[lo:k, i] .- ay, color = i == AGENT ? AGENT_COLOR : FIELD_COLOR,
              alpha = 0.35, lw = 1)
    end
    buoy_marker!(plt, p.L - ax, -ay, w)
    pos = drawn_positions(s)
    for (i, sw) in enumerate(s.swimmers)
        sw.finished && continue
        x, y = pos[i] .- (ax, ay)
        if following(sw)                               # drafting: green ring around the pair
            l = s.swimmers[sw.leader]
            lx, ly = pos[sw.leader] .- (ax, ay)
            mx, my = (x + lx) / 2 - 0.5BODY * cos(l.ψ), (y + ly) / 2 - 0.5BODY * sin(l.ψ)
            ring!(plt, mx, my, 0.5 * hypot(lx - x, ly - y) + 0.9BODY)
        end
        stick_figure!(plt, x, y, sw.ψ, pausing(sw), i == AGENT ? AGENT_COLOR : FIELD_COLOR;
                      phase = 2π * s.t / p.τ0 + i, lw = i == AGENT ? 2.5 : 1.8)
    end
    a = agent(s)
    status = following(a) ? "drafting" : "solo"
    k > 1 && acts[k-1].sight && (status *= ", sighted")
    out = sum(hypot(x, y) > w for (x, y) in zip(cx, cy))
    title!(plt, @sprintf("t = %.0f s   %.0f m to go   %s%s", s.t, dist_to_buoy(p, a.x, a.y), status,
                         out > 0 ? @sprintf("   (%d%% of belief off-screen)", round(Int, 100out / N_CLOUD)) : ""),
           titlefontsize = 10, titlelocation = :left)
    return plt
end

anim = @animate for k in 1:n
    plot(course_panel(k), closeup_panel(k), layout = grid(1, 2, widths = [0.6, 0.4]),
         size = (1300, 580), left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
end
mkpath(dirname(OUT))
gif(anim, OUT, fps = 20)
