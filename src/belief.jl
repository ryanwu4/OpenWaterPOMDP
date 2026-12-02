# belief.jl
#
# The agent's belief over the hidden state, as particles that are full race states
# (ParticleFilters.jl bootstrap filter):
#   - initial belief: the agent knows its start position and its pace; its initial
#     heading ("aimed at the buoy" plus aim error), its heading bias, the current and
#     everything about the field are drawn from the priors
#   - updater: bootstrap filter using the true transition and SwimObsDist likelihood
#   - rejuvenation after each sight (Liu–West kernel on the current and heading bias),
#     so particles don't collapse onto a few values
#   - belief summaries used for diagnostics and analysis

"""
    initial_belief(m, s0, n, rng)

`n` particles consistent with what the agent knows at the start of race `s0`: its own
start position and pace. Everything else is sampled from the priors.
"""
function initial_belief(m::SwimProblem{N}, s0::SwimState{N}, n::Integer, rng::AbstractRNG) where {N}
    p = m.params
    ag0 = agent(s0)
    particles = map(1:n) do _
        s = sample_initial_state(p, Val(N), rng)
        a = agent(s)
        ψ = wrap(bearing_to_buoy(p, ag0.x, ag0.y) + p.σψ0 * randn(rng))
        a = setproperties(a, (x = ag0.x, y = ag0.y, ψ = ψ, v = ag0.v))
        SwimState{N}(s.t, s.c, setindex(s.swimmers, a, AGENT))
    end
    return ParticleCollection(particles)
end

"""
Particle rejuvenation applied after each sight, so the particle set doesn't collapse:
- the static unknowns (the current and the agent's heading bias) use the Liu–West
  shrinkage kernel: each particle moves toward the weighted mean by a factor `a` and
  gets Gaussian jitter of size sqrt(1 − a²)·(weighted std). This keeps the mean and
  spread of the particle set unchanged while restoring diversity.
- the agent's position and heading, which already have process noise, get a small
  fixed jitter.
"""
@with_kw struct Roughening
    a::Float64 = 0.98                  # Liu–West shrinkage for current and bias
    pos::Float64 = 0.2                 # m
    ψ::Float64 = deg2rad(0.5)          # rad
end

# weighted mean and std of f over a particle set
function wmoments(f, ps, ws)
    W = sum(ws)
    μ = sum(w * f(s) for (s, w) in zip(ps, ws)) / W
    σ = sqrt(max(0.0, sum(w * (f(s) - μ)^2 for (s, w) in zip(ps, ws)) / W))
    return μ, σ
end

function rejuvenate(r::Roughening, ps::AbstractVector{SwimState{N}}, ws, rng::AbstractRNG) where {N}
    sum(ws) > 0 || return ps
    μx, σx = wmoments(s -> s.c[1], ps, ws)
    μy, σy = wmoments(s -> s.c[2], ps, ws)
    μb, σb = wmoments(s -> agent(s).b, ps, ws)
    k = sqrt(1 - r.a^2)
    return map(ps) do s
        a = agent(s)
        b = r.a * a.b + (1 - r.a) * μb + k * σb * randn(rng)
        a = setproperties(a, (x = a.x + r.pos * randn(rng), y = a.y + r.pos * randn(rng),
                              ψ = wrap(a.ψ + r.ψ * randn(rng)), b = b))
        c = SVector(r.a * s.c[1] + (1 - r.a) * μx + k * σx * randn(rng),
                    r.a * s.c[2] + (1 - r.a) * μy + k * σy * randn(rng))
        SwimState{N}(s.t, c, setindex(s.swimmers, a, AGENT))
    end
end

function unfinish(s::SwimState{N}) where {N}
    a = agent(s)
    a.finished || return s
    return SwimState{N}(s.t, s.c, setindex(s.swimmers, setproperties(a, (finished = false,)), AGENT))
end

"""
    reseed_near_buoy(p, s, o, rng)

Recovery for a belief that has lost the agent. Places the particle's agent near the buoy:
- if it just sighted: at the observed distance (with its noise) and the observed lateral
  offset (with its noise), on the side of the buoy the particle was on, with the
  heading set so the observed relative bearing holds (plus its noise)
- otherwise (everyone wrongly finished): on a ring just outside the finish radius, in
  the particle's direction from the buoy plus a wide spread, heading kept
"""
function reseed_near_buoy(p::SwimParams, s::SwimState{N}, o::SwimObs, rng::AbstractRNG) where {N}
    a = agent(s)
    if o.sighted
        ρ = max(o.range * exp(p.σ_range * randn(rng)), p.finish_radius + 0.5)
        y = clamp(o.offset + p.σ_offset * randn(rng), -ρ, ρ)
        side = a.x <= p.L ? -1.0 : 1.0
        x = p.L + side * sqrt(max(ρ^2 - y^2, 0.0))
        ψ = wrap(bearing_to_buoy(p, x, y) - o.bearing + p.σo * randn(rng))
    else
        θ = atan(a.y, a.x - p.L) + deg2rad(45) * randn(rng)
        ρ = p.finish_radius + 1 + 10rand(rng)
        x, y, ψ = p.L + ρ * cos(θ), ρ * sin(θ), a.ψ
    end
    a = setproperties(a, (x = x, y = y, ψ = ψ, finished = false))
    return SwimState{N}(s.t, s.c, setindex(s.swimmers, a, AGENT))
end

"""
Whether a sighted distance is more than `k` noise-σ away from every particle's. With
k = 5 (a factor of ~2.7 in distance), ordinary noise outliers don't trigger it — a 3σ
threshold re-seeded healthy beliefs several times per race — while a belief that has
truly lost the agent (e.g. collapsed onto the buoy after a near miss, ~10σ) still does.
"""
function range_inconsistent(p::SwimParams, ps, o::SwimObs; k = 5.0)
    o.sighted || return false
    return all(ps) do s
        a = agent(s)
        abs(log(o.range / max(dist_to_buoy(p, a.x, a.y), 0.1))) > k * p.σ_range
    end
end

"""
    belief_updater(m; n = 1000, roughening = Roughening(), rng)

Bootstrap particle filter for `SwimPOMDP` `m`, rejuvenating particles after each sight.
"""
function belief_updater(m::SwimPOMDP; n::Integer = 1000, roughening = Roughening(),
                        rng::AbstractRNG = Random.default_rng())
    p = m.params
    post = function (bp, a, o, b, bb, rng)
        ps, ws = particles(bp), weights(bp)
        # The race is still on (we got an observation), so particles in which the agent
        # has finished are wrong; the reweighter gave them weight 0. If some particles
        # survive, keep the wrong ones as valid unfinished states (they carry no weight).
        # If none survive, the agent has missed the buoy: re-seed every particle on a
        # ring around it (see `reseed_near_buoy`) with equal weights.
        #
        # A sighted distance inconsistent with every particle means the belief has lost
        # the agent (e.g. collapsed after a near miss): re-seed from the sight.
        if any(s -> agent(s).finished, ps) || range_inconsistent(p, ps, o)
            if sum(ws) > 0 && !range_inconsistent(p, ps, o)
                ps = map(unfinish, ps)
            else
                ps = [reseed_near_buoy(p, s, o, rng) for s in ps]
                ws = fill(1.0, length(ps))
            end
        end
        a.sight && (ps = rejuvenate(roughening, ps, ws, rng))
        return (ps === particles(bp) && ws === weights(bp)) ? bp : WeightedParticleBelief(ps, ws)
    end
    return BootstrapFilter(m, n; postprocess = post, rng = rng)
end

"""
    belief_summary(b, s_true)

Weighted mean and standard deviation of the quantities the agent cares about, and their
errors against the true state: the current, the agent's position and its heading.
"""
function belief_summary(b, s_true::SwimState)
    ps, ws = particles(b), weights(b)
    W = sum(ws)
    W > 0 || (ws = ones(length(ps)); W = length(ps))
    wmean(f) = sum(w * f(s) for (s, w) in zip(ps, ws)) / W
    wstd(f, μ) = sqrt(max(0.0, sum(w * (f(s) - μ)^2 for (s, w) in zip(ps, ws)) / W))
    cx, cy = wmean(s -> s.c[1]), wmean(s -> s.c[2])
    x, y = wmean(s -> agent(s).x), wmean(s -> agent(s).y)
    # circular mean of the heading error relative to the truth
    eψ(s) = wrap(agent(s).ψ - agent(s_true).ψ)
    sψ = wmean(s -> sin(eψ(s))); cψ = wmean(s -> cos(eψ(s)))
    a = agent(s_true)
    return (
        current_err = hypot(cx - s_true.c[1], cy - s_true.c[2]),
        current_std = hypot(wstd(s -> s.c[1], cx), wstd(s -> s.c[2], cy)),
        pos_err = hypot(x - a.x, y - a.y),
        pos_std = hypot(wstd(s -> agent(s).x, x), wstd(s -> agent(s).y, y)),
        heading_err = atan(sψ, cψ),
        heading_std = sqrt(max(0.0, -2log(max(hypot(sψ, cψ), 1e-12)))),
    )
end
