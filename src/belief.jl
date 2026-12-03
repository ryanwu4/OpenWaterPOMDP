# belief.jl
#
# The agent's belief over the hidden state, as particles that are full race states
# (ParticleFilters.jl bootstrap filter):
#   - initial belief: the agent knows its start position and its pace; its initial
#     heading ("aimed at the buoy" plus aim error), its heading bias, the current and
#     everything about the field are drawn from the priors
#   - updater (`SwimFilter`): a particle filter using the true transition and the
#     SwimObsDist likelihood, with two refinements that keep it able to follow the real
#     race (docs/pomdp_v1.md §2):
#       - draft releases as a switching variable: besides the releases its imagined field
#         explains, a draft can end for reasons the filter doesn't model (rate ε per
#         cycle), and whether each particle's draft ended is drawn from its posterior
#         given the "following" flag
#       - the agent's heading drift by sufficient statistics (`SwimBelief`): each
#         particle redraws it from its exact posterior given its own heading path
#   - safeguards against particle collapse (see `Rejuvenation`): Liu–West rejuvenation
#     of the current after each sight, likelihood tempering so no single observation
#     leaves fewer than 10% effective particles, spread-scaled jitter after a collapse,
#     and extra heading spread when a particle's draft ends
#   - recovery when the belief has lost the agent (`reseed_near_buoy`)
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
    Rejuvenation(; a = 0.98, pos = 0.2, ψ = 0.5°, min_ess = 0.1, floor_pos = 1.0,
                 floor_ψ = 1°, release_pos = 1.0, release_ψ = 5°)

How the filter keeps its particle set from collapsing.
- After each sight: the current, a static unknown, uses the Liu–West shrinkage kernel.
  Each particle moves toward the weighted mean by a factor `a` and gets Gaussian jitter
  of size sqrt(1 − a²)·(weighted std), which keeps the mean and spread of the set
  unchanged while restoring diversity. Position and heading get small jitter (`pos`,
  `ψ`). (The agent's heading drift, the other static unknown, doesn't need this: it is
  redrawn from its exact posterior every step, see `SwimBelief`.)
- Tempering: if an observation would leave an effective sample size below `min_ess`·n,
  its likelihood is tempered (raised to a power α < 1) just enough to keep that many
  effective particles. A surprising observation then moves the belief part of the way
  instead of collapsing it onto a few particles, which can be confidently wrong.
- After a collapse (tempering was needed), position and heading get jitter scaled to
  the belief's own spread, but at least `floor_pos` and `floor_ψ`.
- When a particle's draft ends: its heading followed an imagined leader (the field
  isn't observed), so it gets extra heading and position jitter (`release_ψ`,
  `release_pos`), as part of that step's transition (before it is weighted).
"""
@with_kw struct Rejuvenation
    a::Float64 = 0.98                  # Liu–West shrinkage for the current
    pos::Float64 = 0.2                 # m, after each sight
    ψ::Float64 = deg2rad(0.5)          # rad, after each sight
    min_ess::Float64 = 0.1             # fraction of particles kept effective by tempering
    floor_pos::Float64 = 1.0           # m, minimum jitter after a collapse
    floor_ψ::Float64 = deg2rad(1.0)    # rad, minimum jitter after a collapse
    release_pos::Float64 = 1.0         # m, when a particle's draft ends
    release_ψ::Float64 = deg2rad(5.0)  # rad, when a particle's draft ends
end

# weighted mean and std of f over a particle set
function wmoments(f, ps, ws)
    W = sum(ws)
    μ = sum(w * f(s) for (s, w) in zip(ps, ws)) / W
    σ = sqrt(max(0.0, sum(w * (f(s) - μ)^2 for (s, w) in zip(ps, ws)) / W))
    return μ, σ
end

effective_size(ws) = (W = sum(ws); W > 0 ? W^2 / sum(abs2, ws) : 0.0)

"""
    temper(w0, L, target)

Posterior weights w0 .* L.^α with the largest α ∈ [0, 1] whose effective sample size is
at least `target` (α = 1 when the full update already keeps that many). Particles with
zero likelihood stay at zero. Returns the weights and α.
"""
function temper(w0, L, target)
    w = w0 .* L
    effective_size(w) >= target && return w, 1.0
    pos = L .> 0
    any(pos) || return w, 1.0
    m = maximum(log(L[i]) for i in eachindex(L) if pos[i])
    # zero-likelihood particles stay at zero for every α (0·log 0 would give NaN at α = 0)
    tempered(α) = [pos[i] ? w0[i] * exp(α * (log(L[i]) - m)) : 0.0 for i in eachindex(L)]
    lo, hi = 0.0, 1.0                                   # ESS(lo) ≥ target > ESS(hi)
    for _ in 1:30
        mid = (lo + hi) / 2
        effective_size(tempered(mid)) >= target ? (lo = mid) : (hi = mid)
    end
    return tempered(lo), lo
end

function rejuvenate(r::Rejuvenation, ps::AbstractVector{SwimState{N}}, ws, rng::AbstractRNG;
                    collapsed::Bool = false) where {N}
    sum(ws) > 0 || return ps
    μx, σx = wmoments(s -> s.c[1], ps, ws)
    μy, σy = wmoments(s -> s.c[2], ps, ws)
    k = sqrt(1 - r.a^2)
    jpos, jψ = r.pos, r.ψ
    if collapsed                         # jitter scaled to the belief's spread, with floors
        _, sx = wmoments(s -> agent(s).x, ps, ws)
        _, sy = wmoments(s -> agent(s).y, ps, ws)
        ψ̄ = atan(sum(w * sin(agent(s).ψ) for (s, w) in zip(ps, ws)), sum(w * cos(agent(s).ψ) for (s, w) in zip(ps, ws)))
        _, sψ = wmoments(s -> wrap(agent(s).ψ - ψ̄), ps, ws)
        jpos = max(r.floor_pos, k * hypot(sx, sy))
        jψ = max(r.floor_ψ, k * sψ)
    end
    return map(ps) do s
        a = agent(s)
        a = setproperties(a, (x = a.x + jpos * randn(rng), y = a.y + jpos * randn(rng),
                              ψ = wrap(a.ψ + jψ * randn(rng))))
        c = SVector(r.a * s.c[1] + (1 - r.a) * μx + k * σx * randn(rng),
                    r.a * s.c[2] + (1 - r.a) * μy + k * σy * randn(rng))
        SwimState{N}(s.t, c, setindex(s.swimmers, a, AGENT))
    end
end

# extra heading/position jitter for a particle whose draft just ended
function release_jitter(r::Rejuvenation, s::SwimState{N}, rng::AbstractRNG) where {N}
    a = agent(s)
    a = setproperties(a, (x = a.x + r.release_pos * randn(rng), y = a.y + r.release_pos * randn(rng),
                          ψ = wrap(a.ψ + r.release_ψ * randn(rng))))
    return SwimState{N}(s.t, s.c, setindex(s.swimmers, a, AGENT))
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
    # off any leader too: a follower is pinned behind its (imagined) leader every step,
    # which would undo the re-seed at once
    a = setproperties(a, (x = x, y = y, ψ = ψ, finished = false, leader = 0, gap = 0.0))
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
    SwimBelief

The agent's belief: weighted particles (full race states), and for each particle the
sufficient statistics of its own heading path for the agent's heading drift `b`. Acts as
a `WeightedParticleBelief` (`particles`, `weights`, `rand`, ...).

The drift is a static unknown that particle filters handle badly: resampling for
unrelated reasons (a draft flag, a sight) keeps copying a few particles' values, so its
spread shrinks without any information about it, and nothing restores it. (In one race
the belief settled on 0.03 ± 0.01°/s when the truth was −0.35°/s, after a 400 s draft in
which the drift couldn't be observed at all.) Instead, as in Storvik's filter, each
particle redraws `b` every step from its exact posterior given its own heading path.
Over h seconds of solo swimming the model turns the heading by b·h + σψ·√h·ε, so with
the Gaussian prior N(0, σ_bias²) that posterior is Gaussian and depends on two numbers:
H, the solo swimming time, and D, the summed heading change not explained by turns
(`drift_posterior`). Its spread shrinks only as fast as the data allow (≈0.08°/s after
100 s of solo swimming, ≈0.03°/s after 1000 s), stays put while drafting (when the
leader sets the heading), and comes back after any bottleneck.
"""
struct SwimBelief{S} <: AbstractParticleBelief{S}
    pb::WeightedParticleBelief{S}
    drift::Vector{SVector{2,Float64}}     # per particle: (H, D)
end
SwimBelief(ps::AbstractVector, ws::AbstractVector, drift) = SwimBelief(WeightedParticleBelief(ps, ws), drift)

ParticleFilters.n_particles(b::SwimBelief) = ParticleFilters.n_particles(b.pb)
ParticleFilters.particles(b::SwimBelief) = ParticleFilters.particles(b.pb)
ParticleFilters.weights(b::SwimBelief) = ParticleFilters.weights(b.pb)
ParticleFilters.weighted_particles(b::SwimBelief) = ParticleFilters.weighted_particles(b.pb)
ParticleFilters.weight_sum(b::SwimBelief) = ParticleFilters.weight_sum(b.pb)
ParticleFilters.weight(b::SwimBelief, i::Int) = ParticleFilters.weight(b.pb, i)
ParticleFilters.particle(b::SwimBelief, i::Int) = ParticleFilters.particle(b.pb, i)
ParticleFilters.probdict(b::SwimBelief) = ParticleFilters.probdict(b.pb)
Random.rand(rng::AbstractRNG, sp::Random.SamplerTrivial{<:SwimBelief}) = rand(rng, sp[].pb)

"""Mean and std of the agent's heading drift given a particle's (H, D) (see `SwimBelief`)."""
function drift_posterior(p::SwimParams, (H, D))
    p.σ_bias > 0 || return 0.0, 0.0
    p.σψ > 0 || return H > 0 ? (D / H, 0.0) : (0.0, p.σ_bias)
    prec = 1 / p.σ_bias^2 + H / p.σψ^2
    return D / p.σψ^2 / prec, 1 / sqrt(prec)
end

function with_drift(s::SwimState{N}, b::Float64) where {N}
    a = setproperties(agent(s), (b = b,))
    return SwimState{N}(s.t, s.c, setindex(s.swimmers, a, AGENT))
end

# Add one step to a particle's drift statistics, if the agent swam solo through all of it
# (released at the start of the step counts: the turn and the drift then apply).
function add_drift(p::SwimParams, st, s, a::SwimAction, sp)
    (following(agent(s)) && a.follow) && return st       # on the feet at the start
    (following(agent(sp)) || agent(sp).finished) && return st
    h = min(sp.t - s.t, p.τ0)                              # swimming time (a sight pause comes after τ0)
    ψ0 = wrap(agent(s).ψ + clamp_turn(p, a.turn))
    return st + SVector(h, wrap(agent(sp).ψ - ψ0))
end

# low-variance (systematic) resampling: indices of n draws in proportion to the weights
function systematic_resample(ws, n::Int, rng::AbstractRNG)
    W = sum(ws)
    step = W / n
    u = rand(rng) * step
    idx = Vector{Int}(undef, n)
    i, c = 1, ws[1]
    for k in 1:n
        while u > c && i < length(ws)
            i += 1
            c += ws[i]
        end
        idx[k] = i
        u += step
    end
    return idx
end

"""
    belief_updater(m; n = 1000, rejuvenation = Rejuvenation(), release_hazard = 0.003,
                   resample_threshold = 0.9, rng)

The agent's particle filter (`SwimFilter`) for `SwimPOMDP` `m`: `n` particles; the
safeguards in `Rejuvenation`; the lost-agent recovery (`reseed_near_buoy`); resampling
when the effective sample size falls below `resample_threshold`·n.

`release_hazard` (ε) is the filter's one modeling assumption beyond the simulator: per
cycle, the chance that a draft the agent wants to keep ends for reasons the particle's
imagined field doesn't explain. Each particle carries its own imagined field, which the
agent hardly observes, so the real draft can end (its leader starts drafting someone
else; the gap opens while the agent sights behind a fast leader) when no particle's draft
does. A plain bootstrap filter then can't follow: every particle stays locked behind its
imagined leader, the noisy "following" flag can't shift weight between particles that all
disagree with it, and sights can't move particles pinned to their leaders. In the v3
comparison this "phantom draft" lasted up to 254 cycles and caused four of the five
failed races. With ε, whether each particle's draft continues is drawn from its exact
posterior given the flag, q(release) ∝ ε·p(flag | released) against
(1 − ε)·p(flag | following). A release is simulated by rerunning that particle's step with
follow = false, which is what happened to the real, now free, swimmer, and by moving its
leader just out of reach (`leader_out_of_reach`): the leader was further ahead than the
particle thought. (Otherwise the particle would latch straight back on at its next step,
and the "leader in reach" flag couldn't tell it from one still drafting.) The importance
weight is the same for both branches, ε·p(flag | released) + (1 − ε)·p(flag | following),
times the rest of the observation's likelihood. The default is the measured rate at which
the simulator ends drafts the agent wants to keep (one per ~350 cycles, in races with a
field, whether the agent sights every 3 or 15 cycles or never). With 10% flag flips and
no other leader in reach, most of the belief is off the feet two cycles after a real
release; a single false "not following" flag moves well under 1% of it. Only releases
need this: the reverse (a draft starting where the imagined field has no leader in reach)
would need a leader invented in the field, and was never seen to last more than a cycle.
"""
struct SwimFilter{M<:SwimPOMDP,R<:AbstractRNG} <: Updater
    m::M
    n::Int
    rejuvenation::Rejuvenation
    release_hazard::Float64
    resample_threshold::Float64
    rng::R
end
belief_updater(m::SwimPOMDP; n::Integer = 1000, rejuvenation = Rejuvenation(), release_hazard::Real = 0.003,
               resample_threshold::Real = 0.9, rng::AbstractRNG = Random.default_rng()) =
    SwimFilter(m, Int(n), rejuvenation, Float64(release_hazard), Float64(resample_threshold), rng)

POMDPs.initialize_belief(::SwimFilter, b::SwimBelief) = b
function POMDPs.initialize_belief(up::SwimFilter, d::AbstractParticleBelief)
    ps, ws = collect(particles(d)), collect(Float64, weights(d))
    if length(ps) != up.n
        ps, ws = ps[systematic_resample(ws, up.n, up.rng)], ones(up.n)
    end
    return SwimBelief(ps, ws, fill(SVector(0.0, 0.0), length(ps)))
end
POMDPs.initialize_belief(up::SwimFilter, d) =
    initialize_belief(up, ParticleCollection([rand(up.rng, d) for _ in 1:up.n]))

POMDPs.update(up::SwimFilter, b::AbstractParticleBelief, a, o) = update(up, initialize_belief(up, b), a, o)

# A draft the particle's field doesn't explain has ended: its leader j was further ahead
# than the particle thought. Move j forward along its heading until the agent is just
# behind its draft zone (it stays where the observations put it), so it can't latch
# straight back on at its next step; whether it catches up again is up to the two paces.
function leader_out_of_reach(p::SwimParams, s::SwimState{N}, j::Int) where {N}
    l = s.swimmers[j]
    g = zone_gap(p, agent(s), l)
    (l.finished || g === nothing) && return s
    d = p.g_max - g + 1e-6
    l = setproperties(l, (x = l.x + d * cos(l.ψ), y = l.y + d * sin(l.ψ)))
    return SwimState{N}(s.t, s.c, setindex(s.swimmers, l, j))
end

# One particle's transition, with the draft-release proposal, and its importance weight.
# Returns (s′, weight, the action actually simulated).
function propagate(up::SwimFilter, s::SwimState, a::SwimAction, o::SwimObs, rng::AbstractRNG)
    m, p, ε = up.m, up.m.params, up.release_hazard
    sp, _ = step_race(p, s, a, rng)
    w, used, jumped = 1.0, a, false
    if a.follow && following(agent(sp)) && ε > 0
        flag(on_feet) = o.following == on_feet ? 1 - p.draft_flip : p.draft_flip
        keep, rel = (1 - ε) * flag(true), ε * flag(false)
        if rand(rng) * (keep + rel) < rel
            used, jumped = SwimAction(a.sight, a.turn, false), true   # the draft ended at the start of the step
            sp, _ = step_race(p, s, used, rng)
        end
        w = (keep + rel) / flag(following(agent(sp)))
    end
    if following(agent(s)) && !following(agent(sp))    # the draft ended (see `Rejuvenation`)
        sp = release_jitter(up.rejuvenation, sp, rng)
        jumped && (sp = leader_out_of_reach(p, sp, agent(s).leader))
    end
    return sp, w * POMDPs.pdf(observation(m, a, sp), o), used
end

function POMDPs.update(up::SwimFilter, b::SwimBelief, a::SwimAction, o::SwimObs)
    m, p, r, rng, n = up.m, up.m.params, up.rejuvenation, up.rng, up.n
    prior, w0, st0 = collect(particles(b)), collect(Float64, weights(b)), b.drift
    if effective_size(w0) < up.resample_threshold * n
        idx = systematic_resample(w0, n, rng)
        prior, st0, w0 = prior[idx], st0[idx], ones(n)
    end
    ps, L, st = similar(prior), zeros(n), copy(st0)
    any_live = false
    for i in 1:n
        s = prior[i]
        if isterminal(m, s)                  # already finished: kept, with weight 0
            ps[i] = s
            continue
        end
        any_live = true
        μ, σ = drift_posterior(p, st0[i])
        s = with_drift(s, μ + σ * randn(rng))
        ps[i], L[i], used = propagate(up, s, a, o, rng)
        st[i] = add_drift(p, st0[i], s, used, ps[i])
    end
    any_live || error("particle filter update: every particle has already finished")
    # Prior weights times likelihoods, tempered if the observation would collapse the belief.
    ws, α = temper(w0, L, r.min_ess * n)
    collapsed = α < 1
    # The race is still on (we got an observation), so particles in which the agent has
    # finished are wrong. If some particles keep weight, keep the wrong ones as valid
    # unfinished states. If none do (the agent missed the buoy), or a sighted distance is
    # inconsistent with every particle (the belief has lost the agent, e.g. collapsed
    # after a near miss), re-seed every particle from the sight (see `reseed_near_buoy`).
    lost = range_inconsistent(p, ps, o) || sum(ws) <= 0
    if lost || any(s -> agent(s).finished, ps)
        if !lost
            ps = map(unfinish, ps)
        else
            ps = [reseed_near_buoy(p, s, o, rng) for s in ps]
            ws = fill(1.0, length(ps))
        end
    end
    (a.sight || collapsed) && (ps = rejuvenate(r, ps, ws, rng; collapsed))
    return SwimBelief(ps, ws, st)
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
