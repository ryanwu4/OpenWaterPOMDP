# observation.jl
#
# The observation model: what the agent sees at the end of each cycle (see `SwimObs`).
#   - when it sights: the buoy's bearing relative to its own heading (noise σo), a rough
#     distance to it (log-normal, ~σ_range relative error), and its lateral offset from
#     the start–buoy line, from lining the buoy up with a landmark behind it (noise
#     σ_offset). The offset is what makes the cross-current observable: without it, the
#     current shows only as a slow drift in bearing, ~0.1° between sights far out.
#   - every cycle: two draft-status flags (following; leader in reach), each reported
#     wrongly with probability draft_flip
# Nothing else about the field is observed. The agent's own heading is hidden.
#
# `observation(m, a, sp)` returns a `SwimObsDist`, which supports `rand` and `pdf`
# (particle filters and POMCPOW weight particles by pdf). Flags are never exactly
# certain, so a particle that disagrees with an observation keeps a small weight.
# Observations without a sight carry bearing = range = offset = 0.0, so identical ones
# compare equal and POMCPOW reuses tree branches.
#
# Optional bins (used only inside the planner): a sighted bearing is rounded to a
# multiple of `bearing_bin`, log-distance to a multiple of `range_bin` and the offset to
# a multiple of `offset_bin`, and `pdf` returns the probability of the whole bin. Without bins every sight is unique, so each
# sight branch in POMCPOW's tree holds 1–2 particles and plans as if it knew the current
# exactly; with bins, repeated sights share branches and particles keep their spread.

"""Relative bearing of the buoy from the agent's heading, in (−π, π]."""
relative_bearing(p::SwimParams, sw::Swimmer) = wrap(bearing_to_buoy(p, sw.x, sw.y) - sw.ψ)

"""Whether the agent is following, or could start following someone right now."""
leader_in_reach(p::SwimParams, s::SwimState) = following(agent(s)) || nearest_leader(p, s) != 0

"""
Distribution over `SwimObs` given the true next state: the true relative bearing (used
only if `sighted`) and the true draft flags.
"""
struct SwimObsDist
    sighted::Bool
    bearing::Float64
    range::Float64
    offset::Float64
    following::Bool
    in_reach::Bool
    σ::Float64
    σ_range::Float64
    σ_offset::Float64
    flip::Float64
    bearing_bin::Float64       # 0 = exact
    range_bin::Float64         # bin width in log-distance; 0 = exact
    offset_bin::Float64        # m; 0 = exact
end

function SwimObsDist(p::SwimParams, a::SwimAction, sp::SwimState, bins = (0.0, 0.0, 0.0))
    ag = agent(sp)
    d = max(dist_to_buoy(p, ag.x, ag.y), 0.1)
    return SwimObsDist(a.sight, relative_bearing(p, ag), d, ag.y, following(ag),
                       leader_in_reach(p, sp), p.σo, p.σ_range, p.σ_offset, p.draft_flip,
                       bins[1], bins[2], bins[3])
end

"""Probability that N(e, σ²) — an error of `e` from the bin center — falls in a bin of width Δ."""
function bin_mass(e, σ, Δ)
    z1, z2 = (e - Δ / 2) / σ, (e + Δ / 2) / σ
    (z1 > 6 || z2 < -6) && return Δ / σ * exp(-0.5 * (e / σ)^2) / sqrt(2π)   # far tail: avoid underflow
    return cdf(Normal(), z2) - cdf(Normal(), z1)
end

function Base.rand(rng::AbstractRNG, sd::Random.SamplerTrivial{SwimObsDist})
    d = sd[]
    bearing = d.sighted ? wrap(d.bearing + d.σ * randn(rng)) : 0.0
    range = d.sighted ? d.range * exp(d.σ_range * randn(rng)) : 0.0
    offset = d.sighted ? d.offset + d.σ_offset * randn(rng) : 0.0
    if d.sighted && d.offset_bin > 0
        offset = round(offset / d.offset_bin) * d.offset_bin
    end
    if d.sighted && d.bearing_bin > 0
        bearing = wrap(round(bearing / d.bearing_bin) * d.bearing_bin)
    end
    if d.sighted && d.range_bin > 0
        range = exp(round(log(range) / d.range_bin) * d.range_bin)
    end
    fol = rand(rng) < d.flip ? !d.following : d.following
    reach = rand(rng) < d.flip ? !d.in_reach : d.in_reach
    return SwimObs(d.sighted, bearing, range, offset, fol, reach)
end

function POMDPs.pdf(d::SwimObsDist, o::SwimObs)
    o.sighted == d.sighted || return 0.0
    w = (o.following == d.following ? 1 - d.flip : d.flip) *
        (o.in_reach == d.in_reach ? 1 - d.flip : d.flip)
    d.sighted || return w
    o.range > 0 || return 0.0
    e = wrap(o.bearing - d.bearing)                   # wrapped error; σ ≪ π
    lr = log(o.range / d.range)                       # log-normal range error
    pb = d.bearing_bin > 0 ? bin_mass(e, d.σ, d.bearing_bin) :
         exp(-0.5 * (e / d.σ)^2) / (sqrt(2π) * d.σ)
    pr = d.range_bin > 0 ? bin_mass(lr, d.σ_range, d.range_bin) :
         exp(-0.5 * (lr / d.σ_range)^2) / (sqrt(2π) * d.σ_range * o.range)
    eo = o.offset - d.offset
    po = d.offset_bin > 0 ? bin_mass(eo, d.σ_offset, d.offset_bin) :
         exp(-0.5 * (eo / d.σ_offset)^2) / (sqrt(2π) * d.σ_offset)
    return w * pb * pr * po
end

POMDPs.support(d::SwimObsDist) = throw(ArgumentError("SwimObsDist has continuous support"))
