# dynamics.jl
#
# Motion of a single solo swimmer over one short segment, plus geometry helpers.
# A swimmer is either swimming (v along ψ, plus current; heading drifts with bias and
# noise) or pausing to sight (current only, no heading drift). Both get position noise.
# Noise is scaled by segment length, so splitting a step into segments is exact.

wrap(ψ) = rem2pi(ψ, RoundNearest)

buoy(p::SwimParams) = SVector(p.L, 0.0)
bearing_to_buoy(p::SwimParams, x, y) = atan(-y, p.L - x)
dist_to_buoy(p::SwimParams, x, y) = hypot(p.L - x, y)

clamp_turn(p::SwimParams, δ) = clamp(δ, -p.δmax, p.δmax)

"""
    move_solo(p, sw, c, h, rng) -> (swimmer, through_water_distance)

Advance a solo swimmer by h seconds. The displacement uses the heading at the start of
the segment; heading drift is applied at the end (Euler step).
"""
function move_solo(p::SwimParams, sw::Swimmer, c::SVector{2,Float64}, h::Float64, rng::AbstractRNG)
    swimming = !pausing(sw)
    a = swimming ? sw.v * h : 0.0
    sq = sqrt(h)
    x = sw.x + a * cos(sw.ψ) + c[1] * h + p.σw * sq * randn(rng)
    y = sw.y + a * sin(sw.ψ) + c[2] * h + p.σw * sq * randn(rng)
    ψ = swimming ? wrap(sw.ψ + sw.b * h + p.σψ * sq * randn(rng)) : sw.ψ
    return setproperties(sw, (x = x, y = y, ψ = ψ)), a
end

"""
    finish_fraction(p, x0, y0, x1, y1)

Fraction s ∈ [0, 1] along the segment (x0, y0) → (x1, y1) at which a swimmer first comes
within the finish radius of the buoy, or -1.0 if it doesn't.
"""
function finish_fraction(p::SwimParams, x0, y0, x1, y1)
    r = p.finish_radius
    fx, fy = x0 - p.L, y0          # start relative to the buoy
    dx, dy = x1 - x0, y1 - y0
    c0 = fx^2 + fy^2 - r^2
    c0 <= 0 && return 0.0
    a = dx^2 + dy^2
    a == 0 && return -1.0
    b = 2 * (fx * dx + fy * dy)
    disc = b^2 - 4a * c0
    disc < 0 && return -1.0
    s = (-b - sqrt(disc)) / (2a)
    return 0.0 <= s <= 1.0 ? s : -1.0
end

"""
    compensating_aim(p, x, y, v, c) -> (heading, ground_speed)

Heading that cancels the cross-track part of current `c`, so that swimming at speed `v`
carries a swimmer at (x, y) straight at the buoy, and the resulting speed over ground.
If the cross-track current is faster than `v`, it heads straight into it (ground speed
toward the buoy is then just the along-track current, possibly ≤ 0).
"""
function compensating_aim(p::SwimParams, x, y, v, c)
    ex, ey = p.L - x, -y
    d = hypot(ex, ey)
    d > 0 || return 0.0, v
    ex, ey = ex / d, ey / d
    ca = c[1] * ex + c[2] * ey                     # along-track current
    cpx, cpy = c[1] - ca * ex, c[2] - ca * ey      # cross-track current
    cp = hypot(cpx, cpy)
    cp >= v && return atan(-cpy, -cpx), ca
    sa = sqrt(v^2 - cp^2)                          # swimming speed left for progress
    return atan(sa * ey - cpy, sa * ex - cpx), sa + ca
end

compensating_heading(p::SwimParams, s) =
    (a = s.swimmers[1]; first(compensating_aim(p, a.x, a.y, a.v, s.c)))

"""
    time_to_go(p, s)

Closed-form estimate of the agent's remaining race time from true state `s`: distance to
the buoy over the ground speed of the current-compensating aim. Optimistic: it ignores
sighting costs and heading noise.
"""
function time_to_go(p::SwimParams, s)
    a = s.swimmers[1]
    d = max(dist_to_buoy(p, a.x, a.y) - p.finish_radius, 0.0)
    _, g = compensating_aim(p, a.x, a.y, a.v, s.c)
    return d / max(g, 0.05)
end

"""
    pursuit_time(p, x, y, u, c)

Time for a swimmer at (x, y) that keeps re-aiming at the buoy, swimming at effective
speed `u` through current `c`, to reach the finish radius: a pursuit curve, which takes
d·w / (w² − c⊥²) for along-track speed w = u + c∥ and cross-track current c⊥.
"""
function pursuit_time(p::SwimParams, x, y, u, c)
    dc = dist_to_buoy(p, x, y)
    d = max(dc - p.finish_radius, 0.0)
    d > 0 || return 0.0
    ex, ey = (p.L - x) / dc, -y / dc
    ca = c[1] * ex + c[2] * ey
    cp = abs(c[2] * ex - c[1] * ey)
    w = u + ca
    w > cp + 0.05 || return d / 0.05
    return d * w / (w^2 - cp^2)
end

"""Average forward speed of a swimmer at pace `v` that pauses τκ to sight every `sight_every` cycles."""
sighting_speed(p::SwimParams, v, sight_every) = v * p.τ0 / (p.τ0 + p.τκ / sight_every)

"""Average forward speed of a field swimmer, including its own sight pauses."""
field_speed(p::SwimParams, sw) =
    isfinite(sw.sight_period) ? sw.v * sw.sight_period / (sw.sight_period + p.τκ) : sw.v

"""
    time_to_go_naive(p, s; sight_every = 5)

Closed-form remaining time for an agent that does *not* know the current: it re-aims at
the buoy (`pursuit_time`) and pays a sight every `sight_every` cycles.
"""
function time_to_go_naive(p::SwimParams, s; sight_every::Int = 5)
    a = s.swimmers[1]
    return pursuit_time(p, a.x, a.y, sighting_speed(p, a.v, sight_every), s.c)
end

"""
    solo_time(p, x, y, v, c, ĉ, sight_every)

Remaining time for a swimmer at (x, y), pace `v`, in current `c`, that aims to cancel an
*estimated* current `ĉ` and re-aims at every sight, one every `sight_every` cycles. The
part of the current it has compensated for leaves it heading straight at the buoy at
the compensated ground speed; the rest, c − ĉ, pushes it off line and makes the path a
pursuit curve. ĉ = 0 gives naive pursuit (`time_to_go_naive`); ĉ = c, a straight line.
"""
function solo_time(p::SwimParams, x, y, v, c, ĉ, sight_every::Real)
    _, g = compensating_aim(p, x, y, sighting_speed(p, v, sight_every), ĉ)
    return pursuit_time(p, x, y, g, c - ĉ)
end

"""
    time_to_go_draft(p, s; informed = false, sight_every = 5, ĉ = 0, solo = nothing)

Closed-form remaining time if the agent stays on its leader's feet from state `s`, or
`Inf` if it isn't following. A follower moves at min(leader speed, (1+β)v) and doesn't
sight. The leader is a field swimmer, so it re-aims at the buoy without compensating for
the current, and the follower inherits that line.
- If the agent can hold the leader ((1+β)v ≥ leader speed, sight pauses included), the
  agent finishes with the leader: the leader's own pursuit time, plus the gap.
- Otherwise the gap opens at (leader speed − (1+β)v) and the draft breaks after
  (g_max − gap) / (that rate) seconds. The agent then swims solo for the rest
  (`solo_time`): compensating for an estimated current `ĉ` and sighting every
  `sight_every` cycles (ĉ = 0: naive re-aiming), or (`informed = true`, for the oracle)
  with the current-compensating aim and no sights, or as `solo(x, y)`, the remaining
  time from the point (x, y) where the draft breaks, if given.
"""
function time_to_go_draft(p::SwimParams, s; informed::Bool = false, sight_every::Real = 5,
                          ĉ = SVector(0.0, 0.0), solo = nothing)
    a = s.swimmers[1]
    following(a) || return Inf
    l = s.swimmers[a.leader]
    v_lead = field_speed(p, l)
    v_hold = (1 + p.β) * a.v
    v_hold >= v_lead && return pursuit_time(p, l.x, l.y, v_lead, s.c) + a.gap / v_lead
    t_hold = max(p.g_max - a.gap, 0.0) / (v_lead - v_hold)
    t_all = pursuit_time(p, a.x, a.y, v_hold, s.c)   # if the draft lasted to the finish
    t_all <= t_hold && return t_all
    f = 1 - t_hold / t_all                           # distance fraction left after the draft
    x, y = p.L - (p.L - a.x) * f, a.y * f
    solo === nothing || return t_hold + solo(x, y)
    if informed
        _, g = compensating_aim(p, x, y, a.v, s.c)
        return t_hold + max(dist_to_buoy(p, x, y) - p.finish_radius, 0.0) / max(g, 0.05)
    end
    return t_hold + solo_time(p, x, y, a.v, s.c, ĉ, sight_every)
end
