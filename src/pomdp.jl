# pomdp.jl
#
# POMDPs.jl problem definitions on top of the simulator core (step_race, advance!).
#   - sample_initial_state: draws the per-race quantities (current, paces, biases, start
#     positions, field sight schedules and draft durations) from the params
#   - SwimMDP: the fully observed problem (used by the oracle, and to test the simulator)
#   - SwimPOMDP: the same transition plus the observation model in observation.jl
# Both implement gen, initialstate, isterminal, discount and actions.

"""
    sample_initial_state(p, Val(N), rng)

A random race start with N = K + 1 swimmers: everyone at x = 0, spread in y, aimed at
the buoy with a small error. The agent is index AGENT.
"""
function sample_initial_state(p::SwimParams, ::Val{N}, rng::AbstractRNG) where {N}
    N == p.K + 1 || throw(ArgumentError("N = $N but params have K = $(p.K)"))
    θ = p.current_dir[1] + (p.current_dir[2] - p.current_dir[1]) * rand(rng)
    p.current_random_side && rand(rng, Bool) && (θ = -θ)
    speed = p.current_speed[1] + (p.current_speed[2] - p.current_speed[1]) * rand(rng)
    c = SVector(speed * cos(θ), speed * sin(θ))
    swimmers = SVector{N,Swimmer}(ntuple(i -> sample_swimmer(p, i, rng), Val(N)))
    return SwimState{N}(0.0, c, swimmers)
end

function sample_swimmer(p::SwimParams, i::Int, rng::AbstractRNG)
    y = p.start_halfwidth * (2rand(rng) - 1)
    ψ = wrap(bearing_to_buoy(p, 0.0, y) + p.σψ0 * randn(rng))
    b = p.σ_bias * randn(rng)
    if i == AGENT
        return Swimmer(0.0, y, ψ, 0, 0.0, 0.0, Inf, Inf, 0.0, false, p.v_agent, b, Inf, Inf)
    end
    v = clamp(p.field_pace_mean + p.field_pace_std * randn(rng), p.field_pace_range...)
    n_strokes = rand(rng, p.sight_strokes[1]:p.sight_strokes[2])
    period = n_strokes / p.strokes_per_cycle * p.τ0
    duration = p.draft_duration[1] + (p.draft_duration[2] - p.draft_duration[1]) * rand(rng)
    return Swimmer(0.0, y, ψ, 0, 0.0, 0.0, period * rand(rng), Inf, 0.0, false,
                   v, b, period, duration)
end

"""
    SwimMDP(params = SwimParams())

Fully observed race: the state includes the current and every swimmer's constants.
"""
struct SwimMDP{N} <: MDP{SwimState{N},SwimAction}
    params::SwimParams
end
SwimMDP(p::SwimParams = SwimParams()) = SwimMDP{p.K + 1}(p)

"""
    RootEstimates(p = SwimParams())

What the planner's real belief says about the hidden quantities that matter for
steering. They are set once per decision from the root belief (`SwimPlanner`,
`set_estimates!`) and then used everywhere in that search, so steering and values deep in
the tree depend only on what the agent believes, never on a node's own particles (which
include the simulated truth):
- `Δ`: the current-compensation angle, compensating minus naive heading correction (rad)
- `b̄`, `σb`: the agent's expected heading drift and the belief's spread about it (rad/s)
- `ĉ`, `σc`: the expected current and the belief's spread about it (m/s, both axes)

They also define POMCPOW's base policy: what its leaf rollouts do (`SwimLeafValue`) and
what its closed-form tail and shaping potential assume (`remaining_time_estimate`). It
steers by Δ and b̄, and sights on a schedule derived from the noise model and σb, σc
(`sight_plan`, `next_sight`): `n_far` cycles apart far from the buoy, and a last straight
leg of at most `t_leg` seconds.

Until set: no current or drift, the prior's spread σ_bias about the drift, none about the
current.
"""
mutable struct RootEstimates
    Δ::Float64
    b̄::Float64
    ĉ::SVector{2,Float64}
    σb::Float64
    σc::Float64
    n_far::Int
    t_leg::Float64
end
function RootEstimates(p::SwimParams = SwimParams())
    n_far, t_leg = sight_plan(p, p.v_agent, p.σ_bias, 0.0)
    return RootEstimates(0.0, 0.0, SVector(0.0, 0.0), p.σ_bias, 0.0, n_far, t_leg)
end

# ---- the base policy's sight schedule, derived from the noise model ------------------
#
# After a sight the swimmer re-aims at the buoy. From then on, t seconds of swimming
# later, its heading is off by the aim error (bearing noise σo), the heading noise (σψ√t)
# and the drift it failed to cancel (σb·t); its position is off line by that heading
# error integrated over the swim, plus position noise (σw√t) and the current it failed to
# compensate (σc·t). A sight costs τκ. Not sighting costs time twice: swimming off line
# loses speed (1 − cos θ ≈ θ²/2), and the offset y makes the way in from the next re-aim
# longer (≈ y²/2d at distance d). Near the buoy the offset also decides whether the swimmer
# ends inside the finish radius or swims past it.

const SIGHT_CONFIDENCE_Z = 1.96   # the base policy plans its buoy approach to hold with 95% probability
const MAX_SIGHT_INTERVAL = 200    # cycles; search bound for the schedule only

"""Variance of the lateral offset (m²) after `t` s of swimming at pace `v` since a re-aim."""
lateral_var(p::SwimParams, v, σb, σc, t) =
    v^2 * (p.σo^2 * t^2 + p.σψ^2 * t^3 / 3 + σb^2 * t^4 / 4) + p.σw^2 * t + σc^2 * t^2

"""
Expected time lost (s) over a leg of `T` s of swimming between two sights, if the next
re-aim happens at distance `d′` from the buoy (`Inf`: far away): the sight's pause, the
speed lost swimming off line, and the longer way in from the offset.
"""
function leg_loss(p::SwimParams, v, σb, σc, T, d′)
    way_in = isfinite(d′) ? lateral_var(p, v, σb, σc, T) / (2 * max(d′, p.finish_radius) * v) : 0.0
    return p.τκ + off_line_loss(p, σb, T) + way_in
end

"""Expected time lost (s) to swimming off line over `T` s since a re-aim: ∫ E[θ(t)²]/2 dt."""
off_line_loss(p::SwimParams, σb, T) = (p.σo^2 * T + p.σψ^2 * T^2 / 2 + σb^2 * T^3 / 3) / 2

"""
    sight_plan(p, v, σb, σc) -> (n_far, t_leg)

The base policy's sight schedule for a swimmer at pace `v` whose belief has spreads `σb`
about its heading drift and `σc` about the current. Nothing in it is tuned; it comes from
the noise model:
- `n_far`: far from the buoy, the number of cycles between sights that loses the least
  time per second swum (`leg_loss`): longer when the drift is well known, since then only
  the heading noise accumulates.
- `t_leg`: the longest straight swim (s) after a sight that still ends within the finish
  radius with 95% probability (the lateral offset's 1.96σ at most the radius).
"""
function sight_plan(p::SwimParams, v, σb, σc)
    n_far = argmin(n -> leg_loss(p, v, σb, σc, n * p.τ0, Inf) / n, 1:MAX_SIGHT_INTERVAL)
    target = (p.finish_radius / SIGHT_CONFIDENCE_Z)^2
    lo, hi = 0.0, 1e4
    for _ in 1:60
        mid = (lo + hi) / 2
        lateral_var(p, v, σb, σc, mid) <= target ? (lo = mid) : (hi = mid)
    end
    return n_far, lo
end

"""
    next_sight(p, est, r̂, v, u) -> cycles

Cycles from a sight that measured distance `r̂` to the base policy's next sight, for a
swimmer at pace `v` approaching the buoy at `u` m/s. The measured distance is off by up
to a factor k = exp(1.96·σ_range) either way (95%).
- If a straight leg of r̂ hits the buoy (r̂ ≤ u·`t_leg`), swim straight in and look again
  only once the swimmer should have arrived even if r̂ was short by the factor k.
- Otherwise the cycles that lose the least time per cycle (`leg_loss`), at most `n_far`,
  and few enough not to pass the start of that last leg even if r̂ was long by k.
"""
function next_sight(p::SwimParams, est::RootEstimates, r̂, v, u)
    u = max(u, 0.1)
    leg = u * est.t_leg
    k = exp(SIGHT_CONFIDENCE_Z * p.σ_range)
    r̂ <= leg && return clamp(ceil(Int, r̂ * k / (u * p.τ0)), 1, est.n_far)
    n_max = clamp(floor(Int, (r̂ / k - leg) / (u * p.τ0)), 1, est.n_far)
    return argmin(n -> leg_loss(p, v, est.σb, est.σc, n * p.τ0, r̂ - n * p.τ0 * u) / n, 1:n_max)
end

"""
    SwimPOMDP(params = SwimParams())

The race as a POMDP: same transition as `SwimMDP`; the agent observes only `SwimObs`
(see observation.jl). `initialstate` is the true race-start distribution; the agent's
initial belief, which conditions on what it knows at the start, is in belief.jl.

Two options exist only for the planner's internal copy (see `pomcpow_planner`); the real
problem, its observations and rewards, and the particle filter keep the defaults:
- `obs_bins = (bearing_bin, log_range_bin, offset_bin)` rounds sighted observations
  to bins (0 means exact)
- `shaped = true` adds potential-based reward shaping, r + Φ(s′) − Φ(s) with
  Φ = −`remaining_time_estimate(p, s, est)` (the closed-form remaining time of the
  planner's base policy, see `RootEstimates`). Over a whole return the shaping telescopes to
  a per-state constant, so the best action is unchanged, but the large differences in
  remaining time between particles no longer swamp the small differences between
  actions. Where POMCPOW stops at its depth limit, Φ is also the value it assumes for
  the rest of the race, so it must describe the same base policy as the leaf rollouts.
"""
struct SwimPOMDP{N} <: POMDP{SwimState{N},SwimAction,SwimObs}
    params::SwimParams
    obs_bins::NTuple{3,Float64}
    shaping::Union{Nothing,RootEstimates}   # base policy whose remaining time is the potential; nothing = unshaped
end
SwimPOMDP(p::SwimParams = SwimParams(); obs_bins = (0.0, 0.0, 0.0), shaped::Bool = false,
          est::RootEstimates = RootEstimates(p)) =
    SwimPOMDP{p.K + 1}(p, Float64.(Tuple(obs_bins)), shaped ? est : nothing)

const SwimProblem{N} = Union{SwimMDP{N},SwimPOMDP{N}}

params(m::SwimProblem) = m.params
n_swimmers(::SwimProblem{N}) where {N} = N

function POMDPs.gen(m::SwimProblem, s::SwimState, a::SwimAction, rng::AbstractRNG)
    sp, r = step_race(m.params, s, a, rng)
    if m isa SwimPOMDP && m.shaping !== nothing   # potential Φ = −(remaining time): r + Φ(s′) − Φ(s)
        r += remaining_time_estimate(m.params, s, m.shaping) - remaining_time_estimate(m.params, sp, m.shaping)
    end
    return (sp = sp, r = r)
end

"""
    schedule_loss(p, est, d, v, u) -> seconds

Expected time the base policy loses to its sight schedule (`next_sight`) on the way in
from a re-aim at distance `d` (m) from the buoy, at pace `v` and speed `u` toward the
buoy: each leg's `leg_loss` (the sight that ends it, the speed lost off line, the longer
way in), then the off-line loss of the last straight leg into the finish radius. It
follows the schedule at the expected distances, so it leaves out the sighting noise and
the rare (5%) miss of the finish radius.
"""
function schedule_loss(p::SwimParams, est::RootEstimates, d, v, u)
    u = max(u, 0.1)
    leg = u * est.t_leg
    r, loss = Float64(d), 0.0
    while r > leg
        T = next_sight(p, est, r, v, u) * p.τ0
        r′ = r - u * T
        loss += leg_loss(p, v, est.σb, est.σc, T, r′)
        r = r′
    end
    return loss + off_line_loss(p, est.σb, max(r - p.finish_radius, 0.0) / u)
end

"""
    solo_tail(p, est, x, y, v, c)

Expected remaining time of the base policy (see `RootEstimates`) swimming solo from a
fresh re-aim at (x, y): the swim itself (`solo_time` with no sight pauses: compensating
for the believed current `est.ĉ`, pushed off line by the rest, c − ĉ) plus what its
sight schedule costs (`schedule_loss`): the same loss model the schedule minimizes.
"""
function solo_tail(p::SwimParams, est::RootEstimates, x, y, v, c)
    _, u = compensating_aim(p, x, y, v, est.ĉ)
    return solo_time(p, x, y, v, c, est.ĉ, Inf) + schedule_loss(p, est, dist_to_buoy(p, x, y), v, u)
end

"""
    remaining_time_estimate(p, s, est = RootEstimates(p))

Closed-form remaining race time of the planner's base policy (see `RootEstimates`) from
`s`, as that policy would swim it: zero at the finish; on a leader's feet, it stays there
(`time_to_go_draft`), and if the draft breaks it sights at once and swims solo; otherwise
it swims solo (`solo_tail`). POMCPOW's leaf tail, where a leaf's rollout stops (see
`leaf_value_observed`), and its shaping potential.
"""
function remaining_time_estimate(p::SwimParams, s::SwimState, est::RootEstimates = RootEstimates(p))
    isterminal_state(p, s) && return 0.0
    a = agent(s)
    following(a) && return time_to_go_draft(p, s; solo = (x, y) -> p.τκ + solo_tail(p, est, x, y, a.v, s.c))
    return solo_tail(p, est, a.x, a.y, a.v, s.c)
end

POMDPs.observation(m::SwimPOMDP, a::SwimAction, sp::SwimState) = SwimObsDist(m.params, a, sp, m.obs_bins)

POMDPs.initialstate(m::SwimProblem{N}) where {N} =
    ImplicitDistribution(rng -> sample_initial_state(m.params, Val(N), rng))
POMDPs.isterminal(m::SwimProblem, s::SwimState) = isterminal_state(m.params, s)
POMDPs.discount(m::SwimProblem) = m.params.discount

"""
The hybrid action space: sight ∈ {0, 1}, turn ∈ [−δmax, δmax], follow ∈ {0, 1}.
`rand` samples uniformly; planners should use their own action samplers.
"""
struct SwimActionSpace
    δmax::Float64
end
POMDPs.actions(m::SwimProblem) = SwimActionSpace(m.params.δmax)

Base.rand(rng::AbstractRNG, sp::Random.SamplerTrivial{SwimActionSpace}) =
    SwimAction(rand(rng, Bool), sp[].δmax * (2rand(rng) - 1), rand(rng, Bool))
