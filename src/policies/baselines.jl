# baselines.jl
#
# Rule-based policies for the agent, as POMDPs.jl Policy types:
#   - sighting: sight every N strokes and re-aim at the buoy
#   - drafting: never, always, or for a fixed duration
# Parameterized (N, duration) so they can be tuned per condition. Also used as
# rollout policies by the planners.

"""
    FieldRulePolicy(p; sight_cycles = 3, draft_duration = 180.0, cooldown = p.draft_cooldown)

The agent following the field's rule:
- sight every `sight_cycles` cycles, then turn toward the buoy bearing on the next cycle
  ("sight now, turn next")
- draft a faster swimmer it comes into contact with for `draft_duration` seconds, then
  swim solo for `cooldown` seconds before drafting again
- no sighting while drafting; sight right after a draft ends

For now it acts on the true state (`SwimMDP`): a sight reveals the exact bearing, and it
knows other swimmers' paces. Once the observation model exists it should act on
observations instead.

Stateful (it remembers its sight schedule and draft timing); use a fresh instance, or
`reset!`, for each race.
"""
mutable struct FieldRulePolicy <: Policy
    p::SwimParams
    sight_cycles::Int
    draft_duration::Float64
    cooldown::Float64
    # memory
    cycles_since_sight::Int
    just_sighted::Bool
    was_following::Bool
    draft_started::Float64
    cooldown_until::Float64
end

function FieldRulePolicy(p::SwimParams; sight_cycles = 3, draft_duration = 180.0,
                         cooldown = p.draft_cooldown)
    return FieldRulePolicy(p, sight_cycles, draft_duration, cooldown, sight_cycles, false,
                           false, -Inf, -Inf)
end

function reset!(pol::FieldRulePolicy)
    pol.cycles_since_sight = pol.sight_cycles
    pol.just_sighted = pol.was_following = false
    pol.draft_started = pol.cooldown_until = -Inf
    return pol
end

"""Whether the leader the agent would be assigned on "follow" is faster than the agent."""
function faster_leader_available(p::SwimParams, s::SwimState)
    j = nearest_leader(p, s)
    return j != 0 && s.swimmers[j].v > agent(s).v
end

function POMDPs.action(pol::FieldRulePolicy, s::SwimState)
    p, ag = pol.p, agent(s)

    # draft bookkeeping: notice drafts starting and ending
    if pol.was_following && !following(ag)
        pol.cooldown_until = s.t + pol.cooldown
        pol.cycles_since_sight = pol.sight_cycles          # sight right away
    elseif !pol.was_following && following(ag)
        pol.draft_started = s.t
    end
    pol.was_following = following(ag)

    follow = following(ag) ? s.t - pol.draft_started < pol.draft_duration :
             s.t >= pol.cooldown_until && faster_leader_available(p, s)
    staying = following(ag) && follow

    turn = pol.just_sighted && !staying ? wrap(bearing_to_buoy(p, ag.x, ag.y) - ag.ψ) : 0.0
    sight = !staying && pol.cycles_since_sight >= pol.sight_cycles

    pol.just_sighted = sight
    pol.cycles_since_sight = sight ? 1 : pol.cycles_since_sight + 1
    return SwimAction(sight, turn, follow)
end

# ---------------------------------------------------------------------------------------
# Observation-based baselines (for SwimPOMDP)

"""
What a baseline remembers: the last observation, how many cycles ago it last sighted,
and how much of its last re-aim turn is still to be made (turns are limited to δmax per
cycle, so a large correction takes several cycles). A deterministic `Updater`
maintains it; no particle filter is needed.
"""
struct BaselineMemory
    last::SwimObs
    since_sight::Int
    pending_turn::Float64
end

struct BaselineUpdater <: Updater end

POMDPs.initialize_belief(::BaselineUpdater, d) =
    BaselineMemory(SwimObs(false, 0.0, 0.0, 0.0, false, false), typemax(Int) ÷ 2, 0.0)

function POMDPs.update(::BaselineUpdater, b::BaselineMemory, a::SwimAction, o::SwimObs)
    pending = o.sighted ? o.bearing : b.pending_turn - a.turn   # a new sight replaces it
    return BaselineMemory(o, a.sight ? 0 : b.since_sight + 1, pending)
end

"""
    SightEveryN(N; draft = false, δmax = deg2rad(30))

The proposal's rule-based swimmer, acting only on observations:
- sight every `N` cycles (the first cycle included); after a sight, turn by the observed
  bearing, i.e. re-aim at the buoy ("sight now, turn next"), spreading turns larger than
  δmax over the following cycles
- `draft = false`: never follow. `draft = true`: always ask to follow (the simulator
  assigns the nearest leader in reach), and skip sighting while the `following` flag is
  on, since turns are ignored while following anyway
"""
struct SightEveryN <: Policy
    N::Int
    draft::Bool
    δmax::Float64
end
SightEveryN(N::Integer; draft::Bool = false, δmax::Real = deg2rad(30)) = SightEveryN(N, draft, δmax)

POMDPs.updater(::SightEveryN) = BaselineUpdater()

function POMDPs.action(pol::SightEveryN, b::BaselineMemory)
    turn = clamp(b.pending_turn, -pol.δmax, pol.δmax)
    on_feet = pol.draft && b.last.following
    sight = !on_feet && b.since_sight + 1 >= pol.N
    return SwimAction(sight, turn, pol.draft)
end

"""
    CompensatingAimPolicy(p)

Full-information heuristic for `SwimMDP`: every cycle, aim so that swimming plus the
known current carries the agent straight at the buoy. Never sights (it already knows
everything) and never drafts. A simple upper bound on what knowing the current is worth.
"""
struct CompensatingAimPolicy <: Policy
    p::SwimParams
end

function POMDPs.action(pol::CompensatingAimPolicy, s::SwimState)
    ag = agent(s)
    return SwimAction(false, wrap(compensating_heading(pol.p, s) - ag.ψ), false)
end

"""
    CertaintyEquivalentPolicy(p, N; rng)

Belief-based heuristic for `SwimPOMDP`, with no search: sight every `N` cycles like
`SightEveryN`, but steer every cycle to the current-compensating aim averaged over the
particle belief (the same "sensible" action POMCPOW's action generator proposes first).
Never drafts. It isolates what the belief itself is worth: if it beats `SightEveryN`, the
information is usable and any shortfall of POMCPOW is in its search.
Stateful (sight counter); use a fresh instance per race.
"""
mutable struct CertaintyEquivalentPolicy{G} <: Policy
    gen::G
    N::Int
    since_sight::Int
end
CertaintyEquivalentPolicy(p::SwimParams, N::Integer; rng::AbstractRNG = Random.default_rng()) =
    CertaintyEquivalentPolicy(SwimActionGenerator(p, rng), Int(N), typemax(Int) ÷ 2)

function POMDPs.action(pol::CertaintyEquivalentPolicy, b)
    _, comp, _, _ = mean_corrections(pol.gen, b)
    sight = pol.since_sight + 1 >= pol.N
    pol.since_sight = sight ? 0 : pol.since_sight + 1
    return SwimAction(sight, clamp_turn(pol.gen.p, comp), false)
end
