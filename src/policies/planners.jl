# planners.jl
#
# The online planner: POMCPOW on the continuous problem (the only planner), plus the two
# pieces it shares with the oracle (oracle.jl), so the two differ only in what they know.
# Default POMCPOW configuration (see docs/pomdp_v1.md §4 for how it was arrived at):
# leak-free belief-based steering with the search over sighting and drafting only
# (turn_mode = :observed), planner-only observation bins, 100-cycle leaf rollouts, and
# potential-based reward shaping to remove particle-to-particle noise from the values.
#   - SwimActionGenerator (next_action): proposes actions for progressive widening, with
#     the turn centered on the heading correction implied by states drawn from the
#     belief (naive re-aim or current-compensating aim), "hold course" as the second
#     proposal, "follow" proposed in proportion to the chance a leader is in reach, and
#     "stay on the feet" proposed first when the belief is mostly following
#   - SwimLeafValue (estimate_value): a short rollout of the planner's base policy, which
#     keeps an existing draft and otherwise swims solo the way the planner itself would,
#     then a closed-form estimate of the same policy for the rest of the race. For POMCPOW
#     the base policy acts only on simulated noisy sights and the root belief's estimates;
#     for the oracle it uses the true state. Each planner's leaves then value only the
#     information that planner will actually have, and staying on the feet is compared
#     with competent solo swimming rather than a deliberately weak one.
#   - SwimPlanner: POMCPOW plus the root estimates (`RootEstimates`) it sets from the real
#     belief before each search, for the generator, the leaf and the shaping potential.

"""
    SwimActionGenerator(p, rng; sight_prob = 0.3, follow_prob = 0.7, σ_turn = 10°, n_samples = 20)

Action proposals for progressive widening, from heading corrections averaged
(circularly, by weight) over the belief: all particles at POMCPOW's root, `n_samples`
draws at inner nodes, the state itself in the MDP.
1. The "sensible" action: if the belief is mostly on someone's feet, stay there without
   sighting; otherwise turn to the current-compensating aim, no sight, and follow if a
   leader is probably in reach.
2. Hold course: no turn, no sight (the baseline's move between sights).
3. After that, random proposals: the turn drawn around the naive or the compensating
   correction with spread `σ_turn`, sight with probability `sight_prob`, follow with
   probability `follow_prob` scaled by the chance a leader is in reach.
"""
@with_kw struct SwimActionGenerator{R<:AbstractRNG}
    p::SwimParams
    rng::R
    sight_prob::Float64 = 0.3
    follow_prob::Float64 = 0.7
    σ_turn::Float64 = deg2rad(10.0)
    n_samples::Int = 20
    first_aim::Symbol = :compensating   # the sensible action's aim: :compensating or :naive
    turn_mode::Symbol = :search         # :search, :ce or :observed (see `propose`)
    est::RootEstimates = RootEstimates(p)  # the root belief's estimates (`set_estimates!`)
end
SwimActionGenerator(p::SwimParams, rng::AbstractRNG; kw...) = SwimActionGenerator(; p = p, rng = rng, kw...)

# heading corrections and draft availability implied by one state
function corrections(p::SwimParams, s::SwimState)
    a = agent(s)
    naive = wrap(bearing_to_buoy(p, a.x, a.y) - a.ψ)
    comp = wrap(compensating_heading(p, s) - a.ψ)
    return naive, comp, leader_in_reach(p, s)
end

# Average the corrections over the belief: every weighted particle of a particle belief
# (POMCPOW's root), `n_samples` draws from any other belief (POMCPOW's inner nodes), or
# the state itself (MDP). Using all root particles makes the proposals consistent from
# one decision to the next; a few random draws made the proposed turn jitter by several
# degrees every cycle, a random walk in heading that only sighting could undo.
function mean_corrections(g::SwimActionGenerator, b)
    p = g.p
    sn = cn = sc = cc = w_reach = w_feet = W = 0.0
    for (s, w) in weighted_states(g, b)
        naive, comp, r = corrections(p, s)
        sn += w * sin(naive); cn += w * cos(naive); sc += w * sin(comp); cc += w * cos(comp)
        w_reach += w * r; w_feet += w * following(agent(s)); W += w
    end
    return atan(sn, cn), atan(sc, cc), w_reach / W, w_feet / W
end

weighted_states(::SwimActionGenerator, s::SwimState) = ((s, 1.0),)
weighted_states(::SwimActionGenerator, b::AbstractParticleBelief) = zip(particles(b), weights(b))
weighted_states(g::SwimActionGenerator, b) = ((rand(g.rng, b), 1.0) for _ in 1:g.n_samples)

"""
    set_estimates!(g, b)

Set the generator's `RootEstimates` (shared with the leaf value and the shaping
potential) from the real belief `b`: the current-compensation angle (compensating minus
naive correction, averaged over the particles), the mean and spread of the agent's
heading drift and of the current, and the base policy's sight schedule that follows
from them (`sight_plan`). `SwimPlanner` calls it once per decision, before the search.
"""
function set_estimates!(g::SwimActionGenerator, b)
    naive, comp, _, _ = mean_corrections(g, b)
    W = 0.0; b̄ = 0.0; ĉ = SVector(0.0, 0.0); v = 0.0
    for (s, w) in weighted_states(g, b)
        W += w; b̄ += w * agent(s).b; ĉ += w * s.c; v += w * agent(s).v
    end
    b̄, ĉ, v = b̄ / W, ĉ / W, v / W
    vb = vc = 0.0
    for (s, w) in weighted_states(g, b)
        vb += w * (agent(s).b - b̄)^2; vc += w * sum(abs2, s.c - ĉ)
    end
    est = g.est
    est.Δ, est.b̄, est.ĉ, est.σb, est.σc = wrap(comp - naive), b̄, ĉ, sqrt(vb / W), sqrt(vc / W)
    est.n_far, est.t_leg = sight_plan(g.p, v, est.σb, est.σc)
    return est
end

"""
    propose(g, b, child, node)

The `child`-th action proposal at a node with belief (or state) `b`. Turn modes:
- `:search`: proposal 0 is the sensible action, 1 is hold course, later ones are random
  turns, sights and follows (see `SwimActionGenerator`).
- `:ce`: always steer to the belief's compensating aim and enumerate (sight, follow).
  Leaks information below a sight: a node there holds a few particles including the
  simulated true state, so a turn computed from them partly "knows" the truth.
- `:observed`: steer only from what the agent would actually see, and enumerate
  (sight, follow). At the root, the compensating aim from the real belief; below a
  sight, re-aim by that node's observed bearing plus the root's compensation angle;
  below a cycle without a sight, counter the drift the root belief predicts from the
  agent's heading bias (−b̄·τ0), as the belief-based policy effectively does every
  cycle. Draft choices use the observed flags. When the action follows and the agent
  believes it is on the feet (root: most of the belief; below: the observed flag), the
  turn is 0: on the feet the leader sets the heading and a turn changes nothing, so the
  two are the same action to the belief, but if the belief is wrong and the draft has
  already ended, 0 holds course where any other turn would steer the free swimmer off
  line. In the fully observed MDP (oracle): the
  compensating aim from the true state, and only (follow / don't) is searched, never a
  sight, which can only cost time when the state is known. Proposing sights there let
  value noise pick them 15–29 times per race.
"""
function propose(g::SwimActionGenerator, b, child::Int, node = nothing)
    p, rng = g.p, g.rng
    if g.turn_mode === :observed
        pairs(stay) = ((false, stay), (true, stay), (false, !stay), (true, !stay))
        if node isa POMCPOW.POWTreeObsNode && node.node != 1
            o = node.tree.o_labels[node.node]
            turn = o.sighted ? wrap(o.bearing + g.est.Δ) : -g.est.b̄ * p.τ0
            stay, on_feet = o.following || o.in_reach, o.following
        elseif b isa SwimState                        # fully observed (oracle): sighting can't help
            _, comp, reach, feet = mean_corrections(g, b)
            stay = feet > 0.5 || reach > 0.5
            follow = isodd(child) ? !stay : stay
            return SwimAction(false, deg2rad(round(rad2deg(clamp_turn(p, comp)))), follow)
        else                                          # POMCPOW's root belief
            _, comp, reach, feet = mean_corrections(g, b)
            turn, stay, on_feet = comp, feet > 0.5 || reach > 0.5, feet > 0.5
        end
        sight, follow = pairs(stay)[mod(child, 4)+1]
        follow && on_feet && (turn = 0.0)
        return SwimAction(sight, deg2rad(round(rad2deg(clamp_turn(p, turn)))), follow)
    end
    naive, comp, reach, feet = mean_corrections(g, b)
    if g.turn_mode === :ce
        # Steer like the certainty-equivalent policy and search only over sighting and
        # drafting: the k-th proposal is the k-th (sight, follow) pair, in order of how
        # sensible it is. Turns are rounded to 1° so repeats at a node merge.
        turn = deg2rad(round(rad2deg(clamp_turn(p, comp))))
        stay = feet > 0.5 || reach > 0.5
        pairs = ((false, stay), (true, stay), (false, !stay), (true, !stay))
        sight, follow = pairs[mod(child, 4)+1]
        return SwimAction(sight, turn, follow)
    end
    if child == 0                                      # the sensible action
        feet > 0.5 && return SwimAction(false, 0.0, true)          # stay on the feet
        aim = g.first_aim === :naive ? naive : comp
        return SwimAction(false, clamp_turn(p, aim), reach > 0.5)
    elseif child == 1                                  # hold course, no sight
        return SwimAction(false, 0.0, feet > 0.5)
    end
    center = rand(rng, Bool) ? comp : naive
    turn = clamp_turn(p, center + g.σ_turn * randn(rng))
    return SwimAction(rand(rng) < g.sight_prob, turn, rand(rng) < max(reach, feet) * g.follow_prob)
end

# POMCPOW calls next_action(gen, pomdp, belief, node); MCTS DPW calls it with the state.
MCTS.next_action(g::SwimActionGenerator, m::SwimProblem, b, node) =
    propose(g, b, MCTS.n_children(node), node)

"""
    SwimLeafValue(p, rng; rollout_steps = 100, est = RootEstimates(p))

Value of a leaf state: the reward of a rollout of the planner's base policy, plus a
closed-form estimate of the same policy's remaining time from where the rollout stops.

The base policy keeps an existing draft (asks to follow, doesn't sight or turn on the
feet, and sights on the cycle after the draft ends) but never starts one, since "follow"
from solo would grab any swimmer in reach, slower ones included. Off the feet it swims
the way the planner itself would. That matters for drafting decisions: staying on the
feet takes no skill, so if solo swimming in the rollout is clumsier than the planner's
own, every draft looks better than it is. A rollout that sighted every 3 cycles and
aimed straight at the buoy underrated "leave the draft" by 30–45 s per rollout and made
the oracle draft when it shouldn't (docs/pomdp_v1.md §8).

What the base policy may know depends on the problem:
- `SwimPOMDP` (POMCPOW): it acts only on simulated noisy sights and the root belief's
  estimates (`est`), like the search above it. After each sight it re-aims at the
  observed bearing plus the compensation angle Δ; between sights it turns to cancel the
  expected drift (−b̄·τ0). It sights on the schedule the noise model implies
  (`next_sight`): rarely far out, more often close in, and a last straight leg that
  reaches the buoy with 95% probability. (A fixed interval of 15 cycles swam ~50 m
  between sights, often missed the 3 m finish radius and circled the buoy, which made
  the planner sight every 2 cycles to keep its leaves away from that.) The rollout stops
  once the leaf's heading error no longer matters (see `leaf_value_observed`), at most
  `rollout_steps` cycles; the tail is `remaining_time_estimate` for the same policy.
- `SwimMDP` (oracle): the current-compensating aim from the true state and no sights,
  which is how the oracle itself steers, for `rollout_steps` cycles; the tail is
  `time_to_go` or the feet.
"""
struct SwimLeafValue{R<:AbstractRNG}
    p::SwimParams
    rng::R
    rollout_steps::Int       # POMCPOW: a cap (its rollouts stop at the first re-aim); oracle: the length
    est::RootEstimates       # defines the base policy (POMCPOW only)
end
SwimLeafValue(p::SwimParams, rng::AbstractRNG; rollout_steps::Integer = 100,
              est::RootEstimates = RootEstimates(p)) = SwimLeafValue(p, rng, Int(rollout_steps), est)

"""
    base_policy_rollout(p, est, s, rng; bearing = NaN, next = 1, steps, stop_at_reaim = false)
        -> (reward, state)

Run the observation-driven base policy (see `SwimLeafValue`) from `s` for at most `steps`
cycles or to the finish. `bearing` is the bearing of a sight just taken (it re-aims with
it on the first cycle; NaN if none) and `next` the cycles until its next scheduled sight.
With `stop_at_reaim`, it stops after the first cycle that re-aims from a sight (on a
leader's feet that is the cycle after the sight that ends the draft).
"""
function base_policy_rollout(p::SwimParams, est::RootEstimates, s::SwimState, rng::AbstractRNG;
                             bearing::Float64 = NaN, next::Int = 1, steps::Int, stop_at_reaim::Bool = false)
    # its believed speed toward the buoy, for timing its sights
    speed(s) = (a = agent(s); last(compensating_aim(p, a.x, a.y, a.v, est.ĉ)))
    R, due = 0.0, false
    for _ in 1:steps
        isterminal_state(p, s) && break
        on_feet = following(agent(s))
        reaim = !on_feet && !isnan(bearing)
        if on_feet
            a = SwimAction(false, 0.0, true)
        else
            turn = reaim ? wrap(bearing + est.Δ) : -est.b̄ * p.τ0
            a = SwimAction(due || next <= 1, clamp_turn(p, turn), false)
        end
        s, r = step_race(p, s, a, rng)
        R += r
        reaim && stop_at_reaim && break
        bearing = NaN
        if a.sight
            ob = rand(rng, SwimObsDist(p, a, s))
            bearing, due = ob.bearing, false
            next = next_sight(p, est, ob.range, agent(s).v, speed(s))
        else
            on_feet || (next -= 1)
            due = on_feet && !following(agent(s))       # just lost the draft: sight next
        end
    end
    return R, s
end

"""
    leaf_value_observed(e, s, node = nothing)

Rollout of the observation-driven base policy (`base_policy_rollout`), then its
closed-form tail (`remaining_time_estimate`). The tail models a swimmer that has just
re-aimed; what it can't see is the heading error the leaf's state already carries. That
error lasts only until the base policy's next re-aim, so the rollout stops there:
- the leaf's observation was a sight: after the first cycle, which re-aims with it;
- otherwise when it last sighted is unknown: it enters the schedule that applies at the
  state's distance from the buoy at a random cycle, and stops after the re-aim that
  follows its first sight;
- on a leader's feet: it stays there, sights as soon as the draft ends, and stops after
  that re-aim. It doesn't stop at once, although the heading error doesn't matter there:
  the drafting closed form (`time_to_go_draft`) ignores the ways a draft ends early, such
  as the leader starting to draft someone else, and is off by 35–80 s early in a race.
At most `rollout_steps` cycles, which binds only on the feet (solo legs are at most
`n_far` ≈ 25–46 cycles).

Stopping at a time the rollout itself decides adds no bias as long as the tail is the
same policy's expected remaining time, and stopping as early as that allows keeps the
variance low: a 100-cycle rollout made the leaves too noisy for 300 queries to tell
whether a 1 s sight pays, and with no rollout at all no sight ever seemed to.
"""
function leaf_value_observed(e::SwimLeafValue, s::SwimState, node = nothing)
    p, est = e.p, e.est
    o = node isa POMCPOW.POWTreeObsNode ? node.tree.o_labels[node.node] : nothing
    a0 = agent(s)
    _, u = compensating_aim(p, a0.x, a0.y, a0.v, est.ĉ)
    if o !== nothing && o.sighted
        bearing, next = o.bearing, next_sight(p, est, o.range, a0.v, u)
    else
        bearing, next = NaN, rand(e.rng, 1:next_sight(p, est, dist_to_buoy(p, a0.x, a0.y), a0.v, u))
    end
    R, s = base_policy_rollout(p, est, s, e.rng; bearing, next, steps = e.rollout_steps, stop_at_reaim = true)
    isterminal_state(p, s) && return R
    return R - remaining_time_estimate(p, s, est)
end

"""Rollout steering by the true compensating aim, no sights; then the full-information / drafting tail."""
function leaf_value_informed(e::SwimLeafValue, s::SwimState)
    p = e.p
    R = 0.0
    for _ in 1:e.rollout_steps
        isterminal_state(p, s) && return R
        a = agent(s)
        act = following(a) ? SwimAction(false, 0.0, true) :
                             SwimAction(false, wrap(compensating_heading(p, s) - a.ψ), false)
        s, r = step_race(p, s, act, e.rng)
        R += r
    end
    isterminal_state(p, s) && return R
    return R - min(time_to_go(p, s), time_to_go_draft(p, s; informed = true))
end

# POMCPOW (via BasicPOMCP) calls estimate_value(est, pomdp, s, h, steps); MCTS DPW calls
# estimate_value(est, mdp, s, depth).
# With shaping, the leaf value is measured relative to the potential (see `SwimPOMDP`).
MCTS.estimate_value(e::SwimLeafValue, m::SwimPOMDP, s::SwimState, h, steps) =
    leaf_value_observed(e, s, h) + (m.shaping === nothing ? 0.0 : remaining_time_estimate(m.params, s, m.shaping))
MCTS.estimate_value(e::SwimLeafValue, m::SwimMDP, s::SwimState, depth) = leaf_value_informed(e, s)

"""
    SwimPlanner

POMCPOW for the swim race (from `pomcpow_planner`). Before each search it sets the
`RootEstimates` from the belief it is asked to act on; the action generator, the leaf
rollouts and the shaping potential all read them during that search.
"""
struct SwimPlanner{P<:Policy,G<:SwimActionGenerator} <: Policy
    pomcpow::P
    gen::G
end
function POMDPTools.action_info(pl::SwimPlanner, b)
    set_estimates!(pl.gen, b)
    return POMDPTools.action_info(pl.pomcpow, b)
end
POMDPs.action(pl::SwimPlanner, b) = first(POMDPTools.action_info(pl, b))

"""
    pomcpow_planner(m; tree_queries = 1000, max_time = Inf, max_depth = 30, c = 10.0,
                    turn_mode = :observed, shaped = true, obs_bins = (5°, 0.2, 10 m),
                    rollout_steps = 100, rng, <ablations>)

A POMCPOW planner (`SwimPlanner`) for `SwimPOMDP` `m` using the shared action generator
and leaf value. Use it with the particle filter from `belief_updater`. `c` is the UCB exploration
constant, in seconds of race time (rewards are −seconds). The defaults are the final
design (docs/pomdp_v1.md §4).

`turn_mode = :observed`: steer from the real belief and from simulated observations only
(never from a node's particles) and search over sighting and drafting. See `propose`.

`obs_bins = (bearing_bin, log_range_bin, offset_bin)`: the planner simulates sights
rounded to these bins (about one noise σ each by default; zeros = exact). Without bins, every
simulated sight opens its own branch holding 1–2 particles, so the search below a sight
behaves as if it knew the current, and over-values sighting in a current.

`shaped = true` plans with potential-based reward shaping (see `SwimPOMDP`), which
removes the spread in remaining time between particles from the value estimates.

The leaf rollouts, the closed-form tail and the shaping potential all describe one base
policy, defined by the root estimates (`RootEstimates`), including its sight schedule.

Ablations (variants tried along the way; not tuned, kept to reproduce docs/pomdp_v1.md
§4): `turn_mode = :search` or `:ce`; `sight_prob`, `follow_prob` and `first_aim`, which
shape `:search` proposals and do nothing in `:observed` mode; `final = :maxtries` (most visited instead of highest value);
`k_observation`/`alpha_observation` (observation widening); `shaped = false`.
"""
function pomcpow_planner(m::SwimPOMDP; tree_queries::Int = 1000, max_time::Float64 = Inf,
                         max_depth::Int = 30, c::Float64 = 10.0,
                         k_action::Float64 = 4.0, alpha_action::Float64 = 0.25,
                         k_observation::Float64 = 4.0, alpha_observation::Float64 = 0.25,
                         rollout_steps::Int = 100, sight_prob::Float64 = 0.3,
                         follow_prob::Float64 = 0.7, obs_bins = (deg2rad(5.0), 0.2, 10.0),
                         final::Symbol = :maxq, first_aim::Symbol = :compensating,
                         turn_mode::Symbol = :observed,
                         shaped::Bool = true, tree_in_info::Bool = false,
                         rng::AbstractRNG = Random.default_rng())
    p = m.params
    turn_mode === :search || (sight_prob == 0.3 && follow_prob == 0.7 && first_aim === :compensating) ||
        @warn "sight_prob, follow_prob and first_aim only affect turn_mode = :search" turn_mode sight_prob follow_prob first_aim
    # POMCPOW derives a depth limit from log(eps)/log(γ), undefined at γ = 1; plan with
    # γ = 1 − 1e-9 instead (a ~5e-7 relative change over a whole race)
    p.discount < 1 || (p = setproperties(p, (discount = 1 - 1e-9,)))
    gen = SwimActionGenerator(p, rng; sight_prob, follow_prob, first_aim, turn_mode)
    est = gen.est                     # one set of root estimates for generator, leaf and potential
    m = SwimPOMDP{n_swimmers(m)}(p, Float64.(Tuple(obs_bins)), shaped ? est : nothing)
    solver = POMCPOWSolver(; tree_queries, max_time, max_depth, criterion = MaxUCB(c),
                           k_action, alpha_action, k_observation, alpha_observation,
                           estimate_value = SwimLeafValue(p, rng, rollout_steps, est),
                           next_action = gen,
                           final_criterion = final === :maxtries ? MaxTries() : MaxQ(),
                           default_action = SwimAction(), tree_in_info, rng)
    return SwimPlanner(solve(solver, m), gen)
end
