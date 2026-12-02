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
#   - SwimLeafValue (estimate_value): a short rollout of a sight-every-3, re-aim baseline
#     that keeps an existing draft, then a closed-form estimate for the rest of the race:
#     the better of staying on the leader's feet and swimming solo. For POMCPOW the
#     rollout acts only on simulated noisy sights and the solo tail doesn't know the
#     current; for the oracle both use the true state. Each planner's leaves then value
#     only the information that planner will actually have.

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
    root_cache::Base.RefValue{Tuple{UInt,Float64,Float64}} = Ref((UInt(0), 0.0, 0.0))   # see `root_estimates`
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

# What the real belief (POMCPOW's root) says, for steering inside the tree without
# looking at the node's particles: the current-compensation angle (compensating minus
# naive correction) and the agent's expected heading bias (rad/s). Cached per root
# belief, since every node of one search needs them.
function root_estimates(g::SwimActionGenerator, root)
    key = objectid(root)
    c = g.root_cache[]
    c[1] == key && return c[2], c[3]
    naive, comp, _, _ = mean_corrections(g, root)
    ws = weights(root)
    b̄ = sum(w * agent(s).b for (s, w) in zip(particles(root), ws)) / sum(ws)
    g.root_cache[] = (key, wrap(comp - naive), b̄)
    return wrap(comp - naive), b̄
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
  cycle. Draft choices use the observed flags. In the fully observed MDP (oracle), the
  compensating aim from the true state.
"""
function propose(g::SwimActionGenerator, b, child::Int, node = nothing)
    p, rng = g.p, g.rng
    if g.turn_mode === :observed
        pairs(stay) = ((false, stay), (true, stay), (false, !stay), (true, !stay))
        if node isa POMCPOW.POWTreeObsNode && node.node != 1
            o = node.tree.o_labels[node.node]
            Δ, b̄ = root_estimates(g, node.tree.root_belief)
            turn = o.sighted ? wrap(o.bearing + Δ) : -b̄ * p.τ0
            stay = o.following || o.in_reach
        else                                          # root belief, or a true state (oracle)
            _, comp, reach, feet = mean_corrections(g, b)
            turn, stay = comp, feet > 0.5 || reach > 0.5
        end
        sight, follow = pairs(stay)[mod(child, 4)+1]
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
    SwimLeafValue(p, rng; rollout_steps = 100, sight_every = 3)

Value of a leaf state: total reward of a short rollout of a sight-every-`sight_every`
re-aim policy, plus a closed-form estimate for the rest of the race.

Drafting: the rollout keeps an existing draft (asks to follow while following, doesn't
sight or turn on the feet, and sights on the cycle after the draft ends), but never
starts one, since "follow" from solo would grab any swimmer in reach, slower ones
included. The tail is the better of `time_to_go_draft` (stay on the leader's feet) and
swimming solo, since the agent can always leave the draft.

What the rollout and the solo tail may know depends on the problem, so each planner's
leaves value only the information that planner will actually have:
- `SwimPOMDP` (POMCPOW): the rollout acts only on simulated noisy sights (bearing noise
  σo, re-aim on the next cycle, first sight after `sight_every` cycles), and the solo
  tail is `time_to_go_naive` (pursuit without knowing the current, paying for sights).
  A heading error at the leaf therefore costs time until a sight finds it. Whether the
  agent is on the feet is taken from the state (it observes that, with some noise).
- `SwimMDP` (oracle): the rollout re-aims using the true bearing, and the solo tail is
  `time_to_go` (current-compensating aim, no sights needed).
"""
@with_kw struct SwimLeafValue{R<:AbstractRNG}
    p::SwimParams
    rng::R
    rollout_steps::Int = 100         # ~4–5 min of race: long enough to feel the cost of swimming off line
    sight_every::Int = 3
end
SwimLeafValue(p::SwimParams, rng::AbstractRNG; kw...) = SwimLeafValue(; p = p, rng = rng, kw...)

"""Rollout re-aiming from noisy simulated sights only; then the naive / drafting tail."""
function leaf_value_observed(e::SwimLeafValue, s::SwimState)
    p, N = e.p, e.sight_every
    R, pending, due = 0.0, 0.0, false
    for k in 0:e.rollout_steps-1
        isterminal_state(p, s) && return R
        on_feet = following(agent(s))
        sight = !on_feet && (due || k % N == N - 1)
        turn = on_feet ? 0.0 : clamp_turn(p, pending)
        a = SwimAction(sight, turn, on_feet)
        s, r = step_race(p, s, a, e.rng)
        R += r
        pending = on_feet ? 0.0 : pending - turn
        due = on_feet && !following(agent(s))        # just lost the draft: sight next
        if sight
            pending = rand(e.rng, SwimObsDist(p, a, s)).bearing
            due = false
        end
    end
    isterminal_state(p, s) && return R
    return R - remaining_time_estimate(p, s)
end

"""Rollout re-aiming with the true bearing; then the full-information / drafting tail."""
function leaf_value_informed(e::SwimLeafValue, s::SwimState)
    p, N = e.p, e.sight_every
    R, since = 0.0, 0                                # cycles since the last sight
    for _ in 0:e.rollout_steps-1
        isterminal_state(p, s) && return R
        a = agent(s)
        if following(a)                              # stay on the feet; sight once released
            act, since = SwimAction(false, 0.0, true), 0
        else
            turn = since % N == 1 ? wrap(bearing_to_buoy(p, a.x, a.y) - a.ψ) : 0.0
            act, since = SwimAction(since % N == 0, turn, false), since + 1
        end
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
    leaf_value_observed(e, s) + (m.shaped ? remaining_time_estimate(m.params, s) : 0.0)
MCTS.estimate_value(e::SwimLeafValue, m::SwimMDP, s::SwimState, depth) = leaf_value_informed(e, s)

"""
    pomcpow_planner(m; tree_queries = 1000, max_time = Inf, max_depth = 30, c = 10.0,
                    k_action = 4.0, alpha_action = 0.25, k_observation = 4.0,
                    alpha_observation = 0.25, rollout_steps = 100, sight_prob = 0.3,
                    follow_prob = 0.7, obs_bins = (5°, 0.2, 10 m), rng)

A POMCPOW planner for `SwimPOMDP` `m` using the shared action generator and leaf value.
Use it with the particle filter from `belief_updater`. `c` is the UCB exploration
constant, in seconds of race time (rewards are −seconds). `sight_prob` and
`follow_prob` set how often the action generator proposes sighting and following.

`obs_bins = (bearing_bin, log_range_bin, offset_bin)`: the planner simulates sights
rounded to these bins (about one noise σ each by default; zeros = exact). Without bins, every
simulated sight opens its own branch holding 1–2 particles, so the search below a sight
behaves as if it knew the current, and over-values sighting in a current.

`shaped = true` plans with potential-based reward shaping (see `SwimPOMDP`), which
removes the spread in remaining time between particles from the value estimates.

`final` picks the action to take: `:maxq` (highest estimated value, POMCPOW's default) or
`:maxtries` (most visited, which is less sensitive to lucky estimates of rarely tried
actions).
"""
function pomcpow_planner(m::SwimPOMDP; tree_queries::Int = 1000, max_time::Float64 = Inf,
                         max_depth::Int = 30, c::Float64 = 10.0,
                         k_action::Float64 = 4.0, alpha_action::Float64 = 0.25,
                         k_observation::Float64 = 4.0, alpha_observation::Float64 = 0.25,
                         rollout_steps::Int = 100, sight_prob::Float64 = 0.3,
                         follow_prob::Float64 = 0.7, obs_bins = (deg2rad(5.0), 0.2, 10.0),
                         final::Symbol = :maxq, first_aim::Symbol = :compensating,
                         turn_mode::Symbol = :observed, rollout_sight_every::Int = 3,
                         shaped::Bool = true, tree_in_info::Bool = false,
                         rng::AbstractRNG = Random.default_rng())
    p = m.params
    # POMCPOW derives a depth limit from log(eps)/log(γ), undefined at γ = 1; plan with
    # γ = 1 − 1e-9 instead (a ~5e-7 relative change over a whole race)
    p.discount < 1 || (p = setproperties(p, (discount = 1 - 1e-9,)))
    m = SwimPOMDP{n_swimmers(m)}(p, Float64.(Tuple(obs_bins)), shaped)
    solver = POMCPOWSolver(; tree_queries, max_time, max_depth, criterion = MaxUCB(c),
                           k_action, alpha_action, k_observation, alpha_observation,
                           estimate_value = SwimLeafValue(p, rng; rollout_steps, sight_every = rollout_sight_every),
                           next_action = SwimActionGenerator(p, rng; sight_prob, follow_prob, first_aim, turn_mode),
                           final_criterion = final === :maxtries ? MaxTries() : MaxQ(),
                           default_action = SwimAction(), tree_in_info, rng)
    return solve(solver, m)
end
