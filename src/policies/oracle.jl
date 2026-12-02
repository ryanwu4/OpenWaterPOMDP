# oracle.jl
#
# Full-information planner: MCTS with double progressive widening (MCTS.jl) on the
# fully observed `SwimMDP`, so it plans from the true state (including the current and
# every swimmer's per-race constants) instead of a belief.
# Uses the same action generator and leaf value as POMCPOW (planners.jl) and should be
# given the same search budget, so the gap between the two measures the value of
# information, not differences between planners.
# `CompensatingAimPolicy` (baselines.jl) is a simpler full-information reference.

"""
    oracle_planner(m; n_iterations = 1000, max_time = Inf, depth = 30, c = 10.0,
                   k_action = 4.0, alpha_action = 0.25, k_state = 4.0, alpha_state = 0.25,
                   rollout_steps = 100, sight_prob = 0.3, follow_prob = 0.7, rng)

DPW planner for `SwimMDP` `m` with the shared action generator and leaf value.
"""
function oracle_planner(m::SwimMDP; n_iterations::Int = 1000, max_time::Float64 = Inf,
                        depth::Int = 30, c::Float64 = 10.0,
                        k_action::Float64 = 4.0, alpha_action::Float64 = 0.25,
                        k_state::Float64 = 4.0, alpha_state::Float64 = 0.25,
                        rollout_steps::Int = 100, sight_prob::Float64 = 0.3,
                        follow_prob::Float64 = 0.7, rng::AbstractRNG = Random.default_rng())
    p = m.params
    solver = DPWSolver(; n_iterations, max_time, depth, exploration_constant = c,
                       k_action, alpha_action, k_state, alpha_state,
                       estimate_value = SwimLeafValue(p, rng; rollout_steps),
                       next_action = SwimActionGenerator(p, rng; sight_prob, follow_prob),
                       check_repeat_state = false, check_repeat_action = true,
                       keep_tree = false, default_action = SwimAction(), rng)
    return solve(solver, m)
end
