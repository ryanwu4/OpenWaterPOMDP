# metrics.jl
#
# Lean race simulation (`run_trace`), which keeps only states, actions and rewards, and
# summary statistics of one race, from such a trace or from a POMDPTools history:
# finish time (= −total reward, which includes the time-cap penalty), whether the agent
# finished, distance swum over ground, number of sights, time spent drafting, and the
# largest lateral distance from the start–buoy line.

"""
    run_trace(m::SwimPOMDP, policy, updater, b0, s0, rng)
    run_trace(m::SwimMDP, policy, s0, rng)

Simulate one race like POMDPTools' `simulate(HistoryRecorder(rng = rng), ...)` (the
same calls in the same order, so the same random stream gives the same race), but keep
only the states, actions and rewards. A `HistoryRecorder` also stores the belief at
every step, about 0.6 GB per race for a 1000-particle filter, which made parallel
evaluation crawl under garbage collection.
"""
function run_trace(m::SwimPOMDP, policy, updater, b0, s0, rng::AbstractRNG)
    b = initialize_belief(updater, b0)
    s = s0
    ss, as, rs = [s0], SwimAction[], Float64[]
    while !isterminal(m, s)
        a = action(policy, b)
        s, o, r = @gen(:sp, :o, :r)(m, s, a, rng)
        b = update(updater, b, a, o)
        push!(ss, s); push!(as, a); push!(rs, r)
    end
    return (states = ss, actions = as, rewards = rs)
end

function run_trace(m::SwimMDP, policy, s0, rng::AbstractRNG)
    s = s0
    ss, as, rs = [s0], SwimAction[], Float64[]
    while !isterminal(m, s)
        a = action(policy, s)
        s, r = @gen(:sp, :r)(m, s, a, rng)
        push!(ss, s); push!(as, a); push!(rs, r)
    end
    return (states = ss, actions = as, rewards = rs)
end

"""
    race_metrics(trace)
    race_metrics(hist)

Statistics of the agent's race from a `run_trace` result or a `SimHistory` (from
`HistoryRecorder`). `draft_time` counts each cycle in which the agent was following at
the start of the cycle, so it can be off by up to one cycle (~2.5 s) at each end of a draft.
"""
race_metrics(hist) = race_metrics(collect(state_hist(hist)), collect(action_hist(hist)),
                                  collect(reward_hist(hist)))
race_metrics(t::NamedTuple{(:states, :actions, :rewards)}) = race_metrics(t.states, t.actions, t.rewards)

function race_metrics(ss, as, rs)
    dist = 0.0; draft_t = 0.0; max_y = 0.0
    for k in 1:length(ss)-1
        a0, a1 = agent(ss[k]), agent(ss[k+1])
        dist += hypot(a1.x - a0.x, a1.y - a0.y)
        following(a0) && (draft_t += ss[k+1].t - ss[k].t)
        max_y = max(max_y, abs(a1.y))
    end
    final = agent(ss[end])
    return (
        time = -sum(rs),
        finished = final.finished,
        distance = dist,
        sights = count(a -> a.sight, as),
        draft_time = draft_t,
        max_offline = max_y,
        steps = length(as),
    )
end
