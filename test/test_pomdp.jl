using Random, POMDPs, POMDPTools, ParticleFilters

@testset "observation model" begin
    p = SwimParams()
    m = SwimPOMDP(p)
    rng = MersenneTwister(11)
    s = rand(rng, initialstate(m))
    for sight in (false, true)
        a = SwimAction(sight = sight)
        sp, o = @gen(:sp, :o)(m, s, a, rng)
        @test o.sighted == sight
        sight || @test o.bearing == 0.0 && o.range == 0.0 && o.offset == 0.0   # equal observations compare equal
        d = observation(m, a, sp)
        @test pdf(d, o) > 0
        @test pdf(d, SwimObs(!sight, 0.0, 0.0, 0.0, false, false)) == 0.0
    end
    # bearing noise has the configured spread
    d = observation(m, SwimAction(sight = true), s)
    errs = [OpenWaterPOMDP.wrap(rand(rng, d).bearing - d.bearing) for _ in 1:20_000]
    @test isapprox(std(errs), p.σo; rtol = 0.05)
    # each flag is wrong with probability draft_flip
    flips = count(_ -> rand(rng, d).following != d.following, 1:20_000) / 20_000
    @test isapprox(flips, p.draft_flip; atol = 0.01)
end

@testset "initial belief and filter" begin
    p = SwimParams(current_speed = (0.3, 0.3))
    m = SwimPOMDP(p)
    rng = MersenneTwister(12)
    s0 = rand(rng, initialstate(m))
    b0 = initial_belief(m, s0, 200, rng)
    @test all(s -> agent(s).y == agent(s0).y && agent(s).v == agent(s0).v, particles(b0))
    up = belief_updater(m; n = 200, rng = MersenneTwister(13))
    b = initialize_belief(up, b0)
    s = s0
    for k in 0:39
        a = SwimAction(sight = k % 4 == 0)
        s, o = @gen(:sp, :o)(m, s, a, rng)
        b = update(up, b, a, o)
    end
    bs = belief_summary(b, s)
    @test bs.pos_err < 3 * bs.pos_std + 5            # roughly calibrated, not collapsed
    @test bs.current_std > 0.01
end

@testset "policies run full races" begin
    p = SwimParams(K = 3)
    for spec in (BaselineSpec(4, false), BaselineSpec(4, true), CompensatingSpec())
        r = run_race(p, spec, 1)
        @test r.finished
    end
    # planners: a couple of decisions each, valid actions
    m = SwimPOMDP(p)
    s0 = rand(MersenneTwister(1), initialstate(m))
    planner = pomcpow_planner(m; tree_queries = 50, rng = MersenneTwister(2))
    up = belief_updater(m; n = 100, rng = MersenneTwister(3))
    a = action(planner, initialize_belief(up, initial_belief(m, s0, 100, MersenneTwister(4))))
    @test a isa SwimAction && abs(a.turn) <= p.δmax
    oracle = oracle_planner(SwimMDP(p); n_iterations = 50, rng = MersenneTwister(5))
    a = action(oracle, s0)
    @test a isa SwimAction && abs(a.turn) <= p.δmax
end

@testset "evaluation conditions" begin
    c = RaceCondition(0.15, 25, 5)
    p = condition_params(c)
    @test p.K == 5 && p.current_speed == (0.15, 0.15)
    @test p.v_agent < p.field_pace_mean && p.t_cap ≈ 3 * p.L / p.v_agent
end

@testset "drafting in the leaf value" begin
    p = SwimParams(; K = 1, current_speed = (0.0, 0.0), σψ = 0.0, σψ0 = 0.0, σ_bias = 0.0, σw = 0.0)
    lead(v) = Swimmer(x = 500.0, v = v, sight_timer = 5.0, sight_period = 10.0)
    on_feet = Swimmer(x = 500.0 - p.g_nom, v = 1.3, leader = 2, gap = p.g_nom)
    solo = Swimmer(x = 500.0 - p.g_nom, v = 1.3)
    st(a, l) = SwimState(0.0, SVector(0.0, 0.0), SVector(a, l))
    fast, slow = lead(1.3 * 1.15), lead(1.1)
    # closed form: a faster leader's feet beat swimming solo, a slower leader's don't
    @test time_to_go_draft(p, st(on_feet, fast)) < time_to_go_naive(p, st(solo, fast))
    @test time_to_go_draft(p, st(on_feet, slow)) > time_to_go_naive(p, st(solo, slow))
    @test time_to_go_draft(p, st(solo, fast)) == Inf
    @test time_to_go_draft(p, st(on_feet, fast); informed = true) < time_to_go(p, st(solo, fast))
    # leaf values (rollout + tail): on the faster leader's feet is worth more than solo
    e = SwimLeafValue(p, MersenneTwister(1))
    for leaf in (OpenWaterPOMDP.leaf_value_observed, OpenWaterPOMDP.leaf_value_informed)
        v_feet = mean(leaf(e, st(on_feet, fast)) for _ in 1:20)
        v_solo = mean(leaf(e, st(solo, fast)) for _ in 1:20)
        @test v_feet > v_solo
    end
    # the generator's first proposal on the feet is to stay there without sighting
    g = SwimActionGenerator(p, MersenneTwister(2))
    @test OpenWaterPOMDP.propose(g, st(on_feet, fast), 0) == SwimAction(false, 0.0, true)
    @test OpenWaterPOMDP.propose(g, st(solo, fast), 1) == SwimAction(false, 0.0, false)   # hold course
end

@testset "base policy's sight schedule (derived from the noise model)" begin
    p = SwimParams()
    OW = OpenWaterPOMDP
    # far from the buoy: sight less often the better the drift is known
    n_known, t_leg = OW.sight_plan(p, 1.3, deg2rad(0.01), 0.0)
    n_prior, _ = OW.sight_plan(p, 1.3, p.σ_bias, 0.0)
    @test n_known > n_prior > 1
    # the last leg ends inside the finish radius with 95% probability
    @test sqrt(OW.lateral_var(p, 1.3, deg2rad(0.01), 0.0, t_leg)) ≈ p.finish_radius / 1.96 rtol = 1e-6
    # the interval shrinks toward the buoy and never exceeds n_far; inside the last leg
    # the next look is a miss check, after the latest plausible arrival
    est = RootEstimates(p)
    n = [OW.next_sight(p, est, r, 1.3, 1.3) for r in (1500.0, 400.0, 100.0, 40.0)]
    @test all(1 .<= n .<= est.n_far) && issorted(n; rev = true) && n[1] > n[end]
    r̂ = 0.8 * 1.3 * est.t_leg
    @test OW.next_sight(p, est, r̂, 1.3, 1.3) * 1.3 * p.τ0 >= r̂ * exp(1.96 * p.σ_range)
    # whole solo races: the base policy always reaches the buoy and never circles it (a
    # fixed 15-cycle interval missed the 3 m radius and circled, up to +2400 s)
    for cur in (0.0, 0.3), seed in 1:10
        pc = condition_params(RaceCondition(cur, 25, 0))
        s = rand(OW.job_rng(seed, :init), initialstate(SwimMDP(pc)))
        a = agent(s)
        e = RootEstimates(pc)
        e.Δ, e.b̄, e.ĉ = OW.wrap(OW.compensating_heading(pc, s) - bearing_to_buoy(pc, a.x, a.y)), a.b, s.c
        R, sT = OW.base_policy_rollout(pc, e, s, MersenneTwister(seed); steps = 10^5)
        @test OW.isterminal_state(pc, sT) && -R < OW.solo_time(pc, a.x, a.y, a.v, s.c, s.c, e.n_far) + 120
    end
end

@testset "leaf rollout: stops at the first re-aim; the tail is the base policy's remaining time" begin
    OW = OpenWaterPOMDP
    pc = condition_params(RaceCondition(0.0, 25, 0))
    function learned(p, s, rng)   # estimates as after the drift and current are learned; the truth scatters about them
        e = RootEstimates(p); a = agent(s)
        e.σb, e.σc = deg2rad(0.03), 0.03
        e.b̄ = a.b - e.σb * randn(rng)
        e.ĉ = s.c - e.σc * SVector(randn(rng), randn(rng))
        e.Δ = OW.wrap(first(compensating_aim(p, a.x, a.y, a.v, e.ĉ)) - bearing_to_buoy(p, a.x, a.y))
        e.n_far, e.t_leg = OW.sight_plan(p, a.v, e.σb, e.σc)
        return e
    end
    s = rand(MersenneTwister(3), initialstate(SwimMDP(pc)))
    e = learned(pc, s, MersenneTwister(4))
    # a sighted leaf re-aims on its first cycle and stops; otherwise it swims to its next
    # sight, re-aims on the cycle after, and stops
    _, s1 = OW.base_policy_rollout(pc, e, s, MersenneTwister(5); bearing = 0.01, next = 7, steps = 100, stop_at_reaim = true)
    @test s1.t - s.t ≈ pc.τ0
    _, s4 = OW.base_policy_rollout(pc, e, s, MersenneTwister(5); next = 3, steps = 100, stop_at_reaim = true)
    @test s4.t - s.t ≈ 4pc.τ0 + pc.τκ
    # from a fresh sight, the closed-form tail is the base policy's mean remaining time
    # (it was ~25 s short before it counted the schedule's losses)
    for cur in (0.0, 0.3), d in (1450.0, 200.0)
        p = condition_params(RaceCondition(cur, 25, 0))
        err = map(1:200) do k
            rng = MersenneTwister(k)
            s0 = rand(rng, initialstate(SwimMDP(p)))
            s0 = SwimState(s0.t, s0.c, OW.setindex(s0.swimmers, OW.setproperties(agent(s0), (x = p.L - d, y = 0.0)), 1))
            e0 = learned(p, s0, rng)
            a = agent(s0); _, u = compensating_aim(p, a.x, a.y, a.v, e0.ĉ)
            b = rand(rng, SwimObsDist(p, SwimAction(true, 0.0, false), s0)).bearing
            R, _ = OW.base_policy_rollout(p, e0, s0, rng; bearing = b, next = OW.next_sight(p, e0, d, a.v, u), steps = 10^5)
            -R - OW.remaining_time_estimate(p, s0, e0)
        end
        @test abs(mean(err)) < 6.0   # 3000-race means: within 3 s (0.25%) everywhere
    end
end

@testset "planner-only observation bins" begin
    p = SwimParams()
    Δb, Δr, Δo = deg2rad(10.0), 0.2, 10.0
    m = SwimPOMDP(p; obs_bins = (Δb, Δr, Δo))
    rng = MersenneTwister(21)
    s = rand(rng, initialstate(m))
    d = observation(m, SwimAction(sight = true), s)
    for _ in 1:100
        o = rand(rng, d)
        @test isapprox(o.bearing / Δb, round(o.bearing / Δb); atol = 1e-9)
        @test isapprox(log(o.range) / Δr, round(log(o.range) / Δr); atol = 1e-9)
        @test isapprox(o.offset / Δo, round(o.offset / Δo); atol = 1e-9)
    end
    # bin probabilities over a grid covering the distribution sum to the flag probability
    bins_b = (-18:18) .* Δb
    bins_r = (round(Int, log(d.range) / Δr) - 15):(round(Int, log(d.range) / Δr) + 15)
    flags = (d.following, d.in_reach)
    bins_o = (round(Int, d.offset / Δo) - 8):(round(Int, d.offset / Δo) + 8)
    total = sum(pdf(d, SwimObs(true, b, exp(k * Δr), j * Δo, flags...)) for b in bins_b, k in bins_r, j in bins_o)
    @test isapprox(total, (1 - p.draft_flip)^2; rtol = 1e-3)
    # the default problem (used by the filter and the real observations) stays exact
    @test SwimPOMDP(p).obs_bins == (0.0, 0.0, 0.0)
end
