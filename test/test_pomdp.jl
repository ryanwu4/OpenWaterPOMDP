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
