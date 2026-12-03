using Random, POMDPs, POMDPTools, ParticleFilters, POMCPOW, StaticArrays
const OW = OpenWaterPOMDP

@testset "run_trace reproduces HistoryRecorder" begin
    p = SwimParams(K = 3, current_speed = (0.2, 0.2))
    s0 = rand(MersenneTwister(31), initialstate(SwimMDP(p)))
    m = SwimPOMDP(p)
    pol = SightEveryN(6; δmax = p.δmax)
    up = updater(pol)
    h = simulate(HistoryRecorder(rng = MersenneTwister(32)), m, pol, up, initialize_belief(up, nothing), s0)
    t = OW.run_trace(m, pol, up, initialize_belief(up, nothing), s0, MersenneTwister(32))
    @test race_metrics(h) == race_metrics(t)
    md = SwimMDP(p)
    h = simulate(HistoryRecorder(rng = MersenneTwister(33)), md, CompensatingAimPolicy(p), s0)
    t = OW.run_trace(md, CompensatingAimPolicy(p), s0, MersenneTwister(33))
    @test race_metrics(h) == race_metrics(t)
end

@testset "evaluate resumes from a checkpoint" begin   # (named to avoid POMDPTools.evaluate)
    ck = joinpath(mktempdir(), "checkpoint.csv")
    conds = [RaceCondition(0.15, 50, 0)]
    specs = [BaselineSpec(5, false), CompensatingSpec()]
    first_run = OW.evaluate_policies(conds, specs, 1:2; checkpoint = ck, progress = false)
    @test size(first_run, 1) == 4
    second_run = OW.evaluate_policies(conds, specs, 1:3; checkpoint = ck, progress = false)  # runs only seed 3
    @test size(second_run, 1) == 6
    @test length(unique(zip(second_run.policy, second_run.seed))) == 6
    for r in eachrow(first_run)               # the earlier races are kept, not rerun
        @test only(second_run[(second_run.policy .== r.policy) .& (second_run.seed .== r.seed), :time]) == r.time
    end
end

@testset "potential-based shaping telescopes" begin
    p = condition_params(RaceCondition(0.3, 50, 5))
    m, ms = SwimPOMDP(p), SwimPOMDP(p; shaped = true)
    s0 = rand(MersenneTwister(34), initialstate(m))
    s, R, Rs = s0, 0.0, 0.0
    for k in 1:40
        a = SwimAction(sight = k % 5 == 0, turn = 0.02)
        sp, r = @gen(:sp, :r)(m, s, a, MersenneTwister(k))
        _, rs = @gen(:sp, :r)(ms, s, a, MersenneTwister(k))
        R += r; Rs += rs; s = sp
    end
    # shaped return = true return + Φ(s_end) − Φ(s_0), with Φ = −remaining time
    @test Rs ≈ R - OW.remaining_time_estimate(p, s) + OW.remaining_time_estimate(p, s0)
end

@testset "leak-free steering (:observed) ignores the node's particles" begin
    p = SwimParams(K = 0, current_speed = (0.3, 0.3))
    m = SwimPOMDP(p)
    s0 = rand(MersenneTwister(35), initialstate(m))
    up = belief_updater(m; n = 200, rng = MersenneTwister(36))
    b = initialize_belief(up, initial_belief(m, s0, 200, MersenneTwister(37)))
    planner = pomcpow_planner(m; tree_queries = 150, tree_in_info = true, rng = MersenneTwister(38))
    _, info = action_info(planner, b)
    tree = info[:tree]
    g = SwimActionGenerator(p, MersenneTwister(39); turn_mode = :observed)
    other1 = rand(MersenneTwister(40), initialstate(m))   # unrelated states as "node beliefs"
    other2 = rand(MersenneTwister(41), initialstate(m))
    inner = 2:length(tree.o_labels)
    sighted = [h for h in inner if tree.o_labels[h].sighted]
    unsighted = [h for h in inner if !tree.o_labels[h].sighted]
    @test !isempty(sighted) && !isempty(unsighted)
    est = OW.set_estimates!(g, tree.root_belief)        # what the planner set for this decision
    @test est.Δ ≈ planner.gen.est.Δ && est.b̄ ≈ planner.gen.est.b̄
    for h in [sighted; unsighted]
        node = POMCPOW.POWTreeObsNode(tree, h)
        a1 = OW.propose(g, other1, 0, node)
        @test a1 == OW.propose(g, other2, 0, node)           # same, whatever the particles
        o = tree.o_labels[h]
        # the first proposal follows when the flags say so, and then holds the leader's line
        expected = o.following ? 0.0 : o.sighted ? OW.wrap(o.bearing + est.Δ) : -est.b̄ * p.τ0
        @test a1.turn ≈ deg2rad(round(rad2deg(OW.clamp_turn(p, expected))))
    end
    # in the fully observed problem (oracle) it steers by the true compensating aim
    a = OW.propose(g, s0, 0, nothing)
    @test a.turn ≈ deg2rad(round(rad2deg(OW.clamp_turn(p, OW.wrap(OW.compensating_heading(p, s0) - agent(s0).ψ)))))
end

@testset "certainty-equivalent policy" begin
    p = SwimParams(K = 0, current_speed = (0.3, 0.3))
    s = rand(MersenneTwister(42), initialstate(SwimMDP(p)))
    b = WeightedParticleBelief([s], [1.0])                  # a belief that is certain
    pol = CertaintyEquivalentPolicy(p, 4)
    acts = [action(pol, b) for _ in 1:8]
    @test [a.sight for a in acts] == [true, false, false, false, true, false, false, false]
    comp = OW.clamp_turn(p, OW.wrap(OW.compensating_heading(p, s) - agent(s).ψ))
    @test all(a -> a.turn ≈ comp && !a.follow, acts)
end

@testset "filter safeguards" begin
    p = SwimParams(K = 0)
    m = SwimPOMDP(p)
    rng = MersenneTwister(43)
    up = belief_updater(m; n = 300, rng = MersenneTwister(44))
    # tempering: a sight whose offset is 8σ from every particle still leaves ≥ 10% effective particles
    s0 = rand(rng, initialstate(m))
    b = initialize_belief(up, initial_belief(m, s0, 300, MersenneTwister(45)))
    a = SwimAction(sight = true)
    sp = @gen(:sp)(m, s0, a, rng)
    o = SwimObs(true, OW.relative_bearing(p, agent(sp)), dist_to_buoy(p, agent(sp).x, agent(sp).y),
                agent(sp).y + 8 * p.σ_offset, false, false)
    bp = update(up, b, a, o)
    @test OW.effective_size(weights(bp)) >= 0.1 * 300 - 1
    # recovery: a belief collapsed onto the buoy, contradicted by a sight 60 m away
    at_buoy = SwimState(s0.t, s0.c, setindex(s0.swimmers, OW.setproperties(agent(s0), (x = p.L - 4.0, y = 0.0, ψ = 0.0)), AGENT))
    b = WeightedParticleBelief(fill(at_buoy, 300), ones(300))
    o = SwimObs(true, 0.0, 60.0, 0.0, false, false)
    bp = update(up, b, a, o)
    d = [dist_to_buoy(p, agent(q).x, agent(q).y) for q in particles(bp)]
    @test 30 < median(d) < 120
    @test !any(q -> agent(q).finished, particles(bp))
end

@testset "tempering with zero-likelihood particles" begin
    # 3 of 100 particles can explain the observation, the rest have likelihood 0: the
    # 10% target is unreachable, so tempering bottoms out at α = 0 — still no NaN
    w0 = ones(100)
    L = [i <= 3 ? 1e-30 * i : 0.0 for i in 1:100]
    w, α = OW.temper(w0, L, 10.0)
    @test all(isfinite, w) && α == 0.0
    @test all(w[4:end] .== 0) && all(w[1:3] .> 0)
    # an ordinary update is untouched
    L = rand(MersenneTwister(46), 100)
    w, α = OW.temper(w0, L, 10.0)
    @test α == 1.0 && w ≈ L
end

@testset "filter: draft releases the imagined field doesn't explain" begin
    p = SwimParams(K = 1, current_speed = (0.0, 0.0))
    m = SwimPOMDP(p)
    # the agent on the feet of a faster leader that it can hold only in the draft, so the
    # draft never ends on its own
    lead = Swimmer(x = 500.0, v = 1.5, sight_timer = 5.0, sight_period = 10.0)
    ag = Swimmer(x = 500.0 - p.g_nom, v = 1.3, leader = 2, gap = p.g_nom)
    s = SwimState(0.0, SVector(0.0, 0.0), SVector(ag, lead))
    on_feet(b) = sum(w for (q, w) in weighted_particles(b) if following(agent(q)); init = 0.0) / weight_sum(b)
    stay = SwimAction(follow = true)
    gone = SwimObs(false, 0.0, 0.0, 0.0, false, false)      # "not following, nobody in reach"
    there = SwimObs(false, 0.0, 0.0, 0.0, true, true)
    function track(obs; hazard)
        up = belief_updater(m; n = 400, release_hazard = hazard, rng = MersenneTwister(47))
        b = initialize_belief(up, WeightedParticleBelief(fill(s, 400), ones(400)))
        f = Float64[]
        for o in obs
            b = update(up, b, stay, o)
            push!(f, on_feet(b))
        end
        return f
    end
    # the real draft has ended: without the hazard the belief stays on the feet (a
    # "phantom draft"); with it, it lets go within a few cycles and doesn't latch back on
    @test all(>(0.99), track(fill(gone, 8); hazard = 0.0))
    f = track(fill(gone, 8); hazard = 0.003)
    @test all(<(0.1), f[3:end])
    # while really drafting, one wrong flag moves almost nothing; both wrong at once (1%
    # of cycles) moves a fifth of the belief, for one cycle
    @test all(>(0.99), track([there, there, SwimObs(false, 0.0, 0.0, 0.0, false, true), there]; hazard = 0.003))
    f = track([there, there, gone, there, there]; hazard = 0.003)
    @test f[3] > 0.6 && all(>(0.98), f[4:end])
    # a released particle's leader is moved just out of reach; the agent stays put
    free = OW.setproperties(ag, (leader = 0, gap = 0.0))
    s2 = OW.leader_out_of_reach(p, SwimState(0.0, SVector(0.0, 0.0), SVector(free, lead)), 2)
    @test OW.nearest_leader(p, s2) == 0 && agent(s2) == free
    @test s2.swimmers[2].x - free.x ≈ p.g_max atol = 1e-5
end

@testset "filter: heading drift by sufficient statistics" begin
    p = SwimParams(K = 0, current_speed = (0.0, 0.0))
    m = SwimPOMDP(p)
    # the posterior: the prior with no data; concentrates on D/H with lots of solo swimming
    @test OW.drift_posterior(p, (0.0, 0.0)) == (0.0, p.σ_bias)
    μ, σ = OW.drift_posterior(p, (1e5, 1e5 * deg2rad(0.2)))
    @test μ ≈ deg2rad(0.2) rtol = 0.01
    @test σ < 0.05 * p.σ_bias
    # a belief collapsed onto one particle still spreads the drift as its posterior says
    s = rand(MersenneTwister(48), initialstate(m))
    st = SVector(100.0, 100.0 * deg2rad(0.1))
    b = SwimBelief(fill(s, 500), ones(500), fill(st, 500))
    up = belief_updater(m; n = 500, rng = MersenneTwister(49))
    bp = update(up, b, SwimAction(), SwimObs(false, 0.0, 0.0, 0.0, false, false))
    μ, σ = OW.drift_posterior(p, st)
    bs = [agent(q).b for q in particles(bp)]
    @test mean(bs) ≈ μ atol = 4σ / sqrt(500)
    @test std(bs) ≈ σ rtol = 0.15
    # a solo step adds its swimming time to every particle's statistics
    @test all(d -> d[1] ≈ st[1] + p.τ0, bp.drift)
end
