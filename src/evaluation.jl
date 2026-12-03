# evaluation.jl
#
# Evaluation harness shared by the scripts in experiments/:
#   - the condition grid: current strength × agent pace (as a percentile of the field's
#     pace distribution) × field size
#   - policy specs: rule-based baselines, POMCPOW, the DPW oracle, and the
#     current-compensating heuristic
#   - run_race: one race for one (params, policy, seed); seeds are paired, so every
#     policy sees the same initial race state and the same simulation random stream
#   - evaluate_policies: all (condition, policy, seed) jobs on all threads, as a DataFrame

"""An evaluation condition: current speed (m/s, cross-course), agent pace percentile, field size."""
struct RaceCondition
    current::Float64
    pace_pct::Int
    K::Int
end

const CURRENTS = (0.0, 0.15, 0.3)
const PACE_PCTS = (25, 50, 75)
const FIELD_SIZES = (0, 5, 10)

"""The default grid: every combination of `CURRENTS`, `PACE_PCTS` and `FIELD_SIZES`."""
condition_grid() = vec([RaceCondition(c, q, K) for c in CURRENTS, q in PACE_PCTS, K in FIELD_SIZES])

"""
    condition_params(c; overrides...)

Params for condition `c`: current speed fixed at `c.current` (direction still drawn from
the cross-course prior), agent pace at the `c.pace_pct` percentile of the field's pace
distribution, `c.K` field swimmers. Other params from `overrides`, else defaults.
"""
function condition_params(c::RaceCondition; overrides...)
    base = SwimParams(; overrides...)
    v = base.field_pace_mean + base.field_pace_std * quantile(Normal(), c.pace_pct / 100)
    return SwimParams(; overrides..., K = c.K, v_agent = v, current_speed = (c.current, c.current))
end

abstract type PolicySpec end

"""Sight-every-N baseline, drafting never or always (observation-based)."""
struct BaselineSpec <: PolicySpec
    N::Int
    draft::Bool
end

"""
POMCPOW with the particle filter. The defaults are the final design (docs/pomdp_v1.md
§4). The fields under "ablations" reproduce the variants tried along the way; they
are not tuned and some (marked) do nothing with the default `turn_mode`.
"""
@with_kw struct POMCPOWSpec <: PolicySpec
    tree_queries::Int = 1000
    max_time::Float64 = Inf
    max_depth::Int = 30
    c::Float64 = 10.0                # UCB exploration constant, seconds
    n_particles::Int = 1000
    turn_mode::Symbol = :observed    # leak-free steering, search over sighting and drafting
    shaped::Bool = true              # potential-based reward shaping (variance reduction)
    obs_bins::NTuple{3,Float64} = (deg2rad(5.0), 0.2, 10.0)   # planner-only sight bins (bearing, log-range, offset); zeros = exact
    rollout_steps::Int = 100         # cap on the leaf rollout, cycles (it stops at the first re-aim)
    # ablations (see docs/pomdp_v1.md §4, "How we got here")
    sight_prob::Float64 = 0.3        # chance of proposing a sight; turn_mode = :search only
    follow_prob::Float64 = 0.7       # chance of proposing "follow" (× chance a leader is in reach); :search only
    first_aim::Symbol = :compensating   # sensible action's aim, :compensating or :naive; :search only
    final::Symbol = :maxq            # final action: :maxq (highest value) or :maxtries (most visited)
    k_observation::Float64 = 4.0     # observation widening: at most k·N^α branches per action
    alpha_observation::Float64 = 0.25
end

"""DPW oracle on the fully observed problem."""
@with_kw struct OracleSpec <: PolicySpec
    n_iterations::Int = 1000
    max_time::Float64 = Inf
    depth::Int = 30
    c::Float64 = 10.0
    turn_mode::Symbol = :observed    # must match POMCPOW's for a fair comparison
    sight_prob::Float64 = 0.3        # used only with turn_mode = :search
    follow_prob::Float64 = 0.7
    rollout_steps::Int = 100
end

"""Current-compensating aim on the fully observed problem."""
struct CompensatingSpec <: PolicySpec end

"""Belief-based compensating aim with a fixed sight interval, no search."""
struct CertaintyEquivalentSpec <: PolicySpec
    N::Int
end

label(s::BaselineSpec) = "sight$(s.N)" * (s.draft ? "_draft" : "")
label(s::POMCPOWSpec) = "pomcpow"
label(s::OracleSpec) = "oracle"
label(::CompensatingSpec) = "compensating"
label(s::CertaintyEquivalentSpec) = "ce_sight$(s.N)"
family(::CertaintyEquivalentSpec) = "certainty_equivalent"
family(s::BaselineSpec) = s.draft ? "baseline_draft" : "baseline"
family(s::PolicySpec) = label(s)

# Separate, reproducible random streams for each job and each use within it.
job_rng(seed, tag) = MersenneTwister(hash((seed, tag)))

function simulate_spec(spec::BaselineSpec, p, s0, seed)
    m = SwimPOMDP(p)
    pol = SightEveryN(spec.N; draft = spec.draft, δmax = p.δmax)
    up = updater(pol)
    return run_trace(m, pol, up, initialize_belief(up, nothing), s0, job_rng(seed, :sim))
end

function simulate_spec(spec::POMCPOWSpec, p, s0, seed)
    m = SwimPOMDP(p)
    planner = pomcpow_planner(m; spec.tree_queries, spec.max_time, spec.max_depth, spec.c,
                              spec.sight_prob, spec.follow_prob, spec.obs_bins,
                              spec.k_observation, spec.alpha_observation, spec.final, spec.first_aim,
                              spec.shaped, spec.rollout_steps, spec.turn_mode,
                              rng = job_rng(seed, :planner))
    up = belief_updater(m; n = spec.n_particles, rng = job_rng(seed, :filter))
    b0 = initial_belief(m, s0, spec.n_particles, job_rng(seed, :belief))
    return run_trace(m, planner, up, b0, s0, job_rng(seed, :sim))
end

function simulate_spec(spec::OracleSpec, p, s0, seed)
    m = SwimMDP(p)
    planner = oracle_planner(m; spec.n_iterations, spec.max_time, spec.depth, spec.c,
                             spec.rollout_steps, spec.turn_mode, spec.sight_prob, spec.follow_prob,
                             rng = job_rng(seed, :planner))
    return run_trace(m, planner, s0, job_rng(seed, :sim))
end

function simulate_spec(spec::CertaintyEquivalentSpec, p, s0, seed)
    m = SwimPOMDP(p)
    pol = CertaintyEquivalentPolicy(p, spec.N; rng = job_rng(seed, :planner))
    up = belief_updater(m; rng = job_rng(seed, :filter))
    b0 = initial_belief(m, s0, 1000, job_rng(seed, :belief))
    return run_trace(m, pol, up, b0, s0, job_rng(seed, :sim))
end

simulate_spec(::CompensatingSpec, p, s0, seed) =
    run_trace(SwimMDP(p), CompensatingAimPolicy(p), s0, job_rng(seed, :sim))

"""
    run_race(p, spec, seed)

One race: the initial state is drawn from `seed` alone, so it is the same for every
policy. Returns the race metrics plus the policy label and wall-clock time per decision.
"""
function run_race(p::SwimParams, spec::PolicySpec, seed::Integer)
    s0 = rand(job_rng(seed, :init), initialstate(SwimMDP(p)))
    wall = @elapsed hist = simulate_spec(spec, p, s0, seed)
    m = race_metrics(hist)
    return (; policy = label(spec), family = family(spec), seed, m...,
            secs_per_decision = wall / max(m.steps, 1))
end

"""
    evaluate_policies(conditions, specs, seeds; overrides = (;), progress = true, checkpoint = nothing)

Run every (condition, policy spec, seed) combination on all threads. `specs` is either
a vector of specs used for every condition, or a function `cond -> vector of specs`.
Returns a DataFrame with one row per race. A race that throws is logged and recorded
with `time = NaN` and the message in the `error` column.

With `checkpoint = "path.csv"`, every finished race is appended to that file at once,
and races already in it (same condition, policy label and seed) are skipped. An
interrupted run therefore resumes where it left off when started again with the same
checkpoint; the returned DataFrame contains the earlier rows as well.
"""
function evaluate_policies(conditions, specs, seeds; overrides = (;), progress::Bool = true,
                  checkpoint::Union{Nothing,AbstractString} = nothing)
    spec_fn = specs isa Function ? specs : (_ -> specs)
    jobs = [(c, s, seed) for c in conditions for s in spec_fn(c) for seed in seeds]
    key(cur, q, K, pol, seed) = (Float64(cur), Int(q), Int(K), String(pol), Int(seed))
    done_keys = Set{Tuple{Float64,Int,Int,String,Int}}()
    if checkpoint !== nothing && isfile(checkpoint)
        for r in eachrow(CSV.read(checkpoint, DataFrame))
            push!(done_keys, key(r.current, r.pace_pct, r.K, r.policy, r.seed))
        end
    end
    todo = [j for j in jobs if key(j[1].current, j[1].pace_pct, j[1].K, label(j[2]), j[3]) ∉ done_keys]
    progress && checkpoint !== nothing &&
        @info "$(length(jobs) - length(todo)) of $(length(jobs)) races already in $checkpoint; running $(length(todo))"
    rows = Vector{Any}(undef, length(todo))
    done = Threads.Atomic{Int}(0)
    lock = ReentrantLock()
    t0 = time()
    Threads.@threads :dynamic for i in eachindex(todo)
        c, spec, seed = todo[i]
        r = try
            (; run_race(condition_params(c; overrides...), spec, seed)..., error = "")
        catch e                                   # record the failure, keep going
            msg = sprint(showerror, e)
            @warn "race failed" c spec seed msg
            (; policy = label(spec), family = family(spec), seed, time = NaN, finished = false,
             distance = NaN, sights = 0, draft_time = NaN, max_offline = NaN, steps = 0,
             secs_per_decision = NaN, error = first(msg, 300))
        end
        rows[i] = (; current = c.current, pace_pct = c.pace_pct, K = c.K, r...)
        if checkpoint !== nothing
            Base.@lock lock CSV.write(checkpoint, DataFrame([rows[i]]); append = isfile(checkpoint))
        end
        n = Threads.atomic_add!(done, 1) + 1
        if progress && (n % max(1, length(todo) ÷ 100) == 0 || n == length(todo))
            @info @sprintf("%d / %d races (%.0f s)", n, length(todo), time() - t0)
        end
    end
    checkpoint === nothing && return DataFrame(rows)
    return CSV.read(checkpoint, DataFrame)
end
