# OpenWaterPOMDP.jl
# Package entry point: imports, includes, exports. Include order matters (types before users of them).
module OpenWaterPOMDP

using Random
using StaticArrays
using Parameters: @with_kw
using ConstructionBase: setproperties
using POMDPs
using POMDPTools: ImplicitDistribution, HistoryRecorder, state_hist, action_hist, reward_hist
import POMDPTools
using ParticleFilters
using MCTS
using POMCPOW
using DataFrames: DataFrame, eachrow
using CSV
using Distributions: Normal, quantile, cdf
using Printf: @sprintf

export SwimParams, Swimmer, SwimState, SwimAction, AGENT
export SwimMDP, SwimPOMDP, SwimActionSpace, SwimObs, SwimObsDist
export SightEveryN, BaselineUpdater, BaselineMemory, CompensatingAimPolicy
export race_metrics, time_to_go, time_to_go_naive, time_to_go_draft, pursuit_time, compensating_aim
export SwimActionGenerator, SwimLeafValue, SwimPlanner, RootEstimates, pomcpow_planner, oracle_planner
export RaceCondition, condition_grid, condition_params, CURRENTS, PACE_PCTS, FIELD_SIZES
export PolicySpec, BaselineSpec, POMCPOWSpec, OracleSpec, CompensatingSpec, CertaintyEquivalentSpec, run_race, evaluate_policies
export CertaintyEquivalentPolicy
export initial_belief, belief_updater, belief_summary, Rejuvenation, SwimBelief, SwimFilter
export step_race, advance!, sample_initial_state, check_invariants
export agent, following, pausing, bearing_to_buoy, dist_to_buoy

include("params.jl")
include("types.jl")
include("dynamics.jl")
include("drafting.jl")
include("field.jl")
include("advance.jl")
include("observation.jl")
include("pomdp.jl")
include("belief.jl")
include("policies/baselines.jl")
include("policies/oracle.jl")
include("policies/planners.jl")
include("metrics.jl")
include("evaluation.jl")

end # module
