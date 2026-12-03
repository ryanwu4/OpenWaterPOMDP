using Test
using Statistics
using OpenWaterPOMDP

@testset "OpenWaterPOMDP" begin
    include("test_simulator.jl")
    include("test_pomdp.jl")
    include("test_harness.jl")
end
