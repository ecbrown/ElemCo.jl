using Test
using ElemCo

@testset "Optional AIM_DIRECT Bridge Tests" begin
  # Default build has AIM_DIRECT=OFF cleanly disabled unless built with -DAIM_DIRECT=ON
  if !has_direct_libaim()
    @test ElemCo.AimDirectInterface.aim_direct_version() === nothing
  else
    ver = ElemCo.AimDirectInterface.aim_direct_version()
    @test ver isa VersionNumber
  end
end
