@testitem "sa_gasscf" tags=[:df, :mcscf, :quick] begin
using LinearAlgebra
using ElemCo

@testset "SA-GASSCF (N_GAS=1..8), Inter-GAS Rotations, and Active 2-RDMs" begin
  # 1. Pure GAS partition & determinant count validation for N_GAS = 1..8
  for ngas in 1:8
    orbs = fill(1, ngas)
    bounds = [(0, 2) for _ in 1:ngas]
    spec = ElemCo.DFMCSCF.build_gas_spec(ngas, ngas, orbs, bounds, false)
    @test spec.n_gas == ngas
    if ngas > 1
      @test length(spec.inter_gas_pairs) == ngas * (ngas - 1) ÷ 2
    else
      @test isempty(spec.inter_gas_pairs)
    end
    n_alpha = cld(ngas, 2)
    n_beta = ngas - n_alpha
    basis = ElemCo.DFMCSCF.build_gas_basis(ngas, n_alpha, n_beta, spec)
    @test length(basis.dets) == binomial(ngas, n_alpha) * binomial(ngas, n_beta)
  end

  # 2. Single-state CASSCF (N_GAS=1) on LiH CAS(2,2) / cc-pVDZ
  geometry = "Li 0.0 0.0 0.0
              H  0.0 0.0 3.015"
  basis = Dict("ao" => "cc-pVDZ", "jkfit" => "cc-pvtz-jkfit", "mpfit" => "cc-pvdz-rifit")

  @opt wf active="(2,2)"
  @opt mcscf nstates=1 gas_orbs=Int[] gas_bounds=Tuple{Int,Int}[]
  E_cas = @dfmcscf
  @test isfinite(E_cas)
  @test haskey(EC.wf_extras, "mcscf")
  mc1 = EC.wf_extras["mcscf"]
  @test mc1["n_gas"] == 1
  @test mc1["nstates"] == 1
  @test abs(tr(mc1["D1_sa"]) - 2.0) < 1e-10
  p2_tr1 = sum(mc1["P2_sa"][t, t, v, v] for t in 1:2, v in 1:2)
  @test abs(p2_tr1 - 2.0 * 1.0) < 1e-10

  # 3. State-averaged SA-GASSCF (N_GAS=2, nstates=2, unequal weights) on H2O
  geometry = joinpath(@__DIR__, "files", "h2o.xyz")
  @opt wf active="(4,4)" ms2=0 charge=0
  @opt mcscf nstates=2 weights=[0.7, 0.3] gas_orbs=[2, 2] gas_bounds=[(2, 4), (0, 2)]
  E_sa = @dfmcscf
  @test isfinite(E_sa)
  mc2 = EC.wf_extras["mcscf"]
  @test mc2["n_gas"] == 2
  @test mc2["nstates"] == 2
  @test isapprox(sum(mc2["weights"]), 1.0; atol=1e-12)
  @test length(mc2["state_energies"]) == 2
  @test mc2["state_energies"][1] <= mc2["state_energies"][2] + 1e-10
  @test isapprox(E_sa, dot(mc2["weights"], mc2["state_energies"]); atol=1e-10)
  @test abs(tr(mc2["D1_sa"]) - 4.0) < 1e-10
  p2_tr2 = sum(mc2["P2_sa"][t, t, v, v] for t in 1:4, v in 1:4)
  @test abs(p2_tr2 - 4.0 * 3.0) < 1e-10
  for r in 1:2
    @test abs(tr(mc2["D1_states"][r]) - 4.0) < 1e-10
    pr_tr = sum(mc2["P2_states"][r][t, t, v, v] for t in 1:4, v in 1:4)
    @test abs(pr_tr - 4.0 * 3.0) < 1e-10
  end
end
end
