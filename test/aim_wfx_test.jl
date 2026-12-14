using Test
using ElemCo

@testset "AIM-WFX-3.0 Exporter Tests" begin
  @test ElemCo.AimInterface.lxyz_to_keith_type(0, 0, 0) == 1
  @test ElemCo.AimInterface.lxyz_to_keith_type(1, 0, 0) == 2
  @test ElemCo.AimInterface.lxyz_to_keith_type(2, 0, 0) == 5
  @test ElemCo.AimInterface.lxyz_to_keith_type(1, 1, 1) == 20
  @test ElemCo.AimInterface.lxyz_to_keith_type(4, 0, 0) == 21
  @test ElemCo.AimInterface.lxyz_to_keith_type(5, 0, 0) == 56
  @test ElemCo.AimInterface.lxyz_to_keith_type(0, 0, 5) == 36

  mktempdir() do tmpdir
    geometry = "H 0.0 0.0 0.0
                H 0.0 0.0 1.4"
    basis = "cc-pvdz"
    @ECinit

    # Silent hook test: run DF-HF and SA-GASSCF with ELEMCO_AIM_EXPORT_DIR set
    withenv("ELEMCO_AIM_EXPORT_DIR" => tmpdir, "ELEMCO_AIM_EXPORT_PREFIX" => "h2_dfhf") do
      @dfhf
    end
    wfx_hf = joinpath(tmpdir, "h2_dfhf.wfx")
    @test isfile(wfx_hf)
    txt_hf = read(wfx_hf, String)
    @test occursin("<AIM Extended WFX Version>", txt_hf)
    @test occursin("<Molecular Orbital Spin Types>", txt_hf)
    @test !occursin("<State Specific 1-RDMs>", txt_hf)

    # State-averaged SA-GASSCF export test
    @opt wf n_gas=1 gas_orbs="-" gas_min="[2]" gas_max="[2]" active="1-2" nstates=2 ms2=0
    withenv("ELEMCO_AIM_EXPORT_DIR" => tmpdir, "ELEMCO_AIM_EXPORT_PREFIX" => "h2_gasscf") do
      @dfmcscf
    end
    wfx_mc = joinpath(tmpdir, "h2_gasscf.wfx")
    @test isfile(wfx_mc)
    txt_mc = read(wfx_mc, String)
    @test occursin("<Extended MO Count>", txt_mc)
    @test occursin("<Extended MO Primitive Coefficients>", txt_mc)
    @test occursin("<State Specific 1-RDMs>", txt_mc)
    @test occursin("<Active 2-RDMs>", txt_mc)
    @test !occursin("<Molecular Orbital Spin Types>", txt_mc)

    explicit_wfx = joinpath(tmpdir, "explicit_state2.wfx")
    @export_wfx explicit_wfx state=2 title="H2 SA-GASSCF Root 2"
    @test isfile(explicit_wfx)
    @test occursin("<WFX State>\n 2\n</WFX State>", read(explicit_wfx, String))
  end
end
