using Test
using HDF5
using ElemCo

@testset "Canonical 14-Group AIM HDF5 Exporter Tests" begin
  expected_groups = (
    "geometry", "system", "basis", "orbitals", "rdm", "fields",
    "multicomponent", "integrals", "approx_density", "aim",
    "metadata", "trajectory", "response", "wfx_passthrough",
  )
  @test ElemCo.AimH5Interface.AIM_H5_CANONICAL_GROUPS == expected_groups

  mktempdir() do tmpdir
    geometry = "H 0.0 0.0 0.0
                H 0.0 0.0 1.4"
    basis = "cc-pvdz"
    @ECinit

    @opt wf n_gas=1 gas_orbs="-" gas_min="[2]" gas_max="[2]" active="1-2" nstates=2 ms2=0
    withenv("ELEMCO_AIM_EXPORT_DIR" => tmpdir, "ELEMCO_AIM_EXPORT_PREFIX" => "h2_gasscf") do
      @dfmcscf
    end

    h5_path = joinpath(tmpdir, "h2_gasscf.h5")
    @test isfile(h5_path)

    h5open(h5_path, "r") do f
      @test read_attribute(f, "format") == "aimh5"
      @test read_attribute(f, "format_version") == "1.0.0"
      @test read_attribute(f, "index_base") == 0
      @test read_attribute(f, "hdf5_libver") == "v110"
      for gname in expected_groups
        @test haskey(f, gname)
      end
      @test read(f["orbitals"]["mo_count"]) == 2
      @test read(f["rdm"]["state_specific_1rdm"]["block_count"]) == 2
      @test read(f["rdm"]["active_2rdm"]["block_count"]) == 2
      @test read_attribute(f["approx_density"], "present") == 0
    end
  end
end
