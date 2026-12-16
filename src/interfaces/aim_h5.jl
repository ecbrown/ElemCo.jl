"""
  AimH5Interface

Canonical 14-group `aimh5` `1.0.0` (`H5F_LIBVER_V110`) HDF5 wavefunction and field
exporter for `ElemCo.jl`.
"""
module AimH5Interface

using HDF5
using ..ElemCo.ECInfos
using ..ElemCo.AimInterface

export AIM_H5_CANONICAL_GROUPS, export_aim_h5, write_aim_h5

const _AIM_H5_LOCK = ReentrantLock()

const AIM_H5_CANONICAL_GROUPS = (
  "geometry",
  "system",
  "basis",
  "orbitals",
  "rdm",
  "fields",
  "multicomponent",
  "integrals",
  "approx_density",
  "aim",
  "metadata",
  "trajectory",
  "response",
  "wfx_passthrough",
)

function _make_ascii_dtype(nbytes::Integer)
  tid = HDF5.API.h5t_copy(HDF5.API.H5T_C_S1)
  HDF5.API.h5t_set_size(tid, Csize_t(nbytes))
  HDF5.API.h5t_set_strpad(tid, HDF5.API.H5T_STR_NULLTERM)
  HDF5.API.h5t_set_cset(tid, HDF5.API.H5T_CSET_ASCII)
  return tid
end

function _h5_create_tracked_group(loc_id, name::AbstractString, gcpl_id)
  return HDF5.API.h5g_create(
    loc_id, String(name), HDF5.API.H5P_DEFAULT, gcpl_id, HDF5.API.H5P_DEFAULT
  )
end

function _h5_put_str_attr(loc_id, name::AbstractString, val::AbstractString)
  s = String(val)
  bytes = zeros(UInt8, ncodeunits(s) + 1)
  copyto!(bytes, codeunits(s))
  tid = _make_ascii_dtype(length(bytes))
  sid = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
  aid = -1
  try
    aid = HDF5.API.h5a_create(
      loc_id, String(name), tid, sid, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve bytes HDF5.API.h5a_write(aid, tid, pointer(bytes))
  finally
    aid >= 0 && HDF5.API.h5a_close(aid)
    sid >= 0 && HDF5.API.h5s_close(sid)
    tid >= 0 && HDF5.API.h5t_close(tid)
  end
end

function _h5_put_i32_attr(loc_id, name::AbstractString, val::Integer)
  buf = Ref{Int32}(Int32(val))
  sid = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
  aid = -1
  try
    aid = HDF5.API.h5a_create(
      loc_id, String(name), HDF5.API.H5T_STD_I32LE, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve buf HDF5.API.h5a_write(aid, HDF5.API.H5T_NATIVE_INT32, buf)
  finally
    aid >= 0 && HDF5.API.h5a_close(aid)
    sid >= 0 && HDF5.API.h5s_close(sid)
  end
end

function _h5_put_i32_scalar(loc_id, name::AbstractString, val::Integer)
  buf = Ref{Int32}(Int32(val))
  sid = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
  did = -1
  try
    did = HDF5.API.h5d_create(
      loc_id, String(name), HDF5.API.H5T_STD_I32LE, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve buf HDF5.API.h5d_write(
      did, HDF5.API.H5T_NATIVE_INT32, HDF5.API.H5S_ALL, HDF5.API.H5S_ALL, HDF5.API.H5P_DEFAULT, buf
    )
  finally
    did >= 0 && HDF5.API.h5d_close(did)
    sid >= 0 && HDF5.API.h5s_close(sid)
  end
end

function _h5_put_f64_scalar(loc_id, name::AbstractString, val::Real)
  buf = Ref{Float64}(Float64(val))
  sid = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
  did = -1
  try
    did = HDF5.API.h5d_create(
      loc_id, String(name), HDF5.API.H5T_IEEE_F64LE, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve buf HDF5.API.h5d_write(
      did, HDF5.API.H5T_NATIVE_DOUBLE, HDF5.API.H5S_ALL, HDF5.API.H5S_ALL, HDF5.API.H5P_DEFAULT, buf
    )
  finally
    did >= 0 && HDF5.API.h5d_close(did)
    sid >= 0 && HDF5.API.h5s_close(sid)
  end
end

function _h5_put_str_scalar(loc_id, name::AbstractString, val::AbstractString)
  s = String(val)
  bytes = zeros(UInt8, ncodeunits(s) + 1)
  copyto!(bytes, codeunits(s))
  tid = _make_ascii_dtype(length(bytes))
  sid = HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)
  did = -1
  try
    did = HDF5.API.h5d_create(
      loc_id, String(name), tid, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve bytes HDF5.API.h5d_write(
      did, tid, HDF5.API.H5S_ALL, HDF5.API.H5S_ALL, HDF5.API.H5P_DEFAULT, pointer(bytes)
    )
  finally
    did >= 0 && HDF5.API.h5d_close(did)
    sid >= 0 && HDF5.API.h5s_close(sid)
    tid >= 0 && HDF5.API.h5t_close(tid)
  end
end

function _h5_put_typed_array(loc_id, name::AbstractString, h5_file_type, h5_mem_type, c_dims::Vector{HDF5.API.hsize_t}, data::Array)
  isempty(data) && return nothing
  sid = HDF5.API.h5s_create_simple(Cint(length(c_dims)), c_dims, C_NULL)
  did = -1
  try
    did = HDF5.API.h5d_create(
      loc_id, String(name), h5_file_type, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve data HDF5.API.h5d_write(
      did, h5_mem_type, HDF5.API.H5S_ALL, HDF5.API.H5S_ALL, HDF5.API.H5P_DEFAULT, pointer(data)
    )
  finally
    did >= 0 && HDF5.API.h5d_close(did)
    sid >= 0 && HDF5.API.h5s_close(sid)
  end
end

function _h5_put_i32_arr(loc_id, name::AbstractString, c_dims::Vector{HDF5.API.hsize_t}, data::Array{Int32})
  return _h5_put_typed_array(loc_id, name, HDF5.API.H5T_STD_I32LE, HDF5.API.H5T_NATIVE_INT32, c_dims, data)
end

function _h5_put_f64_arr(loc_id, name::AbstractString, c_dims::Vector{HDF5.API.hsize_t}, data::Array{Float64})
  return _h5_put_typed_array(loc_id, name, HDF5.API.H5T_IEEE_F64LE, HDF5.API.H5T_NATIVE_DOUBLE, c_dims, data)
end

function _h5_put_u8_arr(loc_id, name::AbstractString, c_dims::Vector{HDF5.API.hsize_t}, data::Vector{UInt8})
  return _h5_put_typed_array(loc_id, name, HDF5.API.H5T_STD_U8LE, HDF5.API.H5T_NATIVE_UINT8, c_dims, data)
end

function _h5_put_str_arr(loc_id, name::AbstractString, strs::AbstractVector{<:AbstractString}, stride::Int)
  n = length(strs)
  n == 0 && return nothing
  buf = zeros(UInt8, stride * n)
  for (i, s) in enumerate(strs)
    cu = codeunits(String(s))
    k = min(length(cu), stride - 1)
    if k > 0
      copyto!(buf, (i - 1) * stride + 1, cu, 1, k)
    end
  end
  tid = _make_ascii_dtype(stride)
  dims = HDF5.API.hsize_t[UInt64(n)]
  sid = HDF5.API.h5s_create_simple(Cint(1), dims, C_NULL)
  did = -1
  try
    did = HDF5.API.h5d_create(
      loc_id, String(name), tid, sid,
      HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT
    )
    GC.@preserve buf HDF5.API.h5d_write(
      did, tid, HDF5.API.H5S_ALL, HDF5.API.H5S_ALL, HDF5.API.H5P_DEFAULT, pointer(buf)
    )
  finally
    did >= 0 && HDF5.API.h5d_close(did)
    sid >= 0 && HDF5.API.h5s_close(sid)
    tid >= 0 && HDF5.API.h5t_close(tid)
  end
end

"""
    write_aim_h5(path::AbstractString, p::AimInterface.AimPayload)

Write `p::AimPayload` into a canonical 14-group `aimh5` `1.0.0` HDF5 file with
`H5F_LIBVER_V110` bounds, link/attribute creation-order tracking, and recursive mutex locking.
"""
function write_aim_h5(path::AbstractString, p::AimInterface.AimPayload)
  mkpath(dirname(abspath(path)))
  raw_wfx = Vector{UInt8}(codeunits(sprint(AimInterface.write_aim_wfx, p)))

  lock(_AIM_H5_LOCK) do
    fapl = -1
    fcpl = -1
    gcpl = -1
    fid = -1
    groups = Dict{String,typeof(fid)}()
    g_sec = -1
    g_up = -1
    gss = -1
    ga2 = -1
    try
      fapl = HDF5.API.h5p_create(HDF5.API.H5P_FILE_ACCESS)
      HDF5.API.h5p_set_libver_bounds(fapl, HDF5.API.H5F_LIBVER_V110, HDF5.API.H5F_LIBVER_V110)

      crt_order = HDF5.API.H5P_CRT_ORDER_TRACKED | HDF5.API.H5P_CRT_ORDER_INDEXED
      fcpl = HDF5.API.h5p_create(HDF5.API.H5P_FILE_CREATE)
      HDF5.API.h5p_set_link_creation_order(fcpl, crt_order)
      HDF5.API.h5p_set_attr_creation_order(fcpl, crt_order)

      gcpl = HDF5.API.h5p_create(HDF5.API.H5P_GROUP_CREATE)
      HDF5.API.h5p_set_link_creation_order(gcpl, crt_order)
      HDF5.API.h5p_set_attr_creation_order(gcpl, crt_order)

      fid = HDF5.API.h5f_create(String(path), HDF5.API.H5F_ACC_TRUNC, fcpl, fapl)

      # Root attributes (canonical aimh5 1.0.0 contract)
      _h5_put_i32_attr(fid, "index_base", 0)
      _h5_put_str_attr(fid, "format", "aimh5")
      _h5_put_str_attr(fid, "format_name", "AIM HDF5")
      _h5_put_str_attr(fid, "format_version", "1.0.0")
      _h5_put_str_attr(fid, "container_kind", "single_molecule")
      _h5_put_str_attr(fid, "units", "hartree_atomic_units")
      _h5_put_str_attr(fid, "source_format", "AIM-WFX-3.0")
      _h5_put_str_attr(fid, "title", p.title)
      _h5_put_str_attr(fid, "producer", "ElemCo.jl")
      _h5_put_str_attr(fid, "hdf5_libver", "v110")

      for gname in AIM_H5_CANONICAL_GROUPS
        groups[gname] = _h5_create_tracked_group(fid, gname, gcpl)
      end

      # 1. /geometry
      g_geom = groups["geometry"]
      n_atoms = length(p.atomic_numbers)
      _h5_put_i32_scalar(g_geom, "n_atoms", n_atoms)
      _h5_put_f64_arr(g_geom, "atomic_numbers", HDF5.API.hsize_t[UInt64(n_atoms)], Float64.(p.atomic_numbers))
      _h5_put_f64_arr(g_geom, "nuclear_charges", HDF5.API.hsize_t[UInt64(n_atoms)], Float64.(p.nuclear_charges))
      _h5_put_f64_arr(g_geom, "coordinates_bohr", HDF5.API.hsize_t[UInt64(n_atoms), UInt64(3)], Float64.(p.atom_coords))
      _h5_put_str_arr(g_geom, "atom_names", p.atom_names, 16)

      # 2. /system
      g_sys = groups["system"]
      _h5_put_str_scalar(g_sys, "title", p.title)
      _h5_put_str_scalar(g_sys, "keywords", p.keywords)
      _h5_put_str_scalar(g_sys, "model", p.model)
      _h5_put_f64_scalar(g_sys, "net_charge", Float64(p.net_charge))
      _h5_put_f64_scalar(g_sys, "n_electrons", p.n_electrons)
      _h5_put_i32_scalar(g_sys, "is_four_component", 0)
      _h5_put_i32_scalar(g_sys, "is_spinor", 0)
      _h5_put_i32_scalar(g_sys, "is_spin_free", 1)
      _h5_put_f64_scalar(g_sys, "c_au", AimInterface.AIM_C_AU)
      _h5_put_f64_scalar(g_sys, "xc_trunc_residual", 0.0)
      _h5_put_f64_scalar(g_sys, "horizon_lambda_c", 0.0)
      _h5_put_i32_scalar(g_sys, "pair_density_unavailable", p.pair_density_unavailable ? 1 : 0)
      _h5_put_i32_scalar(g_sys, "no_exchange", p.no_exchange ? 1 : 0)
      _h5_put_f64_scalar(g_sys, "energy_hartree", p.energy)
      _h5_put_f64_scalar(g_sys, "virial_ratio", p.virial)
      _h5_put_f64_scalar(g_sys, "n_alpha_electrons", Float64(p.n_alpha))
      _h5_put_f64_scalar(g_sys, "n_beta_electrons", Float64(p.n_beta))
      _h5_put_i32_scalar(g_sys, "multiplicity", p.multiplicity)
      _h5_put_str_scalar(g_sys, "aim_extended_wfx_version", "3.0")

      # 3. /basis
      g_bas = groups["basis"]
      g_sec = _h5_create_tracked_group(g_bas, "electronic_scalar", gcpl)
      g_up = _h5_create_tracked_group(g_sec, "unrolled_primitives", gcpl)
      np = length(p.prims)
      _h5_put_i32_scalar(g_up, "n_primitives", np)
      _h5_put_i32_arr(g_up, "center_index", HDF5.API.hsize_t[UInt64(np)], Int32[pr.center - 1 for pr in p.prims])
      _h5_put_i32_arr(g_up, "lx", HDF5.API.hsize_t[UInt64(np)], Int32[pr.lx for pr in p.prims])
      _h5_put_i32_arr(g_up, "ly", HDF5.API.hsize_t[UInt64(np)], Int32[pr.ly for pr in p.prims])
      _h5_put_i32_arr(g_up, "lz", HDF5.API.hsize_t[UInt64(np)], Int32[pr.lz for pr in p.prims])
      _h5_put_f64_arr(g_up, "exponents", HDF5.API.hsize_t[UInt64(np)], Float64[pr.alpha for pr in p.prims])

      # 4. /orbitals
      g_orb = groups["orbitals"]
      _h5_put_i32_scalar(g_orb, "mo_count", p.n_mo_occ)
      _h5_put_f64_arr(g_orb, "occupations", HDF5.API.hsize_t[UInt64(p.n_mo_occ)], Float64.(p.mo_occ))
      _h5_put_f64_arr(g_orb, "prim_coeffs_re", HDF5.API.hsize_t[UInt64(p.n_mo_occ), UInt64(np)], Float64.(p.mo_C_occ))
      if length(p.mo_eps) == p.n_mo_occ
        _h5_put_f64_arr(g_orb, "energies_hartree", HDF5.API.hsize_t[UInt64(p.n_mo_occ)], Float64.(p.mo_eps))
      end
      if isempty(p.state_1rdms) && !isempty(p.mo_spin)
        _h5_put_str_arr(g_orb, "spin_types", p.mo_spin, 16)
      end
      if !isempty(p.state_1rdms) && size(p.mo_C_ext, 2) > 0
        n_ext = size(p.mo_C_ext, 2)
        _h5_put_i32_scalar(g_orb, "extended_mo_count", n_ext)
        _h5_put_f64_arr(g_orb, "extended_prim_coeffs_re", HDF5.API.hsize_t[UInt64(n_ext), UInt64(np)], Float64.(p.mo_C_ext))
      end

      # 5. /rdm
      g_rdm = groups["rdm"]
      if !isempty(p.state_1rdms)
        gss = _h5_create_tracked_group(g_rdm, "state_specific_1rdm", gcpl)
        nblk = length(p.state_1rdms)
        dim = size(p.state_1rdms[1], 1)
        mats = Array{Float64}(undef, dim, dim, nblk)
        for b in 1:nblk
          mats[:, :, b] .= permutedims(p.state_1rdms[b], (2, 1))
        end
        _h5_put_i32_scalar(gss, "block_count", nblk)
        _h5_put_i32_scalar(gss, "dimension", dim)
        _h5_put_i32_arr(gss, "state_index", HDF5.API.hsize_t[UInt64(nblk)], Int32[b - 1 for b in 1:nblk])
        _h5_put_str_arr(gss, "kind", fill("CI_UNRELAXED", nblk), 32)
        _h5_put_f64_arr(gss, "matrices", HDF5.API.hsize_t[UInt64(nblk), UInt64(dim), UInt64(dim)], mats)

        if !isempty(p.act_mo_idx) && !isempty(p.active_2rdms)
          ga2 = _h5_create_tracked_group(g_rdm, "active_2rdm", gcpl)
          n_act = length(p.act_mo_idx)
          nblk2 = length(p.active_2rdms)
          n4 = n_act * n_act * n_act * n_act
          tens = Array{Float64}(undef, n4, nblk2)
          for b in 1:nblk2
            tens[:, b] .= vec(permutedims(p.active_2rdms[b], (4, 3, 2, 1)))
          end
          _h5_put_i32_scalar(ga2, "n_active", n_act)
          _h5_put_i32_arr(ga2, "active_mo_indices", HDF5.API.hsize_t[UInt64(n_act)], Int32[idx - 1 for idx in p.act_mo_idx])
          _h5_put_i32_scalar(ga2, "block_count", nblk2)
          _h5_put_i32_arr(ga2, "state_index", HDF5.API.hsize_t[UInt64(nblk2)], Int32[b - 1 for b in 1:nblk2])
          _h5_put_f64_arr(ga2, "tensors", HDF5.API.hsize_t[UInt64(nblk2), UInt64(n4)], tens)
        end
      end

      # 8. /integrals
      _h5_put_i32_scalar(groups["integrals"], "has_integrals", 0)

      # 9. /approx_density
      _h5_put_i32_attr(groups["approx_density"], "present", 0)

      # 10. /aim
      g_aim = groups["aim"]
      _h5_put_str_scalar(g_aim, "status", "pending")
      _h5_put_i32_scalar(g_aim, "has_topology", 0)
      _h5_put_i32_scalar(g_aim, "has_basins", 0)
      _h5_put_i32_scalar(g_aim, "has_iqa", 0)

      # 11. /metadata
      g_meta = groups["metadata"]
      _h5_put_str_scalar(g_meta, "producer", "ElemCo.jl")
      _h5_put_str_scalar(g_meta, "format_version", "1.0.0")
      _h5_put_str_scalar(g_meta, "wfx_source_tag", "AIM-WFX-3.0  ElemCo.jl")
      _h5_put_str_scalar(g_meta, "molecule_title", p.title)

      # 14. /wfx_passthrough
      if !isempty(raw_wfx)
        _h5_put_u8_arr(groups["wfx_passthrough"], "raw_wfx_text", HDF5.API.hsize_t[UInt64(length(raw_wfx))], raw_wfx)
      end
    finally
      ga2 >= 0 && HDF5.API.h5g_close(ga2)
      gss >= 0 && HDF5.API.h5g_close(gss)
      g_up >= 0 && HDF5.API.h5g_close(g_up)
      g_sec >= 0 && HDF5.API.h5g_close(g_sec)
      for gname in reverse(AIM_H5_CANONICAL_GROUPS)
        gid = get(groups, gname, -1)
        gid >= 0 && HDF5.API.h5g_close(gid)
      end
      fid >= 0 && HDF5.API.h5f_close(fid)
      gcpl >= 0 && HDF5.API.h5p_close(gcpl)
      fcpl >= 0 && HDF5.API.h5p_close(fcpl)
      fapl >= 0 && HDF5.API.h5p_close(fapl)
    end
  end
  return path
end

"""
    export_aim_h5(EC::ECInfo, path::AbstractString; state=0, title="", method_hint="", energy=nothing, rdm=nothing)

Export `EC` wavefunction and reduced density matrices into a canonical 14-group `aimh5` `1.0.0` HDF5 file.
`state=0` selects the default first root; positive indices are one-based and out-of-range
requests raise `ArgumentError`.
"""
function export_aim_h5(EC::ECInfo, path::AbstractString;
                       state::Int=0,
                       title::AbstractString="",
                       method_hint::AbstractString="",
                       energy::Union{Nothing,Real}=nothing,
                       rdm=nothing)
  payload = collect_aim_payload(EC; state=state, title=title, method_hint=method_hint, energy=energy, rdm=rdm)
  return write_aim_h5(path, payload)
end

function __init__()
  AimInterface._AIM_H5_HOOK[] = (EC, path, payload) -> write_aim_h5(path, payload)
end

end # module
