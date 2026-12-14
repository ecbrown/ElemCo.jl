"""
  AimDirectInterface

Optional direct C17 bridge to amalgamated `libaim` 0.0.1 (`AIM_DIRECT=OFF` by default).
"""
module AimDirectInterface

using Libdl
using ..ElemCo.ECInfos
using ..ElemCo.AimInterface

export find_aim_direct_library, has_direct_libaim, aim_direct_version, run_aim_direct

function find_aim_direct_library()
  env_path = strip(get(ENV, "ELEMCO_AIM_DIRECT_LIB", ""))
  if !isempty(env_path) && isfile(env_path)
    return env_path
  end
  ext = Libdl.dlext
  root = dirname(dirname(@__DIR__))
  for cand in (
    joinpath(root, "lib", "aim_direct", "build", "libelemco_aim_direct.$(ext)"),
    joinpath(root, "lib", "aim_direct", "build", "Release", "libelemco_aim_direct.$(ext)"),
  )
    isfile(cand) && return cand
  end
  return nothing
end

const _AIM_DIRECT_LOCK = ReentrantLock()
const _AIM_DIRECT_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _AIM_DIRECT_PATH = Ref{String}("")

function _open_aim_direct_library()::Ptr{Cvoid}
  lib = find_aim_direct_library()
  isnothing(lib) && return C_NULL
  lock(_AIM_DIRECT_LOCK) do
    if _AIM_DIRECT_HANDLE[] != C_NULL && _AIM_DIRECT_PATH[] == lib
      return _AIM_DIRECT_HANDLE[]
    end
    h = Libdl.dlopen(lib)
    _AIM_DIRECT_HANDLE[] = h
    _AIM_DIRECT_PATH[] = lib
    return h
  end
end

function has_direct_libaim()::Bool
  return try
    h = _open_aim_direct_library()
    h != C_NULL && ccall(Libdl.dlsym(h, :elemco_aim_direct_enabled), Int32, ()) == 1
  catch
    false
  end
end

function aim_direct_version()
  h = _open_aim_direct_library()
  h == C_NULL && return nothing
  maj = Ref{Int32}(0)
  min = Ref{Int32}(0)
  pat = Ref{Int32}(0)
  rc = ccall(
    Libdl.dlsym(h, :elemco_aim_direct_version), Int32,
    (Ptr{Int32}, Ptr{Int32}, Ptr{Int32}),
    maj, min, pat
  )
  rc == 0 || return nothing
  return VersionNumber(maj[], min[], pat[])
end

"""
    run_aim_direct(EC::ECInfo; state=0, n_threads=0, n_theta=16, n_phi=32, n_rad=64, compute_iqa=true)

Run in-process `libaim` critical-point search and atomic basin / IQA integration directly from
`EC::ECInfo` when built with `-DAIM_DIRECT=ON`.
"""
function run_aim_direct(EC::ECInfo;
                        state::Int=0,
                        n_threads::Int=0,
                        n_theta::Int=16,
                        n_phi::Int=32,
                        n_rad::Int=64,
                        compute_iqa::Bool=true)
  h = _open_aim_direct_library()
  has_direct_libaim() || error(
    "AIM_DIRECT bridge is disabled or not built. Build lib/aim_direct with -DAIM_DIRECT=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON."
  )

  p = collect_aim_payload(EC; state=state)
  n_atoms = length(p.atomic_numbers)
  n_prims = length(p.prims)
  n_mo = p.n_mo_occ

  nuclear_charges = Float64.(p.nuclear_charges)
  atom_xyz = vec(Float64.(p.atom_coords)) # column-major (3, n_atoms) == C row-major [atom][x,y,z]
  prim_ctr0 = Int32[pr.center - 1 for pr in p.prims]
  prim_type = Int32[pr.ptype for pr in p.prims]
  prim_lxyz = Vector{Int32}(undef, 3 * n_prims)
  for (i, pr) in enumerate(p.prims)
    prim_lxyz[3 * i - 2] = Int32(pr.lx)
    prim_lxyz[3 * i - 1] = Int32(pr.ly)
    prim_lxyz[3 * i]     = Int32(pr.lz)
  end
  prim_exps = Float64[pr.alpha for pr in p.prims]

  mo_occ = Float64.(p.mo_occ)
  mo_C = vec(Float64.(p.mo_C_occ)) # column-major (n_prims, n_mo) == C row-major [mo][prim]

  target_st = p.wfx_state > 0 ? p.wfx_state : 1
  has_ss = !isempty(p.state_1rdms)
  rdm1_mo = has_ss ? vec(permutedims(Float64.(p.state_1rdms[target_st][1:n_mo, 1:n_mo]), (2, 1))) : Float64[]
  rdm1_ptr = has_ss ? pointer(rdm1_mo) : Ptr{Float64}(C_NULL)

  has_a2 = !isempty(p.act_mo_idx) && !isempty(p.active_2rdms)
  act0 = has_a2 ? Int32[idx - 1 for idx in p.act_mo_idx] : Int32[]
  inact0 = has_a2 ? Int32[i - 1 for i in 1:n_mo if !(i in p.act_mo_idx)] : Int32[]
  d1_act = if has_a2 && has_ss
    vec(permutedims(Float64.(p.state_1rdms[target_st][p.act_mo_idx, p.act_mo_idx]), (2, 1)))
  else
    Float64[]
  end
  p2_act = has_a2 ? vec(permutedims(Float64.(p.active_2rdms[target_st]), (4, 3, 2, 1))) : Float64[]

  counts_nbrc = zeros(Int32, 4)
  euler = Ref{Int32}(0)
  atoms_flat = zeros(Float64, 14 * n_atoms)
  summary4 = zeros(Float64, 4)

  rc = GC.@preserve nuclear_charges atom_xyz prim_ctr0 prim_type prim_lxyz prim_exps mo_occ mo_C rdm1_mo act0 inact0 d1_act p2_act begin
    ccall(
      Libdl.dlsym(h, :elemco_aim_direct_analyze_raw), Int32,
      (Int32, Ptr{Float64}, Ptr{Float64},
       Int32, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Float64},
       Int32, Ptr{Float64}, Ptr{Float64}, Ptr{Float64},
       Int32, Ptr{Int32}, Int32, Ptr{Int32}, Ptr{Float64}, Ptr{Float64},
       Int32, Int32, Int32, Int32, Int32,
       Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}),
      Int32(n_atoms), nuclear_charges, atom_xyz,
      Int32(n_prims), prim_ctr0, prim_type, prim_lxyz, prim_exps,
      Int32(n_mo), mo_occ, mo_C, rdm1_ptr,
      Int32(length(inact0)), isempty(inact0) ? Ptr{Int32}(C_NULL) : pointer(inact0),
      Int32(length(act0)), isempty(act0) ? Ptr{Int32}(C_NULL) : pointer(act0),
      isempty(d1_act) ? Ptr{Float64}(C_NULL) : pointer(d1_act),
      isempty(p2_act) ? Ptr{Float64}(C_NULL) : pointer(p2_act),
      Int32(n_threads), Int32(n_theta), Int32(n_phi), Int32(n_rad), Int32(compute_iqa ? 1 : 0),
      counts_nbrc, euler, atoms_flat, summary4
    )
  end

  return (
    status=Int(rc),
    poincare_hopf_counts=(n=Int(counts_nbrc[1]), b=Int(counts_nbrc[2]), r=Int(counts_nbrc[3]), c=Int(counts_nbrc[4])),
    euler_characteristic=Int(euler[]),
    atoms_flat=reshape(atoms_flat, 14, n_atoms),
    summary=summary4,
  )
end

end # module
