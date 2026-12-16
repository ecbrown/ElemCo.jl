"""
  AimInterface

Standalone AIM-WFX-3.0 / PGA-WFX-2.0 wavefunction and reduced density matrix exporter
for `ElemCo.jl`, plus an optional silent `ELEMCO_AIM_EXPORT_DIR` post-run hook.
"""
module AimInterface

using LinearAlgebra
using Printf
using ..ElemCo.Utils
using ..ElemCo.ECInfos
using ..ElemCo.QMTensors
using ..ElemCo.MSystems
using ..ElemCo.BasisSets
using ..ElemCo.Wavefunctions
using ..ElemCo.OrbTools

export lxyz_to_keith_type, basis_to_raw_primitives, collect_aim_payload
export write_aim_wfx, export_aim_wfx, aim_post_run_hook!

const AIM_MAX_ANGULAR_MOMENTUM = 8
const AIM_C_AU = 137.035999084

const _AIM_H5_HOOK = Ref{Any}(nothing)
const _AIM_WFX_ELEMENTS = (
  "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
  "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
  "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
  "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
  "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
  "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
  "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
  "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
  "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
  "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
)

const _AIM_KEITH_TAB35 = (
  (0, 0, 0),
  (1, 0, 0), (0, 1, 0), (0, 0, 1),
  (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1),
  (3, 0, 0), (0, 3, 0), (0, 0, 3),
  (2, 1, 0), (2, 0, 1), (0, 2, 1),
  (1, 2, 0), (1, 0, 2), (0, 1, 2),
  (1, 1, 1),
  (4, 0, 0), (0, 4, 0), (0, 0, 4),
  (3, 1, 0), (3, 0, 1), (1, 3, 0), (0, 3, 1), (1, 0, 3), (0, 1, 3),
  (2, 2, 0), (2, 0, 2), (0, 2, 2),
  (2, 1, 1), (1, 2, 1), (1, 1, 2),
)

struct RawPrimitive
  center::Int
  lx::Int
  ly::Int
  lz::Int
  ptype::Int
  alpha::Float64
end

struct ShellPoly
  coeffs::Vector{Float64}
  lx::Vector{Int}
  ly::Vector{Int}
  lz::Vector{Int}
end

struct AimPayload
  title::String
  keywords::String
  model::String
  atom_names::Vector{String}
  atomic_numbers::Vector{Int}
  nuclear_charges::Vector{Float64}
  atom_coords::Matrix{Float64}   # (3, n_atoms) in Bohr
  prims::Vector{RawPrimitive}
  mo_C_occ::Matrix{Float64}      # (n_prims, n_mo_occ)
  mo_C_ext::Matrix{Float64}      # (n_prims, n_mo_ext) — extended MOs beyond n_mo_occ
  mo_occ::Vector{Float64}        # length n_mo_occ
  mo_eps::Vector{Float64}        # length n_mo_occ (canonical/NO eigenvalues)
  mo_spin::Vector{String}        # empty unless single-determinant HF without state-specific 1-RDM
  n_mo_occ::Int
  n_mo_total::Int                # >= n_mo_occ
  net_charge::Int
  n_electrons::Float64
  n_alpha::Int
  n_beta::Int
  multiplicity::Int
  energy::Float64
  virial::Float64
  pair_density_unavailable::Bool
  no_exchange::Bool
  wfx_state::Int                 # 0 when unspecified, else 1-based selected state
  state_1rdms::Vector{Matrix{Float64}}   # each (n_mo_total, n_mo_total) when state-specific
  state_energies::Vector{Float64}
  state_weights::Vector{Float64}
  act_mo_idx::Vector{Int}        # 1-based MO indices into 1..n_mo_total
  active_2rdms::Vector{Array{Float64,4}} # chemist (n_act, n_act, n_act, n_act)
  method_tag::String
end

function _element_symbol(z::Int, fallback::AbstractString)
  if 1 <= z <= length(_AIM_WFX_ELEMENTS)
    return _AIM_WFX_ELEMENTS[z]
  end
  s = strip(String(fallback))
  return isempty(s) ? "X" : s
end

"""
    lxyz_to_keith_type(lx::Int, ly::Int, lz::Int) -> Int

Map Cartesian angular powers `(lx, ly, lz)` to standard AIM WFX primitive type codes.
Returns exact Keith codes for `l = 0..6` (`1..84`), falling back to `1` when paired with
`<Primitive Exponents Lx Ly Lz>`.
"""
function lxyz_to_keith_type(lx::Int, ly::Int, lz::Int)
  (lx < 0 || ly < 0 || lz < 0) && throw(ArgumentError("Negative angular exponent ($lx,$ly,$lz)"))
  l = lx + ly + lz
  if l <= 4
    for (idx, t) in enumerate(_AIM_KEITH_TAB35)
      if t == (lx, ly, lz)
        return idx
      end
    end
  elseif l == 5
    offset = 36
    for i in 0:(lx - 1)
      offset += (6 - i)
    end
    return offset + ly
  elseif l == 6
    offset = 57
    for i in 0:(lx - 1)
      offset += (7 - i)
    end
    return offset + ly
  end
  return 1
end

@inline function _dfact_odd(n::Int)::Float64
  n <= 0 && return 1.0
  val = 1.0
  k = n
  while k > 1
    val *= Float64(k)
    k -= 2
  end
  return val
end

"""
    build_shell_polys(l::Int, cartesian::Bool) -> Vector{ShellPoly}

Return the component Cartesian polynomials matching `ElemCo.jl` / `libcint` AO ordering
and `normalize_contraction` normalization convention.
"""
function build_shell_polys(l::Int, cartesian::Bool)
  (0 <= l <= AIM_MAX_ANGULAR_MOMENTUM) ||
    throw(ArgumentError("Angular momentum l=$l exceeds supported bound $AIM_MAX_ANGULAR_MOMENTUM"))
  polys = ShellPoly[]
  if cartesian
    # libcint Cartesian ordering: lx = l:-1:0, ly = (l-lx):-1:0, lz = l-lx-ly
    # normalize_cartesian_contraction already includes sqrt((2l+1)/(4*pi)) for l < 2,
    # and for l >= 2 normalizes x^l exp(-alpha r^2) directly with unit weight 1.0.
    sph_scale = l < 2 ? sqrt((2 * l + 1) / (4.0 * π)) : 1.0
    for ix in l:-1:0
      for iy in (l - ix):-1:0
        iz = l - ix - iy
        push!(polys, ShellPoly([sph_scale], [ix], [iy], [iz]))
      end
    end
    return polys
  end

  # Spherical real solid harmonics in libcint order:
  # l=0: s; l=1: x, y, z; l>=2: m = -l .. +l
  sph_scale = sqrt((2 * l + 1) / (4.0 * π))
  if l == 0
    push!(polys, ShellPoly([sph_scale], [0], [0], [0]))
    return polys
  elseif l == 1
    push!(polys, ShellPoly([sph_scale], [1], [0], [0]))
    push!(polys, ShellPoly([sph_scale], [0], [1], [0]))
    push!(polys, ShellPoly([sph_scale], [0], [0], [1]))
    return polys
  end

  df_l = _dfact_odd(2 * l - 1)
  for m in -l:l
    ma = abs(m)
    terms = Dict{NTuple{3,Int},Float64}()
    for k in 0:fld(l - ma, 2)
      z_pow0 = l - ma - 2 * k
      sgn_k = isodd(k) ? -1.0 : 1.0
      c_leg = sgn_k * Float64(factorial(big(2 * l - 2 * k))) /
              ((2.0^l) * Float64(factorial(big(k))) *
               Float64(factorial(big(l - k))) * Float64(factorial(big(z_pow0))))
      for a in 0:k
        for b in 0:(k - a)
          c = k - a - b
          c_r2 = Float64(factorial(big(k))) /
                 (Float64(factorial(big(a))) * Float64(factorial(big(b))) * Float64(factorial(big(c))))
          qstart = m < 0 ? 1 : 0
          for q in qstart:2:ma
            half_q = m < 0 ? fld(q - 1, 2) : fld(q, 2)
            sgn_q = isodd(half_q) ? -1.0 : 1.0
            coeff = c_leg * c_r2 * sgn_q * Float64(binomial(big(ma), big(q)))
            ex = 2 * a + (ma - q)
            ey = 2 * b + q
            ez = 2 * c + z_pow0
            key = (ex, ey, ez)
            terms[key] = get(terms, key, 0.0) + coeff
          end
        end
      end
    end

    clean_keys = NTuple{3,Int}[]
    clean_vals = Float64[]
    for (k_xyz, v) in terms
      if abs(v) > 1e-15
        push!(clean_keys, k_xyz)
        push!(clean_vals, v)
      end
    end
    # deterministic ordering by (lx, ly, lz)
    perm = sortperm(clean_keys; rev=true)
    clean_keys = clean_keys[perm]
    clean_vals = clean_vals[perm]

    norm2 = 0.0
    for i in eachindex(clean_vals)
      lx1, ly1, lz1 = clean_keys[i]
      for j in eachindex(clean_vals)
        lx2, ly2, lz2 = clean_keys[j]
        sx = lx1 + lx2
        sy = ly1 + ly2
        sz = lz1 + lz2
        if iseven(sx) && iseven(sy) && iseven(sz)
          norm2 += clean_vals[i] * clean_vals[j] *
                   (_dfact_odd(sx - 1) * _dfact_odd(sy - 1) * _dfact_odd(sz - 1)) / df_l
        end
      end
    end
    inv_norm = norm2 > 0.0 ? (1.0 / sqrt(norm2)) : 1.0
    scale = inv_norm * sph_scale
    push!(polys, ShellPoly(
      [v * scale for v in clean_vals],
      [k_xyz[1] for k_xyz in clean_keys],
      [k_xyz[2] for k_xyz in clean_keys],
      [k_xyz[3] for k_xyz in clean_keys]
    ))
  end
  return polys
end

"""
    basis_to_raw_primitives(bs::BasisSet) -> (Vector{RawPrimitive}, Matrix{Float64})

Unroll `bs` (spherical or Cartesian `BasisSet`) into deduplicated unnormalized Cartesian
Gaussian primitives `prims` and transformation matrix `P_ao_prim::Matrix{Float64}` of size
`(n_prims, n_ao(bs))` such that `C_prim = P_ao_prim * C_mo`.
"""
function basis_to_raw_primitives(bs::BasisSet)
  cart = is_cartesian(bs)
  nao = n_ao(bs)
  prim_map = Dict{Tuple{Int,Int,Int,Int,Float64},Int}()
  prims = RawPrimitive[]
  triplets = Tuple{Int,Int,Float64}[]
  shell_poly_cache = Dict{Int,Vector{ShellPoly}}()

  iao = 0
  for (ic, centre) in enumerate(bs.centres)
    for ash in centre.shells
      l = ash.l
      polys = get!(shell_poly_cache, l) do
        build_shell_polys(l, cart)
      end
      for sub in ash.subshells
        nc_vec = normalize_contraction(sub, ash, cart)
        for poly in polys
          iao += 1
          for (ip_local, ip_exp) in enumerate(sub.exprange)
            alpha = Float64(ash.exponents[ip_exp])
            w_rad = Float64(nc_vec[ip_local])
            for it in eachindex(poly.coeffs)
              weight = w_rad * poly.coeffs[it]
              abs(weight) <= 1e-18 && continue
              lx = poly.lx[it]
              ly = poly.ly[it]
              lz = poly.lz[it]
              key = (ic, lx, ly, lz, alpha)
              iprim = get(prim_map, key, 0)
              if iprim == 0
                push!(prims, RawPrimitive(ic, lx, ly, lz, lxyz_to_keith_type(lx, ly, lz), alpha))
                iprim = length(prims)
                prim_map[key] = iprim
              end
              push!(triplets, (iprim, iao, weight))
            end
          end
        end
      end
    end
  end
  iao == nao || error("AO count mismatch while unrolling primitives: got $iao, expected $nao")

  P = zeros(Float64, length(prims), nao)
  for (r, c, v) in triplets
    P[r, c] += v
  end
  return prims, P
end

function _resolve_orbital_snapshot(EC::ECInfo)
  if has_dumpfile(EC)
    try
      orb = fetch_orbital_data(EC)
      if !isnothing(orb) && !isempty(orb.basis.centres)
        return orb
      end
    catch
    end
  end
  return nothing
end

function _pad_or_view_1rdm(D::AbstractMatrix{<:Real}, n_mo_tot::Int)
  n = size(D, 1)
  n == size(D, 2) || throw(ArgumentError("1-RDM must be square, got $(size(D))"))
  M = zeros(Float64, n_mo_tot, n_mo_tot)
  m = min(n, n_mo_tot)
  M[1:m, 1:m] .= Float64.(D[1:m, 1:m])
  M .= 0.5 .* (M .+ M')
  return M
end

function _infer_spin_counts(EC::ECInfo, n_elec_real::Real)
  ne_tot = round(Int, n_elec_real)
  ms2 = EC.options.wf.ms2
  if ms2 < 0
    ms2 = isodd(ne_tot) ? 1 : 0
  end
  n_alpha = fld(ne_tot + ms2, 2)
  n_beta = ne_tot - n_alpha
  return ne_tot, n_alpha, n_beta, ms2 + 1
end

"""
    collect_aim_payload(EC::ECInfo; state=0, title="", method_hint="", energy=nothing, rdm=nothing) -> AimPayload

Extract molecular geometry, unrolled Cartesian primitives, orbitals, occupations,
state-specific 1-RDMs, and active 2-RDMs from `EC::ECInfo`.
`state=0` selects the default first root; positive indices are one-based and are
validated against the states present in the native wavefunction.
"""
function collect_aim_payload(EC::ECInfo;
                             state::Int=0,
                             title::AbstractString="",
                             method_hint::AbstractString="",
                             energy::Union{Nothing,Real}=nothing,
                             rdm=nothing)
  state >= 0 || throw(ArgumentError("state must be 0 (default) or a one-based state index"))
  !isempty(EC.system) || error("EC.system is empty; cannot export AIM wavefunction.")
  basisset = generate_basis(EC, "ao")
  prims, P_ao_prim = basis_to_raw_primitives(basisset)
  nao = n_ao(basisset)

  n_atoms = length(EC.system)
  atom_names = Vector{String}(undef, n_atoms)
  atomic_numbers = Vector{Int}(undef, n_atoms)
  nuclear_charges = Vector{Float64}(undef, n_atoms)
  atom_coords = zeros(Float64, 3, n_atoms)
  for (iat, atom) in enumerate(EC.system)
    sym = _element_symbol(atom.atomic_number, atom.label)
    atom_names[iat] = "$(sym)$(iat)"
    atomic_numbers[iat] = atom.atomic_number
    chg = (iat <= length(basisset.centres)) ? Float64(basisset.centres[iat].charge) : Float64(atom.charge)
    nuclear_charges[iat] = is_dummy(atom) ? 0.0 : chg
    atom_coords[:, iat] .= Float64.(atom.position)
  end

  net_charge = EC.options.wf.charge
  title_str = isempty(strip(title)) ? "ElemCo.jl AIM-WFX-3.0" : String(title)

  # 1. SA-GASSCF / DF-MCSCF path when mcscf extras are populated
  mc = get(EC.wf_extras, "mcscf", nothing)
  if mc isa AbstractDict && !isempty(mc)
    cMO = Float64.(mc["cMO"])
    size(cMO, 1) == nao || error("MCSCF cMO AO dimension $(size(cMO,1)) != $nao")
    n_mo_total = size(cMO, 2)
    docc = Int.(mc["docc"])
    act = Int.(mc["act"])
    nstates = Int(mc["nstates"])
    state_energies = Float64.(mc["state_energies"])
    weights = Float64.(mc["weights"])
    nstates > 0 || throw(ArgumentError("MCSCF state count must be positive, got $nstates"))
    target_state = state == 0 ? 1 : state
    1 <= target_state <= nstates ||
      throw(ArgumentError("Requested state $state is outside the available one-based MCSCF range 1:$nstates"))

    D1_states_raw = mc["D1_full_states"]
    P2_states_raw = mc["P2_states"]
    eps_all = haskey(mc, "orbital_energies") ? Float64.(mc["orbital_energies"]) : zeros(Float64, n_mo_total)

    # Primary WFX & Extended MO window both span 1:n_mo_occ (docc + all active MOs)
    # matching AIM-WFX-3.0 / aimh5 round-trip semantics so both direct WFX and H5 state
    # selection see consistent dimensions and active MO indices.
    n_mo_occ = max(length(docc), isempty(act) ? 0 : maximum(act))
    n_mo_occ = clamp(n_mo_occ, 1, n_mo_total)

    C_prim_occ = P_ao_prim * cMO[:, 1:n_mo_occ]
    mo_C_occ = C_prim_occ
    mo_C_ext = copy(C_prim_occ)
    n_mo_wfx = n_mo_occ

    # 1-RDMs on (n_mo_occ, n_mo_occ) subspace (virtual-space density is identically zero)
    state_1rdms = [_pad_or_view_1rdm(D1_states_raw[r], n_mo_wfx) for r in 1:nstates]
    d1_target = state_1rdms[target_state]
    mo_occ = [clamp(real(d1_target[i, i]), 0.0, 2.0) for i in 1:n_mo_occ]
    mo_eps = eps_all[1:n_mo_occ]
    n_elec_tot = sum(mo_occ)
    _, n_alpha, n_beta, mult = _infer_spin_counts(EC, n_elec_tot)

    # Active 2-RDMs (spin-summed chemist (pq|rs))
    active_2rdms = [Float64.(P2_states_raw[r]) for r in 1:nstates]
    E_tot = isnothing(energy) ? state_energies[target_state] : Float64(energy)
    mtag = isempty(method_hint) ? String(get(mc, "method", "SA-GASSCF")) : String(method_hint)

    return AimPayload(
      title_str, mtag, mtag,
      atom_names, atomic_numbers, nuclear_charges, atom_coords, prims,
      mo_C_occ, mo_C_ext, mo_occ, mo_eps, String[],
      n_mo_occ, n_mo_wfx, net_charge, n_elec_tot, n_alpha, n_beta, mult,
      E_tot, 2.0, false, false,
      state > 0 ? target_state : 0,
      state_1rdms, state_energies, weights,
      act, active_2rdms, mtag
    )
  end

  state <= 1 ||
    throw(ArgumentError("Requested state $state, but this wavefunction export contains only one state"))

  # Fetch orbitals from TREXIO dump if available
  orb = _resolve_orbital_snapshot(EC)
  isnothing(orb) && error("No orbitals or MCSCF state available in ECInfo for AIM export.")
  cMO_sm = orb.cMO
  size(cMO_sm.α, 1) == nao || error("Stored orbital AO dimension $(size(cMO_sm.α,1)) != $nao")

  # 2. Correlated post-HF (CC / MP2 / FCI) when 1-RDM is supplied
  if !isnothing(rdm)
    if is_restricted(rdm)
      D1 = Float64.(rdm.α)
    else
      D1 = Float64.(rdm.α) .+ Float64.(rdm.β)
    end
    D1 .= 0.5 .* (D1 .+ D1')
    # Rotate into spatial natural orbitals using the alpha (or restricted) MO basis
    c_ref = Matrix{Float64}(cMO_sm.α)
    n_mo_ref = min(size(c_ref, 2), size(D1, 1))
    F = eigen(Symmetric(-D1[1:n_mo_ref, 1:n_mo_ref]))
    occ_no = -F.values
    U_no = F.vectors
    C_no = c_ref[:, 1:n_mo_ref] * U_no
    occ_mask = findall(x -> x > 1e-10, occ_no)
    if isempty(occ_mask)
      occ_mask = collect(1:n_mo_ref)
    end
    virt_mask = setdiff(1:n_mo_ref, occ_mask)
    perm_idx = vcat(occ_mask, virt_mask)
    C_no = C_no[:, perm_idx]
    occ_no = occ_no[perm_idx]

    n_mo_occ = length(occ_mask)
    C_prim_all = P_ao_prim * C_no
    mo_C_occ = C_prim_all[:, 1:n_mo_occ]
    mo_C_ext = zeros(Float64, length(prims), 0)
    mo_occ = [max(0.0, occ_no[i]) for i in 1:n_mo_occ]
    mo_eps = zeros(Float64, n_mo_occ)
    n_elec_tot = sum(mo_occ)
    _, n_alpha, n_beta, mult = _infer_spin_counts(EC, n_elec_tot)
    E_tot = isnothing(energy) ? 0.0 : Float64(energy)
    mtag = isempty(method_hint) ? "CORRELATED" : String(method_hint)

    # Correlated 1-RDM without explicit 2-RDM cannot use single-determinant HF exchange
    return AimPayload(
      title_str, mtag, mtag,
      atom_names, atomic_numbers, nuclear_charges, atom_coords, prims,
      mo_C_occ, mo_C_ext, mo_occ, mo_eps, String[],
      n_mo_occ, n_mo_occ, net_charge, n_elec_tot, n_alpha, n_beta, mult,
      E_tot, 2.0, true, true,
      0, Matrix{Float64}[], Float64[E_tot], Float64[1.0],
      Int[], Array{Float64,4}[], mtag
    )
  end

  # 3. Single-determinant Restricted / Unrestricted HF (DF-HF, HF, DF-UHF, UHF)
  if is_restricted(cMO_sm)
    cMO = Matrix{Float64}(cMO_sm.α)
    n_mo_all = size(cMO, 2)
    eps_a = isempty(orb.energies[1]) ? zeros(Float64, n_mo_all) : Float64.(orb.energies[1])
    occ_a = isempty(orb.occupations[1]) ? zeros(Float64, n_mo_all) : Float64.(orb.occupations[1])
    if all(==(0.0), occ_a) && haskey(EC.space, 'o')
      for i in EC.space['o']
        1 <= i <= n_mo_all && (occ_a[i] = 2.0)
      end
    end
    occ_idx = findall(>(1e-8), occ_a)
    if isempty(occ_idx)
      occ_idx = collect(1:n_mo_all)
    end
    virt_idx = setdiff(1:n_mo_all, occ_idx)
    order_idx = vcat(occ_idx, virt_idx)
    C_prim_all = P_ao_prim * cMO[:, order_idx]
    n_mo_occ = length(occ_idx)
    mo_C_occ = C_prim_all[:, 1:n_mo_occ]
    mo_C_ext = n_mo_all > n_mo_occ ? C_prim_all[:, (n_mo_occ + 1):n_mo_all] : zeros(Float64, length(prims), 0)
    mo_occ = occ_a[occ_idx]
    mo_eps = eps_a[occ_idx]
    mo_spin = [abs(o - 1.0) < 1e-6 ? "Alpha" : "Alpha and Beta" for o in mo_occ]
    n_elec_tot = sum(mo_occ)
    _, n_alpha, n_beta, mult = _infer_spin_counts(EC, n_elec_tot)
    E_tot = isnothing(energy) ? 0.0 : Float64(energy)
    mtag = isempty(method_hint) ? (isempty(orb.mo_type) ? "RHF" : orb.mo_type) : String(method_hint)

    return AimPayload(
      title_str, mtag, mtag,
      atom_names, atomic_numbers, nuclear_charges, atom_coords, prims,
      mo_C_occ, mo_C_ext, mo_occ, mo_eps, mo_spin,
      n_mo_occ, n_mo_occ, net_charge, n_elec_tot, n_alpha, n_beta, mult,
      E_tot, 2.0, false, false,
      0, Matrix{Float64}[], Float64[E_tot], Float64[1.0],
      Int[], Array{Float64,4}[], mtag
    )
  else
    ca = Matrix{Float64}(cMO_sm.α)
    cb = Matrix{Float64}(cMO_sm.β)
    nmo_a = size(ca, 2)
    nmo_b = size(cb, 2)
    eps_a = isempty(orb.energies[1]) ? zeros(Float64, nmo_a) : Float64.(orb.energies[1])
    eps_b = isempty(orb.energies[2]) ? zeros(Float64, nmo_b) : Float64.(orb.energies[2])
    occ_a = isempty(orb.occupations[1]) ? zeros(Float64, nmo_a) : Float64.(orb.occupations[1])
    occ_b = isempty(orb.occupations[2]) ? zeros(Float64, nmo_b) : Float64.(orb.occupations[2])
    if all(==(0.0), occ_a) && haskey(EC.space, 'o')
      for i in EC.space['o']
        1 <= i <= nmo_a && (occ_a[i] = 1.0)
      end
    end
    if all(==(0.0), occ_b) && haskey(EC.space, 'O')
      for i in EC.space['O']
        1 <= i <= nmo_b && (occ_b[i] = 1.0)
      end
    end
    ia_occ = findall(>(1e-8), occ_a)
    ib_occ = findall(>(1e-8), occ_b)
    Ca_prim = P_ao_prim * ca[:, ia_occ]
    Cb_prim = P_ao_prim * cb[:, ib_occ]
    mo_C_occ = hcat(Ca_prim, Cb_prim)
    n_mo_occ = size(mo_C_occ, 2)
    mo_occ = vcat(occ_a[ia_occ], occ_b[ib_occ])
    mo_eps = vcat(eps_a[ia_occ], eps_b[ib_occ])
    mo_spin = vcat(fill("Alpha", length(ia_occ)), fill("Beta", length(ib_occ)))
    n_alpha = round(Int, sum(occ_a[ia_occ]))
    n_beta = round(Int, sum(occ_b[ib_occ]))
    n_elec_tot = sum(mo_occ)
    mult = abs(n_alpha - n_beta) + 1
    E_tot = isnothing(energy) ? 0.0 : Float64(energy)
    mtag = isempty(method_hint) ? (isempty(orb.mo_type) ? "UHF" : orb.mo_type) : String(method_hint)

    return AimPayload(
      title_str, mtag, mtag,
      atom_names, atomic_numbers, nuclear_charges, atom_coords, prims,
      mo_C_occ, zeros(Float64, length(prims), 0), mo_occ, mo_eps, mo_spin,
      n_mo_occ, n_mo_occ, net_charge, n_elec_tot, n_alpha, n_beta, mult,
      E_tot, 2.0, false, false,
      0, Matrix{Float64}[], Float64[E_tot], Float64[1.0],
      Int[], Array{Float64,4}[], mtag
    )
  end
end

function _print_wrapped_ints(io::IO, vals::AbstractVector{Int}; per_line::Int=10)
  for (idx, v) in enumerate(vals)
    @printf(io, " %d", v)
    if idx % per_line == 0 || idx == length(vals)
      println(io)
    end
  end
end

function _print_wrapped_reals(io::IO, vals::AbstractVector{Float64}; per_line::Int=5)
  for (idx, v) in enumerate(vals)
    @printf(io, " %22.15E", v)
    if idx % per_line == 0 || idx == length(vals)
      println(io)
    end
  end
end

"""
    write_aim_wfx(io::IO, p::AimPayload)
    write_aim_wfx(path::AbstractString, p::AimPayload)

Serialize `p::AimPayload` in canonical `AIM-WFX-3.0` format.
"""
function write_aim_wfx(path::AbstractString, p::AimPayload)
  mkpath(dirname(abspath(path)))
  open(path, "w") do io
    write_aim_wfx(io, p)
  end
  return path
end

function write_aim_wfx(io::IO, p::AimPayload)
    println(io, "<Title>")
    println(io, " ", p.title)
    println(io, "</Title>")
    println(io, "<Keywords>")
    println(io, " ", p.keywords)
    println(io, "</Keywords>")
    println(io, "<AIM Extended WFX Version>")
    println(io, " 3.0")
    println(io, "</AIM Extended WFX Version>")
    println(io, "<Model>")
    println(io, " ", p.model)
    println(io, "</Model>")
    println(io, "<Number of Nuclei>")
    println(io, " ", length(p.atomic_numbers))
    println(io, "</Number of Nuclei>")
    println(io, "<Number of Primitives>")
    println(io, " ", length(p.prims))
    println(io, "</Number of Primitives>")
    println(io, "<Number of Occupied Molecular Orbitals>")
    println(io, " ", p.n_mo_occ)
    println(io, "</Number of Occupied Molecular Orbitals>")
    println(io, "<Number of Perturbations>")
    println(io, " 0")
    println(io, "</Number of Perturbations>")
    println(io, "<Net Charge>")
    println(io, " ", p.net_charge)
    println(io, "</Net Charge>")
    println(io, "<Number of Electrons>")
    @printf(io, " %.12f\n", p.n_electrons)
    println(io, "</Number of Electrons>")
    println(io, "<Number of Alpha Electrons>")
    println(io, " ", p.n_alpha)
    println(io, "</Number of Alpha Electrons>")
    println(io, "<Number of Beta Electrons>")
    println(io, " ", p.n_beta)
    println(io, "</Number of Beta Electrons>")
    println(io, "<Electronic Spin Multiplicity>")
    println(io, " ", p.multiplicity)
    println(io, "</Electronic Spin Multiplicity>")
    println(io, "<Number of Core Electrons>")
    println(io, " 0")
    println(io, "</Number of Core Electrons>")

    println(io, "<Nuclear Names>")
    for name in p.atom_names
      println(io, " ", name)
    end
    println(io, "</Nuclear Names>")

    println(io, "<Atomic Numbers>")
    _print_wrapped_ints(io, p.atomic_numbers; per_line=10)
    println(io, "</Atomic Numbers>")

    println(io, "<Nuclear Charges>")
    for z in p.nuclear_charges
      @printf(io, " %22.15E\n", z)
    end
    println(io, "</Nuclear Charges>")

    println(io, "<Nuclear Cartesian Coordinates>")
    for iat in axes(p.atom_coords, 2)
      @printf(io, " %22.15E %22.15E %22.15E\n",
              p.atom_coords[1, iat], p.atom_coords[2, iat], p.atom_coords[3, iat])
    end
    println(io, "</Nuclear Cartesian Coordinates>")

    println(io, "<Primitive Centers>")
    _print_wrapped_ints(io, [pr.center for pr in p.prims]; per_line=10)
    println(io, "</Primitive Centers>")

    println(io, "<Primitive Types>")
    _print_wrapped_ints(io, [pr.ptype for pr in p.prims]; per_line=10)
    println(io, "</Primitive Types>")

    println(io, "<Primitive Exponents>")
    _print_wrapped_reals(io, [pr.alpha for pr in p.prims]; per_line=5)
    println(io, "</Primitive Exponents>")

    println(io, "<Primitive Exponents Lx Ly Lz>")
    for pr in p.prims
      @printf(io, " %d %d %d\n", pr.lx, pr.ly, pr.lz)
    end
    println(io, "</Primitive Exponents Lx Ly Lz>")

    println(io, "<Molecular Orbital Occupation Numbers>")
    _print_wrapped_reals(io, p.mo_occ; per_line=5)
    println(io, "</Molecular Orbital Occupation Numbers>")

    println(io, "<Molecular Orbital Energies>")
    _print_wrapped_reals(io, p.mo_eps; per_line=5)
    println(io, "</Molecular Orbital Energies>")

    # Parser rule: spin labels must ONLY be emitted when no state-specific 1-RDM overrides them.
    if isempty(p.state_1rdms) && !isempty(p.mo_spin)
      println(io, "<Molecular Orbital Spin Types>")
      for sp in p.mo_spin
        println(io, " ", sp)
      end
      println(io, "</Molecular Orbital Spin Types>")
    end

    if p.pair_density_unavailable || p.no_exchange
      println(io, "<AIM Pair Density Unavailable>")
      println(io, " 1")
      println(io, "</AIM Pair Density Unavailable>")
    end

    println(io, "<Molecular Orbital Primitive Coefficients>")
    for imo in 1:p.n_mo_occ
      println(io, "<MO Number>")
      println(io, " ", imo)
      println(io, "</MO Number>")
      _print_wrapped_reals(io, @view(p.mo_C_occ[:, imo]); per_line=5)
    end
    println(io, "</Molecular Orbital Primitive Coefficients>")

    if !isempty(p.state_1rdms)
      println(io, "<Extended MO Count>")
      println(io, " ", p.n_mo_total)
      println(io, "</Extended MO Count>")
      println(io, "<Extended MO Primitive Coefficients>")
      for imo in 1:size(p.mo_C_ext, 2)
        println(io, "<MO Number>")
        println(io, " ", imo)
        println(io, "</MO Number>")
        _print_wrapped_reals(io, @view(p.mo_C_ext[:, imo]); per_line=5)
      end
      println(io, "</Extended MO Primitive Coefficients>")

      if p.wfx_state > 0
        println(io, "<WFX State>")
        println(io, " ", p.wfx_state)
        println(io, "</WFX State>")
      end

      println(io, "<State Specific 1-RDMs>")
      for (idx, d1) in enumerate(p.state_1rdms)
        println(io, "<RDM Block>")
        println(io, " ", idx, " CI_UNRELAXED")
        # Row-major n_mo_total x n_mo_total matches symmetric 1-RDM
        _print_wrapped_reals(io, vec(permutedims(d1, (2, 1))); per_line=5)
        println(io, "</RDM Block>")
      end
      println(io, "</State Specific 1-RDMs>")

      if !isempty(p.act_mo_idx) && !isempty(p.active_2rdms)
        target_st = p.wfx_state > 0 ? clamp(p.wfx_state, 1, length(p.active_2rdms)) : 1
        p2 = p.active_2rdms[target_st]
        println(io, "<Active 2-RDMs>")
        println(io, " ", length(p.act_mo_idx))
        _print_wrapped_ints(io, p.act_mo_idx; per_line=10)
        println(io, "<2RDM Block>")
        println(io, " ", target_st)
        # C parser reads row-major P2[p,q,r,s] -> s varies fastest, then r, q, p
        _print_wrapped_reals(io, vec(permutedims(p2, (4, 3, 2, 1))); per_line=5)
        println(io, "</2RDM Block>")
        println(io, "</Active 2-RDMs>")
      end
    end

    println(io, "<Energy = T + Vne + Vee + Vnn>")
    @printf(io, " %22.15E\n", p.energy)
    println(io, "</Energy = T + Vne + Vee + Vnn>")
    println(io, "<Virial Ratio (-V/T)>")
    @printf(io, " %22.15E\n", p.virial)
    println(io, "</Virial Ratio (-V/T)>")
    println(io, "<End of WFX File>")
  return io
end

"""
    export_aim_wfx(EC::ECInfo, path::AbstractString; state=0, title="", method_hint="", energy=nothing, rdm=nothing)

Collect AIM wavefunction/RDM payload from `EC` and write an `AIM-WFX-3.0` file to `path`.
`state=0` selects the default first root; positive indices are one-based and out-of-range
requests raise `ArgumentError`.
"""
function export_aim_wfx(EC::ECInfo, path::AbstractString;
                        state::Int=0,
                        title::AbstractString="",
                        method_hint::AbstractString="",
                        energy::Union{Nothing,Real}=nothing,
                        rdm=nothing)
  payload = collect_aim_payload(EC; state=state, title=title, method_hint=method_hint, energy=energy, rdm=rdm)
  return write_aim_wfx(path, payload)
end

function _sanitize_export_tag(tag::AbstractString)
  s = lowercase(strip(String(tag)))
  s = replace(s, r"[^a-z0-9_]+" => "_")
  s = strip(s, '_')
  return isempty(s) ? "elemco" : s
end

"""
    aim_post_run_hook!(EC::ECInfo; method::AbstractString="", energy=nothing, rdm=nothing)

Silent post-run exporter triggered ONLY when `ENV["ELEMCO_AIM_EXPORT_DIR"]` is non-empty.
Writes `<prefix>.wfx` (and invokes any registered HDF5 exporter hook for `.h5`).
"""
function aim_post_run_hook!(EC::ECInfo;
                            method::AbstractString="",
                            energy::Union{Nothing,Real}=nothing,
                            rdm=nothing)
  dir = strip(get(ENV, "ELEMCO_AIM_EXPORT_DIR", ""))
  isempty(dir) && return nothing
  isempty(EC.system) && return nothing

  try
    mkpath(dir)
    prefix = strip(get(ENV, "ELEMCO_AIM_EXPORT_PREFIX", ""))
    tag = _sanitize_export_tag(isempty(method) ? "wavefunction" : method)
    stem = isempty(prefix) ? "elemco_" * tag : prefix
    payload = collect_aim_payload(EC; method_hint=method, energy=energy, rdm=rdm)
    wfx_path = joinpath(dir, stem * ".wfx")
    write_aim_wfx(wfx_path, payload)
    h5_hook = _AIM_H5_HOOK[]
    if !isnothing(h5_hook)
      h5_hook(EC, joinpath(dir, stem * ".h5"), payload)
    end
  catch err
    EC.verbosity > 2 && println("WARNING: ELEMCO_AIM_EXPORT_DIR hook skipped export: ", err)
  end
  return nothing
end

end # module
