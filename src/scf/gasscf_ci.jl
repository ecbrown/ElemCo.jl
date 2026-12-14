# GAS-CI (N_GAS = 1..8) solver, active 1-RDMs, and chemist active 2-RDMs for SA-GASSCF

"""
    GasSpaceSpec

Specification of a Generalized Active Space (GAS) partition with `1 <= n_gas <= 8`
contiguous active orbital subspaces and electron occupation bounds.
"""
struct GasSpaceSpec
  n_gas::Int
  orbs::Vector{Int}
  bounds::Vector{Tuple{Int,Int}}
  cumulative::Bool
  orb_ranges::Vector{UnitRange{Int}}
  orb_to_gas::Vector{Int}
  inter_gas_pairs::Vector{Tuple{Int,Int}}
end

"""
    build_gas_spec(n_act::Int, n_act_elec::Int, gas_orbs::Vector{Int},
                   gas_bounds::Vector{Tuple{Int,Int}}, cumulative::Bool) -> GasSpaceSpec

Construct and validate a GAS partition (`N_GAS = 1..8`) over `1:n_act`.
When `gas_orbs` is empty, defaults to a single CAS space `(n_act_elec, n_act)`.
"""
function build_gas_spec(n_act::Int, n_act_elec::Int,
                        gas_orbs::AbstractVector{<:Integer},
                        gas_bounds::AbstractVector{Tuple{Int,Int}},
                        cumulative::Bool=false)
  n_act > 0 || error("Active space must contain at least 1 orbital.")
  if isempty(gas_orbs)
    orbs = [n_act]
    bounds = isempty(gas_bounds) ? [(n_act_elec, n_act_elec)] : collect(Tuple{Int,Int}, gas_bounds)
    length(bounds) == 1 || error("Expected 1 occupation bound tuple for N_GAS=1, got $(length(bounds)).")
  else
    orbs = collect(Int, gas_orbs)
    n_gas = length(orbs)
    1 <= n_gas <= 8 || error("N_GAS must be in 1..8, got $n_gas.")
    all(>(0), orbs) || error("Every GAS subspace must have >= 1 orbital: $orbs")
    sum(orbs) == n_act || error("Sum of gas_orbs ($(sum(orbs))) must equal active orbital count ($n_act).")
    if isempty(gas_bounds)
      bounds = cumulative ? [(0, n_act_elec) for _ in 1:n_gas] : [(0, 2 * m) for m in orbs]
    else
      length(gas_bounds) == n_gas || error("gas_bounds length ($(length(gas_bounds))) must equal N_GAS ($n_gas).")
      bounds = collect(Tuple{Int,Int}, gas_bounds)
    end
  end

  n_gas = length(orbs)
  orb_ranges = Vector{UnitRange{Int}}(undef, n_gas)
  orb_to_gas = zeros(Int, n_act)
  cur = 1
  cum_orbs = 0
  for g in 1:n_gas
    lo, hi = bounds[g]
    cum_orbs += orbs[g]
    max_cap = 2 * (cumulative ? cum_orbs : orbs[g])
    0 <= lo <= hi <= max_cap || error("Invalid occupation bounds ($lo, $hi) for GAS $g (capacity $max_cap).")
    r = cur:(cur + orbs[g] - 1)
    orb_ranges[g] = r
    orb_to_gas[r] .= g
    cur += orbs[g]
  end
  if cumulative
    lo_tot, hi_tot = bounds[end]
    lo_tot <= n_act_elec <= hi_tot || error("Total active electrons ($n_act_elec) outside cumulative final GAS bounds ($lo_tot, $hi_tot).")
  else
    min_sum = sum(first, bounds)
    max_sum = sum(last, bounds)
    min_sum <= n_act_elec <= max_sum || error("Total active electrons ($n_act_elec) incompatible with GAS bounds sum [$min_sum, $max_sum].")
  end

  inter_gas_pairs = Tuple{Int,Int}[]
  if n_gas > 1
    for t in 1:n_act, u in 1:(t - 1)
      if orb_to_gas[t] != orb_to_gas[u]
        push!(inter_gas_pairs, (t, u))
      end
    end
  end

  return GasSpaceSpec(n_gas, orbs, bounds, cumulative, orb_ranges, orb_to_gas, inter_gas_pairs)
end

# Enumerate all k-bit sub-strings within orbital indices `orb_range` (1-based)
function _subspace_bitstrings(::Type{OP}, orb_range::UnitRange{Int}, k::Int) where {OP<:Unsigned}
  m = length(orb_range)
  out = OP[]
  (k < 0 || k > m) && return out
  if k == 0
    push!(out, zero(OP))
    return out
  end
  shift0 = first(orb_range) - 1
  comb = collect(0:(k - 1))
  while true
    pat = zero(OP)
    for c in comb
      pat |= (one(OP) << (shift0 + c))
    end
    push!(out, pat)
    i = k
    while i >= 1 && comb[i] == m - k + i - 1
      i -= 1
    end
    i < 1 && break
    comb[i] += 1
    for j in (i + 1):k
      comb[j] = comb[j - 1] + 1
    end
  end
  return out
end

# Generate spin-string groups indexed by GAS occupation tuple NTuple{N, Int} (stored as Vector{Int})
function _generate_spin_gas_strings(::Type{OP}, spec::GasSpaceSpec, n_spin::Int) where {OP<:Unsigned}
  n_gas = spec.n_gas
  # Precompute per-GAS bitstrings for each valid local occupancy k in 0:min(m_g, n_spin)
  local_strs = Vector{Vector{Vector{OP}}}(undef, n_gas)
  for g in 1:n_gas
    m = spec.orbs[g]
    max_k = min(m, n_spin)
    vec_g = Vector{Vector{OP}}(undef, max_k + 1)
    for k in 0:max_k
      vec_g[k + 1] = _subspace_bitstrings(OP, spec.orb_ranges[g], k)
    end
    local_strs[g] = vec_g
  end

  # Enumerate GAS occupancy vectors that sum to n_spin and respect upper bounds
  groups = Dict{Vector{Int}, Vector{OP}}()
  occ_vec = zeros(Int, n_gas)

  function dfs(g::Int, rem::Int, cum_occ::Int, pat::OP)
    if g == n_gas
      m = spec.orbs[g]
      (0 <= rem <= m) || return
      hi_g = spec.bounds[g][2]
      if spec.cumulative
        (cum_occ + rem <= hi_g) || return
      else
        (rem <= hi_g) || return
      end
      occ_vec[g] = rem
      key = copy(occ_vec)
      lst = get!(groups, key, OP[])
      for sub in local_strs[g][rem + 1]
        push!(lst, pat | sub)
      end
      return
    end
    m = spec.orbs[g]
    hi_g = spec.bounds[g][2]
    max_k = min(m, rem, spec.cumulative ? (hi_g - cum_occ) : hi_g)
    for k in 0:max_k
      occ_vec[g] = k
      for sub in local_strs[g][k + 1]
        dfs(g + 1, rem - k, cum_occ + k, pat | sub)
      end
    end
  end

  dfs(1, n_spin, 0, zero(OP))
  return groups
end

struct GasBasis{OP<:Unsigned}
  n_act::Int
  n_alpha::Int
  n_beta::Int
  alpha_strs::Vector{OP}
  beta_strs::Vector{OP}
  dets::Vector{Tuple{Int,Int}}
  det_lookup::Dict{Tuple{Int,Int},Int}
  alpha_map::Dict{OP,Int}
  beta_map::Dict{OP,Int}
end

"""
    build_gas_basis(n_act::Int, n_alpha::Int, n_beta::Int, spec::GasSpaceSpec) -> GasBasis

Build the complete GAS determinant basis for `(n_alpha, n_beta)` active electrons
in `n_act` spatial orbitals respecting `spec`.
"""
function build_gas_basis(n_act::Int, n_alpha::Int, n_beta::Int, spec::GasSpaceSpec)
  OP = n_act <= 64 ? UInt64 : (n_act <= 128 ? UInt128 : error("Active space > 128 orbitals is unsupported."))
  a_groups = _generate_spin_gas_strings(OP, spec, n_alpha)
  b_groups = _generate_spin_gas_strings(OP, spec, n_beta)

  alpha_set = OP[]
  beta_set = OP[]
  for lst in values(a_groups)
    append!(alpha_set, lst)
  end
  for lst in values(b_groups)
    append!(beta_set, lst)
  end
  sort!(unique!(alpha_set))
  sort!(unique!(beta_set))
  alpha_map = Dict{OP,Int}(s => i for (i, s) in enumerate(alpha_set))
  beta_map = Dict{OP,Int}(s => i for (i, s) in enumerate(beta_set))

  dets = Tuple{Int,Int}[]
  n_gas = spec.n_gas
  for (na_vec, a_list) in a_groups, (nb_vec, b_list) in b_groups
    valid = true
    if spec.cumulative
      cum = 0
      for g in 1:n_gas
        cum += na_vec[g] + nb_vec[g]
        lo, hi = spec.bounds[g]
        if !(lo <= cum <= hi)
          valid = false
          break
        end
      end
    else
      for g in 1:n_gas
        ne_g = na_vec[g] + nb_vec[g]
        lo, hi = spec.bounds[g]
        if !(lo <= ne_g <= hi)
          valid = false
          break
        end
      end
    end
    valid || continue
    for sa in a_list, sb in b_list
      push!(dets, (alpha_map[sa], beta_map[sb]))
    end
  end

  isempty(dets) && error("GAS space has 0 valid determinants for (n_alpha=$n_alpha, n_beta=$n_beta) and bounds=$(spec.bounds).")
  sort!(dets)
  det_lookup = Dict{Tuple{Int,Int},Int}(d => i for (i, d) in enumerate(dets))
  return GasBasis{OP}(n_act, n_alpha, n_beta, alpha_set, beta_set, dets, det_lookup, alpha_map, beta_map)
end

# Single-bit parity strictly between 0-based positions `lo` and `hi` in `pat`
@inline function _between_sign(pat::OP, pos1::Int, pos2::Int)::Int where {OP<:Unsigned}
  lo = min(pos1, pos2)
  hi = max(pos1, pos2)
  (hi <= lo + 1) && return 1
  mask = ((one(OP) << hi) - one(OP)) & ~((one(OP) << (lo + 1)) - one(OP))
  return iseven(count_ones(pat & mask)) ? 1 : -1
end

# Sign of applying c_u (0-based pos) to `pat`, returning (new_pat, sign)
@inline function _annihilate_sign(pat::OP, pos::Int) where {OP<:Unsigned}
  mask_before = (one(OP) << pos) - one(OP)
  sgn = iseven(count_ones(pat & mask_before)) ? 1 : -1
  return (pat & ~(one(OP) << pos)), sgn
end

# Precompute 1-electron spin connections: (j_str, t, u, sign) where c†_t c_u |i_str> = sign |j_str>
function _build_spin_1exc(strs::Vector{OP}, str_map::Dict{OP,Int}, n_orb::Int; include_diag::Bool=true) where {OP<:Unsigned}
  n_str = length(strs)
  conns = Vector{Vector{Tuple{Int,Int,Int,Int}}}(undef, n_str)
  for i in 1:n_str
    pat = strs[i]
    lst = Tuple{Int,Int,Int,Int}[]
    occ = Int[]
    virt = Int[]
    for o in 0:(n_orb - 1)
      if (pat >> o) & one(OP) != zero(OP)
        push!(occ, o)
      else
        push!(virt, o)
      end
    end
    if include_diag
      for u in occ
        push!(lst, (i, u + 1, u + 1, 1))
      end
    end
    for u in occ
      pat_u = pat & ~(one(OP) << u)
      for t in virt
        new_pat = pat_u | (one(OP) << t)
        j = get(str_map, new_pat, 0)
        if j != 0
          sgn = _between_sign(pat, u, t)
          push!(lst, (j, t + 1, u + 1, sgn))
        end
      end
    end
    conns[i] = lst
  end
  return conns
end

# Precompute (N-2)-string groups for same-spin 2e operator / 2-RDM contractions.
# Each entry maps K_str => Vector of (str_idx, u1, w1, sign) where a_{w1} a_{u1} |str> = sign |K_str> (u1 < w1).
function _build_nminus2_groups(strs::Vector{OP}, n_orb::Int) where {OP<:Unsigned}
  groups = Dict{OP, Vector{Tuple{Int,Int,Int,Int}}}()
  for (idx, pat) in enumerate(strs)
    occ = Int[]
    for o in 0:(n_orb - 1)
      ((pat >> o) & one(OP) != zero(OP)) && push!(occ, o)
    end
    n_o = length(occ)
    for a in 1:(n_o - 1)
      u = occ[a]
      pat1, s1 = _annihilate_sign(pat, u)
      for b in (a + 1):n_o
        w = occ[b]
        pat2, s2 = _annihilate_sign(pat1, w)
        lst = get!(groups, pat2, Tuple{Int,Int,Int,Int}[])
        push!(lst, (idx, u + 1, w + 1, s1 * s2))
      end
    end
  end
  return groups
end

# Compute diagonal Hamiltonian elements for all determinants in `basis`
function _compute_gas_diag_H(basis::GasBasis{OP}, h_act::AbstractMatrix{Float64},
                              eri_act::AbstractArray{Float64,4}) where {OP<:Unsigned}
  n_act = basis.n_act
  n_det = length(basis.dets)
  diag_H = zeros(Float64, n_det)

  j_mat = [eri_act[p, p, q, q] for p in 1:n_act, q in 1:n_act]
  jk_mat = [0.5 * (eri_act[p, p, q, q] - eri_act[p, q, q, p]) for p in 1:n_act, q in 1:n_act]

  occ_a_list = Vector{Vector{Int}}(undef, length(basis.alpha_strs))
  for (ia, pat) in enumerate(basis.alpha_strs)
    occ_a_list[ia] = [o + 1 for o in 0:(n_act - 1) if ((pat >> o) & one(OP) != zero(OP))]
  end
  occ_b_list = Vector{Vector{Int}}(undef, length(basis.beta_strs))
  for (ib, pat) in enumerate(basis.beta_strs)
    occ_b_list[ib] = [o + 1 for o in 0:(n_act - 1) if ((pat >> o) & one(OP) != zero(OP))]
  end

  for (id, (ia, ib)) in enumerate(basis.dets)
    oa = occ_a_list[ia]
    ob = occ_b_list[ib]
    e = 0.0
    @inbounds begin
      for p in oa
        e += h_act[p, p]
        for q in oa
          e += jk_mat[p, q]
        end
        for q in ob
          e += j_mat[p, q]
        end
      end
      for p in ob
        e += h_act[p, p]
        for q in ob
          e += jk_mat[p, q]
        end
      end
    end
    diag_H[id] = e
  end
  return diag_H, occ_a_list, occ_b_list
end

# Matrix-free Hamiltonian action σ = H * v in the GAS determinant basis
function _gas_hv!(sigma::AbstractVector{Float64}, v::AbstractVector{Float64},
                  basis::GasBasis{OP}, h_act::AbstractMatrix{Float64},
                  eri_act::AbstractArray{Float64,4}, diag_H::Vector{Float64},
                  occ_a_list::Vector{Vector{Int}}, occ_b_list::Vector{Vector{Int}},
                  a_1exc::Vector{Vector{Tuple{Int,Int,Int,Int}}},
                  b_1exc::Vector{Vector{Tuple{Int,Int,Int,Int}}},
                  a_nm2::Dict{OP, Vector{Tuple{Int,Int,Int,Int}}},
                  b_nm2::Dict{OP, Vector{Tuple{Int,Int,Int,Int}}}) where {OP<:Unsigned}
  fill!(sigma, 0.0)
  n_det = length(basis.dets)
  det_lookup = basis.det_lookup

  # 1. Diagonal
  @inbounds for i in 1:n_det
    sigma[i] += diag_H[i] * v[i]
  end

  # Group determinants by fixed beta string (for alpha singles/doubles) and fixed alpha string (for beta)
  dets_by_b = [Tuple{Int,Int}[] for _ in 1:length(basis.beta_strs)]
  dets_by_a = [Tuple{Int,Int}[] for _ in 1:length(basis.alpha_strs)]
  for (id, (ia, ib)) in enumerate(basis.dets)
    push!(dets_by_b[ib], (ia, id))
    push!(dets_by_a[ia], (ib, id))
  end

  # 2. Alpha single excitations + beta single excitations + alpha-beta doubles
  for (id, (ia, ib)) in enumerate(basis.dets)
    vi = v[id]
    abs(vi) < 1e-16 && continue
    oa = occ_a_list[ia]
    ob = occ_b_list[ib]

    # Alpha singles (t != u)
    for (ja, t, u, s_a) in a_1exc[ia]
      t == u && continue
      jd = get(det_lookup, (ja, ib), 0)
      jd == 0 && continue
      me = h_act[t, u]
      @inbounds begin
        for k in oa
          (k == u) && continue
          me += eri_act[t, u, k, k] - eri_act[t, k, k, u]
        end
        for k in ob
          me += eri_act[t, u, k, k]
        end
        sigma[jd] += s_a * me * vi
      end
    end

    # Beta singles (t != u)
    for (jb, t, u, s_b) in b_1exc[ib]
      t == u && continue
      jd = get(det_lookup, (ia, jb), 0)
      jd == 0 && continue
      me = h_act[t, u]
      @inbounds begin
        for k in ob
          (k == u) && continue
          me += eri_act[t, u, k, k] - eri_act[t, k, k, u]
        end
        for k in oa
          me += eri_act[t, u, k, k]
        end
        sigma[jd] += s_b * me * vi
      end
    end

    # Opposite-spin alpha-beta doubles (t != u and v_o != w_o)
    for (ja, t, u, s_a) in a_1exc[ia]
      t == u && continue
      for (jb, vo, wo, s_b) in b_1exc[ib]
        vo == wo && continue
        jd = get(det_lookup, (ja, jb), 0)
        jd == 0 && continue
        @inbounds sigma[jd] += (s_a * s_b) * eri_act[t, u, vo, wo] * vi
      end
    end
  end

  # 3. Same-spin alpha-alpha doubles (distinct orbital pairs)
  for (_, grp) in a_nm2
    ng = length(grp)
    ng < 2 && continue
    for p1 in 1:ng
      ia, u, w, s1 = grp[p1]
      for p2 in 1:ng
        ja, t, v_o, s2 = grp[p2]
        # Exclude diagonal and 1-diff (overlap in orbitals already accounted for above)
        (t == u || t == w || v_o == u || v_o == w) && continue
        me = (s1 * s2) * (eri_act[t, u, v_o, w] - eri_act[t, w, v_o, u])
        abs(me) < 1e-16 && continue
        for (ib, id) in dets_by_a[ia]
          jd = get(det_lookup, (ja, ib), 0)
          jd == 0 && continue
          @inbounds sigma[jd] += me * v[id]
        end
      end
    end
  end

  # 4. Same-spin beta-beta doubles (distinct orbital pairs)
  for (_, grp) in b_nm2
    ng = length(grp)
    ng < 2 && continue
    for p1 in 1:ng
      ib, u, w, s1 = grp[p1]
      for p2 in 1:ng
        jb, t, v_o, s2 = grp[p2]
        (t == u || t == w || v_o == u || v_o == w) && continue
        me = (s1 * s2) * (eri_act[t, u, v_o, w] - eri_act[t, w, v_o, u])
        abs(me) < 1e-16 && continue
        for (ia, id) in dets_by_b[ib]
          jd = get(det_lookup, (ia, jb), 0)
          jd == 0 && continue
          @inbounds sigma[jd] += me * v[id]
        end
      end
    end
  end

  return sigma
end

"""
    solve_gas_ci(h_act, eri_act, basis::GasBasis, nstates::Int;
                 maxit::Int=100, tol::Float64=1e-10, dense_max_det::Int=500,
                 prev_vecs=nothing) -> (evals, evecs, converged)

Solve the GAS CI eigenvalue problem for the lowest `nstates` roots.
Uses exact dense diagonalization when `n_det <= dense_max_det`, and
multi-root Davidson otherwise.
"""
function solve_gas_ci(h_act::AbstractMatrix{Float64},
                      eri_act::AbstractArray{Float64,4},
                      basis::GasBasis{OP},
                      nstates::Int;
                      maxit::Int=100,
                      tol::Float64=1e-10,
                      dense_max_det::Int=500,
                      prev_vecs::Union{Nothing,Matrix{Float64}}=nothing) where {OP<:Unsigned}
  n_det = length(basis.dets)
  nstates <= n_det || error("Requested nstates=$nstates exceeds GAS determinant count n_det=$n_det.")

  diag_H, occ_a_list, occ_b_list = _compute_gas_diag_H(basis, h_act, eri_act)
  a_1exc = _build_spin_1exc(basis.alpha_strs, basis.alpha_map, basis.n_act; include_diag=true)
  b_1exc = _build_spin_1exc(basis.beta_strs, basis.beta_map, basis.n_act; include_diag=true)
  a_nm2 = _build_nminus2_groups(basis.alpha_strs, basis.n_act)
  b_nm2 = _build_nminus2_groups(basis.beta_strs, basis.n_act)

  if n_det <= dense_max_det
    H = zeros(Float64, n_det, n_det)
    unit_v = zeros(Float64, n_det)
    col = zeros(Float64, n_det)
    for j in 1:n_det
      fill!(unit_v, 0.0)
      unit_v[j] = 1.0
      _gas_hv!(col, unit_v, basis, h_act, eri_act, diag_H, occ_a_list, occ_b_list,
               a_1exc, b_1exc, a_nm2, b_nm2)
      H[:, j] .= col
    end
    H .= 0.5 .* (H .+ H')
    F = eigen(Hermitian(H))
    return F.values[1:nstates], F.vectors[:, 1:nstates], true
  end

  # Multi-root Davidson for larger GAS spaces
  max_sub = min(n_det, max(20, 6 * nstates))
  V = zeros(Float64, n_det, max_sub)
  HV = zeros(Float64, n_det, max_sub)

  # Initialize guess vectors from previous macro-step or lowest diagonal determinants
  k_init = min(max_sub, max(nstates + 2, nstates))
  order = sortperm(diag_H)
  n_cur = 0
  if prev_vecs !== nothing && size(prev_vecs, 1) == n_det
    for r in 1:min(nstates, size(prev_vecs, 2))
      w = copy(prev_vecs[:, r])
      for j in 1:n_cur
        w .-= dot(V[:, j], w) .* V[:, j]
      end
      nw = norm(w)
      if nw > 1e-12
        n_cur += 1
        V[:, n_cur] .= w ./ nw
      end
    end
  end
  idx_d = 1
  while n_cur < k_init && idx_d <= n_det
    w = zeros(Float64, n_det)
    w[order[idx_d]] = 1.0
    idx_d += 1
    for j in 1:n_cur
      w .-= dot(V[:, j], w) .* V[:, j]
    end
    nw = norm(w)
    if nw > 1e-12
      n_cur += 1
      V[:, n_cur] .= w ./ nw
    end
  end

  for j in 1:n_cur
    _gas_hv!(view(HV, :, j), view(V, :, j), basis, h_act, eri_act, diag_H,
             occ_a_list, occ_b_list, a_1exc, b_1exc, a_nm2, b_nm2)
  end

  evals = zeros(Float64, nstates)
  evecs = zeros(Float64, n_det, nstates)
  converged = false

  for _ in 1:maxit
    Hsub = V[:, 1:n_cur]' * HV[:, 1:n_cur]
    Hsub .= 0.5 .* (Hsub .+ Hsub')
    F = eigen(Hermitian(Hsub))
    evals .= F.values[1:nstates]
    ritz = V[:, 1:n_cur] * F.vectors[:, 1:nstates]
    h_ritz = HV[:, 1:n_cur] * F.vectors[:, 1:nstates]
    evecs .= ritz

    max_res = 0.0
    new_dirs = Vector{Vector{Float64}}()
    for r in 1:nstates
      res = h_ritz[:, r] .- evals[r] .* ritz[:, r]
      rn = norm(res)
      max_res = max(max_res, rn)
      if rn > tol
        corr = similar(res)
        @inbounds for i in 1:n_det
          denom = evals[r] - diag_H[i]
          corr[i] = abs(denom) > 1e-6 ? res[i] / denom : 0.0
        end
        for j in 1:n_cur
          corr .-= dot(V[:, j], corr) .* V[:, j]
        end
        for q in new_dirs
          corr .-= dot(q, corr) .* q
        end
        cn = norm(corr)
        if cn > 1e-12
          push!(new_dirs, corr ./ cn)
        end
      end
    end

    if max_res <= tol
      converged = true
      break
    end
    isempty(new_dirs) && break

    if n_cur + length(new_dirs) > max_sub
      n_keep = min(nstates, max_sub - length(new_dirs))
      V[:, 1:n_keep] .= ritz[:, 1:n_keep]
      HV[:, 1:n_keep] .= h_ritz[:, 1:n_keep]
      n_cur = n_keep
      # Re-orthogonalize new_dirs against collapsed basis
      kept_dirs = Vector{Vector{Float64}}()
      for d in new_dirs
        w = copy(d)
        for j in 1:n_cur
          w .-= dot(V[:, j], w) .* V[:, j]
        end
        for q in kept_dirs
          w .-= dot(q, w) .* q
        end
        wn = norm(w)
        if wn > 1e-12
          push!(kept_dirs, w ./ wn)
        end
      end
      new_dirs = kept_dirs
    end

    for d in new_dirs
      n_cur < max_sub || break
      n_cur += 1
      V[:, n_cur] .= d
      _gas_hv!(view(HV, :, n_cur), view(V, :, n_cur), basis, h_act, eri_act, diag_H,
               occ_a_list, occ_b_list, a_1exc, b_1exc, a_nm2, b_nm2)
    end
  end

  return evals, evecs, converged
end

"""
    compute_gas_rdms(basis::GasBasis, coeff::AbstractVector{Float64})
      -> (D1, P2_chem, D1_a, D1_b)

Compute exact spin-resolved 1-RDMs `D1_a`, `D1_b`, spin-summed active 1-RDM
`D1 = D1_a + D1_b` (trace = `N_act`), and chemist active 2-RDM `P2_chem[t,u,v,w]`
(`trace_{t,v} P2_chem[t,t,v,v] = N_act * (N_act - 1)`) for CI vector `coeff`.
"""
function compute_gas_rdms(basis::GasBasis{OP}, coeff::AbstractVector{Float64}) where {OP<:Unsigned}
  n_act = basis.n_act
  D1_a = zeros(Float64, n_act, n_act)
  D1_b = zeros(Float64, n_act, n_act)
  P2 = zeros(Float64, n_act, n_act, n_act, n_act)

  a_1exc = _build_spin_1exc(basis.alpha_strs, basis.alpha_map, n_act; include_diag=true)
  b_1exc = _build_spin_1exc(basis.beta_strs, basis.beta_map, n_act; include_diag=true)
  a_nm2 = _build_nminus2_groups(basis.alpha_strs, n_act)
  b_nm2 = _build_nminus2_groups(basis.beta_strs, n_act)

  det_lookup = basis.det_lookup
  dets_by_b = [Tuple{Int,Int}[] for _ in 1:length(basis.beta_strs)]
  dets_by_a = [Tuple{Int,Int}[] for _ in 1:length(basis.alpha_strs)]
  for (id, (ia, ib)) in enumerate(basis.dets)
    push!(dets_by_b[ib], (ia, id))
    push!(dets_by_a[ia], (ib, id))
  end

  # 1-RDMs and alpha-beta 2-RDM
  for (id, (ia, ib)) in enumerate(basis.dets)
    ci = coeff[id]
    abs(ci) < 1e-16 && continue

    for (ja, t, u, s_a) in a_1exc[ia]
      jd = get(det_lookup, (ja, ib), 0)
      if jd != 0
        @inbounds D1_a[t, u] += s_a * coeff[jd] * ci
      end
      for (jb, vo, wo, s_b) in b_1exc[ib]
        jd2 = get(det_lookup, (ja, jb), 0)
        jd2 == 0 && continue
        val = (s_a * s_b) * coeff[jd2] * ci
        @inbounds begin
          P2[t, u, vo, wo] += val
          P2[vo, wo, t, u] += val
        end
      end
    end

    for (jb, t, u, s_b) in b_1exc[ib]
      jd = get(det_lookup, (ia, jb), 0)
      if jd != 0
        @inbounds D1_b[t, u] += s_b * coeff[jd] * ci
      end
    end
  end

  # Same-spin alpha-alpha 2-RDM
  for (_, grp) in a_nm2
    ng = length(grp)
    for p1 in 1:ng
      ia, u, w, s1 = grp[p1]
      for p2 in 1:ng
        ja, t, vo, s2 = grp[p2]
        sgn = s1 * s2
        for (ib, id) in dets_by_a[ia]
          ci = coeff[id]
          abs(ci) < 1e-16 && continue
          jd = get(det_lookup, (ja, ib), 0)
          jd == 0 && continue
          val = sgn * ci * coeff[jd]
          @inbounds begin
            P2[t, u, vo, w] += val
            P2[vo, u, t, w] -= val
            P2[t, w, vo, u] -= val
            P2[vo, w, t, u] += val
          end
        end
      end
    end
  end

  # Same-spin beta-beta 2-RDM
  for (_, grp) in b_nm2
    ng = length(grp)
    for p1 in 1:ng
      ib, u, w, s1 = grp[p1]
      for p2 in 1:ng
        jb, t, vo, s2 = grp[p2]
        sgn = s1 * s2
        for (ia, id) in dets_by_b[ib]
          ci = coeff[id]
          abs(ci) < 1e-16 && continue
          jd = get(det_lookup, (ia, jb), 0)
          jd == 0 && continue
          val = sgn * ci * coeff[jd]
          @inbounds begin
            P2[t, u, vo, w] += val
            P2[vo, u, t, w] -= val
            P2[t, w, vo, u] -= val
            P2[vo, w, t, u] += val
          end
        end
      end
    end
  end

  D1_a .= 0.5 .* (D1_a .+ D1_a')
  D1_b .= 0.5 .* (D1_b .+ D1_b')
  D1 = D1_a .+ D1_b
  return D1, P2, D1_a, D1_b
end

"""
    symmetrize_chemist_d2(P2::Array{Float64,4}) -> Array{Float64,4}

Convert a chemist active 2-RDM `P2[t,u,v,w] = <E^t_u E^v_w - δ_{uv} E^t_w>` into
the `(t <-> u)`-symmetrized tensor `D2[t,u,v,w] = 0.5 * (P2[t,u,v,w] + P2[u,t,v,w])`
expected by the DF-MCSCF Fock/A/Hessian contractions.
"""
function symmetrize_chemist_d2(P2::Array{Float64,4})
  n = size(P2, 1)
  D2 = zeros(Float64, n, n, n, n)
  @inbounds for w in 1:n, v in 1:n, u in 1:n, t in 1:n
    D2[t, u, v, w] = 0.5 * (P2[t, u, v, w] + P2[u, t, v, w])
  end
  return D2
end
