#ifndef ELEMCO_AIM_DIRECT_BRIDGE_H
#define ELEMCO_AIM_DIRECT_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 when built with AIM_DIRECT=ON, 0 when OFF (default). */
int32_t elemco_aim_direct_enabled(void);

/* Populates libaim 0.0.x version triple (returns 0 if enabled, -1 if disabled). */
int32_t elemco_aim_direct_version(int32_t *major, int32_t *minor, int32_t *patch);

/* Analyze raw Cartesian primitives + MOs + optional SA-GASSCF 1-RDM/active 2-RDM.
 * All multidimensional matrices passed across C ABI are row-major double arrays.
 * Returns AIM_OK (0) on success, or negative AIM_ERR_* status code. */
int32_t elemco_aim_direct_analyze_raw(
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz,
    int32_t n_prims,
    const int32_t *prim_center_0based,
    const int32_t *prim_keith_type,
    const int32_t *prim_lxyz_explicit,
    const double *prim_exponents,
    int32_t n_mo,
    const double *mo_occ,
    const double *mo_prim_coeffs,
    const double *rdm1_mo_optional,
    int32_t n_inact,
    const int32_t *inact_mo_idx_0based,
    int32_t n_act,
    const int32_t *act_mo_idx_0based,
    const double *rdm1_act_optional,
    const double *rdm2_act_chem_optional,
    int32_t n_threads,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    int32_t *counts_nbrc_out4,
    int32_t *euler_out,
    double *atoms_flat_out,
    double *summary_out4);

#ifdef __cplusplus
}
#endif

#endif /* ELEMCO_AIM_DIRECT_BRIDGE_H */
