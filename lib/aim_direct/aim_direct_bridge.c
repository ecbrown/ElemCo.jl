#include "aim_direct_bridge.h"

#include <stdlib.h>

#ifndef ELEMCO_AIM_DIRECT
#define ELEMCO_AIM_DIRECT 0
#endif

#if ELEMCO_AIM_DIRECT
#include "amalgamation/aim.h"
#endif

int32_t elemco_aim_direct_enabled(void)
{
    return ELEMCO_AIM_DIRECT ? 1 : 0;
}

int32_t elemco_aim_direct_version(int32_t *major, int32_t *minor, int32_t *patch)
{
#if ELEMCO_AIM_DIRECT
    if (major) *major = aim_version_major();
    if (minor) *minor = aim_version_minor();
    if (patch) *patch = aim_version_patch();
    return 0;
#else
    if (major) *major = 0;
    if (minor) *minor = 0;
    if (patch) *patch = 0;
    return -1;
#endif
}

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
    double *summary_out4)
{
#if ELEMCO_AIM_DIRECT
    int32_t status = AIM_OK;
    double ortho_err = 0.0;
    int32_t perm_repaired = 0;

    if (n_atoms <= 0 || !atoms_flat_out || !summary_out4) {
        return AIM_ERR_ARG;
    }

    aim_ctx *ctx = aim_ctx_create(AIM_LINALG_INTERNAL, n_threads);
    if (!ctx) {
        return AIM_ERR_NOMEM;
    }

    aim_wfn *wfn = aim_wfn_create_raw_prims(
        n_atoms, nuclear_charges, atom_xyz,
        n_prims, prim_center_0based, prim_keith_type, prim_lxyz_explicit, prim_exponents,
        n_mo, mo_occ, mo_prim_coeffs, rdm1_mo_optional,
        1, &ortho_err, &perm_repaired, &status
    );
    if (!wfn) {
        aim_ctx_destroy(ctx);
        return (status != AIM_OK) ? status : AIM_ERR_ARG;
    }

    if (n_act > 0 && rdm1_act_optional && rdm2_act_chem_optional) {
        status = aim_wfn_set_active_2rdm(
            wfn,
            n_inact, inact_mo_idx_0based,
            n_act, act_mo_idx_0based,
            mo_prim_coeffs,
            rdm1_act_optional,
            rdm2_act_chem_optional
        );
        if (status != AIM_OK) {
            aim_wfn_destroy(wfn);
            aim_ctx_destroy(ctx);
            return status;
        }
    }

    if (counts_nbrc_out4 && euler_out) {
        int32_t max_cps = 8 * n_atoms + 32;
        aim_cp *cps = (aim_cp *)calloc((size_t)max_cps, sizeof(aim_cp));
        if (!cps) {
            aim_wfn_destroy(wfn);
            aim_ctx_destroy(ctx);
            return AIM_ERR_NOMEM;
        }
        status = aim_find_critical_points(ctx, wfn, max_cps, cps, counts_nbrc_out4, euler_out);
        free(cps);
        if (status != AIM_OK) {
            aim_wfn_destroy(wfn);
            aim_ctx_destroy(ctx);
            return status;
        }
    }

    status = aim_integrate_basins_flat(
        ctx, wfn,
        n_theta, n_phi, n_rad,
        compute_iqa,
        atoms_flat_out,
        summary_out4
    );

    aim_wfn_destroy(wfn);
    aim_ctx_destroy(ctx);
    return status;
#else
    (void)n_atoms;
    (void)nuclear_charges;
    (void)atom_xyz;
    (void)n_prims;
    (void)prim_center_0based;
    (void)prim_keith_type;
    (void)prim_lxyz_explicit;
    (void)prim_exponents;
    (void)n_mo;
    (void)mo_occ;
    (void)mo_prim_coeffs;
    (void)rdm1_mo_optional;
    (void)n_inact;
    (void)inact_mo_idx_0based;
    (void)n_act;
    (void)act_mo_idx_0based;
    (void)rdm1_act_optional;
    (void)rdm2_act_chem_optional;
    (void)n_threads;
    (void)n_theta;
    (void)n_phi;
    (void)n_rad;
    (void)compute_iqa;
    (void)counts_nbrc_out4;
    (void)euler_out;
    (void)atoms_flat_out;
    (void)summary_out4;
    return -8;
#endif
}
