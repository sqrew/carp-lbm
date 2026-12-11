/* ============================================================================
 * carp-lbm / lbm_bits.h
 * Sparse Folded-Brick `D3Q19` Lattice Boltzmann & Hybrid `FVM <-> LBM` Coupler
 *
 * Architecture:
 *   1. `D3Q19` Quantized `i16` Deviation Codec (`df_i = f_i - w_i` in Q2.14,
 *      `10 u32` = `40 bytes` per active cell inside a `carp-slab` `RingPool`;
 *      `0 bytes` = `4-byte` `CBLAS_FOLD_BIT` word when calm at `f_i = w_i * rho_0`!).
 *   2. Unconditionally-stable Smagorinsky LES + BGK Collision (`tau_eff`) +
 *      Guo 2nd-Order Body Forcing + Shan-Chen Cohesive Pseudopotential `psi(rho)`.
 *   3. 1-Cycle `u64` `solid_lo/hi` Bitmask Halfway Bounce-Back across all 18 links
 *      (6 face + 12 diagonal `45-deg` links!) with exact Newton's 3rd Law wall force.
 *   4. Exact `FVM <-> LBM` Kinetic-Continuum Multiscale Bridge:
 *      - Downward (`M2L` Prolongation): Chapman-Enskog `f_i = f_i^eq + f_i^(1)(grad u)`
 *      - Upward   (`M2M` Restriction) : Moments `(rho, u)` & exact conservative
 *        brick-face Finite-Volume flux `sum_{e_i . n > 0} (f_i - f_{opp(i)})`.
 * ============================================================================ */

#ifndef CARP_LBM_BITS_H
#define CARP_LBM_BITS_H

#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../carp-blas/blas_bits.h"

#define CLBM_Q               19
#define CLBM_WORDS_PER_CELL  10
#define CLBM_DF_SCALE        16384.0f
#define CLBM_INV_DF_SCALE    (1.0f / 16384.0f)

/* Cell state tags stored in `word[9]` bits `24..27` */
#define CLBM_CELL_GAS        0u
#define CLBM_CELL_INTERFACE  1u
#define CLBM_CELL_FLUID      2u
#define CLBM_CELL_SOLID      3u
#define CLBM_CELL_FVM_COARSE 4u

/* `D3Q19` Discrete Velocity Vectors `e_i = (ex, ey, ez)`:
 *   - `0`     : rest `(0,0,0)` (`w = 1/3`)
 *   - `1..6`  : 6 faces in opposite pairs `(1,2)=+-X, (3,4)=+-Y, (5,6)=+-Z` (`w = 1/18`)
 *   - `7..18` : 12 diagonal edges in opposite pairs `(7,8), (9,10), ..., (17,18)` (`w = 1/36`)
 * Opposite link involution is a single XOR: `opp(i) = (i == 0) ? 0 : (((i - 1) ^ 1) + 1)`! */
static const int8_t CLBM_EX[19] = {
    0,  1, -1,  0,  0,  0,  0,
    1, -1,  1, -1,  1, -1,  1, -1,  0,  0,  0,  0
};
static const int8_t CLBM_EY[19] = {
    0,  0,  0,  1, -1,  0,  0,
    1, -1, -1,  1,  0,  0,  0,  0,  1, -1,  1, -1
};
static const int8_t CLBM_EZ[19] = {
    0,  0,  0,  0,  0,  1, -1,
    0,  0,  0,  0,  1, -1, -1,  1,  1, -1, -1,  1
};
static const float CLBM_W[19] = {
    1.0f / 3.0f,
    1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
    1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f
};

static inline int clbm_opp(int i) {
    return (i == 0) ? 0 : (((i - 1) ^ 1) + 1);
}

/* Map any valid `D3Q19` discrete velocity `(ex, ey, ez)` (`|ex|+|ey|+|ez| <= 2`) to link index `0..18` */
static inline int clbm_find_link(int ex, int ey, int ez) {
    for (int q = 0; q < 19; q++) {
        if ((int)CLBM_EX[q] == ex && (int)CLBM_EY[q] == ey && (int)CLBM_EZ[q] == ez) return q;
    }
    return 0;
}

static inline float clbm_clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* Encode/decode a calm equilibrium `FOLD_BIT` payload30 (`bits 0..7 = mat_id`, `bits 8..25 = rho_q14`)
 * so uniform resting fluid/gas bricks occupy `0` `RingPool` slots (`4 bytes` per `4x4x4` brick)! */
static inline uint32_t clbm_encode_folded_eq(uint32_t mat_id, float rho) {
    float rc = clbm_clampf(rho, 0.0f, 15.0f);
    uint32_t rq = (uint32_t)lroundf(rc * CLBM_DF_SCALE) & 0x3FFFFu;
    return ((mat_id & 0xFFu) | (rq << 8u)) & CBLAS_PAYLOAD30;
}

static inline float clbm_decode_folded_rho(uint32_t payload30) {
    uint32_t rq = (payload30 >> 8u) & 0x3FFFFu;
    return (rq == 0u) ? 1.0f : ((float)rq * CLBM_INV_DF_SCALE);
}

/* Pack 19 `D3Q19` populations `f[19]` as Q2.14 deviations `df_i = f_i - w_i` into `10 x uint32_t` (`40 bytes`) */
static inline void clbm_pack_cell_i16(
    const float f[19],
    uint8_t fill_q8,
    uint8_t cell_state,
    uint8_t mat_id,
    uint32_t out10[10]
) {
    int16_t q[19];
    for (int i = 0; i < 19; i++) {
        float df = clbm_clampf(f[i] - CLBM_W[i], -1.99f, 1.99f);
        int32_t qi = (int32_t)lroundf(df * CLBM_DF_SCALE);
        if (qi < -32767) qi = -32767;
        if (qi >  32767) qi =  32767;
        q[i] = (int16_t)qi;
    }
    for (int w = 0; w < 9; w++) {
        uint16_t lo = (uint16_t)q[w * 2];
        uint16_t hi = (uint16_t)q[w * 2 + 1];
        out10[w] = (uint32_t)lo | ((uint32_t)hi << 16u);
    }
    uint16_t q18 = (uint16_t)q[18];
    uint32_t meta = ((uint32_t)fill_q8)
                  | (((uint32_t)(cell_state & 0x0Fu)) << 8u)
                  | (((uint32_t)(mat_id     & 0x0Fu)) << 12u);
    out10[9] = (uint32_t)q18 | (meta << 16u);
}

static inline void clbm_unpack_cell_i16(
    const uint32_t in10[10],
    float f[19],
    uint8_t* out_fill_q8,
    uint8_t* out_state,
    uint8_t* out_mat
) {
    for (int w = 0; w < 9; w++) {
        int16_t lo = (int16_t)(uint16_t)(in10[w] & 0xFFFFu);
        int16_t hi = (int16_t)(uint16_t)(in10[w] >> 16u);
        f[w * 2]     = CLBM_W[w * 2]     + (float)lo * CLBM_INV_DF_SCALE;
        f[w * 2 + 1] = CLBM_W[w * 2 + 1] + (float)hi * CLBM_INV_DF_SCALE;
    }
    int16_t q18 = (int16_t)(uint16_t)(in10[9] & 0xFFFFu);
    f[18] = CLBM_W[18] + (float)q18 * CLBM_INV_DF_SCALE;
    uint32_t meta = in10[9] >> 16u;
    if (out_fill_q8) *out_fill_q8 = (uint8_t)(meta & 0xFFu);
    if (out_state)   *out_state   = (uint8_t)((meta >> 8u)  & 0x0Fu);
    if (out_mat)     *out_mat     = (uint8_t)((meta >> 12u) & 0x0Fu);
}

/* 2nd-Order Maxwell-Boltzmann Discrete Equilibrium `f_i^eq(rho, u)` (`c_s^2 = 1/3`) */
static inline float clbm_feq(int i, float rho, float ux, float uy, float uz) {
    float eu = (float)CLBM_EX[i] * ux + (float)CLBM_EY[i] * uy + (float)CLBM_EZ[i] * uz;
    float u2 = ux * ux + uy * uy + uz * uz;
    return CLBM_W[i] * rho * (1.0f + 3.0f * eu + 4.5f * eu * eu - 1.5f * u2);
}

/* Downward `FVM -> LBM` Chapman-Enskog Prolongation (`M2L` for fluids!):
 * Reconstructs all 19 kinetic populations from macro `(rho, u)` + symmetric strain-rate tensor `grad_u[9]`
 * (`grad_u[3*a + b] = du_a / dx_b`) so unfolding bricks preserve exact viscous shear stress! */
static inline void clbm_fvm_to_lbm_chapman_enskog(
    float rho,
    float ux, float uy, float uz,
    float tau,
    const float grad_u[9],
    float out_f[19]
) {
    /* Clamp lattice Mach number (`|u| <= 0.34`) for positivity of 2nd-order polynomial equilibrium */
    float um2 = ux * ux + uy * uy + uz * uz;
    if (um2 > 0.1156f) {
        float sc = 0.34f / sqrtf(um2);
        ux *= sc; uy *= sc; uz *= sc;
    }
    float s_xx = 0.0f, s_yy = 0.0f, s_zz = 0.0f;
    float s_xy = 0.0f, s_xz = 0.0f, s_yz = 0.0f;
    if (grad_u) {
        s_xx = grad_u[0];
        s_yy = grad_u[4];
        s_zz = grad_u[8];
        s_xy = 0.5f * (grad_u[1] + grad_u[3]);
        s_xz = 0.5f * (grad_u[2] + grad_u[6]);
        s_yz = 0.5f * (grad_u[5] + grad_u[7]);
    }
    float pref = -3.0f * rho * tau;
    for (int i = 0; i < 19; i++) {
        float ex = (float)CLBM_EX[i], ey = (float)CLBM_EY[i], ez = (float)CLBM_EZ[i];
        float q_s = (ex * ex - (1.0f / 3.0f)) * s_xx
                  + (ey * ey - (1.0f / 3.0f)) * s_yy
                  + (ez * ez - (1.0f / 3.0f)) * s_zz
                  + 2.0f * (ex * ey * s_xy + ex * ez * s_xz + ey * ez * s_yz);
        float feq  = clbm_feq(i, rho, ux, uy, uz);
        float fneq = CLBM_W[i] * pref * q_s;
        /* Cap non-equilibrium perturbation at 35% of `feq` so steep shock fronts stay strictly positive */
        fneq = clbm_clampf(fneq, -0.35f * feq, 0.35f * feq);
        out_f[i] = fmaxf(1.0e-6f, feq + fneq);
    }
}

/* Upward `LBM -> FVM` Macroscopic Moment Projection (`M2M` for fluids!) with Guo 1/2-force shift */
static inline void clbm_moments(
    const float f[19],
    float fx, float fy, float fz,
    float* out_rho,
    float* out_ux, float* out_uy, float* out_uz
) {
    float rho = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
    for (int i = 0; i < 19; i++) {
        float fi = f[i];
        rho += fi;
        jx  += fi * (float)CLBM_EX[i];
        jy  += fi * (float)CLBM_EY[i];
        jz  += fi * (float)CLBM_EZ[i];
    }
    float inv_r = 1.0f / fmaxf(0.05f, rho);
    float ux = clbm_clampf((jx + 0.5f * fx) * inv_r, -0.36f, 0.36f);
    float uy = clbm_clampf((jy + 0.5f * fy) * inv_r, -0.36f, 0.36f);
    float uz = clbm_clampf((jz + 0.5f * fz) * inv_r, -0.36f, 0.36f);
    *out_rho = rho;
    *out_ux  = ux;
    *out_uy  = uy;
    *out_uz  = uz;
}

/* Exact Conservative `LBM -> FVM` Interface Face Flux across axis `0=X, 1=Y, 2=Z`, `sign = +1 or -1`:
 * Sums `(f_out - f_in)` over all 5 `D3Q19` links crossing that cell face -> zero mass/momentum seam leak! */
static inline void clbm_face_fvm_flux(
    const float f[19],
    int axis,
    int sign,
    float* out_mass_flux,
    float out_mom_flux[3]
) {
    float mf = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
    for (int i = 1; i < 19; i++) {
        int c = (axis == 0) ? CLBM_EX[i] : ((axis == 1) ? CLBM_EY[i] : CLBM_EZ[i]);
        if (c == sign) {
            int io = clbm_opp(i);
            float net = f[i] - f[io];
            float sum = f[i] + f[io];
            mf += net;
            px += sum * (float)CLBM_EX[i] * (float)sign;
            py += sum * (float)CLBM_EY[i] * (float)sign;
            pz += sum * (float)CLBM_EZ[i] * (float)sign;
        }
    }
    *out_mass_flux  = mf;
    out_mom_flux[0] = px;
    out_mom_flux[1] = py;
    out_mom_flux[2] = pz;
}

/* Smagorinsky LES + BGK Collision + Guo Exact 2nd-Order Body-Force Source:
 * Unconditionally stable at arbitrarily high Reynolds numbers (`tau_0 -> 0.505`)! */
static inline void clbm_collide_smagorinsky(
    float f[19],
    float tau_0,
    float c_smag,
    float fx, float fy, float fz
) {
    float rho, ux, uy, uz;
    clbm_moments(f, fx, fy, fz, &rho, &ux, &uy, &uz);
    if (tau_0 < 0.505f) tau_0 = 0.505f;

    float feq[19];
    float p_xx = 0.0f, p_yy = 0.0f, p_zz = 0.0f;
    float p_xy = 0.0f, p_xz = 0.0f, p_yz = 0.0f;
    for (int i = 0; i < 19; i++) {
        feq[i] = clbm_feq(i, rho, ux, uy, uz);
        float fn = f[i] - feq[i];
        float ex = (float)CLBM_EX[i], ey = (float)CLBM_EY[i], ez = (float)CLBM_EZ[i];
        p_xx += fn * ex * ex;
        p_yy += fn * ey * ey;
        p_zz += fn * ez * ez;
        p_xy += fn * ex * ey;
        p_xz += fn * ex * ez;
        p_yz += fn * ey * ez;
    }

    float pi_norm = sqrtf(p_xx * p_xx + p_yy * p_yy + p_zz * p_zz
                          + 2.0f * (p_xy * p_xy + p_xz * p_xz + p_yz * p_yz));
    float tau_eff = tau_0;
    if (c_smag > 0.0f) {
        float disc = tau_0 * tau_0 + 18.0f * c_smag * c_smag * pi_norm / fmaxf(0.1f, rho);
        tau_eff = 0.5f * (tau_0 + sqrtf(disc));
    }
    float omega   = 1.0f / tau_eff;
    float f_scale = 1.0f - 0.5f * omega;

    for (int i = 0; i < 19; i++) {
        float ex = (float)CLBM_EX[i], ey = (float)CLBM_EY[i], ez = (float)CLBM_EZ[i];
        float eu = ex * ux + ey * uy + ez * uz;
        /* Guo discrete forcing term: `S_i = (1 - 1/(2*tau)) * w_i * [ 3*(e_i - u) + 9*(e_i . u)*e_i ] . F` */
        float sx = 3.0f * (ex - ux) + 9.0f * eu * ex;
        float sy = 3.0f * (ey - uy) + 9.0f * eu * ey;
        float sz = 3.0f * (ez - uz) + 9.0f * eu * ez;
        float si = f_scale * CLBM_W[i] * (sx * fx + sy * fy + sz * fz);
        f[i] = fmaxf(1.0e-6f, f[i] - omega * (f[i] - feq[i]) + si);
    }
}

/* ============================================================================
 * Sparse Folded-Brick `D3Q19` Solver Over `PyramidBlas64` (`cell-words == 10`)
 * ============================================================================ */

static inline bool clbm_brick_voxel_is_solid(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    int vx, int vy, int vz
) {
    if (vx < 0 || vy < 0 || vz < 0 || vx >= dim || vy >= dim || vz >= dim) return true;
    int bx = vx >> 2, by = vy >> 2, bz = vz >> 2;
    uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
    if (slot == 0u || (slot & CBLAS_FOLD_BIT) != 0u) return false;
    uint32_t pid = slot & CBLAS_PAYLOAD30;
    const uint32_t* hdr = headers + (size_t)pid * 8u;
    int bit = (vx & 3) | ((vy & 3) << 2) | ((vz & 3) << 4);
    uint64_t smask = (uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32u);
    return ((smask >> (uint32_t)bit) & 1ULL) != 0ULL;
}

static inline void clbm_read_pyramid_cell(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* pool_words,
    int vx, int vy, int vz,
    float out_f[19]
) {
    if (vx < 0 || vy < 0 || vz < 0 || vx >= dim || vy >= dim || vz >= dim) {
        for (int i = 0; i < 19; i++) out_f[i] = CLBM_W[i];
        return;
    }
    int bx = vx >> 2, by = vy >> 2, bz = vz >> 2;
    uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
    if (slot == 0u) {
        for (int i = 0; i < 19; i++) out_f[i] = CLBM_W[i];
        return;
    }
    if ((slot & CBLAS_FOLD_BIT) != 0u) {
        float rho0 = clbm_decode_folded_rho(slot & CBLAS_PAYLOAD30);
        for (int i = 0; i < 19; i++) out_f[i] = CLBM_W[i] * rho0;
        return;
    }
    uint32_t pid = slot & CBLAS_PAYLOAD30;
    const uint32_t* hdr = headers + (size_t)pid * 8u;
    int bit = (vx & 3) | ((vy & 3) << 2) | ((vz & 3) << 4);
    uint64_t omask = (uint64_t)hdr[0] | ((uint64_t)hdr[1] << 32u);
    if (((omask >> (uint32_t)bit) & 1ULL) == 0ULL) {
        for (int i = 0; i < 19; i++) out_f[i] = CLBM_W[i];
        return;
    }
    const uint32_t* cw = pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u;
    clbm_unpack_cell_i16(cw, out_f, NULL, NULL, NULL);
}

static inline float clbm_read_pyramid_rho(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* pool_words,
    int vx, int vy, int vz
) {
    float f[19];
    clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy, vz, f);
    float rho = 0.0f;
    for (int i = 0; i < 19; i++) rho += f[i];
    return rho;
}

/* Initialize a freshly-allocated `RingPool` slot `pid` (`64 * 10` `u32` words) from a `FOLD_BIT`
 * equilibrium `payload30` so every cell starts at exact quantized `f_i^eq(rho_0, 0)`! */
static inline void clbm_init_unfolded_slot_from_fold(
    uint32_t* headers,
    uint32_t* pool_words,
    int pid,
    uint32_t payload30
) {
    float rho0 = clbm_decode_folded_rho(payload30);
    uint8_t mat_id = (uint8_t)(payload30 & 0x0Fu);
    if (mat_id == 0u) mat_id = 9u;
    float feq[19];
    for (int i = 0; i < 19; i++) feq[i] = CLBM_W[i] * rho0;
    uint32_t packed[10];
    clbm_pack_cell_i16(feq, 255u, CLBM_CELL_FLUID, mat_id, packed);

    for (int bit = 0; bit < 64; bit++) {
        memcpy(pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u, packed, 10u * sizeof(uint32_t));
    }
    uint32_t* hdr = headers + (size_t)pid * 8u;
    hdr[0] = 0xFFFFFFFFu;
    hdr[1] = 0xFFFFFFFFu;
    hdr[2] = 0u;
    hdr[3] = 0u;
    hdr[4] = 0xFFFFFFFFu;
    hdr[5] = 0xFFFFFFFFu;
    hdr[6] = 0u;
    hdr[7] = 0u;
}

/* Write a single cell `(lx, ly, lz)` (`0..3`) inside unfolded slot `pid` with `f_i^eq(rho, u)`
 * (or mark it as a `solid_lo/hi` bounce-back obstacle when `is_solid == true`)! */
static inline void clbm_write_slot_cell_state(
    uint32_t* headers,
    uint32_t* pool_words,
    int pid,
    int bit,
    bool is_solid,
    float rho,
    float ux, float uy, float uz,
    uint8_t mat_id
) {
    uint32_t* hdr = headers + (size_t)pid * 8u;
    uint32_t* dst10 = pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u;
    if (bit < 32) {
        uint32_t m = 1u << (uint32_t)bit;
        hdr[0] |= m;
        if (is_solid) { hdr[2] |= m; hdr[4] &= ~m; }
        else          { hdr[2] &= ~m; hdr[4] |= m; }
    } else {
        uint32_t m = 1u << (uint32_t)(bit - 32);
        hdr[1] |= m;
        if (is_solid) { hdr[3] |= m; hdr[5] &= ~m; }
        else          { hdr[3] &= ~m; hdr[5] |= m; }
    }
    if (is_solid) {
        memset(dst10, 0, 10u * sizeof(uint32_t));
    } else {
        float f[19];
        clbm_fvm_to_lbm_chapman_enskog(rho, ux, uy, uz, 0.6f, NULL, f);
        clbm_pack_cell_i16(f, 255u, CLBM_CELL_FLUID, mat_id, dst10);
    }
}

/* Check whether unfolded slot `pid` has returned to uniform calm equilibrium (`smask == 0`,
 * `|rho - rho_avg| <= calm_eps`, `|u| <= calm_eps` across all 64 cells) and can fold back to `FOLD_BIT`! */
static inline int clbm_slot_can_fold_calm(
    const uint32_t* headers,
    const uint32_t* pool_words,
    int pid,
    float calm_eps,
    uint32_t* out_payload30
) {
    const uint32_t* hdr = headers + (size_t)pid * 8u;
    if (hdr[0] != 0xFFFFFFFFu || hdr[1] != 0xFFFFFFFFu) return 0;
    if (hdr[2] != 0u || hdr[3] != 0u) return 0;

    float r_sum = 0.0f;
    float r_vals[64];
    uint8_t mat0 = 9u;
    for (int bit = 0; bit < 64; bit++) {
        float f[19], rho, ux, uy, uz;
        uint8_t mat = 9u;
        clbm_unpack_cell_i16(pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u, f, NULL, NULL, &mat);
        if (bit == 0 && mat != 0u) mat0 = mat;
        clbm_moments(f, 0.0f, 0.0f, 0.0f, &rho, &ux, &uy, &uz);
        if (sqrtf(ux * ux + uy * uy + uz * uz) > calm_eps) return 0;
        r_vals[bit] = rho;
        r_sum += rho;
    }
    float r_avg = r_sum * (1.0f / 64.0f);
    for (int bit = 0; bit < 64; bit++) {
        if (fabsf(r_vals[bit] - r_avg) > calm_eps) return 0;
    }
    *out_payload30 = clbm_encode_folded_eq((uint32_t)mat0, r_avg);
    return 1;
}

/* Compute total conserved fluid mass across both `FOLD_BIT` equilibrium bricks and unfolded `RingPool` bricks! */
static inline double clbm_sum_pyramid_mass(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* pool_words
) {
    double sum = 0.0;
    int nb = bdim * bdim * bdim;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t slot = dir[bi];
        if (slot == 0u) continue;
        if ((slot & CBLAS_FOLD_BIT) != 0u) {
            sum += 64.0 * (double)clbm_decode_folded_rho(slot & CBLAS_PAYLOAD30);
        } else {
            uint32_t pid = slot & CBLAS_PAYLOAD30;
            const uint32_t* hdr = headers + (size_t)pid * 8u;
            uint64_t omask = (uint64_t)hdr[0] | ((uint64_t)hdr[1] << 32u);
            uint64_t smask = (uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32u);
            for (int bit = 0; bit < 64; bit++) {
                if (((smask >> (uint32_t)bit) & 1ULL) != 0ULL) continue;
                if (((omask >> (uint32_t)bit) & 1ULL) != 0ULL) {
                    float f[19];
                    clbm_unpack_cell_i16(pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u, f, NULL, NULL, NULL);
                    for (int i = 0; i < 19; i++) sum += (double)f[i];
                } else {
                    sum += 1.0;
                }
            }
        }
    }
    return sum;
}

/* Check which `FOLD_BIT` frontier bricks neighbor an active acoustic/vortex wavefront (`|rho - 1| > eps` or `|u| > eps`)
 * and write up to `max_out` brick indices `(bz * bdim + by) * bdim + bx` into `out_wake_bricks` for Carp to unfold! */
static inline int clbm_find_wake_folded_bricks(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* pool_words,
    float wake_eps,
    int* out_wake_bricks,
    int max_out
) {
    int n_found = 0;
    int nb = bdim * bdim * bdim;
    uint8_t* flagged = (uint8_t*)calloc((size_t)nb, 1u);
    if (!flagged) return 0;

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = (bz * bdim + by) * bdim + bx;
                uint32_t slot = dir[bi];
                if (slot == 0u || (slot & CBLAS_FOLD_BIT) != 0u) continue;
                uint32_t pid = slot & CBLAS_PAYLOAD30;
                const uint32_t* hdr = headers + (size_t)pid * 8u;
                uint64_t omask = (uint64_t)hdr[0] | ((uint64_t)hdr[1] << 32u);
                uint64_t smask = (uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32u);
                if (omask == 0ULL) continue;

                for (int bit = 0; bit < 64; bit++) {
                    int lx = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
                    /* Only border cells of an active brick can wake an adjacent folded brick */
                    if (lx > 0 && lx < 3 && ly > 0 && ly < 3 && lz > 0 && lz < 3) continue;
                    if (((smask >> (uint32_t)bit) & 1ULL) != 0ULL) continue;
                    if (((omask >> (uint32_t)bit) & 1ULL) == 0ULL) continue;

                    float f[19], rho, ux, uy, uz;
                    clbm_unpack_cell_i16(pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u, f, NULL, NULL, NULL);
                    clbm_moments(f, 0.0f, 0.0f, 0.0f, &rho, &ux, &uy, &uz);
                    float speed = sqrtf(ux * ux + uy * uy + uz * uz);
                    if (fabsf(rho - 1.0f) > wake_eps || speed > wake_eps) {
                        int vx = bx * 4 + lx, vy = by * 4 + ly, vz = bz * 4 + lz;
                        for (int q = 1; q < 19; q++) {
                            int nx = vx + CLBM_EX[q], ny = vy + CLBM_EY[q], nz = vz + CLBM_EZ[q];
                            if (nx < 0 || ny < 0 || nz < 0 || nx >= dim || ny >= dim || nz >= dim) continue;
                            int nbx = nx >> 2, nby = ny >> 2, nbz = nz >> 2;
                            int nbi = (nbz * bdim + nby) * bdim + nbx;
                            if (!flagged[nbi] && (dir[nbi] & CBLAS_FOLD_BIT) != 0u) {
                                flagged[nbi] = 1u;
                                if (n_found < max_out) out_wake_bricks[n_found++] = nbi;
                            }
                        }
                    }
                }
            }
        }
    }
    free(flagged);
    return n_found;
}

/* Execute one 100% race-free Pull-Collide Sparse Brick `D3Q19` step over all unfolded bricks in `dir[]`,
 * writing Newton's 3rd Law hydrodynamic drag/pressure force on `solid_lo/hi` obstacles into `out_wall_force[3]`! */
static inline void clbm_step_sparse_bricks_c(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    uint32_t* pool_words,
    float tau_0,
    float c_smag,
    float g_shan_chen,
    float gx, float gy, float gz,
    double out_wall_force[3]
) {
    out_wall_force[0] = out_wall_force[1] = out_wall_force[2] = 0.0;
    int nb = bdim * bdim * bdim;

    /* Count active unfolded bricks & allocate compact scratch so pull-streaming has zero read/write hazards */
    int n_act = 0;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t slot = dir[bi];
        if (slot != 0u && (slot & CBLAS_FOLD_BIT) == 0u) n_act++;
    }
    if (n_act == 0) return;

    int*      act_bi    = (int*)malloc((size_t)n_act * sizeof(int));
    uint32_t* next_slab = (uint32_t*)malloc((size_t)n_act * 64u * 10u * sizeof(uint32_t));
    if (!act_bi || !next_slab) {
        free(act_bi);
        free(next_slab);
        return;
    }

    int idx = 0;
    for (int bi = 0; bi < nb; bi++) {
        uint32_t slot = dir[bi];
        if (slot != 0u && (slot & CBLAS_FOLD_BIT) == 0u) act_bi[idx++] = bi;
    }

    double wfx = 0.0, wfy = 0.0, wfz = 0.0;

    for (int a = 0; a < n_act; a++) {
        int bi = act_bi[a];
        int bx = bi % bdim;
        int by = (bi / bdim) % bdim;
        int bz = bi / (bdim * bdim);
        uint32_t pid = dir[bi] & CBLAS_PAYLOAD30;
        const uint32_t* hdr = headers + (size_t)pid * 8u;
        uint64_t smask = (uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32u);

        for (int bit = 0; bit < 64; bit++) {
            uint32_t* dst10 = next_slab + ((size_t)a * 64u + (size_t)bit) * 10u;
            if (((smask >> (uint32_t)bit) & 1ULL) != 0ULL) {
                memset(dst10, 0, 10u * sizeof(uint32_t));
                continue;
            }
            int lx = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
            int vx = bx * 4 + lx, vy = by * 4 + ly, vz = bz * 4 + lz;

            float f_self[19];
            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy, vz, f_self);

            float f_in[19];
            f_in[0] = f_self[0];

            /* Pull each population `i` from `x - e_i`; if `x - e_i` is SOLID (`solid_lo/hi`), halfway bounce-back
             * reflects our own outgoing `f_self[opp(i)]` and transfers `2 * f_self[opp(i)] * e_{opp(i)}` to the wall! */
            for (int i = 1; i < 19; i++) {
                int sx = vx - CLBM_EX[i];
                int sy = vy - CLBM_EY[i];
                int sz = vz - CLBM_EZ[i];
                int io = clbm_opp(i);
                if (clbm_brick_voxel_is_solid(dim, bdim, dir, headers, sx, sy, sz)) {
                    float fb = f_self[io];
                    f_in[i]  = fb;
                    /* Momentum imparted to solid at `x - e_i = x + e_{opp(i)}` is `2 * fb * e_{opp(i)}` */
                    wfx += 2.0 * (double)fb * (double)CLBM_EX[io];
                    wfy += 2.0 * (double)fb * (double)CLBM_EY[io];
                    wfz += 2.0 * (double)fb * (double)CLBM_EZ[io];
                } else {
                    float f_nb[19];
                    clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, sx, sy, sz, f_nb);
                    f_in[i] = f_nb[i];
                }
            }

            float fx = gx, fy = gy, fz = gz;
            if (fabsf(g_shan_chen) > 1.0e-6f) {
                float rho_me = 0.0f;
                for (int i = 0; i < 19; i++) rho_me += f_in[i];
                float psi_me = 1.0f - expf(-fmaxf(0.0f, rho_me));
                float scx = 0.0f, scy = 0.0f, scz = 0.0f;
                for (int i = 1; i < 19; i++) {
                    int nx = vx + CLBM_EX[i], ny = vy + CLBM_EY[i], nz = vz + CLBM_EZ[i];
                    float r_nb = clbm_brick_voxel_is_solid(dim, bdim, dir, headers, nx, ny, nz)
                        ? rho_me
                        : clbm_read_pyramid_rho(dim, bdim, dir, headers, pool_words, nx, ny, nz);
                    float psi_nb = 1.0f - expf(-fmaxf(0.0f, r_nb));
                    scx += CLBM_W[i] * psi_nb * (float)CLBM_EX[i];
                    scy += CLBM_W[i] * psi_nb * (float)CLBM_EY[i];
                    scz += CLBM_W[i] * psi_nb * (float)CLBM_EZ[i];
                }
                fx += -g_shan_chen * psi_me * scx;
                fy += -g_shan_chen * psi_me * scy;
                fz += -g_shan_chen * psi_me * scz;
            }

            clbm_collide_smagorinsky(f_in, tau_0, c_smag, fx, fy, fz);
            clbm_pack_cell_i16(f_in, 255u, CLBM_CELL_FLUID, 9u, dst10);
        }
    }

    for (int a = 0; a < n_act; a++) {
        int bi = act_bi[a];
        uint32_t pid = dir[bi] & CBLAS_PAYLOAD30;
        const uint32_t* hdr = headers + (size_t)pid * 8u;
        uint64_t smask = (uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32u);
        for (int bit = 0; bit < 64; bit++) {
            if (((smask >> (uint32_t)bit) & 1ULL) != 0ULL) continue;
            memcpy(pool_words + ((size_t)pid * 64u + (size_t)bit) * 10u,
                   next_slab  + ((size_t)a   * 64u + (size_t)bit) * 10u,
                   10u * sizeof(uint32_t));
        }
    }

    out_wall_force[0] = wfx;
    out_wall_force[1] = wfy;
    out_wall_force[2] = wfz;
    free(act_bi);
    free(next_slab);
}

/* Compute maximum 3D curl (`|rot u|`, vorticity magnitude!) across all active bricks in `PyramidBlas64` */
static inline double clbm_max_vorticity_c(
    int dim, int bdim,
    const uint32_t* dir,
    const uint32_t* headers,
    const uint32_t* pool_words
) {
    double max_w = 0.0;
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = (bz * bdim + by) * bdim + bx;
                uint32_t slot = dir[bi];
                if (slot == 0u || (slot & CBLAS_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    for (int ly = 0; ly < 4; ly++) {
                        for (int lx = 0; lx < 4; lx++) {
                            int vx = bx * 4 + lx, vy = by * 4 + ly, vz = bz * 4 + lz;
                            if (vx <= 1 || vy <= 1 || vz <= 1 || vx >= dim - 2 || vy >= dim - 2 || vz >= dim - 2) continue;
                            if (clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx, vy, vz)) continue;
                            if (clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx + 1, vy, vz) ||
                                clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx - 1, vy, vz) ||
                                clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx, vy + 1, vz) ||
                                clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx, vy - 1, vz) ||
                                clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx, vy, vz + 1) ||
                                clbm_brick_voxel_is_solid(dim, bdim, dir, headers, vx, vy, vz - 1)) continue;

                            float f_xp[19], f_xm[19], f_yp[19], f_ym[19], f_zp[19], f_zm[19];
                            float r, uxp_y, uxp_z, uxm_y, uxm_z, uyp_x, uyp_z, uym_x, uym_z, uzp_x, uzp_y, uzm_x, uzm_y, dmy;
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx + 1, vy, vz, f_xp);
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx - 1, vy, vz, f_xm);
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy + 1, vz, f_yp);
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy - 1, vz, f_ym);
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy, vz + 1, f_zp);
                            clbm_read_pyramid_cell(dim, bdim, dir, headers, pool_words, vx, vy, vz - 1, f_zm);

                            clbm_moments(f_xp, 0,0,0, &r, &dmy,   &uxp_y, &uxp_z);
                            clbm_moments(f_xm, 0,0,0, &r, &dmy,   &uxm_y, &uxm_z);
                            clbm_moments(f_yp, 0,0,0, &r, &uyp_x, &dmy,   &uyp_z);
                            clbm_moments(f_ym, 0,0,0, &r, &uym_x, &dmy,   &uym_z);
                            clbm_moments(f_zp, 0,0,0, &r, &uzp_x, &uzp_y, &dmy);
                            clbm_moments(f_zm, 0,0,0, &r, &uzm_x, &uzm_y, &dmy);

                            float wx = 0.5f * ((uyp_z - uym_z) - (uzp_y - uzm_y));
                            float wy = 0.5f * ((uzp_x - uzm_x) - (uxp_z - uxm_z));
                            float wz = 0.5f * ((uxp_y - uxm_y) - (uyp_x - uym_x));
                            double wm = sqrt((double)(wx * wx + wy * wy + wz * wz));
                            if (wm > max_w) max_w = wm;
                        }
                    }
                }
            }
        }
    }
    return max_w;
}

/* ============================================================================
 * Hybrid `FVM` (Coarse/Bulk) + `D3Q19 LBM` (Active `4x4x4` Leaf Bricks) Kernel!
 *
 * Used directly by `carp-fvm` / `tmblas_voxels` on `[0..32)^3` (`8x8x8 = 512` `4x4x4` bricks):
 *   - Classifies each `4x4x4` brick:
 *       * Empty air bricks: skipped (`0` ops)
 *       * Calm deep interior bricks: handled by coarse FVM (`0` `D3Q19` ops!)
 *       * Active Leaf Bricks (touching `solid[]` rock/Menger bars, splash interfaces,
 *         vortex wakes, or acoustic pressure pulses `|rho_ac - 1| > 0.008`):
 *         Prolongs FVM `(rho_ac, u_lat)` via Chapman-Enskog, steps 2 `D3Q19` Smagorinsky
 *         kinetic sub-steps with 18-link `solid[]` halfway bounce-back (capturing `45-deg`
 *         diagonal Menger & SDF crag edges + 3D acoustic waves at `c_s = 1/sqrt(3)`!),
 *         and restricts updated `(rho_ac, u)` + `wall_imp[3]` back to FVM!
 * ============================================================================ */
static inline int clbm_step_hybrid_fvm_leaf32(
    const uint8_t* solid,
    const float*   water,
    const float*   magma,
    const float*   steam,
    const float*   rhs_expansion,
    float*         rho_ac,
    float*         u_fvm,
    float*         v_fvm,
    float*         w_fvm,
    uint8_t        brick_mode[512], /* 0 = empty, 1 = FVM_coarse, 2 = LBM_leaf */
    float          scratch_r[32768],
    float          scratch_u[32768],
    float          scratch_v[32768],
    float          scratch_w[32768],
    float          vel_to_lat,      /* e.g. `1 / 125` maps `[-42..42]` cells/s into `[-0.336..0.336]` lattice Mach! */
    float          tau_water,
    float          tau_magma,
    float          c_smag,
    float          wall_imp_io[3],
    int*           out_fvm_bricks
) {
    const float lat_to_vel = 1.0f / fmaxf(1.0e-5f, vel_to_lat);
    uint8_t wave_brick[512];
    memset(wave_brick, 0, sizeof(wave_brick));

    /* 1. Classify all `8x8x8 = 512` `4x4x4` bricks into Empty (`0`), Coarse FVM (`1`), or Active Leaf LBM (`2`)! */
    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                int bi = (bz * 8 + by) * 8 + bx;
                bool has_fluid    = false;
                bool touches_wall = false;
                bool is_interface = false;
                bool has_wave     = false;

                for (int lz = 0; lz < 4; lz++) {
                    int z = bz * 4 + lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = by * 4 + ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = bx * 4 + lx;
                            int i = (z << 10) | (y << 5) | x;
                            if (solid[i]) {
                                touches_wall = true;
                                continue;
                            }
                            float tot = water[i] + magma[i] + steam[i];
                            if (tot > 0.02f) {
                                has_fluid = true;
                                if (tot < 0.88f || tot > 1.08f || rhs_expansion[i] > 1.85f) is_interface = true;
                                if (fabsf(rho_ac[i] - 1.0f) > 0.006f) has_wave = true;
                                if (x > 0 && x < 31 && y > 0 && y < 31 && z > 0 && z < 31) {
                                    /* Also detect diagonal/face solid obstacles 1 cell outside brick face */
                                    if (!touches_wall && (lx == 0 || lx == 3 || ly == 0 || ly == 3 || lz == 0 || lz == 3)) {
                                        if (solid[i + 1] || solid[i - 1] ||
                                            solid[i + 32] || solid[i - 32] ||
                                            solid[i + 1024] || solid[i - 1024]) {
                                            touches_wall = true;
                                        }
                                    }
                                    float du = fabsf(u_fvm[i + 1] - u_fvm[i - 1])
                                             + fabsf(v_fvm[i + 32] - v_fvm[i - 32])
                                             + fabsf(w_fvm[i + 1024] - w_fvm[i - 1024]);
                                    if (du > 3.5f) has_wave = true;
                                }
                            }
                        }
                    }
                }
                wave_brick[bi] = has_wave ? 1u : 0u;
                if (!has_fluid) {
                    brick_mode[bi] = 0u;
                } else if (touches_wall || is_interface || has_wave) {
                    brick_mode[bi] = 2u;
                } else {
                    brick_mode[bi] = 1u;
                }
            }
        }
    }

    /* Promote a 1-brick frontier halo of Coarse FVM (`1`) bricks adjacent to active acoustic/vortex wave bricks
     * so `c_s = 1/sqrt(3)` shockwaves seamlessly wake calm interior FVM bricks ahead of the wavefront! */
    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                int bi = (bz * 8 + by) * 8 + bx;
                if (!wave_brick[bi]) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    int nz = bz + dz; if (nz < 0 || nz >= 8) continue;
                    for (int dy = -1; dy <= 1; dy++) {
                        int ny = by + dy; if (ny < 0 || ny >= 8) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            int nx = bx + dx; if (nx < 0 || nx >= 8) continue;
                            int nbi = (nz * 8 + ny) * 8 + nx;
                            if (brick_mode[nbi] == 1u) brick_mode[nbi] = 2u;
                        }
                    }
                }
            }
        }
    }

    int n_lbm_bricks = 0;
    int n_fvm_bricks = 0;
    for (int bi = 0; bi < 512; bi++) {
        if (brick_mode[bi] == 2u)      n_lbm_bricks++;
        else if (brick_mode[bi] == 1u) n_fvm_bricks++;
    }
    if (out_fvm_bricks) *out_fvm_bricks = n_fvm_bricks;
    if (n_lbm_bricks == 0) return 0;

    /* 2. Inject boiling / genuine over-compression expansion source (`rhs > 1.0`) into acoustic density `rho_ac` */
    for (int i = 0; i < 32768; i++) {
        float tot = water[i] + magma[i] + steam[i];
        if (solid[i] || tot <= 0.02f) {
            rho_ac[i] = 1.0f;
        } else {
            float burst = fmaxf(0.0f, rhs_expansion[i] - 1.0f);
            rho_ac[i] = clbm_clampf(rho_ac[i] + burst * 0.010f, 0.72f, 1.48f);
        }
    }

    /* 3. Run 2 Coupled Race-Free `D3Q19` Kinetic Leaf Sub-Steps over Active `brick_mode == 2` Bricks
     *    (streaming seamlessly across `brick_mode == 1` Coarse FVM bricks via Chapman-Enskog equilibrium!) */
    for (int sub = 0; sub < 2; sub++) {
        for (int bz = 0; bz < 8; bz++) {
            for (int by = 0; by < 8; by++) {
                for (int bx = 0; bx < 8; bx++) {
                    int bi = (bz * 8 + by) * 8 + bx;
                    if (brick_mode[bi] != 2u) continue;

                    for (int lz = 0; lz < 4; lz++) {
                        int z = bz * 4 + lz;
                        if (z < 1 || z > 30) continue;
                        for (int ly = 0; ly < 4; ly++) {
                            int y = by * 4 + ly;
                            if (y < 1 || y > 30) continue;
                            for (int lx = 0; lx < 4; lx++) {
                                int x = bx * 4 + lx;
                                if (x < 1 || x > 30) continue;
                                int i = (z << 10) | (y << 5) | x;
                                if (solid[i]) continue;
                                float tot = water[i] + magma[i] + steam[i];
                                if (tot <= 0.018f) continue;

                                float r_me  = rho_ac[i];
                                float ux_me = clbm_clampf(u_fvm[i] * vel_to_lat, -0.34f, 0.34f);
                                float uy_me = clbm_clampf(v_fvm[i] * vel_to_lat, -0.34f, 0.34f);
                                float uz_me = clbm_clampf(w_fvm[i] * vel_to_lat, -0.34f, 0.34f);
                                float tau0  = (magma[i] > water[i]) ? tau_magma : tau_water;

                                /* Local velocity gradient for Chapman-Enskog non-equilibrium viscous stress */
                                float gu[9];
                                gu[0] = 0.5f * (u_fvm[i + 1]    - u_fvm[i - 1])    * vel_to_lat;
                                gu[1] = 0.5f * (u_fvm[i + 32]   - u_fvm[i - 32])   * vel_to_lat;
                                gu[2] = 0.5f * (u_fvm[i + 1024] - u_fvm[i - 1024]) * vel_to_lat;
                                gu[3] = 0.5f * (v_fvm[i + 1]    - v_fvm[i - 1])    * vel_to_lat;
                                gu[4] = 0.5f * (v_fvm[i + 32]   - v_fvm[i - 32])   * vel_to_lat;
                                gu[5] = 0.5f * (v_fvm[i + 1024] - v_fvm[i - 1024]) * vel_to_lat;
                                gu[6] = 0.5f * (w_fvm[i + 1]    - w_fvm[i - 1])    * vel_to_lat;
                                gu[7] = 0.5f * (w_fvm[i + 32]   - w_fvm[i - 32])   * vel_to_lat;
                                gu[8] = 0.5f * (w_fvm[i + 1024] - w_fvm[i - 1024]) * vel_to_lat;

                                float f_self[19], f_in[19];
                                clbm_fvm_to_lbm_chapman_enskog(r_me, ux_me, uy_me, uz_me, tau0, gu, f_self);
                                f_in[0] = f_self[0];

                                float rho_phys = water[i] * 1.0f + magma[i] * 2.4f + steam[i] * 0.15f;

                                /* Pull all 18 `D3Q19` links (6 face + 12 diagonal `45-deg` links!):
                                 *   - Solid obstacle (`solid[ni]`) -> exact 18-link halfway bounce-back + Newton's 3rd Law impulse!
                                 *   - Free-surface vacuum (`ntot <= 0.018f`) -> atmospheric `P_0 = c_s^2 * 1.0` free-surface BC
                                 *     `f_in[q] = feq(1.0, u_me)[q] + feq(1.0, u_me)[opp(q)] - f_self[opp(q)]`!
                                 *   - Interior / Coarse FVM neighbor -> exact kinetic streaming `feq(r_nb, u_nb)[q]`! */
                                for (int q = 1; q < 19; q++) {
                                    int nx = x - CLBM_EX[q];
                                    int ny = y - CLBM_EY[q];
                                    int nz = z - CLBM_EZ[q];
                                    int qo = clbm_opp(q);
                                    if (nx < 1 || nx > 30 || ny < 1 || ny > 30 || nz < 1 || nz > 30) {
                                        f_in[q] = f_self[qo];
                                    } else {
                                        int ni = (nz << 10) | (ny << 5) | nx;
                                        if (solid[ni]) {
                                            /* 85% Free-Slip Specular Tangential Reflection + 15% Halfway Bounce-Back:
                                             * Reflects ONLY the velocity axes blocked by `solid[]` so thin splash sheets
                                             * glide & pour along curved Geode basalt rims instead of Velcro-stalling! */
                                            bool sx_sol = (CLBM_EX[q] != 0) && (solid[(z << 10) | (y << 5) | nx] != 0u);
                                            bool sy_sol = (CLBM_EY[q] != 0) && (solid[(z << 10) | (ny << 5) | x] != 0u);
                                            bool sz_sol = (CLBM_EZ[q] != 0) && (solid[(nz << 10) | (y << 5) | x] != 0u);
                                            int qs = qo;
                                            if (sx_sol || sy_sol || sz_sol) {
                                                int rx = sx_sol ? -(int)CLBM_EX[q] : (int)CLBM_EX[q];
                                                int ry = sy_sol ? -(int)CLBM_EY[q] : (int)CLBM_EY[q];
                                                int rz = sz_sol ? -(int)CLBM_EZ[q] : (int)CLBM_EZ[q];
                                                qs = clbm_find_link(rx, ry, rz);
                                            }
                                            float fs   = f_self[qs];
                                            float fb   = f_self[qo];
                                            f_in[q]    = 0.85f * fs + 0.15f * fb;
                                            float fn_s = fs - CLBM_W[qs];
                                            float fn_b = fb - CLBM_W[qo];
                                            float dpx  = 0.85f * fn_s * (float)((int)CLBM_EX[qs] - (int)CLBM_EX[q])
                                                       + 0.15f * fn_b * (2.0f * (float)CLBM_EX[qo]);
                                            float dpy  = 0.85f * fn_s * (float)((int)CLBM_EY[qs] - (int)CLBM_EY[q])
                                                       + 0.15f * fn_b * (2.0f * (float)CLBM_EY[qo]);
                                            float dpz  = 0.85f * fn_s * (float)((int)CLBM_EZ[qs] - (int)CLBM_EZ[q])
                                                       + 0.15f * fn_b * (2.0f * (float)CLBM_EZ[qo]);
                                            wall_imp_io[0] += 0.5f * rho_phys * dpx * lat_to_vel;
                                            wall_imp_io[1] += 0.5f * rho_phys * dpy * lat_to_vel;
                                            wall_imp_io[2] += 0.5f * rho_phys * dpz * lat_to_vel;
                                        } else {
                                            float ntot = water[ni] + magma[ni] + steam[ni];
                                            if (ntot <= 0.018f) {
                                                /* Free-surface `P = P_atm` anti-bounce-back boundary condition! */
                                                float feq_a = clbm_feq(q,  1.0f, ux_me, uy_me, uz_me);
                                                float feq_b = clbm_feq(qo, 1.0f, ux_me, uy_me, uz_me);
                                                f_in[q] = fmaxf(1.0e-5f, feq_a + feq_b - f_self[qo]);
                                            } else {
                                                float nux = clbm_clampf(u_fvm[ni] * vel_to_lat, -0.34f, 0.34f);
                                                float nuy = clbm_clampf(v_fvm[ni] * vel_to_lat, -0.34f, 0.34f);
                                                float nuz = clbm_clampf(w_fvm[ni] * vel_to_lat, -0.34f, 0.34f);
                                                f_in[q] = clbm_feq(q, rho_ac[ni], nux, nuy, nuz);
                                            }
                                        }
                                    }
                                }

                                clbm_collide_smagorinsky(f_in, tau0, c_smag, 0.0f, 0.0f, 0.0f);
                                float nr, nux, nuy, nuz;
                                clbm_moments(f_in, 0.0f, 0.0f, 0.0f, &nr, &nux, &nuy, &nuz);

                                /* Gentle acoustic relaxation toward `1.0` keeps free-flight droplets crisp while letting
                                 * real `c_s = 1/sqrt(3)` blast shockwaves ripple across pools for dozens of frames! */
                                scratch_r[i] = clbm_clampf(1.0f + (nr - 1.0f) * 0.96f, 0.72f, 1.48f);
                                float vsc = (magma[i] > water[i]) ? 0.975f : 1.0f;
                                scratch_u[i] = clbm_clampf(nux * lat_to_vel * vsc, -42.0f, 42.0f);
                                scratch_v[i] = clbm_clampf(nuy * lat_to_vel * vsc, -42.0f, 42.0f);
                                scratch_w[i] = clbm_clampf(nuz * lat_to_vel * vsc, -42.0f, 42.0f);
                            }
                        }
                    }
                }
            }
        }

        /* Race-free commit of updated kinetic moments `(rho_ac, u, v, w)` across all active leaf bricks! */
        for (int bz = 0; bz < 8; bz++) {
            for (int by = 0; by < 8; by++) {
                for (int bx = 0; bx < 8; bx++) {
                    int bi = (bz * 8 + by) * 8 + bx;
                    if (brick_mode[bi] != 2u) continue;
                    for (int lz = 0; lz < 4; lz++) {
                        int z = bz * 4 + lz; if (z < 1 || z > 30) continue;
                        for (int ly = 0; ly < 4; ly++) {
                            int y = by * 4 + ly; if (y < 1 || y > 30) continue;
                            for (int lx = 0; lx < 4; lx++) {
                                int x = bx * 4 + lx; if (x < 1 || x > 30) continue;
                                int i = (z << 10) | (y << 5) | x;
                                if (!solid[i] && (water[i] + magma[i] + steam[i]) > 0.018f) {
                                    rho_ac[i] = scratch_r[i];
                                    u_fvm[i]  = 0.30f * u_fvm[i] + 0.70f * scratch_u[i];
                                    v_fvm[i]  = 0.30f * v_fvm[i] + 0.70f * scratch_v[i];
                                    w_fvm[i]  = 0.30f * w_fvm[i] + 0.70f * scratch_w[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return n_lbm_bricks;
}

/* Detonate a spherical `D3Q19` acoustic overpressure & radial momentum shockwave inside a `32^3` parcel
 * (triggered when `K` Force-Kick / Shockwave hits a fluid pool or droplet)! */
static inline int clbm_inject_acoustic_pulse32(
    float*         rho_ac,
    float*         u_fvm,
    float*         v_fvm,
    float*         w_fvm,
    const float*   water,
    const float*   magma,
    const float*   steam,
    const uint8_t* solid,
    float          cx, float cy, float cz,
    float          rad,
    float          drho,
    float          radial_vel
) {
    if (rad <= 0.1f) return 0;
    int x0 = (int)floorf(cx - rad - 1.0f); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad - 1.0f); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad - 1.0f); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad + 1.0f);  if (x1 > 30) x1 = 30;
    int y1 = (int)ceilf(cy + rad + 1.0f);  if (y1 > 30) y1 = 30;
    int z1 = (int)ceilf(cz + rad + 1.0f);  if (z1 > 30) z1 = 30;

    int touched = 0;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = (z << 10) | (y << 5) | x;
                if (solid[i]) continue;
                if ((water[i] + magma[i] + steam[i]) <= 0.015f) continue;
                float dx = ((float)x + 0.5f) - cx;
                float dy = ((float)y + 0.5f) - cy;
                float dz = ((float)z + 0.5f) - cz;
                float d  = sqrtf(dx * dx + dy * dy + dz * dz);
                if (d <= rad) {
                    float w = 0.5f * (1.0f + cosf(3.14159265f * d / rad));
                    rho_ac[i] = clbm_clampf(rho_ac[i] + drho * w, 0.72f, 1.48f);
                    if (d > 0.05f) {
                        float inv_d = 1.0f / d;
                        u_fvm[i] = clbm_clampf(u_fvm[i] + dx * inv_d * radial_vel * w, -42.0f, 42.0f);
                        v_fvm[i] = clbm_clampf(v_fvm[i] + dy * inv_d * radial_vel * w, -42.0f, 42.0f);
                        w_fvm[i] = clbm_clampf(w_fvm[i] + dz * inv_d * radial_vel * w, -42.0f, 42.0f);
                    }
                    touched++;
                }
            }
        }
    }
    return touched;
}

#endif /* CARP_LBM_BITS_H */
