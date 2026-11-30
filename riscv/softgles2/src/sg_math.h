/*
 * sg_math.h — shared RVV math kernels for softgles2.
 *
 * This file centralizes the vector math kernels used by the A2/A3 executors and
 * standalone RVV validation so we can tune SIMD register-group usage without
 * duplicating arithmetic across files.
 */
#ifndef SOFTGLES2_SG_MATH_H
#define SOFTGLES2_SG_MATH_H

#include "sg_core.h"

#if defined(__GNUC__) || defined(__clang__)
#  define SGL_RVV_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#  define SGL_RVV_ALWAYS_INLINE static inline
#endif

/* Scalar fallback kernels used by scalar/host paths and by scalar sections in
 * the GLSL interpreter. These use explicit FMA chains to preserve deterministic
 * ordering parity with the vectorized equivalents where required by tests.
 */
static inline float sgl_math_sqrt_f(float x)
{
    return __builtin_sqrtf(x);
}

static inline float sgl_math_abs_f(float x)
{
    return __builtin_fabsf(x);
}

static inline float sgl_math_floor_f(float x)
{
#if defined(__riscv_zfa)
    float r;
    __asm__("fround.s %0, %1, rdn" : "=f"(r) : "f"(x));
    return r;
#else
    int i = (int)x;
    return (x < 0.f && (float)i != x) ? (float)(i - 1) : (float)i;
#endif
}

static inline float sgl_math_ceil_f(float x)
{
#if defined(__riscv_zfa)
    float r;
    __asm__("fround.s %0, %1, rup" : "=f"(r) : "f"(x));
    return r;
#else
    return -sgl_math_floor_f(-x);
#endif
}

static inline float sgl_math_log2_f(float x)
{
    union { float f; unsigned u; } v;
    v.f = x;
    float e = (float)((int)((v.u >> 23) & 0xFF) - 127);
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    /* log2(m) = 2/ln(2) * atanh((m-1)/(m+1)); |t| <= 1/3.
     * The old polynomial approximated ln(m), causing jumps at powers of two. */
    float t = (m - 1.f) / (m + 1.f), t2 = t * t;
    float p = 1.f + t2 * (1.f/3.f + t2 * (1.f/5.f + t2 * (1.f/7.f + t2/9.f)));
    return e + (t * p) * 2.8853900817779268f;
}

static inline float sgl_math_exp2_f(float x)
{
	/* Shader colours below the normal float range round to zero in RGBA8.
	 * Prevent exponent-bit wraparound from producing huge positive values. */
	if (x < -126.f) return 0.f;
    float xi = sgl_math_floor_f(x);
    float xf = x - xi;
    float p = 1.0f + xf * (0.6931472f + xf * (0.2402265f + xf * (0.0555041f + xf * (0.0096181291f + xf * (0.0013333558f + xf * 0.0001540353f)))));
    union { float f; unsigned u; } v;
    v.f = p;
    v.u += ((unsigned)(int)xi << 23);
    return v.f;
}

static inline float sgl_math_pow_f(float x, float y)
{
    if (x <= 0.f) return (y == 0.f) ? 1.f : 0.f;
    return sgl_math_exp2_f(y * sgl_math_log2_f(x));
}

static inline float sgl_math_dot_f(const float *a, const float *b, int n)
{
    if (n <= 0) return 0.0f;
    float s = a[0] * b[0];
    for (int i = 1; i < n; ++i) s = __builtin_fmaf(a[i], b[i], s);
    return s;
}

static inline void sgl_math_matvec_f(const float *m, const float *v, float *restrict out, int n)
{
    for (int i = 0; i < n; ++i) {
        float r = m[0 * n + i] * v[0];
        for (int j = 1; j < n; ++j) r = __builtin_fmaf(m[j * n + i], v[j], r);
        out[i] = r;
    }
}

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#include <riscv_vector.h>
/* ---- sg_mask (folded) ---- */
#include <riscv_vector.h>

/* Compile-time A/B switch: keep runtime mode tests out of hot mask checks.
 * Only boolean observations use these helpers. Population counts, packed
 * lengths, all-lanes checks and statistics must continue to use vcpop.
 * vfirst is opt-in: full-engine QEMU A/B/B/A results were not repeatable. */
#ifndef SGL_RVV_MASK_FIRST
#define SGL_RVV_MASK_FIRST 0
#endif

#if SGL_RVV_MASK_FIRST
static inline __attribute__((always_inline)) int sgl_rvv_any_b16(vbool16_t mask,size_t vl)
{
    /* Lane zero is a successful result; an empty mask (also vl=0) returns -1. */
    return __riscv_vfirst_m_b16(mask,vl)>=0;
}

static inline __attribute__((always_inline)) int sgl_rvv_any_b32(vbool32_t mask,size_t vl)
{
    return __riscv_vfirst_m_b32(mask,vl)>=0;
}
#else
/* Preserve the original expression, type and call graph in the reference build.
 * Even always-inlined wrappers can perturb GCC's function layout. Observe
 * zero/nonzero; do not require the nonzero result to be 1. */
#define sgl_rvv_any_b16 __riscv_vcpop_m_b16
#define sgl_rvv_any_b32 __riscv_vcpop_m_b32
#endif


/* Compile-time VLMAX when built with -mrvv-vector-bits=zvl, avoiding a dynamic
 * vsetvli in hot entry guards (e.g., iak_sample2d_rows*). */
#ifdef __riscv_v_fixed_vlen
#define SGL_RVV_VLMAX_E32M1 ((size_t)(__riscv_v_fixed_vlen / 32))
#define SGL_RVV_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#else
#define SGL_RVV_VLMAX_E32M1 __riscv_vsetvlmax_e32m1()
#define SGL_RVV_VLMAX_E32M2 __riscv_vsetvlmax_e32m2()
#endif

/* Prevent GCC SLP auto-vectorization from inserting tiny vl=2/vl=4 e32mf2
 * vsetivli churn inside explicit e32m2 RVV kernels. */
#if defined(__GNUC__) && !defined(__clang__)
#define SGL_RVV_NO_SLP __attribute__((optimize("no-tree-slp-vectorize")))
#else
#define SGL_RVV_NO_SLP
#endif

/* The SoA stride is a compile-time storage capacity. One m2 shader
 * invocation is limited to the lanes supported by the current hart. */
static inline int sgl_rvv_batch_lanes_m2(void)
{
    size_t lanes = SGL_RVV_VLMAX_E32M2;
    return (int)(lanes < SGL_SIMT_LANES ? lanes : SGL_SIMT_LANES);
}

/* Vector floor/ceil to int32 WITHOUT a rounding-mode switch.
 *
 * __riscv_vfcvt_x_f_v_i32m2_rm(x, __RISCV_FRM_RDN) compiles to
 * `fsrmi RDN; vfcvt.x.f.v; fsrm old`, and under QEMU TCG every CSR write ends
 * the translation block (plus a csrrw helper call each). These use the
 * static-rounding vfcvt.rtz.x.f.v, then step down by one where truncation went
 * UP (x < trunc(x): negative non-integers), with a saturating subtract so
 * INT_MIN stays INT_MIN exactly as RDN gives. Bit-exact with the _rm form for
 * every input, NaN and +-inf included (test/floor_bench.c), and measured 19%
 * faster per floor+fraction under TCG at VLEN 128 despite two more FP helpers.
 *
 * Statement-expression macros, not functions, so sg_sample_m1.h's m2->m1
 * renames apply to the intrinsics inside. SGL_FLOOR_NO_CSR=0 restores the
 * _rm form (for A/B builds). */
#ifndef SGL_FLOOR_NO_CSR
#define SGL_FLOOR_NO_CSR 1
#endif
#if SGL_FLOOR_NO_CSR
/* Use unmasked vssub/vsadd + vmerge instead of _mu so vtype stays ta,ma
 * (eliminates two vsetvli ta,mu <-> ta,ma switches per floor/ceil). */
#define sgl_vfloor_i32m1(x, vl) __extension__({                                  \
        vfloat32m1_t sgl_fl_x_ = (x); size_t sgl_fl_vl_ = (vl);                    \
        vint32m1_t sgl_fl_t_ = __riscv_vfcvt_rtz_x_f_v_i32m1(sgl_fl_x_, sgl_fl_vl_); \
        __riscv_vmerge_vvm_i32m1(                                                  \
            sgl_fl_t_, __riscv_vssub_vx_i32m1(sgl_fl_t_, 1, sgl_fl_vl_),           \
            __riscv_vmflt_vv_f32m1_b32(sgl_fl_x_,                                  \
                __riscv_vfcvt_f_x_v_f32m1(sgl_fl_t_, sgl_fl_vl_), sgl_fl_vl_),     \
            sgl_fl_vl_); })
#define sgl_vfloor_i32m2(x, vl) __extension__({                                  \
        vfloat32m2_t sgl_fl_x_ = (x); size_t sgl_fl_vl_ = (vl);                    \
        vint32m2_t sgl_fl_t_ = __riscv_vfcvt_rtz_x_f_v_i32m2(sgl_fl_x_, sgl_fl_vl_); \
        __riscv_vmerge_vvm_i32m2(                                                  \
            sgl_fl_t_, __riscv_vssub_vx_i32m2(sgl_fl_t_, 1, sgl_fl_vl_),           \
            __riscv_vmflt_vv_f32m2_b16(sgl_fl_x_,                                  \
                __riscv_vfcvt_f_x_v_f32m2(sgl_fl_t_, sgl_fl_vl_), sgl_fl_vl_),     \
            sgl_fl_vl_); })
#define sgl_vceil_i32m2(x, vl) __extension__({                                   \
        vfloat32m2_t sgl_fl_x_ = (x); size_t sgl_fl_vl_ = (vl);                    \
        vint32m2_t sgl_fl_t_ = __riscv_vfcvt_rtz_x_f_v_i32m2(sgl_fl_x_, sgl_fl_vl_); \
        __riscv_vmerge_vvm_i32m2(                                                  \
            sgl_fl_t_, __riscv_vsadd_vx_i32m2(sgl_fl_t_, 1, sgl_fl_vl_),           \
            __riscv_vmflt_vv_f32m2_b16(                                            \
                __riscv_vfcvt_f_x_v_f32m2(sgl_fl_t_, sgl_fl_vl_), sgl_fl_x_, sgl_fl_vl_), \
            sgl_fl_vl_); })
#else
#define sgl_vfloor_i32m1(x, vl) __riscv_vfcvt_x_f_v_i32m1_rm((x), __RISCV_FRM_RDN, (vl))
#define sgl_vfloor_i32m2(x, vl) __riscv_vfcvt_x_f_v_i32m2_rm((x), __RISCV_FRM_RDN, (vl))
#define sgl_vceil_i32m2(x, vl)  __riscv_vfcvt_x_f_v_i32m2_rm((x), __RISCV_FRM_RUP, (vl))
#endif

/* Kept for compatibility with existing docs/tests. */
#define SGL_RVV_PI_2         1.5707963267948966f
#define SGL_RVV_TWO_OVER_PI  0.63661977236758134f
#define SGL_RVV_S1          (-0.16666667f)
#define SGL_RVV_S2           0.0083333310f
#define SGL_RVV_S3          (-0.00019840874f)
#define SGL_RVV_C1          (-0.5f)
#define SGL_RVV_C2          0.041666418f
#define SGL_RVV_C3          (-0.0013888397f)

/* ---------------- m1 kernels ---------------- */

/* rsqrt: vfrsqrt7 seed + one Newton-Raphson refinement.
 * y' = y * (1.5 - 0.5*x*y*y)
 */
static inline vfloat32m1_t sgl_rvv_rsqrt_fast_m1(vfloat32m1_t x, size_t vl)
{
    vfloat32m1_t y = __riscv_vfrsqrt7_v_f32m1(x, vl);
    vfloat32m1_t hx = __riscv_vfmul_vf_f32m1(x, 0.5f, vl);
    vfloat32m1_t t = __riscv_vfmul_vv_f32m1(y, y, vl);
    vfloat32m1_t e = __riscv_vfrsub_vf_f32m1(__riscv_vfmul_vv_f32m1(hx, t, vl), 1.5f, vl);
    return __riscv_vfmul_vv_f32m1(y, e, vl);
}

/* one more NR step: ~14-bit -> near FP32 at short cost */
static inline vfloat32m1_t sgl_rvv_rsqrt_accurate_m1(vfloat32m1_t x, size_t vl)
{
    vfloat32m1_t y = __riscv_vfrsqrt7_v_f32m1(x, vl);
    vfloat32m1_t hx = __riscv_vfmul_vf_f32m1(x, 0.5f, vl);
    vfloat32m1_t t = __riscv_vfmul_vv_f32m1(y, y, vl);
    vfloat32m1_t e = __riscv_vfrsub_vf_f32m1(__riscv_vfmul_vv_f32m1(hx, t, vl), 1.5f, vl);
    y = __riscv_vfmul_vv_f32m1(y, e, vl);
    t = __riscv_vfmul_vv_f32m1(y, y, vl);
    e = __riscv_vfrsub_vf_f32m1(__riscv_vfmul_vv_f32m1(hx, t, vl), 1.5f, vl);
    return __riscv_vfmul_vv_f32m1(y, e, vl);
}

/* dot4: acc = a0*b0 + a1*b1 + a2*b2 + a3*b3 */
static inline vfloat32m1_t sgl_rvv_dot4_v1_m1(vfloat32m1_t a0, vfloat32m1_t a1,
                                           vfloat32m1_t a2, vfloat32m1_t a3,
                                           vfloat32m1_t b0, vfloat32m1_t b1,
                                           vfloat32m1_t b2, vfloat32m1_t b3,
                                           size_t vl)
{
    vfloat32m1_t acc = __riscv_vfmul_vv_f32m1(a0, b0, vl);
    acc = __riscv_vfmacc_vv_f32m1(acc, a1, b1, vl);
    acc = __riscv_vfmacc_vv_f32m1(acc, a2, b2, vl);
    acc = __riscv_vfmacc_vv_f32m1(acc, a3, b3, vl);
    return acc;
}

static inline vfloat32m1_t sgl_rvv_dot_rows_v1(const float a[][SGL_SIMT_LANES],
                                               const float b[][SGL_SIMT_LANES],
                                               int n, size_t vl)
{
    if (n <= 0) return __riscv_vfmv_v_f_f32m1(0.f, vl);
    vfloat32m1_t acc = __riscv_vfmul_vv_f32m1(__riscv_vle32_v_f32m1(a[0], vl),
                                              __riscv_vle32_v_f32m1(b[0], vl), vl);
    if (n > 1) acc = __riscv_vfmacc_vv_f32m1(acc, __riscv_vle32_v_f32m1(a[1], vl), __riscv_vle32_v_f32m1(b[1], vl), vl);
    if (n > 2) acc = __riscv_vfmacc_vv_f32m1(acc, __riscv_vle32_v_f32m1(a[2], vl), __riscv_vle32_v_f32m1(b[2], vl), vl);
    if (n > 3) acc = __riscv_vfmacc_vv_f32m1(acc, __riscv_vle32_v_f32m1(a[3], vl), __riscv_vle32_v_f32m1(b[3], vl), vl);
    return acc;
}

/* dot(accumulated sum) over vector arrays:
 *   acc = Σ a[i] * b[i], with n <= 4.
 * Keeps the same op count order as the shader kernels for deterministic results.
 */
static inline vfloat32m1_t sgl_rvv_dot_rows_v1_clipped(const float a[][SGL_SIMT_LANES],
                                                       const float b[][SGL_SIMT_LANES],
                                                       int n, size_t vl, int nmax)
{
    if (n > nmax) n = nmax;
    return sgl_rvv_dot_rows_v1(a, b, n, vl);
}

static inline vfloat32m1_t sgl_rvv_dot4_m1(const float *a0, const float *a1,
                                           const float *a2, const float *a3,
                                           const float *b0, const float *b1,
                                           const float *b2, const float *b3,
                                           size_t vl)
{
    return sgl_rvv_dot4_v1_m1(__riscv_vle32_v_f32m1(a0, vl), __riscv_vle32_v_f32m1(a1, vl),
                             __riscv_vle32_v_f32m1(a2, vl), __riscv_vle32_v_f32m1(a3, vl),
                             __riscv_vle32_v_f32m1(b0, vl), __riscv_vle32_v_f32m1(b1, vl),
                             __riscv_vle32_v_f32m1(b2, vl), __riscv_vle32_v_f32m1(b3, vl),
                             vl);
}

/* col-major M[16], out_i = sum_j M[j*4+i] * v_j, same j-order as simt path */
static inline void sgl_rvv_mat4xvec4_m1(vfloat32m1_t *out0, vfloat32m1_t *out1,
                                        vfloat32m1_t *out2, vfloat32m1_t *out3,
                                        const float M[16],
                                        vfloat32m1_t x, vfloat32m1_t y,
                                        vfloat32m1_t z, vfloat32m1_t w, size_t vl)
{
    vfloat32m1_t r0 = __riscv_vfmul_vf_f32m1(x, M[0], vl);
    r0 = __riscv_vfmacc_vf_f32m1(r0, M[4], y, vl);
    r0 = __riscv_vfmacc_vf_f32m1(r0, M[8], z, vl);
    r0 = __riscv_vfmacc_vf_f32m1(r0, M[12], w, vl);
    vfloat32m1_t r1 = __riscv_vfmul_vf_f32m1(x, M[1], vl);
    r1 = __riscv_vfmacc_vf_f32m1(r1, M[5], y, vl);
    r1 = __riscv_vfmacc_vf_f32m1(r1, M[9], z, vl);
    r1 = __riscv_vfmacc_vf_f32m1(r1, M[13], w, vl);
    vfloat32m1_t r2 = __riscv_vfmul_vf_f32m1(x, M[2], vl);
    r2 = __riscv_vfmacc_vf_f32m1(r2, M[6], y, vl);
    r2 = __riscv_vfmacc_vf_f32m1(r2, M[10], z, vl);
    r2 = __riscv_vfmacc_vf_f32m1(r2, M[14], w, vl);
    vfloat32m1_t r3 = __riscv_vfmul_vf_f32m1(x, M[3], vl);
    r3 = __riscv_vfmacc_vf_f32m1(r3, M[7], y, vl);
    r3 = __riscv_vfmacc_vf_f32m1(r3, M[11], z, vl);
    r3 = __riscv_vfmacc_vf_f32m1(r3, M[15], w, vl);
    *out0 = r0; *out1 = r1; *out2 = r2; *out3 = r3;
}

/* mat3xvec3, same order as IR path: col-major M[9], rows are
 * (0,3,6), (1,4,7), (2,5,8).
 */
static inline void sgl_rvv_mat3xvec3_m1(vfloat32m1_t *out0, vfloat32m1_t *out1,
                                       vfloat32m1_t *out2, const float M[9],
                                       vfloat32m1_t x, vfloat32m1_t y,
                                       vfloat32m1_t z, size_t vl)
{
    vfloat32m1_t r0 = __riscv_vfmul_vf_f32m1(x, M[0], vl);
    r0 = __riscv_vfmacc_vf_f32m1(r0, M[3], y, vl);
    r0 = __riscv_vfmacc_vf_f32m1(r0, M[6], z, vl);
    vfloat32m1_t r1 = __riscv_vfmul_vf_f32m1(x, M[1], vl);
    r1 = __riscv_vfmacc_vf_f32m1(r1, M[4], y, vl);
    r1 = __riscv_vfmacc_vf_f32m1(r1, M[7], z, vl);
    vfloat32m1_t r2 = __riscv_vfmul_vf_f32m1(x, M[2], vl);
    r2 = __riscv_vfmacc_vf_f32m1(r2, M[5], y, vl);
    r2 = __riscv_vfmacc_vf_f32m1(r2, M[8], z, vl);
    *out0 = r0; *out1 = r1; *out2 = r2;
}

/* sin/cos in radians, branchless quadrant select, f32m1 precision (minimax). */
static inline void sgl_rvv_sincos_f_m1(vfloat32m1_t *sin_out, vfloat32m1_t *cos_out,
                                       vfloat32m1_t a, size_t vl)
{
    vint32m1_t   ki = __riscv_vfcvt_x_f_v_i32m1(__riscv_vfmul_vf_f32m1(a, SGL_RVV_TWO_OVER_PI, vl), vl);
    vfloat32m1_t kf = __riscv_vfcvt_f_x_v_f32m1(ki, vl);
    vfloat32m1_t r  = __riscv_vfnmsac_vf_f32m1(a, SGL_RVV_PI_2, kf, vl);
    vfloat32m1_t r2 = __riscv_vfmul_vv_f32m1(r, r, vl);

    vfloat32m1_t acc = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(r2, SGL_RVV_C3, vl), SGL_RVV_C2, vl);
    acc = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(r2, acc, vl), SGL_RVV_C1, vl);
    vfloat32m1_t cosv = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(r2, acc, vl), 1.0f, vl);

    vfloat32m1_t sa = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(r2, SGL_RVV_S3, vl), SGL_RVV_S2, vl);
    sa = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(r2, sa, vl), SGL_RVV_S1, vl);
    vfloat32m1_t rr2 = __riscv_vfmul_vv_f32m1(r, r2, vl);
    vfloat32m1_t sinv = __riscv_vfmacc_vv_f32m1(r, rr2, sa, vl);

    vint32m1_t kq = __riscv_vand_vx_i32m1(ki, 3, vl);
    vint32m1_t b0 = __riscv_vand_vx_i32m1(kq, 1, vl);
    vint32m1_t b2 = __riscv_vand_vx_i32m1(kq, 2, vl);
    vbool32_t swap   = __riscv_vmsne_vx_i32m1_b32(b0, 0, vl);
    vbool32_t sinneg = __riscv_vmsne_vx_i32m1_b32(b2, 0, vl);
    vbool32_t cosneg = __riscv_vmsne_vx_i32m1_b32(
        __riscv_vxor_vv_i32m1(__riscv_vsll_vx_i32m1(b0, 1, vl), b2, vl), 0, vl);

    vfloat32m1_t s_sel = __riscv_vmerge_vvm_f32m1(sinv, cosv, swap, vl);
    vfloat32m1_t c_sel = __riscv_vmerge_vvm_f32m1(cosv, sinv, swap, vl);
    *sin_out = __riscv_vmerge_vvm_f32m1(s_sel, __riscv_vfneg_v_f32m1(s_sel, vl), sinneg, vl);
    *cos_out = __riscv_vmerge_vvm_f32m1(c_sel, __riscv_vfneg_v_f32m1(c_sel, vl), cosneg, vl);
}

/* ---------------- m2 kernels (used by the RVV SIMT fragment/vertex executors) ---------------- */

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_rsqrt_fast_m2(vfloat32m2_t x, size_t vl)
{
    vfloat32m2_t y = __riscv_vfrsqrt7_v_f32m2(x, vl);
    vfloat32m2_t hx = __riscv_vfmul_vf_f32m2(x, 0.5f, vl);
    vfloat32m2_t t = __riscv_vfmul_vv_f32m2(y, y, vl);
    vfloat32m2_t e = __riscv_vfrsub_vf_f32m2(__riscv_vfmul_vv_f32m2(hx, t, vl), 1.5f, vl);
    return __riscv_vfmul_vv_f32m2(y, e, vl);
}

/* Vectorised log2/exp2/pow — lane-parallel replicas of the scalar
 * sgl_math_log2_f / sgl_math_exp2_f / sgl_math_pow_f (same constants, same
 * operation order). Used by the SIMT fragment executor for BI_POW so specular
 * pow() no longer falls back to the per-lane scalar path. Bit-exact up to
 * fma-contraction (well within the simt_validate 1e-4 tolerance). */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_log2_m2(vfloat32m2_t x, size_t vl)
{
    vuint32m2_t u = __riscv_vreinterpret_v_f32m2_u32m2(x);
    /* e = (float)(((u >> 23) & 0xFF) - 127) */
    vint32m2_t ei = __riscv_vreinterpret_v_u32m2_i32m2(
                        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 23, vl), 0xFFu, vl));
    vfloat32m2_t e = __riscv_vfcvt_f_x_v_f32m2(__riscv_vsub_vx_i32m2(ei, 127, vl), vl);
    /* m = bits with exponent forced to 127 -> mantissa in [1,2) */
    vfloat32m2_t m = __riscv_vreinterpret_v_u32m2_f32m2(
                        __riscv_vor_vx_u32m2(__riscv_vand_vx_u32m2(u, 0x007FFFFFu, vl), 0x3F800000u, vl));
    vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(__riscv_vfsub_vf_f32m2(m, 1.0f, vl),
                                            __riscv_vfadd_vf_f32m2(m, 1.0f, vl), vl);
    vfloat32m2_t t2 = __riscv_vfmul_vv_f32m2(t, t, vl);
    vfloat32m2_t s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(t2, 0.11111111f, vl), 0.14285715f, vl);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, vl), 0.2f, vl);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, vl), 0.33333334f, vl);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, vl), 1.0f, vl);
    vfloat32m2_t ts = __riscv_vfmul_vv_f32m2(t, s, vl);
    return __riscv_vfadd_vv_f32m2(e, __riscv_vfmul_vf_f32m2(ts, 2.8853900817779268f, vl), vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_exp2_m2(vfloat32m2_t x, size_t vl)
{
    vbool16_t underflow = __riscv_vmflt_vf_f32m2_b16(x, -126.f, vl);
    x = __riscv_vfmax_vf_f32m2(x, -126.f, vl);
    /* xi = floor(x); xf = x - xi */
    vint32m2_t xii = sgl_vfloor_i32m2(x, vl);
    vfloat32m2_t xf = __riscv_vfsub_vv_f32m2(x, __riscv_vfcvt_f_x_v_f32m2(xii, vl), vl);
    /* Sixth-order exp2 polynomial: keep exponent-boundary error below an RGBA8 step. */
    vfloat32m2_t p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(xf, 0.0001540353f, vl), 0.0013333558f, vl);
    p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, xf, vl), 0.0096181291f, vl);
    p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, xf, vl), 0.0555041f, vl);
    p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, xf, vl), 0.2402265f, vl);
    p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, xf, vl), 0.6931472f, vl);
    p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, xf, vl), 1.0f, vl);
    /* p.u += xi << 23  (scale by 2^xi) */
    vint32m2_t pii = __riscv_vadd_vv_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(p),
                                           __riscv_vsll_vx_i32m2(xii, 23, vl), vl);
    return __riscv_vmerge_vvm_f32m2(__riscv_vreinterpret_v_i32m2_f32m2(pii),
        __riscv_vfmv_v_f_f32m2(0.f, vl), underflow, vl);
}

/* Exact successive-square path for common integer exponents. Shared by the
 * scalar-exponent helper and the generic pow so kernel vs SIMT VM stay identical. */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_pow_posint_m2(vfloat32m2_t x, int n, size_t vl)
{
    vbool16_t xle0 = __riscv_vmfle_vf_f32m2_b16(x, 0.f, vl);
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, vl);
    if (n == 0) return __riscv_vfmv_v_f_f32m2(1.f, vl);
    if (n == 1) return __riscv_vmerge_vvm_f32m2(x, z, xle0, vl);
    vfloat32m2_t r = x;
    if (n == 2) {
        r = __riscv_vfmul_vv_f32m2(x, x, vl);
    } else if (n == 16) {
        r = __riscv_vfmul_vv_f32m2(x, x, vl);   /* x^2 */
        r = __riscv_vfmul_vv_f32m2(r, r, vl);   /* x^4 */
        r = __riscv_vfmul_vv_f32m2(r, r, vl);   /* x^8 */
        r = __riscv_vfmul_vv_f32m2(r, r, vl);   /* x^16 */
    } else {
        /* Fallback: repeated multiply (rare). */
        r = __riscv_vfmv_v_f_f32m2(1.f, vl);
        for (int i = 0; i < n; ++i) r = __riscv_vfmul_vv_f32m2(r, x, vl);
    }
    return __riscv_vmerge_vvm_f32m2(r, z, xle0, vl);
}

/* pow(x,y) = (x<=0) ? (y==0?1:0) : exp2(y*log2(x)) — matches sgl_math_pow_f,
 * except for exact integer exponents 0/1/2/16 which use successive multiplies so
 * the interaction kernel and SIMT VM agree bit-for-bit (and TCG is faster). */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_pow_m2(vfloat32m2_t x, vfloat32m2_t y, size_t vl)
{
    float y0 = __riscv_vfmv_f_s_f32m2_f32(y);
    if ((y0 == 0.f || y0 == 1.f || y0 == 2.f || y0 == 16.f) &&
        !sgl_rvv_any_b16(__riscv_vmfne_vf_f32m2_b16(y, y0, vl), vl))
        return sgl_rvv_pow_posint_m2(x, (int)y0, vl);
    vfloat32m2_t e = sgl_rvv_exp2_m2(__riscv_vfmul_vv_f32m2(y, sgl_rvv_log2_m2(x, vl), vl), vl);
    /* guard lanes where x<=0: result is 1 when y==0, else 0 */
    vbool16_t xle0 = __riscv_vmfle_vf_f32m2_b16(x, 0.f, vl);
    vbool16_t yz   = __riscv_vmfeq_vf_f32m2_b16(y, 0.f, vl);
    vfloat32m2_t guard = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, vl),
                                                  __riscv_vfmv_v_f_f32m2(1.f, vl), yz, vl);
    return __riscv_vmerge_vvm_f32m2(e, guard, xle0, vl);
}

/* Scalar-exponent pow for hot uniforms (Doom gamma / colorScale / specular). */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_pow_sf_m2(vfloat32m2_t x, float y, size_t vl)
{
    if (y == 0.f || y == 1.f || y == 2.f || y == 16.f)
        return sgl_rvv_pow_posint_m2(x, (int)y, vl);
    return sgl_rvv_pow_m2(x, __riscv_vfmv_v_f_f32m2(y, vl), vl);
}

/* e32m1 mirror of log2/exp2/pow_sf (bit-identical to m2, half the registers). */
SGL_RVV_ALWAYS_INLINE vfloat32m1_t sgl_rvv_log2_m1(vfloat32m1_t x, size_t vl)
{
    vuint32m1_t u = __riscv_vreinterpret_v_f32m1_u32m1(x);
    vint32m1_t ei = __riscv_vreinterpret_v_u32m1_i32m1(
                        __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(u, 23, vl), 0xFFu, vl));
    vfloat32m1_t e = __riscv_vfcvt_f_x_v_f32m1(__riscv_vsub_vx_i32m1(ei, 127, vl), vl);
    vfloat32m1_t m = __riscv_vreinterpret_v_u32m1_f32m1(
                        __riscv_vor_vx_u32m1(__riscv_vand_vx_u32m1(u, 0x007FFFFFu, vl), 0x3F800000u, vl));
    vfloat32m1_t t = __riscv_vfdiv_vv_f32m1(__riscv_vfsub_vf_f32m1(m, 1.0f, vl),
                                            __riscv_vfadd_vf_f32m1(m, 1.0f, vl), vl);
    vfloat32m1_t t2 = __riscv_vfmul_vv_f32m1(t, t, vl);
    vfloat32m1_t s = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(t2, 0.11111111f, vl), 0.14285715f, vl);
    s = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(s, t2, vl), 0.2f, vl);
    s = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(s, t2, vl), 0.33333334f, vl);
    s = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(s, t2, vl), 1.0f, vl);
    vfloat32m1_t ts = __riscv_vfmul_vv_f32m1(t, s, vl);
    return __riscv_vfadd_vv_f32m1(e, __riscv_vfmul_vf_f32m1(ts, 2.8853900817779268f, vl), vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m1_t sgl_rvv_exp2_m1(vfloat32m1_t x, size_t vl)
{
    vbool32_t underflow = __riscv_vmflt_vf_f32m1_b32(x, -126.f, vl);
    x = __riscv_vfmax_vf_f32m1(x, -126.f, vl);
    vint32m1_t xii = sgl_vfloor_i32m1(x, vl);
    vfloat32m1_t xf = __riscv_vfsub_vv_f32m1(x, __riscv_vfcvt_f_x_v_f32m1(xii, vl), vl);
    vfloat32m1_t p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(xf, 0.0001540353f, vl), 0.0013333558f, vl);
    p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, xf, vl), 0.0096181291f, vl);
    p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, xf, vl), 0.0555041f, vl);
    p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, xf, vl), 0.2402265f, vl);
    p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, xf, vl), 0.6931472f, vl);
    p = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vv_f32m1(p, xf, vl), 1.0f, vl);
    vint32m1_t pii = __riscv_vadd_vv_i32m1(__riscv_vreinterpret_v_f32m1_i32m1(p),
                                           __riscv_vsll_vx_i32m1(xii, 23, vl), vl);
    return __riscv_vmerge_vvm_f32m1(__riscv_vreinterpret_v_i32m1_f32m1(pii),
        __riscv_vfmv_v_f_f32m1(0.f, vl), underflow, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m1_t sgl_rvv_pow_posint_m1(vfloat32m1_t x, int n, size_t vl)
{
    vbool32_t xle0 = __riscv_vmfle_vf_f32m1_b32(x, 0.f, vl);
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.f, vl);
    if (n == 0) return __riscv_vfmv_v_f_f32m1(1.f, vl);
    if (n == 1) return __riscv_vmerge_vvm_f32m1(x, z, xle0, vl);
    vfloat32m1_t r = x;
    if (n == 2) {
        r = __riscv_vfmul_vv_f32m1(x, x, vl);
    } else if (n == 16) {
        r = __riscv_vfmul_vv_f32m1(x, x, vl);
        r = __riscv_vfmul_vv_f32m1(r, r, vl);
        r = __riscv_vfmul_vv_f32m1(r, r, vl);
        r = __riscv_vfmul_vv_f32m1(r, r, vl);
    } else {
        r = __riscv_vfmv_v_f_f32m1(1.f, vl);
        for (int i = 0; i < n; ++i) r = __riscv_vfmul_vv_f32m1(r, x, vl);
    }
    return __riscv_vmerge_vvm_f32m1(r, z, xle0, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m1_t sgl_rvv_pow_sf_m1(vfloat32m1_t x, float y, size_t vl)
{
    if (y == 0.f || y == 1.f || y == 2.f || y == 16.f)
        return sgl_rvv_pow_posint_m1(x, (int)y, vl);
    vfloat32m1_t e = sgl_rvv_exp2_m1(__riscv_vfmul_vf_f32m1(sgl_rvv_log2_m1(x, vl), y, vl), vl);
    vbool32_t xle0 = __riscv_vmfle_vf_f32m1_b32(x, 0.f, vl);
    return __riscv_vmerge_vvm_f32m1(e, __riscv_vfmv_v_f_f32m1(0.f, vl), xle0, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_dot4_v1_m2(vfloat32m2_t a0, vfloat32m2_t a1,
                                            vfloat32m2_t a2, vfloat32m2_t a3,
                                            vfloat32m2_t b0, vfloat32m2_t b1,
                                            vfloat32m2_t b2, vfloat32m2_t b3,
                                            size_t vl)
{
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(a0, b0, vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, a1, b1, vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, a2, b2, vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, a3, b3, vl);
    return acc;
}

/* Generic dot helper: accumulates Σ a[i] * b[i], 1 <= n <= 4.
 * Kept as an explicit in-register chain to preserve bit-exact order when callers
 * rely on deterministic FMA ordering.
 */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_dot_v2_m2(const float a[][SGL_SIMT_LANES],
                                             const float b[][SGL_SIMT_LANES],
                                             int n, size_t vl)
{
    if (n <= 0) return __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(a[0], vl),
                                              __riscv_vle32_v_f32m2(b[0], vl), vl);
    if (n > 1) acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[1], vl), __riscv_vle32_v_f32m2(b[1], vl), vl);
    if (n > 2) acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[2], vl), __riscv_vle32_v_f32m2(b[2], vl), vl);
    if (n > 3) acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[3], vl), __riscv_vle32_v_f32m2(b[3], vl), vl);
    return acc;
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_dot3_v2_m2(const float a[][SGL_SIMT_LANES],
                                                      const float b[][SGL_SIMT_LANES],
                                                      size_t vl)
{
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(a[0], vl),
                                              __riscv_vle32_v_f32m2(b[0], vl), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[1], vl), __riscv_vle32_v_f32m2(b[1], vl), vl);
    return __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[2], vl), __riscv_vle32_v_f32m2(b[2], vl), vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_dot4_v2_m2(const float a[][SGL_SIMT_LANES],
                                                      const float b[][SGL_SIMT_LANES],
                                                      size_t vl)
{
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(a[0], vl),
                                              __riscv_vle32_v_f32m2(b[0], vl), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[1], vl), __riscv_vle32_v_f32m2(b[1], vl), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[2], vl), __riscv_vle32_v_f32m2(b[2], vl), vl);
    return __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(a[3], vl), __riscv_vle32_v_f32m2(b[3], vl), vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_length3_v2(const float v[][SGL_SIMT_LANES], size_t vl)
{
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(v[0], vl),
                                              __riscv_vle32_v_f32m2(v[0], vl), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(v[1], vl), __riscv_vle32_v_f32m2(v[1], vl), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(v[2], vl), __riscv_vle32_v_f32m2(v[2], vl), vl);
    return __riscv_vfsqrt_v_f32m2(acc, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_distance2_v2(const float a[][SGL_SIMT_LANES],
                                                const float b[][SGL_SIMT_LANES],
                                                int n, size_t vl)
{
    if (n <= 0) return __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t d = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(a[0], vl),
                                            __riscv_vle32_v_f32m2(b[0], vl), vl);
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(d, d, vl);
    for (int i = 1; i < n; ++i) {
        d = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(a[i], vl), __riscv_vle32_v_f32m2(b[i], vl), vl);
        acc = __riscv_vfmacc_vv_f32m2(acc, d, d, vl);
    }
    return acc;
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_distance2_3_v2(const float a[][SGL_SIMT_LANES],
                                                          const float b[][SGL_SIMT_LANES],
                                                          size_t vl)
{
    vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(a[0], vl), __riscv_vle32_v_f32m2(b[0], vl), vl);
    vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(a[1], vl), __riscv_vle32_v_f32m2(b[1], vl), vl);
    vfloat32m2_t dz = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(a[2], vl), __riscv_vle32_v_f32m2(b[2], vl), vl);
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(dx, dx, vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, dy, dy, vl);
    return __riscv_vfmacc_vv_f32m2(acc, dz, dz, vl);
}

/* 3-vector cross product in SoA.
 * out[0] = ay*bz - az*by
 * out[1] = az*bx - ax*bz
 * out[2] = ax*by - ay*bx
 */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_cross3_v2(const float a[][SGL_SIMT_LANES], const float b[][SGL_SIMT_LANES],
                                    float out[][SGL_SIMT_LANES], size_t vl)
{
    vfloat32m2_t ax = __riscv_vle32_v_f32m2(a[0], vl), ay = __riscv_vle32_v_f32m2(a[1], vl), az = __riscv_vle32_v_f32m2(a[2], vl);
    vfloat32m2_t bx = __riscv_vle32_v_f32m2(b[0], vl), by = __riscv_vle32_v_f32m2(b[1], vl), bz = __riscv_vle32_v_f32m2(b[2], vl);
    __riscv_vse32_v_f32m2(out[0], __riscv_vfnmsac_vv_f32m2(__riscv_vfmul_vv_f32m2(ay, bz, vl), az, by, vl), vl);
    __riscv_vse32_v_f32m2(out[1], __riscv_vfnmsac_vv_f32m2(__riscv_vfmul_vv_f32m2(az, bx, vl), ax, bz, vl), vl);
    __riscv_vse32_v_f32m2(out[2], __riscv_vfnmsac_vv_f32m2(__riscv_vfmul_vv_f32m2(ax, by, vl), ay, bx, vl), vl);
}

/* I - 2*dot(N, I)*N for vector width m (1..4).
 * `I` and `N` arrays must contain at least m rows.
 */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_reflect_v2(const float I[][SGL_SIMT_LANES], const float N[][SGL_SIMT_LANES],
                                     int m, float out[][SGL_SIMT_LANES], size_t vl)
{
    if (m < 0) m = 0;
    if (m > 4) m = 4;
    vfloat32m2_t d = sgl_rvv_dot_v2_m2(I, N, m, vl);
    d = __riscv_vfadd_vv_f32m2(d, d, vl);      /* 2*d */
    for (int i = 0; i < m; ++i) {
        __riscv_vse32_v_f32m2(out[i],
                              __riscv_vfnmsac_vv_f32m2(__riscv_vle32_v_f32m2(I[i], vl), d,
                                                       __riscv_vle32_v_f32m2(N[i], vl), vl),
                              vl);
    }
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_reflect3_v2(const float I[][SGL_SIMT_LANES], const float N[][SGL_SIMT_LANES],
                                               float out[][SGL_SIMT_LANES], size_t vl)
{
    vfloat32m2_t ix = __riscv_vle32_v_f32m2(I[0], vl);
    vfloat32m2_t iy = __riscv_vle32_v_f32m2(I[1], vl);
    vfloat32m2_t iz = __riscv_vle32_v_f32m2(I[2], vl);
    vfloat32m2_t nx = __riscv_vle32_v_f32m2(N[0], vl);
    vfloat32m2_t ny = __riscv_vle32_v_f32m2(N[1], vl);
    vfloat32m2_t nz = __riscv_vle32_v_f32m2(N[2], vl);
    vfloat32m2_t d = __riscv_vfmul_vv_f32m2(ix, nx, vl);
    d = __riscv_vfmacc_vv_f32m2(d, iy, ny, vl);
    d = __riscv_vfmacc_vv_f32m2(d, iz, nz, vl);
    d = __riscv_vfadd_vv_f32m2(d, d, vl);
    __riscv_vse32_v_f32m2(out[0], __riscv_vfnmsac_vv_f32m2(ix, d, nx, vl), vl);
    __riscv_vse32_v_f32m2(out[1], __riscv_vfnmsac_vv_f32m2(iy, d, ny, vl), vl);
    __riscv_vse32_v_f32m2(out[2], __riscv_vfnmsac_vv_f32m2(iz, d, nz, vl), vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_normalize_v2(const float v[][SGL_SIMT_LANES], int n,
                                       float out[][SGL_SIMT_LANES], size_t vl)
{
    if (n < 0) n = 0;
    if (n > 4) n = 4;
    vfloat32m2_t s = sgl_rvv_dot_v2_m2(v, v, n, vl);
    vfloat32m2_t inv = sgl_rvv_rsqrt_fast_m2(s, vl);
    inv = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, vl), inv,
                                   __riscv_vmfgt_vf_f32m2_b16(s, 0.f, vl), vl);
    for (int i = 0; i < n; ++i) {
        __riscv_vse32_v_f32m2(out[i], __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(v[i], vl), inv, vl), vl);
    }
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_normalize3_v2(const float v[][SGL_SIMT_LANES],
                                                 float out[][SGL_SIMT_LANES], size_t vl)
{
    vfloat32m2_t x = __riscv_vle32_v_f32m2(v[0], vl);
    vfloat32m2_t y = __riscv_vle32_v_f32m2(v[1], vl);
    vfloat32m2_t z = __riscv_vle32_v_f32m2(v[2], vl);
    vfloat32m2_t s = __riscv_vfmul_vv_f32m2(x, x, vl);
    s = __riscv_vfmacc_vv_f32m2(s, y, y, vl);
    s = __riscv_vfmacc_vv_f32m2(s, z, z, vl);
    vfloat32m2_t inv = sgl_rvv_rsqrt_fast_m2(s, vl);
    inv = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, vl), inv,
                                   __riscv_vmfgt_vf_f32m2_b16(s, 0.f, vl), vl);
    __riscv_vse32_v_f32m2(out[0], __riscv_vfmul_vv_f32m2(x, inv, vl), vl);
    __riscv_vse32_v_f32m2(out[1], __riscv_vfmul_vv_f32m2(y, inv, vl), vl);
    __riscv_vse32_v_f32m2(out[2], __riscv_vfmul_vv_f32m2(z, inv, vl), vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_mat4xvec4_m2(float (*out0)[SGL_SIMT_LANES], float (*out1)[SGL_SIMT_LANES],
                                        float (*out2)[SGL_SIMT_LANES], float (*out3)[SGL_SIMT_LANES],
                                        const float M[16],
                                        vfloat32m2_t x, vfloat32m2_t y,
                                        vfloat32m2_t z, vfloat32m2_t w, size_t vl)
{
    vfloat32m2_t r0 = __riscv_vfmul_vf_f32m2(x, M[0], vl);
    r0 = __riscv_vfmacc_vf_f32m2(r0, M[4], y, vl);
    r0 = __riscv_vfmacc_vf_f32m2(r0, M[8], z, vl);
    r0 = __riscv_vfmacc_vf_f32m2(r0, M[12], w, vl);
    __riscv_vse32_v_f32m2(*out0, r0, vl);

    vfloat32m2_t r1 = __riscv_vfmul_vf_f32m2(x, M[1], vl);
    r1 = __riscv_vfmacc_vf_f32m2(r1, M[5], y, vl);
    r1 = __riscv_vfmacc_vf_f32m2(r1, M[9], z, vl);
    r1 = __riscv_vfmacc_vf_f32m2(r1, M[13], w, vl);
    __riscv_vse32_v_f32m2(*out1, r1, vl);

    vfloat32m2_t r2 = __riscv_vfmul_vf_f32m2(x, M[2], vl);
    r2 = __riscv_vfmacc_vf_f32m2(r2, M[6], y, vl);
    r2 = __riscv_vfmacc_vf_f32m2(r2, M[10], z, vl);
    r2 = __riscv_vfmacc_vf_f32m2(r2, M[14], w, vl);
    __riscv_vse32_v_f32m2(*out2, r2, vl);

    vfloat32m2_t r3 = __riscv_vfmul_vf_f32m2(x, M[3], vl);
    r3 = __riscv_vfmacc_vf_f32m2(r3, M[7], y, vl);
    r3 = __riscv_vfmacc_vf_f32m2(r3, M[11], z, vl);
    r3 = __riscv_vfmacc_vf_f32m2(r3, M[15], w, vl);
    __riscv_vse32_v_f32m2(*out3, r3, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_mat3xvec3_m2(float (*out0)[SGL_SIMT_LANES], float (*out1)[SGL_SIMT_LANES],
                                        float (*out2)[SGL_SIMT_LANES], const float M[9],
                                        vfloat32m2_t x, vfloat32m2_t y,
                                        vfloat32m2_t z, size_t vl)
{
    vfloat32m2_t r0 = __riscv_vfmul_vf_f32m2(x, M[0], vl);
    r0 = __riscv_vfmacc_vf_f32m2(r0, M[3], y, vl);
    r0 = __riscv_vfmacc_vf_f32m2(r0, M[6], z, vl);
    __riscv_vse32_v_f32m2(*out0, r0, vl);

    vfloat32m2_t r1 = __riscv_vfmul_vf_f32m2(x, M[1], vl);
    r1 = __riscv_vfmacc_vf_f32m2(r1, M[4], y, vl);
    r1 = __riscv_vfmacc_vf_f32m2(r1, M[7], z, vl);
    __riscv_vse32_v_f32m2(*out1, r1, vl);

    vfloat32m2_t r2 = __riscv_vfmul_vf_f32m2(x, M[2], vl);
    r2 = __riscv_vfmacc_vf_f32m2(r2, M[5], y, vl);
    r2 = __riscv_vfmacc_vf_f32m2(r2, M[8], z, vl);
    __riscv_vse32_v_f32m2(*out2, r2, vl);
}

/* Coherent-access fast path (Lever 2). A screen-aligned blit interpolates u
 * linearly, so for a run of fragments on one texture row the texel x-indices
 * form an exact unit ramp (xi[k] = xi0 + k) and yi is uniform — the gather then
 * reads a CONTIGUOUS span. Detect that (cheap: 2 vmv.x.s + a vid compare) and
 * replace the indexed vluxei32 (~500 TCG cyc/64 lanes, a per-lane loop) with a
 * single unit-stride vle32 (~50 cyc, a block load). Provably bit-identical: the
 * ramp+uniform check guarantees the contiguous load addresses exactly equal the
 * gather addresses; any deviation (clamped tail, scaled/projective row) fails the
 * check and falls through to the indexed gather. Overhead on the non-coherent
 * (3D) path is ~4 ops, <1% of a real gather. Helps nearest AND bilinear (each
 * bilinear corner row is itself a unit ramp) and both the VM and kernel paths. */
/* Item 4 (RVV audit): in the shipping build this is a compile-time constant 1, so
 * the outer enable-branch (and the .sdata load of the global) folds away. The inner
 * unit-ramp check below still chooses vle32 vs the indexed gather at runtime — that
 * decision is data-dependent and must stay. overlay_validate flips it at runtime to
 * prove coherent==indexed bit-exact, so it builds with -DSGL_GATHER_RUNTIME_TOGGLE. */
#ifdef SGL_GATHER_RUNTIME_TOGGLE
extern int sgl_rvv_coherent_gather_enabled;   /* default 1; off = force indexed */
#else
#define sgl_rvv_coherent_gather_enabled 0
#endif

#include "sg_sample_rvv.inc"

/* textureCube — bit-identical face select + UV map to sample_cube_tex() in glsl.c,
 * then the same 2D sampler as texture2D. Lanes are partitioned across the six
 * faces; each non-empty face does one RVV sample2d and the results are merged.
 * Under TCG this replaces a scalar per-lane cube walk (the old interaction
 * kernel path) with at most 6 vector samples, usually 1–3 live faces. */
/* Keep the large sampler behind a scalar-pointer ABI. Only active lanes cross
 * this boundary; no vector-argument callee-save convention is required.
 * xyz and rgba are nonoverlapping SoA rows with SGL_SIMT_LANES stride. */
void sgl_sample_cube_rows(const sgl_tex *cube, const float *xyz, size_t vl,
                          float inv255, float *rgba);
SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample_cube_m2(const sgl_tex *cube,
        vfloat32m2_t dx, vfloat32m2_t dy, vfloat32m2_t dz, size_t vl, float inv255,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    float xyz[3*SGL_SIMT_LANES], rgba[4*SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(xyz, dx, vl);
    __riscv_vse32_v_f32m2(xyz+SGL_SIMT_LANES, dy, vl);
    __riscv_vse32_v_f32m2(xyz+2*SGL_SIMT_LANES, dz, vl);
    sgl_sample_cube_rows(cube, xyz, vl, inv255, rgba);
    *tr=__riscv_vle32_v_f32m2(rgba,vl);
    *tg=__riscv_vle32_v_f32m2(rgba+SGL_SIMT_LANES,vl);
    *tb=__riscv_vle32_v_f32m2(rgba+2*SGL_SIMT_LANES,vl);
    *ta=__riscv_vle32_v_f32m2(rgba+3*SGL_SIMT_LANES,vl);
}

/* ===================================================================== *
 * fp16 (zvfh) shading path — the GeForce 6 "fp16 register sweet spot" on RVV.
 *
 * At vlen=1024, e16m2 carries 128 lanes (twice the 64 of e32m2), so a fp16
 * kernel shades twice the fragments per dispatch while halving shading
 * register pressure. Texture *addressing* stays fp32 (e32m4, also 128 lanes)
 * so texel selection is exact regardless of texcoord magnitude; only the
 * unpacked colour and the colour arithmetic run at fp16, where GLSL ES
 * `precision mediump float` already licenses the reduced precision. Texels
 * remain RGBA8 (the gather is unchanged) — the win is lane count + fp16
 * registers, not texel bandwidth.
 * ===================================================================== */
#if defined(__riscv_zvfh)

SGL_RVV_ALWAYS_INLINE vfloat16m2_t sgl_rvv_lerp_h(vfloat16m2_t a, vfloat16m2_t b,
                                                  vfloat16m2_t d, size_t vl)
{   /* a + (b-a)*d */
    return __riscv_vfmacc_vv_f16m2(a, __riscv_vfsub_vv_f16m2(b, a, vl), d, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_wrap01_m4(vfloat32m4_t *u, vfloat32m4_t *v, size_t vl, int wrap)
{
    if (wrap) {
        vint32m4_t uf = __riscv_vfcvt_x_f_v_i32m4_rm(*u, __RISCV_FRM_RDN, vl);
        vint32m4_t vf = __riscv_vfcvt_x_f_v_i32m4_rm(*v, __RISCV_FRM_RDN, vl);
        *u = __riscv_vfsub_vv_f32m4(*u, __riscv_vfcvt_f_x_v_f32m4(uf, vl), vl);
        *v = __riscv_vfsub_vv_f32m4(*v, __riscv_vfcvt_f_x_v_f32m4(vf, vl), vl);
    }
    *u = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(*u, 0.f, vl), 1.f, vl);
    *v = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(*v, 0.f, vl), 1.f, vl);
}

/* Gather one RGBA8 texel per lane (128 lanes, e32m4) and narrow to fp16 [0,1]. */
SGL_RVV_ALWAYS_INLINE vuint32m4_t sgl_rvv_tex_gather_m4(const sgl_tex *t, vuint32m4_t xi,
                                                        vuint32m4_t yi, size_t vl)
{
    if (t->microtile) {
        size_t sh = (size_t)sgl_ctz32((uint32_t)t->w);
        vuint32m4_t r = __riscv_vadd_vv_u32m4(
            __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(yi, ~3u, vl), sh + 2, vl),
            __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(yi, 3u, vl), 4, vl), vl);
        vuint32m4_t c = __riscv_vadd_vv_u32m4(
            __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(xi, ~3u, vl), 4, vl),
            __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(xi, 3u, vl), 2, vl), vl);
        return __riscv_vluxei32_v_u32m4(t->texels, __riscv_vadd_vv_u32m4(r, c, vl), vl);
    }
    vuint32m4_t idx = __riscv_vadd_vv_u32m4(__riscv_vmul_vx_u32m4(yi, (uint32_t)t->w, vl), xi, vl);
    return __riscv_vluxei32_v_u32m4(t->texels, __riscv_vsll_vx_u32m4(idx, 2, vl), vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_unpack_rgba_hf(vuint32m4_t p, size_t vl,
        vfloat16m2_t *r, vfloat16m2_t *g, vfloat16m2_t *b, vfloat16m2_t *a)
{
    const _Float16 inv255 = (_Float16)(1.0f / 255.0f);
    /* All four byte-extracts first (stay in e32m4), THEN all four narrowing
     * converts (stay in e16m2): two vtype regions, one toggle — instead of
     * interleaving and thrashing vsetvli on every channel. The narrowing
     * vfncvt.f.xu.w folds the int->float and the 32->16 narrow into one op. */
    vuint32m4_t cr = __riscv_vand_vx_u32m4(p, 0xFFu, vl);
    vuint32m4_t cg = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(p, 8, vl), 0xFFu, vl);
    vuint32m4_t cb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(p, 16, vl), 0xFFu, vl);
    vuint32m4_t ca = __riscv_vsrl_vx_u32m4(p, 24, vl);
    *r = __riscv_vfmul_vf_f16m2(__riscv_vfncvt_f_xu_w_f16m2(cr, vl), inv255, vl);
    *g = __riscv_vfmul_vf_f16m2(__riscv_vfncvt_f_xu_w_f16m2(cg, vl), inv255, vl);
    *b = __riscv_vfmul_vf_f16m2(__riscv_vfncvt_f_xu_w_f16m2(cb, vl), inv255, vl);
    *a = __riscv_vfmul_vf_f16m2(__riscv_vfncvt_f_xu_w_f16m2(ca, vl), inv255, vl);
}

/* 128-lane nearest sample: fp32 coords in, fp16 colour out. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_nearest_hf(const sgl_tex *tex,
        vfloat32m4_t u, vfloat32m4_t v, size_t vl, int wrap,
        vfloat16m2_t *tr, vfloat16m2_t *tg, vfloat16m2_t *tb, vfloat16m2_t *ta)
{
    sgl_rvv_wrap01_m4(&u, &v, vl, wrap);
    vuint32m4_t xi = __riscv_vminu_vx_u32m4(
        __riscv_vfcvt_rtz_xu_f_v_u32m4(__riscv_vfmul_vf_f32m4(u, (float)tex->w, vl), vl),
        (uint32_t)(tex->w - 1), vl);
    vuint32m4_t yi = __riscv_vminu_vx_u32m4(
        __riscv_vfcvt_rtz_xu_f_v_u32m4(__riscv_vfmul_vf_f32m4(v, (float)tex->h, vl), vl),
        (uint32_t)(tex->h - 1), vl);
    sgl_rvv_unpack_rgba_hf(sgl_rvv_tex_gather_m4(tex, xi, yi, vl), vl, tr, tg, tb, ta);
}

/* 128-lane bilinear sample: fp32 coords/weights, fp16 colour lerps. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_bilinear_hf(const sgl_tex *tex,
        vfloat32m4_t u, vfloat32m4_t v, size_t vl, int wrap,
        vfloat16m2_t *tr, vfloat16m2_t *tg, vfloat16m2_t *tb, vfloat16m2_t *ta)
{
    sgl_rvv_wrap01_m4(&u, &v, vl, wrap);
    vfloat32m4_t fx = __riscv_vfsub_vf_f32m4(__riscv_vfmul_vf_f32m4(u, (float)tex->w, vl), 0.5f, vl);
    vfloat32m4_t fy = __riscv_vfsub_vf_f32m4(__riscv_vfmul_vf_f32m4(v, (float)tex->h, vl), 0.5f, vl);
    vint32m4_t x0 = __riscv_vfcvt_x_f_v_i32m4_rm(fx, __RISCV_FRM_RDN, vl);
    vint32m4_t y0 = __riscv_vfcvt_x_f_v_i32m4_rm(fy, __RISCV_FRM_RDN, vl);
    vfloat16m2_t dx = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfsub_vv_f32m4(fx, __riscv_vfcvt_f_x_v_f32m4(x0, vl), vl), vl);
    vfloat16m2_t dy = __riscv_vfncvt_f_f_w_f16m2(__riscv_vfsub_vv_f32m4(fy, __riscv_vfcvt_f_x_v_f32m4(y0, vl), vl), vl);
    vint32m4_t x1 = __riscv_vadd_vx_i32m4(x0, 1, vl);
    vint32m4_t y1 = __riscv_vadd_vx_i32m4(y0, 1, vl);
    x0 = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(x0, tex->w - 1, vl), 0, vl);
    x1 = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(x1, tex->w - 1, vl), 0, vl);
    y0 = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(y0, tex->h - 1, vl), 0, vl);
    y1 = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(y1, tex->h - 1, vl), 0, vl);
    vuint32m4_t x0u = __riscv_vreinterpret_v_i32m4_u32m4(x0), x1u = __riscv_vreinterpret_v_i32m4_u32m4(x1);
    vuint32m4_t y0u = __riscv_vreinterpret_v_i32m4_u32m4(y0), y1u = __riscv_vreinterpret_v_i32m4_u32m4(y1);
    vfloat16m2_t r00, g00, b00, a00, r10, g10, b10, a10, r01, g01, b01, a01, r11, g11, b11, a11;
    sgl_rvv_unpack_rgba_hf(sgl_rvv_tex_gather_m4(tex, x0u, y0u, vl), vl, &r00, &g00, &b00, &a00);
    sgl_rvv_unpack_rgba_hf(sgl_rvv_tex_gather_m4(tex, x1u, y0u, vl), vl, &r10, &g10, &b10, &a10);
    sgl_rvv_unpack_rgba_hf(sgl_rvv_tex_gather_m4(tex, x0u, y1u, vl), vl, &r01, &g01, &b01, &a01);
    sgl_rvv_unpack_rgba_hf(sgl_rvv_tex_gather_m4(tex, x1u, y1u, vl), vl, &r11, &g11, &b11, &a11);
    *tr = sgl_rvv_lerp_h(sgl_rvv_lerp_h(r00, r10, dx, vl), sgl_rvv_lerp_h(r01, r11, dx, vl), dy, vl);
    *tg = sgl_rvv_lerp_h(sgl_rvv_lerp_h(g00, g10, dx, vl), sgl_rvv_lerp_h(g01, g11, dx, vl), dy, vl);
    *tb = sgl_rvv_lerp_h(sgl_rvv_lerp_h(b00, b10, dx, vl), sgl_rvv_lerp_h(b01, b11, dx, vl), dy, vl);
    *ta = sgl_rvv_lerp_h(sgl_rvv_lerp_h(a00, a10, dx, vl), sgl_rvv_lerp_h(a01, a11, dx, vl), dy, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_hf(const sgl_tex *tex,
        vfloat32m4_t u, vfloat32m4_t v, size_t vl, int min_filter, int wrap,
        vfloat16m2_t *tr, vfloat16m2_t *tg, vfloat16m2_t *tb, vfloat16m2_t *ta)
{
    if (min_filter == 1) sgl_rvv_sample2d_bilinear_hf(tex, u, v, vl, wrap, tr, tg, tb, ta);
    else                 sgl_rvv_sample2d_nearest_hf(tex, u, v, vl, wrap, tr, tg, tb, ta);
}

#endif /* __riscv_zvfh */

#endif /* __riscv_v_intrinsic */

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
/* ---------------- compatibility API (historical names) ---------------- */

/* m1 compatibility names used by existing tests/docs. */
static inline vfloat32m1_t sgl_rvv_rsqrt_fast(vfloat32m1_t x, size_t vl)
{ return sgl_rvv_rsqrt_fast_m1(x, vl); }

static inline vfloat32m1_t sgl_rvv_rsqrt_accurate(vfloat32m1_t x, size_t vl)
{ return sgl_rvv_rsqrt_accurate_m1(x, vl); }

static inline vfloat32m1_t sgl_rvv_dot4_v(vfloat32m1_t a0, vfloat32m1_t a1,
                                          vfloat32m1_t a2, vfloat32m1_t a3,
                                          vfloat32m1_t b0, vfloat32m1_t b1,
                                          vfloat32m1_t b2, vfloat32m1_t b3,
                                          size_t vl)
{
    return sgl_rvv_dot4_v1_m1(a0, a1, a2, a3, b0, b1, b2, b3, vl);
}

static inline vfloat32m1_t sgl_rvv_dot4(const float *a0, const float *a1,
                                        const float *a2, const float *a3,
                                        const float *b0, const float *b1,
                                        const float *b2, const float *b3,
                                        size_t vl)
{
    return sgl_rvv_dot4_m1(a0, a1, a2, a3, b0, b1, b2, b3, vl);
}

static inline void sgl_rvv_mat4xvec4(vfloat32m1_t *out0, vfloat32m1_t *out1,
                                     vfloat32m1_t *out2, vfloat32m1_t *out3,
                                     const float M[16],
                                     vfloat32m1_t x, vfloat32m1_t y,
                                     vfloat32m1_t z, vfloat32m1_t w, size_t vl)
{
    sgl_rvv_mat4xvec4_m1(out0, out1, out2, out3, M, x, y, z, w, vl);
}

static inline void sgl_rvv_sincos_f(vfloat32m1_t *sin_out, vfloat32m1_t *cos_out,
                                   vfloat32m1_t a, size_t vl)
{
    sgl_rvv_sincos_f_m1(sin_out, cos_out, a, vl);
}
#endif

#endif /* SOFTGLES2_SG_MATH_H */
