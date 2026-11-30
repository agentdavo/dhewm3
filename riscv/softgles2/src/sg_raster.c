/*
 * softgles2 rasteriser.
 *
 * Edge-function triangle rasteriser with perspective-correct interpolation of
 * colour and texture coordinates, nearest-texel sampling, depth test, and
 * alpha/additive blending. Two implementations behind one entry point:
 *   - a scalar reference (also the host/x86 path), always correct;
 *   - an RVV (V extension, v1.0 intrinsics) inner loop shading a width-agnostic
 *     run of pixels per vsetvli — SoA, mask-predicated, texture fetch via
 *     indexed gather (vluxei32), masked colour/depth stores.
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#endif

#include <float.h>
#include <stdalign.h>

#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"
#include "sg_math.h"

/* compact one-line clamps below are intentional */
#pragma GCC diagnostic ignored "-Wmisleading-indentation"

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define SGL_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define SGL_VLMAX_E32M1 ((size_t)(__riscv_v_fixed_vlen / 32))
#    define SGL_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#    define SGL_VLMAX_E32M4 ((size_t)(__riscv_v_fixed_vlen / 8))
#    define SGL_VLMAX_E32M8 ((size_t)(__riscv_v_fixed_vlen / 4))
#    define SGL_VLMAX_E8M2  ((size_t)(__riscv_v_fixed_vlen / 4))
#    define SGL_VLMAX_E8M4  ((size_t)(__riscv_v_fixed_vlen / 2))
#  else
#    define SGL_VLMAX_E32M1 (__riscv_vsetvlmax_e32m1())
#    define SGL_VLMAX_E32M2 (__riscv_vsetvlmax_e32m2())
#    define SGL_VLMAX_E32M4 (__riscv_vsetvlmax_e32m4())
#    define SGL_VLMAX_E32M8 (__riscv_vsetvlmax_e32m8())
#    define SGL_VLMAX_E8M2  (__riscv_vsetvlmax_e8m2())
#    define SGL_VLMAX_E8M4  (__riscv_vsetvlmax_e8m4())
#  endif
#  if defined(__GNUC__) && !defined(__clang__)
#    define SGL_NO_VEC __attribute__((optimize("no-tree-slp-vectorize", "no-tree-loop-vectorize")))
#  else
#    define SGL_NO_VEC
#  endif
#else
#  define SGL_RVV 0
#  define SGL_NO_VEC
#endif

/* Diagnostic A/B: omit stencil operations that cannot change stored bits. */
int sgl_stencil_noop_prune = 1;
int sgl_alpha_only_store = 1;
int sgl_atest_discard_only;
int sgl_stencil_always_fast = 1;
int sgl_depth_only_setup_prune = 1;
int sgl_deriv_planes_fast = 1;
int sgl_depth_plane_stable = 1;
int sgl_depth_plane_linear = 1;
int sgl_raster_edges_stable = 1;
/* Experimental: rejected tiles improve, but shaded-span timings are mixed.
 * Keep eager setup until a whole-frame workload establishes a net benefit. */
int sgl_vary_setup_lazy = 0;
int sgl_fragment_rows = (SGL_SIMT_LANES > 8);
int sgl_fragment_thin_rows = 1;
int sgl_fragment_fill_rows = 0;
int sgl_fragment_cross_triangles = 0;
int sgl_fragment_all_rows = 0;
int sgl_fragment_stage_rows = 0;
int sgl_depth_stencil_m8 = 1;
int sgl_stencil_tiles_enabled = 1;
int sgl_depth_tiles_enabled = 1;
int sgl_subhi_enabled = 1;
int sgl_tilebuf_enabled = 1;
int sgl_blend_add_u8 = 1;
int sgl_blend_alpha_swar = 1;
int sgl_affine_interp = 1;
int sgl_interp_anchored = 1;

/* ---- generic GLES2 fixed-function blending (folded from sg_blend.h) ---- */

/* 1 when adding src=(0,0,0,0) leaves every enabled destination channel exact. */
static inline int sgl_blend_add_zero_noop(const sgl_blend_state *bs, int cmask)
{
    if (bs->eq_rgb != GL_FUNC_ADD || bs->src_rgb != GL_ONE || bs->dst_rgb != GL_ONE)
        return 0;
    if ((cmask & 8) &&
        (bs->eq_a != GL_FUNC_ADD ||
         (bs->src_a != GL_ONE && bs->src_a != GL_ZERO) ||
         bs->dst_a != GL_ONE))
        return 0;
    return 1;
}

/* Classify GL_ONE,GL_ONE additive blend eligible for packed RVV vsaddu.vv:
 * 0 = not eligible, 1 = add RGB & preserve dst alpha, 2 = add RGBA. */
static inline int sgl_blend_is_add_u8(const sgl_blend_state *bs, int cmask)
{
    if (bs->eq_rgb != GL_FUNC_ADD || bs->src_rgb != GL_ONE || bs->dst_rgb != GL_ONE)
        return 0;
    if (!(cmask & 8))
        return 1;
    if (bs->eq_a != GL_FUNC_ADD || bs->dst_a != GL_ONE)
        return 0;
    if (bs->src_a == GL_ZERO) return 1;
    if (bs->src_a == GL_ONE)  return 2;
    return 0;
}

/* Classify GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA GL_FUNC_ADD eligible for packed
 * (R,B)/(G,A) SWAR u16 blending (max error <= 1 LSB vs exact float):
 *   0 = not eligible
 *   1 = blend RGB, keep dst alpha (!(cmask & 8) or ZERO/ONE)
 *   2 = blend RGB + alpha (SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
 *   3 = blend RGB, replace alpha with src alpha (ONE / ZERO)
 *   4 = blend RGB, alpha = sa + da*(1-sa) (ONE / ONE_MINUS_SRC_ALPHA) */
static inline int sgl_blend_is_alpha_swar(const sgl_blend_state *bs, int cmask)
{
    if (!(cmask & 7))
        return 0;
    if (bs->eq_rgb != GL_FUNC_ADD ||
        bs->src_rgb != GL_SRC_ALPHA ||
        bs->dst_rgb != GL_ONE_MINUS_SRC_ALPHA)
        return 0;
    if (!(cmask & 8))
        return 1;
    if (bs->eq_a != GL_FUNC_ADD)
        return 0;
    if (bs->src_a == GL_ZERO && bs->dst_a == GL_ONE)
        return 1;
    if (bs->src_a == GL_SRC_ALPHA && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA)
        return 2;
    if (bs->src_a == GL_ONE && bs->dst_a == GL_ZERO)
        return 3;
    if (bs->src_a == GL_ONE && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA)
        return 4;
    return 0;
}

static inline int sgl_blend_factor_uses_src_alpha(unsigned f)
{
    return f == GL_SRC_ALPHA || f == GL_ONE_MINUS_SRC_ALPHA || f == GL_SRC_ALPHA_SATURATE;
}

static inline int sgl_blend_uses_src_alpha(const sgl_blend_state *bs)
{
    return sgl_blend_factor_uses_src_alpha(bs->src_rgb) ||
           sgl_blend_factor_uses_src_alpha(bs->dst_rgb) ||
           sgl_blend_factor_uses_src_alpha(bs->src_a) ||
           sgl_blend_factor_uses_src_alpha(bs->dst_a);
}

static inline float sgl_blend_coeff_f(unsigned f, float cs, float cd,
                                      float sa, float da, float cc, float ca, int is_alpha)
{
    switch (f) {
    case GL_ZERO:                     return 0.f;
    case GL_ONE:                      return 1.f;
    case GL_SRC_COLOR:                return cs;
    case GL_ONE_MINUS_SRC_COLOR:      return 1.f - cs;
    case GL_DST_COLOR:                return cd;
    case GL_ONE_MINUS_DST_COLOR:      return 1.f - cd;
    case GL_SRC_ALPHA:                return sa;
    case GL_ONE_MINUS_SRC_ALPHA:      return 1.f - sa;
    case GL_DST_ALPHA:                return da;
    case GL_ONE_MINUS_DST_ALPHA:      return 1.f - da;
    case GL_CONSTANT_COLOR:           return cc;
    case GL_ONE_MINUS_CONSTANT_COLOR: return 1.f - cc;
    case GL_CONSTANT_ALPHA:           return ca;
    case GL_ONE_MINUS_CONSTANT_ALPHA: return 1.f - ca;
    case GL_SRC_ALPHA_SATURATE: {
        if (is_alpha) return 1.f;
        float t = 1.f - da;
        return sa < t ? sa : t;
    }
    default:                          return 0.f;
    }
}

static inline float sgl_blend_eq_f(unsigned eq, float s, float d)
{
    switch (eq) {
    case GL_FUNC_SUBTRACT:         return s - d;
    case GL_FUNC_REVERSE_SUBTRACT: return d - s;
    default:                       return s + d;   /* GL_FUNC_ADD */
    }
}

static inline void sgl_blend_generic_f(float c[4], const float d[4], const sgl_blend_state *bs)
{
    float sa = c[3], da = d[3], ca = bs->color[3];
    float out[4];
    for (int ch = 0; ch < 3; ++ch) {
        float fs = sgl_blend_coeff_f(bs->src_rgb, c[ch], d[ch], sa, da, bs->color[ch], ca, 0);
        float fd = sgl_blend_coeff_f(bs->dst_rgb, c[ch], d[ch], sa, da, bs->color[ch], ca, 0);
        out[ch] = sgl_blend_eq_f(bs->eq_rgb, c[ch] * fs, d[ch] * fd);
    }
    {
        float fs = sgl_blend_coeff_f(bs->src_a, sa, da, sa, da, ca, ca, 1);
        float fd = sgl_blend_coeff_f(bs->dst_a, sa, da, sa, da, ca, ca, 1);
        out[3] = sgl_blend_eq_f(bs->eq_a, sa * fs, da * fd);
    }
    c[0] = out[0]; c[1] = out[1]; c[2] = out[2]; c[3] = out[3];
}

#if SGL_RVV
static inline vfloat32m2_t sgl_blend_coeff_m2(unsigned f,
        vfloat32m2_t cs, vfloat32m2_t cd, vfloat32m2_t sa, vfloat32m2_t da,
        float cc, float ca, int is_alpha, size_t vl)
{
    switch (f) {
    case GL_ZERO:                     return __riscv_vfmv_v_f_f32m2(0.f, vl);
    case GL_ONE:                      return __riscv_vfmv_v_f_f32m2(1.f, vl);
    case GL_SRC_COLOR:                return cs;
    case GL_ONE_MINUS_SRC_COLOR:      return __riscv_vfrsub_vf_f32m2(cs, 1.f, vl);
    case GL_DST_COLOR:                return cd;
    case GL_ONE_MINUS_DST_COLOR:      return __riscv_vfrsub_vf_f32m2(cd, 1.f, vl);
    case GL_SRC_ALPHA:                return sa;
    case GL_ONE_MINUS_SRC_ALPHA:      return __riscv_vfrsub_vf_f32m2(sa, 1.f, vl);
    case GL_DST_ALPHA:                return da;
    case GL_ONE_MINUS_DST_ALPHA:      return __riscv_vfrsub_vf_f32m2(da, 1.f, vl);
    case GL_CONSTANT_COLOR:           return __riscv_vfmv_v_f_f32m2(cc, vl);
    case GL_ONE_MINUS_CONSTANT_COLOR: return __riscv_vfmv_v_f_f32m2(1.f - cc, vl);
    case GL_CONSTANT_ALPHA:           return __riscv_vfmv_v_f_f32m2(ca, vl);
    case GL_ONE_MINUS_CONSTANT_ALPHA: return __riscv_vfmv_v_f_f32m2(1.f - ca, vl);
    case GL_SRC_ALPHA_SATURATE:
        if (is_alpha) return __riscv_vfmv_v_f_f32m2(1.f, vl);
        return __riscv_vfmin_vv_f32m2(sa, __riscv_vfrsub_vf_f32m2(da, 1.f, vl), vl);
    default:                          return __riscv_vfmv_v_f_f32m2(0.f, vl);
    }
}

static inline vfloat32m2_t sgl_blend_combine_m2(unsigned eq, vfloat32m2_t src_term,
                                                vfloat32m2_t d, vfloat32m2_t fd, size_t vl)
{
    switch (eq) {
    case GL_FUNC_SUBTRACT:         return __riscv_vfnmsac_vv_f32m2(src_term, d, fd, vl);
    case GL_FUNC_REVERSE_SUBTRACT: return __riscv_vfmsac_vv_f32m2(src_term, d, fd, vl);
    default:                       return __riscv_vfmacc_vv_f32m2(src_term, d, fd, vl);
    }
}

static inline vfloat32m2_t sgl_blend_unpack_chan_m2(
        vuint32m2_t dst, unsigned shift, float inv255, size_t vl)
{
    vuint32m2_t u = shift ? __riscv_vsrl_vx_u32m2(dst, shift, vl) : dst;
    if (shift < 24) u = __riscv_vand_vx_u32m2(u, 0xFFu, vl);
    return __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(u, vl), inv255, vl);
}

static inline vuint32m2_t sgl_blend_quant_chan_m2(
        vfloat32m2_t c, vfloat32m2_t bias, size_t vl)
{
    c = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(c, 0.f, vl), 1.f, vl);
    return __riscv_vfcvt_rtz_xu_f_v_u32m2(
        __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(c, 255.f, vl), bias, vl), vl);
}

static inline vuint32m2_t sgl_blend_quant_a_m2(vfloat32m2_t c, size_t vl)
{
    c = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(c, 0.f, vl), 1.f, vl);
    return __riscv_vfcvt_rtz_xu_f_v_u32m2(
        __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(c, 255.f, vl), 0.5f, vl), vl);
}

static inline vfloat32m2_t sgl_blend_alpha_only_m2(
        vfloat32m2_t sa, vfloat32m2_t da, const sgl_blend_state *bs, size_t vl)
{
    if (bs->eq_a == GL_FUNC_ADD) {
        if (bs->src_a == GL_ONE && bs->dst_a == GL_ONE)
            return __riscv_vfadd_vv_f32m2(sa, da, vl);
        if (bs->src_a == GL_ZERO && bs->dst_a == GL_ONE)
            return da;
        if (bs->src_a == GL_SRC_ALPHA && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA) {
            vfloat32m2_t oma = __riscv_vfrsub_vf_f32m2(sa, 1.f, vl);
            return __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(sa, sa, vl), da, oma, vl);
        }
        if (bs->src_a == GL_ONE && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA) {
            vfloat32m2_t oma = __riscv_vfrsub_vf_f32m2(sa, 1.f, vl);
            return __riscv_vfmacc_vv_f32m2(sa, da, oma, vl);
        }
        if ((bs->src_a == GL_DST_COLOR && bs->dst_a == GL_ZERO) ||
            (bs->src_a == GL_ZERO && bs->dst_a == GL_SRC_COLOR) ||
            (bs->src_a == GL_DST_ALPHA && bs->dst_a == GL_ZERO) ||
            (bs->src_a == GL_ZERO && bs->dst_a == GL_SRC_ALPHA))
            return __riscv_vfmul_vv_f32m2(sa, da, vl);
        if (bs->src_a == GL_DST_ALPHA && bs->dst_a == GL_ONE)
            return __riscv_vfmacc_vv_f32m2(da, sa, da, vl);
    }
    const float kc = bs->color[3];
    return sgl_blend_combine_m2(bs->eq_a,
        __riscv_vfmul_vv_f32m2(sa, sgl_blend_coeff_m2(bs->src_a, sa, da, sa, da, kc, kc, 1, vl), vl),
        da, sgl_blend_coeff_m2(bs->dst_a, sa, da, sa, da, kc, kc, 1, vl), vl);
}

static __attribute__((noinline)) vuint32m2_t sgl_blend_generic_m2(
        const float *src_soa, vuint32m2_t dst, vfloat32m2_t dth,
        const sgl_blend_state *bs, size_t vl)
{
    const float inv255 = 1.f / 255.f;
    const float kc = bs->color[3];
    vfloat32m2_t sa = __riscv_vle32_v_f32m2(src_soa + 3 * SGL_SIMT_LANES, vl);
    vfloat32m2_t da = sgl_blend_unpack_chan_m2(dst, 24, inv255, vl);

    vfloat32m2_t s = __riscv_vle32_v_f32m2(src_soa + 0 * SGL_SIMT_LANES, vl);
    vfloat32m2_t d = sgl_blend_unpack_chan_m2(dst, 0, inv255, vl);
    vfloat32m2_t c = sgl_blend_combine_m2(bs->eq_rgb,
        __riscv_vfmul_vv_f32m2(s, sgl_blend_coeff_m2(bs->src_rgb, s, d, sa, da, bs->color[0], kc, 0, vl), vl),
        d, sgl_blend_coeff_m2(bs->dst_rgb, s, d, sa, da, bs->color[0], kc, 0, vl), vl);
    vuint32m2_t col = sgl_blend_quant_chan_m2(c, dth, vl);

    s = __riscv_vle32_v_f32m2(src_soa + 1 * SGL_SIMT_LANES, vl);
    d = sgl_blend_unpack_chan_m2(dst, 8, inv255, vl);
    c = sgl_blend_combine_m2(bs->eq_rgb,
        __riscv_vfmul_vv_f32m2(s, sgl_blend_coeff_m2(bs->src_rgb, s, d, sa, da, bs->color[1], kc, 0, vl), vl),
        d, sgl_blend_coeff_m2(bs->dst_rgb, s, d, sa, da, bs->color[1], kc, 0, vl), vl);
    col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_chan_m2(c, dth, vl), 8, vl), vl);

    s = __riscv_vle32_v_f32m2(src_soa + 2 * SGL_SIMT_LANES, vl);
    d = sgl_blend_unpack_chan_m2(dst, 16, inv255, vl);
    c = sgl_blend_combine_m2(bs->eq_rgb,
        __riscv_vfmul_vv_f32m2(s, sgl_blend_coeff_m2(bs->src_rgb, s, d, sa, da, bs->color[2], kc, 0, vl), vl),
        d, sgl_blend_coeff_m2(bs->dst_rgb, s, d, sa, da, bs->color[2], kc, 0, vl), vl);
    col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_chan_m2(c, dth, vl), 16, vl), vl);

    c = sgl_blend_combine_m2(bs->eq_a,
        __riscv_vfmul_vv_f32m2(sa, sgl_blend_coeff_m2(bs->src_a, sa, da, sa, da, kc, kc, 1, vl), vl),
        da, sgl_blend_coeff_m2(bs->dst_a, sa, da, sa, da, kc, kc, 1, vl), vl);
    col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_a_m2(c, vl), 24, vl), vl);

    return col;
}

static inline vuint32m2_t sgl_blend_fast_m2(
        const float *src_soa, vuint32m2_t dst, vfloat32m2_t dth,
        const sgl_blend_state *bs, size_t vl)
{
    int mode = 0;
    if (bs->eq_rgb == GL_FUNC_ADD && bs->eq_a == GL_FUNC_ADD) {
        if (bs->src_rgb == GL_ONE && bs->dst_rgb == GL_ONE) {
            if (bs->src_a == GL_ONE && bs->dst_a == GL_ONE) mode = 1;
            else if (bs->src_a == GL_ZERO && bs->dst_a == GL_ONE) mode = 2;
        } else if (bs->src_rgb == GL_SRC_ALPHA && bs->dst_rgb == GL_ONE_MINUS_SRC_ALPHA &&
                   bs->src_a == GL_SRC_ALPHA && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA) {
            mode = 3;
        } else if (bs->src_rgb == GL_ONE && bs->dst_rgb == GL_ONE_MINUS_SRC_ALPHA &&
                   bs->src_a == GL_ONE && bs->dst_a == GL_ONE_MINUS_SRC_ALPHA) {
            mode = 4;
        } else if ((bs->src_rgb == GL_DST_COLOR && bs->dst_rgb == GL_ZERO &&
                    bs->src_a == GL_DST_COLOR && bs->dst_a == GL_ZERO) ||
                   (bs->src_rgb == GL_ZERO && bs->dst_rgb == GL_SRC_COLOR &&
                    bs->src_a == GL_ZERO && bs->dst_a == GL_SRC_COLOR)) {
            mode = 5;
        } else if (bs->src_rgb == GL_DST_ALPHA && bs->dst_rgb == GL_ONE &&
                   bs->src_a == GL_DST_ALPHA && bs->dst_a == GL_ONE) {
            mode = 6;
        }
    }
    if (!mode)
        return sgl_blend_generic_m2(src_soa, dst, dth, bs, vl);

    const float inv255 = 1.f / 255.f;
    vfloat32m2_t sa = __riscv_vundefined_f32m2();
    vfloat32m2_t factor = __riscv_vundefined_f32m2();
    if (mode == 3 || mode == 4) {
        sa = __riscv_vle32_v_f32m2(src_soa + 3 * SGL_SIMT_LANES, vl);
        factor = __riscv_vfrsub_vf_f32m2(sa, 1.f, vl);
    } else if (mode == 6) {
        factor = sgl_blend_unpack_chan_m2(dst, 24, inv255, vl);
    }

    vuint32m2_t col = __riscv_vundefined_u32m2();
#pragma GCC unroll 1
    for (int ch = 0; ch < 4; ++ch) {
        if (ch == 3 && mode == 2) {
            col = __riscv_vor_vv_u32m2(col, __riscv_vand_vx_u32m2(dst, 0xFF000000u, vl), vl);
            break;
        }
        vfloat32m2_t s = (ch == 3 && (mode == 3 || mode == 4))
            ? sa : __riscv_vle32_v_f32m2(src_soa + ch * SGL_SIMT_LANES, vl);
        vfloat32m2_t d;
        if (ch == 3 && mode == 6) {
            d = factor;
        } else {
            vuint32m2_t u = __riscv_vsrl_vx_u32m2(dst, (size_t)(ch * 8), vl);
            u = __riscv_vand_vx_u32m2(u, 0xFFu, vl);
            d = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(u, vl), inv255, vl);
        }
        vfloat32m2_t c;
        switch (mode) {
        case 1:
        case 2:  c = __riscv_vfadd_vv_f32m2(s, d, vl); break;
        case 3:  c = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(s, sa, vl), d, factor, vl); break;
        case 4:  c = __riscv_vfmacc_vv_f32m2(s, d, factor, vl); break;
        case 5:  c = __riscv_vfmul_vv_f32m2(s, d, vl); break;
        default: c = __riscv_vfmacc_vv_f32m2(d, s, factor, vl); break;
        }
        vuint32m2_t q = (ch == 3) ? sgl_blend_quant_a_m2(c, vl) : sgl_blend_quant_chan_m2(c, dth, vl);
        col = ch ? __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(q, (size_t)(ch * 8), vl), vl) : q;
    }
    return col;
}

static inline vuint32m2_t sgl_blend_sat_add_rgba8_m2_core(
        vuint32m2_t dst, vuint32m2_t src, int add_mode, size_t vl)
{
    vuint32m2_t sum_rb = __riscv_vadd_vv_u32m2(
        __riscv_vand_vx_u32m2(dst, 0x00FF00FFu, vl),
        __riscv_vand_vx_u32m2(src, 0x00FF00FFu, vl), vl);
    vuint32m2_t c_rb = __riscv_vand_vx_u32m2(sum_rb, 0x01000100u, vl);
    vuint32m2_t out_rb = __riscv_vand_vx_u32m2(
        __riscv_vor_vv_u32m2(sum_rb,
            __riscv_vsub_vv_u32m2(c_rb, __riscv_vsrl_vx_u32m2(c_rb, 8, vl), vl), vl),
        0x00FF00FFu, vl);
    if (add_mode == 2) {
        vuint32m2_t sum_ga = __riscv_vadd_vv_u32m2(
            __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0x00FF00FFu, vl),
            __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(src, 8, vl), 0x00FF00FFu, vl), vl);
        vuint32m2_t c_ga = __riscv_vand_vx_u32m2(sum_ga, 0x01000100u, vl);
        vuint32m2_t out_ga = __riscv_vand_vx_u32m2(
            __riscv_vor_vv_u32m2(sum_ga,
                __riscv_vsub_vv_u32m2(c_ga, __riscv_vsrl_vx_u32m2(c_ga, 8, vl), vl), vl),
            0x00FF00FFu, vl);
        return __riscv_vor_vv_u32m2(out_rb, __riscv_vsll_vx_u32m2(out_ga, 8, vl), vl);
    }
    vuint32m2_t sum_g = __riscv_vadd_vv_u32m2(
        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0xFFu, vl),
        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(src, 8, vl), 0xFFu, vl), vl);
    vuint32m2_t c_g = __riscv_vand_vx_u32m2(sum_g, 0x100u, vl);
    vuint32m2_t out_g = __riscv_vand_vx_u32m2(
        __riscv_vor_vv_u32m2(sum_g,
            __riscv_vsub_vv_u32m2(c_g, __riscv_vsrl_vx_u32m2(c_g, 8, vl), vl), vl),
        0xFFu, vl);
    return __riscv_vor_vv_u32m2(
        __riscv_vor_vv_u32m2(out_rb, __riscv_vsll_vx_u32m2(out_g, 8, vl), vl),
        __riscv_vand_vx_u32m2(dst, 0xFF000000u, vl), vl);
}

static __attribute__((noinline)) vuint32m2_t sgl_blend_sat_add_rgba8_m2_tail(
        vuint32m2_t dst, vuint32m2_t src, int add_mode, size_t vl)
{
    return sgl_blend_sat_add_rgba8_m2_core(dst, src, add_mode, vl);
}

static inline vuint32m2_t sgl_blend_sat_add_rgba8_m2(
        vuint32m2_t dst, vuint32m2_t src, int add_mode, size_t vl)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    if (__builtin_expect(vl == vlmax, 1))
        return sgl_blend_sat_add_rgba8_m2_core(dst, src, add_mode, vlmax);
    return sgl_blend_sat_add_rgba8_m2_tail(dst, src, add_mode, vl);
}

static inline vuint32m2_t sgl_blend_add_u8_m2_core(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int add_mode, size_t vl)
{
    vuint32m2_t R = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cr, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t G = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cg, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t B = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cb, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t src_rb = __riscv_vor_vv_u32m2(R, __riscv_vsll_vx_u32m2(B, 16, vl), vl);
    if ((cmask & 7) != 7) {
        uint32_t enable_rb = ((cmask & 1) ? 0x000000FFu : 0u) | ((cmask & 4) ? 0x00FF0000u : 0u);
        src_rb = __riscv_vand_vx_u32m2(src_rb, enable_rb, vl);
        if (!(cmask & 2)) G = __riscv_vmv_v_x_u32m2(0u, vl);
    }
    vuint32m2_t sum_rb = __riscv_vadd_vv_u32m2(__riscv_vand_vx_u32m2(dst, 0x00FF00FFu, vl), src_rb, vl);
    vuint32m2_t c_rb = __riscv_vand_vx_u32m2(sum_rb, 0x01000100u, vl);
    vuint32m2_t out_rb = __riscv_vand_vx_u32m2(
        __riscv_vor_vv_u32m2(sum_rb,
            __riscv_vsub_vv_u32m2(c_rb, __riscv_vsrl_vx_u32m2(c_rb, 8, vl), vl), vl),
        0x00FF00FFu, vl);
    if (add_mode == 2) {
        vuint32m2_t A = (cmask & 8)
            ? __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(
                __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(ca, 0.f, vl), 1.f, vl), 255.f, vl), 0.5f, vl), vl)
            : __riscv_vmv_v_x_u32m2(0u, vl);
        vuint32m2_t src_ga = __riscv_vor_vv_u32m2(G, __riscv_vsll_vx_u32m2(A, 16, vl), vl);
        vuint32m2_t sum_ga = __riscv_vadd_vv_u32m2(
            __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0x00FF00FFu, vl), src_ga, vl);
        vuint32m2_t c_ga = __riscv_vand_vx_u32m2(sum_ga, 0x01000100u, vl);
        vuint32m2_t out_ga = __riscv_vand_vx_u32m2(
            __riscv_vor_vv_u32m2(sum_ga,
                __riscv_vsub_vv_u32m2(c_ga, __riscv_vsrl_vx_u32m2(c_ga, 8, vl), vl), vl),
            0x00FF00FFu, vl);
        return __riscv_vor_vv_u32m2(out_rb, __riscv_vsll_vx_u32m2(out_ga, 8, vl), vl);
    }
    vuint32m2_t sum_g = __riscv_vadd_vv_u32m2(
        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0xFFu, vl), G, vl);
    vuint32m2_t c_g = __riscv_vand_vx_u32m2(sum_g, 0x100u, vl);
    vuint32m2_t out_g = __riscv_vand_vx_u32m2(
        __riscv_vor_vv_u32m2(sum_g,
            __riscv_vsub_vv_u32m2(c_g, __riscv_vsrl_vx_u32m2(c_g, 8, vl), vl), vl),
        0xFFu, vl);
    return __riscv_vor_vv_u32m2(
        __riscv_vor_vv_u32m2(out_rb, __riscv_vsll_vx_u32m2(out_g, 8, vl), vl),
        __riscv_vand_vx_u32m2(dst, 0xFF000000u, vl), vl);
}

static __attribute__((noinline)) vuint32m2_t sgl_blend_add_u8_m2_tail(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int add_mode, size_t vl)
{
    return sgl_blend_add_u8_m2_core(cr, cg, cb, ca, dst, dth, cmask, add_mode, vl);
}

static inline vuint32m2_t sgl_blend_add_u8_m2(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int add_mode, size_t vl)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    if (__builtin_expect(vl == vlmax, 1))
        return sgl_blend_add_u8_m2_core(cr, cg, cb, ca, dst, dth, cmask, add_mode, vlmax);
    return sgl_blend_add_u8_m2_tail(cr, cg, cb, ca, dst, dth, cmask, add_mode, vl);
}

static inline vuint32m2_t sgl_blend_alpha_swar_m2_core(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int swar_mode, size_t vl)
{
    vuint32m2_t R = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cr, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t B = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cb, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t src_rb = __riscv_vor_vv_u32m2(R, __riscv_vsll_vx_u32m2(B, 16, vl), vl);
    vuint32m2_t G = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cg, 0.f, vl), 1.f, vl), 255.f, vl), dth, vl), vl);
    vuint32m2_t sa = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(
        __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(ca, 0.f, vl), 1.f, vl), 255.f, vl), 0.5f, vl), vl);
    vuint32m2_t inv_sa = __riscv_vrsub_vx_u32m2(sa, 255u, vl);

    vuint32m2_t dst_rb = __riscv_vand_vx_u32m2(dst, 0x00FF00FFu, vl);
    vuint32m2_t rb = __riscv_vmacc_vv_u32m2(__riscv_vmul_vv_u32m2(src_rb, sa, vl), dst_rb, inv_sa, vl);
    rb = __riscv_vadd_vx_u32m2(rb, 0x00800080u, vl);
    rb = __riscv_vadd_vv_u32m2(rb, __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(rb, 8, vl), 0x00FF00FFu, vl), vl);
    vuint32m2_t out_rb = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(rb, 8, vl), 0x00FF00FFu, vl);

    vuint32m2_t col;
    if (swar_mode == 2 || swar_mode == 4) {
        vuint32m2_t src_ga = (swar_mode == 2)
            ? __riscv_vor_vv_u32m2(G, __riscv_vsll_vx_u32m2(sa, 16, vl), vl)
            : __riscv_vor_vx_u32m2(G, 0x00FF0000u, vl);
        vuint32m2_t dst_ga = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0x00FF00FFu, vl);
        vuint32m2_t ga = __riscv_vmacc_vv_u32m2(__riscv_vmul_vv_u32m2(src_ga, sa, vl), dst_ga, inv_sa, vl);
        ga = __riscv_vadd_vx_u32m2(ga, 0x00800080u, vl);
        ga = __riscv_vadd_vv_u32m2(ga, __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(ga, 8, vl), 0x00FF00FFu, vl), vl);
        col = __riscv_vor_vv_u32m2(out_rb, __riscv_vand_vx_u32m2(ga, 0xFF00FF00u, vl), vl);
    } else {
        vuint32m2_t dst_g = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(dst, 8, vl), 0xFFu, vl);
        vuint32m2_t g = __riscv_vmacc_vv_u32m2(__riscv_vmul_vv_u32m2(G, sa, vl), dst_g, inv_sa, vl);
        g = __riscv_vadd_vx_u32m2(g, 128u, vl);
        g = __riscv_vadd_vv_u32m2(g, __riscv_vsrl_vx_u32m2(g, 8, vl), vl);
        vuint32m2_t out_a = (swar_mode == 3)
            ? __riscv_vsll_vx_u32m2(sa, 24, vl)
            : __riscv_vand_vx_u32m2(dst, 0xFF000000u, vl);
        col = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(out_rb, __riscv_vand_vx_u32m2(g, 0x0000FF00u, vl), vl),
            out_a, vl);
    }
    if ((cmask & 7) != 7) {
        uint32_t keep = 0;
        if (!(cmask & 1)) keep |= 0x000000FFu;
        if (!(cmask & 2)) keep |= 0x0000FF00u;
        if (!(cmask & 4)) keep |= 0x00FF0000u;
        if (!(cmask & 8)) keep |= 0xFF000000u;
        col = __riscv_vor_vv_u32m2(
            __riscv_vand_vx_u32m2(col, ~keep, vl),
            __riscv_vand_vx_u32m2(dst, keep, vl), vl);
    }
    return col;
}

static __attribute__((noinline)) vuint32m2_t sgl_blend_alpha_swar_m2_tail(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int swar_mode, size_t vl)
{
    return sgl_blend_alpha_swar_m2_core(cr, cg, cb, ca, dst, dth, cmask, swar_mode, vl);
}

static inline vuint32m2_t sgl_blend_alpha_swar_m2(
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        vuint32m2_t dst, vfloat32m2_t dth, int cmask, int swar_mode, size_t vl)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    if (__builtin_expect(vl == vlmax, 1))
        return sgl_blend_alpha_swar_m2_core(cr, cg, cb, ca, dst, dth, cmask, swar_mode, vlmax);
    return sgl_blend_alpha_swar_m2_tail(cr, cg, cb, ca, dst, dth, cmask, swar_mode, vl);
}
#endif /* SGL_RVV */

/* ---- scalar helpers (no libm) ---- */
static inline float fminf_(float a, float b) { return a < b ? a : b; }
static inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static inline float clamp01(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
/* floor-to-int as ONE fcvt.w.s with a static round-down mode. The C fallback is
 * four FP ops (fcvt.w.s rtz, fcvt.s.w, flt.s, feq.s), and under QEMU TCG every
 * scalar FP op is a softfloat helper call: sgl_scanline_span() runs three of
 * these per scanline per triangle. Same result for every in-range input and for
 * NaN (both give INT_MAX); below -2^31 it saturates to INT_MIN where the C form
 * wrapped to INT_MAX. Not volatile, so repeated calls CSE. Needs only F. */
#if defined(__riscv) && defined(__riscv_flen) && __riscv_flen >= 32
static inline int   ifloor(float x) { int i; __asm__("fcvt.w.s %0, %1, rdn" : "=r"(i) : "f"(x)); return i; }
#else
static inline int   ifloor(float x) { int i = (int)x; return (x < 0.f && (float)i != x) ? i - 1 : i; }
#endif
static inline int   iceil(float x)  { return -ifloor(-x); }

/* Ordered (Bayer 4x4) dithering of the final 8-bit colour store. OFF by default so
 * the host conformance tests (which link libbm_sgl and compare exact framebuffer
 * pixels) are unaffected; the bare-metal engine turns it on (sys_dos.cpp). It
 * replaces the round-to-nearest +0.5 quantisation bias with a per-pixel threshold
 * whose MEAN is 0.5 (so overall brightness is unchanged), breaking up 8-bit
 * gradient banding in the light-falloff-lit world. Deterministic in (x,y): [fbhash]
 * stays reproducible, and additive light passes get a FIXED per-pixel bias rather
 * than accumulating random noise. Only the RVV store path consults it; the scalar
 * (#else, host-test) path keeps exact round-to-nearest. */
int sgl_dither_enabled = 0;
int sgl_dither_table_fast = 1;
#if SGL_RVV
static const uint32_t sgl_bayer4[16] = { 0,8,2,10, 12,4,14,6, 3,11,1,9, 15,7,13,5 };
/* Exact binary fractions, repeated so x modulo four selects a contiguous
 * window. Avoid a gather, integer conversion and arithmetic for every store.
 * Larger future vector lengths fall back to the general expression below. */
#define BIAS4(a,b,c,d) ((2*(a)+1)/32.f),((2*(b)+1)/32.f),((2*(c)+1)/32.f),((2*(d)+1)/32.f)
#define BIAS16(a,b,c,d) BIAS4(a,b,c,d),BIAS4(a,b,c,d),BIAS4(a,b,c,d),BIAS4(a,b,c,d)
#define BIAS68(a,b,c,d) BIAS16(a,b,c,d),BIAS16(a,b,c,d),BIAS16(a,b,c,d),BIAS16(a,b,c,d),BIAS4(a,b,c,d)
static const float sgl_bayer_bias[4][68] = {
    {BIAS68(0,8,2,10)}, {BIAS68(12,4,14,6)},
    {BIAS68(3,11,1,9)}, {BIAS68(15,7,13,5)}
};
#undef BIAS68
#undef BIAS16
#undef BIAS4

static const float sgl_lane_f32[64] = {
     0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,  8.f, 9.f,10.f,11.f,12.f,13.f,14.f,15.f,
    16.f,17.f,18.f,19.f,20.f,21.f,22.f,23.f, 24.f,25.f,26.f,27.f,28.f,29.f,30.f,31.f,
    32.f,33.f,34.f,35.f,36.f,37.f,38.f,39.f, 40.f,41.f,42.f,43.f,44.f,45.f,46.f,47.f,
    48.f,49.f,50.f,51.f,52.f,53.f,54.f,55.f, 56.f,57.f,58.f,59.f,60.f,61.f,62.f,63.f
};

/* Load 0..vl-1 lane ramp without letting GCC hoist it across caller-saved
 * shader/flush calls (which turns a cheap vle32 into vs2r/vs8r spills) and
 * compile-time prune the dead vid+vfcvt fallback when fixed VLEN fits <= 64. */
static inline vfloat32m2_t sgl_load_lane_f32_m2(size_t vl)
{
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen / 16) <= 64
    const float *p = sgl_lane_f32;
    __asm__ volatile("" : "+r"(p));
    return __riscv_vle32_v_f32m2(p, vl);
#else
    if (vl <= 64) {
        const float *p = sgl_lane_f32;
        __asm__ volatile("" : "+r"(p));
        return __riscv_vle32_v_f32m2(p, vl);
    }
    return __riscv_vfcvt_f_xu_v_f32m2(__riscv_vid_v_u32m2(vl), vl);
#endif
}

static inline vfloat32m8_t sgl_load_lane_f32_m8(size_t vl)
{
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen / 4) <= 64
    const float *p = sgl_lane_f32;
    __asm__ volatile("" : "+r"(p));
    return __riscv_vle32_v_f32m8(p, vl);
#else
    if (vl <= 64) {
        const float *p = sgl_lane_f32;
        __asm__ volatile("" : "+r"(p));
        return __riscv_vle32_v_f32m8(p, vl);
    }
    return __riscv_vfcvt_f_xu_v_f32m8(__riscv_vid_v_u32m8(vl), vl);
#endif
}
#endif

/* ---- RVV stencil helpers (only instantiated when SGL_RVV) ---- */
/*
 * Vectorised stencil operation.  `mask` selects which bytes to modify;
 * `cur` holds the current (per-pixel) stencil byte, `sf` the stencil face,
 * and `op` one of SGL_STENCIL_{KEEP,REPLACE,INCR,...}.  Returns the updated
 * values after write_mask is applied.
 *
 * Two LMUL versions are provided so the mask type matches the calling loop:
 *   rvv_stencil_op_f16 — for use with e32m2/vbool16_t (SIMT programmable path)
 *   rvv_stencil_op_f16 — for use with e32m2/vbool16_t (fixed-function path)
 */
#if SGL_RVV
static inline vuint8mf2_t rvv_stencil_op_f16(vbool16_t mask, int op, vuint8mf2_t cur,
                                              const sgl_stencil_face *sf, size_t vl)
{
    vuint8mf2_t opval;
    switch (op) {
    case SGL_STENCIL_KEEP:      opval = cur; break;
    case SGL_STENCIL_REPLACE:   opval = __riscv_vmv_v_x_u8mf2(sf->ref, vl); break;
    case SGL_STENCIL_INCR:      opval = __riscv_vsaddu_vx_u8mf2(cur, 1, vl); break;
    case SGL_STENCIL_DECR:      opval = __riscv_vssubu_vx_u8mf2(cur, 1, vl); break;
    case SGL_STENCIL_INCR_WRAP: opval = __riscv_vadd_vx_u8mf2(cur, 1, vl); break;
    case SGL_STENCIL_DECR_WRAP: opval = __riscv_vsub_vx_u8mf2(cur, 1, vl); break;
    case SGL_STENCIL_INVERT:    opval = __riscv_vnot_v_u8mf2(cur, vl); break;
    default:                    opval = cur; break;
    }
    /* e8 lanes: the old `& 255` after the wrap ops and INVERT was a no-op. A
     * full write mask (Doom 3's shadow volumes) needs no merge at all; a partial
     * one uses the scalar ~mask (vand.vx) instead of splat + vnot + vand.vv. */
    if (sf->write_mask == 0xFFu)
        return __riscv_vmerge_vvm_u8mf2(cur, opval, mask, vl);
    vuint8mf2_t keep = __riscv_vand_vx_u8mf2(cur, (uint8_t)~sf->write_mask, vl);
    vuint8mf2_t write = __riscv_vand_vx_u8mf2(opval, (uint8_t)sf->write_mask, vl);
    vuint8mf2_t merged = __riscv_vor_vv_u8mf2(keep, write, vl);
    return __riscv_vmerge_vvm_u8mf2(cur, merged, mask, vl);
}

static inline vuint8m2_t rvv_stencil_op_all_m2(int op, vuint8m2_t cur,
                                                const sgl_stencil_face *sf, size_t vl)
{
    vuint8m2_t opval;
    switch (op) {
    case SGL_STENCIL_KEEP:      return cur;
    case SGL_STENCIL_REPLACE:   opval = __riscv_vmv_v_x_u8m2(sf->ref, vl); break;
    case SGL_STENCIL_INCR:      opval = __riscv_vsaddu_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_DECR:      opval = __riscv_vssubu_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_INCR_WRAP: opval = __riscv_vadd_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_DECR_WRAP: opval = __riscv_vsub_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_INVERT:    opval = __riscv_vnot_v_u8m2(cur, vl); break;
    default:                    return cur;
    }
    if (sf->write_mask == 0xFFu)
        return opval;
    vuint8m2_t keep = __riscv_vand_vx_u8m2(cur, (uint8_t)~sf->write_mask, vl);
    vuint8m2_t write = __riscv_vand_vx_u8m2(opval, (uint8_t)sf->write_mask, vl);
    return __riscv_vor_vv_u8m2(keep, write, vl);
}

static inline vuint8m2_t rvv_stencil_op_f4(vbool4_t mask, int op, vuint8m2_t cur,
                                           const sgl_stencil_face *sf, size_t vl)
{
    vuint8m2_t opval;
    switch (op) {
    case SGL_STENCIL_KEEP:      return cur;
    case SGL_STENCIL_REPLACE:   opval = __riscv_vmv_v_x_u8m2(sf->ref, vl); break;
    case SGL_STENCIL_INCR:      opval = __riscv_vsaddu_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_DECR:      opval = __riscv_vssubu_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_INCR_WRAP: opval = __riscv_vadd_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_DECR_WRAP: opval = __riscv_vsub_vx_u8m2(cur, 1, vl); break;
    case SGL_STENCIL_INVERT:    opval = __riscv_vnot_v_u8m2(cur, vl); break;
    default:                    return cur;
    }
    if (sf->write_mask == 0xFFu)
        return __riscv_vmerge_vvm_u8m2(cur, opval, mask, vl);
    vuint8m2_t keep = __riscv_vand_vx_u8m2(cur, (uint8_t)~sf->write_mask, vl);
    vuint8m2_t write = __riscv_vand_vx_u8m2(opval, (uint8_t)sf->write_mask, vl);
    vuint8m2_t merged = __riscv_vor_vv_u8m2(keep, write, vl);
    return __riscv_vmerge_vvm_u8m2(cur, merged, mask, vl);
}

/* Per-lane quantisation bias for the RGBA8 store at (x..x+vl-1, y). Returns the
 * ordered-dither threshold (mean 0.5) when sgl_dither_enabled, else a 0.5 splat
 * (bit-identical to the previous round-to-nearest). See sgl_dither_enabled. */
static inline vfloat32m2_t sgl_store_bias_m2(int x, int y, size_t vl)
{
    if (!sgl_dither_enabled)
        return __riscv_vfmv_v_f_f32m2(0.5f, vl);
    if (__builtin_expect(sgl_dither_table_fast && vl <= 64, 1))
        return __riscv_vle32_v_f32m2(&sgl_bayer_bias[y & 3][x & 3], vl);
    vuint32m2_t idx = __riscv_vand_vx_u32m2(
        __riscv_vadd_vx_u32m2(__riscv_vid_v_u32m2(vl), (uint32_t)x, vl), 3u, vl);
    idx = __riscv_vadd_vx_u32m2(idx, ((uint32_t)(y & 3)) << 2, vl);
    vuint32m2_t bv = __riscv_vluxei32_v_u32m2(sgl_bayer4, __riscv_vsll_vx_u32m2(idx, 2, vl), vl);
    return __riscv_vfmul_vf_f32m2(
        __riscv_vfadd_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(bv, vl), 0.5f, vl), 1.0f / 16.0f, vl);
}

static inline vfloat32m2_t sgl_store_bias_vlmax_m2(int x, int y)
{
    const size_t vl = SGL_VLMAX_E32M2;
    if (!sgl_dither_enabled)
        return __riscv_vfmv_v_f_f32m2(0.5f, vl);
    if (__builtin_expect(sgl_dither_table_fast, 1))
        return __riscv_vle32_v_f32m2(&sgl_bayer_bias[y & 3][x & 3], vl);
    return sgl_store_bias_m2(x, y, vl);
}

#endif

/* Pack a fragment to RGBA8 (0xAABBGGRR). Alpha is the real (clamped) src alpha
 * (C5): exact for opaque BLEND_NONE writes; for blended writes it is the src
 * alpha (alpha-blend factors are deferred to C2). cmask's alpha bit (0x8) gates
 * whether this alpha actually reaches the framebuffer at the store sites. */
static inline uint32_t pack_rgba(float r, float g, float b, float a)
{
    uint32_t R = (uint32_t)(clamp01(r) * 255.f + 0.5f);
    uint32_t G = (uint32_t)(clamp01(g) * 255.f + 0.5f);
    uint32_t B = (uint32_t)(clamp01(b) * 255.f + 0.5f);
    uint32_t A = (uint32_t)(clamp01(a) * 255.f + 0.5f);
    return R | (G << 8) | (B << 16) | (A << 24);
}

static float sgl_wrap_coord(float x, int mode)
{
    if (mode == SGL_WRAP_REPEAT) x -= (float)ifloor(x);
    if (mode == SGL_WRAP_MIRROR) {
        float half = x * 0.5f;
        x = 2.f * (half - (float)ifloor(half));
        if (x > 1.f) x = 2.f - x;
    }
    return clamp01(x);
}

static int sgl_bilinear_index(int x, int n, int repeat)
{
    if (x < 0) return repeat ? n - 1 : 0;
    if (x >= n) return repeat ? 0 : n - 1;
    return x;
}

static inline uint32_t sgl_tex_fetch(const sgl_tex *t, int x, int y)
{
    return t->texels[t->microtile ? sgl_tex_microtile_index(t->w, x, y)
                                  : (size_t)y * (size_t)t->w + (size_t)x];
}

/* Scalar sampling without derivatives uses level zero. */
void sgl_sample(const sgl_tex *t, float u, float v, float out[4])
{
    int wrap_s = sgl_wrap_axis(t->wrap, 0), wrap_t = sgl_wrap_axis(t->wrap, 2);
    int explicit_wrap = t->wrap & SGL_WRAP_EXPLICIT;
    u = sgl_wrap_coord(u, wrap_s);
    v = sgl_wrap_coord(v, wrap_t);
    int linear = t->mag_filter ? t->mag_filter == 2 : t->min_filter == 1;

    if (linear && t->is_depth != SGL_TEX_DEPTH_BITS) {
        float fx = u * (float)t->w - 0.5f, fy = v * (float)t->h - 0.5f;
        int x0 = ifloor(fx), y0 = ifloor(fy);
        float dx = fx - (float)x0, dy = fy - (float)y0;
        int x1 = x0 + 1, y1 = y0 + 1;
        x0 = sgl_bilinear_index(x0, t->w, explicit_wrap && wrap_s == SGL_WRAP_REPEAT);
        x1 = sgl_bilinear_index(x1, t->w, explicit_wrap && wrap_s == SGL_WRAP_REPEAT);
        y0 = sgl_bilinear_index(y0, t->h, explicit_wrap && wrap_t == SGL_WRAP_REPEAT);
        y1 = sgl_bilinear_index(y1, t->h, explicit_wrap && wrap_t == SGL_WRAP_REPEAT);
        if (t->is_depth == SGL_TEX_DEPTH_FLOAT) {
            const float *depth = sgl_texture_depth(t);
            size_t row0 = (size_t)(t->h - 1 - y0) * t->w;
            size_t row1 = (size_t)(t->h - 1 - y1) * t->w;
            float a = depth[row0 + x0], b = depth[row0 + x1];
            float c = depth[row1 + x0], d = depth[row1 + x1];
            float bottom = a + (b - a) * dx, top = c + (d - c) * dx;
            out[0] = out[1] = out[2] = bottom + (top - bottom) * dy;
            out[3] = 1.f;
            return;
        }
        uint32_t c00 = sgl_tex_fetch(t, x0, y0), c10 = sgl_tex_fetch(t, x1, y0);
        uint32_t c01 = sgl_tex_fetch(t, x0, y1), c11 = sgl_tex_fetch(t, x1, y1);
        for (int k = 0; k < 4; ++k) {
            float a = (float)((c00 >> (k * 8)) & 0xFF), b = (float)((c10 >> (k * 8)) & 0xFF);
            float c = (float)((c01 >> (k * 8)) & 0xFF), d = (float)((c11 >> (k * 8)) & 0xFF);
            float top = a + (b - a) * dx, bot = c + (d - c) * dx;
            out[k] = (top + (bot - top) * dy) / 255.f;
        }
    } else {                                        /* nearest */
        int x = (int)(u * (float)t->w); if (x > t->w - 1) x = t->w - 1; if (x < 0) x = 0;
        int y = (int)(v * (float)t->h); if (y > t->h - 1) y = t->h - 1; if (y < 0) y = 0;
        if (t->is_depth) {
            float d;
            if (t->is_depth == SGL_TEX_DEPTH_FLOAT)
                d = sgl_texture_depth(t)[(size_t)(t->h - 1 - y) * t->w + x];
            else memcpy(&d, &t->texels[y * t->w + x], sizeof d);
            out[0] = out[1] = out[2] = d;
            out[3] = 1.0f;
            return;
        }
        uint32_t c = sgl_tex_fetch(t, x, y);
        for (int k = 0; k < 4; ++k) out[k] = (float)((c >> (k * 8)) & 0xFF) / 255.f;
    }
}

/* DIAG: triangles handed to the rasteriser since last reset (both fixed +
 * programmable paths), and the subset whose clamped bounding box is non-empty
 * (i.e. actually land in the viewport after projection). dos_gl_present reads +
 * clears these per frame. onscreen≈0 with tris large => geometry projected
 * off-screen (transposed projection / bad viewport); onscreen large with
 * nonblack==0 => depth-reject or shaded-black. */
volatile unsigned long sgl_dbg_tris = 0;
volatile unsigned long sgl_dbg_tris_onscreen = 0;
volatile unsigned long sgl_dbg_tris_hiz_culled = 0;
volatile unsigned long sgl_dbg_tris_stile_culled = 0;
volatile unsigned long sgl_dbg_tris_ztile_culled = 0;
volatile unsigned long sgl_dbg_frag_zpass = 0;
volatile unsigned long sgl_dbg_frag_cmask0 = 0;
volatile unsigned long sgl_dbg_frag_shaded = 0;
volatile unsigned long sgl_dbg_frag_shader_nonzero = 0;
volatile unsigned long sgl_dbg_frag_store = 0;
volatile unsigned long sgl_dbg_frag_store_nonzero = 0;
/* DIAG: opaque-overwrite stores (blend==NONE) and the subset that write BLACK.
 * If ow_black is large (≈ screen-fulls) on a lit frame, a late opaque pass is
 * painting black over the computed scene (store_nz high yet nonblack==0). */
volatile unsigned long sgl_dbg_frag_ow = 0;
volatile unsigned long sgl_dbg_frag_ow_black = 0;

/* glPolygonOffset window-depth bias for one polygon (GL_POLYGON_OFFSET_FILL):
 *   offset = factor * maxDepthSlope + units * r
 * maxDepthSlope = max(|dz/dx|, |dz/dy|). Window depth is screen-space linear, so
 * the slope is constant per triangle; callers add the returned offset to each
 * vertex z (cheaper than per-pixel, and applies to both depth test and write).
 * Depth is float in [0,1]; r = 2^-23 is ~one mantissa step near z=1 (the
 * smallest resolvable difference for this buffer; tunable). Returns 0 when
 * disabled, so the non-offset path stays bit-exact (z + 0.0). */
#define SGL_POLY_OFFSET_R (1.0f / 8388608.0f)   /* 2^-23 */

static inline float sgl_poly_offset_z(const sgl_drawstate *st, float invArea,
    float ax, float ay, float az, float bx, float by, float bz, float cx, float cy, float cz)
{
    if (!st->poly_off_on) return 0.f;
    float dzdx = ((bz - az) * (cy - ay) - (cz - az) * (by - ay)) * invArea;
    float dzdy = ((bx - ax) * (cz - az) - (cx - ax) * (bz - az)) * invArea;
    float adx = dzdx < 0.f ? -dzdx : dzdx;
    float ady = dzdy < 0.f ? -dzdy : dzdy;
    float slope = adx > ady ? adx : ady;
    return st->poly_off_factor * slope + st->poly_off_units * SGL_POLY_OFFSET_R;
}

/* ===================================================================== *
 * Hart-local 9 KB L1 Tile Buffer (4 KB color + 4 KB depth + 1 KB stencil)
 * for 64x16 tiles in fb_tile_emit. Storage lives in .bss (per-hart slot,
 * 64-byte aligned, zero TLS bloat) while TLS holds only the 64-byte ctx.
 * ===================================================================== */
typedef struct {
    alignas(64) uint32_t color[64 * 16];
    alignas(64) float    depth[64 * 16];
    alignas(64) uint8_t  stencil[64 * 16];
} sgl_tilebuf_storage;

typedef struct {
    sgl_framebuffer *fb;
    uint32_t *color;
    float    *depth;
    uint8_t  *stencil;
    int       active;
    int       cx0, cy0, cx1, cy1;
    uint8_t   color_loaded, depth_loaded, stencil_loaded;
    uint8_t   color_dirty,  depth_dirty,  stencil_dirty;
} sgl_tilebuf_ctx;

static alignas(64) sgl_tilebuf_storage g_tilebuf_pool[SGL_MT_MAXHARTS];
static SG_FRAG_TLS sgl_tilebuf_ctx     g_tilebuf;

static __attribute__((noinline)) void sgl_tilebuf_load_u32(
    uint32_t *dst, const uint32_t *src, int stride, int cx0, int cy0, int tw, int th)
{
#if SGL_RVV
    if (tw == 64) {
        const size_t vlmax = __riscv_vsetvlmax_e32m8();
        if (vlmax == 64) {
            for (int ry = 0; ry < th; ++ry) {
                const uint32_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                uint32_t *drow = dst + ((size_t)ry << 6);
                __riscv_vse32_v_u32m8(drow, __riscv_vle32_v_u32m8(srow, vlmax), vlmax);
            }
            return;
        }
        if (vlmax == 32) {
            for (int ry = 0; ry < th; ++ry) {
                const uint32_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                uint32_t *drow = dst + ((size_t)ry << 6);
                __riscv_vse32_v_u32m8(drow,      __riscv_vle32_v_u32m8(srow,      vlmax), vlmax);
                __riscv_vse32_v_u32m8(drow + 32, __riscv_vle32_v_u32m8(srow + 32, vlmax), vlmax);
            }
            return;
        }
    }
    for (int ry = 0; ry < th; ++ry) {
        const uint32_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        uint32_t *drow = dst + ((size_t)ry << 6);
        for (size_t off = 0; off < (size_t)tw; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)tw - off);
            __riscv_vse32_v_u32m8(drow + off, __riscv_vle32_v_u32m8(srow + off, vl), vl);
            off += vl;
        }
    }
#else
    for (int ry = 0; ry < th; ++ry) {
        const uint32_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        memcpy(dst + ((size_t)ry << 6), srow, (size_t)tw * sizeof(uint32_t));
    }
#endif
}

static __attribute__((noinline)) void sgl_tilebuf_store_u32(
    uint32_t *dst, const uint32_t *src, int stride, int cx0, int cy0, int tw, int th)
{
#if SGL_RVV
    if (tw == 64) {
        const size_t vlmax = __riscv_vsetvlmax_e32m8();
        if (vlmax == 64) {
            for (int ry = 0; ry < th; ++ry) {
                uint32_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                const uint32_t *srow = src + ((size_t)ry << 6);
                __riscv_vse32_v_u32m8(drow, __riscv_vle32_v_u32m8(srow, vlmax), vlmax);
            }
            return;
        }
        if (vlmax == 32) {
            for (int ry = 0; ry < th; ++ry) {
                uint32_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                const uint32_t *srow = src + ((size_t)ry << 6);
                __riscv_vse32_v_u32m8(drow,      __riscv_vle32_v_u32m8(srow,      vlmax), vlmax);
                __riscv_vse32_v_u32m8(drow + 32, __riscv_vle32_v_u32m8(srow + 32, vlmax), vlmax);
            }
            return;
        }
    }
    for (int ry = 0; ry < th; ++ry) {
        uint32_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        const uint32_t *srow = src + ((size_t)ry << 6);
        for (size_t off = 0; off < (size_t)tw; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)tw - off);
            __riscv_vse32_v_u32m8(drow + off, __riscv_vle32_v_u32m8(srow + off, vl), vl);
            off += vl;
        }
    }
#else
    for (int ry = 0; ry < th; ++ry) {
        uint32_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        memcpy(drow, src + ((size_t)ry << 6), (size_t)tw * sizeof(uint32_t));
    }
#endif
}

static __attribute__((noinline)) void sgl_tilebuf_load_u8(
    uint8_t *dst, const uint8_t *src, int stride, int cx0, int cy0, int tw, int th)
{
#if SGL_RVV
    if (tw == 64) {
        if (__riscv_vsetvlmax_e8m2() == 64) {
            const size_t vlmax = __riscv_vsetvlmax_e8m2();
            for (int ry = 0; ry < th; ++ry) {
                const uint8_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                uint8_t *drow = dst + ((size_t)ry << 6);
                __riscv_vse8_v_u8m2(drow, __riscv_vle8_v_u8m2(srow, vlmax), vlmax);
            }
            return;
        }
        if (__riscv_vsetvlmax_e8m4() == 64) {
            const size_t vlmax = __riscv_vsetvlmax_e8m4();
            for (int ry = 0; ry < th; ++ry) {
                const uint8_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                uint8_t *drow = dst + ((size_t)ry << 6);
                __riscv_vse8_v_u8m4(drow, __riscv_vle8_v_u8m4(srow, vlmax), vlmax);
            }
            return;
        }
    }
    for (int ry = 0; ry < th; ++ry) {
        const uint8_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        uint8_t *drow = dst + ((size_t)ry << 6);
        for (size_t off = 0; off < (size_t)tw; ) {
            size_t vl = __riscv_vsetvl_e8m4((size_t)tw - off);
            __riscv_vse8_v_u8m4(drow + off, __riscv_vle8_v_u8m4(srow + off, vl), vl);
            off += vl;
        }
    }
#else
    for (int ry = 0; ry < th; ++ry) {
        const uint8_t *srow = src + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        memcpy(dst + ((size_t)ry << 6), srow, (size_t)tw);
    }
#endif
}

static __attribute__((noinline)) void sgl_tilebuf_store_u8(
    uint8_t *dst, const uint8_t *src, int stride, int cx0, int cy0, int tw, int th)
{
#if SGL_RVV
    if (tw == 64) {
        if (__riscv_vsetvlmax_e8m2() == 64) {
            const size_t vlmax = __riscv_vsetvlmax_e8m2();
            for (int ry = 0; ry < th; ++ry) {
                uint8_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                const uint8_t *srow = src + ((size_t)ry << 6);
                __riscv_vse8_v_u8m2(drow, __riscv_vle8_v_u8m2(srow, vlmax), vlmax);
            }
            return;
        }
        if (__riscv_vsetvlmax_e8m4() == 64) {
            const size_t vlmax = __riscv_vsetvlmax_e8m4();
            for (int ry = 0; ry < th; ++ry) {
                uint8_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
                const uint8_t *srow = src + ((size_t)ry << 6);
                __riscv_vse8_v_u8m4(drow, __riscv_vle8_v_u8m4(srow, vlmax), vlmax);
            }
            return;
        }
    }
    for (int ry = 0; ry < th; ++ry) {
        uint8_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        const uint8_t *srow = src + ((size_t)ry << 6);
        for (size_t off = 0; off < (size_t)tw; ) {
            size_t vl = __riscv_vsetvl_e8m4((size_t)tw - off);
            __riscv_vse8_v_u8m4(drow + off, __riscv_vle8_v_u8m4(srow + off, vl), vl);
            off += vl;
        }
    }
#else
    for (int ry = 0; ry < th; ++ry) {
        uint8_t *drow = dst + (size_t)(cy0 + ry) * (size_t)stride + (size_t)cx0;
        memcpy(drow, src + ((size_t)ry << 6), (size_t)tw);
    }
#endif
}

static __attribute__((noinline)) void sgl_tilebuf_fill_u32_full(uint32_t *dst, uint32_t val, int th)
{
    size_t n = (size_t)th << 6;
#if SGL_RVV
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    if (__builtin_expect(vlmax == 64 || vlmax == 32, 1)) {
        vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, __riscv_vsetvlmax_e32m8());
        for (size_t i = 0; i < n; i += vlmax)
            __riscv_vse32_v_u32m8(dst + i, cv, __riscv_vsetvlmax_e32m8());
        return;
    }
    vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, vlmax);
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        __riscv_vse32_v_u32m8(dst + i, cv, vl);
        i += vl;
    }
#else
    for (size_t i = 0; i < n; ++i) dst[i] = val;
#endif
}

static __attribute__((noinline)) void sgl_tilebuf_fill_u8_full(uint8_t *dst, uint8_t val, int th)
{
    size_t n = (size_t)th << 6;
#if SGL_RVV
    const size_t vlmax = __riscv_vsetvlmax_e8m8();
    if (__builtin_expect((n & (vlmax - 1u)) == 0u, 1)) {
        vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, __riscv_vsetvlmax_e8m8());
        for (size_t i = 0; i < n; i += vlmax)
            __riscv_vse8_v_u8m8(dst + i, sv, __riscv_vsetvlmax_e8m8());
        return;
    }
    if (__riscv_vsetvlmax_e8m2() == 64) {
        vuint8m2_t sv = __riscv_vmv_v_x_u8m2(val, __riscv_vsetvlmax_e8m2());
        for (size_t i = 0; i < n; i += 64)
            __riscv_vse8_v_u8m2(dst + i, sv, __riscv_vsetvlmax_e8m2());
        return;
    }
    if (__riscv_vsetvlmax_e8m4() == 64) {
        vuint8m4_t sv = __riscv_vmv_v_x_u8m4(val, __riscv_vsetvlmax_e8m4());
        for (size_t i = 0; i < n; i += 64)
            __riscv_vse8_v_u8m4(dst + i, sv, __riscv_vsetvlmax_e8m4());
        return;
    }
    vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, vlmax);
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        __riscv_vse8_v_u8m8(dst + i, sv, vl);
        i += vl;
    }
#else
    memset(dst, val, n);
#endif
}

void sgl_tilebuf_begin(sgl_framebuffer *fb, int worker, int cx0, int cy0, int cx1, int cy1)
{
    sgl_tilebuf_ctx *tb = &g_tilebuf;
    if (!sgl_tilebuf_enabled || !fb || worker < 0 || worker >= SGL_MT_MAXHARTS ||
        cx1 <= cx0 || cy1 <= cy0 || (cx1 - cx0) > 64 || (cy1 - cy0) > 16) {
        tb->active = 0;
        return;
    }
    sgl_tilebuf_storage *st = &g_tilebuf_pool[worker];
    tb->fb = fb;
    tb->color = fb->color ? st->color : NULL;
    tb->depth = fb->depth ? st->depth : NULL;
    tb->stencil = fb->stencil ? st->stencil : NULL;
    tb->cx0 = cx0; tb->cy0 = cy0;
    tb->cx1 = cx1; tb->cy1 = cy1;
    tb->color_loaded = tb->depth_loaded = tb->stencil_loaded = 0u;
    tb->color_dirty  = tb->depth_dirty  = tb->stencil_dirty  = 0u;
    tb->active = 1;
}

int sgl_tilebuf_active(const sgl_framebuffer *fb)
{
    return g_tilebuf.active && g_tilebuf.fb == fb;
}

void sgl_tilebuf_prepare(const sgl_drawstate *st)
{
    sgl_tilebuf_ctx *tb = &g_tilebuf;
    if (!tb->active) return;
    sgl_framebuffer *fb = tb->fb;
    int tw = tb->cx1 - tb->cx0, th = tb->cy1 - tb->cy0;
    if ((st->depth_test || st->depth_bounds_on) && tb->depth && !tb->depth_loaded) {
        sgl_tilebuf_load_u32((uint32_t *)(void *)tb->depth, (const uint32_t *)(const void *)fb->depth,
                             fb->w, tb->cx0, tb->cy0, tw, th);
        tb->depth_loaded = 1u;
    }
    if (st->stencil_test && tb->stencil && !tb->stencil_loaded) {
        sgl_tilebuf_load_u8(tb->stencil, fb->stencil, fb->w, tb->cx0, tb->cy0, tw, th);
        tb->stencil_loaded = 1u;
    }
    if (st->color_mask && tb->color && !tb->color_loaded) {
        sgl_tilebuf_load_u32(tb->color, fb->color, fb->w, tb->cx0, tb->cy0, tw, th);
        tb->color_loaded = 1u;
    }
}

/* Cold partial-rect or channel-masked tilebuf clear (factored out of
 * sgl_tilebuf_clear so full-tile clears have 0 vdyn, 0 SLP bloat, and O(1)
 * summary tile updates). */
#if SGL_RVV
static __attribute__((noinline)) void sgl_tilebuf_fill_u32_rect_tail(
    uint32_t *base, size_t rem, int ch, uint32_t val, uint32_t keep)
{
    size_t vl = __riscv_vsetvl_e32m8(rem);
    vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, vl);
    if (keep == 0u) {
        for (int ry = 0; ry < ch; ++ry, base += 64u)
            __riscv_vse32_v_u32m8(base, cv, vl);
    } else {
        for (int ry = 0; ry < ch; ++ry, base += 64u) {
            vuint32m8_t v = __riscv_vor_vv_u32m8(cv,
                __riscv_vand_vx_u32m8(__riscv_vle32_v_u32m8(base, vl), keep, vl), vl);
            __riscv_vse32_v_u32m8(base, v, vl);
        }
    }
}

static __attribute__((noinline)) void sgl_tilebuf_fill_u32_rect(
    uint32_t *base, size_t cw, int ch, uint32_t val, uint32_t keep)
{
    size_t rem = cw % SGL_VLMAX_E32M8;
    size_t full = cw - rem;
    if (full > 0) {
        uint32_t *p = base;
        vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, __riscv_vsetvlmax_e32m8());
        if (keep == 0u) {
            for (int ry = 0; ry < ch; ++ry, p += 64u)
                for (size_t x = 0; x < full; x += SGL_VLMAX_E32M8)
                    __riscv_vse32_v_u32m8(p + x, cv, __riscv_vsetvlmax_e32m8());
        } else {
            for (int ry = 0; ry < ch; ++ry, p += 64u)
                for (size_t x = 0; x < full; x += SGL_VLMAX_E32M8) {
                    vuint32m8_t v = __riscv_vor_vv_u32m8(cv,
                        __riscv_vand_vx_u32m8(__riscv_vle32_v_u32m8(p + x, __riscv_vsetvlmax_e32m8()),
                                              keep, __riscv_vsetvlmax_e32m8()),
                        __riscv_vsetvlmax_e32m8());
                    __riscv_vse32_v_u32m8(p + x, v, __riscv_vsetvlmax_e32m8());
                }
        }
    }
    if (rem > 0) sgl_tilebuf_fill_u32_rect_tail(base + full, rem, ch, val, keep);
}

static __attribute__((noinline)) void sgl_tilebuf_fill_u8_rect(
    uint8_t *base, size_t cw, int ch, uint8_t val, uint8_t keep)
{
    /* Tile width cw <= 64 <= vlmax_e8m8 (128 at VLEN=128, 256 at VLEN=256). */
    size_t vl = __riscv_vsetvl_e8m8(cw);
    vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, vl);
    if (keep == 0u) {
        for (int ry = 0; ry < ch; ++ry, base += 64u)
            __riscv_vse8_v_u8m8(base, sv, vl);
    } else {
        for (int ry = 0; ry < ch; ++ry, base += 64u) {
            vuint8m8_t v = __riscv_vor_vv_u8m8(sv,
                __riscv_vand_vx_u8m8(__riscv_vle8_v_u8m8(base, vl), keep, vl), vl);
            __riscv_vse8_v_u8m8(base, v, vl);
        }
    }
}
#endif

static __attribute__((noinline)) void sgl_tilebuf_clear_partial(
    sgl_tilebuf_ctx *tb, unsigned mask, int x0, int y0, int x1, int y1,
    uint32_t color, uint32_t color_write,
    float depth, uint8_t stencil, uint8_t stencil_write)
{
    sgl_framebuffer *fb = tb->fb;
    const int tw = tb->cx1 - tb->cx0, th = tb->cy1 - tb->cy0;
    const int full = (x0 <= tb->cx0 && x1 >= tb->cx1 && y0 <= tb->cy0 && y1 >= tb->cy1);
    const int lx0 = x0 - tb->cx0, ly0 = y0 - tb->cy0;
    const int cw = x1 - x0, ch = y1 - y0;

    if ((mask & GL_COLOR_BUFFER_BIT) && tb->color) {
        if (full && color_write == ~0u) {
            sgl_tilebuf_fill_u32_full(tb->color, color, th);
            tb->color_loaded = 1u;
        } else {
            if (!tb->color_loaded) {
                sgl_tilebuf_load_u32(tb->color, fb->color, fb->w, tb->cx0, tb->cy0, tw, th);
                tb->color_loaded = 1u;
            }
            uint32_t cval = color & color_write, keep = ~color_write;
#if SGL_RVV
            sgl_tilebuf_fill_u32_rect(tb->color + ((size_t)ly0 << 6) + (size_t)lx0,
                                      (size_t)cw, ch, cval, keep);
#else
            for (int ry = 0; ry < ch; ++ry) {
                uint32_t *row = tb->color + ((size_t)(ly0 + ry) << 6) + (size_t)lx0;
                if (color_write == ~0u) {
                    for (int rx = 0; rx < cw; ++rx) row[rx] = color;
                } else {
                    for (int rx = 0; rx < cw; ++rx) row[rx] = (row[rx] & keep) | cval;
                }
            }
#endif
        }
        tb->color_dirty = 1u;
    }
    if ((mask & GL_DEPTH_BUFFER_BIT) && tb->depth) {
        uint32_t dbits;
        memcpy(&dbits, &depth, sizeof(dbits));
        if (full) {
            sgl_tilebuf_fill_u32_full((uint32_t *)(void *)tb->depth, dbits, th);
            tb->depth_loaded = 1u;
        } else {
            if (!tb->depth_loaded) {
                sgl_tilebuf_load_u32((uint32_t *)(void *)tb->depth, (const uint32_t *)(const void *)fb->depth,
                                     fb->w, tb->cx0, tb->cy0, tw, th);
                tb->depth_loaded = 1u;
            }
#if SGL_RVV
            sgl_tilebuf_fill_u32_rect(
                (uint32_t *)(void *)(tb->depth + ((size_t)ly0 << 6) + (size_t)lx0),
                (size_t)cw, ch, dbits, 0u);
#else
            for (int ry = 0; ry < ch; ++ry) {
                float *row = tb->depth + ((size_t)(ly0 + ry) << 6) + (size_t)lx0;
                for (int rx = 0; rx < cw; ++rx) row[rx] = depth;
            }
#endif
        }
        tb->depth_dirty = 1u;
        if (fb->depth_tiles) {
            int tx0 = x0 >> SGL_ZTILE_W_SHIFT, tx1 = (x1 - 1) >> SGL_ZTILE_W_SHIFT;
            int ty0 = y0 >> SGL_ZTILE_H_SHIFT, ty1 = (y1 - 1) >> SGL_ZTILE_H_SHIFT;
            for (int ty = ty0; ty <= ty1; ++ty) {
                int py0 = ty << SGL_ZTILE_H_SHIFT;
                int py1 = py0 + SGL_ZTILE_H; if (py1 > fb->h) py1 = fb->h;
                int full_y = (y0 <= py0 && y1 >= py1);
                float *trow = fb->depth_tiles + (size_t)ty * (size_t)fb->depth_tiles_w * 2u;
                for (int tx = tx0; tx <= tx1; ++tx) {
                    int px0 = tx << SGL_ZTILE_W_SHIFT;
                    int px1 = px0 + SGL_ZTILE_W; if (px1 > fb->w) px1 = fb->w;
                    float *entry = trow + (size_t)tx * 2u;
                    if (full_y && x0 <= px0 && x1 >= px1) {
                        entry[0] = depth; entry[1] = depth;
                    } else if (entry[0] != SGL_ZTILE_UNTRACKED_LO || entry[1] != SGL_ZTILE_UNTRACKED_HI) {
                        entry[0] = SGL_ZTILE_DIRTY_LO; entry[1] = SGL_ZTILE_DIRTY_HI;
                    }
                }
            }
        }
    }
    if ((mask & GL_STENCIL_BUFFER_BIT) && tb->stencil) {
        if (full && stencil_write == 0xFFu) {
            sgl_tilebuf_fill_u8_full(tb->stencil, stencil, th);
            tb->stencil_loaded = 1u;
        } else {
            if (!tb->stencil_loaded) {
                sgl_tilebuf_load_u8(tb->stencil, fb->stencil, fb->w, tb->cx0, tb->cy0, tw, th);
                tb->stencil_loaded = 1u;
            }
            uint8_t sval = (uint8_t)(stencil & stencil_write), keep = (uint8_t)(~stencil_write);
#if SGL_RVV
            sgl_tilebuf_fill_u8_rect(tb->stencil + ((size_t)ly0 << 6) + (size_t)lx0,
                                     (size_t)cw, ch, sval, keep);
#else
            for (int ry = 0; ry < ch; ++ry) {
                uint8_t *row = tb->stencil + ((size_t)(ly0 + ry) << 6) + (size_t)lx0;
                if (stencil_write == 0xFFu) {
                    memset(row, stencil, (size_t)cw);
                } else {
                    for (int rx = 0; rx < cw; ++rx) row[rx] = (uint8_t)((row[rx] & keep) | sval);
                }
            }
#endif
        }
        tb->stencil_dirty = 1u;
        if (fb->stencil_tiles) {
            int tx0 = x0 >> SGL_STILE_W_SHIFT, tx1 = (x1 - 1) >> SGL_STILE_W_SHIFT;
            int ty0 = y0 >> SGL_STILE_H_SHIFT, ty1 = (y1 - 1) >> SGL_STILE_H_SHIFT;
            uint16_t uniform = SGL_STILE_PACK(stencil, stencil);
            for (int ty = ty0; ty <= ty1; ++ty) {
                int py0 = ty << SGL_STILE_H_SHIFT;
                int py1 = py0 + SGL_STILE_H; if (py1 > fb->h) py1 = fb->h;
                int full_y = (y0 <= py0 && y1 >= py1);
                uint16_t *trow = fb->stencil_tiles + ty * fb->stencil_tiles_w;
                for (int tx = tx0; tx <= tx1; ++tx) {
                    int px0 = tx << SGL_STILE_W_SHIFT;
                    int px1 = px0 + SGL_STILE_W; if (px1 > fb->w) px1 = fb->w;
                    if (stencil_write == 0xFFu && full_y && x0 <= px0 && x1 >= px1)
                        trow[tx] = uniform;
                    else if (trow[tx] != SGL_STILE_UNKNOWN)
                        trow[tx] = SGL_STILE_DIRTY;
                }
            }
        }
    }
    sgl_subhi_on_clear(fb, mask, x0, y0, x1, y1, depth, stencil, stencil_write);
}

#if SGL_RVV
SGL_RVV_NO_SLP
#endif
void sgl_tilebuf_clear(unsigned mask, int x0, int y0, int x1, int y1,
                       uint32_t color, uint32_t color_write,
                       float depth, uint8_t stencil, uint8_t stencil_write)
{
    sgl_tilebuf_ctx *tb = &g_tilebuf;
    if (!tb->active) return;
    if (x0 < tb->cx0) x0 = tb->cx0;
    if (y0 < tb->cy0) y0 = tb->cy0;
    if (x1 > tb->cx1) x1 = tb->cx1;
    if (y1 > tb->cy1) y1 = tb->cy1;
    if (x0 >= x1 || y0 >= y1) return;

    const int full = (x0 <= tb->cx0 && x1 >= tb->cx1 && y0 <= tb->cy0 && y1 >= tb->cy1);
    const int fast_aligned = full &&
        (!(mask & GL_COLOR_BUFFER_BIT) || color_write == ~0u) &&
        (!(mask & GL_STENCIL_BUFFER_BIT) || stencil_write == 0xFFu) &&
        ((tb->cx0 & (SGL_ZTILE_W - 1)) == 0) &&
        ((tb->cy0 & (SGL_ZTILE_H - 1)) == 0);
    if (__builtin_expect(!fast_aligned, 0)) {
        sgl_tilebuf_clear_partial(tb, mask, x0, y0, x1, y1,
                                  color, color_write, depth, stencil, stencil_write);
        return;
    }

    sgl_framebuffer *fb = tb->fb;
    const int th = tb->cy1 - tb->cy0;
    const int tx = tb->cx0 >> SGL_ZTILE_W_SHIFT;
    const int ty = tb->cy0 >> SGL_ZTILE_H_SHIFT;
    const int px1 = tb->cx0 + SGL_ZTILE_W;
    const int py1 = tb->cy0 + SGL_ZTILE_H;
    const int full_summary = (x1 >= (px1 > fb->w ? fb->w : px1)) &&
                             (y1 >= (py1 > fb->h ? fb->h : py1));

    if ((mask & GL_COLOR_BUFFER_BIT) && tb->color) {
        sgl_tilebuf_fill_u32_full(tb->color, color, th);
        tb->color_loaded = 1u;
        tb->color_dirty = 1u;
    }
    if ((mask & GL_DEPTH_BUFFER_BIT) && tb->depth) {
        uint32_t dbits;
        memcpy(&dbits, &depth, sizeof(dbits));
        sgl_tilebuf_fill_u32_full((uint32_t *)(void *)tb->depth, dbits, th);
        tb->depth_loaded = 1u;
        tb->depth_dirty = 1u;
        if (fb->depth_tiles) {
            float *entry = fb->depth_tiles + ((size_t)ty * (size_t)fb->depth_tiles_w + (size_t)tx) * 2u;
            if (full_summary) {
                entry[0] = depth; entry[1] = depth;
            } else if (entry[0] != SGL_ZTILE_UNTRACKED_LO || entry[1] != SGL_ZTILE_UNTRACKED_HI) {
                entry[0] = SGL_ZTILE_DIRTY_LO; entry[1] = SGL_ZTILE_DIRTY_HI;
            }
        }
    }
    if ((mask & GL_STENCIL_BUFFER_BIT) && tb->stencil) {
        sgl_tilebuf_fill_u8_full(tb->stencil, stencil, th);
        tb->stencil_loaded = 1u;
        tb->stencil_dirty = 1u;
        if (fb->stencil_tiles) {
            uint16_t *cell = fb->stencil_tiles + (size_t)ty * (size_t)fb->stencil_tiles_w + (size_t)tx;
            if (full_summary)
                *cell = SGL_STILE_PACK(stencil, stencil);
            else if (*cell != SGL_STILE_UNKNOWN)
                *cell = SGL_STILE_DIRTY;
        }
    }
    sgl_subhi_on_clear(fb, mask, x0, y0, x1, y1, depth, stencil, stencil_write);
}

void sgl_tilebuf_end(void)
{
    sgl_tilebuf_ctx *tb = &g_tilebuf;
    if (!tb->active) return;
    sgl_framebuffer *fb = tb->fb;
    int tw = tb->cx1 - tb->cx0, th = tb->cy1 - tb->cy0;
    if (tb->color_dirty && tb->color && fb->color)
        sgl_tilebuf_store_u32(fb->color, tb->color, fb->w, tb->cx0, tb->cy0, tw, th);
    if (tb->depth_dirty && tb->depth && fb->depth)
        sgl_tilebuf_store_u32((uint32_t *)(void *)fb->depth, (const uint32_t *)(const void *)tb->depth,
                              fb->w, tb->cx0, tb->cy0, tw, th);
    if (tb->stencil_dirty && tb->stencil && fb->stencil)
        sgl_tilebuf_store_u8(fb->stencil, tb->stencil, fb->w, tb->cx0, tb->cy0, tw, th);
    tb->active = 0;
}

/* ===================================================================== *
 * Per-64x16-tile stencil [lo, hi] summary (bit-exact early reject /
 * all-pass skip). Each tile tracks the exact min/max stencil byte in a
 * packed uint16_t. Full-tile clears set uniform {v, v}; stencil writes
 * mark touched tiles DIRTY; the first stencil-tested read on a DIRTY tile
 * runs one 16-row RVV vminu/vmaxu pass (~50 insns, L1-hot) to recover the
 * exact [lo, hi]. Tiles never cleared through the API remain UNKNOWN so
 * unit tests that poke fb->stencil directly are unaffected.
 * ===================================================================== */
static inline int sgl_stile_test_range(const sgl_stencil_face *sf, uint8_t lo, uint8_t hi)
{
    if (lo > hi) return 2;
    if (sf->func == SGL_DEPTH_NEVER) return 0;
    if (sf->func == SGL_DEPTH_ALWAYS) return 1;
    if (lo == hi) return sgl_stencil_pass(sf, lo) ? 1 : 0;
    if (sf->read_mask != 0xFFu) return 2;
    unsigned ref = sf->ref;
    switch (sf->func) {
    case SGL_DEPTH_LESS:
        if (ref >= hi) return 0;
        if (ref <  lo) return 1;
        return 2;
    case SGL_DEPTH_LEQUAL:
        if (ref >  hi) return 0;
        if (ref <= lo) return 1;
        return 2;
    case SGL_DEPTH_GREATER:
        if (ref <= lo) return 0;
        if (ref >  hi) return 1;
        return 2;
    case SGL_DEPTH_GEQUAL:
        if (ref <  lo) return 0;
        if (ref >= hi) return 1;
        return 2;
    case SGL_DEPTH_EQUAL:
        if (ref < lo || ref > hi) return 0;
        return 2;
    case SGL_DEPTH_NOTEQUAL:
        if (ref < lo || ref > hi) return 1;
        return 2;
    default:
        return 2;
    }
}

static __attribute__((noinline)) uint16_t sgl_stile_scan_tile(sgl_framebuffer *fb, int tx, int ty)
{
    int x0 = tx << SGL_STILE_W_SHIFT;
    int y0 = ty << SGL_STILE_H_SHIFT;
    int x1 = x0 + SGL_STILE_W; if (x1 > fb->w) x1 = fb->w;
    int y1 = y0 + SGL_STILE_H; if (y1 > fb->h) y1 = fb->h;
    size_t rw = (size_t)(x1 - x0);
    if (!rw || y0 >= y1) return SGL_STILE_UNKNOWN;
    const int use_tb = g_tilebuf.active && g_tilebuf.fb == fb && g_tilebuf.stencil_loaded &&
                       g_tilebuf.cx0 == x0 && g_tilebuf.cy0 == y0;
    const uint8_t *base = use_tb ? g_tilebuf.stencil
                                 : (fb->stencil + (size_t)y0 * (size_t)fb->w + (size_t)x0);
    const size_t stride = use_tb ? 64u : (size_t)fb->w;
    const int rh = y1 - y0;
    uint8_t lo = 255u, hi = 0u;
#if SGL_RVV
    size_t vl0 = __riscv_vsetvl_e8m4(rw);
    vuint8m4_t vmin = __riscv_vmv_v_x_u8m4(255u, vl0);
    vuint8m4_t vmax = __riscv_vmv_v_x_u8m4(0u, vl0);
    if (vl0 == rw) {
        for (int ry = 0; ry < rh; ++ry) {
            const uint8_t *row = base + (size_t)ry * stride;
            vuint8m4_t v = __riscv_vle8_v_u8m4(row, vl0);
            vmin = __riscv_vminu_vv_u8m4(vmin, v, vl0);
            vmax = __riscv_vmaxu_vv_u8m4(vmax, v, vl0);
        }
    } else {
        for (int ry = 0; ry < rh; ++ry) {
            const uint8_t *row = base + (size_t)ry * stride;
            for (size_t off = 0; off < rw; ) {
                size_t vl = __riscv_vsetvl_e8m4(rw - off);
                vuint8m4_t v = __riscv_vle8_v_u8m4(row + off, vl);
                vmin = __riscv_vminu_vv_u8m4_tu(vmin, vmin, v, vl);
                vmax = __riscv_vmaxu_vv_u8m4_tu(vmax, vmax, v, vl);
                off += vl;
            }
        }
    }
    size_t vl1 = __riscv_vsetvlmax_e8m1();
    lo = __riscv_vmv_x_s_u8m1_u8(__riscv_vredminu_vs_u8m4_u8m1(vmin, __riscv_vmv_v_x_u8m1(255u, vl1), vl0));
    hi = __riscv_vmv_x_s_u8m1_u8(__riscv_vredmaxu_vs_u8m4_u8m1(vmax, __riscv_vmv_v_x_u8m1(0u, vl1), vl0));
#else
    for (int ry = 0; ry < rh; ++ry) {
        const uint8_t *row = base + (size_t)ry * stride;
        for (size_t x = 0; x < rw; ++x) {
            uint8_t v = row[x];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
    }
#endif
    uint16_t packed = SGL_STILE_PACK(lo, hi);
    fb->stencil_tiles[ty * fb->stencil_tiles_w + tx] = packed;
    return packed;
}

int sgl_stile_check_tile(sgl_framebuffer *fb, int tx, int ty, const sgl_stencil_face *sf)
{
    if (!sgl_stencil_tiles_enabled || !fb || !fb->stencil || !fb->stencil_tiles)
        return 2;
    if (tx < 0 || ty < 0 || tx >= fb->stencil_tiles_w || ty >= fb->stencil_tiles_h)
        return 2;
    uint16_t st = fb->stencil_tiles[ty * fb->stencil_tiles_w + tx];
    if (st == SGL_STILE_UNKNOWN) return 2;
    if (st == SGL_STILE_DIRTY) st = sgl_stile_scan_tile(fb, tx, ty);
    return sgl_stile_test_range(sf, (uint8_t)(st & 0xFFu), (uint8_t)(st >> 8));
}

static __attribute__((noinline)) int sgl_stile_check_rect(sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy,
                                       const sgl_stencil_face *sf)
{
    if (!sgl_stencil_tiles_enabled || !fb->stencil_tiles) return 2;
    int tx0 = minx >> SGL_STILE_W_SHIFT, tx1 = maxx >> SGL_STILE_W_SHIFT;
    int ty0 = miny >> SGL_STILE_H_SHIFT, ty1 = maxy >> SGL_STILE_H_SHIFT;
    if (tx0 == tx1 && ty0 == ty1)
        return sgl_stile_check_tile(fb, tx0, ty0, sf);
    int combined = -1;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            int r = sgl_stile_check_tile(fb, tx, ty, sf);
            if (r == 2) return 2;
            if (combined < 0) combined = r;
            else if (combined != r) return 2;
        }
    }
    return combined < 0 ? 2 : combined;
}

/* Keep out-of-line (mirrors sgl_ztile_mark_dirty_rect): inlining its uint16_t
 * loop lets GCC's auto-vectorizer + LCM vsetvl pass hoist e16m1 vsetivli into
 * every rasterizer scanline branch. */
static __attribute__((noinline)) void sgl_stile_mark_dirty_rect(sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy)
{
    if (!fb->stencil_tiles) return;
    int tx0 = minx >> SGL_STILE_W_SHIFT, tx1 = maxx >> SGL_STILE_W_SHIFT;
    int ty0 = miny >> SGL_STILE_H_SHIFT, ty1 = maxy >> SGL_STILE_H_SHIFT;
    for (int ty = ty0; ty <= ty1; ++ty) {
        uint16_t *trow = fb->stencil_tiles + ty * fb->stencil_tiles_w;
        for (int tx = tx0; tx <= tx1; ++tx)
            if (trow[tx] != SGL_STILE_UNKNOWN)
                trow[tx] = SGL_STILE_DIRTY;
    }
}

void sgl_stile_dirty_all(sgl_framebuffer *fb)
{
    if (!fb || !fb->stencil_tiles) return;
    int n = fb->stencil_tiles_w * fb->stencil_tiles_h;
    for (int i = 0; i < n; ++i)
        if (fb->stencil_tiles[i] != SGL_STILE_UNKNOWN)
            fb->stencil_tiles[i] = SGL_STILE_DIRTY;
}

/* ===================================================================== *
 * Per-64x16-tile exact depth [zmin, zmax] summary (bit-exact early reject
 * and fast paths). Full-tile clears set uniform {d, d}; depth writes mark
 * touched tiles DIRTY; the first depth-tested read on a DIRTY tile runs
 * one 16-row RVV e32m4 vfmin/vfmax pass (0 spills) to recover exact
 * [zmin, zmax]. Untracked tiles stay UNTRACKED so tests poking fb->depth
 * directly are unaffected.
 * ===================================================================== */
static __attribute__((noinline)) int sgl_ztile_scan_tile(
    sgl_framebuffer *fb, int tx, int ty, float *out_zmin, float *out_zmax)
{
    int x0 = tx << SGL_ZTILE_W_SHIFT;
    int y0 = ty << SGL_ZTILE_H_SHIFT;
    int x1 = x0 + SGL_ZTILE_W; if (x1 > fb->w) x1 = fb->w;
    int y1 = y0 + SGL_ZTILE_H; if (y1 > fb->h) y1 = fb->h;
    size_t rw = (size_t)(x1 - x0);
    if (!rw || y0 >= y1) return 0;
    const int use_tb = g_tilebuf.active && g_tilebuf.fb == fb && g_tilebuf.depth_loaded &&
                       g_tilebuf.cx0 == x0 && g_tilebuf.cy0 == y0;
    const float *base = use_tb ? g_tilebuf.depth
                               : (fb->depth + (size_t)y0 * (size_t)fb->w + (size_t)x0);
    const size_t stride = use_tb ? 64u : (size_t)fb->w;
    const int rh = y1 - y0;
    float lo = FLT_MAX, hi = -FLT_MAX;
#if SGL_RVV
    size_t vl0 = __riscv_vsetvl_e32m4(rw);
    vfloat32m4_t vmin = __riscv_vfmv_v_f_f32m4(FLT_MAX, vl0);
    vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(-FLT_MAX, vl0);
    if (vl0 == rw) {
        for (int ry = 0; ry < rh; ++ry) {
            const float *row = base + (size_t)ry * stride;
            vfloat32m4_t v = __riscv_vle32_v_f32m4(row, vl0);
            vmin = __riscv_vfmin_vv_f32m4(vmin, v, vl0);
            vmax = __riscv_vfmax_vv_f32m4(vmax, v, vl0);
        }
    } else {
        for (int ry = 0; ry < rh; ++ry) {
            const float *row = base + (size_t)ry * stride;
            for (size_t off = 0; off < rw; ) {
                size_t vl = __riscv_vsetvl_e32m4(rw - off);
                vfloat32m4_t v = __riscv_vle32_v_f32m4(row + off, vl);
                vmin = __riscv_vfmin_vv_f32m4_tu(vmin, vmin, v, vl);
                vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, v, vl);
                off += vl;
            }
        }
    }
    size_t vl1 = __riscv_vsetvlmax_e32m1();
    lo = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m4_f32m1(vmin, __riscv_vfmv_v_f_f32m1(FLT_MAX, vl1), vl0));
    hi = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-FLT_MAX, vl1), vl0));
#else
    for (int ry = 0; ry < rh; ++ry) {
        const float *row = base + (size_t)ry * stride;
        for (size_t x = 0; x < rw; ++x) {
            float v = row[x];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
    }
#endif
    if (!(lo <= hi)) return 0;
    float *entry = fb->depth_tiles + ((size_t)ty * (size_t)fb->depth_tiles_w + (size_t)tx) * 2u;
    entry[0] = lo;
    entry[1] = hi;
    *out_zmin = lo;
    *out_zmax = hi;
    return 1;
}

static __attribute__((noinline)) void sgl_ztile_mark_dirty_rect(
    sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy)
{
    if (!fb->depth_tiles) return;
    int tx0 = minx >> SGL_ZTILE_W_SHIFT, tx1 = maxx >> SGL_ZTILE_W_SHIFT;
    int ty0 = miny >> SGL_ZTILE_H_SHIFT, ty1 = maxy >> SGL_ZTILE_H_SHIFT;
    for (int ty = ty0; ty <= ty1; ++ty) {
        float *trow = fb->depth_tiles + (size_t)ty * (size_t)fb->depth_tiles_w * 2u;
        for (int tx = tx0; tx <= tx1; ++tx) {
            float *entry = trow + (size_t)tx * 2u;
            if (entry[0] != SGL_ZTILE_UNTRACKED_LO || entry[1] != SGL_ZTILE_UNTRACKED_HI) {
                entry[0] = SGL_ZTILE_DIRTY_LO;
                entry[1] = SGL_ZTILE_DIRTY_HI;
            }
        }
    }
}

void sgl_ztile_dirty_all(sgl_framebuffer *fb)
{
    if (!fb || !fb->depth_tiles) return;
    int n = fb->depth_tiles_w * fb->depth_tiles_h;
    for (int i = 0; i < n; ++i) {
        float *entry = fb->depth_tiles + (size_t)i * 2u;
        if (entry[0] != SGL_ZTILE_UNTRACKED_LO || entry[1] != SGL_ZTILE_UNTRACKED_HI) {
            entry[0] = SGL_ZTILE_DIRTY_LO;
            entry[1] = SGL_ZTILE_DIRTY_HI;
        }
    }
}

/* ===================================================================== *
 * Hart-local sub-tile Hi-Stencil (128 B per-pixel pass bitmask) &
 * Hi-Z (16 blocks of 16x4 pixels [zmin, zmax], 128 B) for the active
 * 64x16 tile inside fb_tile_emit. Zero heap allocations, L1-resident.
 * ===================================================================== */
typedef struct {
    alignas(SG_RVV_ALIGN) uint64_t s_pass[16];
    alignas(SG_RVV_ALIGN) float    zmin[16];
    alignas(SG_RVV_ALIGN) float    zmax[16];
    const sgl_framebuffer *fb;
    int      active;
    int      cx0, cy0, cx1, cy1;
    int      s_valid;
    int      s_func;
    uint8_t  s_ref;
    uint8_t  s_rmask;
    uint16_t z_valid_mask;
} sgl_tile_subhi;

static SG_FRAG_TLS sgl_tile_subhi g_subhi;

static inline uint16_t sgl_subhi_block_mask(const sgl_tile_subhi *sh,
                                            int minx, int miny, int maxx, int maxy)
{
    int lx0 = minx - sh->cx0; if (lx0 < 0) lx0 = 0;
    int ly0 = miny - sh->cy0; if (ly0 < 0) ly0 = 0;
    int lx1 = maxx - sh->cx0; if (lx1 > 63) lx1 = 63;
    int ly1 = maxy - sh->cy0; if (ly1 > 15) ly1 = 15;
    if (lx0 > lx1 || ly0 > ly1) return 0u;
    int bx0 = lx0 >> 4, bx1 = lx1 >> 4;
    int by0 = ly0 >> 2, by1 = ly1 >> 2;
    uint16_t row_bits = (uint16_t)(((1u << (bx1 - bx0 + 1)) - 1u) << bx0);
    uint16_t m = 0u;
    for (int by = by0; by <= by1; ++by)
        m |= (uint16_t)(row_bits << (by * 4));
    return m;
}

static inline void sgl_subhi_inval_stencil(const sgl_framebuffer *fb)
{
    if (g_subhi.active && g_subhi.fb == fb) g_subhi.s_valid = 0;
}

static inline void sgl_subhi_inval_depth(const sgl_framebuffer *fb,
                                         int minx, int miny, int maxx, int maxy)
{
    if (g_subhi.active && g_subhi.fb == fb && g_subhi.z_valid_mask)
        g_subhi.z_valid_mask &= (uint16_t)~sgl_subhi_block_mask(&g_subhi, minx, miny, maxx, maxy);
}

#if SGL_RVV
static SG_FRAG_TLS int sgl_tile_use_m8 = -1;
#endif

void sgl_subhi_tile_begin(const sgl_framebuffer *fb, int cx0, int cy0, int cx1, int cy1)
{
#if SGL_RVV
    extern int sgl_mt_tile_ab __attribute__((weak));
    extern int sgl_mt_tile_ab_phase __attribute__((weak));
    sgl_tile_use_m8 = (&sgl_mt_tile_ab && sgl_mt_tile_ab == 9 && &sgl_mt_tile_ab_phase)
        ? !(sgl_mt_tile_ab_phase & 1) : sgl_depth_stencil_m8;
#endif
    sgl_tile_subhi *sh = &g_subhi;
    if (!sgl_subhi_enabled || !fb || cx1 <= cx0 || cy1 <= cy0 ||
        (cx1 - cx0) > 64 || (cy1 - cy0) > 16) {
        sh->active = 0;
        return;
    }
    sh->fb = fb;
    sh->cx0 = cx0; sh->cy0 = cy0;
    sh->cx1 = cx1; sh->cy1 = cy1;
    sh->s_valid = 0;
    sh->z_valid_mask = 0u;
    sh->active = 1;
}

void sgl_subhi_tile_end(void)
{
    g_subhi.active = 0;
#if SGL_RVV
    sgl_tile_use_m8 = -1;
#endif
}

void sgl_subhi_on_clear(const sgl_framebuffer *fb, unsigned mask,
                        int x0, int y0, int x1, int y1,
                        float depth, uint8_t stencil, uint8_t stencil_write)
{
    (void)stencil; (void)stencil_write;
    sgl_tile_subhi *sh = &g_subhi;
    if (!sh->active || sh->fb != fb) return;
    if (x0 < sh->cx0) x0 = sh->cx0;
    if (y0 < sh->cy0) y0 = sh->cy0;
    if (x1 > sh->cx1) x1 = sh->cx1;
    if (y1 > sh->cy1) y1 = sh->cy1;
    if (x0 >= x1 || y0 >= y1) return;
    if (mask & GL_STENCIL_BUFFER_BIT)
        sh->s_valid = 0;
    if (mask & GL_DEPTH_BUFFER_BIT) {
        if (x0 <= sh->cx0 && x1 >= sh->cx1 && y0 <= sh->cy0 && y1 >= sh->cy1) {
            for (int i = 0; i < 16; ++i) {
                sh->zmin[i] = depth;
                sh->zmax[i] = depth;
            }
            sh->z_valid_mask = 0xFFFFu;
        } else if (sh->z_valid_mask) {
            sh->z_valid_mask &= (uint16_t)~sgl_subhi_block_mask(sh, x0, y0, x1 - 1, y1 - 1);
        }
    }
}

#if SGL_RVV
static __attribute__((noinline, cold)) void sgl_subhi_build_stencil_pass_tail(
    sgl_tile_subhi *sh, const uint8_t *base, size_t stride,
    int rw, int rh, uint8_t reff, uint8_t rmask, int func, uint64_t row_valid_mask)
{
    for (int ry = 0; ry < rh; ++ry) {
        const uint8_t *row = base + (size_t)ry * stride;
        uint64_t bits = 0ULL;
        for (size_t off = 0; off < (size_t)rw; ) {
            size_t vl = __riscv_vsetvl_e8m4((size_t)rw - off);
            vuint8m4_t sv = __riscv_vle8_v_u8m4(row + off, vl);
            vuint8m4_t mv = (rmask == 0xFFu) ? sv : __riscv_vand_vx_u8m4(sv, rmask, vl);
            vbool2_t sp;
            switch (func) {
            case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8m4_b2(mv, reff, vl); break;
            case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8m4_b2(mv, reff, vl); break;
            case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8m4_b2(mv, reff, vl); break;
            case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8m4_b2(mv, reff, vl); break;
            case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8m4_b2(mv, reff, vl); break;
            case SGL_DEPTH_GEQUAL:
            default:                 sp = __riscv_vmsleu_vx_u8m4_b2(mv, reff, vl); break;
            }
            uint64_t chunk = 0ULL;
            __riscv_vsm_v_b2((uint8_t *)&chunk, sp, vl);
            uint64_t cm = (vl == 64) ? ~0ULL : ((1ULL << vl) - 1ULL);
            bits |= (chunk & cm) << off;
            off += vl;
        }
        sh->s_pass[ry] = bits & row_valid_mask;
    }
}
#endif

static __attribute__((noinline)) SGL_NO_VEC void sgl_subhi_build_stencil_pass(
    sgl_tile_subhi *sh, const sgl_framebuffer *fb, const sgl_stencil_face *sf)
{
    int rw = sh->cx1 - sh->cx0;
    int rh = sh->cy1 - sh->cy0;
    uint64_t row_valid_mask = (rw == 64) ? ~0ULL : ((1ULL << rw) - 1ULL);
    if (sf->func == SGL_DEPTH_NEVER) {
        for (int ry = 0; ry < 16; ++ry) sh->s_pass[ry] = 0ULL;
    } else if (sf->func == SGL_DEPTH_ALWAYS) {
        for (int ry = 0; ry < rh; ++ry) sh->s_pass[ry] = row_valid_mask;
        for (int ry = rh; ry < 16; ++ry) sh->s_pass[ry] = 0ULL;
    } else {
        uint8_t reff = (uint8_t)(sf->ref & sf->read_mask);
        uint8_t rmask = (uint8_t)sf->read_mask;
        const int use_tb = g_tilebuf.active && g_tilebuf.fb == fb && g_tilebuf.stencil_loaded;
        const uint8_t *base = use_tb ? g_tilebuf.stencil
                                     : (fb->stencil + (size_t)sh->cy0 * (size_t)fb->w + (size_t)sh->cx0);
        const size_t stride = use_tb ? 64u : (size_t)fb->w;
#if SGL_RVV
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
        if (__builtin_expect(rw == 64, 1)) {
#define SVL2 __riscv_vsetvlmax_e8m2()
            if (rmask == 0xFFu && sf->func == SGL_DEPTH_EQUAL) {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m2_t sv = __riscv_vle8_v_u8m2(base + (size_t)ry * stride, SVL2);
                    __riscv_vsm_v_b4((uint8_t *)&sh->s_pass[ry], __riscv_vmseq_vx_u8m2_b4(sv, reff, SVL2), SVL2);
                }
            } else if (rmask == 0xFFu && sf->func == SGL_DEPTH_NOTEQUAL) {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m2_t sv = __riscv_vle8_v_u8m2(base + (size_t)ry * stride, SVL2);
                    __riscv_vsm_v_b4((uint8_t *)&sh->s_pass[ry], __riscv_vmsne_vx_u8m2_b4(sv, reff, SVL2), SVL2);
                }
            } else {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m2_t sv = __riscv_vle8_v_u8m2(base + (size_t)ry * stride, SVL2);
                    vuint8m2_t mv = (rmask == 0xFFu) ? sv : __riscv_vand_vx_u8m2(sv, rmask, SVL2);
                    vbool4_t sp;
                    switch (sf->func) {
                    case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8m2_b4(mv, reff, SVL2); break;
                    case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8m2_b4(mv, reff, SVL2); break;
                    case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8m2_b4(mv, reff, SVL2); break;
                    case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8m2_b4(mv, reff, SVL2); break;
                    case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8m2_b4(mv, reff, SVL2); break;
                    case SGL_DEPTH_GEQUAL:
                    default:                 sp = __riscv_vmsleu_vx_u8m2_b4(mv, reff, SVL2); break;
                    }
                    __riscv_vsm_v_b4((uint8_t *)&sh->s_pass[ry], sp, SVL2);
                }
            }
#undef SVL2
        } else {
            sgl_subhi_build_stencil_pass_tail(sh, base, stride, rw, rh, reff, rmask, sf->func, row_valid_mask);
        }
#elif defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 128)
        if (__builtin_expect(rw == 64, 1)) {
#define SVL4 __riscv_vsetvlmax_e8m4()
            if (rmask == 0xFFu && sf->func == SGL_DEPTH_EQUAL) {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m4_t sv = __riscv_vle8_v_u8m4(base + (size_t)ry * stride, SVL4);
                    __riscv_vsm_v_b2((uint8_t *)&sh->s_pass[ry], __riscv_vmseq_vx_u8m4_b2(sv, reff, SVL4), SVL4);
                }
            } else if (rmask == 0xFFu && sf->func == SGL_DEPTH_NOTEQUAL) {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m4_t sv = __riscv_vle8_v_u8m4(base + (size_t)ry * stride, SVL4);
                    __riscv_vsm_v_b2((uint8_t *)&sh->s_pass[ry], __riscv_vmsne_vx_u8m4_b2(sv, reff, SVL4), SVL4);
                }
            } else {
                for (int ry = 0; ry < rh; ++ry) {
                    vuint8m4_t sv = __riscv_vle8_v_u8m4(base + (size_t)ry * stride, SVL4);
                    vuint8m4_t mv = (rmask == 0xFFu) ? sv : __riscv_vand_vx_u8m4(sv, rmask, SVL4);
                    vbool2_t sp;
                    switch (sf->func) {
                    case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8m4_b2(mv, reff, SVL4); break;
                    case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8m4_b2(mv, reff, SVL4); break;
                    case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8m4_b2(mv, reff, SVL4); break;
                    case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8m4_b2(mv, reff, SVL4); break;
                    case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8m4_b2(mv, reff, SVL4); break;
                    case SGL_DEPTH_GEQUAL:
                    default:                 sp = __riscv_vmsleu_vx_u8m4_b2(mv, reff, SVL4); break;
                    }
                    __riscv_vsm_v_b2((uint8_t *)&sh->s_pass[ry], sp, SVL4);
                }
            }
#undef SVL4
        } else {
            sgl_subhi_build_stencil_pass_tail(sh, base, stride, rw, rh, reff, rmask, sf->func, row_valid_mask);
        }
#else
        sgl_subhi_build_stencil_pass_tail(sh, base, stride, rw, rh, reff, rmask, sf->func, row_valid_mask);
#endif
#else
        (void)reff; (void)rmask;
        for (int ry = 0; ry < rh; ++ry) {
            const uint8_t *row = base + (size_t)ry * stride;
            uint64_t bits = 0ULL;
            for (int rx = 0; rx < rw; ++rx)
                if (sgl_stencil_pass(sf, row[rx])) bits |= (1ULL << rx);
            sh->s_pass[ry] = bits;
        }
#endif
        for (int ry = rh; ry < 16; ++ry) sh->s_pass[ry] = 0ULL;
    }
    sh->s_func = sf->func;
    sh->s_ref = sf->ref;
    sh->s_rmask = sf->read_mask;
    sh->s_valid = 1;
}

/* Classify triangle rect [minx..maxx, miny..maxy] against sub-tile Hi-Stencil.
 * Returns: 0 = all fail, 1 = all pass, 2 = mixed (out_spass set to sh->s_pass). */
static __attribute__((noinline)) int sgl_subhi_check_stencil_rect(
    const sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy,
    const sgl_stencil_face *sf, const uint64_t **out_spass, int *out_cx0, int *out_cy0)
{
    sgl_tile_subhi *sh = &g_subhi;
    if (!sgl_subhi_enabled || !sh->active || sh->fb != fb || !fb->stencil)
        return 2;
    if (minx < sh->cx0 || maxx >= sh->cx1 || miny < sh->cy0 || maxy >= sh->cy1)
        return 2;
    if (!sh->s_valid || sh->s_func != sf->func || sh->s_ref != sf->ref || sh->s_rmask != sf->read_mask)
        sgl_subhi_build_stencil_pass(sh, fb, sf);
    int lx0 = minx - sh->cx0, lx1 = maxx - sh->cx0;
    int ly0 = miny - sh->cy0, ly1 = maxy - sh->cy0;
    int span_w = lx1 - lx0 + 1;
    uint64_t xmask = (span_w == 64) ? ~0ULL : (((1ULL << span_w) - 1ULL) << lx0);
    uint64_t any = 0ULL;
    uint64_t all = xmask;
    for (int ry = ly0; ry <= ly1; ++ry) {
        uint64_t m = sh->s_pass[ry] & xmask;
        any |= m;
        all &= m;
    }
    if (any == 0ULL) return 0;
    if (all == xmask) return 1;
    if (out_spass) *out_spass = sh->s_pass;
    if (out_cx0)   *out_cx0   = sh->cx0;
    if (out_cy0)   *out_cy0   = sh->cy0;
    return 2;
}

#if SGL_RVV
static __attribute__((noinline, cold)) void sgl_subhi_scan_zblock_tail(
    const float *base, size_t stride, size_t rw, int rh, float *out_lo, float *out_hi)
{
    size_t vl0 = __riscv_vsetvl_e32m4(rw);
    vfloat32m4_t vmin = __riscv_vfmv_v_f_f32m4(FLT_MAX, vl0);
    vfloat32m4_t vmax = __riscv_vfmv_v_f_f32m4(-FLT_MAX, vl0);
    for (int ry = 0; ry < rh; ++ry) {
        const float *row = base + (size_t)ry * stride;
        for (size_t off = 0; off < rw; ) {
            size_t vl = __riscv_vsetvl_e32m4(rw - off);
            vfloat32m4_t v = __riscv_vle32_v_f32m4(row + off, vl);
            vmin = __riscv_vfmin_vv_f32m4_tu(vmin, vmin, v, vl);
            vmax = __riscv_vfmax_vv_f32m4_tu(vmax, vmax, v, vl);
            off += vl;
        }
    }
    const size_t vl1 = SGL_VLMAX_E32M1;
    *out_lo = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m4_f32m1(vmin, __riscv_vfmv_v_f_f32m1(FLT_MAX, vl1), vl0));
    *out_hi = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-FLT_MAX, vl1), vl0));
}
#endif

static __attribute__((noinline)) void sgl_subhi_scan_zblocks(
    sgl_tile_subhi *sh, const sgl_framebuffer *fb, uint16_t need_mask)
{
    uint16_t todo = need_mask & (uint16_t)~sh->z_valid_mask;
    if (!todo) return;
    const int use_tb = g_tilebuf.active && g_tilebuf.fb == fb && g_tilebuf.depth_loaded;
    const size_t stride = use_tb ? 64u : (size_t)fb->w;
    while (todo) {
        int bi = sgl_ctz32(todo);
        todo &= (uint16_t)(todo - 1u);
        int bx = bi & 3, by = bi >> 2;
        int x0 = sh->cx0 + (bx << 4), y0 = sh->cy0 + (by << 2);
        int x1 = x0 + 16; if (x1 > sh->cx1) x1 = sh->cx1;
        int y1 = y0 + 4;  if (y1 > sh->cy1) y1 = sh->cy1;
        if (x0 >= x1 || y0 >= y1) {
            sh->zmin[bi] = FLT_MAX;
            sh->zmax[bi] = -FLT_MAX;
            continue;
        }
        size_t rw = (size_t)(x1 - x0);
        const int rh = y1 - y0;
        const float *base = use_tb ? (g_tilebuf.depth + ((size_t)(by << 2) << 6) + (size_t)(bx << 4))
                                   : (fb->depth + (size_t)y0 * (size_t)fb->w + (size_t)x0);
        float lo = FLT_MAX, hi = -FLT_MAX;
#if SGL_RVV
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
        if (__builtin_expect(rw == 16, 1)) {
            const size_t vl2 = 16u;
            const size_t vl1 = SGL_VLMAX_E32M1;
            vfloat32m2_t vmin = __riscv_vle32_v_f32m2(base, vl2);
            vfloat32m2_t vmax = vmin;
            for (int ry = 1; ry < rh; ++ry) {
                vfloat32m2_t v = __riscv_vle32_v_f32m2(base + (size_t)ry * stride, vl2);
                vmin = __riscv_vfmin_vv_f32m2(vmin, v, vl2);
                vmax = __riscv_vfmax_vv_f32m2(vmax, v, vl2);
            }
            lo = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmin_vs_f32m2_f32m1(vmin, __riscv_vfmv_v_f_f32m1(FLT_MAX, vl1), vl2));
            hi = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmax_vs_f32m2_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-FLT_MAX, vl1), vl2));
        } else {
            sgl_subhi_scan_zblock_tail(base, stride, rw, rh, &lo, &hi);
        }
#elif defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 128)
        if (__builtin_expect(rw == 16, 1)) {
            const size_t vl4 = 16u;
            const size_t vl1 = SGL_VLMAX_E32M1;
            vfloat32m4_t vmin = __riscv_vle32_v_f32m4(base, vl4);
            vfloat32m4_t vmax = vmin;
            for (int ry = 1; ry < rh; ++ry) {
                vfloat32m4_t v = __riscv_vle32_v_f32m4(base + (size_t)ry * stride, vl4);
                vmin = __riscv_vfmin_vv_f32m4(vmin, v, vl4);
                vmax = __riscv_vfmax_vv_f32m4(vmax, v, vl4);
            }
            lo = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmin_vs_f32m4_f32m1(vmin, __riscv_vfmv_v_f_f32m1(FLT_MAX, vl1), vl4));
            hi = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredmax_vs_f32m4_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-FLT_MAX, vl1), vl4));
        } else {
            sgl_subhi_scan_zblock_tail(base, stride, rw, rh, &lo, &hi);
        }
#else
        sgl_subhi_scan_zblock_tail(base, stride, rw, rh, &lo, &hi);
#endif
#else
        for (int ry = 0; ry < rh; ++ry) {
            const float *row = base + (size_t)ry * stride;
            for (size_t x = 0; x < rw; ++x) {
                float v = row[x];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
        }
#endif
        sh->zmin[bi] = lo;
        sh->zmax[bi] = hi;
    }
    sh->z_valid_mask |= need_mask;
}

/* Clamp a triangle's screen-space bounding box to the framebuffer, active
 * scissor rect, and FrameBin tile clip. Returns 1 if non-empty. */
static inline int sgl_clamp_tri_bbox(const sgl_framebuffer *fb, const sgl_drawstate *st,
                                     int *minx, int *miny, int *maxx, int *maxy)
{
    int x0 = *minx, y0 = *miny, x1 = *maxx, y1 = *maxy;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > fb->w - 1) x1 = fb->w - 1;
    if (y1 > fb->h - 1) y1 = fb->h - 1;
    if (st->scissor_on) {
        if (x0 < st->sx0) x0 = st->sx0;
        if (y0 < st->sy0) y0 = st->sy0;
        if (x1 > st->sx1) x1 = st->sx1;
        if (y1 > st->sy1) y1 = st->sy1;
    }
    if (st->clip_x1 > 0) {
        if (x0 < st->clip_x0) x0 = st->clip_x0;
        if (x1 > st->clip_x1 - 1) x1 = st->clip_x1 - 1;
    }
    if (st->clip_y1 > 0) {
        if (y0 < st->clip_y0) y0 = st->clip_y0;
        if (y1 > st->clip_y1 - 1) y1 = st->clip_y1 - 1;
    }
    *minx = x0; *miny = y0; *maxx = x1; *maxy = y1;
    return x0 <= x1 && y0 <= y1;
}

/* Conservative per-scanline active span [sxL, sxR] where all three edge
 * functions can be >= 0, widened by 1 pixel for FP safety (the vector cov mask
 * performs exact coverage). Returns 1 if non-empty. */
static inline int sgl_scanline_span(int minx, int maxx,
                                    float Ax0, float Ax1, float Ax2,
                                    float invAx0, float invAx1, float invAx2,
                                    float e0, float e1, float e2,
                                    int *out_sxL, int *out_sxR)
{
    int sxL = minx, sxR = maxx;
    if (Ax0 > 0.f)      { int t = minx + ifloor(-e0 * invAx0); if (t > sxL) sxL = t; }
    else if (Ax0 < 0.f) { int t = minx + iceil (-e0 * invAx0); if (t < sxR) sxR = t; }
    else if (e0 < 0.f)  return 0;
    if (Ax1 > 0.f)      { int t = minx + ifloor(-e1 * invAx1); if (t > sxL) sxL = t; }
    else if (Ax1 < 0.f) { int t = minx + iceil (-e1 * invAx1); if (t < sxR) sxR = t; }
    else if (e1 < 0.f)  return 0;
    if (Ax2 > 0.f)      { int t = minx + ifloor(-e2 * invAx2); if (t > sxL) sxL = t; }
    else if (Ax2 < 0.f) { int t = minx + iceil (-e2 * invAx2); if (t < sxR) sxR = t; }
    else if (e2 < 0.f)  return 0;
    sxL -= 1; sxR += 1;
    if (sxL < minx) sxL = minx;
    if (sxR > maxx) sxR = maxx;
    *out_sxL = sxL; *out_sxR = sxR;
    return sxL <= sxR;
}

#if SGL_RVV
/* Out-of-line texture sample + modulate for fixed-function sgl_raster_tri so no
 * caller vector registers stay live across sgl_rvv_sample2d_m2 (0 spills). */
static __attribute__((noinline)) void sgl_raster_tri_tex_mul_m2(
        const sgl_tex *tex, const float *u_buf, const float *v_buf,
        float *bsrc, float inv255, const sgl_uv_deriv *pderiv, size_t vl)
{
    vfloat32m2_t u = __riscv_vle32_v_f32m2(u_buf, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(v_buf, vl);
    vfloat32m2_t tr, tg, tb, ta;
    sgl_rvv_sample2d_m2(tex, u, v, vl, inv255, tex->min_filter, tex->wrap, pderiv, &tr, &tg, &tb, &ta);
    __riscv_vse32_v_f32m2(bsrc + 0 * SGL_SIMT_LANES,
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(bsrc + 0 * SGL_SIMT_LANES, vl), tr, vl), vl);
    __riscv_vse32_v_f32m2(bsrc + 1 * SGL_SIMT_LANES,
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(bsrc + 1 * SGL_SIMT_LANES, vl), tg, vl), vl);
    __riscv_vse32_v_f32m2(bsrc + 2 * SGL_SIMT_LANES,
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(bsrc + 2 * SGL_SIMT_LANES, vl), tb, vl), vl);
    __riscv_vse32_v_f32m2(bsrc + 3 * SGL_SIMT_LANES,
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(bsrc + 3 * SGL_SIMT_LANES, vl), ta, vl), vl);
}

/* Out-of-line blend + quantize + cmask store for sgl_raster_tri (0 spills). */
static __attribute__((noinline)) void sgl_raster_tri_store_m2(
        uint32_t *crow, int x, int y, const float *bsrc, const uint8_t *wr_bits,
        int blend, const sgl_blend_state *bf, int cmask, size_t vl)
{
    vfloat32m2_t dth = sgl_store_bias_m2(x, y, vl);
    vuint32m2_t col;
    if (blend != SGL_BLEND_NONE) {
        vuint32m2_t dst = __riscv_vle32_v_u32m2(&crow[x], vl);
        col = sgl_blend_fast_m2(bsrc, dst, dth, bf, vl);
    } else {
        vfloat32m2_t cr = __riscv_vle32_v_f32m2(bsrc + 0 * SGL_SIMT_LANES, vl);
        vfloat32m2_t cg = __riscv_vle32_v_f32m2(bsrc + 1 * SGL_SIMT_LANES, vl);
        vfloat32m2_t cb = __riscv_vle32_v_f32m2(bsrc + 2 * SGL_SIMT_LANES, vl);
        vfloat32m2_t ca = __riscv_vle32_v_f32m2(bsrc + 3 * SGL_SIMT_LANES, vl);
        col = sgl_blend_quant_chan_m2(cr, dth, vl);
        col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_chan_m2(cg, dth, vl), 8, vl), vl);
        col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_chan_m2(cb, dth, vl), 16, vl), vl);
        col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(sgl_blend_quant_a_m2(ca, vl), 24, vl), vl);
    }
    vbool16_t wr = __riscv_vlm_v_b16(wr_bits, vl);
    if (cmask == 0xF) {
        __riscv_vse32_v_u32m2_m(wr, &crow[x], col, vl);
    } else if (cmask) {
        uint32_t keep = 0;
        if (!(cmask & 1)) keep |= 0x000000FFu;
        if (!(cmask & 2)) keep |= 0x0000FF00u;
        if (!(cmask & 4)) keep |= 0x00FF0000u;
        if (!(cmask & 8)) keep |= 0xFF000000u;
        vuint32m2_t dst = __riscv_vle32_v_u32m2(&crow[x], vl);
        vuint32m2_t merged = __riscv_vor_vv_u32m2(__riscv_vand_vx_u32m2(col, ~keep, vl),
                                                  __riscv_vand_vx_u32m2(dst, keep, vl), vl);
        __riscv_vse32_v_u32m2_m(wr, &crow[x], merged, vl);
    }
}
/* Out-of-line fixed-function stencil compare/update helpers for sgl_raster_tri
 * so stencil code and e8mf2 vsetvli never bloat sgl_raster_tri's hot loop. */
static __attribute__((noinline)) vbool16_t sgl_raster_tri_stencil_cmp_m2(
        uint8_t *srow_x, vbool16_t cov, const sgl_stencil_face *stencil,
        int *wrote_stencil, size_t vl)
{
    size_t vl8 = __riscv_vsetvl_e8mf2(vl);
    vuint8mf2_t sv = __riscv_vle8_v_u8mf2(srow_x, vl8);
    uint8_t reff = (uint8_t)(stencil->ref & stencil->read_mask);
    uint8_t rmask = (uint8_t)stencil->read_mask;
    vuint8mf2_t masked = rmask == 0xFFu ? sv : __riscv_vand_vx_u8mf2(sv, rmask, vl8);
    vbool16_t sp;
    switch (stencil->func) {
    case SGL_DEPTH_NEVER:    sp = __riscv_vmclr_m_b16(vl8); break;
    case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_GEQUAL:   sp = __riscv_vmsleu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_ALWAYS:
    default:                 sp = cov; break;
    }
    vbool16_t sfail = __riscv_vmandn_mm_b16(cov, sp, vl8);
    if (sgl_rvv_any_b16(sfail, vl8)) {
        sv = rvv_stencil_op_f16(sfail, stencil->sfail, sv, stencil, vl8);
        __riscv_vse8_v_u8mf2_m(sfail, srow_x, sv, vl8);
        if (stencil->write_mask && stencil->sfail != SGL_STENCIL_KEEP) *wrote_stencil = 1;
    }
    return __riscv_vmand_mm_b16(cov, sp, vl8);
}

static __attribute__((noinline)) void sgl_raster_tri_stencil_zop_m2(
        uint8_t *srow_x, vbool16_t cov, vbool16_t wr, const sgl_stencil_face *stencil,
        int *wrote_stencil, size_t vl)
{
    vbool16_t zfail = __riscv_vmandn_mm_b16(cov, wr, vl);
    int any_zf = sgl_rvv_any_b16(zfail, vl) != 0;
    int any_zp = sgl_rvv_any_b16(wr, vl) != 0;
    if (any_zf || any_zp) {
        vbool16_t sm = __riscv_vmor_mm_b16(zfail, wr, vl);
        size_t vl8 = __riscv_vsetvl_e8mf2(vl);
        vuint8mf2_t sv = __riscv_vle8_v_u8mf2(srow_x, vl8);
        if (any_zf) {
            sv = rvv_stencil_op_f16(zfail, stencil->zfail, sv, stencil, vl8);
            if (stencil->write_mask && stencil->zfail != SGL_STENCIL_KEEP) *wrote_stencil = 1;
        }
        if (any_zp) {
            sv = rvv_stencil_op_f16(wr, stencil->zpass, sv, stencil, vl8);
            if (stencil->write_mask && stencil->zpass != SGL_STENCIL_KEEP) *wrote_stencil = 1;
        }
        __riscv_vse8_v_u8mf2_m(sm, srow_x, sv, vl8);
    }
}

typedef struct {
    sgl_scrvert a, b, c;
    float invArea;
    float Ax[3], Ay[3];
} sgl_fixed_tri;

/* Out-of-line perspective interpolation + texture sample + blend/store for
 * fixed-function sgl_raster_tri so sgl_raster_tri keeps a tiny stack frame
 * and avoids spilling 20+ vertex/edge FP values across tex/store calls. */
static __attribute__((noinline)) void sgl_raster_tri_shade_m2(
        const sgl_fixed_tri *ft, uint32_t *crow, int x, int y,
        float e0s, float e1s, float e2s, const uint8_t *wr_bits,
        const sgl_drawstate *st, int cmask, size_t vl)
{
    const sgl_scrvert *a = &ft->a, *b = &ft->b, *c = &ft->c;
    const sgl_tex *tex = st->tex;
    vfloat32m2_t lane = sgl_load_lane_f32_m2(vl);
    vfloat32m2_t w0 = __riscv_vfmul_vf_f32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft->Ax[0], vl), e0s, vl), ft->invArea, vl);
    vfloat32m2_t w1 = __riscv_vfmul_vf_f32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft->Ax[1], vl), e1s, vl), ft->invArea, vl);
    vfloat32m2_t w2 = __riscv_vfmul_vf_f32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft->Ax[2], vl), e2s, vl), ft->invArea, vl);
    vfloat32m2_t iw = __riscv_vfmul_vf_f32m2(w0, a->invw, vl);
    iw = __riscv_vfmacc_vf_f32m2(iw, b->invw, w1, vl);
    iw = __riscv_vfmacc_vf_f32m2(iw, c->invw, w2, vl);
    vfloat32m2_t s = __riscv_vfrec7_v_f32m2(iw, vl);
    {
        vfloat32m2_t t = __riscv_vfmul_vv_f32m2(s, iw, vl);
        t = __riscv_vfrsub_vf_f32m2(t, 2.f, vl);
        s = __riscv_vfmul_vv_f32m2(s, t, vl);
    }

    alignas(SG_RVV_ALIGN) float bsrc[4 * SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) float u_buf[SGL_SIMT_LANES], v_buf[SGL_SIMT_LANES];

    {
        vfloat32m2_t ch;
        ch = __riscv_vfmul_vf_f32m2(w0, a->r, vl);
        ch = __riscv_vfmacc_vf_f32m2(ch, b->r, w1, vl); ch = __riscv_vfmacc_vf_f32m2(ch, c->r, w2, vl);
        __riscv_vse32_v_f32m2(bsrc + 0 * SGL_SIMT_LANES, __riscv_vfmul_vv_f32m2(ch, s, vl), vl);
        ch = __riscv_vfmul_vf_f32m2(w0, a->g, vl);
        ch = __riscv_vfmacc_vf_f32m2(ch, b->g, w1, vl); ch = __riscv_vfmacc_vf_f32m2(ch, c->g, w2, vl);
        __riscv_vse32_v_f32m2(bsrc + 1 * SGL_SIMT_LANES, __riscv_vfmul_vv_f32m2(ch, s, vl), vl);
        ch = __riscv_vfmul_vf_f32m2(w0, a->b, vl);
        ch = __riscv_vfmacc_vf_f32m2(ch, b->b, w1, vl); ch = __riscv_vfmacc_vf_f32m2(ch, c->b, w2, vl);
        __riscv_vse32_v_f32m2(bsrc + 2 * SGL_SIMT_LANES, __riscv_vfmul_vv_f32m2(ch, s, vl), vl);
        ch = __riscv_vfmul_vf_f32m2(w0, a->a, vl);
        ch = __riscv_vfmacc_vf_f32m2(ch, b->a, w1, vl); ch = __riscv_vfmacc_vf_f32m2(ch, c->a, w2, vl);
        __riscv_vse32_v_f32m2(bsrc + 3 * SGL_SIMT_LANES, __riscv_vfmul_vv_f32m2(ch, s, vl), vl);
    }
    if (tex) {
        vfloat32m2_t u = __riscv_vfmul_vf_f32m2(w0, a->u, vl);
        u = __riscv_vfmacc_vf_f32m2(u, b->u, w1, vl); u = __riscv_vfmacc_vf_f32m2(u, c->u, w2, vl);
        __riscv_vse32_v_f32m2(u_buf, __riscv_vfmul_vv_f32m2(u, s, vl), vl);
        vfloat32m2_t v = __riscv_vfmul_vf_f32m2(w0, a->v, vl);
        v = __riscv_vfmacc_vf_f32m2(v, b->v, w1, vl); v = __riscv_vfmacc_vf_f32m2(v, c->v, w2, vl);
        __riscv_vse32_v_f32m2(v_buf, __riscv_vfmul_vv_f32m2(v, s, vl), vl);

        const sgl_uv_deriv *pderiv = 0;
        sgl_uv_deriv duv;
        if (sgl_lod_deriv_enabled && tex->min_filter == 1 &&
            (tex->max_aniso > 1.f || (sgl_mip_enabled && tex->nmip > 1))) {
            float ev[3]  = { e0s, e1s, e2s };
            float iwv[3] = { a->invw, b->invw, c->invw };
            float pu[3]  = { a->u, b->u, c->u };
            float pvv[3] = { a->v, b->v, c->v };
            sgl_vary_screen_deriv(ev, ft->Ax, ft->Ay, ft->invArea, iwv, pu,  &duv.dudx, &duv.dudy);
            sgl_vary_screen_deriv(ev, ft->Ax, ft->Ay, ft->invArea, iwv, pvv, &duv.dvdx, &duv.dvdy);
            pderiv = &duv;
        }
        sgl_raster_tri_tex_mul_m2(tex, u_buf, v_buf, bsrc, 1.f / 255.f, pderiv, vl);
    }
    sgl_raster_tri_store_m2(crow, x, y, bsrc, wr_bits, st->blend, &st->blendf, cmask, vl);
}
#endif

void sgl_raster_tri(sgl_framebuffer *fb,
                    sgl_scrvert a, sgl_scrvert b, sgl_scrvert c,
                    const sgl_drawstate *st)
{
    SGL_DIAG_INC(sgl_dbg_tris);
    float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (area == 0.f) return;
    if (area < 0.f) { sgl_scrvert t = b; b = c; c = t; area = -area; }
    float invArea = 1.f / area;

    {   /* glPolygonOffset: fold the per-triangle depth bias into each vertex z */
        float zoff = sgl_poly_offset_z(st, invArea, a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
        a.z += zoff; b.z += zoff; c.z += zoff;
    }

    int minx = ifloor(fminf_(a.x, fminf_(b.x, c.x)));
    int maxx = ifloor(fmaxf_(a.x, fmaxf_(b.x, c.x)));
    int miny = ifloor(fminf_(a.y, fminf_(b.y, c.y)));
    int maxy = ifloor(fmaxf_(a.y, fmaxf_(b.y, c.y)));
    if (!sgl_clamp_tri_bbox(fb, st, &minx, &miny, &maxx, &maxy)) return;
    SGL_DIAG_INC(sgl_dbg_tris_onscreen);

    const float Ax0 = -(c.y - b.y), Ay0 = (c.x - b.x);
    const float Ax1 = -(a.y - c.y), Ay1 = (a.x - c.x);
    const float Ax2 = -(b.y - a.y), Ay2 = (b.x - a.x);

    float px0 = (float)minx + 0.5f, py0 = (float)miny + 0.5f;
    float row_e0 = (c.x - b.x) * (py0 - b.y) - (c.y - b.y) * (px0 - b.x);
    float row_e1 = (a.x - c.x) * (py0 - c.y) - (a.y - c.y) * (px0 - c.x);
    float row_e2 = (b.x - a.x) * (py0 - a.y) - (b.y - a.y) * (px0 - a.x);

    const int      depth_test = st->depth_test && fb->depth;
    const int      depth_func = st->depth_func;
    const int      depth_write = st->depth_write;
    const int      cmask = fb->color ? st->color_mask : 0;
    const int      stencil_test = st->stencil_test && fb->stencil;
    const sgl_stencil_face *stencil =
        st->stencil_frontface ? &st->stencil_front : &st->stencil_back;
    if (stencil_test && (!stencil->write_mask || stencil->sfail == SGL_STENCIL_KEEP) &&
        sgl_stile_check_rect(fb, minx, miny, maxx, maxy, stencil) == 0) {
        SGL_DIAG_INC(sgl_dbg_tris_stile_culled);
        return;
    }
    int wrote_stencil = 0;
    int wrote_depth = 0;

#if SGL_RVV
    sgl_fixed_tri ft = { a, b, c, invArea, { Ax0, Ax1, Ax2 }, { Ay0, Ay1, Ay2 } };
#else
    const sgl_tex *tex = st->tex;
    const int      blend = st->blend;
#endif

    for (int y = miny; y <= maxy; ++y) {
        size_t row = (size_t)y * (size_t)fb->w;
        uint32_t *crow = fb->color ? fb->color + row : NULL;
        float    *zrow = fb->depth ? fb->depth + row : NULL;
        uint8_t  *srow = fb->stencil ? &fb->stencil[y * fb->w] : 0;

#if SGL_RVV
        {
            float e0s = row_e0, e1s = row_e1, e2s = row_e2;
            int x = minx;
            while (x <= maxx) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(maxx - x + 1));
                vfloat32m2_t lane = sgl_load_lane_f32_m2(vl);

                vfloat32m2_t e0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft.Ax[0], vl), e0s, vl);
                vfloat32m2_t e1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft.Ax[1], vl), e1s, vl);
                vfloat32m2_t e2 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane, ft.Ax[2], vl), e2s, vl);

                vbool16_t cov = __riscv_vmand_mm_b16(
                                    __riscv_vmand_mm_b16(
                                        __riscv_vmfge_vf_f32m2_b16(e0, 0.f, vl),
                                        __riscv_vmfge_vf_f32m2_b16(e1, 0.f, vl), vl),
                                    __riscv_vmfge_vf_f32m2_b16(e2, 0.f, vl), vl);
                if (!sgl_rvv_any_b16(cov, vl)) {
                    float fvl = (float)vl;
                    e0s += ft.Ax[0] * fvl; e1s += ft.Ax[1] * fvl; e2s += ft.Ax[2] * fvl;
                    x += (int)vl;
                    continue;
                }

                if (stencil_test) {
                    cov = sgl_raster_tri_stencil_cmp_m2(&srow[x], cov, stencil, &wrote_stencil, vl);
                    if (!sgl_rvv_any_b16(cov, vl)) {
                        float fvl = (float)vl;
                        e0s += ft.Ax[0] * fvl; e1s += ft.Ax[1] * fvl; e2s += ft.Ax[2] * fvl;
                        x += (int)vl;
                        continue;
                    }
                    /* Recompute edges cleanly if stencil call clobbered vector regs. */
                    vfloat32m2_t lane2 = sgl_load_lane_f32_m2(vl);
                    e0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane2, ft.Ax[0], vl), e0s, vl);
                    e1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane2, ft.Ax[1], vl), e1s, vl);
                    e2 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane2, ft.Ax[2], vl), e2s, vl);
                }

                const float invA = ft.invArea;
                vfloat32m2_t w0 = __riscv_vfmul_vf_f32m2(e0, invA, vl);
                vfloat32m2_t w1 = __riscv_vfmul_vf_f32m2(e1, invA, vl);
                vfloat32m2_t w2 = __riscv_vfmul_vf_f32m2(e2, invA, vl);

                const float az = ft.a.z, bz = ft.b.z, cz = ft.c.z;
                vfloat32m2_t z;
                if (sgl_depth_plane_stable) {
                    z = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(w1, bz - az, vl), az, vl);
                    z = __riscv_vfmacc_vf_f32m2(z, cz - az, w2, vl);
                } else {
                    z = __riscv_vfmul_vf_f32m2(w0, az, vl);
                    z = __riscv_vfmacc_vf_f32m2(z, bz, w1, vl);
                    z = __riscv_vfmacc_vf_f32m2(z, cz, w2, vl);
                }

                vbool16_t wr = cov;
                if (depth_test && depth_func != SGL_DEPTH_ALWAYS) {
                    vfloat32m2_t zb = __riscv_vle32_v_f32m2(&zrow[x], vl);
                    vbool16_t dp;
                    switch (depth_func) {
                    case SGL_DEPTH_NEVER:    dp = __riscv_vmclr_m_b16(vl); break;
                    case SGL_DEPTH_EQUAL: {
                        vfloat32m2_t d = __riscv_vfabs_v_f32m2(__riscv_vfsub_vv_f32m2(z, zb, vl), vl);
                        dp = __riscv_vmfle_vf_f32m2_b16(d, SGL_DEPTH_EPS, vl); break;
                    }
                    case SGL_DEPTH_LEQUAL:   dp = __riscv_vmfle_vv_f32m2_b16(z, zb, vl); break;
                    case SGL_DEPTH_GREATER:  dp = __riscv_vmfgt_vv_f32m2_b16(z, zb, vl); break;
                    case SGL_DEPTH_NOTEQUAL: {
                        vfloat32m2_t d = __riscv_vfabs_v_f32m2(__riscv_vfsub_vv_f32m2(z, zb, vl), vl);
                        dp = __riscv_vmfgt_vf_f32m2_b16(d, SGL_DEPTH_EPS, vl); break;
                    }
                    case SGL_DEPTH_GEQUAL:   dp = __riscv_vmfge_vv_f32m2_b16(z, zb, vl); break;
                    case SGL_DEPTH_LESS:
                    default:                 dp = __riscv_vmflt_vv_f32m2_b16(z, zb, vl); break;
                    }
                    wr = __riscv_vmand_mm_b16(cov, dp, vl);
                }

                /* Fixed-function has no discard: commit depth before stencil zop/shade. */
                int any_wr = sgl_rvv_any_b16(wr, vl) != 0;
                if (any_wr && depth_test && depth_write) {
                    __riscv_vse32_v_f32m2_m(wr, &zrow[x], z, vl);
                    wrote_depth = 1;
                }
                uint8_t wr_bits[(SGL_SIMT_LANES + 7) / 8];
                if (any_wr && cmask) __riscv_vsm_v_b16(wr_bits, wr, vl);
                if (stencil_test)
                    sgl_raster_tri_stencil_zop_m2(&srow[x], cov, wr, stencil, &wrote_stencil, vl);
                if (!any_wr || cmask == 0) {
                    float fvl = (float)vl;
                    e0s += ft.Ax[0] * fvl; e1s += ft.Ax[1] * fvl; e2s += ft.Ax[2] * fvl;
                    x += (int)vl;
                    continue;
                }

                sgl_raster_tri_shade_m2(&ft, crow, x, y, e0s, e1s, e2s, wr_bits, st, cmask, vl);

                float fvl = (float)vl;
                e0s += ft.Ax[0] * fvl; e1s += ft.Ax[1] * fvl; e2s += ft.Ax[2] * fvl;
                x += (int)vl;
            }
        }
#else
        {
            float e0 = row_e0, e1 = row_e1, e2 = row_e2;
            for (int x = minx; x <= maxx; ++x) {
                if (e0 >= 0.f && e1 >= 0.f && e2 >= 0.f) {
                    float w0 = e0 * invArea, w1 = e1 * invArea, w2 = e2 * invArea;
                    float z = sgl_depth_plane_stable ? a.z + w1*(b.z-a.z) + w2*(c.z-a.z) :
                        w0*a.z + w1*b.z + w2*c.z;
                    if (stencil_test && !sgl_stencil_pass(stencil, srow[x])) {
                        srow[x] = sgl_stencil_apply_op(stencil, stencil->sfail, srow[x]);
                        if (stencil->write_mask && stencil->sfail != SGL_STENCIL_KEEP) wrote_stencil = 1;
                    } else {
                        int zpass = !depth_test || sgl_depth_pass(depth_func, z, zrow[x]);
                        if (stencil_test && !zpass) {
                            srow[x] = sgl_stencil_apply_op(stencil, stencil->zfail, srow[x]);
                            if (stencil->write_mask && stencil->zfail != SGL_STENCIL_KEEP) wrote_stencil = 1;
                        }
                        if (zpass) {
                            if (stencil_test) {
                                srow[x] = sgl_stencil_apply_op(stencil, stencil->zpass, srow[x]);
                                if (stencil->write_mask && stencil->zpass != SGL_STENCIL_KEEP) wrote_stencil = 1;
                            }
                            if (cmask == 0) {
                                if (depth_test && depth_write) { zrow[x] = z; wrote_depth = 1; }
                                e0 += Ax0; e1 += Ax1; e2 += Ax2;
                                continue;
                            }
                            float s = 1.f / (w0 * a.invw + w1 * b.invw + w2 * c.invw);
                            float cr = (w0 * a.r + w1 * b.r + w2 * c.r) * s;
                            float cg = (w0 * a.g + w1 * b.g + w2 * c.g) * s;
                            float cb = (w0 * a.b + w1 * b.b + w2 * c.b) * s;
                            float ca = (w0 * a.a + w1 * b.a + w2 * c.a) * s;
                            if (tex) {
                                float u = (w0 * a.u + w1 * b.u + w2 * c.u) * s;
                                float v = (w0 * a.v + w1 * b.v + w2 * c.v) * s;
                                float ts[4]; sgl_sample(tex, u, v, ts);
                                cr *= ts[0]; cg *= ts[1]; cb *= ts[2]; ca *= ts[3];
                            }
                            if (blend != SGL_BLEND_NONE) {
                                uint32_t d = crow[x];
                                float cc[4] = { cr, cg, cb, ca };
                                float dd[4] = { (d & 0xFF) / 255.f, ((d >> 8) & 0xFF) / 255.f,
                                                ((d >> 16) & 0xFF) / 255.f, ((d >> 24) & 0xFF) / 255.f };
                                sgl_blend_generic_f(cc, dd, &st->blendf);
                                cr = cc[0]; cg = cc[1]; cb = cc[2]; ca = cc[3];
                            }
                            if (cmask == 0xF) {
                                crow[x] = pack_rgba(cr, cg, cb, ca);
                            } else if (cmask) {           /* per-channel write enable */
                                uint32_t pc = pack_rgba(cr, cg, cb, ca), d = crow[x];
                                uint32_t keep = 0;
                                if (!(cmask & 1)) keep |= 0x000000FFu;
                                if (!(cmask & 2)) keep |= 0x0000FF00u;
                                if (!(cmask & 4)) keep |= 0x00FF0000u;
                                if (!(cmask & 8)) keep |= 0xFF000000u;
                                crow[x] = (pc & ~keep) | (d & keep);
                            }
                            if (depth_test && depth_write) { zrow[x] = z; wrote_depth = 1; }
                        }
                    }
                }
                e0 += Ax0; e1 += Ax1; e2 += Ax2;
            }
        }
#endif
        row_e0 += Ay0; row_e1 += Ay1; row_e2 += Ay2;
    }
    if (wrote_stencil) { sgl_stile_mark_dirty_rect(fb, minx, miny, maxx, maxy); sgl_subhi_inval_stencil(fb); }
    if (wrote_depth)   { sgl_ztile_mark_dirty_rect(fb, minx, miny, maxx, maxy); sgl_subhi_inval_depth(fb, minx, miny, maxx, maxy); }
}

/* Programmable triangle: interpolate arbitrary varyings (perspective-correct)
 * and call the fragment shader per pixel. Scalar (the RVV fragment VM is next). */
/* ===================================================================== *
 * Hierarchical-Z: one coarse depth-max per HIZ_TILE square. Lets a whole
 * triangle be rejected before any pixel work when every covered tile is
 * already fully in front of it (LESS/LEQUAL only). Conservative by
 * construction: cull uses the triangle's global zmin against each tile's
 * stored max, so a kept tile can never wrong-cull a visible fragment.
 *
 * Refreshed exactly from the depth buffer once per draw (after the tile
 * fan-out joins) — no incremental staleness, no MT write race. The cull is
 * a pure read of g_hiz, safe from every hart during raster.
 *
 * Carmack-style: three tiny helpers, one static buffer, sized lazily to the
 * live framebuffer. Helps front-to-back overdraw (depth prepass, occluders
 * first); a no-op for low-overdraw 2D where it just costs one cheap scan.
 * ===================================================================== */
/* Coarser tiles under TCG: 32x32 halves the tile count vs 16x16 and cuts
 * refresh work ~4x while remaining conservative (cull uses tile max vs tri
 * zmin). Real-HW still benefits; slightly fewer culls on small tris. */
#define HIZ_TILE 32
#define HIZ_MAX_TILES 128
int sgl_hiz_enabled = 1;
alignas(SG_RVV_ALIGN) static float g_hiz[HIZ_MAX_TILES * HIZ_MAX_TILES];
static int         g_hiz_tw, g_hiz_th;
/* Which framebuffer g_hiz currently describes. The buffer is global and keyed
 * on dimensions, so two same-size FBOs would otherwise alias. The cull bails
 * (returns 0) whenever the live fb isn't the owner, so a stale buffer can only
 * cost a missed cull, never a wrong one. */
static const void *g_hiz_fb;
/* Deferred dirty rect: many depth-writing draws land per frame; coalesce their
 * rescan into one refresh before the next cull that needs a fresh buffer. */
static int g_hiz_dirty;
static int g_hiz_dx0, g_hiz_dy0, g_hiz_dx1, g_hiz_dy1;

static void hiz_ensure(int w, int h)
{
    if (w <= 0 || h <= 0 || w > HIZ_MAX_TILES * HIZ_TILE ||
        h > HIZ_MAX_TILES * HIZ_TILE) {
        g_hiz_tw = g_hiz_th = g_hiz_dirty = 0;
        return;
    }
    int tw = (w + HIZ_TILE - 1) / HIZ_TILE;
    int th = (h + HIZ_TILE - 1) / HIZ_TILE;
    if (tw != g_hiz_tw || th != g_hiz_th) {
        g_hiz_tw = tw;
        g_hiz_th = th;
        g_hiz_dirty = 0;
    }
}

void sgl_hiz_clear(const sgl_framebuffer *fb, float depth)
{
    g_hiz_fb = 0;
    g_hiz_dirty = 0;
    if (!sgl_hiz_enabled || !fb) { g_hiz_tw = g_hiz_th = 0; return; }
    hiz_ensure(fb->w, fb->h);
#if SGL_RVV
    {
        size_t n = (size_t)g_hiz_tw * (size_t)g_hiz_th;
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            __riscv_vse32_v_f32m8(&g_hiz[i], __riscv_vfmv_v_f_f32m8(depth, vl), vl);
            i += vl;
        }
    }
#else
    for (int i = 0, n = g_hiz_tw * g_hiz_th; i < n; i++) g_hiz[i] = depth;
#endif
    g_hiz_fb = fb;
}

/* Recompute one tile's depth-max from the depth buffer. RVV: e32m2 redmax over
 * each tile row (up to HIZ_TILE floats) — wider LMUL than m1 for TCG throughput. */
static float hiz_tile_max(const float *depth, int w, int h, int tx, int ty)
{
    int x0 = tx * HIZ_TILE, x1 = x0 + HIZ_TILE; if (x1 > w) x1 = w;
    int y0 = ty * HIZ_TILE, y1 = y0 + HIZ_TILE; if (y1 > h) y1 = h;
    float m = 0.f;
#if SGL_RVV
    size_t rw = (size_t)(x1 - x0);
    /* Scalar identity for empty rect. */
    if (rw == 0 || y0 >= y1) return 0.f;
    size_t vl0 = __riscv_vsetvl_e32m2(rw);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.f, vl0);
    for (int y = y0; y < y1; y++) {
        const float *row = &depth[(size_t)y * w + x0];
        size_t off = 0;
        while (off < rw) {
            size_t vl = __riscv_vsetvl_e32m2(rw - off);
            vfloat32m2_t v = __riscv_vle32_v_f32m2(row + off, vl);
            vacc = __riscv_vfmax_vv_f32m2(vacc, v, vl);
            off += vl;
        }
    }
    {
        size_t vl = __riscv_vsetvl_e32m2(rw);
        vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(vacc,
            __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1()), vl);
        m = __riscv_vfmv_f_s_f32m1_f32(red);
    }
#else
    for (int y = y0; y < y1; y++) {
        const float *row = &depth[(size_t)y * w + x0];
        for (int x = x0; x < x1; x++) { float d = *row++; if (d > m) m = d; }
    }
#endif
    return m;
}

/* Bring hierarchical-Z back in sync with the depth buffer over the screen
 * rect [rx0,rx1]x[ry0,ry1] (inclusive, the draw's bounding box). Tiles outside
 * the rect weren't touched by the draw, so their stored max is still exact and
 * we leave them be — this is the whole point: a 5%-of-screen draw rescans 5%
 * of the tiles, not the entire buffer. A full rescan (rect = whole screen) is
 * forced whenever g_hiz doesn't already describe this fb, since then the
 * untouched tiles can't be trusted. */
void sgl_hiz_refresh_rect(const sgl_framebuffer *fb, int rx0, int ry0, int rx1, int ry1)
{
    if (!sgl_hiz_enabled || !fb || !fb->depth) { g_hiz_fb = 0; g_hiz_tw = g_hiz_th = 0; g_hiz_dirty = 0; return; }
    int w = fb->w, h = fb->h;
    hiz_ensure(w, h);
    if (!g_hiz_tw || !g_hiz_th) { g_hiz_fb = 0; return; }
    if (g_hiz_fb != fb) { rx0 = 0; ry0 = 0; rx1 = w - 1; ry1 = h - 1; }  /* untouched tiles unsafe -> full */
    if (rx0 < 0) rx0 = 0; if (ry0 < 0) ry0 = 0;
    if (rx1 > w - 1) rx1 = w - 1; if (ry1 > h - 1) ry1 = h - 1;
    if (rx0 > rx1 || ry0 > ry1) { g_hiz_fb = fb; g_hiz_dirty = 0; return; }
    int tx0 = rx0 / HIZ_TILE, tx1 = rx1 / HIZ_TILE;
    int ty0 = ry0 / HIZ_TILE, ty1 = ry1 / HIZ_TILE;
    for (int ty = ty0; ty <= ty1; ty++)
        for (int tx = tx0; tx <= tx1; tx++)
            g_hiz[ty * g_hiz_tw + tx] = hiz_tile_max(fb->depth, w, h, tx, ty);
    g_hiz_fb = fb;
    g_hiz_dirty = 0;
}

/* Mark a screen rect dirty instead of rescanning immediately. Multiple depth
 * writes coalesce into one refresh on the next cull. Always conservative: a
 * stale (pre-write) tile max can only miss a cull, never wrong-cull. */
void sgl_hiz_mark_dirty_rect(const sgl_framebuffer *fb, int rx0, int ry0, int rx1, int ry1)
{
    if (!sgl_hiz_enabled || !fb || !fb->depth) return;
    if (g_hiz_fb != fb) {
        /* Different fb or never cleared: force full ownership transfer later. */
        sgl_hiz_refresh_rect(fb, 0, 0, fb->w - 1, fb->h - 1);
        return;
    }
    if (rx0 < 0) rx0 = 0; if (ry0 < 0) ry0 = 0;
    if (rx1 > fb->w - 1) rx1 = fb->w - 1; if (ry1 > fb->h - 1) ry1 = fb->h - 1;
    if (rx0 > rx1 || ry0 > ry1) return;
    if (!g_hiz_dirty) {
        g_hiz_dx0 = rx0; g_hiz_dy0 = ry0; g_hiz_dx1 = rx1; g_hiz_dy1 = ry1;
        g_hiz_dirty = 1;
    } else {
        if (rx0 < g_hiz_dx0) g_hiz_dx0 = rx0;
        if (ry0 < g_hiz_dy0) g_hiz_dy0 = ry0;
        if (rx1 > g_hiz_dx1) g_hiz_dx1 = rx1;
        if (ry1 > g_hiz_dy1) g_hiz_dy1 = ry1;
    }
}

static void hiz_flush_dirty(const sgl_framebuffer *fb)
{
    if (!g_hiz_dirty || !fb) return;
    sgl_hiz_refresh_rect(fb, g_hiz_dx0, g_hiz_dy0, g_hiz_dx1, g_hiz_dy1);
}

/* Full-screen refresh (rescans every tile). */
void sgl_hiz_refresh(const sgl_framebuffer *fb)
{
    g_hiz_fb = 0;   /* force the rect path to treat this as a full rescan */
    if (fb) sgl_hiz_refresh_rect(fb, 0, 0, fb->w - 1, fb->h - 1);
}

/* 1 = every covered tile is fully in front of the triangle -> reject it.
 * Bails unless g_hiz currently describes this very framebuffer. Flushes any
 * deferred dirty rect first so cull sees post-write tile maxes. */
static int hiz_cull(const sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy, float zmin)
{
    hiz_flush_dirty(fb);
    if (!g_hiz_tw || fb != g_hiz_fb) return 0;
    int tx0 = minx / HIZ_TILE, tx1 = maxx / HIZ_TILE;
    int ty0 = miny / HIZ_TILE, ty1 = maxy / HIZ_TILE;
    if (tx1 >= g_hiz_tw) tx1 = g_hiz_tw - 1;
    if (ty1 >= g_hiz_th) ty1 = g_hiz_th - 1;
    if (tx0 < 0) tx0 = 0;
    if (ty0 < 0) ty0 = 0;
    for (int ty = ty0; ty <= ty1; ty++) {
        const float *trow = &g_hiz[ty * g_hiz_tw];
        for (int tx = tx0; tx <= tx1; tx++)
            if (zmin < trow[tx]) return 0;   /* this tile may still be visible */
    }
    return 1;
}

/* Worker scratch for pooled rows and single-batch output staging.
 * Queues remain within one draw and tile. Optional cross-triangle reuse flushes
 * before a source span can touch pending pixels, preserving depth/blend order.
 * Batch-dependent samplers require preserved source sampling groups. */
#if SGL_RVV
typedef struct {
    sg_vary_soa vary;
    uint32_t offset[SGL_SIMT_LANES];
    float depth[SGL_SIMT_LANES],bias[SGL_SIMT_LANES];
    float fx[SGL_SIMT_LANES],fy[SGL_SIMT_LANES];
    int count;
    int grouped, tile_x, tile_y;
    uint16_t pending_rows;
    uint64_t pending[16];
    sgl_framebuffer *fb;
    sgl_drawstate state;
    sgl_frag_simt_fn shader;
    void *ctx;
    int deriv_valid; /* 0 none; 1 restore cached derivatives; 2 already in shader TLS */
    unsigned deriv_mask;
    float ddx[SGL_MAX_VARY],ddy[SGL_MAX_VARY];
    uint32_t mip_key[6];
    int sample_count;
    sgl_sample_group samples[SGL_SIMT_LANES];
    int masked, linear; /* staged batches can retain dead lanes and contiguous stores */
    uint32_t write_mask[SGL_SIMT_LANES];
} sgl_row_queue;

/* Worker-private scratch, reused across triangles. No extra large raster stack
 * frame on draws that cannot pool rows. Shader callbacks cannot reenter raster. */
static SG_FRAG_TLS sgl_row_queue row_queue;

static inline void row_queue_clear_pending(sgl_row_queue *q)
{
    unsigned m = q->pending_rows;
    while (m) {
        int r = sgl_ctz32(m);
        m &= m - 1u;
        q->pending[r] = 0;
    }
    q->pending_rows = 0;
}

/* Shared flush_rows store core: instantiated once at VLMAX (pure vsetvli rd,x0
 * -> QEMU vl_eq_vlmax=true inline AVX2 gvec + MO_128 for all full-width staged
 * and pooled spans, skipping q->offset load & vmset on unmasked linear spans)
 * and once for dynamic-vl tails. */
static __attribute__((always_inline)) inline void flush_rows_store_core_m2(
        const sgl_row_queue *q, sgl_framebuffer *fb, const sgl_drawstate *st,
        const sg_fragout_soa *out, int sh_rc, int add_u8,
        const int is_vlmax, size_t n_arg)
{
#define FVL (is_vlmax ? SGL_VLMAX_E32M2 : n_arg)
    const int cmask = st->color_mask;
    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    uint32_t *fb_color = tb_on ? g_tilebuf.color : fb->color;
    float    *fb_depth = tb_on ? g_tilebuf.depth : fb->depth;
    const size_t first = q->offset[0] >> 2;
    const int linear = q->linear;
    const int unmasked_linear = linear && !q->masked && !st->has_discard;
    vuint32m2_t off = linear ? __riscv_vundefined_u32m2() : __riscv_vle32_v_u32m2(q->offset, FVL);
    vbool16_t wr;
    if (q->masked) {
        wr = __riscv_vmsne_vx_u32m2_b16(__riscv_vle32_v_u32m2(q->write_mask, FVL), 0, FVL);
    } else {
        wr = __riscv_vmset_m_b16(FVL);
    }
    if (st->has_discard) {
        vbool16_t live = __riscv_vmfeq_vf_f32m2_b16(__riscv_vle32_v_f32m2(out->c[4], FVL), 0.f, FVL);
        wr = q->masked ? __riscv_vmand_mm_b16(wr, live, FVL) : live;
        if (st->depth_test && st->depth_write) {
            vfloat32m2_t z = __riscv_vle32_v_f32m2(q->depth, FVL);
            if (linear) __riscv_vse32_v_f32m2_m(wr, fb_depth + first, z, FVL);
            else        __riscv_vsuxei32_v_f32m2_m(wr, fb_depth, off, z, FVL);
            if (g_subhi.active && g_subhi.fb == fb) g_subhi.z_valid_mask = 0u;
            if (tb_on) g_tilebuf.depth_dirty = 1u;
        }
    }
    if (!cmask) return;
    if (tb_on) g_tilebuf.color_dirty = 1u;
    int alpha_swar = (!add_u8 && sgl_blend_alpha_swar && st->blend != SGL_BLEND_NONE && !sgl_diag_enabled)
                     ? sgl_blend_is_alpha_swar(&st->blendf, cmask) : 0;
    vuint32m2_t col;
    if (add_u8) {
        vuint32m2_t dst = linear ? __riscv_vle32_v_u32m2(fb_color + first, FVL)
                                 : __riscv_vluxei32_v_u32m2(fb_color, off, FVL);
        if (sh_rc == 3) {
            vuint32m2_t src = __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vle32_v_f32m2(out->c[0], FVL));
            if ((add_u8 == 1 && (cmask & 7) != 7) || (add_u8 == 2 && cmask != 15)) {
                uint32_t en = ((cmask & 1) ? 0x000000FFu : 0u) |
                              ((cmask & 2) ? 0x0000FF00u : 0u) |
                              ((cmask & 4) ? 0x00FF0000u : 0u) |
                              ((cmask & 8) ? 0xFF000000u : 0u);
                src = __riscv_vand_vx_u32m2(src, en, FVL);
            }
            col = sgl_blend_sat_add_rgba8_m2_core(dst, src, add_u8, FVL);
        } else {
            vfloat32m2_t cr = __riscv_vle32_v_f32m2(out->c[0], FVL);
            vfloat32m2_t cg = __riscv_vle32_v_f32m2(out->c[1], FVL);
            vfloat32m2_t cb = __riscv_vle32_v_f32m2(out->c[2], FVL);
            vfloat32m2_t ca = add_u8 == 2 ? __riscv_vle32_v_f32m2(out->c[3], FVL) : __riscv_vundefined_f32m2();
            vfloat32m2_t bias = sgl_dither_enabled ? __riscv_vle32_v_f32m2(q->bias, FVL)
                                                   : __riscv_vfmv_v_f_f32m2(0.5f, FVL);
            col = sgl_blend_add_u8_m2_core(cr, cg, cb, ca, dst, bias, cmask, add_u8, FVL);
        }
    } else if (alpha_swar) {
        vfloat32m2_t cr = __riscv_vle32_v_f32m2(out->c[0], FVL);
        vfloat32m2_t cg = __riscv_vle32_v_f32m2(out->c[1], FVL);
        vfloat32m2_t cb = __riscv_vle32_v_f32m2(out->c[2], FVL);
        vfloat32m2_t ca = __riscv_vle32_v_f32m2(out->c[3], FVL);
        vuint32m2_t dst = linear ? __riscv_vle32_v_u32m2(fb_color + first, FVL)
                                 : __riscv_vluxei32_v_u32m2(fb_color, off, FVL);
        vfloat32m2_t bias = sgl_dither_enabled ? __riscv_vle32_v_f32m2(q->bias, FVL)
                                               : __riscv_vfmv_v_f_f32m2(0.5f, FVL);
        col = sgl_blend_alpha_swar_m2_core(cr, cg, cb, ca, dst, bias, cmask, alpha_swar, FVL);
    } else {
        vuint32m2_t dst = __riscv_vundefined_u32m2();
        if (st->blend != SGL_BLEND_NONE || cmask != 15)
            dst = linear ? __riscv_vle32_v_u32m2(fb_color + first, FVL)
                         : __riscv_vluxei32_v_u32m2(fb_color, off, FVL);
        if (st->blend != SGL_BLEND_NONE) {
            vfloat32m2_t bias = sgl_dither_enabled ? __riscv_vle32_v_f32m2(q->bias, FVL)
                                                   : __riscv_vfmv_v_f_f32m2(0.5f, FVL);
            col = sgl_blend_fast_m2(&out->c[0][0], dst, bias, &st->blendf, FVL);
        } else if (sh_rc == 3) {
            col = __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vle32_v_f32m2(out->c[0], FVL));
        } else {
            vfloat32m2_t bias = sgl_dither_enabled ? __riscv_vle32_v_f32m2(q->bias, FVL)
                                                   : __riscv_vfmv_v_f_f32m2(0.5f, FVL);
            col = sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[0], FVL), bias, FVL);
            col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
                sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[1], FVL), bias, FVL), 8, FVL), FVL);
            col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
                sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[2], FVL), bias, FVL), 16, FVL), FVL);
            if (cmask & 8) {
                col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
                    sgl_blend_quant_a_m2(__riscv_vle32_v_f32m2(out->c[3], FVL), FVL), 24, FVL), FVL);
            }
        }
        if (cmask != 15) {
            uint32_t keep = 0;
            if (!(cmask & 1)) keep |= 0x000000FFu;
            if (!(cmask & 2)) keep |= 0x0000FF00u;
            if (!(cmask & 4)) keep |= 0x00FF0000u;
            if (!(cmask & 8)) keep |= 0xFF000000u;
            col = __riscv_vor_vv_u32m2(__riscv_vand_vx_u32m2(col, ~keep, FVL),
                                       __riscv_vand_vx_u32m2(dst, keep, FVL), FVL);
        }
    }
    if (unmasked_linear) __riscv_vse32_v_u32m2(fb_color + first, col, FVL);
    else if (linear)     __riscv_vse32_v_u32m2_m(wr, fb_color + first, col, FVL);
    else                 __riscv_vsuxei32_v_u32m2_m(wr, fb_color, off, col, FVL);
#undef FVL
}

static __attribute__((noinline)) void flush_rows_store_vlmax_m2(
        const sgl_row_queue *q, sgl_framebuffer *fb, const sgl_drawstate *st,
        const sg_fragout_soa *out, int sh_rc, int add_u8)
{
    flush_rows_store_core_m2(q, fb, st, out, sh_rc, add_u8, 1, 0);
}

static __attribute__((noinline)) void flush_rows_store_tail_m2(
        const sgl_row_queue *q, sgl_framebuffer *fb, const sgl_drawstate *st,
        const sg_fragout_soa *out, int sh_rc, int add_u8, size_t n)
{
    flush_rows_store_core_m2(q, fb, st, out, sh_rc, add_u8, 0, n);
}

static __attribute__((noinline)) SGL_RVV_NO_SLP uint64_t flush_rows(sgl_row_queue *q,
    sgl_framebuffer *fb,const sgl_drawstate *st,sgl_frag_simt_fn shader,void *ctx)
{
    if(!q->count)return 0;
    const int cmask=st->color_mask;
    PARETO_BEGIN();
    size_t n=(size_t)q->count;
    const int is_full = (n == SGL_VLMAX_E32M2);
    if(!st->skip_fragcoord) {
        if (__builtin_expect(is_full, 1)) {
            const size_t vlmax = SGL_VLMAX_E32M2;
            __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vle32_v_f32m2(q->fx, vlmax), vlmax);
            __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vle32_v_f32m2(q->fy, vlmax), vlmax);
        } else {
            __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vle32_v_f32m2(q->fx, n), n);
            __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vle32_v_f32m2(q->fy, n), n);
        }
    }
    sgl_simt_deriv_valid=q->deriv_valid!=0;
    if(q->deriv_valid==1 && !st->skip_derivatives) {
        unsigned dm = q->deriv_mask ? q->deriv_mask : st->derivative_mask;
        if (dm) {
            while (dm) {
                int k = sgl_ctz32(dm); dm &= dm - 1u;
                sgl_simt_vary_ddx[k] = q->ddx[k];
                sgl_simt_vary_ddy[k] = q->ddy[k];
            }
        } else {
            memcpy(sgl_simt_vary_ddx,q->ddx,sizeof q->ddx);
            memcpy(sgl_simt_vary_ddy,q->ddy,sizeof q->ddy);
        }
    }
    sg_fragout_soa out;
    uint64_t start=sgl_prof_enabled?sgl_prof_now():0;
    PARETO_STAGE(3);
    sgl_simt_sample_groups=q->sample_count?q->samples:0;
    sgl_simt_sample_group_count=q->sample_count;
    if(q->sample_count==1) {
        const sgl_sample_group *g=q->samples;
        sgl_simt_deriv_valid=g->deriv_valid;
        if(g->deriv_valid) {
            sgl_simt_vary_ddx[8] =g->dx[0]; sgl_simt_vary_ddy[8] =g->dy[0];
            sgl_simt_vary_ddx[9] =g->dx[1]; sgl_simt_vary_ddy[9] =g->dy[1];
            sgl_simt_vary_ddx[20]=g->dx[2]; sgl_simt_vary_ddy[20]=g->dy[2];
            sgl_simt_vary_ddx[21]=g->dx[3]; sgl_simt_vary_ddy[21]=g->dy[3];
            sgl_simt_vary_ddx[24]=g->dx[4]; sgl_simt_vary_ddy[24]=g->dy[4];
            sgl_simt_vary_ddx[25]=g->dx[5]; sgl_simt_vary_ddy[25]=g->dy[5];
        }
        sgl_simt_sample_group_count=0;sgl_simt_sample_groups=0;
    }
    int add_u8_raw = (cmask && st->blend != SGL_BLEND_NONE)
                     ? sgl_blend_is_add_u8(&st->blendf, cmask) : 0;
    int add_u8 = (sgl_blend_add_u8 && !sgl_diag_enabled) ? add_u8_raw : 0;
    sgl_simt_alpha_needed = ((cmask & 8) && add_u8_raw != 1) || st->has_discard || sgl_diag_enabled ||
                            (st->blend != SGL_BLEND_NONE && sgl_blend_uses_src_alpha(&st->blendf));
    sgl_simt_want_u8_rgb = (!sgl_dither_enabled && !sgl_diag_enabled && !st->has_discard && cmask)
        ? (add_u8 ? add_u8
                  : (st->blend == SGL_BLEND_NONE ? ((cmask & 8) ? 2 : 1) : 0))
        : 0;
    int discard_only = sgl_atest_discard_only && !cmask && st->has_discard && !sgl_diag_enabled;
    if (discard_only) sgl_simt_discard_only = 1;
    int sh_rc = shader(ctx,&q->vary.c[0][0],(int)n,&out.c[0][0]);
    if (discard_only) sgl_simt_discard_only = 0;
    sgl_simt_want_u8_rgb = 0;
    sgl_simt_sample_group_count=0;sgl_simt_sample_groups=0;
    PARETO_STAGE(4);
    uint64_t elapsed=sgl_prof_enabled?sgl_prof_now()-start:0;
    if (!(sh_rc == 2 && !st->has_discard && !sgl_diag_enabled &&
          st->blend != SGL_BLEND_NONE && sgl_blend_add_zero_noop(&st->blendf, cmask))) {
        if (__builtin_expect(is_full, 1))
            flush_rows_store_vlmax_m2(q, fb, st, &out, sh_rc, add_u8);
        else
            flush_rows_store_tail_m2(q, fb, st, &out, sh_rc, add_u8, n);
    }
    q->count=0;q->sample_count=0;q->deriv_valid=0;q->deriv_mask=0;q->masked=0;q->linear=0;
    if(q->grouped)row_queue_clear_pending(q);
    PARETO_END();
    return elapsed;
}

static __attribute__((noinline)) void flush_row_group_slow(sgl_row_queue *q)
{
    uint64_t elapsed=flush_rows(q,q->fb,&q->state,q->shader,q->ctx);
    if(sgl_prof_enabled)__atomic_fetch_add(&sgl_prof_shade,elapsed,__ATOMIC_RELAXED);
}

static inline void flush_row_group(void)
{
    sgl_row_queue *q=&row_queue;
    if(__builtin_expect(q->grouped && q->count, 0))
        flush_row_group_slow(q);
}
#endif

void sgl_raster_rows_end(void)
{
#if SGL_RVV
    flush_row_group();row_queue.grouped=0;
#endif
}

void sgl_raster_rows_begin(sgl_framebuffer *fb,int nvary,const sgl_drawstate *st,
    sgl_frag_simt_fn shader,void *ctx,int x,int y,int w,int h)
{
#if SGL_RVV
    sgl_raster_rows_end();
    if(!sgl_fragment_rows||(!sgl_fragment_cross_triangles&&st->batch_rows_safe!=3)||!st->batch_rows_safe||
       (st->batch_rows_safe==2&&(!sgl_lod_deriv_enabled||st->skip_derivatives))||
       sgl_diag_enabled||nvary<8||!shader||!(st->color_mask||st->has_discard)||
       w<=0||w>64||h<=0||h>16)return;
    sgl_row_queue *q=&row_queue;
    q->count=0;q->sample_count=0;q->deriv_valid=0;q->deriv_mask=0;q->masked=0;q->linear=0;q->grouped=1;q->tile_x=x;q->tile_y=y;
    row_queue_clear_pending(q);
    q->fb=fb;q->state=*st;q->shader=shader;q->ctx=ctx;
#else
    (void)fb;(void)nvary;(void)st;(void)shader;(void)ctx;(void)x;(void)y;(void)w;(void)h;
#endif
}

int sgl_ztile_get_tile(sgl_framebuffer *fb, int tx, int ty, float *out_zmin, float *out_zmax)
{
    if (!sgl_depth_tiles_enabled || !fb || !fb->depth || !fb->depth_tiles)
        return 0;
#if SGL_RVV
    if (row_queue.grouped && row_queue.count &&
        row_queue.state.has_discard && row_queue.state.depth_test && row_queue.state.depth_write)
        return 0;
#endif
    if (tx < 0 || ty < 0 || tx >= fb->depth_tiles_w || ty >= fb->depth_tiles_h)
        return 0;
    const float *entry = fb->depth_tiles + ((size_t)ty * (size_t)fb->depth_tiles_w + (size_t)tx) * 2u;
    float lo = entry[0], hi = entry[1];
    if (lo <= hi) {
        *out_zmin = lo;
        *out_zmax = hi;
        return 1;
    }
    if (lo == SGL_ZTILE_DIRTY_LO && hi == SGL_ZTILE_DIRTY_HI)
        return sgl_ztile_scan_tile(fb, tx, ty, out_zmin, out_zmax);
    return 0;
}

static __attribute__((noinline)) int sgl_ztile_get_rect(sgl_framebuffer *fb, int minx, int miny, int maxx, int maxy,
                                     float *out_zmin, float *out_zmax)
{
    if (!sgl_depth_tiles_enabled || !fb || !fb->depth || !fb->depth_tiles)
        return 0;
    int tx0 = minx >> SGL_ZTILE_W_SHIFT, tx1 = maxx >> SGL_ZTILE_W_SHIFT;
    int ty0 = miny >> SGL_ZTILE_H_SHIFT, ty1 = maxy >> SGL_ZTILE_H_SHIFT;
    if (tx0 == tx1 && ty0 == ty1)
        return sgl_ztile_get_tile(fb, tx0, ty0, out_zmin, out_zmax);
    float lo = FLT_MAX, hi = -FLT_MAX;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            float tlo, thi;
            if (!sgl_ztile_get_tile(fb, tx, ty, &tlo, &thi)) return 0;
            if (tlo < lo) lo = tlo;
            if (thi > hi) hi = thi;
        }
    }
    if (!(lo <= hi)) return 0;
    *out_zmin = lo;
    *out_zmax = hi;
    return 1;
}

/* Compact parameter block shared by sgl_ztile_check_tri_rect and
 * sgl_subhi_classify_zblocks (1 pointer register instead of 22-25 ABI args,
 * eliminating ~80 stack argument/register spills across setup & z-cull). */
typedef struct {
    sgl_framebuffer *fb;
    int minx, miny, maxx, maxy;
    float ax, ay, az, bz, cz;
    float dz_dx, dz_dy;
    float db_min, db_max;
    int use_plane, depth_test, depth_func, depth_write, cmask;
    int stencil_test, stile_res, db_on, allow_zfail_fast;
    const sgl_stencil_face *stencil;
} sgl_zcheck_args;

/* Tighten [tlo, thi] to [x0..x1] x [y0..y1] using the affine depth plane. */
static inline void sgl_zplane_tighten_bounds(
    int x0, int y0, int x1, int y1,
    float ax, float ay, float az, float dz_dx, float dz_dy,
    float g_zmin, float g_zmax, float *tlo, float *thi)
{
    float x_lo = (dz_dx >= 0.f) ? ((float)x0 + 0.5f) : ((float)x1 + 0.5f);
    float x_hi = (dz_dx >= 0.f) ? ((float)x1 + 0.5f) : ((float)x0 + 0.5f);
    float y_lo = (dz_dy >= 0.f) ? ((float)y0 + 0.5f) : ((float)y1 + 0.5f);
    float y_hi = (dz_dy >= 0.f) ? ((float)y1 + 0.5f) : ((float)y0 + 0.5f);
    float tx_lo = dz_dx * (x_lo - ax), tx_hi = dz_dx * (x_hi - ax);
    float ty_lo = dz_dy * (y_lo - ay), ty_hi = dz_dy * (y_hi - ay);
    float rmin = az + tx_lo + ty_lo;
    float rmax = az + tx_hi + ty_hi;
    float mag = sgl_math_abs_f(az) +
                sgl_math_abs_f(tx_lo) + sgl_math_abs_f(tx_hi) +
                sgl_math_abs_f(ty_lo) + sgl_math_abs_f(ty_hi);
    float rpad = (rmax > rmin ? (rmax - rmin) : 0.f) * 1e-4f + mag * 1e-5f + 1e-5f;
    float clo = rmin - rpad, chi = rmax + rpad;
    if (clo <= chi) {
        if (clo > *tlo) *tlo = clo;
        if (chi < *thi) *thi = chi;
        if (*tlo > *thi) {
            *tlo = g_zmin;
            *thi = g_zmax;
        }
    }
}

/* Per-triangle ztile check (noinline so 6 raster specializations share one copy).
 * Returns bitmask:
 *   1 = skip entire triangle/tile
 *   2 = depth_bounds all-pass (caller clears db_on)
 *   4 = depth_func all-pass (caller sets depth_func = SGL_DEPTH_ALWAYS)
 *   8 = depth_func all-fail (caller enables z_always_fail fast path) */
static __attribute__((noinline)) int sgl_ztile_check_tri_rect(const sgl_zcheck_args *za)
{
    float tzmin, tzmax;
    if (!sgl_ztile_get_rect(za->fb, za->minx, za->miny, za->maxx, za->maxy, &tzmin, &tzmax))
        return 0;
    int flags = 0;
    if (za->db_on) {
        if (tzmax < za->db_min || tzmin > za->db_max) {
            SGL_DIAG_INC(sgl_dbg_tris_ztile_culled);
            return 1;
        }
        if (tzmin >= za->db_min && tzmax <= za->db_max)
            flags |= 2;
    }
    if (za->depth_test && za->depth_func != SGL_DEPTH_ALWAYS) {
        const float az = za->az, bz = za->bz, cz = za->cz;
        float g_zmin = fminf_(az, fminf_(bz, cz));
        float g_zmax = fmaxf_(az, fmaxf_(bz, cz));
        float tri_zmin = g_zmin, tri_zmax = g_zmax;
        if (za->use_plane && tri_zmax > tri_zmin) {
            sgl_zplane_tighten_bounds(za->minx, za->miny, za->maxx, za->maxy,
                                      za->ax, za->ay, az, za->dz_dx, za->dz_dy,
                                      g_zmin, g_zmax, &tri_zmin, &tri_zmax);
        }
        int zres = sgl_ztile_classify_tri(za->depth_func, tri_zmin, tri_zmax,
                                          tzmin, tzmax, sgl_depth_plane_stable);
        const sgl_stencil_face *stencil = za->stencil;
        const int stencil_test = za->stencil_test;
        const int sfail_noop = !stencil_test || !stencil->write_mask ||
                               stencil->sfail == SGL_STENCIL_KEEP ||
                               stencil->func == SGL_DEPTH_ALWAYS || za->stile_res == 1;
        if (zres == 0) {
            if (sfail_noop && (!stencil_test || !stencil->write_mask || stencil->zfail == SGL_STENCIL_KEEP)) {
                SGL_DIAG_INC(sgl_dbg_tris_ztile_culled);
                return 1;
            }
            if (za->allow_zfail_fast) flags |= 8;
        } else if (zres == 1) {
            if (!za->cmask && !za->depth_write && sfail_noop &&
                (!stencil_test || !stencil->write_mask || stencil->zpass == SGL_STENCIL_KEEP)) {
                SGL_DIAG_INC(sgl_dbg_tris_ztile_culled);
                return 1;
            }
            flags |= 4;
        }
    }
    return flags;
}

/* Per-16x4-subblock Hi-Z classification for the active 64x16 tile.
 * Returns the same flag bitmask as sgl_ztile_check_tri_rect (1=skip whole tri,
 * 2=db all-pass, 4=z all-pass, 8=z all-fail) and sets *out_skip_mask with bit
 * bi=1 for every 16x4 block that can be skipped completely in the scanline loop. */
static __attribute__((noinline)) int sgl_subhi_classify_zblocks(
    const sgl_zcheck_args *za,
    uint16_t *out_skip_mask, int *out_cx0, int *out_cy0)
{
    const sgl_framebuffer *fb = za->fb;
    sgl_tile_subhi *sh = &g_subhi;
    if (!sgl_subhi_enabled || !sh->active || sh->fb != fb || !fb->depth)
        return 0;
#if SGL_RVV
    if (row_queue.grouped && row_queue.count &&
        row_queue.state.has_discard && row_queue.state.depth_test && row_queue.state.depth_write)
        return 0;
#endif
    const int minx = za->minx, miny = za->miny, maxx = za->maxx, maxy = za->maxy;
    if (minx < sh->cx0 || maxx >= sh->cx1 || miny < sh->cy0 || maxy >= sh->cy1)
        return 0;
    uint16_t need = sgl_subhi_block_mask(sh, minx, miny, maxx, maxy);
    if (!need) return 1;
    if ((need & (uint16_t)~sh->z_valid_mask) != 0u)
        sgl_subhi_scan_zblocks(sh, fb, need);

    const int depth_func = za->depth_func;
    const int check_z = za->depth_test && depth_func != SGL_DEPTH_ALWAYS;
    const int stencil_test = za->stencil_test;
    const sgl_stencil_face *stencil = za->stencil;
    const int sfail_noop = !stencil_test || !stencil->write_mask ||
                           stencil->sfail == SGL_STENCIL_KEEP ||
                           stencil->func == SGL_DEPTH_ALWAYS || za->stile_res == 1;
    const int zfail_skip = sfail_noop &&
                           (!stencil_test || !stencil->write_mask || stencil->zfail == SGL_STENCIL_KEEP);
    const int zpass_skip = !za->cmask && !za->depth_write && sfail_noop &&
                           (!stencil_test || !stencil->write_mask || stencil->zpass == SGL_STENCIL_KEEP);
    const float az = za->az;
    const float g_zmin = fminf_(az, fminf_(za->bz, za->cz));
    const float g_zmax = fmaxf_(az, fmaxf_(za->bz, za->cz));

    uint16_t skip_mask = 0u, db_pass_mask = 0u, zpass_mask = 0u, zfail_mask = 0u;
    uint16_t iter = need;
    while (iter) {
        int bi = sgl_ctz32(iter);
        iter &= (uint16_t)(iter - 1u);
        uint16_t bit = (uint16_t)(1u << bi);
        float bzmin = sh->zmin[bi], bzmax = sh->zmax[bi];
        if (!(bzmin <= bzmax)) continue;
        if (za->db_on) {
            if (bzmax < za->db_min || bzmin > za->db_max) {
                skip_mask |= bit;
                continue;
            }
            if (bzmin >= za->db_min && bzmax <= za->db_max)
                db_pass_mask |= bit;
        }
        if (check_z) {
            float tlo = g_zmin, thi = g_zmax;
            if (za->use_plane && thi > tlo) {
                int bx = bi & 3, by = bi >> 2;
                int x0 = sh->cx0 + (bx << 4), x1 = x0 + 15;
                int y0 = sh->cy0 + (by << 2), y1 = y0 + 3;
                if (x0 < minx) x0 = minx;
                if (x1 > maxx) x1 = maxx;
                if (y0 < miny) y0 = miny;
                if (y1 > maxy) y1 = maxy;
                sgl_zplane_tighten_bounds(x0, y0, x1, y1,
                                          za->ax, za->ay, az, za->dz_dx, za->dz_dy,
                                          g_zmin, g_zmax, &tlo, &thi);
            }
            int zres = sgl_ztile_classify_tri(depth_func, tlo, thi,
                                              bzmin, bzmax, sgl_depth_plane_stable);
            if (zres == 0) {
                if (zfail_skip) {
                    skip_mask |= bit;
                    continue;
                }
                if (za->allow_zfail_fast) zfail_mask |= bit;
            } else if (zres == 1) {
                if (zpass_skip) {
                    skip_mask |= bit;
                    continue;
                }
                zpass_mask |= bit;
            }
        }
    }
    if ((skip_mask & need) == need) {
        SGL_DIAG_INC(sgl_dbg_tris_ztile_culled);
        return 1;
    }
    int flags = 0;
    if (za->db_on && ((db_pass_mask | skip_mask) & need) == need)
        flags |= 2;
    if (check_z && ((zpass_mask | skip_mask) & need) == need)
        flags |= 4;
    if (za->allow_zfail_fast && check_z && ((zfail_mask | skip_mask) & need) == need)
        flags |= 8;
    if (skip_mask) {
        *out_skip_mask = skip_mask;
        *out_cx0 = sh->cx0;
        *out_cy0 = sh->cy0;
    }
    return flags;
}

#if SGL_RVV
/* Premultiply vertex varyings by vertex invw for the bits in `mask`.
 * Kept inline so calling it on the lazy-vary path never causes live
 * vector registers (w1/w2/e0/wr) to spill across a function call. */
static inline void sgl_premul_vary_mask(
        const sgl_pvert *a, const sgl_pvert *b, const sgl_pvert *c,
        int nvary, unsigned mask, unsigned all_vary, float vp[3][SGL_MAX_VARY])
{
    const float iwa = a->invw, iwb = b->invw, iwc = c->invw;
    if (mask == all_vary) {
        for (int k = 0; k < nvary; ++k) {
            vp[0][k] = a->vary[k] * iwa;
            vp[1][k] = b->vary[k] * iwb;
            vp[2][k] = c->vary[k] * iwc;
        }
    } else {
        while (mask) {
            int k = sgl_ctz32(mask);
            mask &= mask - 1u;
            vp[0][k] = a->vary[k] * iwa;
            vp[1][k] = b->vary[k] * iwb;
            vp[2][k] = c->vary[k] * iwc;
        }
    }
}
#endif

int sgl_tri_setup_init(sgl_tri_setup *s,const sgl_pvert *A,const sgl_pvert *B,
                       const sgl_pvert *C,int nvary,const sgl_drawstate *st)
{
    if(nvary<0||nvary>SGL_MAX_VARY)return 0;
    float area=(B->x-A->x)*(C->y-A->y)-(B->y-A->y)*(C->x-A->x);
    if(area==0.f)return 0;
    if(area<0.f){const sgl_pvert *t=B;B=C;C=t;area=-area;}
    s->a=*A;s->b=*B;s->c=*C;
    s->inv_area=1.f/area;
    sgl_pvert *a=&s->a,*b=&s->b,*c=&s->c;
    float zoff=sgl_poly_offset_z(st,s->inv_area,a->x,a->y,a->z,b->x,b->y,b->z,c->x,c->y,c->z);
    a->z+=zoff;b->z+=zoff;c->z+=zoff;
    s->minx=ifloor(fminf_(a->x,fminf_(b->x,c->x)));
    s->maxx=ifloor(fmaxf_(a->x,fmaxf_(b->x,c->x)));
    s->miny=ifloor(fminf_(a->y,fminf_(b->y,c->y)));
    s->maxy=ifloor(fmaxf_(a->y,fmaxf_(b->y,c->y)));
    s->ax[0]=-(c->y-b->y);s->ax[1]=-(a->y-c->y);s->ax[2]=-(b->y-a->y);
    s->ay[0]=c->x-b->x;s->ay[1]=a->x-c->x;s->ay[2]=b->x-a->x;
    s->vary_ready=0;
    s->planes_ready=0;
#if SGL_RVV
    s->vary_ready=st->color_mask||st->has_discard;
    if(s->vary_ready && nvary > 0) {
        const int affine = sgl_affine_interp && a->invw == b->invw && b->invw == c->invw && a->invw >= 1e-7f;
        const unsigned all_vary = nvary == 32 ? ~0u : (1u << nvary) - 1u;
        const unsigned vlive = sgl_vary_liveness_enabled ? st->vary_live_mask : 0u;
        const unsigned dmask = st->derivative_mask ? st->derivative_mask : (vlive ? vlive : all_vary);
        const int do_deriv = sgl_lod_deriv_enabled && !st->skip_derivatives && sgl_deriv_planes_fast;
        const unsigned setup_mask = (vlive ? vlive : all_vary) | (do_deriv ? dmask : 0u);
        const float *p0 = a->vary, *p1 = b->vary, *p2 = c->vary;
        if (!affine && setup_mask) {
            sgl_premul_vary_mask(a, b, c, nvary, setup_mask, all_vary, s->vp);
            p0 = s->vp[0]; p1 = s->vp[1]; p2 = s->vp[2];
        }
        if (do_deriv) {
            float iw[3]={affine?1.f:a->invw, affine?1.f:b->invw, affine?1.f:c->invw};
            sgl_deriv_planes_init(&s->planes,s->ax,s->ay,s->inv_area,iw,p0,p1,p2,dmask);
            s->planes_ready=1;
        }
    }
#endif
    return 1;
}

#if SGL_RVV

/* Per-triangle interpolation context + worker-private scratch in TLS.
 * Non-reentrant per hart (shader callbacks cannot reenter raster); removes
 * ~3 KB of per-call stack frames and 14+ stack arguments from the 4 raster
 * clones and sgl_interp_vary_* / sgl_store_shaded_*. */
typedef struct {
    const sgl_pvert *pa, *pb, *pc;
    const float *a_vary, *vpa, *vpb, *vpc;
    float a_invw, b_invw, c_invw, diw1, diw2;
    float deriv_iw[3];
    unsigned all_vary, interp_mask, deriv_mask, deriv_live, setup_mask;
    uint32_t const_mask;
    int anchored, affine, do_derivatives, nvary;
    int vary_ready, interp_ready, planes_ready;
    const sgl_deriv_planes *planes;
    float vp[3][SGL_MAX_VARY];
    float dvp[SGL_MAX_VARY][2];
    sgl_deriv_planes local_planes;
} sgl_interp_ctx;

/* Lazy one-time varying premul + anchored const/delta setup (called once on the
 * first visible color scanline when 0 vector regs are live, keeping
 * sgl_interp_vary_vlmax_m2 a 0-spill leaf kernel). */
static __attribute__((noinline)) SGL_RVV_NO_SLP void sgl_ic_prepare(sgl_interp_ctx *ic)
{
    if (!ic->vary_ready) {
        if (ic->setup_mask) {
            sgl_premul_vary_mask(ic->pa, ic->pb, ic->pc, ic->nvary,
                                 ic->setup_mask, ic->all_vary, ic->vp);
        }
        ic->vary_ready = 1;
    }
    if (ic->anchored) {
        unsigned m = ic->interp_mask;
        uint32_t cm = 0u;
        const float *pa_v = ic->a_vary, *pb_v = ic->pb->vary, *pc_v = ic->pc->vary;
        while (m) {
            int k = sgl_ctz32(m); m &= m - 1u;
            float va = pa_v[k], vb = pb_v[k], vc = pc_v[k];
            if (va == vb && vb == vc) {
                cm |= 1u << k;
            } else {
                ic->dvp[k][0] = vb - va;
                ic->dvp[k][1] = vc - va;
            }
        }
        ic->const_mask = cm;
    }
    ic->interp_ready = 1;
}

/* Shared derivative evaluator (replaces 3 duplicated blocks x 4 clones). */
static __attribute__((noinline)) void sgl_eval_deriv_batch(
        const float ev[3], const float ax[3], const float ay[3],
        float invArea, sgl_interp_ctx *ic, unsigned dmask,
        float *ddx_out, float *ddy_out)
{
    if (sgl_deriv_planes_fast) {
        if (!ic->planes_ready) {
            sgl_deriv_planes_init(&ic->local_planes, ax, ay, invArea, ic->deriv_iw,
                                  ic->vpa, ic->vpb, ic->vpc, ic->deriv_live);
            ic->planes = &ic->local_planes;
            ic->planes_ready = 1;
        }
        sgl_deriv_planes_eval(ic->planes, ev, invArea, ic->deriv_iw,
                              ic->vpa, ic->vpb, ic->vpc, ic->deriv_live, ddx_out, ddy_out);
    } else if (dmask) {
        unsigned m = dmask;
        while (m) {
            int k = sgl_ctz32(m); m &= m - 1u;
            float p3[3] = { ic->vpa[k], ic->vpb[k], ic->vpc[k] };
            sgl_vary_screen_deriv(ev, ax, ay, invArea, ic->deriv_iw, p3, &ddx_out[k], &ddy_out[k]);
        }
    } else {
        for (int k = 0; k < ic->nvary; ++k) {
            float p3[3] = { ic->vpa[k], ic->vpb[k], ic->vpc[k] };
            sgl_vary_screen_deriv(ev, ax, ay, invArea, ic->deriv_iw, p3, &ddx_out[k], &ddy_out[k]);
        }
    }
}

/* Shared varying interpolation core. Instantiated once for full-VLMAX spans
 * (vsetvli rd,x0 -> QEMU vl_eq_vlmax=true inline MO_128 stores for all 8-32
 * varyings) and once for dynamic-vl tails; pure leaf with 0 stack frame. */
static __attribute__((always_inline)) inline void sgl_interp_vary_core_m2(
        float *vary_dst, const float *sw0_buf, vfloat32m2_t sw1, vfloat32m2_t sw2,
        const sgl_interp_ctx *ic, const int is_vlmax, size_t vl_arg)
{
#define IVL (is_vlmax ? SGL_VLMAX_E32M2 : vl_arg)
    const unsigned interp_mask = ic->interp_mask;
    if (__builtin_expect(ic->anchored, 1)) {
        const uint32_t const_mask = ic->const_mask;
        const float *a_vary = ic->a_vary;
        unsigned cm = interp_mask & const_mask;
        while (cm) {
            int k = sgl_ctz32(cm); cm &= cm - 1u;
            __riscv_vse32_v_f32m2(vary_dst + k * SGL_SIMT_LANES,
                                  __riscv_vfmv_v_f_f32m2(a_vary[k], IVL), IVL);
        }
        unsigned vm = interp_mask & ~const_mask;
        if (vm) {
            if (ic->affine) {
                /* Keep exact affine FP order (bit-exact fnv1a=e042dad8), 2x unrolled. */
                while (vm) {
                    int k0 = sgl_ctz32(vm); vm &= vm - 1u;
                    if (vm) {
                        int k1 = sgl_ctz32(vm); vm &= vm - 1u;
                        vfloat32m2_t n0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(sw1, ic->dvp[k0][0], IVL), a_vary[k0], IVL);
                        vfloat32m2_t n1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(sw1, ic->dvp[k1][0], IVL), a_vary[k1], IVL);
                        n0 = __riscv_vfadd_vv_f32m2(n0, __riscv_vfmul_vf_f32m2(sw2, ic->dvp[k0][1], IVL), IVL);
                        n1 = __riscv_vfadd_vv_f32m2(n1, __riscv_vfmul_vf_f32m2(sw2, ic->dvp[k1][1], IVL), IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k0 * SGL_SIMT_LANES, n0, IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k1 * SGL_SIMT_LANES, n1, IVL);
                    } else {
                        vfloat32m2_t n0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(sw1, ic->dvp[k0][0], IVL), a_vary[k0], IVL);
                        n0 = __riscv_vfadd_vv_f32m2(n0, __riscv_vfmul_vf_f32m2(sw2, ic->dvp[k0][1], IVL), IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k0 * SGL_SIMT_LANES, n0, IVL);
                    }
                }
            } else {
                /* Perspective anchored barycentric identity:
                 *   v(p) = va + pw1*(vb - va) + pw2*(vc - va)
                 * where pw1 = sw1 * (b_invw / iw), pw2 = sw2 * (c_invw / iw).
                 * Eliminates the per-varying *s multiply (5 FP ops -> 1 splat + 2 FMA),
                 * removes per-varying invw premultiplication, and unrolls 2x. */
                vfloat32m2_t iw = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(sw1, ic->diw1, IVL), ic->a_invw, IVL);
                iw = __riscv_vfmacc_vf_f32m2(iw, ic->diw2, sw2, IVL);
                iw = __riscv_vfmax_vf_f32m2(iw, 1e-7f, IVL);
                vfloat32m2_t s = __riscv_vfrec7_v_f32m2(iw, IVL);
                { vfloat32m2_t t = __riscv_vfmul_vv_f32m2(s, iw, IVL);
                  t = __riscv_vfrsub_vf_f32m2(t, 2.f, IVL);
                  s = __riscv_vfmul_vv_f32m2(s, t, IVL); }
                vfloat32m2_t pw1 = __riscv_vfmul_vv_f32m2(sw1, __riscv_vfmul_vf_f32m2(s, ic->b_invw, IVL), IVL);
                vfloat32m2_t pw2 = __riscv_vfmul_vv_f32m2(sw2, __riscv_vfmul_vf_f32m2(s, ic->c_invw, IVL), IVL);
                while (vm) {
                    int k0 = sgl_ctz32(vm); vm &= vm - 1u;
                    if (vm) {
                        int k1 = sgl_ctz32(vm); vm &= vm - 1u;
                        vfloat32m2_t v0 = __riscv_vfmv_v_f_f32m2(a_vary[k0], IVL);
                        vfloat32m2_t v1 = __riscv_vfmv_v_f_f32m2(a_vary[k1], IVL);
                        v0 = __riscv_vfmacc_vf_f32m2(v0, ic->dvp[k0][0], pw1, IVL);
                        v1 = __riscv_vfmacc_vf_f32m2(v1, ic->dvp[k1][0], pw1, IVL);
                        v0 = __riscv_vfmacc_vf_f32m2(v0, ic->dvp[k0][1], pw2, IVL);
                        v1 = __riscv_vfmacc_vf_f32m2(v1, ic->dvp[k1][1], pw2, IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k0 * SGL_SIMT_LANES, v0, IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k1 * SGL_SIMT_LANES, v1, IVL);
                    } else {
                        vfloat32m2_t v0 = __riscv_vfmv_v_f_f32m2(a_vary[k0], IVL);
                        v0 = __riscv_vfmacc_vf_f32m2(v0, ic->dvp[k0][0], pw1, IVL);
                        v0 = __riscv_vfmacc_vf_f32m2(v0, ic->dvp[k0][1], pw2, IVL);
                        __riscv_vse32_v_f32m2(vary_dst + k0 * SGL_SIMT_LANES, v0, IVL);
                    }
                }
            }
        }
    } else if (ic->affine) {
        const float *vpa = ic->vpa, *vpb = ic->vpb, *vpc = ic->vpc;
        unsigned m = interp_mask;
        while (m) {
            int k = sgl_ctz32(m); m &= m - 1u;
            vfloat32m2_t num = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(sw1, vpb[k] - vpa[k], IVL), vpa[k], IVL);
            num = __riscv_vfadd_vv_f32m2(num, __riscv_vfmul_vf_f32m2(sw2, vpc[k] - vpa[k], IVL), IVL);
            __riscv_vse32_v_f32m2(vary_dst + k * SGL_SIMT_LANES, num, IVL);
        }
    } else {
        const float *vpa = ic->vpa, *vpb = ic->vpb, *vpc = ic->vpc;
        vfloat32m2_t sw0 = __riscv_vle32_v_f32m2(sw0_buf, IVL);
        vfloat32m2_t iw = __riscv_vfmul_vf_f32m2(sw0, ic->a_invw, IVL);
        iw = __riscv_vfmacc_vf_f32m2(iw, ic->b_invw, sw1, IVL);
        iw = __riscv_vfmacc_vf_f32m2(iw, ic->c_invw, sw2, IVL);
        iw = __riscv_vfmax_vf_f32m2(iw, 1e-7f, IVL);
        vfloat32m2_t s = __riscv_vfrec7_v_f32m2(iw, IVL);
        { vfloat32m2_t t = __riscv_vfmul_vv_f32m2(s, iw, IVL);
          t = __riscv_vfrsub_vf_f32m2(t, 2.f, IVL);
          s = __riscv_vfmul_vv_f32m2(s, t, IVL); }
        unsigned m = interp_mask;
        while (m) {
            int k = sgl_ctz32(m); m &= m - 1u;
            vfloat32m2_t num = __riscv_vfmul_vf_f32m2(sw0, vpa[k], IVL);
            num = __riscv_vfmacc_vf_f32m2(num, vpb[k], sw1, IVL);
            num = __riscv_vfmacc_vf_f32m2(num, vpc[k], sw2, IVL);
            __riscv_vse32_v_f32m2(vary_dst + k * SGL_SIMT_LANES,
                                  __riscv_vfmul_vv_f32m2(num, s, IVL), IVL);
        }
    }
#undef IVL
}

static __attribute__((noinline)) void sgl_interp_vary_vlmax_m2(
        float *vary_dst, const float *sw0_buf, vfloat32m2_t sw1, vfloat32m2_t sw2,
        const sgl_interp_ctx *ic)
{
    sgl_interp_vary_core_m2(vary_dst, sw0_buf, sw1, sw2, ic, 1, 0);
}

static __attribute__((noinline)) void sgl_interp_vary_tail_m2(
        float *vary_dst, const float *sw0_buf, vfloat32m2_t sw1, vfloat32m2_t sw2,
        const sgl_interp_ctx *ic, size_t shade_vl)
{
    sgl_interp_vary_core_m2(vary_dst, sw0_buf, sw1, sw2, ic, 0, shade_vl);
}

typedef struct {
    uint32_t *cdst;
    float *zdst;
    int x, y;
    const sgl_drawstate *st;
    const sg_fragout_soa *out;
    const float *deferred_z;
    const uint8_t *wr_bits;
    int full_wr;
    unsigned long zpass;
    int sh_rc, depth_test, depth_write, cmask, add_u8_mode, alpha_swar_mode;
    int *wrote_depth;
} sgl_store_ctx;

/* Cold diagnostic counters factored out of sgl_store_shaded_core_m2. */
static __attribute__((noinline)) void sgl_diag_count_shader_nz_m2(
        const sg_fragout_soa *out, const uint8_t *wr_bits, int full_wr, int has_discard, size_t vl)
{
    vbool16_t wr = full_wr ? __riscv_vmset_m_b16(vl) : __riscv_vlm_v_b16(wr_bits, vl);
    if (has_discard) {
        vbool16_t kill = __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(out->c[4], vl), 0.f, vl);
        wr = __riscv_vmandn_mm_b16(wr, kill, vl);
    }
    vfloat32m2_t dr0 = __riscv_vle32_v_f32m2(out->c[0], vl);
    vfloat32m2_t dg0 = __riscv_vle32_v_f32m2(out->c[1], vl);
    vfloat32m2_t db0 = __riscv_vle32_v_f32m2(out->c[2], vl);
    vbool16_t nzout = __riscv_vmor_mm_b16(
                          __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(dr0, 0.f, vl),
                                              __riscv_vmfne_vf_f32m2_b16(dg0, 0.f, vl), vl),
                          __riscv_vmfne_vf_f32m2_b16(db0, 0.f, vl), vl);
    sgl_dbg_frag_shader_nonzero += (unsigned long)__riscv_vcpop_m_b16(__riscv_vmand_mm_b16(wr, nzout, vl), vl);
}

static __attribute__((noinline)) void sgl_diag_count_store_m2(
        vuint32m2_t col, vbool16_t wr, unsigned long zpass, int blend, size_t vl)
{
    vbool16_t nzstore = __riscv_vmsne_vx_u32m2_b16(__riscv_vand_vx_u32m2(col, 0x00FFFFFFu, vl), 0, vl);
    sgl_dbg_frag_store += zpass;
    sgl_dbg_frag_store_nonzero += (unsigned long)__riscv_vcpop_m_b16(__riscv_vmand_mm_b16(wr, nzstore, vl), vl);
    if (blend == SGL_BLEND_NONE) {
        sgl_dbg_frag_ow += (unsigned long)__riscv_vcpop_m_b16(wr, vl);
        sgl_dbg_frag_ow_black += (unsigned long)__riscv_vcpop_m_b16(__riscv_vmandn_mm_b16(wr, nzstore, vl), vl);
    }
}

/* Shared post-shader blend / quantise / discard / store core.
 * Instantiated once with is_vlmax=1 (pure vsetvli rd/zero,x0 -> QEMU
 * vl_eq_vlmax=true inline AVX2 gvec + unmasked MO_128 stores, 0 vdyn)
 * and once with is_vlmax=0 for dynamic-vl tails. */
static __attribute__((always_inline)) inline void sgl_store_shaded_core_m2(
        const sgl_store_ctx *sc, const int is_vlmax, size_t vl_arg)
{
#define SVL (is_vlmax ? SGL_VLMAX_E32M2 : vl_arg)
#define SBIAS(X, Y) (is_vlmax ? sgl_store_bias_vlmax_m2((X), (Y)) : sgl_store_bias_m2((X), (Y), vl_arg))
    uint32_t *const cdst = sc->cdst;
    const sgl_drawstate *const st = sc->st;
    const sg_fragout_soa *const out = sc->out;
    const int x = sc->x, y = sc->y;
    const int full_wr = sc->full_wr;
    const int sh_rc = sc->sh_rc;
    const int cmask = sc->cmask;
    const int blend = st->blend;
    const int unmasked = full_wr && !st->has_discard;
    vbool16_t wr = full_wr ? __riscv_vmset_m_b16(SVL) : __riscv_vlm_v_b16(sc->wr_bits, SVL);

    if (st->has_discard) {
        vbool16_t kill = __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(out->c[4], SVL), 0.f, SVL);
        wr = full_wr ? __riscv_vmnot_m_b16(kill, SVL) : __riscv_vmandn_mm_b16(wr, kill, SVL);
        if (sc->depth_test && sc->depth_write) {
            __riscv_vse32_v_f32m2_m(wr, sc->zdst, __riscv_vle32_v_f32m2(sc->deferred_z, SVL), SVL);
            *sc->wrote_depth = 1;
        }
        if (cmask == 0) return;
    }

    if (sgl_alpha_only_store && cmask == 8 && !sgl_diag_enabled) {
        vuint32m2_t dst = __riscv_vle32_v_u32m2(cdst, SVL);
        vfloat32m2_t alpha = __riscv_vle32_v_f32m2(out->c[3], SVL);
        if (blend != SGL_BLEND_NONE) {
            vfloat32m2_t da = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(
                __riscv_vsrl_vx_u32m2(dst, 24, SVL), SVL), 1.f / 255.f, SVL);
            alpha = sgl_blend_alpha_only_m2(alpha, da, &st->blendf, SVL);
        }
        vuint32m2_t A = sgl_blend_quant_a_m2(alpha, SVL);
        vuint32m2_t col = __riscv_vor_vv_u32m2(__riscv_vand_vx_u32m2(dst, 0x00ffffffu, SVL),
                                               __riscv_vsll_vx_u32m2(A, 24, SVL), SVL);
        if (unmasked) __riscv_vse32_v_u32m2(cdst, col, SVL);
        else          __riscv_vse32_v_u32m2_m(wr, cdst, col, SVL);
        return;
    }

    if (sc->add_u8_mode) {
        const int add_u8_mode = sc->add_u8_mode;
        vuint32m2_t dst = __riscv_vle32_v_u32m2(cdst, SVL);
        vuint32m2_t col;
        if (sh_rc == 3) {
            vuint32m2_t src = __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vle32_v_f32m2(out->c[0], SVL));
            if ((add_u8_mode == 1 && (cmask & 7) != 7) || (add_u8_mode == 2 && cmask != 0xF)) {
                uint32_t en = ((cmask & 1) ? 0x000000FFu : 0u) |
                              ((cmask & 2) ? 0x0000FF00u : 0u) |
                              ((cmask & 4) ? 0x00FF0000u : 0u) |
                              ((cmask & 8) ? 0xFF000000u : 0u);
                src = __riscv_vand_vx_u32m2(src, en, SVL);
            }
            col = sgl_blend_sat_add_rgba8_m2_core(dst, src, add_u8_mode, SVL);
        } else {
            vfloat32m2_t cr = __riscv_vle32_v_f32m2(out->c[0], SVL);
            vfloat32m2_t cg = __riscv_vle32_v_f32m2(out->c[1], SVL);
            vfloat32m2_t cb = __riscv_vle32_v_f32m2(out->c[2], SVL);
            vfloat32m2_t ca = add_u8_mode == 2 ? __riscv_vle32_v_f32m2(out->c[3], SVL)
                                               : __riscv_vfmv_v_f_f32m2(0.f, SVL);
            vfloat32m2_t dth = SBIAS(x, y);
            col = sgl_blend_add_u8_m2_core(cr, cg, cb, ca, dst, dth, cmask, add_u8_mode, SVL);
        }
        if (unmasked) __riscv_vse32_v_u32m2(cdst, col, SVL);
        else          __riscv_vse32_v_u32m2_m(wr, cdst, col, SVL);
        return;
    }

    if (sc->alpha_swar_mode) {
        vfloat32m2_t cr = __riscv_vle32_v_f32m2(out->c[0], SVL);
        vfloat32m2_t cg = __riscv_vle32_v_f32m2(out->c[1], SVL);
        vfloat32m2_t cb = __riscv_vle32_v_f32m2(out->c[2], SVL);
        vfloat32m2_t ca = __riscv_vle32_v_f32m2(out->c[3], SVL);
        vuint32m2_t dst = __riscv_vle32_v_u32m2(cdst, SVL);
        vfloat32m2_t dth = SBIAS(x, y);
        vuint32m2_t col = sgl_blend_alpha_swar_m2_core(cr, cg, cb, ca, dst, dth, cmask, sc->alpha_swar_mode, SVL);
        if (unmasked) __riscv_vse32_v_u32m2(cdst, col, SVL);
        else          __riscv_vse32_v_u32m2_m(wr, cdst, col, SVL);
        return;
    }

    if (__builtin_expect(sgl_diag_enabled, 0))
        sgl_diag_count_shader_nz_m2(out, sc->wr_bits, full_wr, st->has_discard, SVL);

    vuint32m2_t dst = (blend != SGL_BLEND_NONE || cmask != 0xF)
        ? __riscv_vle32_v_u32m2(cdst, SVL)
        : __riscv_vmv_v_x_u32m2(0u, SVL);
    vuint32m2_t col;
    if (blend != SGL_BLEND_NONE) {
        vfloat32m2_t dth = SBIAS(x, y);
        col = sgl_blend_fast_m2(&out->c[0][0], dst, dth, &st->blendf, SVL);
        if (!unmasked) {
            wr = full_wr ? __riscv_vmset_m_b16(SVL) : __riscv_vlm_v_b16(sc->wr_bits, SVL);
            if (st->has_discard) {
                vbool16_t kill = __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(out->c[4], SVL), 0.f, SVL);
                wr = full_wr ? __riscv_vmnot_m_b16(kill, SVL) : __riscv_vmandn_mm_b16(wr, kill, SVL);
            }
        }
        if (cmask != 0xF) dst = __riscv_vle32_v_u32m2(cdst, SVL);
    } else if (sh_rc == 3) {
        col = __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vle32_v_f32m2(out->c[0], SVL));
    } else {
        vfloat32m2_t dth = SBIAS(x, y);
        col = sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[0], SVL), dth, SVL);
        col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
            sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[1], SVL), dth, SVL), 8, SVL), SVL);
        col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
            sgl_blend_quant_chan_m2(__riscv_vle32_v_f32m2(out->c[2], SVL), dth, SVL), 16, SVL), SVL);
        if (cmask & 8) {
            col = __riscv_vor_vv_u32m2(col, __riscv_vsll_vx_u32m2(
                sgl_blend_quant_a_m2(__riscv_vle32_v_f32m2(out->c[3], SVL), SVL), 24, SVL), SVL);
        }
    }
    if (__builtin_expect(sgl_diag_enabled, 0)) {
        wr = full_wr ? __riscv_vmset_m_b16(SVL) : __riscv_vlm_v_b16(sc->wr_bits, SVL);
        if (st->has_discard) {
            vbool16_t kill = __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(out->c[4], SVL), 0.f, SVL);
            wr = full_wr ? __riscv_vmnot_m_b16(kill, SVL) : __riscv_vmandn_mm_b16(wr, kill, SVL);
        }
        sgl_diag_count_store_m2(col, wr, sc->zpass, blend, SVL);
    }
    if (cmask != 0xF) {
        uint32_t keep = 0;
        if (!(cmask & 1)) keep |= 0x000000FFu;
        if (!(cmask & 2)) keep |= 0x0000FF00u;
        if (!(cmask & 4)) keep |= 0x00FF0000u;
        if (!(cmask & 8)) keep |= 0xFF000000u;
        col = __riscv_vor_vv_u32m2(__riscv_vand_vx_u32m2(col, ~keep, SVL),
                                   __riscv_vand_vx_u32m2(dst, keep, SVL), SVL);
    }
    if (unmasked) __riscv_vse32_v_u32m2(cdst, col, SVL);
    else          __riscv_vse32_v_u32m2_m(wr, cdst, col, SVL);
#undef SBIAS
#undef SVL
}

static __attribute__((noinline)) void sgl_store_shaded_vlmax_m2(const sgl_store_ctx *sc)
{
    sgl_store_shaded_core_m2(sc, 1, 0);
}

static __attribute__((noinline)) void sgl_store_shaded_tail_m2(const sgl_store_ctx *sc, size_t vl)
{
    sgl_store_shaded_core_m2(sc, 0, vl);
}
#endif /* SGL_RVV */

/* Shared per-triangle setup for programmable rasterizers (factored out of the
 * 4 SGL_RASTER_BODY clones so setup + stile/ztile/hiz culling live once in .text
 * and never bloat inner-loop scalar stack spills). Stores vertex pointers plus
 * scalar xyz (with polygon offset folded into z) instead of copying 3x144B
 * sgl_pvert structs by value, eliminating ~180 FP spills per triangle. */
typedef struct {
    const sgl_pvert *pa, *pb, *pc;
    float ax, ay, az, bx, by, bz, cx, cy, cz;
    float invArea;
    float Ax0, Ax1, Ax2, Ay0, Ay1, Ay2;
    float row_e0, row_e1, row_e2;
    int minx, miny, maxx, maxy;
    int depth_test, depth_func, depth_write, cmask;
    int stencil_test, stile_res, db_on_eff;
    const sgl_stencil_face *stencil;
    const uint64_t *subhi_spass;
    uint16_t subhi_zskip;
    int subhi_cx0, subhi_cy0;
} sgl_prog_tri_state;

/* Scalar fallback for programmable triangles (factored out of raster_tri_prog
 * so the 4 RVV raster clones do not duplicate ~1,100 insns + 128B stack each). */
static __attribute__((noinline)) void raster_tri_prog_scalar(
        sgl_framebuffer *fb, const sgl_prog_tri_state *ts,
        int nvary, const sgl_drawstate *st, sgl_frag_fn frag, void *ctx)
{
    const sgl_pvert *pa = ts->pa, *pb = ts->pb, *pc = ts->pc;
    const float az = ts->az, bz = ts->bz, cz = ts->cz;
    const float invArea = ts->invArea;
    const int minx = ts->minx, miny = ts->miny, maxx = ts->maxx, maxy = ts->maxy;
    const float Ax0 = ts->Ax0, Ax1 = ts->Ax1, Ax2 = ts->Ax2;
    const float Ay0 = ts->Ay0, Ay1 = ts->Ay1, Ay2 = ts->Ay2;
    float row_e0 = ts->row_e0, row_e1 = ts->row_e1, row_e2 = ts->row_e2;
    const int depth_test = ts->depth_test, depth_func = ts->depth_func;
    const int depth_write = ts->depth_write, cmask = ts->cmask;
    const int stencil_test = ts->stencil_test, db_on_eff = ts->db_on_eff;
    const sgl_stencil_face *stencil = ts->stencil;
    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    const int tb_cx0 = tb_on ? g_tilebuf.cx0 : 0;
    const int tb_cy0 = tb_on ? g_tilebuf.cy0 : 0;
    int wrote_stencil = 0, wrote_depth = 0, wrote_color = 0;
    float vary[SGL_MAX_VARY], rgba[4];
    for (int y = miny; y <= maxy; ++y) {
        size_t row = tb_on ? ((size_t)(y - tb_cy0) << 6) : ((size_t)y * (size_t)fb->w);
        uint32_t *crow = tb_on ? (g_tilebuf.color ? g_tilebuf.color + row : NULL)
                               : (fb->color ? fb->color + row : NULL);
        float    *zrow = tb_on ? (g_tilebuf.depth ? g_tilebuf.depth + row : NULL)
                               : (fb->depth ? fb->depth + row : NULL);
        uint8_t  *srow = tb_on ? (g_tilebuf.stencil ? g_tilebuf.stencil + row : NULL)
                               : (fb->stencil ? fb->stencil + row : NULL);
        float e0 = row_e0, e1 = row_e1, e2 = row_e2;
        for (int x = minx; x <= maxx; ++x) {
            const int rx = x - tb_cx0;
            if (e0 >= 0.f && e1 >= 0.f && e2 >= 0.f) {
                if (db_on_eff && (zrow[rx] < st->depth_bounds_min || zrow[rx] > st->depth_bounds_max))
                    goto next_scalar_fragment;
                float w0 = e0 * invArea, w1 = e1 * invArea, w2 = e2 * invArea;
                float z = sgl_depth_plane_stable ? az + w1*(bz-az) + w2*(cz-az) :
                    w0*az + w1*bz + w2*cz;
                int spass = !stencil_test || sgl_stencil_pass(stencil, srow[rx]);
                int zpass = spass && (!depth_test || sgl_depth_pass(depth_func, z, zrow[rx]));
                if (zpass) SGL_DIAG_INC(sgl_dbg_frag_zpass);
                if ((zpass && (cmask || st->has_discard)) || (stencil_test && st->has_discard)) {
                    if (sgl_affine_interp && pa->invw == pb->invw && pb->invw == pc->invw && pa->invw >= 1e-7f) {
                        for (int k = 0; k < nvary; ++k)
                            vary[k] = pa->vary[k] + w1 * (pb->vary[k] - pa->vary[k]) + w2 * (pc->vary[k] - pa->vary[k]);
                    } else if (sgl_interp_anchored) {
                        float iw = pa->invw + w1 * (pb->invw - pa->invw) + w2 * (pc->invw - pa->invw);
                        float s = 1.f / (iw > 1e-7f ? iw : 1e-7f);
                        for (int k = 0; k < nvary; ++k) {
                            if (pa->vary[k] == pb->vary[k] && pb->vary[k] == pc->vary[k]) {
                                vary[k] = pa->vary[k];
                            } else {
                                float va = pa->vary[k] * pa->invw;
                                float vb = pb->vary[k] * pb->invw;
                                float vc = pc->vary[k] * pc->invw;
                                vary[k] = (va + w1 * (vb - va) + w2 * (vc - va)) * s;
                            }
                        }
                    } else {
                        float iw = w0 * pa->invw + w1 * pb->invw + w2 * pc->invw;
                        float s = 1.f / (iw > 1e-7f ? iw : 1e-7f);
                        for (int k = 0; k < nvary; ++k)
                            vary[k] = (w0 * pa->vary[k] * pa->invw + w1 * pb->vary[k] * pb->invw +
                                       w2 * pc->vary[k] * pc->invw) * s;
                    }
                    SGL_DIAG_INC(sgl_dbg_frag_shaded);
                    if (!st->skip_fragcoord) sgl_scalar_set_fragcoord(x, y);
                    if (!frag(ctx, vary, rgba)) goto next_scalar_fragment;
                }
                if (stencil_test) {
                    int op = !spass ? stencil->sfail : zpass ? stencil->zpass : stencil->zfail;
                    srow[rx] = sgl_stencil_apply_op(stencil, op, srow[rx]);
                    if (stencil->write_mask && op != SGL_STENCIL_KEEP) wrote_stencil = 1;
                }
                if (!zpass) goto next_scalar_fragment;
                if (depth_test && depth_write) { zrow[rx] = z; wrote_depth = 1; }
                if (!cmask) {
                    SGL_DIAG_INC(sgl_dbg_frag_cmask0);
                    goto next_scalar_fragment;
                }
                if (rgba[0] != 0.f || rgba[1] != 0.f || rgba[2] != 0.f)
                    SGL_DIAG_INC(sgl_dbg_frag_shader_nonzero);
                if (st->blend != SGL_BLEND_NONE) {
                    uint32_t d = crow[rx];
                    float dd[4] = { (d & 0xFF) / 255.f, ((d >> 8) & 0xFF) / 255.f,
                                    ((d >> 16) & 0xFF) / 255.f, ((d >> 24) & 0xFF) / 255.f };
                    sgl_blend_generic_f(rgba, dd, &st->blendf);
                }
                uint32_t pc_col = pack_rgba(rgba[0], rgba[1], rgba[2], rgba[3]);
                SGL_DIAG_INC(sgl_dbg_frag_store);
                if (pc_col & 0x00FFFFFFu) SGL_DIAG_INC(sgl_dbg_frag_store_nonzero);
                if (cmask == 0xF) {
                    if (st->blend == SGL_BLEND_NONE) {
                        SGL_DIAG_INC(sgl_dbg_frag_ow);
                        if (!(pc_col & 0x00FFFFFFu)) SGL_DIAG_INC(sgl_dbg_frag_ow_black);
                    }
                    crow[rx] = pc_col;
                } else {
                    uint32_t keep = 0;
                    if (!(cmask & 1)) keep |= 0x000000FFu;
                    if (!(cmask & 2)) keep |= 0x0000FF00u;
                    if (!(cmask & 4)) keep |= 0x00FF0000u;
                    if (!(cmask & 8)) keep |= 0xFF000000u;
                    crow[rx] = (pc_col & ~keep) | (crow[rx] & keep);
                }
                wrote_color = 1;
            }
next_scalar_fragment:
            e0 += Ax0; e1 += Ax1; e2 += Ax2;
        }
        row_e0 += Ay0; row_e1 += Ay1; row_e2 += Ay2;
    }
    if (wrote_stencil) { sgl_stile_mark_dirty_rect(fb, minx, miny, maxx, maxy); sgl_subhi_inval_stencil(fb); if (tb_on) g_tilebuf.stencil_dirty = 1u; }
    if (wrote_depth)   { sgl_ztile_mark_dirty_rect(fb, minx, miny, maxx, maxy); sgl_subhi_inval_depth(fb, minx, miny, maxx, maxy); if (tb_on) g_tilebuf.depth_dirty = 1u; }
    if (wrote_color && tb_on) g_tilebuf.color_dirty = 1u;
}

#if SGL_RVV
static __attribute__((noinline)) SGL_RVV_NO_SLP int sgl_prog_setup_tri(
#else
static __attribute__((noinline)) int sgl_prog_setup_tri(
#endif
        sgl_prog_tri_state *t, sgl_framebuffer *fb,
        const sgl_pvert *A, const sgl_pvert *B, const sgl_pvert *C,
        int nvary, const sgl_drawstate *st, const sgl_tri_setup *prepared)
{
    SGL_DIAG_INC(sgl_dbg_tris);
    if (nvary > SGL_MAX_VARY) return 0;
    const sgl_pvert *pa = A, *pb = B, *pc = C;
    float ax = pa->x, ay = pa->y, az = pa->z;
    float bx = pb->x, by = pb->y, bz = pb->z;
    float cx = pc->x, cy = pc->y, cz = pc->z;
    float invArea;
    if (prepared) {
        invArea = prepared->inv_area;
    } else {
        float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (area == 0.f) return 0;
        if (area < 0.f) {
            const sgl_pvert *pt = pb; pb = pc; pc = pt;
            float tx = bx, ty = by, tz = bz;
            bx = cx; by = cy; bz = cz;
            cx = tx; cy = ty; cz = tz;
            area = -area;
        }
        invArea = 1.f / area;
        if (__builtin_expect(st->poly_off_on, 0)) {
            float zoff = sgl_poly_offset_z(st, invArea, ax, ay, az, bx, by, bz, cx, cy, cz);
            az += zoff; bz += zoff; cz += zoff;
        }
    }

    int minx = prepared ? prepared->minx : ifloor(fminf_(ax, fminf_(bx, cx)));
    int maxx = prepared ? prepared->maxx : ifloor(fmaxf_(ax, fmaxf_(bx, cx)));
    int miny = prepared ? prepared->miny : ifloor(fminf_(ay, fminf_(by, cy)));
    int maxy = prepared ? prepared->maxy : ifloor(fmaxf_(ay, fmaxf_(by, cy)));
    if (!sgl_clamp_tri_bbox(fb, st, &minx, &miny, &maxx, &maxy))
        return 0;
    SGL_DIAG_INC(sgl_dbg_tris_onscreen);

    /* Store vertex pointers & coordinates into *t BEFORE culling calls so GCC
     * never spills them to sgl_prog_setup_tri's own stack frame across calls. */
    t->pa = pa; t->pb = pb; t->pc = pc;
    t->ax = ax; t->ay = ay; t->az = az;
    t->bx = bx; t->by = by; t->bz = bz;
    t->cx = cx; t->cy = cy; t->cz = cz;
    t->invArea = invArea;
    t->Ax0 = -(cy - by); t->Ax1 = -(ay - cy); t->Ax2 = -(by - ay);
    t->Ay0 =  (cx - bx); t->Ay1 =  (ax - cx); t->Ay2 =  (bx - ax);

    const int depth_test   = st->depth_test && fb->depth;
    int       depth_func   = st->depth_func;
    const int depth_write  = st->depth_write;
    const int cmask        = fb->color ? st->color_mask : 0;
    const int stencil_test = st->stencil_test && fb->stencil;
    const sgl_stencil_face *stencil =
        st->stencil_frontface ? &st->stencil_front : &st->stencil_back;
    int stile_res = 2;
    const uint64_t *subhi_spass = NULL;
    uint16_t subhi_zskip = 0u;
    int subhi_cx0 = 0, subhi_cy0 = 0;
    if (stencil_test && fb->stencil_tiles) {
        stile_res = sgl_stile_check_rect(fb, minx, miny, maxx, maxy, stencil);
        if (stile_res == 0 && (!stencil->write_mask || stencil->sfail == SGL_STENCIL_KEEP)) {
            SGL_DIAG_INC(sgl_dbg_tris_stile_culled);
            return 0;
        }
    }
    if (stencil_test && stile_res == 2 && stencil->func != SGL_DEPTH_ALWAYS &&
        (!stencil->write_mask || stencil->sfail == SGL_STENCIL_KEEP) &&
        g_subhi.active && g_subhi.fb == fb) {
        int sres = sgl_subhi_check_stencil_rect(fb, minx, miny, maxx, maxy, stencil,
                                                &subhi_spass, &subhi_cx0, &subhi_cy0);
        if (sres == 0) {
            SGL_DIAG_INC(sgl_dbg_tris_stile_culled);
            return 0;
        }
        if (sres == 1) stile_res = 1;
    }
    int db_on_eff = st->depth_bounds_on && fb->depth;

    if (fb->depth && (db_on_eff || (depth_test && depth_func != SGL_DEPTH_ALWAYS))) {
        float dz_ba = t->bz - t->az, dz_ca = t->cz - t->az;
        sgl_zcheck_args za = {
            fb, minx, miny, maxx, maxy,
            t->ax, t->ay, t->az, t->bz, t->cz,
            (dz_ba * t->Ax1 + dz_ca * t->Ax2) * t->invArea,
            (dz_ba * t->Ay1 + dz_ca * t->Ay2) * t->invArea,
            st->depth_bounds_min, st->depth_bounds_max,
            sgl_depth_plane_stable, depth_test, depth_func, depth_write, cmask,
            stencil_test, stile_res, db_on_eff, 0, stencil
        };
        if (sgl_depth_tiles_enabled && fb->depth_tiles) {
            int zf = sgl_ztile_check_tri_rect(&za);
            if (zf & 1) return 0;
            if (zf & 2) { db_on_eff = 0; za.db_on = 0; }
            if (zf & 4) { depth_func = SGL_DEPTH_ALWAYS; za.depth_func = SGL_DEPTH_ALWAYS; }
        }
        if (g_subhi.active && g_subhi.fb == fb &&
            (db_on_eff || (depth_test && depth_func != SGL_DEPTH_ALWAYS))) {
            int zf = sgl_subhi_classify_zblocks(&za, &subhi_zskip, &subhi_cx0, &subhi_cy0);
            if (zf & 1) return 0;
            if (zf & 2) db_on_eff = 0;
            if (zf & 4) depth_func = SGL_DEPTH_ALWAYS;
        }
    }

    int hiz_safe = !stencil_test ||
        (stencil->sfail == SGL_STENCIL_KEEP && stencil->zfail == SGL_STENCIL_KEEP);
    if (sgl_hiz_enabled && !g_tilebuf.active && hiz_safe && depth_test &&
        (depth_func == SGL_DEPTH_LESS || depth_func == SGL_DEPTH_LEQUAL)) {
        float zmin = fminf_(t->az, fminf_(t->bz, t->cz));
        if (hiz_cull(fb, minx, miny, maxx, maxy, zmin)) {
            SGL_DIAG_INC(sgl_dbg_tris_hiz_culled);
            return 0;
        }
    }

    float px0 = (float)minx + 0.5f, py0 = (float)miny + 0.5f;
    t->row_e0 = t->Ay0 * (py0 - t->by) + t->Ax0 * (px0 - t->bx);
    t->row_e1 = t->Ay1 * (py0 - t->cy) + t->Ax1 * (px0 - t->cx);
    t->row_e2 = t->Ay2 * (py0 - t->ay) + t->Ax2 * (px0 - t->ax);
    t->minx = minx; t->miny = miny; t->maxx = maxx; t->maxy = maxy;
    t->depth_test = depth_test; t->depth_func = depth_func;
    t->depth_write = depth_write; t->cmask = cmask;
    t->stencil_test = stencil_test; t->stile_res = stile_res;
    t->db_on_eff = db_on_eff; t->stencil = stencil;
    t->subhi_spass = subhi_spass; t->subhi_zskip = subhi_zskip;
    t->subhi_cx0 = subhi_cx0; t->subhi_cy0 = subhi_cy0;
    return 1;
}

#if SGL_RVV
/* Worker-private programmable-raster scratch in TLS (non-reentrant per hart).
 * Removes ~2 KB of per-call stack frames and 25+ spilled scalar/FP temps from
 * the 4 SGL_RASTER_BODY clones (direct, rows, staged, sample_groups). */
typedef struct {
    sgl_prog_tri_state ts;
    sgl_interp_ctx ic;
    sg_vary_soa varys;
    alignas(SG_RVV_ALIGN) float deferred_z[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) uint32_t packed_lane[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) float sw0_buf[SGL_SIMT_LANES];
    uint8_t wr_bits[(SGL_SIMT_LANES + 7) / 8];
    float invAx[3];
    float row_e[3];
    float es[3];
    float by[3];
    float ev[3];
    int blend, alpha_needed, add_zero_noop, add_u8_mode, alpha_swar_mode, want_u8_out;
    int stencil_compare, stencil_sfail_write, stencil_depth_write;
    int tb_on, tb_cx0, tb_cy0, need_w0;
    int wrote_stencil, wrote_depth, wrote_color;
    const sgl_drawstate *cur_st;
    float *cur_zrow;
    uint8_t *cur_srow;
    float *cur_vary_dst;
    uint64_t cur_sp_bits_lo;
    int cur_sp_skip_test;
    int allow_rows, batch_lanes;
    int span_x, span_y, span_rx;
    size_t raster_vl, shade_vl;
    int packed, full_wr;
    unsigned long zpass;
    uint64_t row_bits;
    uint64_t pf_frags, pf_lanes, pf_shade;
#if SGL_PARETO && defined(__riscv)
    uint64_t *pareto_pt;
    uint64_t pareto_ptime;
    unsigned pareto_pstage;
#endif
} sgl_raster_scratch;
static SG_FRAG_TLS sgl_raster_scratch g_rscratch;

/* Shared per-triangle SIMT state initialization (factored out of 4 clones). */
static __attribute__((noinline)) SGL_RVV_NO_SLP void sgl_prog_init_scratch(
        sgl_raster_scratch *rs, const sgl_framebuffer *fb, int nvary,
        const sgl_drawstate *st, const sgl_tri_setup *prepared, int cache_setup,
        int allow_rows)
{
    rs->cur_st = st;
    rs->allow_rows = allow_rows;
    rs->batch_lanes = sgl_rvv_batch_lanes_m2();
    const sgl_prog_tri_state *ts = &rs->ts;
    const int cmask = ts->cmask;
    const int blend = st->blend;
    const int add_u8_raw = (blend != SGL_BLEND_NONE) ? sgl_blend_is_add_u8(&st->blendf, cmask) : 0;
    const int alpha_needed = ((cmask & 8) && add_u8_raw != 1) || st->has_discard || sgl_diag_enabled ||
                             (blend != SGL_BLEND_NONE && sgl_blend_uses_src_alpha(&st->blendf));
    const int add_zero_noop = (blend != SGL_BLEND_NONE) && !st->has_discard && !sgl_diag_enabled &&
                              sgl_blend_add_zero_noop(&st->blendf, cmask);
    const int add_u8_mode = (sgl_blend_add_u8 && !sgl_diag_enabled) ? add_u8_raw : 0;
    const int alpha_swar_mode = (!add_u8_mode && sgl_blend_alpha_swar && blend != SGL_BLEND_NONE && !sgl_diag_enabled)
                                ? sgl_blend_is_alpha_swar(&st->blendf, cmask) : 0;
    const int want_u8_out = (!sgl_dither_enabled && !sgl_diag_enabled && !st->has_discard && cmask &&
                             !(sgl_alpha_only_store && cmask == 8))
        ? (add_u8_mode ? add_u8_mode
                       : (blend == SGL_BLEND_NONE ? ((cmask & 8) ? 2 : 1) : 0))
        : 0;
    sgl_simt_alpha_needed = alpha_needed;
    rs->blend = blend;
    rs->alpha_needed = alpha_needed;
    rs->add_zero_noop = add_zero_noop;
    rs->add_u8_mode = add_u8_mode;
    rs->alpha_swar_mode = alpha_swar_mode;
    rs->want_u8_out = want_u8_out;

    const sgl_stencil_face *stencil = ts->stencil;
    rs->stencil_compare = ts->stencil_test && ts->stile_res != 1 &&
        (!sgl_stencil_always_fast || stencil->func != SGL_DEPTH_ALWAYS);
    rs->stencil_sfail_write = !sgl_stencil_noop_prune ||
        (stencil->write_mask && stencil->sfail != SGL_STENCIL_KEEP);
    rs->stencil_depth_write = !sgl_stencil_noop_prune ||
        (stencil->write_mask && (stencil->zfail != SGL_STENCIL_KEEP ||
                                 stencil->zpass != SGL_STENCIL_KEEP));

    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    rs->tb_on = tb_on;
    rs->tb_cx0 = tb_on ? g_tilebuf.cx0 : 0;
    rs->tb_cy0 = tb_on ? g_tilebuf.cy0 : 0;
    rs->wrote_stencil = 0;
    rs->wrote_depth = 0;
    rs->wrote_color = 0;
    rs->pf_frags = 0;
    rs->pf_lanes = 0;
    rs->pf_shade = 0;

    rs->invAx[0] = ts->Ax0 != 0.f ? 1.f / ts->Ax0 : 0.f;
    rs->invAx[1] = ts->Ax1 != 0.f ? 1.f / ts->Ax1 : 0.f;
    rs->invAx[2] = ts->Ax2 != 0.f ? 1.f / ts->Ax2 : 0.f;
    rs->row_e[0] = ts->row_e0;
    rs->row_e[1] = ts->row_e1;
    rs->row_e[2] = ts->row_e2;

    sgl_interp_ctx *ic = &rs->ic;
    const sgl_pvert *pa = ts->pa, *pb = ts->pb, *pc = ts->pc;
    const float iwa = pa->invw, iwb = pb->invw, iwc = pc->invw;
    const int affine = sgl_affine_interp && iwa == iwb && iwb == iwc && iwa >= 1e-7f;
    const int cached_vary = cache_setup && prepared->vary_ready;
    const unsigned vlive = sgl_vary_liveness_enabled ? st->vary_live_mask : 0u;
    const unsigned all_vary = nvary == 32 ? ~0u : (1u << nvary) - 1u;
    const unsigned interp_mask = vlive ? vlive : all_vary;
    const unsigned deriv_mask = st->derivative_mask ? st->derivative_mask : vlive;
    const unsigned deriv_live = deriv_mask ? deriv_mask : all_vary;
    const int do_derivatives = sgl_lod_deriv_enabled && !st->skip_derivatives;
    const int anchored = sgl_interp_anchored;
    const unsigned setup_mask = (anchored ? 0u : interp_mask) | (do_derivatives ? deriv_live : 0u);
    rs->need_w0 = !affine && !anchored;

    ic->pa = pa; ic->pb = pb; ic->pc = pc;
    ic->a_vary = pa->vary;
    ic->vpa = affine ? pa->vary : (cached_vary ? prepared->vp[0] : ic->vp[0]);
    ic->vpb = affine ? pb->vary : (cached_vary ? prepared->vp[1] : ic->vp[1]);
    ic->vpc = affine ? pc->vary : (cached_vary ? prepared->vp[2] : ic->vp[2]);
    ic->a_invw = iwa; ic->b_invw = iwb; ic->c_invw = iwc;
    ic->diw1 = iwb - iwa; ic->diw2 = iwc - iwa;
    ic->deriv_iw[0] = affine ? 1.f : iwa;
    ic->deriv_iw[1] = affine ? 1.f : iwb;
    ic->deriv_iw[2] = affine ? 1.f : iwc;
    ic->all_vary = all_vary;
    ic->interp_mask = interp_mask;
    ic->deriv_mask = deriv_mask;
    ic->deriv_live = deriv_live;
    ic->setup_mask = setup_mask;
    ic->const_mask = 0u;
    ic->anchored = anchored;
    ic->affine = affine;
    ic->do_derivatives = do_derivatives;
    ic->nvary = nvary;
    ic->planes_ready = cache_setup && prepared->planes_ready;
    ic->planes = ic->planes_ready ? &prepared->planes : &ic->local_planes;
    if (!affine && !cached_vary && !sgl_vary_setup_lazy && setup_mask &&
        (!sgl_depth_only_setup_prune || cmask || st->has_discard)) {
        sgl_premul_vary_mask(pa, pb, pc, nvary, setup_mask, all_vary, ic->vp);
    }
    ic->vary_ready = affine || cached_vary || !sgl_vary_setup_lazy;
    ic->interp_ready = ic->vary_ready && !anchored;
}

/* Cold LEAF helper for non-LESS/LEQUAL depth compare functions. */
static __attribute__((noinline)) vbool16_t sgl_prog_depth_cmp_cold_m2(
        int depth_func, vfloat32m2_t z, vfloat32m2_t zb, size_t vl)
{
    switch (depth_func) {
    case SGL_DEPTH_NEVER:   return __riscv_vmclr_m_b16(vl);
    case SGL_DEPTH_EQUAL: {
        vfloat32m2_t d = __riscv_vfabs_v_f32m2(__riscv_vfsub_vv_f32m2(z, zb, vl), vl);
        return __riscv_vmfle_vf_f32m2_b16(d, SGL_DEPTH_EPS, vl);
    }
    case SGL_DEPTH_GREATER: return __riscv_vmfgt_vv_f32m2_b16(z, zb, vl);
    case SGL_DEPTH_NOTEQUAL: {
        vfloat32m2_t d = __riscv_vfabs_v_f32m2(__riscv_vfsub_vv_f32m2(z, zb, vl), vl);
        return __riscv_vmfgt_vf_f32m2_b16(d, SGL_DEPTH_EPS, vl);
    }
    case SGL_DEPTH_GEQUAL:  return __riscv_vmfge_vv_f32m2_b16(z, zb, vl);
    default:                return __riscv_vmflt_vv_f32m2_b16(z, zb, vl);
    }
}

/* Cold LEAF fallback for stencil compare (SWAR fast-path + e8mf2 + sfail write).
 * Sets *any_out = 1 if at least one lane passes, 0 if all lanes fail. */
static __attribute__((noinline)) SGL_NO_VEC vbool16_t sgl_prog_stencil_cmp_m2(
        uint8_t *srow_rx, vbool16_t cov, int cov_all, int stencil_sfail_write,
        const sgl_stencil_face *stencil, int *wrote_stencil, size_t vl, int *any_out)
{
    uint8_t reff = (uint8_t)(stencil->ref & stencil->read_mask);
    uint8_t rmask = (uint8_t)stencil->read_mask;
    if (!stencil_sfail_write && (vl == 16 || vl == 8) &&
        (stencil->func == SGL_DEPTH_EQUAL || stencil->func == SGL_DEPTH_NOTEQUAL)) {
        uint64_t s0, s1 = 0ULL;
        __builtin_memcpy(&s0, srow_rx, 8);
        if (vl == 16) __builtin_memcpy(&s1, srow_rx + 8, 8);
        const uint64_t ones = 0x0101010101010101ULL;
        const uint64_t hi80 = 0x8080808080808080ULL;
        const uint64_t rmask64 = (uint64_t)rmask * ones;
        const uint64_t ref64 = (uint64_t)reff * ones;
        uint64_t d0 = (s0 & rmask64) ^ ref64;
        uint64_t d1 = (vl == 16) ? ((s1 & rmask64) ^ ref64) : 0ULL;
        if (stencil->func == SGL_DEPTH_EQUAL) {
            if ((d0 | d1) == 0ULL) { *any_out = 1; return cov; }
            uint64_t eq0 = (d0 - ones) & ~d0 & hi80;
            uint64_t eq1 = (vl == 16) ? ((d1 - ones) & ~d1 & hi80) : 0ULL;
            if ((eq0 | eq1) == 0ULL) { *any_out = 0; return cov; }
        } else {
            if ((d0 | d1) == 0ULL) { *any_out = 0; return cov; }
            uint64_t eq0 = (d0 - ones) & ~d0 & hi80;
            uint64_t eq1 = (vl == 16) ? ((d1 - ones) & ~d1 & hi80) : 0ULL;
            if ((eq0 | eq1) == 0ULL) { *any_out = 1; return cov; }
        }
    }
    size_t vl8 = __riscv_vsetvl_e8mf2(vl);
    vuint8mf2_t sv = __riscv_vle8_v_u8mf2(srow_rx, vl8);
    vuint8mf2_t masked = rmask == 0xFFu ? sv : __riscv_vand_vx_u8mf2(sv, rmask, vl8);
    vbool16_t sp;
    switch (stencil->func) {
    case SGL_DEPTH_NEVER:    sp = __riscv_vmclr_m_b16(vl8); break;
    case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_GEQUAL:   sp = __riscv_vmsleu_vx_u8mf2_b16(masked, reff, vl8); break;
    case SGL_DEPTH_ALWAYS:
    default:                 sp = cov; break;
    }
    if (stencil_sfail_write) {
        vbool16_t sfail = __riscv_vmandn_mm_b16(cov, sp, vl8);
        if (sgl_rvv_any_b16(sfail, vl8)) {
            sv = rvv_stencil_op_f16(sfail, stencil->sfail, sv, stencil, vl8);
            __riscv_vse8_v_u8mf2_m(sfail, srow_rx, sv, vl8);
            *wrote_stencil = 1;
        }
    }
    vbool16_t res = cov_all ? sp : __riscv_vmand_mm_b16(cov, sp, vl8);
    *any_out = sgl_rvv_any_b16(res, vl8) != 0;
    return res;
}

/* Cold LEAF helper for e8mf2 stencil zfail/zpass update (shared by 4 clones). */
static __attribute__((noinline)) void sgl_prog_stencil_zop_m2(
        uint8_t *srow_rx, vbool16_t cov, vbool16_t wr,
        const sgl_stencil_face *stencil, int *wrote_stencil, size_t vl)
{
    vbool16_t zfail = __riscv_vmand_mm_b16(cov, __riscv_vmnot_m_b16(wr, vl), vl);
    int any_zf = sgl_rvv_any_b16(zfail, vl);
    int any_zp = sgl_rvv_any_b16(wr, vl);
    if (any_zf || any_zp) {
        vbool16_t store_mask = __riscv_vmor_mm_b16(zfail, wr, vl);
        size_t vl8 = __riscv_vsetvl_e8mf2(vl);
        vuint8mf2_t s = __riscv_vle8_v_u8mf2(srow_rx, vl8);
        if (any_zf) s = rvv_stencil_op_f16(zfail, stencil->zfail, s, stencil, vl8);
        if (any_zp) s = rvv_stencil_op_f16(wr, stencil->zpass, s, stencil, vl8);
        __riscv_vse8_v_u8mf2_m(store_mask, srow_rx, s, vl8);
        *wrote_stencil = 1;
    }
}

/* Factored mip_rows derivative + mip-key flush helper (removes 256B dx/dy
 * stack arrays and flush_rows call from raster_tri_rows). */
static __attribute__((noinline)) uint64_t sgl_prog_mip_rows_prep(
        sgl_raster_scratch *rs, sgl_row_queue *queue, sgl_framebuffer *fb,
        const sgl_drawstate *st, sgl_frag_simt_fn frag_simt, void *ctx,
        int fill_rows, int batch_lanes, int sxL, int x)
{
    const sgl_prog_tri_state *ts = &rs->ts;
    sgl_interp_ctx *ic = &rs->ic;
    uint64_t shade = 0;
    if (!ic->vary_ready) {
        sgl_premul_vary_mask(ic->pa, ic->pb, ic->pc, ic->nvary,
                             ic->setup_mask, ic->all_vary, ic->vp);
        ic->vary_ready = 1;
        if (!ic->anchored) ic->interp_ready = 1;
    }
    float dx[SGL_MAX_VARY] = {0}, dy[SGL_MAX_VARY] = {0};
    float ev[3] = { rs->es[0], rs->es[1], rs->es[2] };
    if (sgl_raster_edges_stable) {
        int representative = fill_rows ? sxL + (x - sxL) / batch_lanes * batch_lanes : x;
        float frep = (float)representative + 0.5f;
        ev[0] = rs->by[0] + ts->Ax0 * (frep - ts->bx);
        ev[1] = rs->by[1] + ts->Ax1 * (frep - ts->cx);
        ev[2] = rs->by[2] + ts->Ax2 * (frep - ts->ax);
    }
    float ax[3] = { ts->Ax0, ts->Ax1, ts->Ax2 };
    float ay[3] = { ts->Ay0, ts->Ay1, ts->Ay2 };
    sgl_eval_deriv_batch(ev, ax, ay, ts->invArea, ic, ic->deriv_live, dx, dy);
    uint32_t key[6];
    sg_frag_batch_mip_key((const sg_frag_ctx *)ctx, dx, dy, key);
    if (queue->count && memcmp(queue->mip_key, key, sizeof key))
        shade += flush_rows(queue, fb, st, frag_simt, ctx);
    if (!queue->count) {
        memcpy(queue->mip_key, key, sizeof key);
        unsigned dm = ic->deriv_live;
        while (dm) {
            int k = sgl_ctz32(dm); dm &= dm - 1u;
            queue->ddx[k] = dx[k];
            queue->ddy[k] = dy[k];
        }
        queue->deriv_mask = ic->deriv_live;
        queue->deriv_valid = 1;
    }
    return shade;
}

/* Shared row-queue enqueue + staged flush (replaces duplicated batch_rows block
 * across raster_tri_rows, raster_tri_staged, raster_tri_sample_groups). Uses pure
 * VLMAX on full unpacked spans (vl_eq_vlmax=true inline MO_128 in QEMU). */
static __attribute__((noinline)) SGL_RVV_NO_SLP uint64_t sgl_prog_queue_enqueue_m2(
        sgl_raster_scratch *rs, sgl_row_queue *queue, sgl_framebuffer *fb,
        const sgl_drawstate *st, sgl_frag_simt_fn frag_simt, void *ctx,
        int allow_rows)
{
    const sgl_prog_tri_state *ts = &rs->ts;
    sgl_interp_ctx *ic = &rs->ic;
    const int preserve_batch = allow_rows >= 2;
    const int sample_groups = allow_rows == 3;
    const int group_rows = (allow_rows == 1 || sample_groups) && queue->grouped;
    const int x = rs->span_x, y = rs->span_y, rx = rs->span_rx;
    const size_t raster_vl = rs->raster_vl, shade_vl = rs->shade_vl;
    const int packed = rs->packed, full_wr = rs->full_wr;
    const int base = queue->count;
    const uint32_t row_base = rs->tb_on ? (uint32_t)(((y - rs->tb_cy0) << 6) + rx)
                                        : (uint32_t)(y * fb->w + x);

    if (__builtin_expect(!packed && shade_vl == SGL_VLMAX_E32M2, 1)) {
#define QVL SGL_VLMAX_E32M2
        vuint32m2_t li = __riscv_vid_v_u32m2(QVL);
        vuint32m2_t off = __riscv_vsll_vx_u32m2(__riscv_vadd_vx_u32m2(li, row_base, QVL), 2, QVL);
        __riscv_vse32_v_u32m2(queue->offset + base, off, QVL);
        if (sgl_dither_enabled)
            __riscv_vse32_v_f32m2(queue->bias + base, sgl_store_bias_vlmax_m2(x, y), QVL);
        if (st->has_discard && ts->depth_test && ts->depth_write) {
            __riscv_vse32_v_f32m2(queue->depth + base, __riscv_vle32_v_f32m2(rs->deferred_z, QVL), QVL);
            rs->wrote_depth = 1;
        }
        if (!st->skip_fragcoord) {
            __riscv_vse32_v_f32m2(queue->fx + base,
                __riscv_vfadd_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(li, QVL), (float)x + .5f, QVL), QVL);
            __riscv_vse32_v_f32m2(queue->fy + base, __riscv_vfmv_v_f_f32m2((float)y + .5f, QVL), QVL);
        }
        if (preserve_batch) {
            queue->masked = sample_groups || !full_wr;
            queue->linear = !sample_groups;
            if (queue->masked) {
                vuint32m2_t mask = full_wr
                    ? __riscv_vmv_v_x_u32m2(1, QVL)
                    : __riscv_vmerge_vvm_u32m2(
                        __riscv_vmv_v_x_u32m2(0, QVL),
                        __riscv_vmv_v_x_u32m2(1, QVL),
                        __riscv_vlm_v_b16(rs->wr_bits, QVL), QVL);
                __riscv_vse32_v_u32m2(queue->write_mask + base, mask, QVL);
            }
        }
#undef QVL
    } else {
        vuint32m2_t li = packed ? __riscv_vle32_v_u32m2(rs->packed_lane, shade_vl)
                                : __riscv_vid_v_u32m2(shade_vl);
        vuint32m2_t off = __riscv_vsll_vx_u32m2(__riscv_vadd_vx_u32m2(li, row_base, shade_vl), 2, shade_vl);
        __riscv_vse32_v_u32m2(queue->offset + base, off, shade_vl);
        if (sgl_dither_enabled) {
            vfloat32m2_t bias = sgl_store_bias_m2(x, y, raster_vl);
            if (packed) {
                vbool16_t wm = full_wr ? __riscv_vmset_m_b16(raster_vl)
                                       : __riscv_vlm_v_b16(rs->wr_bits, raster_vl);
                bias = __riscv_vcompress_vm_f32m2(bias, wm, raster_vl);
            }
            __riscv_vse32_v_f32m2(queue->bias + base, bias, shade_vl);
        }
        if (st->has_discard && ts->depth_test && ts->depth_write) {
            vfloat32m2_t qz = __riscv_vle32_v_f32m2(rs->deferred_z, raster_vl);
            if (packed) {
                vbool16_t wm = full_wr ? __riscv_vmset_m_b16(raster_vl)
                                       : __riscv_vlm_v_b16(rs->wr_bits, raster_vl);
                qz = __riscv_vcompress_vm_f32m2(qz, wm, raster_vl);
            }
            __riscv_vse32_v_f32m2(queue->depth + base, qz, shade_vl);
            rs->wrote_depth = 1;
        }
        if (!st->skip_fragcoord) {
            __riscv_vse32_v_f32m2(queue->fx + base,
                __riscv_vfadd_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(li, shade_vl), (float)x + .5f, shade_vl), shade_vl);
            __riscv_vse32_v_f32m2(queue->fy + base, __riscv_vfmv_v_f_f32m2((float)y + .5f, shade_vl), shade_vl);
        }
        if (preserve_batch) {
            queue->masked = sample_groups || (!packed && !full_wr);
            queue->linear = !sample_groups && !packed;
            if (queue->masked) {
                vuint32m2_t mask = (packed || full_wr)
                    ? __riscv_vmv_v_x_u32m2(1, shade_vl)
                    : __riscv_vmerge_vvm_u32m2(
                        __riscv_vmv_v_x_u32m2(0, shade_vl),
                        __riscv_vmv_v_x_u32m2(1, shade_vl),
                        __riscv_vlm_v_b16(rs->wr_bits, shade_vl), shade_vl);
                __riscv_vse32_v_u32m2(queue->write_mask + base, mask, shade_vl);
            }
        }
    }

    if (preserve_batch) {
        if (ic->do_derivatives) {
            float ev[3];
            if (sgl_raster_edges_stable) {
                float fx0 = (float)x + 0.5f;
                ev[0] = rs->by[0] + ts->Ax0 * (fx0 - ts->bx);
                ev[1] = rs->by[1] + ts->Ax1 * (fx0 - ts->cx);
                ev[2] = rs->by[2] + ts->Ax2 * (fx0 - ts->ax);
            } else {
                ev[0] = rs->ev[0]; ev[1] = rs->ev[1]; ev[2] = rs->ev[2];
            }
            float ax[3] = { ts->Ax0, ts->Ax1, ts->Ax2 };
            float ay[3] = { ts->Ay0, ts->Ay1, ts->Ay2 };
            sgl_eval_deriv_batch(ev, ax, ay, ts->invArea, ic, ic->deriv_live,
                                 sgl_simt_vary_ddx, sgl_simt_vary_ddy);
        }
        queue->deriv_valid = ic->do_derivatives ? 2 : 0;
        if (sample_groups) {
            sgl_sample_group *g = &queue->samples[queue->sample_count++];
            g->lanes = (uint16_t)shade_vl;
            g->deriv_valid = ic->do_derivatives;
            if (ic->do_derivatives) {
                const int components[6] = { 8, 9, 20, 21, 24, 25 };
                for (int k = 0; k < 6; ++k) {
                    g->dx[k] = sgl_simt_vary_ddx[components[k]];
                    g->dy[k] = sgl_simt_vary_ddy[components[k]];
                }
            }
            queue->deriv_valid = 0;
        }
    }
    queue->count += (int)shade_vl;
    if (group_rows) {
        int tr = y - queue->tile_y;
        queue->pending[tr] |= rs->row_bits;
        queue->pending_rows |= (uint16_t)(1u << tr);
    }
    if (allow_rows == 2)
        return flush_rows(queue, fb, st, frag_simt, ctx);
    return 0;
}

/* Direct (non-pooled) shade, unpack, and store helper (owns sg_fragout_soa
 * out/packed_out so raster_tri_direct's frame drops from 2 KB to ~256 B). */
static __attribute__((noinline)) SGL_RVV_NO_SLP uint64_t sgl_prog_direct_shade_store_m2(
        sgl_raster_scratch *rs, const sgl_drawstate *st,
        sgl_frag_simt_fn frag_simt, void *ctx, uint32_t *cdst, float *zdst)
{
    const sgl_prog_tri_state *ts = &rs->ts;
    sgl_interp_ctx *ic = &rs->ic;
    const int x = rs->span_x, y = rs->span_y;
    const size_t raster_vl = rs->raster_vl, shade_vl = rs->shade_vl;
    const int packed = rs->packed;

    SGL_DIAG_ADD(sgl_dbg_frag_shaded, rs->zpass);
    if (ic->do_derivatives) {
        float ev[3];
        if (sgl_raster_edges_stable) {
            float fx0 = (float)x + 0.5f;
            ev[0] = rs->by[0] + ts->Ax0 * (fx0 - ts->bx);
            ev[1] = rs->by[1] + ts->Ax1 * (fx0 - ts->cx);
            ev[2] = rs->by[2] + ts->Ax2 * (fx0 - ts->ax);
        } else {
            ev[0] = rs->ev[0]; ev[1] = rs->ev[1]; ev[2] = rs->ev[2];
        }
        float Axv[3] = { ts->Ax0, ts->Ax1, ts->Ax2 };
        float Ayv[3] = { ts->Ay0, ts->Ay1, ts->Ay2 };
        sgl_eval_deriv_batch(ev, Axv, Ayv, ts->invArea, ic, ic->deriv_mask,
                             sgl_simt_vary_ddx, sgl_simt_vary_ddy);
        sgl_simt_deriv_valid = 1;
    } else {
        sgl_simt_deriv_valid = 0;
    }
    if (!st->skip_fragcoord) {
        if (packed)
            sgl_simt_set_fragcoord_packed(x, rs->packed_lane, y, (int)shade_vl);
        else
            sgl_simt_set_fragcoord_run(x, y, (int)shade_vl);
    }
    uint64_t sh0 = sgl_prof_enabled ? sgl_prof_now() : 0;
    sg_fragout_soa out, packed_out;
    float *shader_out = packed ? &packed_out.c[0][0] : &out.c[0][0];
#if SGL_PARETO && defined(__riscv)
    uint64_t *pt = rs->pareto_pt;
    uint64_t ptime = rs->pareto_ptime;
    unsigned pstage = rs->pareto_pstage;
#endif
    PARETO_STAGE(3);
    sgl_simt_want_u8_rgb = rs->want_u8_out;
    int discard_only = sgl_atest_discard_only && !ts->cmask && st->has_discard && !sgl_diag_enabled;
    if (discard_only) sgl_simt_discard_only = 1;
    int sh_rc = frag_simt(ctx, &rs->varys.c[0][0], (int)shade_vl, shader_out);
    if (discard_only) sgl_simt_discard_only = 0;
    sgl_simt_want_u8_rgb = 0;
    PARETO_STAGE(4);
    uint64_t shade_ticks = sgl_prof_enabled ? (sgl_prof_now() - sh0) : 0;
    if (sh_rc == 2 && rs->add_zero_noop) {
#if SGL_PARETO && defined(__riscv)
        rs->pareto_ptime = ptime;
        rs->pareto_pstage = pstage;
#endif
        return shade_ticks;
    }
    if (packed) {
        vuint32m2_t pi = __riscv_vle32_v_u32m2(rs->packed_lane, shade_vl);
        vuint32m2_t off = __riscv_vsll_vx_u32m2(pi, 2, shade_vl);
        int nrows = (sh_rc == 3) ? 1 : (st->has_discard ? 5 : (rs->alpha_needed ? 4 : 3));
        for (int r = discard_only ? 4 : 0; r < nrows; ++r)
            __riscv_vsuxei32_v_f32m2(out.c[r], off,
                __riscv_vle32_v_f32m2(packed_out.c[r], shade_vl), shade_vl);
    }
    sgl_store_ctx sc;
    sc.cdst = cdst;
    sc.zdst = zdst;
    sc.x = x;
    sc.y = y;
    sc.st = st;
    sc.out = &out;
    sc.deferred_z = rs->deferred_z;
    sc.wr_bits = rs->wr_bits;
    sc.full_wr = rs->full_wr;
    sc.zpass = rs->zpass;
    sc.sh_rc = sh_rc;
    sc.depth_test = ts->depth_test;
    sc.depth_write = ts->depth_write;
    sc.cmask = ts->cmask;
    sc.add_u8_mode = rs->add_u8_mode;
    sc.alpha_swar_mode = rs->alpha_swar_mode;
    sc.wrote_depth = &rs->wrote_depth;
    if (__builtin_expect(raster_vl == SGL_VLMAX_E32M2, 1))
        sgl_store_shaded_vlmax_m2(&sc);
    else
        sgl_store_shaded_tail_m2(&sc, raster_vl);
    if (ts->cmask) rs->wrote_color = 1;
#if SGL_PARETO && defined(__riscv)
    rs->pareto_ptime = ptime;
    rs->pareto_pstage = pstage;
#endif
    return shade_ticks;
}

static __attribute__((noinline)) int sgl_prog_clip_subhi_span(
        const sgl_prog_tri_state *ts, uint64_t sp_row, unsigned rskip,
        int *sxL_io, int *sxR_io)
{
    int sxL = *sxL_io, sxR = *sxR_io;
    if (ts->subhi_spass) {
        int sw = sxR - sxL + 1;
        uint64_t sm = (sw == 64 ? ~0ULL : ((1ULL << sw) - 1ULL)) << (sxL - ts->subhi_cx0);
        uint64_t act = sp_row & sm;
        if (!act) return 0;
        sxL = ts->subhi_cx0 + __builtin_ctzll(act);
        sxR = ts->subhi_cx0 + (63 - __builtin_clzll(act));
    }
    if (rskip) {
        int bx0 = (sxL - ts->subhi_cx0) >> 4, bx1 = (sxR - ts->subhi_cx0) >> 4;
        unsigned span_blks = ((1u << (bx1 - bx0 + 1)) - 1u) << bx0;
        unsigned act_blks = span_blks & ~rskip;
        if (!act_blks) return 0;
        int first_x = ts->subhi_cx0 + (sgl_ctz32(act_blks) << 4);
        int last_x  = ts->subhi_cx0 + ((32 - __builtin_clz(act_blks)) << 4) - 1;
        if (first_x > sxL) sxL = first_x;
        if (last_x  < sxR) sxR = last_x;
        if (sxL > sxR) return 0;
    }
    *sxL_io = sxL; *sxR_io = sxR;
    return 1;
}

static __attribute__((noinline)) void sgl_prog_finish_tri(
        const sgl_raster_scratch *rs, sgl_framebuffer *fb)
{
    const sgl_prog_tri_state *ts = &rs->ts;
    if (rs->wrote_stencil) {
        sgl_stile_mark_dirty_rect(fb, ts->minx, ts->miny, ts->maxx, ts->maxy);
        sgl_subhi_inval_stencil(fb);
        if (rs->tb_on) g_tilebuf.stencil_dirty = 1u;
    }
    if (rs->wrote_depth) {
        sgl_ztile_mark_dirty_rect(fb, ts->minx, ts->miny, ts->maxx, ts->maxy);
        sgl_subhi_inval_depth(fb, ts->minx, ts->miny, ts->maxx, ts->maxy);
        if (rs->tb_on) g_tilebuf.depth_dirty = 1u;
    }
    if (rs->wrote_color && rs->tb_on)
        g_tilebuf.color_dirty = 1u;
    if (sgl_prof_enabled) {
        __atomic_fetch_add(&sgl_prof_frags, rs->pf_frags, __ATOMIC_RELAXED);
        __atomic_fetch_add(&sgl_prof_frag_lanes, rs->pf_lanes, __ATOMIC_RELAXED);
        __atomic_fetch_add(&sgl_prof_shade, rs->pf_shade, __ATOMIC_RELAXED);
    }
}

/* Cold packed-lane compression + interpolation helper so sgl_prog_span_eval_vlmax_m2
 * keeps 0 dynamic vsetvli on full unpacked spans. */
static __attribute__((noinline)) SGL_RVV_NO_SLP void sgl_prog_span_pack_interp_m2(
        sgl_raster_scratch *rs, float *vary_dst,
        vfloat32m2_t w0, vfloat32m2_t w1, vfloat32m2_t w2,
        vbool16_t wr, size_t vl, int live_lanes)
{
    vuint32m2_t li = __riscv_vid_v_u32m2(vl);
    vuint32m2_t pi = __riscv_vcompress_vm_u32m2(li, wr, vl);
    vfloat32m2_t sw0 = rs->need_w0 ? __riscv_vcompress_vm_f32m2(w0, wr, vl) : w0;
    vfloat32m2_t sw1 = __riscv_vcompress_vm_f32m2(w1, wr, vl);
    vfloat32m2_t sw2 = __riscv_vcompress_vm_f32m2(w2, wr, vl);
    size_t shade_vl = __riscv_vsetvl_e32m2((size_t)live_lanes);
    __riscv_vse32_v_u32m2(rs->packed_lane, pi, shade_vl);
    if (rs->need_w0) __riscv_vse32_v_f32m2(rs->sw0_buf, sw0, shade_vl);
    rs->shade_vl = shade_vl;
    if (sgl_prof_enabled) {
        rs->pf_frags += (uint64_t)live_lanes;
        rs->pf_lanes += (uint64_t)shade_vl;
    }
    if (__builtin_expect(shade_vl == SGL_VLMAX_E32M2, 1))
        sgl_interp_vary_vlmax_m2(vary_dst, rs->sw0_buf, sw1, sw2, &rs->ic);
    else
        sgl_interp_vary_tail_m2(vary_dst, rs->sw0_buf, sw1, sw2, &rs->ic, shade_vl);
}

/* Shared programmable-raster span evaluation core (coverage + depth bounds +
 * stencil test + early-Z + depth write + varying interpolation). Factored out
 * of the 4 SGL_RASTER_BODY clones (direct, rows, staged, sample_groups) and
 * instantiated once at compile-time VLMAX (0 dynamic vsetvli) and once for
 * partial-span tails. */
static __attribute__((always_inline)) inline int sgl_prog_span_eval_core_m2(
        sgl_raster_scratch *rs, const int is_vlmax, size_t vl_arg)
{
#define EVL (is_vlmax ? SGL_VLMAX_E32M2 : vl_arg)
    const sgl_prog_tri_state *const ts = &rs->ts;
    const sgl_interp_ctx *const ic = &rs->ic;
    const sgl_drawstate *const st = rs->cur_st;
    float *const zrow = rs->cur_zrow;
    uint8_t *const srow = rs->cur_srow;
    const int x = rs->span_x;

    vfloat32m2_t e0 = __riscv_vfmv_v_f_f32m2(0.f, EVL);
    vfloat32m2_t e1 = e0, e2 = e0;
    int all_in = 0;
    vbool16_t cov;
    if (__builtin_expect(sgl_raster_edges_stable, 1)) {
        const float by0 = rs->by[0], by1 = rs->by[1], by2 = rs->by[2];
        const float fx0 = (float)x + 0.5f;
        const float fx1 = (float)(x + (int)EVL - 1) + 0.5f;
        const float e0_a = by0 + ts->Ax0 * (fx0 - ts->bx), e0_b = by0 + ts->Ax0 * (fx1 - ts->bx);
        const float e1_a = by1 + ts->Ax1 * (fx0 - ts->cx), e1_b = by1 + ts->Ax1 * (fx1 - ts->cx);
        const float e2_a = by2 + ts->Ax2 * (fx0 - ts->ax), e2_b = by2 + ts->Ax2 * (fx1 - ts->ax);
        if ((e0_a < 0.f && e0_b < 0.f) ||
            (e1_a < 0.f && e1_b < 0.f) ||
            (e2_a < 0.f && e2_b < 0.f)) {
            return 0;
        }
        all_in = (e0_a >= 0.f && e0_b >= 0.f &&
                  e1_a >= 0.f && e1_b >= 0.f &&
                  e2_a >= 0.f && e2_b >= 0.f);
        if (all_in) {
            cov = __riscv_vmset_m_b16(EVL);
        } else {
            vfloat32m2_t px = __riscv_vfadd_vf_f32m2(sgl_load_lane_f32_m2(EVL), fx0, EVL);
            if (__builtin_expect(ic->anchored, 1)) {
                e0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->bx, EVL), ts->Ax0, EVL), by0, EVL);
                e1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->cx, EVL), ts->Ax1, EVL), by1, EVL);
                e2 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->ax, EVL), ts->Ax2, EVL), by2, EVL);
            } else {
                e0 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by0, EVL), ts->Ax0, __riscv_vfsub_vf_f32m2(px, ts->bx, EVL), EVL);
                e1 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by1, EVL), ts->Ax1, __riscv_vfsub_vf_f32m2(px, ts->cx, EVL), EVL);
                e2 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by2, EVL), ts->Ax2, __riscv_vfsub_vf_f32m2(px, ts->ax, EVL), EVL);
            }
            cov = __riscv_vmand_mm_b16(
                      __riscv_vmand_mm_b16(__riscv_vmfge_vf_f32m2_b16(e0, 0.f, EVL),
                                           __riscv_vmfge_vf_f32m2_b16(e1, 0.f, EVL), EVL),
                      __riscv_vmfge_vf_f32m2_b16(e2, 0.f, EVL), EVL);
            if (!sgl_rvv_any_b16(cov, EVL)) return 0;
        }
    } else {
        const float e0s = rs->es[0], e1s = rs->es[1], e2s = rs->es[2];
        rs->ev[0] = e0s; rs->ev[1] = e1s; rs->ev[2] = e2s;
        vfloat32m2_t lane_f = sgl_load_lane_f32_m2(EVL);
        e0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane_f, ts->Ax0, EVL), e0s, EVL);
        e1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane_f, ts->Ax1, EVL), e1s, EVL);
        e2 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(lane_f, ts->Ax2, EVL), e2s, EVL);
        float fvl = (float)EVL;
        rs->es[0] = e0s + ts->Ax0 * fvl;
        rs->es[1] = e1s + ts->Ax1 * fvl;
        rs->es[2] = e2s + ts->Ax2 * fvl;
        cov = __riscv_vmand_mm_b16(
                  __riscv_vmand_mm_b16(__riscv_vmfge_vf_f32m2_b16(e0, 0.f, EVL),
                                       __riscv_vmfge_vf_f32m2_b16(e1, 0.f, EVL), EVL),
                  __riscv_vmfge_vf_f32m2_b16(e2, 0.f, EVL), EVL);
        if (!sgl_rvv_any_b16(cov, EVL)) return 0;
    }

    const int rx = x - rs->tb_cx0;
    int cov_all = all_in;
    const int db_on = ts->db_on_eff;
    const int depth_test = ts->depth_test;
    const int depth_func = ts->depth_func;
    const int need_zb = db_on || (depth_test && depth_func != SGL_DEPTH_ALWAYS);
    vfloat32m2_t zb = __riscv_vfmv_v_f_f32m2(0.f, EVL);
    if (__builtin_expect(db_on, 0)) {
        zb = __riscv_vle32_v_f32m2(&zrow[rx], EVL);
        vbool16_t db_ok = __riscv_vmand_mm_b16(
            __riscv_vmfge_vf_f32m2_b16(zb, st->depth_bounds_min, EVL),
            __riscv_vmfle_vf_f32m2_b16(zb, st->depth_bounds_max, EVL), EVL);
        cov = cov_all ? db_ok : __riscv_vmand_mm_b16(cov, db_ok, EVL);
        cov_all = 0;
        if (!sgl_rvv_any_b16(cov, EVL)) return 0;
    }

    /* ---- stencil test (subhi bitmask inline; SWAR + e8mf2 in helper) ---- */
    if (rs->stencil_compare && rs->cur_sp_skip_test != 2) {
        if (rs->cur_sp_skip_test == 1) {
            uint64_t sp_bits_lo = rs->cur_sp_bits_lo;
            vbool16_t sp = __riscv_vlm_v_b16((const uint8_t *)&sp_bits_lo, EVL);
            cov = cov_all ? sp : __riscv_vmand_mm_b16(cov, sp, EVL);
            cov_all = 0;
            if (!sgl_rvv_any_b16(cov, EVL)) return 0;
        } else {
            int s_any = 1;
            cov = sgl_prog_stencil_cmp_m2(&srow[rx], cov, cov_all,
                                          rs->stencil_sfail_write, ts->stencil,
                                          &rs->wrote_stencil, EVL, &s_any);
            cov_all = 0;
            if (!s_any) return 0;
        }
    }

    if (all_in) {
        const float by0 = rs->by[0], by1 = rs->by[1], by2 = rs->by[2];
        vfloat32m2_t px = __riscv_vfadd_vf_f32m2(sgl_load_lane_f32_m2(EVL), (float)x + 0.5f, EVL);
        if (__builtin_expect(ic->anchored, 1)) {
            if (!sgl_depth_plane_stable)
                e0 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->bx, EVL), ts->Ax0, EVL), by0, EVL);
            e1 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->cx, EVL), ts->Ax1, EVL), by1, EVL);
            e2 = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(px, ts->ax, EVL), ts->Ax2, EVL), by2, EVL);
        } else {
            if (rs->need_w0 || !sgl_depth_plane_stable)
                e0 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by0, EVL), ts->Ax0, __riscv_vfsub_vf_f32m2(px, ts->bx, EVL), EVL);
            e1 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by1, EVL), ts->Ax1, __riscv_vfsub_vf_f32m2(px, ts->cx, EVL), EVL);
            e2 = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(by2, EVL), ts->Ax2, __riscv_vfsub_vf_f32m2(px, ts->ax, EVL), EVL);
        }
    }

    const float invArea = ts->invArea;
    vfloat32m2_t w0 = __riscv_vfmv_v_f_f32m2(0.f, EVL);
    vfloat32m2_t w1 = __riscv_vfmul_vf_f32m2(e1, invArea, EVL);
    vfloat32m2_t w2 = __riscv_vfmul_vf_f32m2(e2, invArea, EVL);
    vfloat32m2_t z = w0;
    if (depth_test) {
        if (__builtin_expect(sgl_depth_plane_stable, 1)) {
            const float az = ts->az;
            z = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(w1, ts->bz - az, EVL), az, EVL);
            z = __riscv_vfmacc_vf_f32m2(z, ts->cz - az, w2, EVL);
        } else {
            w0 = __riscv_vfmul_vf_f32m2(e0, invArea, EVL);
            z = __riscv_vfmul_vf_f32m2(w0, ts->az, EVL);
            z = __riscv_vfmacc_vf_f32m2(z, ts->bz, w1, EVL);
            z = __riscv_vfmacc_vf_f32m2(z, ts->cz, w2, EVL);
        }
    }

    /* vectorised early-Z (LESS/LEQUAL hot inline; rare funcs out-of-line) */
    vbool16_t wr = cov;
    if (depth_test && depth_func != SGL_DEPTH_ALWAYS) {
        if (!db_on && need_zb) zb = __riscv_vle32_v_f32m2(&zrow[rx], EVL);
        vbool16_t dp;
        if (depth_func == SGL_DEPTH_LESS)
            dp = __riscv_vmflt_vv_f32m2_b16(z, zb, EVL);
        else if (depth_func == SGL_DEPTH_LEQUAL)
            dp = __riscv_vmfle_vv_f32m2_b16(z, zb, EVL);
        else
            dp = sgl_prog_depth_cmp_cold_m2(depth_func, z, zb, EVL);
        wr = cov_all ? dp : __riscv_vmand_mm_b16(cov, dp, EVL);
        cov_all = 0;
    }

    const int live_lanes = cov_all ? (int)EVL : (int)__riscv_vcpop_m_b16(wr, EVL);
    if (!live_lanes && (!ts->stencil_test || !rs->stencil_depth_write ||
                        ts->stencil->zfail == SGL_STENCIL_KEEP))
        return 0;

    if (__builtin_expect(ts->stencil_test && rs->stencil_depth_write, 0))
        sgl_prog_stencil_zop_m2(&srow[rx], cov, wr, ts->stencil, &rs->wrote_stencil, EVL);

    unsigned long zpass = 0;
    if (__builtin_expect(sgl_diag_enabled, 0)) {
        zpass = (unsigned long)live_lanes;
        sgl_dbg_frag_zpass += zpass;
    }
    int full_wr = (live_lanes == (int)EVL);
    if (depth_test && ts->depth_write) {
        if (!st->has_discard) {
            if (full_wr) __riscv_vse32_v_f32m2(&zrow[rx], z, EVL);
            else         __riscv_vse32_v_f32m2_m(wr, &zrow[rx], z, EVL);
            if (live_lanes) rs->wrote_depth = 1;
        } else {
            __riscv_vse32_v_f32m2(rs->deferred_z, z, EVL);
        }
    }

    if (ts->cmask == 0 && !st->has_discard) { SGL_DIAG_ADD(sgl_dbg_frag_cmask0, zpass); return 0; }
    if (live_lanes == 0) return 0;

#if SGL_PARETO && defined(__riscv)
    uint64_t *pt = rs->pareto_pt;
    uint64_t ptime = rs->pareto_ptime;
    unsigned pstage = rs->pareto_pstage;
#endif
    PARETO_STAGE(1);
#if SGL_PARETO && defined(__riscv)
    rs->pareto_ptime = ptime;
    rs->pareto_pstage = pstage;
#endif
    if (__builtin_expect(rs->need_w0 && (!depth_test || sgl_depth_plane_stable), 0))
        w0 = __riscv_vfmul_vf_f32m2(e0, invArea, EVL);
    const int allow_rows = rs->allow_rows;
    const int batch_lanes = rs->batch_lanes;
    int packed = allow_rows == 1 ? live_lanes < (int)EVL :
                 ((batch_lanes <= 8 ? live_lanes >= 1 : live_lanes >= 4) &&
                  live_lanes * 4 <= (int)EVL * 3);
    if (!full_wr) __riscv_vsm_v_b16(rs->wr_bits, wr, EVL);
    rs->raster_vl = EVL;
    rs->packed = packed;
    rs->full_wr = full_wr;
    rs->zpass = zpass;
    if (packed) {
        sgl_prog_span_pack_interp_m2(rs, rs->cur_vary_dst, w0, w1, w2, wr, EVL, live_lanes);
    } else {
        rs->shade_vl = EVL;
        if (rs->need_w0) __riscv_vse32_v_f32m2(rs->sw0_buf, w0, EVL);
        if (sgl_prof_enabled) {
            rs->pf_frags += (uint64_t)live_lanes;
            rs->pf_lanes += (uint64_t)EVL;
        }
        if (is_vlmax)
            sgl_interp_vary_vlmax_m2(rs->cur_vary_dst, rs->sw0_buf, w1, w2, ic);
        else
            sgl_interp_vary_tail_m2(rs->cur_vary_dst, rs->sw0_buf, w1, w2, ic, EVL);
    }
    return 1;
#undef EVL
}

static __attribute__((noinline)) SGL_RVV_NO_SLP int sgl_prog_span_eval_vlmax_m2(
        sgl_raster_scratch *rs)
{
    return sgl_prog_span_eval_core_m2(rs, 1, 0);
}

static __attribute__((noinline)) SGL_RVV_NO_SLP int sgl_prog_span_eval_tail_m2(
        sgl_raster_scratch *rs, size_t vl)
{
    return sgl_prog_span_eval_core_m2(rs, 0, vl);
}
#endif /* SGL_RVV */

static __attribute__((always_inline)) inline void raster_tri_prog(sgl_framebuffer *fb,
                         const sgl_pvert *A, const sgl_pvert *B, const sgl_pvert *C,
                         int nvary, const sgl_drawstate *st,
                         sgl_frag_fn frag, sgl_frag_simt_fn frag_simt, void *ctx,
                         const sgl_tri_setup *prepared, const int allow_rows,
                         const int cache_setup)
{
#if !SGL_RVV
    (void)frag_simt; (void)allow_rows; (void)cache_setup;
    sgl_prog_tri_state ts;
    if (!sgl_prog_setup_tri(&ts, fb, A, B, C, nvary, st, prepared))
        return;
    raster_tri_prog_scalar(fb, &ts, nvary, st, frag, ctx);
#else
    sgl_raster_scratch *const rs = &g_rscratch;
    sgl_prog_tri_state *const ts = &rs->ts;
    if (!sgl_prog_setup_tri(ts, fb, A, B, C, nvary, st, prepared))
        return;

    /* ===== batched SIMT path: vectorised coverage + early-Z, SoA varying gather,
     * one fragment-VM dispatch per lane-batch. Gated on a batched shader hook;
     * NULL (shader not SIMT-vectorisable) falls back to the scalar oracle. ===== */
    if (frag_simt && nvary <= SGL_MAX_VARY) {
        sgl_prog_init_scratch(rs, fb, nvary, st, prepared, cache_setup, allow_rows);
        sgl_interp_ctx *const ic = &rs->ic;
        const unsigned cmask = (unsigned)ts->cmask; (void)cmask;
        const int batch_lanes = sgl_rvv_batch_lanes_m2();
        const int batch_rows = allow_rows != 0;
        const int sample_groups = allow_rows == 3;
        const int mip_rows = allow_rows == 1 && st->batch_rows_safe == 2;
        const int fill_rows = allow_rows == 1 && sgl_fragment_fill_rows && sgl_raster_edges_stable;
        sgl_row_queue *const queue = &row_queue;
        const int group_rows = (allow_rows == 1 || sample_groups) && queue->grouped;
        if (batch_rows && !group_rows) {
            queue->count = 0; queue->sample_count = 0; queue->deriv_valid = 0;
            queue->deriv_mask = 0; queue->masked = 0; queue->linear = 0;
        }

        for (int y = ts->miny; y <= ts->maxy; ++y) {
            const unsigned rskip = ts->subhi_zskip
                ? ((ts->subhi_zskip >> (((y - ts->subhi_cy0) >> 2) * 4)) & 0xFu) : 0u;
            const uint64_t sp_row = ts->subhi_spass ? ts->subhi_spass[y - ts->subhi_cy0] : 0ULL;
            if (rskip == 0xFu || (ts->subhi_spass && sp_row == 0ULL)) {
                rs->row_e[0] += ts->Ay0; rs->row_e[1] += ts->Ay1; rs->row_e[2] += ts->Ay2;
                continue;
            }
            const float fy = (float)y + 0.5f;
            rs->by[0] = ts->Ay0 * (fy - ts->by);
            rs->by[1] = ts->Ay1 * (fy - ts->cy);
            rs->by[2] = ts->Ay2 * (fy - ts->ay);
            if (sgl_raster_edges_stable) {
                const float fxm = (float)ts->minx + 0.5f;
                rs->row_e[0] = rs->by[0] + ts->Ax0 * (fxm - ts->bx);
                rs->row_e[1] = rs->by[1] + ts->Ax1 * (fxm - ts->cx);
                rs->row_e[2] = rs->by[2] + ts->Ax2 * (fxm - ts->ax);
            }
            int sxL, sxR;
            if (!sgl_scanline_span(ts->minx, ts->maxx, ts->Ax0, ts->Ax1, ts->Ax2,
                                   rs->invAx[0], rs->invAx[1], rs->invAx[2],
                                   rs->row_e[0], rs->row_e[1], rs->row_e[2], &sxL, &sxR)) {
                rs->row_e[0] += ts->Ay0; rs->row_e[1] += ts->Ay1; rs->row_e[2] += ts->Ay2;
                continue;
            }
            if (!mip_rows && (ts->subhi_spass || rskip)) {
                if (!sgl_prog_clip_subhi_span(ts, sp_row, rskip, &sxL, &sxR)) {
                    rs->row_e[0] += ts->Ay0; rs->row_e[1] += ts->Ay1; rs->row_e[2] += ts->Ay2;
                    continue;
                }
            }
            const size_t row = rs->tb_on ? ((size_t)(y - rs->tb_cy0) << 6) : ((size_t)y * (size_t)fb->w);
            float   *const zrow = rs->tb_on ? (g_tilebuf.depth ? g_tilebuf.depth + row : NULL)
                                            : (fb->depth ? fb->depth + row : NULL);
            uint8_t *const srow = rs->tb_on ? (g_tilebuf.stencil ? g_tilebuf.stencil + row : NULL)
                                            : (fb->stencil ? fb->stencil + row : NULL);
            rs->cur_zrow = zrow;
            rs->cur_srow = srow;
            if (!sgl_raster_edges_stable) {
                float dx0 = (float)(sxL - ts->minx);
                rs->es[0] = rs->row_e[0] + ts->Ax0 * dx0;
                rs->es[1] = rs->row_e[1] + ts->Ax1 * dx0;
                rs->es[2] = rs->row_e[2] + ts->Ax2 * dx0;
            }
            if (__builtin_expect(!ic->interp_ready && (ts->cmask || st->has_discard), 0))
                sgl_ic_prepare(ic);

            for (int x = sxL; x <= sxR; ) {
                if (allow_rows == 1 && (fill_rows ? queue->count == batch_lanes
                                                  : queue->count + (sxR - x + 1) > batch_lanes))
                    rs->pf_shade += flush_rows(queue, fb, st, frag_simt, ctx);
                if (sample_groups && queue->count + (sxR - x + 1) > batch_lanes)
                    rs->pf_shade += flush_rows(queue, fb, st, frag_simt, ctx);
                PARETO_BEGIN();
                size_t span = (size_t)(sxR - x + 1);
                if (fill_rows && mip_rows) {
                    size_t original_remaining = (size_t)(batch_lanes - (x - sxL) % batch_lanes);
                    if (span > original_remaining) span = original_remaining;
                }
                if (fill_rows && span > (size_t)(batch_lanes - queue->count))
                    span = (size_t)(batch_lanes - queue->count);
                uint64_t row_bits = 0;
                if (group_rows) {
                    size_t n = span < (size_t)batch_lanes ? span : (size_t)batch_lanes;
                    row_bits = (n == 64 ? ~0ull : (1ull << n) - 1ull) << (x - queue->tile_x);
                    if (queue->pending[y - queue->tile_y] & row_bits)
                        rs->pf_shade += flush_rows(queue, fb, st, frag_simt, ctx);
                }
                if (mip_rows) {
                    rs->pf_shade += sgl_prog_mip_rows_prep(rs, queue, fb, st, frag_simt, ctx,
                                                           fill_rows, batch_lanes, sxL, x);
                }
                size_t vl = span < (size_t)batch_lanes ? span : (size_t)batch_lanes;
                int sp_skip_test = 0;
                uint64_t sp_bits_lo = 0ULL;
                if (rskip) {
                    int lx0 = x - ts->subhi_cx0;
                    int bx0 = lx0 >> 4, bx1 = (lx0 + (int)vl - 1) >> 4;
                    if ((rskip & (1u << bx0)) && (bx0 == bx1 || (rskip & (1u << bx1)))) {
                        if (!sgl_raster_edges_stable) {
                            float fvl = (float)vl;
                            rs->es[0] += ts->Ax0 * fvl; rs->es[1] += ts->Ax1 * fvl; rs->es[2] += ts->Ax2 * fvl;
                        }
                        x += (int)vl; PARETO_END(); continue;
                    }
                }
                if (ts->subhi_spass) {
                    uint64_t sm = (vl == 64 ? ~0ULL : ((1ULL << vl) - 1ULL)) << (x - ts->subhi_cx0);
                    uint64_t sb = sp_row & sm;
                    if (sb == 0ULL) {
                        if (!sgl_raster_edges_stable) {
                            float fvl = (float)vl;
                            rs->es[0] += ts->Ax0 * fvl; rs->es[1] += ts->Ax1 * fvl; rs->es[2] += ts->Ax2 * fvl;
                        }
                        x += (int)vl; PARETO_END(); continue;
                    }
                    sp_skip_test = (sb == sm) ? 2 : 1;
                    sp_bits_lo = sb >> (x - ts->subhi_cx0);
                }

                rs->cur_vary_dst = batch_rows ? &queue->vary.c[0][queue->count] : &rs->varys.c[0][0];
                rs->span_x = x;
                rs->cur_sp_bits_lo = sp_bits_lo;
                rs->cur_sp_skip_test = sp_skip_test;
#if SGL_PARETO && defined(__riscv)
                rs->pareto_pt = pt;
                rs->pareto_ptime = ptime;
                rs->pareto_pstage = pstage;
#endif
                int span_ok;
                if (__builtin_expect(vl == SGL_VLMAX_E32M2, 1))
                    span_ok = sgl_prog_span_eval_vlmax_m2(rs);
                else
                    span_ok = sgl_prog_span_eval_tail_m2(rs, vl);
                if (!span_ok) { x += (int)vl; PARETO_END(); continue; }
#if SGL_PARETO && defined(__riscv)
                ptime = rs->pareto_ptime;
                pstage = rs->pareto_pstage;
#endif
                PARETO_STAGE(2);

                const int rx = x - rs->tb_cx0;
                rs->span_x = x; rs->span_y = y; rs->span_rx = rx;
                rs->row_bits = row_bits;
                if (batch_rows) {
                    rs->pf_shade += sgl_prog_queue_enqueue_m2(rs, queue, fb, st, frag_simt, ctx, allow_rows);
                } else {
                    uint32_t *const crow = rs->tb_on ? (g_tilebuf.color ? g_tilebuf.color + row : NULL)
                                                     : (fb->color ? fb->color + row : NULL);
                    uint32_t *cdst = crow ? &crow[rx] : NULL;
                    float    *zdst = zrow ? &zrow[rx] : NULL;
#if SGL_PARETO && defined(__riscv)
                    rs->pareto_pt = pt;
                    rs->pareto_ptime = ptime;
                    rs->pareto_pstage = pstage;
#endif
                    rs->pf_shade += sgl_prog_direct_shade_store_m2(rs, st, frag_simt, ctx, cdst, zdst);
#if SGL_PARETO && defined(__riscv)
                    ptime = rs->pareto_ptime;
                    pstage = rs->pareto_pstage;
#endif
                }
                PARETO_END();
                x += (int)vl;
            }
            rs->row_e[0] += ts->Ay0; rs->row_e[1] += ts->Ay1; rs->row_e[2] += ts->Ay2;
        }
        if (batch_rows && !group_rows)
            rs->pf_shade += flush_rows(queue, fb, st, frag_simt, ctx);
        if (rs->wrote_stencil | rs->wrote_depth | rs->wrote_color | sgl_prof_enabled)
            sgl_prog_finish_tri(rs, fb);
        return;
    }

    raster_tri_prog_scalar(fb, ts, nvary, st, frag, ctx);
#endif
}

/* Points and lines are front facing for stencil selection. Shade before the
 * stencil/depth updates so discard suppresses every attachment side effect. */
static void raster_single_sample(sgl_framebuffer *fb, const sgl_drawstate *st,
                                 int x, int y, float z, const float *vary,
                                 sgl_frag_fn frag, void *ctx)
{
    if (st->scissor_on && (x < st->sx0 || x > st->sx1 || y < st->sy0 || y > st->sy1))
        return;

    size_t offset = (size_t)y * (size_t)fb->w + (size_t)x;
    float *depth = fb->depth ? fb->depth + offset : NULL;
    if (depth && st->depth_bounds_on && (*depth < st->depth_bounds_min ||
                                         *depth > st->depth_bounds_max))
        return;

    float rgba[4];
    if (st->has_discard || (fb->color && st->color_mask)) {
        sgl_scalar_set_fragcoord(x, fb->h - 1 - y);
        if (!frag(ctx, vary, rgba)) return;
    }

    int zpass = !st->depth_test || !depth || sgl_depth_pass(st->depth_func, z, *depth);
    if (st->stencil_test && fb->stencil) {
        uint8_t *stencil = fb->stencil + offset;
        const sgl_stencil_face *face = &st->stencil_front;
        int spass = sgl_stencil_pass(face, *stencil);
        int op = !spass ? face->sfail : zpass ? face->zpass : face->zfail;
        *stencil = sgl_stencil_apply_op(face, op, *stencil);
        if (face->write_mask && op != SGL_STENCIL_KEEP) {
            sgl_stile_mark_dirty_rect(fb, x, y, x, y);
            sgl_subhi_inval_stencil(fb);
        }
        if (!spass) return;
    }
    if (!zpass) return;

    if (st->depth_test && st->depth_write && depth) {
        *depth = z;
        if (sgl_hiz_enabled) sgl_hiz_mark_dirty_rect(fb, x, y, x, y);
        sgl_ztile_mark_dirty_rect(fb, x, y, x, y);
        sgl_subhi_inval_depth(fb, x, y, x, y);
    }
    if (!fb->color || !st->color_mask) return;
    uint32_t *color = fb->color + offset;
    if (st->blend != SGL_BLEND_NONE) {
        const float inv255 = 1.f / 255.f;
        const uint32_t d = *color;
        float dst[4] = { (d & 255u) * inv255, ((d >> 8) & 255u) * inv255,
                         ((d >> 16) & 255u) * inv255, (d >> 24) * inv255 };
        sgl_blend_generic_f(rgba, dst, &st->blendf);
    }
    uint32_t packed = pack_rgba(rgba[0], rgba[1], rgba[2], rgba[3]);
    if (st->color_mask == 15) {
        *color = packed;
    } else {
        uint32_t write_mask = 0;
        for (unsigned i = 0; i < 4; ++i)
            if (st->color_mask & (1 << i)) write_mask |= 255u << (8 * i);
        *color = (packed & write_mask) | (*color & ~write_mask);
    }
}

void sgl_raster_point(sgl_framebuffer *fb, const sgl_pvert *v,
                      const sgl_drawstate *st, sgl_frag_fn frag, void *ctx)
{
    if (!(v->x >= 0.f && (double)v->x < fb->w &&
          v->y > 0.f && (double)v->y <= fb->h)) return;
    int x = (int)v->x, y = (int)v->y;
    /* Points snap to the pixel containing the position in GL window coords. */
    if ((float)y == v->y) --y;
    sgl_scalar_point_x = (float)x + 1.f - v->x;
    sgl_scalar_point_y = (float)y + 1.f - v->y;
    raster_single_sample(fb, st, x, y, v->z, v->vary, frag, ctx);
}

/* Rotate the pixel diamond by 45 degrees to get two open slab intervals.
 * A segment hits it if the intersection has nonzero length and exits before
 * the final endpoint. Half-open coverage visits a strip join exactly once. */
static int diamond_slab(double start, double delta, double *entry, double *exit)
{
    if (delta == 0.) return start > -.5 && start < .5;
    double lo = (-.5 - start) / delta;
    double hi = (.5 - start) / delta;
    if (lo > hi) { double tmp = lo; lo = hi; hi = tmp; }
    if (lo > *entry) *entry = lo;
    if (hi < *exit) *exit = hi;
    return *entry < *exit;
}

void sgl_raster_line(sgl_framebuffer *fb, const sgl_pvert *a, const sgl_pvert *b,
                     int nvary, const sgl_drawstate *st, sgl_frag_fn frag, void *ctx)
{
    double dx = (double)b->x - a->x, dy = (double)b->y - a->y;
    double length2 = dx * dx + dy * dy;
    if (!(length2 > 0. && length2 <= DBL_MAX)) return;
    /* The spec uses (-epsilon,-epsilon^2) in bottom-origin window space. */
    double ax = (double)a->x - 0x1p-17, ay = (double)a->y + 0x1p-34;
    int x_major = (dx < 0. ? -dx : dx) >= (dy < 0. ? -dy : dy);
    double major = x_major ? ax : ay, dmajor = x_major ? dx : dy;
    double minor = x_major ? ay : ax, dminor = x_major ? dy : dx;
    int major_limit = x_major ? fb->w : fb->h;
    int minor_limit = x_major ? fb->h : fb->w;
    double lo = dmajor < 0. ? major + dmajor : major;
    double hi = dmajor < 0. ? major : major + dmajor;
    if (hi < 0. || lo >= major_limit) return;
    int first = lo > 0. ? (int)lo : 0;
    int last = hi < major_limit ? (int)hi : major_limit - 1;
    alignas(64) float vary[SGL_MAX_VARY];
    for (int i = first; i <= last; ++i) {
        double center = minor + (i + .5 - major) * (dminor / dmajor);
        /* A width-one major-axis step reaches at most the adjacent pixels
         * on either side of the minor coordinate at its center. */
        if (center < -1. || center > (double)minor_limit + 1.) continue;
        int base = center < 0. ? 0 : (center >= minor_limit ? minor_limit - 1 : (int)center);
        int start = base > 0 ? base - 1 : 0;
        int end = base + 1 < minor_limit ? base + 1 : minor_limit - 1;
        for (int j = start; j <= end; ++j) {
            int x = x_major ? i : j, y = x_major ? j : i;
            double rx = ax - (x + .5), ry = ay - (y + .5);
            double entry = 0., exit = 2.;
            if (!diamond_slab(rx + ry, dx + dy, &entry, &exit) ||
                !diamond_slab(rx - ry, dx - dy, &entry, &exit) || exit > 1.)
                continue;
            float t = (float)(((x + .5 - a->x) * dx + (y + .5 - a->y) * dy) / length2);
            float wa = (1.f - t) * a->invw, wb = t * b->invw;
            float inv = 1.f / (wa + wb);
            for (int k = 0; k < nvary; ++k)
                vary[k] = (wa * a->vary[k] + wb * b->vary[k]) * inv;
            raster_single_sample(fb, st, x, y, a->z + t * (b->z - a->z), vary, frag, ctx);
            break;  /* at most one fragment per major coordinate */
        }
    }
}

/* -------------------------------------------------------------------------
 * Public sgl.h API (simple, colour-only) layered on the rasteriser core.
 * ---------------------------------------------------------------------- */

void sgl_clear(sgl_framebuffer *fb, uint32_t rgba, float depth)
{
    SG_NSZ_SCOPE(clear);
    size_t n = (size_t)fb->w * fb->h;
    fb->clear_color = rgba;
    fb->clear_depth = depth;
    fb->clear_stencil = 0;
    fb->clear_valid = 1;
#if SGL_RVV
    uint32_t *cp = fb->color;
    float    *zp = fb->depth;
    if (cp && zp) {
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            __riscv_vse32_v_u32m8(&cp[i], __riscv_vmv_v_x_u32m8(rgba, vl), vl);
            __riscv_vse32_v_f32m8(&zp[i], __riscv_vfmv_v_f_f32m8(depth, vl), vl);
            i += vl;
        }
    } else if (cp) {
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            __riscv_vse32_v_u32m8(&cp[i], __riscv_vmv_v_x_u32m8(rgba, vl), vl);
            i += vl;
        }
    } else if (zp) {
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            __riscv_vse32_v_f32m8(&zp[i], __riscv_vfmv_v_f_f32m8(depth, vl), vl);
            i += vl;
        }
    }
#else
    for (size_t i = 0; i < n; ++i) {
        if (fb->color) fb->color[i] = rgba;
        if (fb->depth) fb->depth[i] = depth;
    }
#endif
    if (fb->depth && fb->depth_tiles) {
        int nt = fb->depth_tiles_w * fb->depth_tiles_h;
        for (int i = 0; i < nt; ++i) {
            fb->depth_tiles[i * 2 + 0] = depth;
            fb->depth_tiles[i * 2 + 1] = depth;
        }
    }
    if (fb->stencil) {
#if SGL_RVV
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e8m8(n - i);
            __riscv_vse8_v_u8m8(&fb->stencil[i], __riscv_vmv_v_x_u8m8(0, vl), vl);
            i += vl;
        }
#else
        memset(fb->stencil, 0, n);
#endif
        if (fb->stencil_tiles) {
            int nt = fb->stencil_tiles_w * fb->stencil_tiles_h;
            for (int i = 0; i < nt; ++i)
                fb->stencil_tiles[i] = SGL_STILE_PACK(0u, 0u);
        }
    }
}

static sgl_scrvert project(const sgl_framebuffer *fb, const sgl_vertex *v)
{
    float invw = 1.f / v->w;
    sgl_scrvert s;
    s.x = (v->x * invw * 0.5f + 0.5f) * (float)fb->w;
    s.y = (1.f - (v->y * invw * 0.5f + 0.5f)) * (float)fb->h;
    s.z = v->z * invw * 0.5f + 0.5f;
    s.invw = invw;
    s.r = v->r * invw; s.g = v->g * invw; s.b = v->b * invw; s.a = v->a * invw;
    s.u = 0.f; s.v = 0.f;
    return s;
}

void sgl_draw_triangles(sgl_framebuffer *fb, const sgl_vertex *verts, int count)
{
    sgl_drawstate st;
    memset(&st, 0, sizeof(st));
    st.depth_test = 1;
    st.blend = SGL_BLEND_NONE;
    st.depth_func = SGL_DEPTH_LESS;
    st.depth_write = 1;
    st.color_mask = 0xF;
    st.stencil_front.func = st.stencil_back.func = SGL_DEPTH_ALWAYS;
    st.stencil_front.read_mask = st.stencil_back.read_mask = 0xFFu;
    st.stencil_front.write_mask = st.stencil_back.write_mask = 0xFFu;
    st.stencil_front.sfail = st.stencil_back.sfail = SGL_STENCIL_KEEP;
    st.stencil_front.zfail = st.stencil_back.zfail = SGL_STENCIL_KEEP;
    st.stencil_front.zpass = st.stencil_back.zpass = SGL_STENCIL_KEEP;
    st.stencil_frontface = 1;
    for (int i = 0; i + 2 < count; i += 3) {
        sgl_raster_tri(fb, project(fb, &verts[i]), project(fb, &verts[i + 1]),
                       project(fb, &verts[i + 2]), &st);
    }
}

int sgl_rvv_enabled(void) { return SGL_RVV; }

/* Compile away queue mode in the direct vs pooled paths. Passing setup!=0
 * into raster_tri_direct eliminates the duplicate 4,888-insn raster_tri_cached
 * clone while keeping the hot inner loop completely unchanged. */
#if SGL_RVV
#define SGL_RASTER_NO_SLP SGL_RVV_NO_SLP
#else
#define SGL_RASTER_NO_SLP
#endif
#define SGL_RASTER_BODY(NAME, ROWS, CACHED) \
static __attribute__((noinline)) SGL_RASTER_NO_SLP void NAME(sgl_framebuffer *fb, \
    const sgl_pvert *a,const sgl_pvert *b,const sgl_pvert *c,int nvary, \
    const sgl_drawstate *st,sgl_frag_fn frag,sgl_frag_simt_fn simt,void *ctx, \
    const sgl_tri_setup *setup) \
{ raster_tri_prog(fb,a,b,c,nvary,st,frag,simt,ctx,setup,ROWS,CACHED); }
SGL_RASTER_BODY(raster_tri_direct,0,setup!=0)
#if SGL_RVV
SGL_RASTER_BODY(raster_tri_rows,1,setup!=0)
SGL_RASTER_BODY(raster_tri_staged,2,setup!=0)
SGL_RASTER_BODY(raster_tri_sample_groups,3,setup!=0)
#endif
#undef SGL_RASTER_BODY
#undef SGL_RASTER_NO_SLP

#if SGL_RVV
/* Compact setup state for raster_tri_depth_stencil_m8 (separates setup +
 * stile/ztile/subhi/hiz culling from the hot inner loop so setup temporaries
 * and call-clobbered registers never bloat inner-loop spills). */
typedef struct {
    float ax, ay, az, bx, by, cx, cy;
    float Ax0, Ax1, Ax2, Ay0, Ay1, Ay2;
    float invAx0, invAx1, invAx2;
    float dz_dx, dz_dy;
    int minx, miny, maxx, maxy;
    int depth_test, depth_func, depth_write;
    int stencil_test, stencil_compare, stencil_sfail_write, stencil_depth_write;
    int db_on, z_always_fail;
    const sgl_stencil_face *stencil;
    const uint64_t *subhi_spass;
    uint16_t subhi_zskip;
    int subhi_cx0, subhi_cy0;
} sgl_ds_m8_state;

/* Out-of-line stile/ztile/subhi/hiz culling for sgl_ds_m8_setup so setup
 * geometry math and culling temporaries never share callee-saved registers. */
static __attribute__((noinline)) int sgl_ds_m8_cull(
    sgl_ds_m8_state *d, sgl_framebuffer *fb, const sgl_drawstate *st,
    float bz, float cz)
{
    const int minx = d->minx, miny = d->miny, maxx = d->maxx, maxy = d->maxy;
    const int depth_test = d->depth_test;
    int depth_func = d->depth_func;
    const int stencil_test = d->stencil_test;
    const sgl_stencil_face *stencil = d->stencil;
    int stile_res = 2;
    if (stencil_test && fb->stencil_tiles) {
        stile_res = sgl_stile_check_rect(fb, minx, miny, maxx, maxy, stencil);
        if (stile_res == 0 && (!stencil->write_mask || stencil->sfail == SGL_STENCIL_KEEP)) {
            SGL_DIAG_INC(sgl_dbg_tris_stile_culled);
            return 0;
        }
    }
    if (stencil_test && stile_res == 2 && stencil->func != SGL_DEPTH_ALWAYS &&
        (!stencil->write_mask || stencil->sfail == SGL_STENCIL_KEEP) &&
        g_subhi.active && g_subhi.fb == fb) {
        int sres = sgl_subhi_check_stencil_rect(fb, minx, miny, maxx, maxy, stencil,
                                                &d->subhi_spass, &d->subhi_cx0, &d->subhi_cy0);
        if (sres == 0) {
            SGL_DIAG_INC(sgl_dbg_tris_stile_culled);
            return 0;
        }
        if (sres == 1) stile_res = 1;
    }
    int db_on = d->db_on;
    int z_always_fail = 0;
    if (fb->depth && (db_on || (depth_test && depth_func != SGL_DEPTH_ALWAYS))) {
        sgl_zcheck_args za = {
            fb, minx, miny, maxx, maxy,
            d->ax, d->ay, d->az, bz, cz,
            d->dz_dx, d->dz_dy,
            st->depth_bounds_min, st->depth_bounds_max,
            1, depth_test, depth_func, d->depth_write, 0,
            stencil_test, stile_res, db_on, 1, stencil
        };
        if (sgl_depth_tiles_enabled && fb->depth_tiles) {
            int zf = sgl_ztile_check_tri_rect(&za);
            if (zf & 1) return 0;
            if (zf & 2) { db_on = 0; za.db_on = 0; }
            if (zf & 4) { depth_func = SGL_DEPTH_ALWAYS; za.depth_func = SGL_DEPTH_ALWAYS; }
            if (zf & 8) z_always_fail = 1;
        }
        if (g_subhi.active && g_subhi.fb == fb &&
            (db_on || (depth_test && !z_always_fail && depth_func != SGL_DEPTH_ALWAYS))) {
            int zf = sgl_subhi_classify_zblocks(&za, &d->subhi_zskip, &d->subhi_cx0, &d->subhi_cy0);
            if (zf & 1) return 0;
            if (zf & 2) db_on = 0;
            if (zf & 4) depth_func = SGL_DEPTH_ALWAYS;
            if (zf & 8) z_always_fail = 1;
        }
    }
    int hiz_safe = !stencil_test ||
        (stencil->sfail == SGL_STENCIL_KEEP && stencil->zfail == SGL_STENCIL_KEEP);
    if (sgl_hiz_enabled && !g_tilebuf.active && hiz_safe && depth_test &&
        (depth_func == SGL_DEPTH_LESS || depth_func == SGL_DEPTH_LEQUAL)) {
        float zmin = fminf_(d->az, fminf_(bz, cz));
        if (hiz_cull(fb, minx, miny, maxx, maxy, zmin)) return 0;
    }
    d->depth_func = depth_func;
    d->db_on = db_on;
    d->z_always_fail = z_always_fail;
    d->stencil_compare = stencil_test && stile_res != 1 &&
        (!sgl_stencil_always_fast || stencil->func != SGL_DEPTH_ALWAYS);
    return 1;
}

#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen == 256
/* Allows matched-scene tests to compare the same binary with rejection off. */
int sgl_shadow_tile_reject = 1;

static inline int sgl_ds_m8_bounded_coord(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & UINT32_C(0x7fffffff)) <= UINT32_C(0x45000000); /* 2048.f */
}

static inline int sgl_ds_m8_edge_outside(float x, float y, float dx, float dy,
                                       float x0, float y0, float x1, float y1)
{
    const float ex = dx * ((dx < 0.f ? x0 : x1) - x);
    const float ey = dy * ((dy < 0.f ? y0 : y1) - y);
    /* The maximizing corner bounds every sample. With all coordinates
     * bounded by 2048, each product has magnitude at most 2^24. The margin
     * covers a product rounded separately instead of fused with the add. */
    return ex + ey < -4.f;
}
#endif

static __attribute__((noinline)) int sgl_ds_m8_setup(
    sgl_ds_m8_state *d, sgl_framebuffer *fb,
    const sgl_pvert *A, const sgl_pvert *B, const sgl_pvert *C,
    const sgl_drawstate *st, const sgl_tri_setup *prepared)
{
    float ax = A->x, ay = A->y, az = A->z;
    float bx = B->x, by = B->y, bz = B->z;
    float cx = C->x, cy = C->y, cz = C->z;
#if !defined(__riscv_v_fixed_vlen) || __riscv_v_fixed_vlen != 256
    float invArea = prepared ? prepared->inv_area : 0.f;
#endif
    float area = 0.f;
    if (!prepared) {
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (area == 0.f) return 0;
        if (area < 0.f) {
            float tx = bx, ty = by, tz = bz;
            bx = cx; by = cy; bz = cz;
            cx = tx; cy = ty; cz = tz;
            area = -area;
        }
#if !defined(__riscv_v_fixed_vlen) || __riscv_v_fixed_vlen != 256
        invArea = 1.f / area;
        float zoff = sgl_poly_offset_z(st, invArea, ax, ay, az, bx, by, bz, cx, cy, cz);
        az += zoff; bz += zoff; cz += zoff;
#endif
    }

    int minx = prepared ? prepared->minx : ifloor(fminf_(ax, fminf_(bx, cx)));
    int maxx = prepared ? prepared->maxx : ifloor(fmaxf_(ax, fmaxf_(bx, cx)));
    int miny = prepared ? prepared->miny : ifloor(fminf_(ay, fminf_(by, cy)));
    int maxy = prepared ? prepared->maxy : ifloor(fmaxf_(ay, fmaxf_(by, cy)));
#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen == 256
    const int full_minx = minx, full_miny = miny;
    const int full_maxx = maxx, full_maxy = maxy;
#endif
    if (!sgl_clamp_tri_bbox(fb, st, &minx, &miny, &maxx, &maxy)) return 0;

    const float Ax0 = -(cy - by), Ax1 = -(ay - cy), Ax2 = -(by - ay);
    const float Ay0 =  (cx - bx), Ay1 =  (ax - cx), Ay2 =  (bx - ax);
#if defined(__riscv_v_fixed_vlen) && __riscv_v_fixed_vlen == 256
    if (sgl_shadow_tile_reject && !prepared && st->stencil_test && !st->depth_write &&
        (minx != full_minx || maxx != full_maxx) &&
        (miny != full_miny || maxy != full_maxy) && maxx < 2048 && maxy < 2048 &&
        sgl_ds_m8_bounded_coord(ax) && sgl_ds_m8_bounded_coord(ay) &&
        sgl_ds_m8_bounded_coord(bx) && sgl_ds_m8_bounded_coord(by) &&
        sgl_ds_m8_bounded_coord(cx) && sgl_ds_m8_bounded_coord(cy)) {
        const float x0 = (float)minx + 0.5f, y0 = (float)miny + 0.5f;
        const float x1 = (float)maxx + 0.5f, y1 = (float)maxy + 0.5f;
        if (sgl_ds_m8_edge_outside(bx, by, Ax0, Ay0, x0, y0, x1, y1) ||
            sgl_ds_m8_edge_outside(cx, cy, Ax1, Ay1, x0, y0, x1, y1) ||
            sgl_ds_m8_edge_outside(ax, ay, Ax2, Ay2, x0, y0, x1, y1))
            return 0;
    }
    float invArea = prepared ? prepared->inv_area : 1.f / area;
    if (!prepared) {
        float zoff = sgl_poly_offset_z(st, invArea, ax, ay, az, bx, by, bz, cx, cy, cz);
        az += zoff; bz += zoff; cz += zoff;
    }
#endif
    d->ax = ax; d->ay = ay; d->az = az;
    d->bx = bx; d->by = by; d->cx = cx; d->cy = cy;
    const float dz_ba = bz - az, dz_ca = cz - az;
    d->Ax0 = Ax0; d->Ax1 = Ax1; d->Ax2 = Ax2;
    d->Ay0 = Ay0; d->Ay1 = Ay1; d->Ay2 = Ay2;
    d->dz_dx = (dz_ba * Ax1 + dz_ca * Ax2) * invArea;
    d->dz_dy = (dz_ba * Ay1 + dz_ca * Ay2) * invArea;
    d->minx = minx; d->miny = miny; d->maxx = maxx; d->maxy = maxy;

    const int stencil_test = st->stencil_test && fb->stencil;
    const sgl_stencil_face *stencil =
        st->stencil_frontface ? &st->stencil_front : &st->stencil_back;
    d->depth_test = st->depth_test && fb->depth;
    d->depth_func = st->depth_func;
    d->depth_write = st->depth_write;
    d->stencil_test = stencil_test;
    d->stencil = stencil;
    d->db_on = st->depth_bounds_on && fb->depth;
    d->z_always_fail = 0;
    d->subhi_spass = NULL; d->subhi_zskip = 0u;
    d->subhi_cx0 = 0; d->subhi_cy0 = 0;

    if (!sgl_ds_m8_cull(d, fb, st, bz, cz))
        return 0;

    d->invAx0 = d->Ax0 != 0.f ? 1.f / d->Ax0 : 0.f;
    d->invAx1 = d->Ax1 != 0.f ? 1.f / d->Ax1 : 0.f;
    d->invAx2 = d->Ax2 != 0.f ? 1.f / d->Ax2 : 0.f;
    d->stencil_sfail_write = !sgl_stencil_noop_prune ||
        (stencil->write_mask && stencil->sfail != SGL_STENCIL_KEEP);
    d->stencil_depth_write = !sgl_stencil_noop_prune ||
        (stencil->write_mask && (stencil->zfail != SGL_STENCIL_KEEP ||
                                 stencil->zpass != SGL_STENCIL_KEEP));
    return 1;
}

/* Compact parameter block for partial-width (< VLMAX_E32M8) ds_m8 tail calls
 * so main full-m8 loops pass 2 pointers instead of 12 ABI args. */
typedef struct {
    float *zrow;
    uint8_t *srow;
    int x, rx, all_in, delta_pack;
    size_t span_w;
    float by0, by1, by2, z_ay;
} sgl_ds_tail_ctx;

/* Partial-width (< VLMAX_E32M8) tail for sgl_ds_m8_depth_only so the hot
 * full-m8 loop runs with 0 dynamic vsetvli and minimal register pressure. */
static __attribute__((noinline)) int sgl_ds_m8_depth_only_tail(
    const sgl_ds_m8_state *d, const sgl_ds_tail_ctx *tc)
{
    const float fx0 = (float)tc->x + 0.5f;
    const float ax = d->ax, bx = d->bx, cx = d->cx;
    const float dz_dx = d->dz_dx;
    const int depth_func = d->depth_func;
    const int all_in = tc->all_in, rx = tc->rx;
    float *const zrow = tc->zrow;
    size_t vl = __riscv_vsetvl_e32m8(tc->span_w);
    vbool4_t cov = __riscv_vmset_m_b4(vl);
    if (!all_in) {
        vfloat32m8_t px = __riscv_vfadd_vf_f32m8(sgl_load_lane_f32_m8(vl), fx0, vl);
        vfloat32m8_t e0 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, bx, vl), d->Ax0, vl), tc->by0, vl);
        cov = __riscv_vmfge_vf_f32m8_b4(e0, 0.f, vl);
        vfloat32m8_t e1 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, cx, vl), d->Ax1, vl), tc->by1, vl);
        cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e1, 0.f, vl), vl);
        vfloat32m8_t e2 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, ax, vl), d->Ax2, vl), tc->by2, vl);
        cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e2, 0.f, vl), vl);
        if (!__riscv_vcpop_m_b4(cov, vl)) return 0;
    }
    const float z_x0 = tc->z_ay + dz_dx * (fx0 - ax);
    vfloat32m8_t z = (dz_dx == 0.f)
        ? __riscv_vfmv_v_f_f32m8(z_x0, vl)
        : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(vl), dz_dx, vl), z_x0, vl);
    if (depth_func == SGL_DEPTH_ALWAYS) {
        if (all_in) __riscv_vse32_v_f32m8(&zrow[rx], z, vl);
        else        __riscv_vse32_v_f32m8_m(cov, &zrow[rx], z, vl);
        return 1;
    }
    vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], vl);
    vbool4_t dp = (depth_func == SGL_DEPTH_LESS)
        ? __riscv_vmflt_vv_f32m8_b4(z, zb, vl)
        : __riscv_vmfle_vv_f32m8_b4(z, zb, vl);
    vbool4_t wr = all_in ? dp : __riscv_vmand_mm_b4(cov, dp, vl);
    if (__riscv_vcpop_m_b4(wr, vl)) {
        __riscv_vse32_v_f32m8_m(wr, &zrow[rx], z, vl);
        return 1;
    }
    return 0;
}

static __attribute__((noinline)) int sgl_ds_m8_depth_only_vlmax(
    const sgl_ds_m8_state *d, const sgl_ds_tail_ctx *tc)
{
#define DVL __riscv_vsetvlmax_e32m8()
    const float fx0 = (float)tc->x + 0.5f;
    const float ax = d->ax, bx = d->bx, cx = d->cx;
    const int depth_func = d->depth_func;
    const float dz_dx = d->dz_dx;
    const float z_x0 = tc->z_ay + dz_dx * (fx0 - ax);
    float *const zrow = tc->zrow;
    const int rx = tc->rx;
    if (tc->all_in) {
        vfloat32m8_t z = (dz_dx == 0.f)
            ? __riscv_vfmv_v_f_f32m8(z_x0, DVL)
            : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(DVL), dz_dx, DVL), z_x0, DVL);
        if (depth_func == SGL_DEPTH_ALWAYS) {
            __riscv_vse32_v_f32m8(&zrow[rx], z, DVL);
            return 1;
        }
        vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], DVL);
        vbool4_t wr = (depth_func == SGL_DEPTH_LESS)
            ? __riscv_vmflt_vv_f32m8_b4(z, zb, DVL)
            : __riscv_vmfle_vv_f32m8_b4(z, zb, DVL);
        size_t pass_cnt = __riscv_vcpop_m_b4(wr, DVL);
        if (pass_cnt) {
            if (pass_cnt == SGL_VLMAX_E32M8) __riscv_vse32_v_f32m8(&zrow[rx], z, DVL);
            else                             __riscv_vse32_v_f32m8_m(wr, &zrow[rx], z, DVL);
            return 1;
        }
        return 0;
    }
    vfloat32m8_t px = __riscv_vfadd_vf_f32m8(sgl_load_lane_f32_m8(DVL), fx0, DVL);
    vfloat32m8_t e0 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, bx, DVL), d->Ax0, DVL), tc->by0, DVL);
    vbool4_t cov = __riscv_vmfge_vf_f32m8_b4(e0, 0.f, DVL);
    vfloat32m8_t e1 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, cx, DVL), d->Ax1, DVL), tc->by1, DVL);
    cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e1, 0.f, DVL), DVL);
    vfloat32m8_t e2 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, ax, DVL), d->Ax2, DVL), tc->by2, DVL);
    cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e2, 0.f, DVL), DVL);
    if (!__riscv_vcpop_m_b4(cov, DVL)) return 0;
    vfloat32m8_t z = (dz_dx == 0.f)
        ? __riscv_vfmv_v_f_f32m8(z_x0, DVL)
        : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(DVL), dz_dx, DVL), z_x0, DVL);
    if (depth_func == SGL_DEPTH_ALWAYS) {
        __riscv_vse32_v_f32m8_m(cov, &zrow[rx], z, DVL);
        return 1;
    }
    vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], DVL);
    vbool4_t dp = (depth_func == SGL_DEPTH_LESS)
        ? __riscv_vmflt_vv_f32m8_b4(z, zb, DVL)
        : __riscv_vmfle_vv_f32m8_b4(z, zb, DVL);
    vbool4_t wr = __riscv_vmand_mm_b4(cov, dp, DVL);
    if (__riscv_vcpop_m_b4(wr, DVL)) {
        __riscv_vse32_v_f32m8_m(wr, &zrow[rx], z, DVL);
        return 1;
    }
    return 0;
#undef DVL
}

/* Hot leaf kernel 1: depth-only prepass (cmask==0, !stencil_test, !db_on,
 * depth_test && depth_write). Full-m8 spans (interior & edge) run at pure
 * static VLMAX (0 dynamic vsetvli); < VLMAX tails delegate out-of-line. */
static __attribute__((noinline)) int sgl_ds_m8_depth_only(
    const sgl_ds_m8_state *d, sgl_framebuffer *fb)
{
    int wrote_depth = 0;
    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    const int tb_cx0 = tb_on ? g_tilebuf.cx0 : 0;
    const int tb_cy0 = tb_on ? g_tilebuf.cy0 : 0;
    float *const zbase = tb_on ? g_tilebuf.depth : fb->depth;
    const size_t zstride = tb_on ? 64u : (size_t)fb->w;

    for (int y = d->miny; y <= d->maxy; ++y) {
        const unsigned rskip = d->subhi_zskip ? ((d->subhi_zskip >> (((y - d->subhi_cy0) >> 2) * 4)) & 0xFu) : 0u;
        if (rskip == 0xFu) continue;
        const float py = (float)y + 0.5f;
        const float minx_f = (float)d->minx + 0.5f;
        const float by0 = d->Ay0 * (py - d->by);
        const float by1 = d->Ay1 * (py - d->cy);
        const float by2 = d->Ay2 * (py - d->ay);
        const float row_e0 = by0 + d->Ax0 * (minx_f - d->bx);
        const float row_e1 = by1 + d->Ax1 * (minx_f - d->cx);
        const float row_e2 = by2 + d->Ax2 * (minx_f - d->ax);

        int sxL, sxR;
        if (!sgl_scanline_span(d->minx, d->maxx, d->Ax0, d->Ax1, d->Ax2,
                               d->invAx0, d->invAx1, d->invAx2,
                               row_e0, row_e1, row_e2, &sxL, &sxR))
            continue;
        if (rskip) {
            int subhi_cx0 = d->subhi_cx0;
            int bx0 = (sxL - subhi_cx0) >> 4, bx1 = (sxR - subhi_cx0) >> 4;
            unsigned span_blks = ((1u << (bx1 - bx0 + 1)) - 1u) << bx0;
            unsigned act_blks = span_blks & ~rskip;
            if (!act_blks) continue;
            int first_x = subhi_cx0 + (sgl_ctz32(act_blks) << 4);
            int last_x  = subhi_cx0 + ((32 - __builtin_clz(act_blks)) << 4) - 1;
            if (first_x > sxL) sxL = first_x;
            if (last_x  < sxR) sxR = last_x;
            if (sxL > sxR) continue;
        }

        const float z_ay = d->az + d->dz_dy * (py - d->ay);
        float *zrow = zbase + (size_t)(y - tb_cy0) * zstride;

        for (int x = sxL; x <= sxR; ) {
            if (rskip) {
                int bx_i = (x - d->subhi_cx0) >> 4;
                if (rskip & (1u << bx_i)) {
                    x = d->subhi_cx0 + ((bx_i + 1) << 4);
                    continue;
                }
            }
            size_t rem = (size_t)(sxR - x + 1);
            if (rskip) {
                int bx_i = (x - d->subhi_cx0) >> 4;
                unsigned rem_skip = (rskip >> (bx_i + 1)) & 0xFu;
                int run_end = rem_skip ? (bx_i + 1 + sgl_ctz32(rem_skip)) : 4;
                int max_end = d->subhi_cx0 + (run_end << 4) - 1;
                if (max_end < sxR) rem = (size_t)(max_end - x + 1);
            }
            const int full_span = (rem >= SGL_VLMAX_E32M8);
            const size_t span_w = full_span ? SGL_VLMAX_E32M8 : rem;
            const float fx0 = (float)x + 0.5f;
            const float fx1 = (float)(x + (int)span_w - 1) + 0.5f;
            const float ax = d->ax, bx = d->bx, cx = d->cx;
            const float Ax0 = d->Ax0, Ax1 = d->Ax1, Ax2 = d->Ax2;
            const float e0_a = by0 + Ax0 * (fx0 - bx), e0_b = by0 + Ax0 * (fx1 - bx);
            const float e1_a = by1 + Ax1 * (fx0 - cx), e1_b = by1 + Ax1 * (fx1 - cx);
            const float e2_a = by2 + Ax2 * (fx0 - ax), e2_b = by2 + Ax2 * (fx1 - ax);
            if ((e0_a < 0.f && e0_b < 0.f) ||
                (e1_a < 0.f && e1_b < 0.f) ||
                (e2_a < 0.f && e2_b < 0.f)) {
                x += (int)span_w; continue;
            }
            const int all_in = (e0_a >= 0.f && e0_b >= 0.f &&
                                e1_a >= 0.f && e1_b >= 0.f &&
                                e2_a >= 0.f && e2_b >= 0.f);
            const int rx = x - tb_cx0;

            sgl_ds_tail_ctx tc = { zrow, NULL, x, rx, all_in, 0, span_w, by0, by1, by2, z_ay };
            if (__builtin_expect(full_span, 1)) {
                if (sgl_ds_m8_depth_only_vlmax(d, &tc))
                    wrote_depth = 1;
            } else if (sgl_ds_m8_depth_only_tail(d, &tc)) {
                wrote_depth = 1;
            }
            x += (int)span_w;
        }
    }
    return wrote_depth;
}

#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
/* One- and two-pixel tails use scalar edge tests to avoid vector mask and VL setup.
 * Keep the per-lane products and sums separate, as in the RVV tail. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static __attribute__((noinline)) int sgl_shadow_short_span(
    const sgl_ds_m8_state *d, const sgl_ds_tail_ctx *tc, float fx0, float z_x0,
    int uniform_delta, int delta_zf, int delta_zp)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int wrote = 0;
    for (size_t i = 0; i < tc->span_w; ++i) {
        const float px = fx0 + (float)i;
        if (!tc->all_in &&
            !(tc->by0 + d->Ax0 * (px - d->bx) >= 0.f &&
              tc->by1 + d->Ax1 * (px - d->cx) >= 0.f &&
              tc->by2 + d->Ax2 * (px - d->ax) >= 0.f))
            continue;

        const size_t x = (size_t)tc->rx + i;
        int delta = uniform_delta;
        if (!delta) {
            const float z = d->dz_dx == 0.f ? z_x0 : z_x0 + (float)i * d->dz_dx;
            const float zb = tc->zrow[x];
            const int pass = d->depth_func == SGL_DEPTH_LESS ? z < zb : z <= zb;
            delta = pass ? delta_zp : delta_zf;
        }
        if (delta) {
            tc->srow[x] += delta;
            wrote = 1;
        }
    }
    return wrote;
}
#endif

/* Partial-width (< VLMAX_E32M8) tail for sgl_ds_m8_shadow_vol so the hot
 * full-m8 loop runs with 0 dynamic vsetvli and minimal register pressure. */
static __attribute__((noinline)) int sgl_ds_m8_shadow_vol_tail(
    const sgl_ds_m8_state *d, const sgl_ds_tail_ctx *tc, int uniform_delta)
{
    const int8_t delta_zf = (int8_t)(tc->delta_pack & 0xFF);
    const int8_t delta_zp = (int8_t)((tc->delta_pack >> 8) & 0xFF);
    const float fx0 = (float)tc->x + 0.5f;
    const float ax = d->ax, bx = d->bx, cx = d->cx;
    const int depth_func = d->depth_func;
    const int all_in = tc->all_in, rx = tc->rx;
    const float *const zrow = tc->zrow;
    uint8_t *const srow = tc->srow;
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
    if (tc->span_w <= 2) {
        const float z_x0 = uniform_delta ? 0.f : tc->z_ay + d->dz_dx * (fx0 - ax);
        return sgl_shadow_short_span(d, tc, fx0, z_x0, uniform_delta, delta_zf, delta_zp);
    }
#endif
    size_t vl = __riscv_vsetvl_e32m8(tc->span_w);
    vbool4_t cov = __riscv_vmset_m_b4(vl);
    if (!all_in) {
        vfloat32m8_t px = __riscv_vfadd_vf_f32m8(sgl_load_lane_f32_m8(vl), fx0, vl);
        vfloat32m8_t e0 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, bx, vl), d->Ax0, vl), tc->by0, vl);
        cov = __riscv_vmfge_vf_f32m8_b4(e0, 0.f, vl);
        vfloat32m8_t e1 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, cx, vl), d->Ax1, vl), tc->by1, vl);
        cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e1, 0.f, vl), vl);
        vfloat32m8_t e2 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, ax, vl), d->Ax2, vl), tc->by2, vl);
        cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e2, 0.f, vl), vl);
        if (!__riscv_vcpop_m_b4(cov, vl)) return 0;
    }
    if (uniform_delta) {
        size_t vl8 = __riscv_vsetvl_e8m2(vl);
        vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], vl8);
        s = __riscv_vadd_vx_u8m2(s, (uint8_t)uniform_delta, vl8);
        if (all_in) __riscv_vse8_v_u8m2(&srow[rx], s, vl8);
        else        __riscv_vse8_v_u8m2_m(cov, &srow[rx], s, vl8);
        return 1;
    }
    const float dz_dx = d->dz_dx;
    const float z_x0 = tc->z_ay + dz_dx * (fx0 - ax);
    vfloat32m8_t z = (dz_dx == 0.f)
        ? __riscv_vfmv_v_f_f32m8(z_x0, vl)
        : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(vl), dz_dx, vl), z_x0, vl);
    vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], vl);
    vbool4_t dp = (depth_func == SGL_DEPTH_LESS)
        ? __riscv_vmflt_vv_f32m8_b4(z, zb, vl)
        : __riscv_vmfle_vv_f32m8_b4(z, zb, vl);
    vbool4_t wr = all_in ? dp : __riscv_vmand_mm_b4(cov, dp, vl);
    vbool4_t zfail = all_in ? __riscv_vmnot_m_b4(wr, vl) : __riscv_vmandn_mm_b4(cov, wr, vl);
    int do_zf = delta_zf && __riscv_vcpop_m_b4(zfail, vl);
    int do_zp = delta_zp && __riscv_vcpop_m_b4(wr, vl);
    if (do_zf || do_zp) {
        size_t vl8 = __riscv_vsetvl_e8m2(vl);
        vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], vl8);
        if (do_zf && !do_zp) {
            __riscv_vse8_v_u8m2_m(zfail, &srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zf, vl8), vl8);
        } else if (do_zp && !do_zf) {
            __riscv_vse8_v_u8m2_m(wr, &srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zp, vl8), vl8);
        } else {
            vbool4_t sm = __riscv_vmor_mm_b4(zfail, wr, vl8);
            s = __riscv_vadd_vx_u8m2_mu(zfail, s, s, (uint8_t)delta_zf, vl8);
            s = __riscv_vadd_vx_u8m2_mu(wr, s, s, (uint8_t)delta_zp, vl8);
            __riscv_vse8_v_u8m2_m(sm, &srow[rx], s, vl8);
        }
        return 1;
    }
    return 0;
}

/* Hot leaf kernel 2: shadow-volume stencil pass (cmask==0, stencil_test,
 * !stencil_compare, !depth_write, !db_on, write_mask==0xFF, ops in
 * {KEEP, INCR_WRAP, DECR_WRAP}, depth_func in {LESS, LEQUAL, ALWAYS}).
 * Full-m8 spans (interior & edge) run at static VLMAX (0 dynamic vsetvli). */
static __attribute__((noinline)) int sgl_ds_m8_shadow_vol(
    const sgl_ds_m8_state *d, sgl_framebuffer *fb)
{
    int wrote_stencil = 0;
    const int op_zf = d->stencil->zfail, op_zp = d->stencil->zpass;
    const int8_t delta_zf = (op_zf == SGL_STENCIL_INCR_WRAP) ? 1 : (op_zf == SGL_STENCIL_DECR_WRAP ? -1 : 0);
    const int8_t delta_zp = (op_zp == SGL_STENCIL_INCR_WRAP) ? 1 : (op_zp == SGL_STENCIL_DECR_WRAP ? -1 : 0);
    if (!delta_zf && !delta_zp) return 0;
    const int depth_func = d->depth_func;
    const int uniform = d->z_always_fail || !d->depth_test ||
                        depth_func == SGL_DEPTH_ALWAYS || delta_zf == delta_zp;
    const int uniform_delta = uniform ? (d->z_always_fail ? delta_zf : delta_zp) : 0;
    if (uniform && !uniform_delta) return 0;
    const int delta_pack = ((int)(uint8_t)delta_zf) | (((int)(uint8_t)delta_zp) << 8);
    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    const int tb_cx0 = tb_on ? g_tilebuf.cx0 : 0;
    const int tb_cy0 = tb_on ? g_tilebuf.cy0 : 0;
    float *const zbase = tb_on ? g_tilebuf.depth : fb->depth;
    uint8_t *const sbase = tb_on ? g_tilebuf.stencil : fb->stencil;
    const size_t stride = tb_on ? 64u : (size_t)fb->w;

    for (int y = d->miny; y <= d->maxy; ++y) {
        const unsigned rskip = d->subhi_zskip ? ((d->subhi_zskip >> (((y - d->subhi_cy0) >> 2) * 4)) & 0xFu) : 0u;
        if (rskip == 0xFu) continue;
        const float py = (float)y + 0.5f;
        const float minx_f = (float)d->minx + 0.5f;
        const float by0 = d->Ay0 * (py - d->by);
        const float by1 = d->Ay1 * (py - d->cy);
        const float by2 = d->Ay2 * (py - d->ay);
        const float row_e0 = by0 + d->Ax0 * (minx_f - d->bx);
        const float row_e1 = by1 + d->Ax1 * (minx_f - d->cx);
        const float row_e2 = by2 + d->Ax2 * (minx_f - d->ax);

        int sxL, sxR;
        if (!sgl_scanline_span(d->minx, d->maxx, d->Ax0, d->Ax1, d->Ax2,
                               d->invAx0, d->invAx1, d->invAx2,
                               row_e0, row_e1, row_e2, &sxL, &sxR))
            continue;
        if (rskip) {
            int subhi_cx0 = d->subhi_cx0;
            int bx0 = (sxL - subhi_cx0) >> 4, bx1 = (sxR - subhi_cx0) >> 4;
            unsigned span_blks = ((1u << (bx1 - bx0 + 1)) - 1u) << bx0;
            unsigned act_blks = span_blks & ~rskip;
            if (!act_blks) continue;
            int first_x = subhi_cx0 + (sgl_ctz32(act_blks) << 4);
            int last_x  = subhi_cx0 + ((32 - __builtin_clz(act_blks)) << 4) - 1;
            if (first_x > sxL) sxL = first_x;
            if (last_x  < sxR) sxR = last_x;
            if (sxL > sxR) continue;
        }

        const float z_ay = d->az + d->dz_dy * (py - d->ay);
        const size_t row = (size_t)(y - tb_cy0) * stride;
        float   *zrow = zbase ? zbase + row : NULL;
        uint8_t *srow = sbase + row;

        for (int x = sxL; x <= sxR; ) {
            if (rskip) {
                int bx_i = (x - d->subhi_cx0) >> 4;
                if (rskip & (1u << bx_i)) {
                    x = d->subhi_cx0 + ((bx_i + 1) << 4);
                    continue;
                }
            }
            size_t rem = (size_t)(sxR - x + 1);
            if (rskip) {
                int bx_i = (x - d->subhi_cx0) >> 4;
                unsigned rem_skip = (rskip >> (bx_i + 1)) & 0xFu;
                int run_end = rem_skip ? (bx_i + 1 + sgl_ctz32(rem_skip)) : 4;
                int max_end = d->subhi_cx0 + (run_end << 4) - 1;
                if (max_end < sxR) rem = (size_t)(max_end - x + 1);
            }
            const int full_span = (rem >= SGL_VLMAX_E32M8);
            const size_t span_w = full_span ? SGL_VLMAX_E32M8 : rem;
            const float fx0 = (float)x + 0.5f;
            const float fx1 = (float)(x + (int)span_w - 1) + 0.5f;
            const float ax = d->ax, bx = d->bx, cx = d->cx;
            const float Ax0 = d->Ax0, Ax1 = d->Ax1, Ax2 = d->Ax2;
            const float e0_a = by0 + Ax0 * (fx0 - bx), e0_b = by0 + Ax0 * (fx1 - bx);
            const float e1_a = by1 + Ax1 * (fx0 - cx), e1_b = by1 + Ax1 * (fx1 - cx);
            const float e2_a = by2 + Ax2 * (fx0 - ax), e2_b = by2 + Ax2 * (fx1 - ax);
            if ((e0_a < 0.f && e0_b < 0.f) ||
                (e1_a < 0.f && e1_b < 0.f) ||
                (e2_a < 0.f && e2_b < 0.f)) {
                x += (int)span_w; continue;
            }
            const int all_in = (e0_a >= 0.f && e0_b >= 0.f &&
                                e1_a >= 0.f && e1_b >= 0.f &&
                                e2_a >= 0.f && e2_b >= 0.f);
            const int rx = x - tb_cx0;

            if (__builtin_expect(full_span, 1)) {
#define DVL __riscv_vsetvlmax_e32m8()
#define S8VL __riscv_vsetvlmax_e8m2()
                if (all_in) {
                    if (uniform_delta) {
                        vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                        s = __riscv_vadd_vx_u8m2(s, (uint8_t)uniform_delta, S8VL);
                        __riscv_vse8_v_u8m2(&srow[rx], s, S8VL);
                        wrote_stencil = 1;
                        x += (int)SGL_VLMAX_E32M8; continue;
                    }
                    const float dz_dx = d->dz_dx;
                    const float z_x0 = z_ay + dz_dx * (fx0 - ax);
                    vfloat32m8_t z = (dz_dx == 0.f)
                        ? __riscv_vfmv_v_f_f32m8(z_x0, DVL)
                        : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(DVL), dz_dx, DVL), z_x0, DVL);
                    vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], DVL);
                    vbool4_t wr = (depth_func == SGL_DEPTH_LESS)
                        ? __riscv_vmflt_vv_f32m8_b4(z, zb, DVL)
                        : __riscv_vmfle_vv_f32m8_b4(z, zb, DVL);
                    size_t pass_cnt = __riscv_vcpop_m_b4(wr, DVL);
                    if (pass_cnt == 0) {
                        if (delta_zf) {
                            vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                            __riscv_vse8_v_u8m2(&srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zf, S8VL), S8VL);
                            wrote_stencil = 1;
                        }
                    } else if (pass_cnt == SGL_VLMAX_E32M8) {
                        if (delta_zp) {
                            vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                            __riscv_vse8_v_u8m2(&srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zp, S8VL), S8VL);
                            wrote_stencil = 1;
                        }
                    } else {
                        vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                        if (delta_zf) {
                            vbool4_t zfail = __riscv_vmnot_m_b4(wr, S8VL);
                            s = __riscv_vadd_vx_u8m2_mu(zfail, s, s, (uint8_t)delta_zf, S8VL);
                            wrote_stencil = 1;
                        }
                        if (delta_zp) {
                            s = __riscv_vadd_vx_u8m2_mu(wr, s, s, (uint8_t)delta_zp, S8VL);
                            wrote_stencil = 1;
                        }
                        __riscv_vse8_v_u8m2(&srow[rx], s, S8VL);
                    }
                    x += (int)SGL_VLMAX_E32M8;
                    continue;
                }
                vfloat32m8_t px = __riscv_vfadd_vf_f32m8(sgl_load_lane_f32_m8(DVL), fx0, DVL);
                vfloat32m8_t e0 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, bx, DVL), Ax0, DVL), by0, DVL);
                vbool4_t cov = __riscv_vmfge_vf_f32m8_b4(e0, 0.f, DVL);
                vfloat32m8_t e1 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, cx, DVL), Ax1, DVL), by1, DVL);
                cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e1, 0.f, DVL), DVL);
                vfloat32m8_t e2 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, ax, DVL), Ax2, DVL), by2, DVL);
                cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e2, 0.f, DVL), DVL);
                if (!__riscv_vcpop_m_b4(cov, DVL)) { x += (int)SGL_VLMAX_E32M8; continue; }
                if (uniform_delta) {
                    vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                    s = __riscv_vadd_vx_u8m2(s, (uint8_t)uniform_delta, S8VL);
                    __riscv_vse8_v_u8m2_m(cov, &srow[rx], s, S8VL);
                    wrote_stencil = 1;
                    x += (int)SGL_VLMAX_E32M8; continue;
                }
                const float dz_dx = d->dz_dx;
                const float z_x0 = z_ay + dz_dx * (fx0 - ax);
                vfloat32m8_t z = (dz_dx == 0.f)
                    ? __riscv_vfmv_v_f_f32m8(z_x0, DVL)
                    : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(DVL), dz_dx, DVL), z_x0, DVL);
                vfloat32m8_t zb = __riscv_vle32_v_f32m8(&zrow[rx], DVL);
                vbool4_t dp = (depth_func == SGL_DEPTH_LESS)
                    ? __riscv_vmflt_vv_f32m8_b4(z, zb, DVL)
                    : __riscv_vmfle_vv_f32m8_b4(z, zb, DVL);
                vbool4_t wr = __riscv_vmand_mm_b4(cov, dp, DVL);
                vbool4_t zfail = __riscv_vmandn_mm_b4(cov, wr, DVL);
                int do_zf = delta_zf && __riscv_vcpop_m_b4(zfail, DVL);
                int do_zp = delta_zp && __riscv_vcpop_m_b4(wr, DVL);
                if (do_zf || do_zp) {
                    vuint8m2_t s = __riscv_vle8_v_u8m2(&srow[rx], S8VL);
                    if (do_zf && !do_zp) {
                        __riscv_vse8_v_u8m2_m(zfail, &srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zf, S8VL), S8VL);
                    } else if (do_zp && !do_zf) {
                        __riscv_vse8_v_u8m2_m(wr, &srow[rx], __riscv_vadd_vx_u8m2(s, (uint8_t)delta_zp, S8VL), S8VL);
                    } else {
                        vbool4_t sm = __riscv_vmor_mm_b4(zfail, wr, S8VL);
                        s = __riscv_vadd_vx_u8m2_mu(zfail, s, s, (uint8_t)delta_zf, S8VL);
                        s = __riscv_vadd_vx_u8m2_mu(wr, s, s, (uint8_t)delta_zp, S8VL);
                        __riscv_vse8_v_u8m2_m(sm, &srow[rx], s, S8VL);
                    }
                    wrote_stencil = 1;
                }
#undef S8VL
#undef DVL
                x += (int)SGL_VLMAX_E32M8;
                continue;
            }

            sgl_ds_tail_ctx tc = { zrow, srow, x, rx, all_in, delta_pack, span_w, by0, by1, by2, z_ay };
            if (sgl_ds_m8_shadow_vol_tail(d, &tc, uniform_delta))
                wrote_stencil = 1;
            x += (int)span_w;
        }
    }
    return wrote_stencil;
}

static __attribute__((noinline)) void sgl_ds_m8_stencil_update_vl(
    uint8_t *dst, vbool4_t cov, vbool4_t wr, int cov_all,
    const sgl_stencil_face *sf, int *wrote_stencil, size_t vl)
{
    if (cov_all) {
        if (sf->zpass != SGL_STENCIL_KEEP) {
            size_t vl8 = __riscv_vsetvl_e8m2(vl);
            vuint8m2_t s = __riscv_vle8_v_u8m2(dst, vl8);
            s = rvv_stencil_op_all_m2(sf->zpass, s, sf, vl8);
            __riscv_vse8_v_u8m2(dst, s, vl8);
            *wrote_stencil = 1;
        }
    } else if (sf->zpass == SGL_STENCIL_KEEP) {
        vbool4_t zfail = __riscv_vmandn_mm_b4(cov, wr, vl);
        if (__riscv_vcpop_m_b4(zfail, vl)) {
            size_t vl8 = __riscv_vsetvl_e8m2(vl);
            vuint8m2_t s = __riscv_vle8_v_u8m2(dst, vl8);
            s = rvv_stencil_op_f4(zfail, sf->zfail, s, sf, vl8);
            __riscv_vse8_v_u8m2_m(zfail, dst, s, vl8);
            *wrote_stencil = 1;
        }
    } else if (sf->zfail == SGL_STENCIL_KEEP) {
        if (__riscv_vcpop_m_b4(wr, vl)) {
            size_t vl8 = __riscv_vsetvl_e8m2(vl);
            vuint8m2_t s = __riscv_vle8_v_u8m2(dst, vl8);
            s = rvv_stencil_op_f4(wr, sf->zpass, s, sf, vl8);
            __riscv_vse8_v_u8m2_m(wr, dst, s, vl8);
            *wrote_stencil = 1;
        }
    } else {
        vbool4_t zfail = __riscv_vmandn_mm_b4(cov, wr, vl);
        int any_zf = __riscv_vcpop_m_b4(zfail, vl) != 0;
        int any_zp = __riscv_vcpop_m_b4(wr, vl) != 0;
        if (any_zf || any_zp) {
            vbool4_t store_mask = __riscv_vmor_mm_b4(zfail, wr, vl);
            size_t vl8 = __riscv_vsetvl_e8m2(vl);
            vuint8m2_t s = __riscv_vle8_v_u8m2(dst, vl8);
            if (any_zf) s = rvv_stencil_op_f4(zfail, sf->zfail, s, sf, vl8);
            if (any_zp) s = rvv_stencil_op_f4(wr, sf->zpass, s, sf, vl8);
            __riscv_vse8_v_u8m2_m(store_mask, dst, s, vl8);
            *wrote_stencil = 1;
        }
    }
}

static __attribute__((noinline)) void sgl_ds_m8_stencil_zfail_vl(
    uint8_t *dst, vbool4_t cov, int cov_all, const sgl_stencil_face *sf, size_t vl)
{
    size_t vl8 = __riscv_vsetvl_e8m2(vl);
    vuint8m2_t s = __riscv_vle8_v_u8m2(dst, vl8);
    if (cov_all) {
        s = rvv_stencil_op_all_m2(sf->zfail, s, sf, vl8);
        __riscv_vse8_v_u8m2(dst, s, vl8);
    } else {
        s = rvv_stencil_op_f4(cov, sf->zfail, s, sf, vl8);
        __riscv_vse8_v_u8m2_m(cov, dst, s, vl8);
    }
}

static __attribute__((noinline)) vbool4_t sgl_ds_m8_stencil_compare_vl(
    uint8_t *dst, vbool4_t cov, int cov_all, int sfail_write,
    const sgl_stencil_face *sf, int *wrote_stencil, size_t vl)
{
    size_t vl8 = __riscv_vsetvl_e8m2(vl);
    vuint8m2_t sv = __riscv_vle8_v_u8m2(dst, vl8);
    uint8_t reff = (uint8_t)(sf->ref & sf->read_mask);
    uint8_t rmask = (uint8_t)sf->read_mask;
    vuint8m2_t masked = rmask == 0xFFu ? sv : __riscv_vand_vx_u8m2(sv, rmask, vl8);
    vbool4_t sp;
    switch (sf->func) {
    case SGL_DEPTH_NEVER:    sp = __riscv_vmclr_m_b4(vl8); break;
    case SGL_DEPTH_LESS:     sp = __riscv_vmsgtu_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_EQUAL:    sp = __riscv_vmseq_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_LEQUAL:   sp = __riscv_vmsgeu_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_GREATER:  sp = __riscv_vmsltu_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_NOTEQUAL: sp = __riscv_vmsne_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_GEQUAL:   sp = __riscv_vmsleu_vx_u8m2_b4(masked, reff, vl8); break;
    case SGL_DEPTH_ALWAYS:
    default:                 sp = cov; break;
    }
    if (sfail_write) {
        vbool4_t sfail = __riscv_vmandn_mm_b4(cov, sp, vl8);
        if (__riscv_vcpop_m_b4(sfail, vl8)) {
            sv = rvv_stencil_op_f4(sfail, sf->sfail, sv, sf, vl8);
            __riscv_vse8_v_u8m2_m(sfail, dst, sv, vl8);
            *wrote_stencil = 1;
        }
    }
    return cov_all ? sp : __riscv_vmand_mm_b4(cov, sp, vl8);
}

static inline vbool4_t sgl_ds_m8_depth_cmp(int depth_func, vfloat32m8_t z, vfloat32m8_t zb, size_t vl)
{
    switch (depth_func) {
    case SGL_DEPTH_LESS:     return __riscv_vmflt_vv_f32m8_b4(z, zb, vl);
    case SGL_DEPTH_LEQUAL:   return __riscv_vmfle_vv_f32m8_b4(z, zb, vl);
    case SGL_DEPTH_NEVER:    return __riscv_vmclr_m_b4(vl);
    case SGL_DEPTH_EQUAL: {
        vfloat32m8_t d = __riscv_vfabs_v_f32m8(__riscv_vfsub_vv_f32m8(z, zb, vl), vl);
        return __riscv_vmfle_vf_f32m8_b4(d, SGL_DEPTH_EPS, vl);
    }
    case SGL_DEPTH_GREATER:  return __riscv_vmfgt_vv_f32m8_b4(z, zb, vl);
    case SGL_DEPTH_NOTEQUAL: {
        vfloat32m8_t d = __riscv_vfabs_v_f32m8(__riscv_vfsub_vv_f32m8(z, zb, vl), vl);
        return __riscv_vmfgt_vf_f32m8_b4(d, SGL_DEPTH_EPS, vl);
    }
    case SGL_DEPTH_GEQUAL:   return __riscv_vmfge_vv_f32m8_b4(z, zb, vl);
    default:                 return __riscv_vmflt_vv_f32m8_b4(z, zb, vl);
    }
}

/* Cold general fallback for mask=0 (stencil compare, depth bounds, rare depth
 * funcs, non-wrap stencil ops, partial write masks, or combined depth+stencil). */
static __attribute__((noinline)) void sgl_ds_m8_general(
    const sgl_ds_m8_state *d, sgl_framebuffer *fb, const sgl_drawstate *st,
    int *wrote_stencil_out, int *wrote_depth_out)
{
    int wrote_stencil = 0;
    int wrote_depth = 0;
    const int minx = d->minx, maxx = d->maxx, miny = d->miny, maxy = d->maxy;
    const int depth_test = d->depth_test, depth_func = d->depth_func, depth_write = d->depth_write;
    const int stencil_test = d->stencil_test, stencil_compare = d->stencil_compare;
    const int stencil_depth_write = d->stencil_depth_write;
    const int db_on = d->db_on, z_always_fail = d->z_always_fail;
    const sgl_stencil_face *stencil = d->stencil;
    const uint64_t *subhi_spass = d->subhi_spass;
    const uint16_t subhi_zskip = d->subhi_zskip;
    const int subhi_cx0 = d->subhi_cx0, subhi_cy0 = d->subhi_cy0;
    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    const int tb_cx0 = tb_on ? g_tilebuf.cx0 : 0;
    const int tb_cy0 = tb_on ? g_tilebuf.cy0 : 0;
    const float db_min = st->depth_bounds_min, db_max = st->depth_bounds_max;

    for (int y = miny; y <= maxy; ++y) {
        const unsigned rskip = subhi_zskip ? ((subhi_zskip >> (((y - subhi_cy0) >> 2) * 4)) & 0xFu) : 0u;
        const uint64_t sp_row = subhi_spass ? subhi_spass[y - subhi_cy0] : 0ULL;
        if (rskip == 0xFu || (subhi_spass && sp_row == 0ULL))
            continue;
        const float py = (float)y + 0.5f;
        const float by0 = d->Ay0 * (py - d->by);
        const float by1 = d->Ay1 * (py - d->cy);
        const float by2 = d->Ay2 * (py - d->ay);
        const float minx_f = (float)minx + 0.5f;
        const float row_e0 = by0 + d->Ax0 * (minx_f - d->bx);
        const float row_e1 = by1 + d->Ax1 * (minx_f - d->cx);
        const float row_e2 = by2 + d->Ax2 * (minx_f - d->ax);

        int sxL, sxR;
        if (!sgl_scanline_span(minx, maxx, d->Ax0, d->Ax1, d->Ax2,
                               d->invAx0, d->invAx1, d->invAx2,
                               row_e0, row_e1, row_e2, &sxL, &sxR))
            continue;
        if (subhi_spass) {
            int sw = sxR - sxL + 1;
            uint64_t sm = (sw == 64 ? ~0ULL : ((1ULL << sw) - 1ULL)) << (sxL - subhi_cx0);
            uint64_t act = sp_row & sm;
            if (!act) continue;
            sxL = subhi_cx0 + __builtin_ctzll(act);
            sxR = subhi_cx0 + (63 - __builtin_clzll(act));
        }
        if (rskip) {
            int bx0 = (sxL - subhi_cx0) >> 4, bx1 = (sxR - subhi_cx0) >> 4;
            unsigned span_blks = ((1u << (bx1 - bx0 + 1)) - 1u) << bx0;
            unsigned act_blks = span_blks & ~rskip;
            if (!act_blks) continue;
            int first_x = subhi_cx0 + (sgl_ctz32(act_blks) << 4);
            int last_x  = subhi_cx0 + ((32 - __builtin_clz(act_blks)) << 4) - 1;
            if (first_x > sxL) sxL = first_x;
            if (last_x  < sxR) sxR = last_x;
            if (sxL > sxR) continue;
        }

        const float z_ay = d->az + d->dz_dy * (py - d->ay);
        size_t row = tb_on ? ((size_t)(y - tb_cy0) << 6) : ((size_t)y * (size_t)fb->w);
        float   *zrow = tb_on ? (g_tilebuf.depth ? g_tilebuf.depth + row : NULL)
                              : (fb->depth ? fb->depth + row : NULL);
        uint8_t *srow = tb_on ? (g_tilebuf.stencil ? g_tilebuf.stencil + row : NULL)
                              : (fb->stencil ? fb->stencil + row : NULL);

        for (int x = sxL; x <= sxR; ) {
            if (rskip) {
                int bx_i = (x - subhi_cx0) >> 4;
                if (rskip & (1u << bx_i)) {
                    x = subhi_cx0 + ((bx_i + 1) << 4);
                    continue;
                }
            }
            size_t rem = (size_t)(sxR - x + 1);
            if (rskip) {
                int bx_i = (x - subhi_cx0) >> 4;
                unsigned rem_skip = (rskip >> (bx_i + 1)) & 0xFu;
                int run_end = rem_skip ? (bx_i + 1 + sgl_ctz32(rem_skip)) : 4;
                int max_end = subhi_cx0 + (run_end << 4) - 1;
                if (max_end < sxR) rem = (size_t)(max_end - x + 1);
            }
            size_t vl = __riscv_vsetvl_e32m8(rem);
            int sp_skip_test = 0;
            uint64_t sp_bits_lo = 0ULL;
            if (subhi_spass) {
                uint64_t sm = (vl == 64 ? ~0ULL : ((1ULL << vl) - 1ULL)) << (x - subhi_cx0);
                uint64_t sb = sp_row & sm;
                if (sb == 0ULL) { x += (int)vl; continue; }
                sp_skip_test = (sb == sm) ? 2 : 1;
                sp_bits_lo = sb >> (x - subhi_cx0);
            }
            const float fx0 = (float)x + 0.5f;
            const float fx1 = (float)(x + (int)vl - 1) + 0.5f;
            const float e0_a = by0 + d->Ax0 * (fx0 - d->bx), e0_b = by0 + d->Ax0 * (fx1 - d->bx);
            const float e1_a = by1 + d->Ax1 * (fx0 - d->cx), e1_b = by1 + d->Ax1 * (fx1 - d->cx);
            const float e2_a = by2 + d->Ax2 * (fx0 - d->ax), e2_b = by2 + d->Ax2 * (fx1 - d->ax);
            if ((e0_a < 0.f && e0_b < 0.f) ||
                (e1_a < 0.f && e1_b < 0.f) ||
                (e2_a < 0.f && e2_b < 0.f)) {
                x += (int)vl; continue;
            }
            const int all_in = (e0_a >= 0.f && e0_b >= 0.f &&
                                e1_a >= 0.f && e1_b >= 0.f &&
                                e2_a >= 0.f && e2_b >= 0.f);
            const int rx = x - tb_cx0;

            vbool4_t cov;
            if (all_in) {
                cov = __riscv_vmset_m_b4(vl);
            } else {
                vfloat32m8_t lane_c = sgl_load_lane_f32_m8(vl);
                vfloat32m8_t px = __riscv_vfadd_vf_f32m8(lane_c, fx0, vl);
                vfloat32m8_t e0 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, d->bx, vl), d->Ax0, vl), by0, vl);
                cov = __riscv_vmfge_vf_f32m8_b4(e0, 0.f, vl);
                vfloat32m8_t e1 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, d->cx, vl), d->Ax1, vl), by1, vl);
                cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e1, 0.f, vl), vl);
                vfloat32m8_t e2 = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vfsub_vf_f32m8(px, d->ax, vl), d->Ax2, vl), by2, vl);
                cov = __riscv_vmand_mm_b4(cov, __riscv_vmfge_vf_f32m8_b4(e2, 0.f, vl), vl);
                if (!__riscv_vcpop_m_b4(cov, vl)) { x += (int)vl; continue; }
            }

            int cov_all = all_in;
            if (stencil_compare && sp_skip_test != 2) {
                if (sp_skip_test == 1) {
                    vbool4_t sp = __riscv_vlm_v_b4((const uint8_t *)&sp_bits_lo, vl);
                    cov = cov_all ? sp : __riscv_vmand_mm_b4(cov, sp, vl);
                } else {
                    if (db_on) {
                        vfloat32m8_t zb0 = __riscv_vle32_v_f32m8(&zrow[rx], vl);
                        vbool4_t db_ok = __riscv_vmand_mm_b4(
                            __riscv_vmfge_vf_f32m8_b4(zb0, db_min, vl),
                            __riscv_vmfle_vf_f32m8_b4(zb0, db_max, vl), vl);
                        cov = cov_all ? db_ok : __riscv_vmand_mm_b4(cov, db_ok, vl);
                        cov_all = 0;
                        if (!__riscv_vcpop_m_b4(cov, vl)) { x += (int)vl; continue; }
                    }
                    cov = sgl_ds_m8_stencil_compare_vl(&srow[rx], cov, cov_all,
                                                       d->stencil_sfail_write, stencil,
                                                       &wrote_stencil, vl);
                }
                cov_all = 0;
                if (!__riscv_vcpop_m_b4(cov, vl)) { x += (int)vl; continue; }
            }

            const int need_zb = (db_on && (!stencil_compare || sp_skip_test != 0)) ||
                                (depth_test && !z_always_fail && depth_func != SGL_DEPTH_ALWAYS);
            vfloat32m8_t zb = need_zb ? __riscv_vle32_v_f32m8(&zrow[rx], vl)
                                      : __riscv_vfmv_v_f_f32m8(0.f, vl);
            if (db_on && (!stencil_compare || sp_skip_test != 0)) {
                vbool4_t db_ok = __riscv_vmand_mm_b4(
                    __riscv_vmfge_vf_f32m8_b4(zb, db_min, vl),
                    __riscv_vmfle_vf_f32m8_b4(zb, db_max, vl), vl);
                cov = cov_all ? db_ok : __riscv_vmand_mm_b4(cov, db_ok, vl);
                cov_all = 0;
                if (!__riscv_vcpop_m_b4(cov, vl)) { x += (int)vl; continue; }
            }

            if (z_always_fail) {
                if (stencil_test && stencil_depth_write && stencil->zfail != SGL_STENCIL_KEEP) {
                    sgl_ds_m8_stencil_zfail_vl(&srow[rx], cov, cov_all, stencil, vl);
                    wrote_stencil = 1;
                }
                x += (int)vl; continue;
            }

            vfloat32m8_t z = __riscv_vfmv_v_f_f32m8(0.f, vl);
            if (depth_test && (depth_write || depth_func != SGL_DEPTH_ALWAYS)) {
                const float z_x0 = z_ay + d->dz_dx * (fx0 - d->ax);
                z = (d->dz_dx == 0.f)
                    ? __riscv_vfmv_v_f_f32m8(z_x0, vl)
                    : __riscv_vfadd_vf_f32m8(__riscv_vfmul_vf_f32m8(sgl_load_lane_f32_m8(vl), d->dz_dx, vl), z_x0, vl);
            }

            vbool4_t wr = cov;
            if (depth_test && depth_func != SGL_DEPTH_ALWAYS) {
                vbool4_t dp = sgl_ds_m8_depth_cmp(depth_func, z, zb, vl);
                wr = cov_all ? dp : __riscv_vmand_mm_b4(cov, dp, vl);
                cov_all = 0;
                if ((!stencil_test || !stencil_depth_write || stencil->zfail == SGL_STENCIL_KEEP) &&
                    !__riscv_vcpop_m_b4(wr, vl)) {
                    x += (int)vl; continue;
                }
            }

            if (depth_test && depth_write) {
                if (cov_all) __riscv_vse32_v_f32m8(&zrow[rx], z, vl);
                else         __riscv_vse32_v_f32m8_m(wr, &zrow[rx], z, vl);
                wrote_depth = 1;
            }
            if (stencil_test && stencil_depth_write)
                sgl_ds_m8_stencil_update_vl(&srow[rx], cov, wr, cov_all, stencil, &wrote_stencil, vl);

            x += (int)vl;
        }
    }
    *wrote_stencil_out = wrote_stencil;
    *wrote_depth_out = wrote_depth;
}

/* Dedicated LMUL=8 (e32m8 / e8m2 / b4) fast path for depth-only and stencil
 * shadow-volume passes (cmask == 0 && !has_discard). Dispatches to lean leaf
 * depth-only / shadow-volume loops (0 spills) or the cold general fallback. */
static __attribute__((noinline)) void raster_tri_depth_stencil_m8(
    sgl_framebuffer *fb, const sgl_pvert *A, const sgl_pvert *B, const sgl_pvert *C,
    const sgl_drawstate *st, const sgl_tri_setup *prepared)
{
    sgl_ds_m8_state d;
    if (!sgl_ds_m8_setup(&d, fb, A, B, C, st, prepared))
        return;

    int wrote_stencil = 0, wrote_depth = 0;
    const int fast_df = (d.depth_func == SGL_DEPTH_LESS ||
                         d.depth_func == SGL_DEPTH_LEQUAL ||
                         d.depth_func == SGL_DEPTH_ALWAYS);
    if (!d.stencil_test && !d.db_on && d.depth_test && d.depth_write && fast_df) {
        wrote_depth = sgl_ds_m8_depth_only(&d, fb);
    } else if (d.stencil_test && !d.stencil_compare && !d.depth_write && !d.db_on &&
               (!d.depth_test || fast_df) && d.stencil->write_mask == 0xFFu &&
               (d.stencil->zfail == SGL_STENCIL_KEEP ||
                d.stencil->zfail == SGL_STENCIL_INCR_WRAP ||
                d.stencil->zfail == SGL_STENCIL_DECR_WRAP) &&
               (d.stencil->zpass == SGL_STENCIL_KEEP ||
                d.stencil->zpass == SGL_STENCIL_INCR_WRAP ||
                d.stencil->zpass == SGL_STENCIL_DECR_WRAP)) {
        wrote_stencil = sgl_ds_m8_shadow_vol(&d, fb);
    } else {
        sgl_ds_m8_general(&d, fb, st, &wrote_stencil, &wrote_depth);
    }

    const int tb_on = g_tilebuf.active && g_tilebuf.fb == fb;
    if (wrote_stencil) { sgl_stile_mark_dirty_rect(fb, d.minx, d.miny, d.maxx, d.maxy); sgl_subhi_inval_stencil(fb); if (tb_on) g_tilebuf.stencil_dirty = 1u; }
    if (wrote_depth)   { sgl_ztile_mark_dirty_rect(fb, d.minx, d.miny, d.maxx, d.maxy); sgl_subhi_inval_depth(fb, d.minx, d.miny, d.maxx, d.maxy); if (tb_on) g_tilebuf.depth_dirty = 1u; }
}

static int raster_rows_fit(const sgl_framebuffer *fb,const sgl_pvert *a,
    const sgl_pvert *b,const sgl_pvert *c,const sgl_drawstate *st,
    const sgl_tri_setup *setup)
{
    int lo=setup?setup->minx:ifloor(fminf_(a->x,fminf_(b->x,c->x)));
    int hi=setup?setup->maxx:ifloor(fmaxf_(a->x,fmaxf_(b->x,c->x)));
    if(lo<0)lo=0;if(hi>=fb->w)hi=fb->w-1;
    if(st->scissor_on){if(lo<st->sx0)lo=st->sx0;if(hi>st->sx1)hi=st->sx1;}
    if(st->clip_x1>0){if(lo<st->clip_x0)lo=st->clip_x0;if(hi>=st->clip_x1)hi=st->clip_x1-1;}
    if(hi<lo)return 0;
    if(hi-lo<16)return 1;
    if(!sgl_fragment_thin_rows)return 0;
    /* A diagonal sliver can have a wide bounding box but only a few pixels on
     * every row. For a triangle, its maximum horizontal cross-section is
     * twice-area / height. Test by multiplication, without another reciprocal.
     * Leave one pixel of margin for rounding coverage to integer samples. */
    float height=fmaxf_(a->y,fmaxf_(b->y,c->y))-fminf_(a->y,fminf_(b->y,c->y));
    float area=(b->x-a->x)*(c->y-a->y)-(b->y-a->y)*(c->x-a->x);
    if(area<0.f)area=-area;
    return height>0.f&&area>0.f&&area<=15.f*height;
}
#endif

static void raster_tri_dispatch(sgl_framebuffer *fb,const sgl_pvert *a,
    const sgl_pvert *b,const sgl_pvert *c,int nvary,const sgl_drawstate *st,
    sgl_frag_fn frag,sgl_frag_simt_fn simt,void *ctx,const sgl_tri_setup *setup)
{
#if SGL_RVV
    /* Vector stencil updates currently occur before shading. Use the scalar
     * path when a shader can discard fragments that would update stencil. */
    if (frag && st->has_discard && st->stencil_test && fb->stencil) {
        const sgl_stencil_face *face = st->stencil_frontface ? &st->stencil_front : &st->stencil_back;
        if (face->write_mask && (face->sfail != SGL_STENCIL_KEEP ||
            face->zfail != SGL_STENCIL_KEEP || face->zpass != SGL_STENCIL_KEEP)) {
            flush_row_group();
            raster_tri_direct(fb, a, b, c, nvary, st, frag, NULL, ctx, setup);
            return;
        }
    }
    if (st->color_mask == 0 && !st->has_discard && simt &&
        sgl_depth_plane_stable && sgl_depth_plane_linear && sgl_raster_edges_stable && !sgl_diag_enabled) {
        int use_m8 = sgl_tile_use_m8;
        if (__builtin_expect(use_m8 < 0, 0)) {
            extern int sgl_mt_tile_ab __attribute__((weak));
            extern int sgl_mt_tile_ab_phase __attribute__((weak));
            use_m8 = (&sgl_mt_tile_ab && sgl_mt_tile_ab == 9 && &sgl_mt_tile_ab_phase)
                ? !(sgl_mt_tile_ab_phase & 1) : sgl_depth_stencil_m8;
        }
        if (use_m8) {
            flush_row_group();
            raster_tri_depth_stencil_m8(fb, a, b, c, st, setup);
            return;
        }
    }
    if(sgl_fragment_rows&&st->batch_rows_safe==3&&!sgl_diag_enabled&&nvary==32&&simt&&
       (st->color_mask||st->has_discard)) {
        raster_tri_sample_groups(fb,a,b,c,nvary,st,frag,simt,ctx,setup);
        return;
    }
    if(sgl_fragment_rows&&st->batch_rows_safe&&st->batch_rows_safe!=3&&!sgl_diag_enabled&&nvary>=8&&simt&&
       (st->batch_rows_safe!=2||(sgl_lod_deriv_enabled&&!st->skip_derivatives))&&
       (st->color_mask||st->has_discard)&&
       (sgl_fragment_all_rows||raster_rows_fit(fb,a,b,c,st,setup))) {
        raster_tri_rows(fb,a,b,c,nvary,st,frag,simt,ctx,setup);
        return;
    }
#endif
    /* A non-pooled triangle may read/write pixels pending from a preceding
     * primitive of this draw. Commit them before any of its tests. */
#if SGL_RVV
    flush_row_group();
    if(sgl_fragment_stage_rows&&!sgl_diag_enabled&&nvary>=8&&nvary<=SGL_MAX_VARY&&simt&&
       (st->color_mask||st->has_discard)) {
        raster_tri_staged(fb,a,b,c,nvary,st,frag,simt,ctx,setup);
        return;
    }
#endif
    raster_tri_direct(fb,a,b,c,nvary,st,frag,simt,ctx,setup);
}

void sgl_raster_tri_prog(sgl_framebuffer *fb,const sgl_pvert *a,const sgl_pvert *b,
    const sgl_pvert *c,int nvary,const sgl_drawstate *st,sgl_frag_fn frag,
    sgl_frag_simt_fn frag_simt,void *ctx)
{
    SG_NSZ_SCOPE(tri_raster);
    raster_tri_dispatch(fb,a,b,c,nvary,st,frag,frag_simt,ctx,0);
}
void sgl_raster_tri_prepared(sgl_framebuffer *fb,const sgl_tri_setup *s,
    int nvary,const sgl_drawstate *st,sgl_frag_fn frag,sgl_frag_simt_fn frag_simt,void *ctx)
{
    SG_NSZ_SCOPE(tri_raster);
    raster_tri_dispatch(fb,&s->a,&s->b,&s->c,nvary,st,frag,frag_simt,ctx,s);
}
