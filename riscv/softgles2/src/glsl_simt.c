/*
 * softgles2 â€” GLSL ES 1.00 SIMT-on-RVV executor (A3). Extracted from glsl.c.
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#endif

#include "glsl.h"
#include "sg_core.h"
#include "sg_math.h"

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define GLSL_SIMT_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define SIMT_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#  else
#    define SIMT_VLMAX_E32M2 (__riscv_vsetvlmax_e32m2())
#  endif
#else
#  define GLSL_SIMT_RVV 0
#endif
#define SIMT_MAXLANE GLSL_SIMT_MAXLANE

/* gl_FragCoord lane map â€” defined here so GLSLCORE-only tests (iakern) link. */
alignas(SG_RVV_ALIGN) SG_FRAG_TLS float sgl_simt_frag_x[SGL_SIMT_LANES];
alignas(SG_RVV_ALIGN) SG_FRAG_TLS float sgl_simt_frag_y[SGL_SIMT_LANES];
SG_FRAG_TLS float sgl_scalar_frag_x = 0.5f, sgl_scalar_frag_y = 0.5f;
SG_FRAG_TLS float sgl_scalar_point_x = 0.5f, sgl_scalar_point_y = 0.5f;

/* Per-batch analytic screen-space UV derivatives (see sg_frag.h). Indexed by
 * varying float number; only entries the bound kernel samples are consumed. */
alignas(SG_RVV_ALIGN) SG_FRAG_TLS float sgl_simt_vary_ddx[SGL_MAX_VARY];
alignas(SG_RVV_ALIGN) SG_FRAG_TLS float sgl_simt_vary_ddy[SGL_MAX_VARY];
SG_FRAG_TLS int sgl_simt_deriv_valid = 0;
SG_FRAG_TLS int sgl_simt_alpha_needed = 1;
SG_FRAG_TLS int sgl_simt_want_u8_rgb = 0;
SG_FRAG_TLS int sgl_simt_discard_only;
SG_FRAG_TLS const sgl_sample_group *sgl_simt_sample_groups;
SG_FRAG_TLS int sgl_simt_sample_group_count;
/* Keep kernel switches in GLSLCORE so standalone shader tests also link. */
int sgl_fragment_fetch_groups = 0; /* 1: 2D and cube; 2: 2D only */
int sgl_fragment_fetch_lanes = 64; /* 32 selects LMUL=1 fetches only */
int sgl_fragment_fetch_weights = 0; /* preserve individual trilinear weights */
int sgl_fragment_cube_active = 0; /* compact face lanes after original LOD planning */
int sgl_fragment_direct_inputs = 0; /* bit 0: cube rows, bit 1: projected rows */
int sgl_fragment_sampler_reuse = 1; /* bit 0: direct independent samples; bit 1: prepared group setup */
int sgl_fragment_late_vectors = 2; /* 0: reference; 1: late vectors; 2: both (hot); 3: diagnostics removed; 4: earlier N.H */
/* Default ON so real hardware / image-quality builds get correct mip-LOD +
 * anisotropy out of the box. sys_dos.cpp's bm_mip cvar drives it (and
 * sgl_mip_enabled) together; setting bm_mip 0 for TCG perf runs also clears
 * this, restoring the exact mip-OFF fast path. */
int   sgl_lod_deriv_enabled = 1;

void sgl_simt_set_fragcoord_run(int x0, int y, int vl)
{
    float fy = (float)y + 0.5f;
    if (vl > SGL_SIMT_LANES) vl = SGL_SIMT_LANES;
#if GLSL_SIMT_RVV
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    const float fx0 = (float)x0 + 0.5f;
    if (vl == (int)vlmax) {
        vfloat32m2_t vid = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vid_v_u32m2(vlmax), vlmax);
        __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vfadd_vf_f32m2(vid, fx0, vlmax), vlmax);
        __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vfmv_v_f_f32m2(fy, vlmax), vlmax);
        return;
    }
    if (vl > 0) {
        size_t l = __riscv_vsetvl_e32m2((size_t)vl);
        vfloat32m2_t vid = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vid_v_u32m2(l), l);
        __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vfadd_vf_f32m2(vid, fx0, l), l);
        __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vfmv_v_f_f32m2(fy, l), l);
    }
#else
    for (int i = 0; i < vl; ++i) {
        sgl_simt_frag_x[i] = (float)(x0 + i) + 0.5f;
        sgl_simt_frag_y[i] = fy;
    }
#endif
}

void sgl_simt_set_fragcoord_packed(int x0, const uint32_t *xs, int y, int vl)
{
    float fy = (float)y + 0.5f;
    if (vl > SGL_SIMT_LANES) vl = SGL_SIMT_LANES;
#if GLSL_SIMT_RVV
    const size_t vlmax = __riscv_vsetvlmax_e32m2();
    if (vl == (int)vlmax) {
        vint32m2_t vx = __riscv_vadd_vx_i32m2(__riscv_vreinterpret_v_u32m2_i32m2(__riscv_vle32_v_u32m2(xs, vlmax)), x0, vlmax);
        __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vfadd_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(vx, vlmax), 0.5f, vlmax), vlmax);
        __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vfmv_v_f_f32m2(fy, vlmax), vlmax);
        return;
    }
    if (vl > 0) {
        size_t l = __riscv_vsetvl_e32m2((size_t)vl);
        vint32m2_t vx = __riscv_vadd_vx_i32m2(__riscv_vreinterpret_v_u32m2_i32m2(__riscv_vle32_v_u32m2(xs, l)), x0, l);
        __riscv_vse32_v_f32m2(sgl_simt_frag_x, __riscv_vfadd_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(vx, l), 0.5f, l), l);
        __riscv_vse32_v_f32m2(sgl_simt_frag_y, __riscv_vfmv_v_f_f32m2(fy, l), l);
    }
#else
    for (int i = 0; i < vl; ++i) {
        sgl_simt_frag_x[i] = (float)(x0 + (int)xs[i]) + 0.5f;
        sgl_simt_frag_y[i] = fy;
    }
#endif
}

void sgl_scalar_set_fragcoord(int x, int y)
{
    sgl_scalar_frag_x = (float)x + 0.5f;
    sgl_scalar_frag_y = (float)y + 0.5f;
}

/* SoA register file row. For vec1..4 each c[k] is a contiguous SIMT_MAXLANE-float
 * lane row (component k). A mat4 is a per-lane-IDENTICAL uniform, so instead of
 * spreading 16 components across lanes we pack its 16 col-major scalars linearly
 * into mat[0..15], independent of lane count, and flag is_mat â€” the
 * mat*vec kernel then broadcasts those scalars with vfmacc.vf, no SoA storage and
 * no struct growth. */
typedef sg_simt_reg_soa simt_reg;
volatile unsigned long sgl_prof_vs_kernel_batches = 0, sgl_prof_vs_kernel_verts = 0;
/* Weak gate keeps GLSLCORE-only validation payloads independent of sg_prof.c.
 * Atomic counters are aggregated/reset after the frame's workers have joined. */
extern int sgl_prof_enabled __attribute__((weak));
unsigned long sgl_prof_batch_vl[4][SGL_SIMT_LANES + 1];
static inline void glsl_profile_batch(int stage, int vl)
{
    if (&sgl_prof_enabled && sgl_prof_enabled && vl > 0 && vl <= SGL_SIMT_LANES) {
        __atomic_fetch_add(&sgl_prof_batch_vl[stage][vl], 1, __ATOMIC_RELAXED);
        if (stage == 0) {
            __atomic_fetch_add(&sgl_prof_vs_kernel_batches, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&sgl_prof_vs_kernel_verts, (unsigned long)vl, __ATOMIC_RELAXED);
        }
    }
}

/* texture2d sample counters: referenced by sg_diag.c on every build, so defined
 * unconditionally (the scalar sampler path increments _scalar on host too). */
volatile unsigned long sgl_dbg_tex2d_rvv = 0;
volatile unsigned long sgl_dbg_tex2d_scalar = 0;

/* Renderer feature toggles the engine writes through extern "C" on every
 * build (BM_SyncRendererCvars in sys_dos.cpp), so they are defined
 * unconditionally like sgl_dither_enabled / sgl_lod_deriv_enabled. Only the
 * RVV sampler paths below read them; a scalar build still has to link.
 */
int sgl_mip_trilinear_enabled = 1;   /* true trilinear between levels; bm_mip gates the whole mip path */
int sgl_mip_enabled = 1;   /* mip-LOD on by default (correct minification + aniso); bm_mip 0 restores the TCG fast path */
int sgl_bilinear_swar = 1;   /* packed (R,B)/(G,A) SWAR bilinear (+-1 LSB); 0 = exact float */
int sgl_heathaze_deform = 1;   /* Normal-map refraction; 0 is an undistorted diagnostic.
                                * Fragment coordinates are private to each render thread.
                                * Driven by bm_heathazeDeform (sys_dos.cpp). */

#if GLSL_SIMT_RVV
/* Keep the VM's cubemap body behind a row interface, without an intermediate
 * XYZ copy. Specialized kernels inline the same unrolled face dispatch: a
 * shared call and a compact per-face loop both regressed their QEMU timings. */
#define SGL_SAMPLE_CUBE_ONLY
#include "sg_sample_rvv.inc"
void sgl_sample_cube_rows(const sgl_tex *cube,const float *xyz,size_t vl,
                          float inv255,float *rgba)
{
    const size_t vlmax = SIMT_VLMAX_E32M2;
    vfloat32m2_t r,g,b,a;
    if (vl == vlmax) {
        sgl_cube_faces_m2(cube,__riscv_vle32_v_f32m2(xyz,vlmax),
            __riscv_vle32_v_f32m2(xyz+SGL_SIMT_LANES,vlmax),
            __riscv_vle32_v_f32m2(xyz+2*SGL_SIMT_LANES,vlmax),vlmax,inv255,&r,&g,&b,&a);
        __riscv_vse32_v_f32m2(rgba,r,vlmax);
        __riscv_vse32_v_f32m2(rgba+SGL_SIMT_LANES,g,vlmax);
        __riscv_vse32_v_f32m2(rgba+2*SGL_SIMT_LANES,b,vlmax);
        __riscv_vse32_v_f32m2(rgba+3*SGL_SIMT_LANES,a,vlmax);
        return;
    }
    sgl_cube_faces_m2(cube,__riscv_vle32_v_f32m2(xyz,vl),
        __riscv_vle32_v_f32m2(xyz+SGL_SIMT_LANES,vl),
        __riscv_vle32_v_f32m2(xyz+2*SGL_SIMT_LANES,vl),vl,inv255,&r,&g,&b,&a);
    __riscv_vse32_v_f32m2(rgba,r,vl);
    __riscv_vse32_v_f32m2(rgba+SGL_SIMT_LANES,g,vl);
    __riscv_vse32_v_f32m2(rgba+2*SGL_SIMT_LANES,b,vl);
    __riscv_vse32_v_f32m2(rgba+3*SGL_SIMT_LANES,a,vl);
}
int glsl_rvv_texture2d_enabled = 1;   /* RVV gather sampler: bit-exact vs scalar, ~40% faster */
int glsl_rvv_texturecube_enabled = 1; /* RVV cubemap: face-select + sample2d; toggle for oracle */
#ifdef SGL_GATHER_RUNTIME_TOGGLE
int sgl_rvv_coherent_gather_enabled = 1;  /* coherent-row vle32 fast path (Lever 2); bit-identical.
                                           * Runtime A/B only for overlay_validate; the shipping build
                                           * folds it to a compile-time 1 (RVV audit item 4). */
#endif
int sgl_rvv_mag_downgrade_enabled = 0;
int sgl_vary_liveness_enabled = 1;   /* skip interpolating varyings the bound kernel never reads */    /* nearest for magnified bilinear (Lever 5); visual, not bit-exact -> opt-in */

typedef struct {
    const float *in_vary;
    const float *in_attr;
    const int   *in_attr_map;
    const sgl_tex *const *samplers;
    float *out_frag;
    float *out_clip;
    float *out_vary;
    float *out_discard;   /* if non-NULL, IR_DISCARD writes a per-lane kill mask here (1=discard) */
} simt_ctx;

static inline void simt_copy_row(float *dst, const float *src, size_t VL)
{
    __riscv_vse32_v_f32m2(dst, __riscv_vle32_v_f32m2(src, VL), VL);
}

static void __attribute__((noinline))
simt_builtin_scalar_fallback(const ir_inst *o, int vl, simt_reg *reg,
                             unsigned char *rn,
                             const sgl_tex *const *samplers)
{
    SG_NSZ_SCOPE(ir_scalar_fb);
    for (int L = 0; L < vl; L++) {
        gval ar[8];
        for (int ai = 0; ai < o->nargs; ai++) {
            int s = o->args[ai];
            int n = rn[s];
            ar[ai].n = n;
            for (int i = 0; i < n; i++) ar[ai].v[i] = reg[s].c[i][L];
        }
        gval r = ir_do_builtin(o->i0, ar, o->nargs, samplers);
        rn[o->dst] = r.n;
        for (int i = 0; i < r.n; i++) reg[o->dst].c[i][L] = r.v[i];
    }
}

/* Lane-parallel (f32m2) replica of sgl_rvv_sincos_f_m1 (sg_math.h): same minimax
 * constants, same op order, so the SIMT sin/cos/tan lanes agree with the scalar
 * g_sincos() path to fma-contraction. */
static inline void simt_sincos_m2(vfloat32m2_t a, size_t VL,
                                  vfloat32m2_t *sin_out, vfloat32m2_t *cos_out)
{
    vint32m2_t   ki = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(a, SGL_RVV_TWO_OVER_PI, VL), VL);
    vfloat32m2_t kf = __riscv_vfcvt_f_x_v_f32m2(ki, VL);
    vfloat32m2_t r  = __riscv_vfnmsac_vf_f32m2(a, SGL_RVV_PI_2, kf, VL);
    vfloat32m2_t r2 = __riscv_vfmul_vv_f32m2(r, r, VL);

    vfloat32m2_t acc = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r2, SGL_RVV_C3, VL), SGL_RVV_C2, VL);
    acc = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(r2, acc, VL), SGL_RVV_C1, VL);
    vfloat32m2_t cosv = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(r2, acc, VL), 1.0f, VL);

    vfloat32m2_t sa = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(r2, SGL_RVV_S3, VL), SGL_RVV_S2, VL);
    sa = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(r2, sa, VL), SGL_RVV_S1, VL);
    vfloat32m2_t rr2 = __riscv_vfmul_vv_f32m2(r, r2, VL);
    vfloat32m2_t sinv = __riscv_vfmacc_vv_f32m2(r, rr2, sa, VL);

    vint32m2_t kq = __riscv_vand_vx_i32m2(ki, 3, VL);
    vint32m2_t b0 = __riscv_vand_vx_i32m2(kq, 1, VL);
    vint32m2_t b2 = __riscv_vand_vx_i32m2(kq, 2, VL);
    vbool16_t swap   = __riscv_vmsne_vx_i32m2_b16(b0, 0, VL);
    vbool16_t sinneg = __riscv_vmsne_vx_i32m2_b16(b2, 0, VL);
    vbool16_t cosneg = __riscv_vmsne_vx_i32m2_b16(
        __riscv_vxor_vv_i32m2(__riscv_vsll_vx_i32m2(b0, 1, VL), b2, VL), 0, VL);

    vfloat32m2_t s_sel = __riscv_vmerge_vvm_f32m2(sinv, cosv, swap, VL);
    vfloat32m2_t c_sel = __riscv_vmerge_vvm_f32m2(cosv, sinv, swap, VL);
    *sin_out = __riscv_vmerge_vvm_f32m2(s_sel, __riscv_vfneg_v_f32m2(s_sel, VL), sinneg, VL);
    *cos_out = __riscv_vmerge_vvm_f32m2(c_sel, __riscv_vfneg_v_f32m2(c_sel, VL), cosneg, VL);
}

/* Accurate lane-parallel log2 for the log2()/log() builtins: same artanh-series
 * identity as the scalar g_log2() (glsl.c), NOT the coarse sgl_rvv_log2_m2 that
 * backs pow(). log2(m) = (2/ln2)*artanh((m-1)/(m+1)) on mantissa m in [1,2). */
static inline vfloat32m2_t simt_log2_m2(vfloat32m2_t x, size_t VL)
{
    vuint32m2_t u = __riscv_vreinterpret_v_f32m2_u32m2(x);
    vint32m2_t ei = __riscv_vreinterpret_v_u32m2_i32m2(
                        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(u, 23, VL), 0xFFu, VL));
    vfloat32m2_t e = __riscv_vfcvt_f_x_v_f32m2(__riscv_vsub_vx_i32m2(ei, 127, VL), VL);
    vfloat32m2_t m = __riscv_vreinterpret_v_u32m2_f32m2(
                        __riscv_vor_vx_u32m2(__riscv_vand_vx_u32m2(u, 0x007FFFFFu, VL), 0x3F800000u, VL));
    vfloat32m2_t t = __riscv_vfdiv_vv_f32m2(__riscv_vfsub_vf_f32m2(m, 1.0f, VL),
                                            __riscv_vfadd_vf_f32m2(m, 1.0f, VL), VL);
    vfloat32m2_t t2 = __riscv_vfmul_vv_f32m2(t, t, VL);
    vfloat32m2_t s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(t2, 0.11111111f, VL), 0.14285715f, VL);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, VL), 0.2f, VL);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, VL), 0.33333334f, VL);
    s = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(s, t2, VL), 1.0f, VL);
    vfloat32m2_t ts = __riscv_vfmul_vv_f32m2(t, s, VL);
    return __riscv_vfadd_vv_f32m2(e, __riscv_vfmul_vf_f32m2(ts, 2.8853900817779268f, VL), VL);
}

/* Out-of-line 2D texture sample helper: keeps sgl_rvv_sample2d_m2 from being
 * inlined twice (BI_TEXTURE2D + BI_TEXTURE2DPROJ) inside simt_run_ir, cutting
 * register spills and unlocking a compile-time VLMAX fast path for QEMU AVX2 gvec. */
static __attribute__((noinline)) void simt_sample2d_full(
    const sgl_tex *t, const float *u_ptr, const float *v_ptr,
    float *out0, float *out1, float *out2, float *out3)
{
    const size_t VL = SIMT_VLMAX_E32M2;
    if (__builtin_expect(!t || !t->texels, 0)) {
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.f, VL);
        vfloat32m2_t one  = __riscv_vfmv_v_f_f32m2(1.f, VL);
        __riscv_vse32_v_f32m2(out0, zero, VL);
        __riscv_vse32_v_f32m2(out1, zero, VL);
        __riscv_vse32_v_f32m2(out2, zero, VL);
        __riscv_vse32_v_f32m2(out3, one,  VL);
        return;
    }
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_m2(t, __riscv_vle32_v_f32m2(u_ptr, VL), __riscv_vle32_v_f32m2(v_ptr, VL),
                        VL, 1.f / 255.f, t->min_filter, t->wrap, (const sgl_uv_deriv *)0,
                        &r, &g, &b, &a);
    __riscv_vse32_v_f32m2(out0, r, VL);
    __riscv_vse32_v_f32m2(out1, g, VL);
    __riscv_vse32_v_f32m2(out2, b, VL);
    __riscv_vse32_v_f32m2(out3, a, VL);
}

static __attribute__((noinline)) void simt_sample2d_tail(
    const sgl_tex *t, const float *u_ptr, const float *v_ptr, size_t VL,
    float *out0, float *out1, float *out2, float *out3)
{
    if (!t || !t->texels) {
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.f, VL);
        vfloat32m2_t one  = __riscv_vfmv_v_f_f32m2(1.f, VL);
        __riscv_vse32_v_f32m2(out0, zero, VL);
        __riscv_vse32_v_f32m2(out1, zero, VL);
        __riscv_vse32_v_f32m2(out2, zero, VL);
        __riscv_vse32_v_f32m2(out3, one,  VL);
        return;
    }
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_m2(t, __riscv_vle32_v_f32m2(u_ptr, VL), __riscv_vle32_v_f32m2(v_ptr, VL),
                        VL, 1.f / 255.f, t->min_filter, t->wrap, (const sgl_uv_deriv *)0,
                        &r, &g, &b, &a);
    __riscv_vse32_v_f32m2(out0, r, VL);
    __riscv_vse32_v_f32m2(out1, g, VL);
    __riscv_vse32_v_f32m2(out2, b, VL);
    __riscv_vse32_v_f32m2(out3, a, VL);
}

static __attribute__((noinline)) void simt_sample2d_proj_full(
    const sgl_tex *t, const float *u_ptr, const float *v_ptr, const float *q_ptr,
    float *out0, float *out1, float *out2, float *out3)
{
    const size_t VL = SIMT_VLMAX_E32M2;
    alignas(SG_RVV_ALIGN) float pu[SIMT_MAXLANE], pv[SIMT_MAXLANE];
    vfloat32m2_t q = __riscv_vle32_v_f32m2(q_ptr, VL);
    vbool16_t qz = __riscv_vmfeq_vf_f32m2_b16(q, 0.f, VL);
    q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, VL), qz, VL);
    __riscv_vse32_v_f32m2(pu, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(u_ptr, VL), q, VL), VL);
    __riscv_vse32_v_f32m2(pv, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(v_ptr, VL), q, VL), VL);
    simt_sample2d_full(t, pu, pv, out0, out1, out2, out3);
}

static __attribute__((noinline)) void simt_sample2d_proj_tail(
    const sgl_tex *t, const float *u_ptr, const float *v_ptr, const float *q_ptr, size_t VL,
    float *out0, float *out1, float *out2, float *out3)
{
    alignas(SG_RVV_ALIGN) float pu[SIMT_MAXLANE], pv[SIMT_MAXLANE];
    vfloat32m2_t q = __riscv_vle32_v_f32m2(q_ptr, VL);
    vbool16_t qz = __riscv_vmfeq_vf_f32m2_b16(q, 0.f, VL);
    q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, VL), qz, VL);
    __riscv_vse32_v_f32m2(pu, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(u_ptr, VL), q, VL), VL);
    __riscv_vse32_v_f32m2(pv, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(v_ptr, VL), q, VL), VL);
    simt_sample2d_tail(t, pu, pv, VL, out0, out1, out2, out3);
}

static __attribute__((noinline)) void simt_sample_cube_to_reg(
    const sgl_tex *t, const float *xyz, size_t VL, simt_reg *dst)
{
    alignas(SG_RVV_ALIGN) float sampled[4 * SGL_SIMT_LANES];
    sgl_sample_cube_rows(t, xyz, VL, 1.f / 255.f, sampled);
    const size_t vlmax = SIMT_VLMAX_E32M2;
    if (VL == vlmax) {
        for (int c = 0; c < 4; ++c)
            simt_copy_row(dst->c[c], sampled + c * SGL_SIMT_LANES, vlmax);
    } else {
        for (int c = 0; c < 4; ++c)
            simt_copy_row(dst->c[c], sampled + c * SGL_SIMT_LANES, VL);
    }
}

/* Cold math/transcendental builtins: split out of simt_run_ir's hot switch so
 * core IR execution has a compact frame and zero register spills while still
 * executing at compile-time VLMAX on full-width batches. */
static __attribute__((always_inline)) inline void simt_builtin_cold_core(
    const ir_inst *o, int vl, simt_reg *reg, unsigned char *rn,
    const sgl_tex *const *samplers, size_t VL)
{
    switch (o->i0) {
    case BI_DISTANCE: {
        int ai=o->args[0], bi=o->args[1], an=rn[ai], bn=rn[bi];
        const simt_reg *a=&reg[ai], *b=&reg[bi];
        vfloat32m2_t acc=(an == 3 && bn >= 3) ? sgl_rvv_distance2_3_v2(a->c, b->c, VL)
                                               : sgl_rvv_distance2_v2(a->c, b->c, an, VL);
        rn[o->dst]=1; __riscv_vse32_v_f32m2(reg[o->dst].c[0],__riscv_vfsqrt_v_f32m2(acc,VL),VL); break; }
    case BI_INVERSESQRT: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
        for(int i=0;i<m;i++) {
            vfloat32m2_t x = __riscv_vle32_v_f32m2(a->c[i], VL);
            vfloat32m2_t r = sgl_rvv_rsqrt_fast_m2(x, VL);
            r = __riscv_vmerge_vvm_f32m2(z, r, __riscv_vmfgt_vf_f32m2_b16(x, 0.f, VL), VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], r, VL);
        }
        break; }
    case BI_SIGN: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL), r=__riscv_vfmv_v_f_f32m2(0.f,VL);
            r=__riscv_vmerge_vvm_f32m2(r,__riscv_vfmv_v_f_f32m2(1.f,VL),__riscv_vmfgt_vf_f32m2_b16(x,0.f,VL),VL);
            r=__riscv_vmerge_vvm_f32m2(r,__riscv_vfmv_v_f_f32m2(-1.f,VL),__riscv_vmflt_vf_f32m2_b16(x,0.f,VL),VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL); } break; }
    case BI_CROSS: {
        const simt_reg *a=&reg[o->args[0]], *b=&reg[o->args[1]]; rn[o->dst]=3;
        sgl_rvv_cross3_v2(a->c, b->c, reg[o->dst].c, VL);
        break; }
    case BI_STEP: {
        int edi=o->args[0], xi=o->args[1], m=rn[xi], edn=rn[edi]; simt_reg *ed=&reg[edi], *x=&reg[xi]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t xv=__riscv_vle32_v_f32m2(x->c[i],VL), ev=__riscv_vle32_v_f32m2(ed->c[edn==1?0:i],VL);
            vfloat32m2_t r=__riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(1.f,VL),__riscv_vfmv_v_f_f32m2(0.f,VL),__riscv_vmflt_vv_f32m2_b16(xv,ev,VL),VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL); } break; }
    case BI_SMOOTHSTEP: {
        int e0i=o->args[0], e1i=o->args[1], xi=o->args[2], m=rn[xi], e0n=rn[e0i], e1n=rn[e1i];
        simt_reg *e0=&reg[e0i], *e1=&reg[e1i], *x=&reg[xi]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t xv=__riscv_vle32_v_f32m2(x->c[i],VL),
            E0=__riscv_vle32_v_f32m2(e0->c[e0n==1?0:i],VL), E1=__riscv_vle32_v_f32m2(e1->c[e1n==1?0:i],VL);
            vfloat32m2_t t=__riscv_vfdiv_vv_f32m2(__riscv_vfsub_vv_f32m2(xv,E0,VL),__riscv_vfsub_vv_f32m2(E1,E0,VL),VL);
            t=__riscv_vmerge_vvm_f32m2(t,__riscv_vfmv_v_f_f32m2(0.f,VL),__riscv_vmflt_vf_f32m2_b16(t,0.f,VL),VL);
            t=__riscv_vmerge_vvm_f32m2(t,__riscv_vfmv_v_f_f32m2(1.f,VL),__riscv_vmfgt_vf_f32m2_b16(t,1.f,VL),VL);
            vfloat32m2_t h=__riscv_vfrsub_vf_f32m2(__riscv_vfadd_vv_f32m2(t,t,VL),3.f,VL);
            vfloat32m2_t r=__riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(t,t,VL),h,VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL); } break; }
    case BI_REFLECT: {
        int ii=o->args[0], ni=o->args[1], in=rn[ii], nn=rn[ni]; const simt_reg *I=&reg[ii], *N=&reg[ni];
        if (in == 3 && nn >= 3) sgl_rvv_reflect3_v2(I->c, N->c, reg[o->dst].c, VL);
        else sgl_rvv_reflect_v2(I->c, N->c, in, reg[o->dst].c, VL);
        rn[o->dst] = in;
        break; }
    case BI_FLOOR: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL);
            vint32m2_t t=sgl_vfloor_i32m2(x, VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vfcvt_f_x_v_f32m2(t,VL),VL); } break; }
    case BI_CEIL: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL);
            vint32m2_t t=sgl_vceil_i32m2(x, VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vfcvt_f_x_v_f32m2(t,VL),VL); } break; }
    case BI_FRACT: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL);
            vint32m2_t t=sgl_vfloor_i32m2(x, VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vfsub_vv_f32m2(x,__riscv_vfcvt_f_x_v_f32m2(t,VL),VL),VL); } break; }
    case BI_MOD: {
        int ai=o->args[0], bi=o->args[1], m=rn[ai], bn=rn[bi]; simt_reg *a=&reg[ai], *b=&reg[bi]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t av=__riscv_vle32_v_f32m2(a->c[i],VL), bv=__riscv_vle32_v_f32m2(b->c[bn==1?0:i],VL);
            vfloat32m2_t q=__riscv_vfdiv_vv_f32m2(av,bv,VL);
            vint32m2_t t=sgl_vfloor_i32m2(q, VL);
            vfloat32m2_t fq=__riscv_vfcvt_f_x_v_f32m2(t,VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vfnmsac_vv_f32m2(av,fq,bv,VL),VL); } break; }
    case BI_POW: {
        int ai=o->args[0], bi=o->args[1], m=rn[ai], bn=rn[bi]; simt_reg *a=&reg[ai], *b=&reg[bi]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL), y=__riscv_vle32_v_f32m2(b->c[bn==1?0:i],VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], sgl_rvv_pow_m2(x,y,VL), VL); } break; }
    case BI_EXP2: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ __riscv_vse32_v_f32m2(reg[o->dst].c[i], sgl_rvv_exp2_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL), VL); }
        break; }
    case BI_LOG2: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ __riscv_vse32_v_f32m2(reg[o->dst].c[i], simt_log2_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL), VL); }
        break; }
    case BI_EXP: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),1.4426950408889634f,VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], sgl_rvv_exp2_m2(x,VL), VL);} break; }
    case BI_LOG: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t l=simt_log2_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vfmul_vf_f32m2(l,0.6931471805599453f,VL), VL);} break; }
    case BI_RADIANS: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ __riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),0.017453292519943295f,VL), VL); }
        break; }
    case BI_DEGREES: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ __riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),57.29577951308232f,VL), VL); }
        break; }
    case BI_SIN: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t s,cc; simt_sincos_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL,&s,&cc);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], s, VL);} break; }
    case BI_COS: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t s,cc; simt_sincos_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL,&s,&cc);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], cc, VL);} break; }
    case BI_TAN: {
        int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
        for(int i=0;i<m;i++){ vfloat32m2_t s,cc; simt_sincos_m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL,&s,&cc);
            vbool16_t z=__riscv_vmfeq_vf_f32m2_b16(cc,0.f,VL);
            vfloat32m2_t t=__riscv_vfdiv_vv_f32m2(s,cc,VL);
            t=__riscv_vmerge_vvm_f32m2(t,__riscv_vfmv_v_f_f32m2(0.f,VL),z,VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[i], t, VL);} break; }
    default:
        simt_builtin_scalar_fallback(o, vl, reg, rn, samplers);
        break;
    }
}

static __attribute__((noinline)) void simt_builtin_cold_full(
    const ir_inst *o, int vl, simt_reg *reg, unsigned char *rn,
    const sgl_tex *const *samplers)
{
    simt_builtin_cold_core(o, vl, reg, rn, samplers, SIMT_VLMAX_E32M2);
}

static __attribute__((noinline)) void simt_builtin_cold_tail(
    const ir_inst *o, int vl, simt_reg *reg, unsigned char *rn,
    const sgl_tex *const *samplers, size_t VL)
{
    simt_builtin_cold_core(o, vl, reg, rn, samplers, VL);
}

static __attribute__((always_inline)) inline void simt_run_ir_core(
    glsl_program *p, ir_prog *ir, simt_ctx *cx, int vl,
    simt_reg *reg, unsigned char *rn, unsigned char *rmat,
    size_t VL, int is_full, const float *ustore)
{
    if (!ustore) ustore = p->ustore;
    const float *varys = cx->in_vary;
    const sgl_tex *const *samplers = cx->samplers;
    for (int ip=0; ip<ir->ninst; ++ip) {
        ir_inst *o=&ir->inst[ip];
        if (o->dst>=0 && o->dst<IR_MAXREG && o->op!=IR_LOADU) rmat[o->dst]=0;
        switch (o->op) {
        case IR_LOADK: { rn[o->dst]=1; __riscv_vse32_v_f32m2(reg[o->dst].c[0], __riscv_vfmv_v_f_f32m2(o->k,VL), VL); break; }
        case IR_LOADZ: { rn[o->dst]=o->i0; vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL); for(int i=0;i<o->i0;i++)__riscv_vse32_v_f32m2(reg[o->dst].c[i],z,VL); break; }
        case IR_LOADV: { rn[o->dst]=o->i1; for(int i=0;i<o->i1;i++)__riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vle32_v_f32m2(&varys[(o->i0+i)*SIMT_MAXLANE],VL), VL); break; }
        case IR_LOADU: { int off=p->uni[o->i0].offset; rmat[o->dst]=0;
            if (o->i1>4) {
                rn[o->dst]=o->i1; rmat[o->dst]=1; for(int i=0;i<o->i1&&i<16;i++)reg[o->dst].mat[i]=ustore[off+i]; break; }
            rn[o->dst]=o->i1; for(int i=0;i<o->i1;i++)__riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vfmv_v_f_f32m2(ustore[off+i],VL), VL); break; }
        case IR_LOADS: { rn[o->dst]=1; __riscv_vse32_v_f32m2(reg[o->dst].c[0], __riscv_vfmv_v_f_f32m2((float)p->uni[o->i0].unit,VL), VL); break; }
        case IR_LOADFC: { /* gl_FragCoord: (x+0.5, y+0.5, 0, 1) per lane */
            rn[o->dst]=4;
            __riscv_vse32_v_f32m2(reg[o->dst].c[0], __riscv_vle32_v_f32m2(sgl_simt_frag_x, VL), VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[1], __riscv_vle32_v_f32m2(sgl_simt_frag_y, VL), VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[2], __riscv_vfmv_v_f_f32m2(0.f, VL), VL);
            __riscv_vse32_v_f32m2(reg[o->dst].c[3], __riscv_vfmv_v_f_f32m2(1.f, VL), VL);
            break; }
        case IR_SWZ:  { rn[o->dst]=o->swzn; rmat[o->dst]=0; for(int i=0;i<o->swzn;i++)simt_copy_row(reg[o->dst].c[i],reg[o->a].c[o->swz[i]],VL); break; }
        case IR_NEG:  { rn[o->dst]=rn[o->a]; for(int i=0;i<rn[o->a];i++)__riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vfneg_v_f32m2(__riscv_vle32_v_f32m2(reg[o->a].c[i],VL),VL),VL); break; }
        case IR_NOT:  { rn[o->dst]=1; vfloat32m2_t a=__riscv_vle32_v_f32m2(reg[o->a].c[0],VL); vbool16_t m=__riscv_vmfeq_vf_f32m2_b16(a,0.f,VL); __riscv_vse32_v_f32m2(reg[o->dst].c[0], __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f,VL),__riscv_vfmv_v_f_f32m2(1.f,VL),m,VL),VL); break; }
        case IR_CMP:  { vfloat32m2_t a=__riscv_vle32_v_f32m2(reg[o->a].c[0],VL), b=__riscv_vle32_v_f32m2(reg[o->b].c[0],VL); vbool16_t m;
            switch(o->i0){
            case '<':m=__riscv_vmflt_vv_f32m2_b16(a,b,VL);break;
            case '>':m=__riscv_vmfgt_vv_f32m2_b16(a,b,VL);break;
            case 'L':m=__riscv_vmfle_vv_f32m2_b16(a,b,VL);break;
            case 'G':m=__riscv_vmfge_vv_f32m2_b16(a,b,VL);break;
            case 'E':m=__riscv_vmfeq_vv_f32m2_b16(a,b,VL);break;
            case 'A':m=__riscv_vmand_mm_b16(__riscv_vmfne_vf_f32m2_b16(a,0.f,VL),__riscv_vmfne_vf_f32m2_b16(b,0.f,VL),VL);break;
            case 'O':m=__riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(a,0.f,VL),__riscv_vmfne_vf_f32m2_b16(b,0.f,VL),VL);break;
            default:m=__riscv_vmfne_vv_f32m2_b16(a,b,VL);break;}
            rn[o->dst]=1; __riscv_vse32_v_f32m2(reg[o->dst].c[0], __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f,VL),__riscv_vfmv_v_f_f32m2(1.f,VL),m,VL),VL); break; }
        case IR_TERN: { vbool16_t m=__riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(reg[o->a].c[0],VL),0.f,VL); int rcount=rn[o->b]>rn[o->c]?rn[o->b]:rn[o->c]; rn[o->dst]=rcount;
            for(int i=0;i<rcount;i++){ vfloat32m2_t tb=__riscv_vle32_v_f32m2(reg[o->b].c[i<rn[o->b]?i:0],VL), tc=__riscv_vle32_v_f32m2(reg[o->c].c[i<rn[o->c]?i:0],VL); __riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vmerge_vvm_f32m2(tc,tb,m,VL),VL);} break; }
        case IR_BIN:  {
            if (o->i0=='*' && rmat[o->a] && rn[o->a]==16) {
                const float *M=reg[o->a].mat; simt_reg *v=&reg[o->b]; rn[o->dst]=4; rmat[o->dst]=0;
                sgl_rvv_mat4xvec4_m2(&reg[o->dst].c[0], &reg[o->dst].c[1], &reg[o->dst].c[2], &reg[o->dst].c[3], M,
                                    __riscv_vle32_v_f32m2(v->c[0], VL), __riscv_vle32_v_f32m2(v->c[1], VL),
                                    __riscv_vle32_v_f32m2(v->c[2], VL), __riscv_vle32_v_f32m2(v->c[3], VL), VL);
                break; }
            if (o->i0=='*' && rmat[o->a] && rn[o->a]==9) {
                const float *M=reg[o->a].mat; simt_reg *v=&reg[o->b]; rn[o->dst]=3; rmat[o->dst]=0;
                sgl_rvv_mat3xvec3_m2(&reg[o->dst].c[0], &reg[o->dst].c[1], &reg[o->dst].c[2], M,
                                    __riscv_vle32_v_f32m2(v->c[0], VL), __riscv_vle32_v_f32m2(v->c[1], VL),
                                    __riscv_vle32_v_f32m2(v->c[2], VL), VL);
                break; }
            rmat[o->dst]=0;
            int n1=rn[o->a],n2=rn[o->b],rcount=n1>n2?n1:n2; rn[o->dst]=rcount;
            for(int i=0;i<rcount;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(reg[o->a].c[n1==1?0:i],VL), y=__riscv_vle32_v_f32m2(reg[o->b].c[n2==1?0:i],VL), r;
                switch(o->i0){case '+':r=__riscv_vfadd_vv_f32m2(x,y,VL);break;case '-':r=__riscv_vfsub_vv_f32m2(x,y,VL);break;case '*':r=__riscv_vfmul_vv_f32m2(x,y,VL);break;
                    default:{ vbool16_t z=__riscv_vmfeq_vf_f32m2_b16(y,0.f,VL); r=__riscv_vfdiv_vv_f32m2(x,y,VL); r=__riscv_vmerge_vvm_f32m2(r,__riscv_vfmv_v_f_f32m2(0.f,VL),z,VL);}break; }
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL);} break; }
        case IR_CONSTRUCT: { int want=o->i0; rn[o->dst]=want; int comps[16]; int srcr[16]; int fn=0;
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC novector
#endif
            for(int ai=0;ai<o->nargs&&fn<16;ai++){ int s=o->args[ai];
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC novector
#endif
                for(int j=0;j<rn[s]&&fn<16;j++){srcr[fn]=s;comps[fn]=j;fn++;} }
            if(fn==1){ vfloat32m2_t v=__riscv_vle32_v_f32m2(reg[srcr[0]].c[comps[0]],VL); for(int i=0;i<want;i++)__riscv_vse32_v_f32m2(reg[o->dst].c[i],v,VL); }
            else { for(int i=0;i<want;i++){ if(i<fn) simt_copy_row(reg[o->dst].c[i],reg[srcr[i]].c[comps[i]],VL); else { vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL); __riscv_vse32_v_f32m2(reg[o->dst].c[i],z,VL);} } } break; }
        case IR_STOREL: { simt_reg *d=&reg[o->dst], *v=&reg[o->a]; int vn=rn[o->a], dn=rn[o->dst];
            if(o->swzn){ for(int i=0;i<o->swzn;i++) simt_copy_row(d->c[(int)o->swz[i]], v->c[vn==1?0:i], VL); if(dn<4)rn[o->dst]=4; }
            else { rn[o->dst]=vn; for(int i=0;i<vn;i++)simt_copy_row(d->c[i],v->c[i],VL); if(o->i0==-2&&o->i1>rn[o->dst])rn[o->dst]=o->i1; } break; }
        case IR_STOREF: { simt_reg *v=&reg[o->a]; float *out=cx->out_frag;
            int vn=rn[o->a];
            if(o->swzn){ for(int i=0;i<o->swzn;i++) simt_copy_row(&out[((int)o->swz[i])*SIMT_MAXLANE], v->c[vn==1?0:i], VL); }
            else { for(int i=0;i<vn&&i<4;i++) simt_copy_row(&out[i*SIMT_MAXLANE], v->c[i], VL); } break; }
        case IR_LOADA: {
            int loc = o->i0;
            if (cx->in_attr_map) {
                loc = cx->in_attr_map[o->i0];
                if (loc < 0) {
                    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
                    rn[o->dst] = o->i1;
                    for (int i = 0; i < o->i1; ++i) __riscv_vse32_v_f32m2(reg[o->dst].c[i], z, VL);
                    break;
                }
            }
            rn[o->dst] = o->i1;
            for (int i = 0; i < o->i1; ++i)
                __riscv_vse32_v_f32m2(reg[o->dst].c[i], __riscv_vle32_v_f32m2(&cx->in_attr[(loc * 4 + i) * SIMT_MAXLANE], VL), VL);
            break;
        }
        case IR_STORECLIP: { simt_reg *v=&reg[o->a]; float *clip=cx->out_clip;
            int vn=rn[o->a];
            if(o->swzn){ for(int i=0;i<o->swzn;i++) simt_copy_row(&clip[((int)o->swz[i])*SIMT_MAXLANE], v->c[vn==1?0:i], VL); }
            else { for(int i=0;i<vn&&i<4;i++) simt_copy_row(&clip[i*SIMT_MAXLANE], v->c[i], VL); } break; }
        case IR_STOREV: { simt_reg *v=&reg[o->a]; float *vo=cx->out_vary; int comp=o->i1, off=o->i0;
            int vn=rn[o->a];
            if(o->swzn){ for(int i=0;i<o->swzn;i++) simt_copy_row(&vo[(off+(int)o->swz[i])*SIMT_MAXLANE], v->c[vn==1?0:i], VL); }
            else { for(int i=0;i<comp;i++) simt_copy_row(&vo[(off+i)*SIMT_MAXLANE], v->c[vn==1?0:i], VL); } break; }
        case IR_BUILTIN: switch(o->i0) {
        case BI_DOT: {
            int ai=o->args[0], bi=o->args[1], an=rn[ai], bn=rn[bi];
            const simt_reg *a=&reg[ai], *b=&reg[bi]; int m=an<bn?an:bn;
            vfloat32m2_t acc=(m==3) ? sgl_rvv_dot3_v2_m2(a->c, b->c, VL) :
                              (m==4) ? sgl_rvv_dot4_v2_m2(a->c, b->c, VL) :
                                       sgl_rvv_dot_v2_m2(a->c, b->c, m, VL);
            rn[o->dst]=1; __riscv_vse32_v_f32m2(reg[o->dst].c[0],acc,VL); break; }
        case BI_LENGTH: {
            int ai=o->args[0], an=rn[ai]; const simt_reg *a=&reg[ai];
            rn[o->dst]=1;
            if (an==3) __riscv_vse32_v_f32m2(reg[o->dst].c[0], sgl_rvv_length3_v2(a->c, VL), VL);
            else {
                vfloat32m2_t acc=(an==4) ? sgl_rvv_dot4_v2_m2(a->c, a->c, VL) :
                                           sgl_rvv_dot_v2_m2(a->c, a->c, an, VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[0],__riscv_vfsqrt_v_f32m2(acc,VL),VL);
            }
            break; }
        case BI_NORMALIZE: {
            int ai=o->args[0], an=rn[ai]; const simt_reg *a=&reg[ai];
            rn[o->dst]=an;
            if (an == 3) sgl_rvv_normalize3_v2(a->c, reg[o->dst].c, VL);
            else sgl_rvv_normalize_v2(a->c, an, reg[o->dst].c, VL);
            break; }
        case BI_MIN: {
            int ai=o->args[0], bi=o->args[1], m=rn[ai], bn=rn[bi]; simt_reg *a=&reg[ai], *b=&reg[bi]; rn[o->dst]=m;
            for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL), y=__riscv_vle32_v_f32m2(b->c[bn==1?0:i],VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vmerge_vvm_f32m2(y,x,__riscv_vmflt_vv_f32m2_b16(x,y,VL),VL),VL); } break; }
        case BI_MAX: {
            int ai=o->args[0], bi=o->args[1], m=rn[ai], bn=rn[bi]; simt_reg *a=&reg[ai], *b=&reg[bi]; rn[o->dst]=m;
            for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL), y=__riscv_vle32_v_f32m2(b->c[bn==1?0:i],VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],__riscv_vmerge_vvm_f32m2(y,x,__riscv_vmfgt_vv_f32m2_b16(x,y,VL),VL),VL); } break; }
        case BI_CLAMP: {
            int ai=o->args[0], loi=o->args[1], hii=o->args[2], m=rn[ai], lon=rn[loi], hin=rn[hii];
            simt_reg *a=&reg[ai], *lo=&reg[loi], *hi=&reg[hii]; rn[o->dst]=m;
            for(int i=0;i<m;i++){ vfloat32m2_t x=__riscv_vle32_v_f32m2(a->c[i],VL),
                L=__riscv_vle32_v_f32m2(lo->c[lon==1?0:i],VL), H=__riscv_vle32_v_f32m2(hi->c[hin==1?0:i],VL);
                vfloat32m2_t r=__riscv_vmerge_vvm_f32m2(x,H,__riscv_vmfgt_vv_f32m2_b16(x,H,VL),VL);
                r=__riscv_vmerge_vvm_f32m2(r,L,__riscv_vmflt_vv_f32m2_b16(x,L,VL),VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL); } break; }
        case BI_ABS: {
            int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
            for(int i=0;i<m;i++) {
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],
                    __riscv_vfabs_v_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL),VL);
            }
            break; }
        case BI_SQRT: {
            int ai=o->args[0], m=rn[ai]; simt_reg *a=&reg[ai]; rn[o->dst]=m;
            for(int i=0;i<m;i++) {
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],
                    __riscv_vfsqrt_v_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),VL),VL);
            }
            break; }
        case BI_MIX: {
            int ai=o->args[0], bi=o->args[1], ti=o->args[2], m=rn[ai], tn=rn[ti];
            simt_reg *a=&reg[ai], *b=&reg[bi], *t=&reg[ti]; rn[o->dst]=m;
            for(int i=0;i<m;i++){ vfloat32m2_t tv=__riscv_vle32_v_f32m2(t->c[tn==1?0:i],VL);
                vfloat32m2_t omt=__riscv_vfrsub_vf_f32m2(tv,1.f,VL);
                vfloat32m2_t r=__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(a->c[i],VL),omt,VL);
                r=__riscv_vfmacc_vv_f32m2(r,__riscv_vle32_v_f32m2(b->c[i],VL),tv,VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[i],r,VL); } break; }
        case BI_TEXTURE2DPROJ: {
            int si=o->args[0], uvi=o->args[1], uvn=rn[uvi]; simt_reg *s=&reg[si], *uv=&reg[uvi];
            int unit=(int)s->c[0][0];
            const sgl_tex *t=(samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)?samplers[unit]:0;
            if (!glsl_rvv_texture2d_enabled || !t || uvn < 3) {
                if (sgl_diag_enabled) sgl_dbg_tex2d_scalar += (unsigned long)vl;
                simt_builtin_scalar_fallback(o, vl, reg, rn, samplers);
            } else {
                rn[o->dst]=4;
                if (sgl_diag_enabled) sgl_dbg_tex2d_rvv += (unsigned long)vl;
                const float *qp = uv->c[uvn >= 4 ? 3 : 2];
                if (is_full)
                    simt_sample2d_proj_full(t, uv->c[0], uv->c[1], qp, reg[o->dst].c[0], reg[o->dst].c[1], reg[o->dst].c[2], reg[o->dst].c[3]);
                else
                    simt_sample2d_proj_tail(t, uv->c[0], uv->c[1], qp, VL, reg[o->dst].c[0], reg[o->dst].c[1], reg[o->dst].c[2], reg[o->dst].c[3]);
            }
            break; }
        case BI_TEXTURE2D: {
            int si=o->args[0], uvi=o->args[1], uvn=rn[uvi]; simt_reg *s=&reg[si], *uv=&reg[uvi];
            int unit=(int)s->c[0][0];
            const sgl_tex *t=(samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)?samplers[unit]:0;
            if (!glsl_rvv_texture2d_enabled) {
                if (sgl_diag_enabled) sgl_dbg_tex2d_scalar += (unsigned long)vl;
                simt_builtin_scalar_fallback(o, vl, reg, rn, samplers);
            } else if (!t || uvn < 2) {
                rn[o->dst]=4;
                vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL), one=__riscv_vfmv_v_f_f32m2(1.f,VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[0],z,VL); __riscv_vse32_v_f32m2(reg[o->dst].c[1],z,VL);
                __riscv_vse32_v_f32m2(reg[o->dst].c[2],z,VL); __riscv_vse32_v_f32m2(reg[o->dst].c[3],one,VL);
            } else {
                rn[o->dst]=4;
                if (sgl_diag_enabled) sgl_dbg_tex2d_rvv += (unsigned long)vl;
                if (is_full)
                    simt_sample2d_full(t, uv->c[0], uv->c[1], reg[o->dst].c[0], reg[o->dst].c[1], reg[o->dst].c[2], reg[o->dst].c[3]);
                else
                    simt_sample2d_tail(t, uv->c[0], uv->c[1], VL, reg[o->dst].c[0], reg[o->dst].c[1], reg[o->dst].c[2], reg[o->dst].c[3]);
            }
            break; }
        case BI_TEXTURECUBE: {
            extern int glsl_rvv_texturecube_enabled;
            int si=o->args[0], uvi=o->args[1], uvn=rn[uvi]; simt_reg *s=&reg[si], *uv=&reg[uvi];
            int unit=(int)s->c[0][0];
            const sgl_tex *t=(samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)?samplers[unit]:0;
            if (!glsl_rvv_texturecube_enabled || !t || uvn < 3) {
                if (sgl_diag_enabled) sgl_dbg_tex2d_scalar += (unsigned long)vl;
                simt_builtin_scalar_fallback(o, vl, reg, rn, samplers);
            } else {
                rn[o->dst]=4;
                if (sgl_diag_enabled) sgl_dbg_tex2d_rvv += (unsigned long)vl;
                simt_sample_cube_to_reg(t, uv->c[0], VL, &reg[o->dst]);
            }
            break; }
        default: {
            if (is_full) simt_builtin_cold_full(o, vl, reg, rn, samplers);
            else         simt_builtin_cold_tail(o, vl, reg, rn, samplers, VL);
            break; }
            } break;
        case IR_DISCARD: {   /* SIMT alpha-test: accumulate a per-lane kill mask (1=discard) */
            if (cx->out_discard) {
                vbool16_t kill = (o->a < 0)
                    ? __riscv_vmfne_vf_f32m2_b16(__riscv_vfmv_v_f_f32m2(1.f, VL), 0.f, VL)   /* `discard;` -> all lanes */
                    : __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(reg[o->a].c[0], VL), 0.f, VL);
                vbool16_t acc = __riscv_vmor_mm_b16(
                    __riscv_vmfne_vf_f32m2_b16(__riscv_vle32_v_f32m2(cx->out_discard, VL), 0.f, VL), kill, VL);
                __riscv_vse32_v_f32m2(cx->out_discard,
                    __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), __riscv_vfmv_v_f_f32m2(1.f, VL), acc, VL), VL);
            }
            break; }
        default: break;
        }
    }
}

/* Full-width (VL == VLMAX) SIMT IR executor: every RVV instruction uses
 * compile-time VLMAX (vsetivli) so QEMU sets vl_eq_vlmax=true -> inline AVX2 TCG gvec. */
static __attribute__((noinline)) void simt_run_ir_full(
    glsl_program *p, ir_prog *ir, simt_ctx *cx, int vl,
    simt_reg *reg, unsigned char *rn, unsigned char *rmat,
    const float *ustore)
{
    simt_run_ir_core(p, ir, cx, vl, reg, rn, rmat, SIMT_VLMAX_E32M2, 1, ustore);
}

/* Partial-width tail SIMT IR executor (vl < VLMAX). */
static __attribute__((noinline)) void simt_run_ir_tail(
    glsl_program *p, ir_prog *ir, simt_ctx *cx, int vl,
    simt_reg *reg, unsigned char *rn, unsigned char *rmat,
    size_t VL, const float *ustore)
{
    simt_run_ir_core(p, ir, cx, vl, reg, rn, rmat, VL, 0, ustore);
}


extern int glsl_link_dump;   /* shader-workload profiling gate (glsl.c) */

/* Keep the large interpreter register file off the specialized-kernel path. */
static __attribute__((noinline)) int glsl_run_fragment_vm_u(glsl_program *p, const float *varys, int nvaryf, int vl,
                             const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                             const float *ustore, float *out)
{
    glsl_profile_batch(3, vl);
    SG_NSZ_SCOPE(fs_vm);
    if (glsl_link_dump) __atomic_fetch_add(&p->dbg_frags_vm, (unsigned long)vl, __ATOMIC_RELAXED);
    ir_prog *ir=&p->fs_ir;
    simt_reg reg[IR_MAXREG];
    unsigned char rn[IR_MAXREG];
    unsigned char rmat[IR_MAXREG];
    (void)nvaryf;
    for (int i=0;i<ir->nlocal;i++){ rn[i]=1; rmat[i]=0; }
    simt_ctx cx; memset(&cx,0,sizeof cx); cx.in_vary=varys; cx.samplers=samplers; cx.out_frag=out;
    const size_t vlmax = SIMT_VLMAX_E32M2;
    if (vl == (int)vlmax) {
        vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,vlmax), one=__riscv_vfmv_v_f_f32m2(1.f,vlmax);
        __riscv_vse32_v_f32m2(&out[0*SIMT_MAXLANE],z,vlmax); __riscv_vse32_v_f32m2(&out[1*SIMT_MAXLANE],z,vlmax);
        __riscv_vse32_v_f32m2(&out[2*SIMT_MAXLANE],z,vlmax); __riscv_vse32_v_f32m2(&out[3*SIMT_MAXLANE],one,vlmax);
        if (p->fs_has_discard) {
            cx.out_discard = &out[4*SIMT_MAXLANE];
            __riscv_vse32_v_f32m2(cx.out_discard, z, vlmax);
        }
        simt_run_ir_full(p, ir, &cx, vl, reg, rn, rmat, ustore);
        return 1;
    }
    size_t VL=__riscv_vsetvl_e32m2((size_t)vl);
    { vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL), one=__riscv_vfmv_v_f_f32m2(1.f,VL);
      __riscv_vse32_v_f32m2(&out[0*SIMT_MAXLANE],z,VL); __riscv_vse32_v_f32m2(&out[1*SIMT_MAXLANE],z,VL);
      __riscv_vse32_v_f32m2(&out[2*SIMT_MAXLANE],z,VL); __riscv_vse32_v_f32m2(&out[3*SIMT_MAXLANE],one,VL);
      if (p->fs_has_discard) {
          cx.out_discard = &out[4*SIMT_MAXLANE];
          __riscv_vse32_v_f32m2(cx.out_discard, z, VL);
      } }
    simt_run_ir_tail(p, ir, &cx, vl, reg, rn, rmat, VL, ustore);
    return 1;
}

int glsl_run_fragment_simt_u(glsl_program *p, const float *varys, int nvaryf, int vl,
                             const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                             const float *ustore, float *out)
{
    SG_NSZ_SCOPE(fs_batch);
    (void)nvaryf;
    if (p->fs_kernel) {  /* register-resident specialised kernel (sg_kernels.c) */
        SG_NSZ_BEGIN(fs_kernel);
        int sg_kernel_ok = sgl_simt_sample_group_count ?
            glsl_run_fragment_sample_groups(p,varys,vl,samplers,ustore?ustore:p->ustore,out) :
            p->fs_kernel(p, varys, vl, samplers, ustore ? ustore : p->ustore, out);
        SG_NSZ_END(fs_kernel);
        if (sg_kernel_ok) {
            glsl_profile_batch(2, vl);
            if (glsl_link_dump) __atomic_fetch_add(&p->dbg_frags_kernel, (unsigned long)vl, __ATOMIC_RELAXED);
            return sg_kernel_ok;
        }
        /* kernel bailed (e.g. a sampler was null) -> fall through to the VM */
    }
    return glsl_run_fragment_vm_u(p, varys, nvaryf, vl, samplers, ustore, out);
}

int glsl_run_fragment_simt(glsl_program *p, const float *varys, int nvaryf, int vl,
                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float *out)
{
    return glsl_run_fragment_simt_u(p, varys, nvaryf, vl, samplers, p->ustore, out);
}

/* Keep the interpreter register file off both specialized vertex paths. */
static __attribute__((noinline)) int glsl_run_vertex_vm(glsl_program *p,
                         const float *attrs, const int *loc_map, int vl,
                         float *clip, float *vary_out)
{
    ir_prog *ir=&p->vs_ir;
    if (!ir->ok || !ir->simt_ok) return 0;
    SG_NSZ_SCOPE(vs_vm);
    glsl_profile_batch(1, vl);
    simt_reg vreg[IR_MAXREG];
    unsigned char rn[IR_MAXREG];
    unsigned char rmat[IR_MAXREG];
    for (int i=0;i<ir->nlocal;i++){ rn[i]=1; rmat[i]=0; }
    simt_ctx cx; memset(&cx,0,sizeof cx); cx.in_attr=attrs; cx.in_attr_map=loc_map;
    cx.out_clip=clip; cx.out_vary=vary_out;
    const size_t vlmax = SIMT_VLMAX_E32M2;
    if (vl == (int)vlmax) {
        vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,vlmax), one=__riscv_vfmv_v_f_f32m2(1.f,vlmax);
        __riscv_vse32_v_f32m2(&clip[0*SIMT_MAXLANE],z,vlmax); __riscv_vse32_v_f32m2(&clip[1*SIMT_MAXLANE],z,vlmax);
        __riscv_vse32_v_f32m2(&clip[2*SIMT_MAXLANE],z,vlmax); __riscv_vse32_v_f32m2(&clip[3*SIMT_MAXLANE],one,vlmax);
        for(int f=0;f<p->nvaryfloats;f++)__riscv_vse32_v_f32m2(&vary_out[f*SIMT_MAXLANE],z,vlmax);
        simt_run_ir_full(p, ir, &cx, vl, vreg, rn, rmat, p->ustore);
        return 1;
    }
    size_t VL=__riscv_vsetvl_e32m2((size_t)vl);
    { vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL), one=__riscv_vfmv_v_f_f32m2(1.f,VL);
      __riscv_vse32_v_f32m2(&clip[0*SIMT_MAXLANE],z,VL); __riscv_vse32_v_f32m2(&clip[1*SIMT_MAXLANE],z,VL);
      __riscv_vse32_v_f32m2(&clip[2*SIMT_MAXLANE],z,VL); __riscv_vse32_v_f32m2(&clip[3*SIMT_MAXLANE],one,VL);
      for(int f=0;f<p->nvaryfloats;f++)__riscv_vse32_v_f32m2(&vary_out[f*SIMT_MAXLANE],z,VL); }
    simt_run_ir_tail(p, ir, &cx, vl, vreg, rn, rmat, VL, p->ustore);
    return 1;
}

int glsl_run_vertex_simt(glsl_program *p, const float *attrs, int vl,
                         float *clip, float *vary_out)
{
    if (p->vs_kernel && p->vs_kernel(p,attrs,0,vl,clip,vary_out)) {
        glsl_profile_batch(0, vl);
        return 1;
    }
    return glsl_run_vertex_vm(p, attrs, 0, vl, clip, vary_out);
}

int glsl_run_vertex_simt_mapped(glsl_program *p, const float *attrs,
                                const int *loc_map, int vl, float *clip,
                                float *vary_out)
{
    if (p->vs_kernel && p->vs_kernel(p,attrs,loc_map,vl,clip,vary_out)) {
        glsl_profile_batch(0, vl);
        return 1;
    }
    return glsl_run_vertex_vm(p, attrs, loc_map, vl, clip, vary_out);
}
#else  /* host / non-RVV: correct reference (loop scalar IR/tree-walk per lane) */
int glsl_run_fragment_simt_u(glsl_program *p, const float *varys, int nvaryf, int vl,
                             const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                             const float *ustore, float *out)
{
    for (int L=0;L<vl;L++){ float vy[64]; for(int f=0;f<nvaryf&&f<64;f++)vy[f]=varys[f*SIMT_MAXLANE+L];
        float rgba[4]; ir_run_fragment_u(p,vy,samplers,ustore,rgba); for(int i=0;i<4;i++)out[i*SIMT_MAXLANE+L]=rgba[i]; }
    return 1;
}
int glsl_run_fragment_simt(glsl_program *p, const float *varys, int nvaryf, int vl,
                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float *out)
{
    return glsl_run_fragment_simt_u(p, varys, nvaryf, vl, samplers, p->ustore, out);
}
int glsl_run_vertex_simt(glsl_program *p, const float *attrs, int vl, float *clip, float *vary_out)
{
    for (int L=0;L<vl;L++){
        float a[GLSL_MAX_ATTRIBS][4];
        for(int loc=0;loc<GLSL_MAX_ATTRIBS;loc++) for(int i=0;i<4;i++) a[loc][i]=attrs[(loc*4+i)*SIMT_MAXLANE+L];
        float cl[4]; float vy[GLSL_MAX_VARYING_FLOATS];
        glsl_run_vertex(p, (const float (*)[4])a, cl, vy);
        for(int i=0;i<4;i++) clip[i*SIMT_MAXLANE+L]=cl[i];
        for(int f=0;f<p->nvaryfloats;f++) vary_out[f*SIMT_MAXLANE+L]=vy[f];
    }
    return 1;
}

int glsl_run_vertex_simt_mapped(glsl_program *p, const float *attrs,
                               const int *loc_map, int vl, float *clip,
                               float *vary_out)
{
    if (!loc_map) {
        for (int L = 0; L < vl; ++L) {
            float a[GLSL_MAX_ATTRIBS][4];
            for (int loc = 0; loc < GLSL_MAX_ATTRIBS; ++loc) {
                for (int i = 0; i < 4; ++i) a[loc][i] = attrs[(loc * 4 + i) * SIMT_MAXLANE + L];
            }
            float cl[4], vy[GLSL_MAX_VARYING_FLOATS];
            glsl_run_vertex(p, (const float (*)[4])a, cl, vy);
            for (int i = 0; i < 4; ++i) clip[i * SIMT_MAXLANE + L] = cl[i];
            for (int f = 0; f < p->nvaryfloats; ++f) vary_out[f * SIMT_MAXLANE + L] = vy[f];
        }
        return 1;
    }

    for (int L = 0; L < vl; ++L) {
        float a[GLSL_MAX_ATTRIBS][4];
        for (int loc = 0; loc < GLSL_MAX_ATTRIBS; ++loc) {
            int src_loc = loc_map[loc];
            if (src_loc >= 0 && src_loc < GLSL_MAX_ATTRIBS) {
                for (int i = 0; i < 4; ++i)
                    a[loc][i] = attrs[(src_loc * 4 + i) * SIMT_MAXLANE + L];
            } else {
                for (int i = 0; i < 4; ++i) a[loc][i] = 0.f;
            }
        }
        float cl[4]; float vy[GLSL_MAX_VARYING_FLOATS];
        glsl_run_vertex(p, (const float (*)[4])a, cl, vy);
        for (int i = 0; i < 4; ++i) clip[i * SIMT_MAXLANE + L] = cl[i];
        for (int f = 0; f < p->nvaryfloats; ++f) vary_out[f * SIMT_MAXLANE + L] = vy[f];
    }
    return 1;
}
/* glsl_fs_classify + the register-resident kernels now live in sg_kernels.c */
#endif

int glsl_fs_has_kernel(const glsl_program *p){ return p->fs_kernel != 0; }
const char *glsl_kernel_name(const glsl_program *p){ return p ? p->dbg_kernel_name : 0; }
/* A bound specialised kernel is itself SIMT-safe even when the generic IR is
 * not (e.g. heatHazeWithMask discard IR fails simt_ok heuristics). */
int glsl_fs_simt_ok(const glsl_program *p){ return p->fs_kernel || (p->fs_ir.ok && p->fs_ir.simt_ok); }
int glsl_fs_has_discard(const glsl_program *p){ return p->fs_has_discard; }
unsigned int glsl_fs_vary_live_mask(const glsl_program *p){ return p->vary_live_mask; }
int glsl_fs_uses_fragcoord(const glsl_program *p)
{
    return p ? p->fs_uses_fragcoord : 1;
}
int glsl_fs_alpha_zero_if_color_zero(const glsl_program *p){ return p->fs_alpha_zero_if_color_zero; }
int glsl_fs_cost(const glsl_program *p)
{
    return p ? p->fs_cost_cached : 96;
}
/* A specialised VS kernel is itself the vector implementation and may rescue a
 * program containing an IR operation the generic SIMT VM cannot execute. */
int glsl_vs_simt_ok(const glsl_program *p){ return p->vs_kernel || (p->vs_ir.ok && p->vs_ir.simt_ok); }
