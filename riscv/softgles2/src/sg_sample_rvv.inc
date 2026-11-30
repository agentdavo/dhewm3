/* Shared 2D & cubemap sampler implementation.
 * - Default inclusion (sg_math.h): defines 2D sampling at e32,m2.
 * - With SGL_SAMPLE_M1 defined: instantiates 2D sampling at e32,m1 (folded from
 *   sg_sample_m1.h) and #undefs SGL_SAMPLE_M1.
 * - With SGL_SAMPLE_CUBE_ONLY defined: defines cubemap face selection (formerly
 *   sg_cube_rvv.inc) and #undefs SGL_SAMPLE_CUBE_ONLY.
 * Intentionally no include guard: each inclusion defines a distinct LMUL/variant. */
#if defined(SGL_SAMPLE_M1)
#undef SGL_SAMPLE_M1
#ifndef SOFTGLES2_SG_SAMPLE_M1_DEFINED
#define SOFTGLES2_SG_SAMPLE_M1_DEFINED
#include "sg_math.h"
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#define __riscv_vadd_vv_u32m2 __riscv_vadd_vv_u32m1
#define __riscv_vadd_vx_i32m2 __riscv_vadd_vx_i32m1
#define __riscv_vadd_vx_u32m2 __riscv_vadd_vx_u32m1
#define __riscv_vand_vx_u32m2 __riscv_vand_vx_u32m1
#if SGL_RVV_MASK_FIRST
#define sgl_rvv_any_b16 sgl_rvv_any_b32
#else
#define __riscv_vcpop_m_b16 __riscv_vcpop_m_b32
#endif
#define __riscv_vfadd_vf_f32m2 __riscv_vfadd_vf_f32m1
#define __riscv_vfadd_vv_f32m2 __riscv_vfadd_vv_f32m1
#define __riscv_vfcvt_f_x_v_f32m2 __riscv_vfcvt_f_x_v_f32m1
#define __riscv_vfcvt_f_xu_v_f32m2 __riscv_vfcvt_f_xu_v_f32m1
#define __riscv_vfcvt_rtz_xu_f_v_u32m2 __riscv_vfcvt_rtz_xu_f_v_u32m1
#define __riscv_vfcvt_xu_f_v_u32m2 __riscv_vfcvt_xu_f_v_u32m1
#define __riscv_vfcvt_x_f_v_i32m2_rm __riscv_vfcvt_x_f_v_i32m1_rm
#define __riscv_vfcvt_rtz_x_f_v_i32m2 __riscv_vfcvt_rtz_x_f_v_i32m1
#define __riscv_vmflt_vv_f32m2_b16 __riscv_vmflt_vv_f32m1_b32
#define __riscv_vssub_vx_i32m2 __riscv_vssub_vx_i32m1
#define __riscv_vmerge_vvm_i32m2 __riscv_vmerge_vvm_i32m1
#define __riscv_vfmacc_vf_f32m2 __riscv_vfmacc_vf_f32m1
#define __riscv_vfmacc_vv_f32m2 __riscv_vfmacc_vv_f32m1
#define __riscv_vfmax_vf_f32m2 __riscv_vfmax_vf_f32m1
#define __riscv_vfmin_vf_f32m2 __riscv_vfmin_vf_f32m1
#define __riscv_vfmin_vv_f32m2 __riscv_vfmin_vv_f32m1
#define __riscv_vfrsub_vf_f32m2 __riscv_vfrsub_vf_f32m1
#define __riscv_vfmul_vf_f32m2 __riscv_vfmul_vf_f32m1
#define __riscv_vfmv_f_s_f32m2_f32 __riscv_vfmv_f_s_f32m1_f32
#define __riscv_vfmv_v_f_f32m2 __riscv_vfmv_v_f_f32m1
#define __riscv_vfsub_vf_f32m2 __riscv_vfsub_vf_f32m1
#define __riscv_vfsub_vv_f32m2 __riscv_vfsub_vv_f32m1
#define __riscv_vid_v_u32m2 __riscv_vid_v_u32m1
#define __riscv_vle32_v_f32m2 __riscv_vle32_v_f32m1
#define __riscv_vle32_v_u32m2 __riscv_vle32_v_u32m1
#define __riscv_vse32_v_f32m2 __riscv_vse32_v_f32m1
#define __riscv_vluxei32_v_u32m2 __riscv_vluxei32_v_u32m1
#define __riscv_vluxei32_v_f32m2 __riscv_vluxei32_v_f32m1
#define __riscv_vmax_vx_i32m2 __riscv_vmax_vx_i32m1
#define __riscv_vmin_vx_i32m2 __riscv_vmin_vx_i32m1
#define __riscv_vmerge_vxm_i32m2 __riscv_vmerge_vxm_i32m1
#define __riscv_vmslt_vx_i32m2_b16 __riscv_vmslt_vx_i32m1_b32
#define __riscv_vmseq_vx_i32m2_b16 __riscv_vmseq_vx_i32m1_b32
#define __riscv_vminu_vx_u32m2 __riscv_vminu_vx_u32m1
#define __riscv_vmsne_vv_u32m2_b16 __riscv_vmsne_vv_u32m1_b32
#define __riscv_vmsne_vx_u32m2_b16 __riscv_vmsne_vx_u32m1_b32
#define __riscv_vmacc_vv_u32m2 __riscv_vmacc_vv_u32m1
#define __riscv_vmul_vv_u32m2 __riscv_vmul_vv_u32m1
#define __riscv_vmul_vx_u32m2 __riscv_vmul_vx_u32m1
#define __riscv_vmv_x_s_u32m2_u32 __riscv_vmv_x_s_u32m1_u32
#define __riscv_vreinterpret_v_f32m2_u32m2 __riscv_vreinterpret_v_f32m1_u32m1
#define __riscv_vreinterpret_v_i32m2_u32m2 __riscv_vreinterpret_v_i32m1_u32m1
#define __riscv_vreinterpret_v_u32m2_f32m2 __riscv_vreinterpret_v_u32m1_f32m1
#define __riscv_vreinterpret_v_u32m2_i32m2 __riscv_vreinterpret_v_u32m1_i32m1
#define __riscv_vrsub_vx_u32m2 __riscv_vrsub_vx_u32m1
#define __riscv_vslidedown_vx_f32m2 __riscv_vslidedown_vx_f32m1
#define __riscv_vsll_vx_u32m2 __riscv_vsll_vx_u32m1
#define __riscv_vsrl_vx_u32m2 __riscv_vsrl_vx_u32m1
#define __riscv_vsub_vv_u32m2 __riscv_vsub_vv_u32m1
#define __riscv_vsub_vx_i32m2 __riscv_vsub_vx_i32m1
#define sgl_rvv_bilerp2_swar_w_m2 sgl_rvv_bilerp2_swar_w_m1
#define sgl_rvv_bilerp4_swar_w_m2 sgl_rvv_bilerp4_swar_w_m1
#define sgl_rvv_chan_m2 sgl_rvv_chan_m1
#define sgl_rvv_lerp_m2 sgl_rvv_lerp_m1
#define sgl_rvv_mip_view sgl_rvv_mip_view_m1
#define sgl_rvv_mip_view_ptr sgl_rvv_mip_view_ptr_m1
#define sgl_rvv_pick_lod sgl_rvv_pick_lod_m1
#define sgl_rvv_sample2d_bilinear_cr_m2 sgl_rvv_sample2d_bilinear_cr_m1
#define sgl_rvv_sample2d_bilinear_m2 sgl_rvv_sample2d_bilinear_m1
#define sgl_rvv_bilinear_rows_m2 sgl_rvv_bilinear_rows_m1
#define sgl_rvv_tap_trilinear_rows_m2 sgl_rvv_tap_trilinear_rows_m1
#define sgl_rvv_sample2d_aniso_rows_m2 sgl_rvv_sample2d_aniso_rows_m1
#define sgl_rvv_sample2d_cold_rows_m2 sgl_rvv_sample2d_cold_rows_m1
#define sgl_rvv_sample2d_depth_bilinear_m2 sgl_rvv_sample2d_depth_bilinear_m1
#define sgl_rvv_sample2d_m2 sgl_rvv_sample2d_m1
#define sgl_rvv_sample2d_nearest_cr_m2 sgl_rvv_sample2d_nearest_cr_m1
#define sgl_rvv_sample2d_nearest_m2 sgl_rvv_sample2d_nearest_m1
#define sgl_rvv_tap_trilinear_m2 sgl_rvv_tap_trilinear_m1
#define sgl_rvv_tex_gather_m2 sgl_rvv_tex_gather_m1
#define sgl_rvv_quad_gather_m2 sgl_rvv_quad_gather_m1
#define sgl_rvv_unpack_rgba_m2 sgl_rvv_unpack_rgba_m1
#define sgl_rvv_wrap01_m2 sgl_rvv_wrap01_m1
#define sgl_rvv_wrap_axis_m2 sgl_rvv_wrap_axis_m1
#define sgl_rvv_wrap_cr_m2 sgl_rvv_wrap_cr_m1
#define sgl_rvv_bilinear_index_m2 sgl_rvv_bilinear_index_m1
#define sgl_rvv_depth_gather_m2 sgl_rvv_depth_gather_m1
#define sgl_rvv_output_depth_m2 sgl_rvv_output_depth_m1
#define vfloat32m2_t vfloat32m1_t
#define vint32m2_t vint32m1_t
#define vuint32m2_t vuint32m1_t
#define SGL_SAMPLE_IS_M1 1
#include "sg_sample_rvv.inc"
#undef SGL_SAMPLE_IS_M1
#undef __riscv_vadd_vv_u32m2
#undef __riscv_vadd_vx_i32m2
#undef __riscv_vadd_vx_u32m2
#undef __riscv_vand_vx_u32m2
#if SGL_RVV_MASK_FIRST
#undef sgl_rvv_any_b16
#else
#undef __riscv_vcpop_m_b16
#endif
#undef __riscv_vfcvt_rtz_x_f_v_i32m2
#undef __riscv_vmflt_vv_f32m2_b16
#undef __riscv_vssub_vx_i32m2
#undef __riscv_vmerge_vvm_i32m2
#undef __riscv_vfadd_vf_f32m2
#undef __riscv_vfadd_vv_f32m2
#undef __riscv_vfcvt_f_x_v_f32m2
#undef __riscv_vfcvt_f_xu_v_f32m2
#undef __riscv_vfcvt_rtz_xu_f_v_u32m2
#undef __riscv_vfcvt_xu_f_v_u32m2
#undef __riscv_vfcvt_x_f_v_i32m2_rm
#undef __riscv_vfmacc_vf_f32m2
#undef __riscv_vfmacc_vv_f32m2
#undef __riscv_vfmax_vf_f32m2
#undef __riscv_vfmin_vf_f32m2
#undef __riscv_vfmin_vv_f32m2
#undef __riscv_vfrsub_vf_f32m2
#undef __riscv_vfmul_vf_f32m2
#undef __riscv_vfmv_f_s_f32m2_f32
#undef __riscv_vfmv_v_f_f32m2
#undef __riscv_vfsub_vf_f32m2
#undef __riscv_vfsub_vv_f32m2
#undef __riscv_vid_v_u32m2
#undef __riscv_vle32_v_f32m2
#undef __riscv_vle32_v_u32m2
#undef __riscv_vse32_v_f32m2
#undef __riscv_vluxei32_v_u32m2
#undef __riscv_vluxei32_v_f32m2
#undef __riscv_vmax_vx_i32m2
#undef __riscv_vmin_vx_i32m2
#undef __riscv_vmerge_vxm_i32m2
#undef __riscv_vmslt_vx_i32m2_b16
#undef __riscv_vmseq_vx_i32m2_b16
#undef __riscv_vminu_vx_u32m2
#undef __riscv_vmsne_vv_u32m2_b16
#undef __riscv_vmsne_vx_u32m2_b16
#undef __riscv_vmacc_vv_u32m2
#undef __riscv_vmul_vv_u32m2
#undef __riscv_vmul_vx_u32m2
#undef __riscv_vmv_x_s_u32m2_u32
#undef __riscv_vreinterpret_v_f32m2_u32m2
#undef __riscv_vreinterpret_v_i32m2_u32m2
#undef __riscv_vreinterpret_v_u32m2_f32m2
#undef __riscv_vreinterpret_v_u32m2_i32m2
#undef __riscv_vrsub_vx_u32m2
#undef __riscv_vslidedown_vx_f32m2
#undef __riscv_vsll_vx_u32m2
#undef __riscv_vsrl_vx_u32m2
#undef __riscv_vsub_vv_u32m2
#undef __riscv_vsub_vx_i32m2
#undef sgl_rvv_bilerp2_swar_w_m2
#undef sgl_rvv_bilerp4_swar_w_m2
#undef sgl_rvv_chan_m2
#undef sgl_rvv_lerp_m2
#undef sgl_rvv_mip_view
#undef sgl_rvv_mip_view_ptr
#undef sgl_rvv_pick_lod
#undef sgl_rvv_sample2d_bilinear_cr_m2
#undef sgl_rvv_sample2d_bilinear_m2
#undef sgl_rvv_bilinear_rows_m2
#undef sgl_rvv_tap_trilinear_rows_m2
#undef sgl_rvv_sample2d_aniso_rows_m2
#undef sgl_rvv_sample2d_cold_rows_m2
#undef sgl_rvv_sample2d_depth_bilinear_m2
#undef sgl_rvv_sample2d_m2
#undef sgl_rvv_sample2d_nearest_cr_m2
#undef sgl_rvv_sample2d_nearest_m2
#undef sgl_rvv_tap_trilinear_m2
#undef sgl_rvv_tex_gather_m2
#undef sgl_rvv_quad_gather_m2
#undef sgl_rvv_unpack_rgba_m2
#undef sgl_rvv_wrap01_m2
#undef sgl_rvv_wrap_axis_m2
#undef sgl_rvv_wrap_cr_m2
#undef sgl_rvv_bilinear_index_m2
#undef sgl_rvv_depth_gather_m2
#undef sgl_rvv_output_depth_m2
#undef vfloat32m2_t
#undef vint32m2_t
#undef vuint32m2_t
#endif
#endif /* SOFTGLES2_SG_SAMPLE_M1_DEFINED */
#elif defined(SGL_SAMPLE_CUBE_ONLY)
#undef SGL_SAMPLE_CUBE_ONLY
/* Unrolled face selection. The VM uses a row interface; specialized kernels
 * inline this body because a shared call regressed mixed-face QEMU batches. */
#ifndef SGL_CUBE_SAMPLE_FACE
#define SGL_CUBE_SAMPLE_FACE(S,U,V,M,N,I,R,G,B,A) \
    sgl_rvv_sample2d_m2(S,U,V,N,I,(S)->min_filter,(S)->wrap, \
                        (const sgl_uv_deriv *)0,R,G,B,A)
#define SGL_CUBE_SAMPLE_FACE_DEFAULT
#endif
#ifndef SGL_CUBE_COORD_SETUP
#define SGL_CUBE_COORD_SETUP(S,M,N)
#define SGL_CUBE_DIVIDE(NUM,DEN,N) __riscv_vfdiv_vv_f32m2(NUM,DEN,N)
#define SGL_CUBE_COORD_DEFAULT
#endif
#if defined(SGL_CUBE_SAMPLE_FACE_DEFAULT) && !defined(sgl_rvv_sample2d_m2)
#define SGL_CUBE_USE_FAST_PATH 1
/* Out-of-line face samplers used only on mixed-face batches so GCC never
 * inlines 6 copies of sgl_rvv_sample2d_m2 with 26 live vector registers. */
static __attribute__((noinline)) void sgl_cube_face_rows_rgba_m2(
        const sgl_tex *src, const float *uv, float *rgba, size_t vl, float inv255)
{
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_m2(src, u, v, vl, inv255, src->min_filter, src->wrap,
                        (const sgl_uv_deriv *)0, &r, &g, &b, &a);
    __riscv_vse32_v_f32m2(rgba, r, vl);
    __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, vl);
    __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, vl);
    __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, vl);
}

static __attribute__((noinline)) void sgl_cube_face_rows_rgb_m2(
        const sgl_tex *src, const float *uv, float *rgb, size_t vl, float inv255)
{
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b;
    sgl_rvv_sample2d_m2(src, u, v, vl, inv255, src->min_filter, src->wrap,
                        (const sgl_uv_deriv *)0, &r, &g, &b, (vfloat32m2_t *)0);
    __riscv_vse32_v_f32m2(rgb, r, vl);
    __riscv_vse32_v_f32m2(rgb + SGL_SIMT_LANES, g, vl);
    __riscv_vse32_v_f32m2(rgb + 2 * SGL_SIMT_LANES, b, vl);
}

/* Store face masks in compact byte buffers and accumulate directly into rgba[]
 * so zero vector or mask registers stay live across out-of-line face calls. */
static __attribute__((noinline)) void sgl_cube_faces_mixed_rows_m2(
        const sgl_tex *cube, const float *xyz, float *rgba, size_t vl,
        float inv255, int need_alpha)
{
    static const struct { uint8_t ma, sc, sc_neg, tc, tc_neg; } ftab[6] = {
        { 0, 2, 1, 1, 1 },
        { 0, 2, 0, 1, 1 },
        { 1, 0, 0, 2, 0 },
        { 1, 0, 0, 2, 1 },
        { 2, 0, 0, 1, 1 },
        { 2, 0, 1, 1, 1 },
    };
    uint8_t mb[6][(SGL_SIMT_LANES + 7) / 8];
    uint8_t active_faces = 0;
    {
        vfloat32m2_t dx = __riscv_vle32_v_f32m2(xyz, vl);
        vfloat32m2_t dy = __riscv_vle32_v_f32m2(xyz + SGL_SIMT_LANES, vl);
        vfloat32m2_t dz = __riscv_vle32_v_f32m2(xyz + 2 * SGL_SIMT_LANES, vl);
        vfloat32m2_t ax = __riscv_vfabs_v_f32m2(dx, vl);
        vfloat32m2_t ay = __riscv_vfabs_v_f32m2(dy, vl);
        vfloat32m2_t az = __riscv_vfabs_v_f32m2(dz, vl);
        vbool16_t x_dom = __riscv_vmand_mm_b16(
            __riscv_vmfge_vv_f32m2_b16(ax, ay, vl),
            __riscv_vmfge_vv_f32m2_b16(ax, az, vl), vl);
        vbool16_t y_dom = __riscv_vmand_mm_b16(
            __riscv_vmnot_m_b16(x_dom, vl),
            __riscv_vmfge_vv_f32m2_b16(ay, az, vl), vl);
        vbool16_t z_dom = __riscv_vmnot_m_b16(__riscv_vmor_mm_b16(x_dom, y_dom, vl), vl);
        vbool16_t m;
#define SGL_SAVE_FMASK(IDX, COND) do { \
        m = (COND); \
        if (sgl_rvv_any_b16(m, vl)) { \
            active_faces |= (uint8_t)(1u << (IDX)); \
            __riscv_vsm_v_b16(mb[(IDX)], m, vl); \
        } \
    } while (0)
        SGL_SAVE_FMASK(0, __riscv_vmand_mm_b16(x_dom, __riscv_vmfge_vf_f32m2_b16(dx, 0.f, vl), vl));
        SGL_SAVE_FMASK(1, __riscv_vmand_mm_b16(x_dom, __riscv_vmflt_vf_f32m2_b16(dx, 0.f, vl), vl));
        SGL_SAVE_FMASK(2, __riscv_vmand_mm_b16(y_dom, __riscv_vmfge_vf_f32m2_b16(dy, 0.f, vl), vl));
        SGL_SAVE_FMASK(3, __riscv_vmand_mm_b16(y_dom, __riscv_vmflt_vf_f32m2_b16(dy, 0.f, vl), vl));
        SGL_SAVE_FMASK(4, __riscv_vmand_mm_b16(z_dom, __riscv_vmfge_vf_f32m2_b16(dz, 0.f, vl), vl));
        SGL_SAVE_FMASK(5, __riscv_vmand_mm_b16(z_dom, __riscv_vmflt_vf_f32m2_b16(dz, 0.f, vl), vl));
#undef SGL_SAVE_FMASK
    }
    {
        vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
        __riscv_vse32_v_f32m2(rgba, z0, vl);
        __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, z0, vl);
        __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, z0, vl);
        if (need_alpha)
            __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, __riscv_vfmv_v_f_f32m2(1.f, vl), vl);
    }

    int nch = need_alpha ? 4 : 3;
    for (int face = 0; face < 6; ++face) {
        if (!(active_faces & (1u << face))) continue;
        const sgl_tex *src = (cube->is_cube && cube->cube_faces[face]) ? cube->cube_faces[face] : cube;
        if (!src || !src->texels) continue; /* rgba already initialized to {0,0,0,1} */
        float uv[2 * SGL_SIMT_LANES], out[4 * SGL_SIMT_LANES];
        {
            vfloat32m2_t ma = __riscv_vfabs_v_f32m2(__riscv_vle32_v_f32m2(xyz + ftab[face].ma * SGL_SIMT_LANES, vl), vl);
            ma = __riscv_vmerge_vvm_f32m2(ma, __riscv_vfmv_v_f_f32m2(1.f, vl), __riscv_vmfeq_vf_f32m2_b16(ma, 0.f, vl), vl);
            vfloat32m2_t sc = __riscv_vle32_v_f32m2(xyz + ftab[face].sc * SGL_SIMT_LANES, vl);
            if (ftab[face].sc_neg) sc = __riscv_vfneg_v_f32m2(sc, vl);
            vfloat32m2_t tc = __riscv_vle32_v_f32m2(xyz + ftab[face].tc * SGL_SIMT_LANES, vl);
            if (ftab[face].tc_neg) tc = __riscv_vfneg_v_f32m2(tc, vl);
            __riscv_vse32_v_f32m2(uv, __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfdiv_vv_f32m2(sc, ma, vl), 0.5f, vl), 0.5f, vl), vl);
            __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfdiv_vv_f32m2(tc, ma, vl), 0.5f, vl), 0.5f, vl), vl);
        }
        if (need_alpha) sgl_cube_face_rows_rgba_m2(src, uv, out, vl, inv255);
        else            sgl_cube_face_rows_rgb_m2(src, uv, out, vl, inv255);
        vbool16_t fm = __riscv_vlm_v_b16(mb[face], vl);
        for (int c = 0; c < nch; ++c) {
            vfloat32m2_t dst = __riscv_vle32_v_f32m2(rgba + c * SGL_SIMT_LANES, vl);
            vfloat32m2_t fv  = __riscv_vle32_v_f32m2(out + c * SGL_SIMT_LANES, vl);
            __riscv_vse32_v_f32m2(rgba + c * SGL_SIMT_LANES, __riscv_vmerge_vvm_f32m2(dst, fv, fm, vl), vl);
        }
    }
}
#endif

SGL_RVV_ALWAYS_INLINE void sgl_cube_faces_m2(const sgl_tex *cube,
        vfloat32m2_t dx, vfloat32m2_t dy, vfloat32m2_t dz, size_t vl, float inv255,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.f, vl);
    *tr = *tg = *tb = z;
    if (ta) *ta = one;
    if (!cube) return;

    vfloat32m2_t ax = __riscv_vfabs_v_f32m2(dx, vl);
    vfloat32m2_t ay = __riscv_vfabs_v_f32m2(dy, vl);
    vfloat32m2_t az = __riscv_vfabs_v_f32m2(dz, vl);
    vbool16_t x_dom = __riscv_vmand_mm_b16(
        __riscv_vmfge_vv_f32m2_b16(ax, ay, vl),
        __riscv_vmfge_vv_f32m2_b16(ax, az, vl), vl);
    vbool16_t y_dom = __riscv_vmand_mm_b16(
        __riscv_vmnot_m_b16(x_dom, vl),
        __riscv_vmfge_vv_f32m2_b16(ay, az, vl), vl);
    vbool16_t z_dom = __riscv_vmnot_m_b16(__riscv_vmor_mm_b16(x_dom, y_dom, vl), vl);

    vbool16_t m0 = __riscv_vmand_mm_b16(x_dom, __riscv_vmfge_vf_f32m2_b16(dx, 0.f, vl), vl);
    vbool16_t m1 = __riscv_vmand_mm_b16(x_dom, __riscv_vmflt_vf_f32m2_b16(dx, 0.f, vl), vl);
    vbool16_t m2 = __riscv_vmand_mm_b16(y_dom, __riscv_vmfge_vf_f32m2_b16(dy, 0.f, vl), vl);
    vbool16_t m3 = __riscv_vmand_mm_b16(y_dom, __riscv_vmflt_vf_f32m2_b16(dy, 0.f, vl), vl);
    vbool16_t m4 = __riscv_vmand_mm_b16(z_dom, __riscv_vmfge_vf_f32m2_b16(dz, 0.f, vl), vl);
    vbool16_t m5 = __riscv_vmand_mm_b16(z_dom, __riscv_vmflt_vf_f32m2_b16(dz, 0.f, vl), vl);

#ifdef SGL_CUBE_USE_FAST_PATH
    /* Fast path: all vl lanes hit a single cube face (common case). */
    {
        const sgl_tex *_one_src = 0;
        vfloat32m2_t _one_ma = one, _one_sc = z, _one_tc = z;
        int _one_face = -1;
        size_t _c;
        if ((_c = __riscv_vcpop_m_b16(m0, vl)) != 0) {
            if (_c == vl) { _one_face = 0; _one_ma = ax; _one_sc = __riscv_vfneg_v_f32m2(dz, vl); _one_tc = __riscv_vfneg_v_f32m2(dy, vl); }
        } else if ((_c = __riscv_vcpop_m_b16(m1, vl)) != 0) {
            if (_c == vl) { _one_face = 1; _one_ma = ax; _one_sc = dz; _one_tc = __riscv_vfneg_v_f32m2(dy, vl); }
        } else if ((_c = __riscv_vcpop_m_b16(m2, vl)) != 0) {
            if (_c == vl) { _one_face = 2; _one_ma = ay; _one_sc = dx; _one_tc = dz; }
        } else if ((_c = __riscv_vcpop_m_b16(m3, vl)) != 0) {
            if (_c == vl) { _one_face = 3; _one_ma = ay; _one_sc = dx; _one_tc = __riscv_vfneg_v_f32m2(dz, vl); }
        } else if ((_c = __riscv_vcpop_m_b16(m4, vl)) != 0) {
            if (_c == vl) { _one_face = 4; _one_ma = az; _one_sc = dx; _one_tc = __riscv_vfneg_v_f32m2(dy, vl); }
        } else if ((_c = __riscv_vcpop_m_b16(m5, vl)) != 0) {
            if (_c == vl) { _one_face = 5; _one_ma = az; _one_sc = __riscv_vfneg_v_f32m2(dx, vl); _one_tc = __riscv_vfneg_v_f32m2(dy, vl); }
        }
        if (_one_face >= 0) {
            _one_src = (cube->is_cube && cube->cube_faces[_one_face])
                ? cube->cube_faces[_one_face] : cube;
            if (_one_src && _one_src->texels) {
                _one_ma = __riscv_vmerge_vvm_f32m2(_one_ma, one, __riscv_vmfeq_vf_f32m2_b16(_one_ma, 0.f, vl), vl);
                vfloat32m2_t _u = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfdiv_vv_f32m2(_one_sc, _one_ma, vl), 0.5f, vl), 0.5f, vl);
                vfloat32m2_t _v = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfdiv_vv_f32m2(_one_tc, _one_ma, vl), 0.5f, vl), 0.5f, vl);
                sgl_rvv_sample2d_m2(_one_src, _u, _v, vl, inv255, _one_src->min_filter, _one_src->wrap,
                                    (const sgl_uv_deriv *)0, tr, tg, tb, ta);
            }
            return;
        }
    }
    /* Mixed-face fallback: out-of-line so callers stay compact and spill-free. */
    {
        float _xyz[3 * SGL_SIMT_LANES], _rgba[4 * SGL_SIMT_LANES];
        __riscv_vse32_v_f32m2(_xyz, dx, vl);
        __riscv_vse32_v_f32m2(_xyz + SGL_SIMT_LANES, dy, vl);
        __riscv_vse32_v_f32m2(_xyz + 2 * SGL_SIMT_LANES, dz, vl);
        sgl_cube_faces_mixed_rows_m2(cube, _xyz, _rgba, vl, inv255, ta != 0);
        *tr = __riscv_vle32_v_f32m2(_rgba, vl);
        *tg = __riscv_vle32_v_f32m2(_rgba + SGL_SIMT_LANES, vl);
        *tb = __riscv_vle32_v_f32m2(_rgba + 2 * SGL_SIMT_LANES, vl);
        if (ta) *ta = __riscv_vle32_v_f32m2(_rgba + 3 * SGL_SIMT_LANES, vl);
    }
#else
    /* Custom sampler path (grouped cube fetch/active): stage xyz, face masks,
     * and accumulated RGBA in small stack buffers across the 6 face calls so
     * zero vector or mask registers spill around SGL_CUBE_SAMPLE_FACE. */
    {
        static const struct { uint8_t ma, sc, sc_neg, tc, tc_neg; } _ftab[6] = {
            { 0, 2, 1, 1, 1 },
            { 0, 2, 0, 1, 1 },
            { 1, 0, 0, 2, 0 },
            { 1, 0, 0, 2, 1 },
            { 2, 0, 0, 1, 1 },
            { 2, 0, 1, 1, 1 },
        };
        float _xyz[3 * SGL_SIMT_LANES], _acc[4 * SGL_SIMT_LANES];
        uint8_t _mb[6][(SGL_SIMT_LANES + 7) / 8];
        uint8_t _act = 0;
        __riscv_vse32_v_f32m2(_xyz, dx, vl);
        __riscv_vse32_v_f32m2(_xyz + SGL_SIMT_LANES, dy, vl);
        __riscv_vse32_v_f32m2(_xyz + 2 * SGL_SIMT_LANES, dz, vl);
        __riscv_vse32_v_f32m2(_acc, z, vl);
        __riscv_vse32_v_f32m2(_acc + SGL_SIMT_LANES, z, vl);
        __riscv_vse32_v_f32m2(_acc + 2 * SGL_SIMT_LANES, z, vl);
        if (ta) __riscv_vse32_v_f32m2(_acc + 3 * SGL_SIMT_LANES, one, vl);
#define SGL_SAVE_CM(IDX, M) do { \
        if (sgl_rvv_any_b16((M), vl)) { _act |= (uint8_t)(1u << (IDX)); __riscv_vsm_v_b16(_mb[(IDX)], (M), vl); } \
    } while (0)
        SGL_SAVE_CM(0, m0); SGL_SAVE_CM(1, m1); SGL_SAVE_CM(2, m2);
        SGL_SAVE_CM(3, m3); SGL_SAVE_CM(4, m4); SGL_SAVE_CM(5, m5);
#undef SGL_SAVE_CM
        for (int _f = 0; _f < 6; ++_f) {
            if (!(_act & (1u << _f))) continue;
            const sgl_tex *_src = (cube->is_cube && cube->cube_faces[_f]) ? cube->cube_faces[_f] : cube;
            if (!_src || !_src->texels) continue;
            vbool16_t _fm = __riscv_vlm_v_b16(_mb[_f], vl);
            vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, vl);
            vfloat32m2_t _ma = __riscv_vfabs_v_f32m2(__riscv_vle32_v_f32m2(_xyz + _ftab[_f].ma * SGL_SIMT_LANES, vl), vl);
            _ma = __riscv_vmerge_vvm_f32m2(_ma, __riscv_vfmv_v_f_f32m2(1.f, vl), __riscv_vmfeq_vf_f32m2_b16(_ma, 0.f, vl), vl);
            vfloat32m2_t _sc = __riscv_vle32_v_f32m2(_xyz + _ftab[_f].sc * SGL_SIMT_LANES, vl);
            if (_ftab[_f].sc_neg) _sc = __riscv_vfneg_v_f32m2(_sc, vl);
            vfloat32m2_t _tc = __riscv_vle32_v_f32m2(_xyz + _ftab[_f].tc * SGL_SIMT_LANES, vl);
            if (_ftab[_f].tc_neg) _tc = __riscv_vfneg_v_f32m2(_tc, vl);
            (void)z;
            SGL_CUBE_COORD_SETUP(_src, _fm, vl)
            vfloat32m2_t _u = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(SGL_CUBE_DIVIDE(_sc, _ma, vl), 0.5f, vl), 0.5f, vl);
            vfloat32m2_t _v = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(SGL_CUBE_DIVIDE(_tc, _ma, vl), 0.5f, vl), 0.5f, vl);
            vfloat32m2_t _fr, _fg, _fb, _fa;
            SGL_CUBE_SAMPLE_FACE(_src, _u, _v, _fm, vl, inv255, &_fr, &_fg, &_fb, &_fa);
            _fm = __riscv_vlm_v_b16(_mb[_f], vl);
            __riscv_vse32_v_f32m2(_acc, __riscv_vmerge_vvm_f32m2(__riscv_vle32_v_f32m2(_acc, vl), _fr, _fm, vl), vl);
            __riscv_vse32_v_f32m2(_acc + SGL_SIMT_LANES, __riscv_vmerge_vvm_f32m2(__riscv_vle32_v_f32m2(_acc + SGL_SIMT_LANES, vl), _fg, _fm, vl), vl);
            __riscv_vse32_v_f32m2(_acc + 2 * SGL_SIMT_LANES, __riscv_vmerge_vvm_f32m2(__riscv_vle32_v_f32m2(_acc + 2 * SGL_SIMT_LANES, vl), _fb, _fm, vl), vl);
            if (ta) __riscv_vse32_v_f32m2(_acc + 3 * SGL_SIMT_LANES, __riscv_vmerge_vvm_f32m2(__riscv_vle32_v_f32m2(_acc + 3 * SGL_SIMT_LANES, vl), _fa, _fm, vl), vl);
        }
        *tr = __riscv_vle32_v_f32m2(_acc, vl);
        *tg = __riscv_vle32_v_f32m2(_acc + SGL_SIMT_LANES, vl);
        *tb = __riscv_vle32_v_f32m2(_acc + 2 * SGL_SIMT_LANES, vl);
        if (ta) *ta = __riscv_vle32_v_f32m2(_acc + 3 * SGL_SIMT_LANES, vl);
    }
#endif
}
#ifdef SGL_CUBE_USE_FAST_PATH
#undef SGL_CUBE_USE_FAST_PATH
#endif
#ifdef SGL_CUBE_SAMPLE_FACE_DEFAULT
#undef SGL_CUBE_SAMPLE_FACE_DEFAULT
#undef SGL_CUBE_SAMPLE_FACE
#endif
#ifdef SGL_CUBE_COORD_DEFAULT
#undef SGL_CUBE_COORD_DEFAULT
#undef SGL_CUBE_COORD_SETUP
#undef SGL_CUBE_DIVIDE
#endif
#else /* !SGL_SAMPLE_CUBE_ONLY: 2D sampler path */
#ifdef SGL_SAMPLE_IS_M1
#define SGL_SMPL_FN(base) sgl_rvv_##base##_m1
#else
#define SGL_SMPL_FN(base) sgl_rvv_##base##_m2
#endif
SGL_RVV_ALWAYS_INLINE vuint32m2_t sgl_rvv_tex_gather_m2(const sgl_tex *t, vuint32m2_t xi,
                                                vuint32m2_t yi, size_t vl)
{
    if (t->microtile) {
        size_t sh = (size_t)sgl_ctz32((uint32_t)t->w);
        vuint32m2_t r = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(yi, ~3u, vl), sh + 2, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(yi, 3u, vl), 4, vl), vl);
        vuint32m2_t c = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(xi, ~3u, vl), 4, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(xi, 3u, vl), 2, vl), vl);
        return __riscv_vluxei32_v_u32m2(t->texels, __riscv_vadd_vv_u32m2(r, c, vl), vl);
    }
#if !defined(SGL_SAMPLE_IS_M1) && (defined(SGL_GATHER_RUNTIME_TOGGLE) || (SGL_SIMT_LANES > 16))
    /* At VLEN 128/256 (<=16 lanes), the coherence check adds +42 integer/mask
     * helper ops per sampler and rarely fires on 3D perspective triangles. */
    if (sgl_rvv_coherent_gather_enabled) {
        uint32_t yi0 = __riscv_vmv_x_s_u32m2_u32(yi);
        if (!sgl_rvv_any_b16(__riscv_vmsne_vx_u32m2_b16(yi, yi0, vl), vl)) {  /* one row */
            uint32_t xi0 = __riscv_vmv_x_s_u32m2_u32(xi);
            vuint32m2_t unit = __riscv_vadd_vx_u32m2(__riscv_vid_v_u32m2(vl), xi0, vl);
            if (!sgl_rvv_any_b16(__riscv_vmsne_vv_u32m2_b16(xi, unit, vl), vl))  /* unit ramp */
                return __riscv_vle32_v_u32m2(t->texels + (size_t)yi0 * (size_t)t->w + xi0, vl);
        }
    }
#endif
    uint32_t tw = (uint32_t)t->w;
    vuint32m2_t row = ((tw & (tw - 1u)) == 0u && tw != 0u)
        ? __riscv_vsll_vx_u32m2(yi, (size_t)sgl_ctz32(tw), vl)
        : __riscv_vmul_vx_u32m2(yi, tw, vl);
    vuint32m2_t idx = __riscv_vadd_vv_u32m2(row, xi, vl);
    return __riscv_vluxei32_v_u32m2(t->texels, __riscv_vsll_vx_u32m2(idx, 2, vl), vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_unpack_rgba_m2(vuint32m2_t p, size_t vl, float inv255,
                                          vfloat32m2_t *r, vfloat32m2_t *g,
                                          vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (r) *r = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(p, 0xFFu, vl), vl), inv255, vl);
    if (g) *g = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p, 8, vl), 0xFFu, vl), vl), inv255, vl);
    if (b) *b = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p, 16, vl), 0xFFu, vl), vl), inv255, vl);
    if (a) *a = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(p, 24, vl), vl), inv255, vl);
}

/* Four bilinear corners share two row offsets and two column offsets. Classify
 * coherence once for the footprint instead of repeating it for every corner. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_quad_gather_m2(const sgl_tex *t,
        vuint32m2_t x0,vuint32m2_t x1,vuint32m2_t y0,vuint32m2_t y1,size_t vl,
        vuint32m2_t *p00,vuint32m2_t *p10,vuint32m2_t *p01,vuint32m2_t *p11)
{
#ifdef SGL_SAMPLER_REUSE_REFERENCE
    *p00=sgl_rvv_tex_gather_m2(t,x0,y0,vl);
    *p10=sgl_rvv_tex_gather_m2(t,x1,y0,vl);
    *p01=sgl_rvv_tex_gather_m2(t,x0,y1,vl);
    *p11=sgl_rvv_tex_gather_m2(t,x1,y1,vl);
#else
#if !defined(SGL_SAMPLE_IS_M1) && (SGL_SIMT_LANES > 16)
    if(sgl_rvv_coherent_gather_enabled && !t->microtile) {
        uint32_t a=__riscv_vmv_x_s_u32m2_u32(y0);
        if(!sgl_rvv_any_b16(__riscv_vmsne_vx_u32m2_b16(y0,a,vl),vl)) {
            uint32_t b=__riscv_vmv_x_s_u32m2_u32(y1);
            if(!sgl_rvv_any_b16(__riscv_vmsne_vx_u32m2_b16(y1,b,vl),vl)) {
                uint32_t c=__riscv_vmv_x_s_u32m2_u32(x0),d=__riscv_vmv_x_s_u32m2_u32(x1);
                vuint32m2_t lane=__riscv_vid_v_u32m2(vl);
                if(!sgl_rvv_any_b16(__riscv_vmsne_vv_u32m2_b16(x0,__riscv_vadd_vx_u32m2(lane,c,vl),vl),vl)&&
                   !sgl_rvv_any_b16(__riscv_vmsne_vv_u32m2_b16(x1,__riscv_vadd_vx_u32m2(lane,d,vl),vl),vl)) {
                    const uint32_t *r0=t->texels+(size_t)a*t->w,*r1=t->texels+(size_t)b*t->w;
                    *p00=__riscv_vle32_v_u32m2(r0+c,vl);*p10=__riscv_vle32_v_u32m2(r0+d,vl);
                    *p01=__riscv_vle32_v_u32m2(r1+c,vl);*p11=__riscv_vle32_v_u32m2(r1+d,vl);
                    return;
                }
            }
        }
    }
#endif
    vuint32m2_t r0,r1;
    if (t->microtile) {
        size_t sh = (size_t)sgl_ctz32((uint32_t)t->w);
        r0 = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(y0, ~3u, vl), sh + 2, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(y0, 3u, vl), 4, vl), vl);
        r1 = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(y1, ~3u, vl), sh + 2, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(y1, 3u, vl), 4, vl), vl);
        x0 = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(x0, ~3u, vl), 4, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(x0, 3u, vl), 2, vl), vl);
        x1 = __riscv_vadd_vv_u32m2(
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(x1, ~3u, vl), 4, vl),
            __riscv_vsll_vx_u32m2(__riscv_vand_vx_u32m2(x1, 3u, vl), 2, vl), vl);
    } else {
        uint32_t stride=(uint32_t)t->w*4u;
        if ((stride & (stride - 1u)) == 0u && stride != 0u) {
            size_t sh = (size_t)sgl_ctz32(stride);
            r0=__riscv_vsll_vx_u32m2(y0,sh,vl); r1=__riscv_vsll_vx_u32m2(y1,sh,vl);
        } else {
            r0=__riscv_vmul_vx_u32m2(y0,stride,vl); r1=__riscv_vmul_vx_u32m2(y1,stride,vl);
        }
        x0=__riscv_vsll_vx_u32m2(x0,2,vl);x1=__riscv_vsll_vx_u32m2(x1,2,vl);
    }
    *p00=__riscv_vluxei32_v_u32m2(t->texels,__riscv_vadd_vv_u32m2(r0,x0,vl),vl);
    *p10=__riscv_vluxei32_v_u32m2(t->texels,__riscv_vadd_vv_u32m2(r0,x1,vl),vl);
    *p01=__riscv_vluxei32_v_u32m2(t->texels,__riscv_vadd_vv_u32m2(r1,x0,vl),vl);
    *p11=__riscv_vluxei32_v_u32m2(t->texels,__riscv_vadd_vv_u32m2(r1,x1,vl),vl);
#endif
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_lerp_m2(vfloat32m2_t a, vfloat32m2_t b, vfloat32m2_t d, size_t vl)
{
    return __riscv_vfmacc_vv_f32m2(a, d, __riscv_vfsub_vv_f32m2(b, a, vl), vl);
}

/* Extract one RGBA8 channel from a packed texel word as a normalised float.
 * `shift` is the byte position (0/8/16/24); bit-identical to sgl_rvv_unpack_rgba_m2
 * for the corresponding channel (alpha is the top byte, needs no mask). Used by
 * the per-channel bilinear path so only one channel of the 4 corners is live at a
 * time. `shift` is always a compile-time constant at the call site, so the branch
 * and the no-op srl fold away. */
SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_chan_m2(vuint32m2_t p, int shift, float inv255, size_t vl)
{
    vuint32m2_t b = shift ? __riscv_vsrl_vx_u32m2(p, (size_t)shift, vl) : p;
    if (shift != 24) b = __riscv_vand_vx_u32m2(b, 0xFFu, vl);
    return __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(b, vl), inv255, vl);
}

#ifndef SGL_WRAP_HAS_MIRROR
#define SGL_WRAP_HAS_MIRROR(w) \
    (((w) & SGL_WRAP_EXPLICIT) && \
     ((((w) & 3) == (SGL_WRAP_MIRROR - SGL_WRAP_CLAMP)) || \
      ((((w) >> 2) & 3) == (SGL_WRAP_MIRROR - SGL_WRAP_CLAMP))))
#endif

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_wrap_axis_m2(vfloat32m2_t x, size_t vl, int mode)
{
    if (mode != SGL_WRAP_CLAMP) {
        if (mode == SGL_WRAP_MIRROR) x = __riscv_vfmul_vf_f32m2(x, 0.5f, vl);
        vint32m2_t whole = sgl_vfloor_i32m2(x, vl);
        x = __riscv_vfsub_vv_f32m2(x, __riscv_vfcvt_f_x_v_f32m2(whole, vl), vl);
        if (mode == SGL_WRAP_MIRROR) {
            x = __riscv_vfmul_vf_f32m2(x, 2.f, vl);
            x = __riscv_vfmin_vv_f32m2(x, __riscv_vfrsub_vf_f32m2(x, 2.f, vl), vl);
        }
    }
    return __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(x, 0.f, vl), 1.f, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_wrap_cr_m2(vfloat32m2_t x, size_t vl, int repeat)
{
    if (repeat) {
        vint32m2_t whole = sgl_vfloor_i32m2(x, vl);
        x = __riscv_vfsub_vv_f32m2(x, __riscv_vfcvt_f_x_v_f32m2(whole, vl), vl);
    }
    return __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(x, 0.f, vl), 1.f, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_wrap01_m2(vfloat32m2_t *u, vfloat32m2_t *v, size_t vl, int wrap)
{
    *u = sgl_rvv_wrap_axis_m2(*u, vl, sgl_wrap_axis(wrap, 0));
    *v = sgl_rvv_wrap_axis_m2(*v, vl, sgl_wrap_axis(wrap, 2));
}

SGL_RVV_ALWAYS_INLINE vint32m2_t sgl_rvv_bilinear_index_m2(vint32m2_t x, int n, int repeat,
                                                           int upper, size_t vl)
{
    if (repeat) {
        if (upper) return __riscv_vmerge_vxm_i32m2(x, 0, __riscv_vmseq_vx_i32m2_b16(x, n, vl), vl);
        return __riscv_vmerge_vxm_i32m2(x, n - 1, __riscv_vmslt_vx_i32m2_b16(x, 0, vl), vl);
    }
    return upper ? __riscv_vmin_vx_i32m2(x, n - 1, vl) : __riscv_vmax_vx_i32m2(x, 0, vl);
}

SGL_RVV_ALWAYS_INLINE vfloat32m2_t sgl_rvv_depth_gather_m2(const sgl_tex *tex,
                                                             vuint32m2_t x, vuint32m2_t y, size_t vl)
{
    y = __riscv_vrsub_vx_u32m2(y, (uint32_t)(tex->h - 1), vl);
    vuint32m2_t i = __riscv_vadd_vv_u32m2(__riscv_vmul_vx_u32m2(y, (uint32_t)tex->w, vl), x, vl);
    return __riscv_vluxei32_v_f32m2(sgl_texture_depth(tex), __riscv_vsll_vx_u32m2(i, 2, vl), vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_output_depth_m2(vfloat32m2_t d, size_t vl,
                                                       vfloat32m2_t *r, vfloat32m2_t *g,
                                                       vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (r) *r = d;
    if (g) *g = d;
    if (b) *b = d;
    if (a) *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
}

/* Shared CLAMP/REPEAT nearest texel gather (returns packed RGBA8 word). */
SGL_RVV_ALWAYS_INLINE vuint32m2_t SGL_SMPL_FN(nearest_cr_word)(
        const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v, size_t vl, int wrap)
{
    u = sgl_rvv_wrap_cr_m2(u, vl, sgl_wrap_axis(wrap, 0) == SGL_WRAP_REPEAT);
#ifdef SGL_SAMPLE_IS_M1
    vuint32m2_t xi = __riscv_vminu_vx_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), vl),
        (uint32_t)(tex->w - 1), vl);
#else
    vuint32m2_t xi = __riscv_vminu_vv_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), vl),
        __riscv_vmv_v_x_u32m2((uint32_t)(tex->w - 1), vl), vl);
#endif
    if (tex->h == 1)
        return __riscv_vluxei32_v_u32m2(tex->texels, __riscv_vsll_vx_u32m2(xi, 2, vl), vl);
    v = sgl_rvv_wrap_cr_m2(v, vl, sgl_wrap_axis(wrap, 2) == SGL_WRAP_REPEAT);
#ifdef SGL_SAMPLE_IS_M1
    vuint32m2_t yi = __riscv_vminu_vx_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(v, (float)tex->h, vl), vl),
        (uint32_t)(tex->h - 1), vl);
#else
    vuint32m2_t yi = __riscv_vminu_vv_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(v, (float)tex->h, vl), vl),
        __riscv_vmv_v_x_u32m2((uint32_t)(tex->h - 1), vl), vl);
#endif
    return sgl_rvv_tex_gather_m2(tex, xi, yi, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_nearest_cr_m2(const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v,
                                                          size_t vl, float inv255, int wrap,
                                                          vfloat32m2_t *tr, vfloat32m2_t *tg,
                                                          vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    vuint32m2_t word = SGL_SMPL_FN(nearest_cr_word)(tex, u, v, vl, wrap);
    sgl_rvv_unpack_rgba_m2(word, vl, inv255, tr, tg, tb, ta);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_nearest_m2(const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v,
                                                       size_t vl, float inv255, int wrap,
                                                       vfloat32m2_t *tr, vfloat32m2_t *tg,
                                                       vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    sgl_rvv_wrap01_m2(&u, &v, vl, wrap);
    vuint32m2_t xi = __riscv_vminu_vx_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), vl),
        (uint32_t)(tex->w - 1), vl);
    vuint32m2_t yi = __riscv_vminu_vx_u32m2(
        __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(v, (float)tex->h, vl), vl),
        (uint32_t)(tex->h - 1), vl);
    if (tex->is_depth) {
        vfloat32m2_t d = tex->is_depth == SGL_TEX_DEPTH_FLOAT ? sgl_rvv_depth_gather_m2(tex, xi, yi, vl) :
            __riscv_vreinterpret_v_u32m2_f32m2(sgl_rvv_tex_gather_m2(tex, xi, yi, vl));
        sgl_rvv_output_depth_m2(d, vl, tr, tg, tb, ta);
        return;
    }
    vuint32m2_t word = sgl_rvv_tex_gather_m2(tex, xi, yi, vl);
    sgl_rvv_unpack_rgba_m2(word, vl, inv255, tr, tg, tb, ta);
}

/* Dedicated float-depth bilinear helper so color bilinear paths never inline
 * depth_gather + float-depth branches at every mip/aniso call site. Kept
 * always_inline so callers stay leaf functions (no caller-saved RVV spills). */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_depth_bilinear_m2(
        const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v, size_t vl, int wrap,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    const int repeat_s = (wrap & SGL_WRAP_EXPLICIT) && sgl_wrap_axis(wrap, 0) == SGL_WRAP_REPEAT;
    const int repeat_t = (wrap & SGL_WRAP_EXPLICIT) && sgl_wrap_axis(wrap, 2) == SGL_WRAP_REPEAT;
    sgl_rvv_wrap01_m2(&u, &v, vl, wrap);
    vfloat32m2_t fx = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), 0.5f, vl);
    vfloat32m2_t fy = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(v, (float)tex->h, vl), 0.5f, vl);
    vint32m2_t x0 = sgl_vfloor_i32m2(fx, vl);
    vint32m2_t y0 = sgl_vfloor_i32m2(fy, vl);
    vfloat32m2_t dx = __riscv_vfsub_vv_f32m2(fx, __riscv_vfcvt_f_x_v_f32m2(x0, vl), vl);
    vfloat32m2_t dy = __riscv_vfsub_vv_f32m2(fy, __riscv_vfcvt_f_x_v_f32m2(y0, vl), vl);
    vint32m2_t x1 = sgl_rvv_bilinear_index_m2(__riscv_vadd_vx_i32m2(x0, 1, vl), tex->w, repeat_s, 1, vl);
    vint32m2_t y1 = sgl_rvv_bilinear_index_m2(__riscv_vadd_vx_i32m2(y0, 1, vl), tex->h, repeat_t, 1, vl);
    x0 = sgl_rvv_bilinear_index_m2(x0, tex->w, repeat_s, 0, vl);
    y0 = sgl_rvv_bilinear_index_m2(y0, tex->h, repeat_t, 0, vl);
    vuint32m2_t x0u = __riscv_vreinterpret_v_i32m2_u32m2(x0), x1u = __riscv_vreinterpret_v_i32m2_u32m2(x1);
    vuint32m2_t y0u = __riscv_vreinterpret_v_i32m2_u32m2(y0), y1u = __riscv_vreinterpret_v_i32m2_u32m2(y1);
    vfloat32m2_t d00 = sgl_rvv_depth_gather_m2(tex, x0u, y0u, vl);
    vfloat32m2_t d10 = sgl_rvv_depth_gather_m2(tex, x1u, y0u, vl);
    vfloat32m2_t d01 = sgl_rvv_depth_gather_m2(tex, x0u, y1u, vl);
    vfloat32m2_t d11 = sgl_rvv_depth_gather_m2(tex, x1u, y1u, vl);
    vfloat32m2_t d = sgl_rvv_lerp_m2(sgl_rvv_lerp_m2(d00, d10, dx, vl),
                                     sgl_rvv_lerp_m2(d01, d11, dx, vl), dy, vl);
    sgl_rvv_output_depth_m2(d, vl, tr, tg, tb, ta);
}

/* Packed (R,B) / (G,A) SWAR bilinear filtering toggle (+-1 LSB, default 1).
 * 0 restores the exact float per-channel bilinear path. */
extern int sgl_bilinear_swar;

/* Biased 24.8 unsigned fixed-point bilinear axis helper:
 * coord in [0,1] -> coord*(dim*256)+128.5 >= 128.5, so vfcvt.rtz.xu.f yields
 * i0+1 = fp>>8 and w = fp&255 with zero sgl_vfloor and zero CSR rounding switch. */
SGL_RVV_ALWAYS_INLINE void SGL_SMPL_FN(bilerp_fp_axis)(
        vfloat32m2_t coord, int dim, int repeat, size_t vl,
        vuint32m2_t *i0_out, vuint32m2_t *i1_out, vuint32m2_t *w_out)
{
    vuint32m2_t fp = __riscv_vfcvt_rtz_xu_f_v_u32m2(
        __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(coord, (float)(dim * 256), vl), 128.5f, vl), vl);
    vint32m2_t i1 = __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vsrl_vx_u32m2(fp, 8, vl));
    vint32m2_t i0 = __riscv_vsub_vx_i32m2(i1, 1, vl);
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 256)
    if (repeat && (dim & (dim - 1)) == 0) {
        /* A power-of-two mask wraps both the -1 and dim border samples. */
        *i0_out = __riscv_vand_vx_u32m2(__riscv_vreinterpret_v_i32m2_u32m2(i0), (uint32_t)(dim - 1), vl);
        *i1_out = __riscv_vand_vx_u32m2(__riscv_vreinterpret_v_i32m2_u32m2(i1), (uint32_t)(dim - 1), vl);
    } else
#endif
    {
        *i0_out = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(i0, dim, repeat, 0, vl));
        *i1_out = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(i1, dim, repeat, 1, vl));
    }
    *w_out = __riscv_vand_vx_u32m2(fp, 255u, vl);
}

/* Shared 1D packed (R,B) / (G,A) SWAR accumulators (vadd+vmul stays inline AVX2
 * in QEMU TCG; avoids vmacc C helpers). Each 16-bit half sums to <= 65280. */
SGL_RVV_ALWAYS_INLINE void SGL_SMPL_FN(bilerp2_swar_rbga)(
        vuint32m2_t q0, vuint32m2_t q1, vuint32m2_t wx, size_t vl,
        vuint32m2_t *rb_out, vuint32m2_t *ga_out)
{
    vuint32m2_t ix = __riscv_vrsub_vx_u32m2(wx, 256u, vl);
    const uint32_t m00ff = 0x00FF00FFu;
    if (rb_out) {
        *rb_out = __riscv_vadd_vv_u32m2(
            __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(q0, m00ff, vl), ix, vl),
            __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(q1, m00ff, vl), wx, vl), vl);
    }
    if (ga_out) {
        *ga_out = __riscv_vadd_vv_u32m2(
            __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(q0, 8, vl), m00ff, vl), ix, vl),
            __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(q1, 8, vl), m00ff, vl), wx, vl), vl);
    }
}

/* Shared 2D fused 4-corner packed (R,B) / (G,A) SWAR accumulators.
 * Corner weights w00+w10+w01+w11 == 256 with all w >= 0 -> zero inter-lane carry. */
SGL_RVV_ALWAYS_INLINE void SGL_SMPL_FN(bilerp4_swar_rbga)(
        vuint32m2_t p00, vuint32m2_t p10, vuint32m2_t p01, vuint32m2_t p11,
        vuint32m2_t wx, vuint32m2_t wy, size_t vl,
        vuint32m2_t *rb_out, vuint32m2_t *ga_out)
{
    vuint32m2_t ix = __riscv_vrsub_vx_u32m2(wx, 256u, vl);
    vuint32m2_t iy = __riscv_vrsub_vx_u32m2(wy, 256u, vl);
    vuint32m2_t w10 = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vv_u32m2(wx, iy, vl), 127u, vl), 8, vl);
    vuint32m2_t w01 = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vv_u32m2(ix, wy, vl), 127u, vl), 8, vl);
    vuint32m2_t w11 = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vv_u32m2(wx, wy, vl), 128u, vl), 8, vl);
    vuint32m2_t w00 = __riscv_vsub_vv_u32m2(__riscv_vrsub_vx_u32m2(__riscv_vadd_vv_u32m2(w10, w01, vl), 256u, vl), w11, vl);
    const uint32_t m00ff = 0x00FF00FFu;
    if (rb_out) {
        *rb_out = __riscv_vadd_vv_u32m2(
            __riscv_vadd_vv_u32m2(
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(p00, m00ff, vl), w00, vl),
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(p10, m00ff, vl), w10, vl), vl),
            __riscv_vadd_vv_u32m2(
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(p01, m00ff, vl), w01, vl),
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(p11, m00ff, vl), w11, vl), vl), vl);
    }
    if (ga_out) {
        *ga_out = __riscv_vadd_vv_u32m2(
            __riscv_vadd_vv_u32m2(
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p00, 8, vl), m00ff, vl), w00, vl),
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p10, 8, vl), m00ff, vl), w10, vl), vl),
            __riscv_vadd_vv_u32m2(
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p01, 8, vl), m00ff, vl), w01, vl),
                __riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(p11, 8, vl), m00ff, vl), w11, vl), vl), vl);
    }
}

/* 1D packed (R,B) / (G,A) SWAR lerp between two RGBA8 texels with integer weight wx in [0,256]. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_bilerp2_swar_w_m2(
        vuint32m2_t q0, vuint32m2_t q1, vuint32m2_t wx, size_t vl, float inv255,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    const float scale = inv255 * (1.f / 256.f);
    vuint32m2_t rb, ga;
    SGL_SMPL_FN(bilerp2_swar_rbga)(q0, q1, wx, vl, (tr || tb) ? &rb : 0, (tg || ta) ? &ga : 0);
    if (tr) *tr = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(rb, 0xFFFFu, vl), vl), scale, vl);
    if (tb) *tb = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(rb, 16, vl), vl), scale, vl);
    if (tg) *tg = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(ga, 0xFFFFu, vl), vl), scale, vl);
    if (ta) *ta = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(ga, 16, vl), vl), scale, vl);
}

/* 2D fused 4-corner packed (R,B) / (G,A) SWAR bilinear lerp with integer weights wx, wy in [0,256]. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_bilerp4_swar_w_m2(
        vuint32m2_t p00, vuint32m2_t p10, vuint32m2_t p01, vuint32m2_t p11,
        vuint32m2_t wx, vuint32m2_t wy, size_t vl, float inv255,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    const float scale = inv255 * (1.f / 256.f);
    vuint32m2_t rb, ga;
    SGL_SMPL_FN(bilerp4_swar_rbga)(p00, p10, p01, p11, wx, wy, vl, (tr || tb) ? &rb : 0, (tg || ta) ? &ga : 0);
    if (tr) *tr = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(rb, 0xFFFFu, vl), vl), scale, vl);
    if (tb) *tb = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(rb, 16, vl), vl), scale, vl);
    if (tg) *tg = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(ga, 0xFFFFu, vl), vl), scale, vl);
    if (ta) *ta = __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(ga, 16, vl), vl), scale, vl);
}

/* Lean CLAMP/REPEAT color bilinear (99% case; no MIRROR, no depth).
 * When swar_only=1 (hot inline path), dead-code-eliminates the float bilinear
 * fallback (which routes through sgl_rvv_sample2d_cold_rows_m2). */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_bilinear_cr_m2(const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v,
                                                           size_t vl, float inv255, int wrap, int swar_only,
                                                           vfloat32m2_t *tr, vfloat32m2_t *tg,
                                                           vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    /* Fast path for 1-texel-high textures (Doom 3 _specularTable & falloff LUTs):
     * skip all v-wrapping, fy/y0/dy/y1 math, and vertical lerps completely. */
    const int wrap_s_rep = sgl_wrap_axis(wrap, 0) == SGL_WRAP_REPEAT;
    const int wrap_t_rep = sgl_wrap_axis(wrap, 2) == SGL_WRAP_REPEAT;
    const int repeat_s = (wrap & SGL_WRAP_EXPLICIT) && wrap_s_rep;
    const int repeat_t = (wrap & SGL_WRAP_EXPLICIT) && wrap_t_rep;
    const int use_swar = swar_only ? 1 : sgl_bilinear_swar;

    if (tex->h == 1) {
        u = sgl_rvv_wrap_cr_m2(u, vl, wrap_s_rep);
        vuint32m2_t x0u, x1u;
        vfloat32m2_t dx;
        if (__builtin_expect(use_swar, 1)) {
            vuint32m2_t wx;
            SGL_SMPL_FN(bilerp_fp_axis)(u, tex->w, repeat_s, vl, &x0u, &x1u, &wx);
            dx = __riscv_vreinterpret_v_u32m2_f32m2(wx);
        } else {
            vfloat32m2_t fx = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), 0.5f, vl);
            vint32m2_t x0 = sgl_vfloor_i32m2(fx, vl);
            dx = __riscv_vfsub_vv_f32m2(fx, __riscv_vfcvt_f_x_v_f32m2(x0, vl), vl);
            x1u = __riscv_vreinterpret_v_i32m2_u32m2(
                sgl_rvv_bilinear_index_m2(__riscv_vadd_vx_i32m2(x0, 1, vl), tex->w, repeat_s, 1, vl));
            x0u = __riscv_vreinterpret_v_i32m2_u32m2(
                sgl_rvv_bilinear_index_m2(x0, tex->w, repeat_s, 0, vl));
        }
        vuint32m2_t q0 = __riscv_vluxei32_v_u32m2(tex->texels, __riscv_vsll_vx_u32m2(x0u, 2, vl), vl);
        vuint32m2_t q1 = __riscv_vluxei32_v_u32m2(tex->texels, __riscv_vsll_vx_u32m2(x1u, 2, vl), vl);
        if (__builtin_expect(use_swar, 1)) {
            sgl_rvv_bilerp2_swar_w_m2(q0, q1, __riscv_vreinterpret_v_f32m2_u32m2(dx), vl, inv255, tr, tg, tb, ta);
            return;
        }
#define SGL_BILERP_CH1(OUT, SH) \
        if (OUT) *(OUT) = sgl_rvv_lerp_m2(sgl_rvv_chan_m2(q0, (SH), inv255, vl), \
                                          sgl_rvv_chan_m2(q1, (SH), inv255, vl), dx, vl)
        SGL_BILERP_CH1(tr, 0);
        SGL_BILERP_CH1(tg, 8);
        SGL_BILERP_CH1(tb, 16);
        SGL_BILERP_CH1(ta, 24);
#undef SGL_BILERP_CH1
        return;
    }

    u = sgl_rvv_wrap_cr_m2(u, vl, wrap_s_rep);
    v = sgl_rvv_wrap_cr_m2(v, vl, wrap_t_rep);
    vuint32m2_t x0u, x1u, y0u, y1u;
    vfloat32m2_t dx, dy;
    if (__builtin_expect(use_swar, 1)) {
        vuint32m2_t wx, wy;
        SGL_SMPL_FN(bilerp_fp_axis)(u, tex->w, repeat_s, vl, &x0u, &x1u, &wx);
        SGL_SMPL_FN(bilerp_fp_axis)(v, tex->h, repeat_t, vl, &y0u, &y1u, &wy);
        dx = __riscv_vreinterpret_v_u32m2_f32m2(wx);
        dy = __riscv_vreinterpret_v_u32m2_f32m2(wy);
    } else {
        vfloat32m2_t fx = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(u, (float)tex->w, vl), 0.5f, vl);
        vfloat32m2_t fy = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(v, (float)tex->h, vl), 0.5f, vl);
        vint32m2_t x0 = sgl_vfloor_i32m2(fx, vl);
        vint32m2_t y0 = sgl_vfloor_i32m2(fy, vl);
        dx = __riscv_vfsub_vv_f32m2(fx, __riscv_vfcvt_f_x_v_f32m2(x0, vl), vl);
        dy = __riscv_vfsub_vv_f32m2(fy, __riscv_vfcvt_f_x_v_f32m2(y0, vl), vl);
        /* Since u,v in [0,1], floor(u*w-0.5) is in [-1, w-1] so x0 <= w-1 and x1 >= 0 always. */
        x1u = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(__riscv_vadd_vx_i32m2(x0, 1, vl), tex->w, repeat_s, 1, vl));
        y1u = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(__riscv_vadd_vx_i32m2(y0, 1, vl), tex->h, repeat_t, 1, vl));
        x0u = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(x0, tex->w, repeat_s, 0, vl));
        y0u = __riscv_vreinterpret_v_i32m2_u32m2(
            sgl_rvv_bilinear_index_m2(y0, tex->h, repeat_t, 0, vl));
    }

    if (tex->w == 1) {
        vuint32m2_t q0 = sgl_rvv_tex_gather_m2(tex, x0u, y0u, vl);
        vuint32m2_t q1 = sgl_rvv_tex_gather_m2(tex, x0u, y1u, vl);
        if (__builtin_expect(use_swar, 1)) {
            sgl_rvv_bilerp2_swar_w_m2(q0, q1, __riscv_vreinterpret_v_f32m2_u32m2(dy), vl, inv255, tr, tg, tb, ta);
            return;
        }
#define SGL_BILERP_CW1(OUT, SH) \
        if (OUT) *(OUT) = sgl_rvv_lerp_m2(sgl_rvv_chan_m2(q0, (SH), inv255, vl), \
                                          sgl_rvv_chan_m2(q1, (SH), inv255, vl), dy, vl)
        SGL_BILERP_CW1(tr, 0);
        SGL_BILERP_CW1(tg, 8);
        SGL_BILERP_CW1(tb, 16);
        SGL_BILERP_CW1(ta, 24);
#undef SGL_BILERP_CW1
        return;
    }

    vuint32m2_t p00,p10,p01,p11;
    sgl_rvv_quad_gather_m2(tex,x0u,x1u,y0u,y1u,vl,&p00,&p10,&p01,&p11);

    if (__builtin_expect(use_swar, 1)) {
        sgl_rvv_bilerp4_swar_w_m2(p00, p10, p01, p11,
            __riscv_vreinterpret_v_f32m2_u32m2(dx),
            __riscv_vreinterpret_v_f32m2_u32m2(dy), vl, inv255, tr, tg, tb, ta);
        return;
    }

#define SGL_BILERP_CH(OUT, SH) do { if (OUT) { \
        vfloat32m2_t c00 = sgl_rvv_chan_m2(p00, (SH), inv255, vl); \
        vfloat32m2_t c10 = sgl_rvv_chan_m2(p10, (SH), inv255, vl); \
        vfloat32m2_t c01 = sgl_rvv_chan_m2(p01, (SH), inv255, vl); \
        vfloat32m2_t c11 = sgl_rvv_chan_m2(p11, (SH), inv255, vl); \
        *(OUT) = sgl_rvv_lerp_m2(sgl_rvv_lerp_m2(c00, c10, dx, vl), \
                                 sgl_rvv_lerp_m2(c01, c11, dx, vl), dy, vl); \
    } } while (0)
    SGL_BILERP_CH(tr, 0);
    SGL_BILERP_CH(tg, 8);
    SGL_BILERP_CH(tb, 16);
    SGL_BILERP_CH(ta, 24);
#undef SGL_BILERP_CH
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_bilinear_m2(const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v,
                                                        size_t vl, float inv255, int wrap,
                                                        vfloat32m2_t *tr, vfloat32m2_t *tg,
                                                        vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    if (__builtin_expect(SGL_WRAP_HAS_MIRROR(wrap), 0)) {
        if (sgl_wrap_axis(wrap, 0) == SGL_WRAP_MIRROR) {
            u = sgl_rvv_wrap_axis_m2(u, vl, SGL_WRAP_MIRROR);
            wrap &= ~3;
        }
        if (tex->h != 1 && sgl_wrap_axis(wrap, 2) == SGL_WRAP_MIRROR) {
            v = sgl_rvv_wrap_axis_m2(v, vl, SGL_WRAP_MIRROR);
            wrap &= ~(3 << 2);
        }
    }
    sgl_rvv_sample2d_bilinear_cr_m2(tex, u, v, vl, inv255, wrap, 0, tr, tg, tb, ta);
}

/* Texture sample helper shared by raster+fragment SIMT paths.
 * `min_filter` is interpreted like the scalar sgl_sample convention:
 *   0: nearest
 *   1: bilinear
 * `wrap` follows sgl_sample semantics: 1 = repeat, otherwise clamp-to-edge.
 *
 * Fast-path contract: same arithmetic layout and wrapping semantics as the scalar
 * `sgl_sample()` so that all backends remain bit-compatible at sampling points.
 */
/* Lever 5: mag-downgrade. When the texture is MAGNIFIED (<1 texel per screen
 * pixel — an upscaled blit, e.g. Doom 3's POT background shown on 800x600),
 * bilinear's 4 corner gathers interpolate between texels that are several pixels
 * apart; nearest costs ONE gather and the visible difference is small. The per-
 * pixel texcoord stride is read cheaply from the batch (lanes are consecutive
 * screen pixels): texels/pixel = |du/dx|*texW. NOT bit-exact (visual) -> gated;
 * default off; sgl_rvv_mag_downgrade_enabled=1 opts into this approximation. */
extern int sgl_rvv_mag_downgrade_enabled;
/* Kill switch for the live-varying interpolation skip (sgl_drawstate.
 * vary_live_mask). On by default; set to 0 to bisect a rendering difference
 * back to a kernel whose declared live set is wrong. */
extern int sgl_vary_liveness_enabled;
/* Blend between two mip levels (true trilinear). Off: pick the nearest level,
 * which halves the texture fetches. */
extern int sgl_mip_trilinear_enabled;
/* Master switch for mip sampling. Enabled by default for minification quality.
 * QEMU TCG does not model the physical cache-locality benefit of smaller mips. */
extern int sgl_mip_enabled;
extern int sgl_heathaze_deform;   /* 0 = clean undistorted glass (path-A); 1 = normal-map deform */

/* Mip level selection.
 *
 * The batch's lanes are consecutive screen pixels, so the texel stride per pixel
 * -- exactly GL's rho -- falls out of the first/last lane the same way the
 * mag-downgrade test already reads it. That makes LOD ~6 scalar ops per batch
 * with no per-lane derivative machinery, and one level for the whole batch.
 *
 * Per-batch rather than per-lane is an approximation: a batch spanning a sharp
 * perspective gradient gets one level for all 64 lanes. Within a 64-pixel span
 * of one triangle that is a fraction of a level, which is well below what a
 * trilinear blend would smooth out anyway.
 *
 * Returns the level and leaves `frac` as the blend weight toward level+1. */
SGL_RVV_ALWAYS_INLINE int sgl_rvv_pick_lod(const sgl_tex *tex, float rho, float *frac)
{
    *frac = 0.f;
    if (tex->nmip <= 1 || rho <= 1.0f) return 0;
    /* log2 via the float exponent: rho > 1 here, so the biased exponent is the
     * integer part (>= 0) and the mantissa is the fraction. Using memcpy avoids
     * union stack spills and compiles to single fmv.x.w / fmv.w.x instructions. */
    uint32_t u;
    __builtin_memcpy(&u, &rho, sizeof u);
    int lod = (int)((u >> 23) & 0xffu) - 127;
    if (lod < 0) lod = 0;
    if (lod >= tex->nmip - 1) return tex->nmip - 1;
    uint32_t m = (u & 0x007fffffu) | 0x3f800000u;   /* mantissa in [1,2) */
    float mf;
    __builtin_memcpy(&mf, &m, sizeof mf);
    *frac = mf - 1.0f;
    return lod;
}

/* Build a lightweight color mip view. Depth textures only use level zero. */
SGL_RVV_ALWAYS_INLINE const sgl_tex *sgl_rvv_mip_view_ptr(const sgl_tex *tex, int level, sgl_tex *tmp)
{
    if (level > 0 && level < tex->nmip && tex->mips && tex->mips[level].texels) {
        tmp->w = tex->mips[level].w;
        tmp->h = tex->mips[level].h;
        tmp->texels = tex->mips[level].texels;
        tmp->is_depth = 0;
        tmp->microtile = (uint8_t)((tex->mip_microtile_mask >> level) & 1u);
        return tmp;
    }
    return tex;
}

SGL_RVV_ALWAYS_INLINE sgl_tex sgl_rvv_mip_view(const sgl_tex *tex, int level)
{
    sgl_tex v = *tex;
    if (level > 0 && level < tex->nmip && tex->mips && tex->mips[level].texels) {
        v.w = tex->mips[level].w;
        v.h = tex->mips[level].h;
        v.texels = tex->mips[level].texels;
        v.microtile = (uint8_t)((tex->mip_microtile_mask >> level) & 1u);
    }
    return v;
}

/* Blend a bilinear fetch at (uk,vk) between mip levels `lod` and `lod+1` (weight
 * `frac`) when trilinear is requested, else a single-level bilinear. Writes the
 * result to the four out registers. `lv`/`lv1` are prebuilt level views. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_tap_trilinear_m2(const sgl_tex *tex,
        const sgl_tex *lv, int lod, float frac,
        vfloat32m2_t uk, vfloat32m2_t vk, size_t vl, float inv255, int wrap,
        vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    sgl_rvv_sample2d_bilinear_m2(lv, uk, vk, vl, inv255, wrap, r, g, b, a);
    if (tex->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < tex->nmip) {
        vfloat32m2_t r1, g1, b1, a1;
        sgl_tex lv1_buf;
        const sgl_tex *lv1 = sgl_rvv_mip_view_ptr(tex, lod + 1, &lv1_buf);
        sgl_rvv_sample2d_bilinear_m2(lv1, uk, vk, vl, inv255, wrap,
                                     r ? &r1 : 0, g ? &g1 : 0, b ? &b1 : 0, a ? &a1 : 0);
        if (r) *r = __riscv_vfmacc_vf_f32m2(*r, frac, __riscv_vfsub_vv_f32m2(r1, *r, vl), vl);
        if (g) *g = __riscv_vfmacc_vf_f32m2(*g, frac, __riscv_vfsub_vv_f32m2(g1, *g, vl), vl);
        if (b) *b = __riscv_vfmacc_vf_f32m2(*b, frac, __riscv_vfsub_vv_f32m2(b1, *b, vl), vl);
        if (a) *a = __riscv_vfmacc_vf_f32m2(*a, frac, __riscv_vfsub_vv_f32m2(a1, *a, vl), vl);
    }
}

/* Single out-of-line general bilinear row helper shared across all cold paths
 * (MIRROR wrap, trilinear, anisotropy, mixed filter) so cold_rows does not
 * inline five copies of bilinear_m2 or spill vector accumulators across taps. */
SGL_RVV_ALWAYS_INLINE void SGL_SMPL_FN(bilinear_rows_impl)(
        const sgl_tex *lv, const float *uv, float *rgba,
        size_t vl, float inv255, int wrap, int chan_mask)
{
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b, a;
    /* Pass unconditional non-NULL pointers so GCC folds channel guards and
     * keeps register allocation spill-free; gate only the output row stores. */
    sgl_rvv_sample2d_bilinear_m2(lv, u, v, vl, inv255, wrap, &r, &g, &b, &a);
    if (chan_mask & 1) __riscv_vse32_v_f32m2(rgba, r, vl);
    if (chan_mask & 2) __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, vl);
    if (chan_mask & 4) __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, vl);
    if (chan_mask & 8) __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, vl);
}

#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen == 128)
#  ifdef SGL_SAMPLE_IS_M1
#    define SG_BILERP_FULL_LANES SGL_RVV_VLMAX_E32M1
#  else
#    define SG_BILERP_FULL_LANES SGL_RVV_VLMAX_E32M2
#  endif
static __attribute__((noinline)) void SGL_SMPL_FN(bilinear_rows_full)(
        const sgl_tex *lv, const float *uv, float *rgba, float inv255, int wrap, int chan_mask)
{
    SGL_SMPL_FN(bilinear_rows_impl)(lv, uv, rgba, SG_BILERP_FULL_LANES, inv255, wrap, chan_mask);
}
#endif

static __attribute__((noinline, unused)) void sgl_rvv_bilinear_rows_m2(
        const sgl_tex *lv, const float *uv, float *rgba,
        size_t vl, float inv255, int wrap, int chan_mask)
{
#ifdef SG_BILERP_FULL_LANES
    if (vl == SG_BILERP_FULL_LANES) {
        SGL_SMPL_FN(bilinear_rows_full)(lv, uv, rgba, inv255, wrap, chan_mask);
        return;
    }
#  undef SG_BILERP_FULL_LANES
#endif
    SGL_SMPL_FN(bilinear_rows_impl)(lv, uv, rgba, vl, inv255, wrap, chan_mask);
}

static void sgl_rvv_tap_trilinear_rows_m2(const sgl_tex *tex,
        const sgl_tex *lv, int lod, float frac,
        const float *uv, float *rgba, size_t vl, float inv255, int wrap, int chan_mask)
{
    sgl_rvv_bilinear_rows_m2(lv, uv, rgba, vl, inv255, wrap, chan_mask);
    if (tex->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < tex->nmip) {
        float rgba1[4 * SGL_SIMT_LANES];
        sgl_tex lv1_buf;
        const sgl_tex *lv1 = sgl_rvv_mip_view_ptr(tex, lod + 1, &lv1_buf);
        sgl_rvv_bilinear_rows_m2(lv1, uv, rgba1, vl, inv255, wrap, chan_mask);
        for (int c = 0; c < 4; ++c) {
            if (!(chan_mask & (1 << c))) continue;
            vfloat32m2_t c0 = __riscv_vle32_v_f32m2(rgba + c * SGL_SIMT_LANES, vl);
            vfloat32m2_t c1 = __riscv_vle32_v_f32m2(rgba1 + c * SGL_SIMT_LANES, vl);
            __riscv_vse32_v_f32m2(rgba + c * SGL_SIMT_LANES,
                __riscv_vfmacc_vf_f32m2(c0, frac, __riscv_vfsub_vv_f32m2(c1, c0, vl), vl), vl);
        }
    }
}

/* Cold anisotropic multi-tap accumulator split out of sgl_rvv_sample2d_cold_rows_m2
 * so its 640B stack buffers (acc/uvk/tap) never inflate the cold-rows frame. */
static __attribute__((noinline, unused)) void sgl_rvv_sample2d_aniso_rows_m2(
        const sgl_tex *tex, const sgl_tex *lv, int lod, float frac,
        const float *uv, float *rgba, size_t vl, float inv255, int wrap,
        int chan_mask, int N, float su, float sv)
{
    float invN = 1.f / (float)N;
    su *= invN; sv *= invN;
    float base = -0.5f * (float)(N - 1);
    float acc[4 * SGL_SIMT_LANES], uvk[2 * SGL_SIMT_LANES], tap[4 * SGL_SIMT_LANES];
    vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, vl);
    for (int c = 0; c < 4; ++c)
        if (chan_mask & (1 << c))
            __riscv_vse32_v_f32m2(acc + c * SGL_SIMT_LANES, z0, vl);
    for (int k = 0; k < N; ++k) {
        float off = base + (float)k;
        __riscv_vse32_v_f32m2(uvk,
            __riscv_vfadd_vf_f32m2(__riscv_vle32_v_f32m2(uv, vl), off * su, vl), vl);
        __riscv_vse32_v_f32m2(uvk + SGL_SIMT_LANES,
            __riscv_vfadd_vf_f32m2(__riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl), off * sv, vl), vl);
        sgl_rvv_tap_trilinear_rows_m2(tex, lv, lod, frac, uvk, tap, vl, inv255, wrap, chan_mask);
        for (int c = 0; c < 4; ++c) {
            if (!(chan_mask & (1 << c))) continue;
            vfloat32m2_t ac = __riscv_vle32_v_f32m2(acc + c * SGL_SIMT_LANES, vl);
            vfloat32m2_t tc = __riscv_vle32_v_f32m2(tap + c * SGL_SIMT_LANES, vl);
            __riscv_vse32_v_f32m2(acc + c * SGL_SIMT_LANES, __riscv_vfadd_vv_f32m2(ac, tc, vl), vl);
        }
    }
    for (int c = 0; c < 4; ++c) {
        if (!(chan_mask & (1 << c))) continue;
        vfloat32m2_t ac = __riscv_vle32_v_f32m2(acc + c * SGL_SIMT_LANES, vl);
        __riscv_vse32_v_f32m2(rgba + c * SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(ac, invN, vl), vl);
    }
}

/* Out-of-line cold sampler for rare/heavy paths (depth, mixed min/mag filter,
 * MIRROR wrap, anisotropy, trilinear mip blend, no-derivative LOD/mag-downgrade).
 * Keeps the 99% hot path (single-level CLAMP/REPEAT color bilinear or nearest)
 * tiny and spill-free at every call site. */
static __attribute__((noinline, unused)) void sgl_rvv_sample2d_cold_rows_m2(
        const sgl_tex *tex, const float *uv, float *rgba,
        size_t vl, float inv255, int min_filter, int wrap,
        const sgl_uv_deriv *duv, int chan_mask)
{
    const sgl_tex *lv = tex;
    sgl_tex lv_buf;
    int lod = 0;
    float frac = 0.f;

    if (tex->is_depth == SGL_TEX_DEPTH_BITS) goto do_nearest;
    if (sgl_sampler_mixed_filter(tex)) {
        float rho2 = 0.f;
        if (duv) {
            float dudx = duv->dudx * tex->w, dvdx = duv->dvdx * tex->h;
            float dudy = duv->dudy * tex->w, dvdy = duv->dvdy * tex->h;
            float sx = dudx * dudx + dvdx * dvdx, sy = dudy * dudy + dvdy * dvdy;
            rho2 = sx > sy ? sx : sy;
        } else if (vl >= 2) {
            float du = (uv[1] - uv[0]) * tex->w;
            float dv = (uv[SGL_SIMT_LANES + 1] - uv[SGL_SIMT_LANES]) * tex->h;
            rho2 = du * du + dv * dv;
        }
        if (rho2 <= 1.f) {
            if (tex->mag_filter != 2) goto do_nearest;
            if (tex->is_depth == SGL_TEX_DEPTH_FLOAT) goto do_depth_bilinear;
            goto do_bilinear;
        }
    }
    if (tex->is_depth == SGL_TEX_DEPTH_FLOAT) {
        if (min_filter == 1) goto do_depth_bilinear;
        goto do_nearest;
    }
    if (min_filter == 1) {
        if (duv) {
            float aniso = tex->max_aniso; if (aniso < 1.f) aniso = 1.f;
            int do_mip = sgl_mip_enabled && tex->mip_filter && tex->nmip > 1;
#ifndef SGL_SAMPLER_REUSE_REFERENCE
            if (!(aniso > 1.f) && !do_mip) goto do_bilinear;
#endif
            float px = 0.f, py = 0.f, pmax = 0.f, pmin = 0.f;
            {
                float dudx = duv->dudx * (float)tex->w, dvdx = duv->dvdx * (float)tex->h;
                float dudy = duv->dudy * (float)tex->w, dvdy = duv->dvdy * (float)tex->h;
                float sx = dudx * dudx + dvdx * dvdx, sy = dudy * dudy + dvdy * dvdy;
#ifndef SGL_SAMPLER_REUSE_REFERENCE
                if (!(aniso > 1.f)) {
                    float s = sx > sy ? sx : sy;
                    if (s <= 1.0f) goto do_bilinear;
                    pmax = __builtin_sqrtf(s);
                } else
#endif
                {
                    px = __builtin_sqrtf(sx); py = __builtin_sqrtf(sy);
                    pmax = px > py ? px : py; pmin = px < py ? px : py;
                }
            }
            if (aniso > 1.f && pmin > 0.f && pmax > pmin) {
                int N = (int)(pmax / pmin + 0.5f);
                int Nmax = (int)aniso;
                if (Nmax < 1) Nmax = 1;
                if (N < 1) N = 1;
                if (N > Nmax) N = Nmax;
                if (N > 1) {
                    lod = do_mip ? sgl_rvv_pick_lod(tex, pmin, &frac) : 0;
                    lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                    float su, sv;
                    if (px >= py) { su = duv->dudx; sv = duv->dvdx; }
                    else          { su = duv->dudy; sv = duv->dvdy; }
                    sgl_rvv_sample2d_aniso_rows_m2(tex, lv, lod, frac, uv, rgba, vl, inv255, wrap, chan_mask, N, su, sv);
                    return;
                }
            }
            if (do_mip) {
                lod = sgl_rvv_pick_lod(tex, pmax, &frac);
                if (lod > 0) {
                    lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                    goto do_trilinear;
                }
            }
            goto do_bilinear;
        }
        if ((sgl_rvv_mag_downgrade_enabled || (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1)) && vl >= 2) {
            float du = uv[vl - 1] - uv[0]; if (du < 0.f) du = -du;
            float dv = uv[SGL_SIMT_LANES + vl - 1] - uv[SGL_SIMT_LANES]; if (dv < 0.f) dv = -dv;
            float inv = 1.f / (float)(vl - 1);
            float tu = du * inv * (float)tex->w;
            float tv = dv * inv * (float)tex->h;
            if (sgl_rvv_mag_downgrade_enabled && tu <= 1.0f && tv <= 1.0f) goto do_nearest;
            if (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1) {
                float rho = tu > tv ? tu : tv;
                lod = sgl_rvv_pick_lod(tex, rho, &frac);
                if (lod > 0) {
                    lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                    goto do_trilinear;
                }
            }
        }
        goto do_bilinear;
    }

do_nearest: {
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_nearest_m2(tex, u, v, vl, inv255, wrap, &r, &g, &b, &a);
    if (chan_mask & 1) __riscv_vse32_v_f32m2(rgba, r, vl);
    if (chan_mask & 2) __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, vl);
    if (chan_mask & 4) __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, vl);
    if (chan_mask & 8) __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, vl);
    return;
}
do_depth_bilinear: {
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_depth_bilinear_m2(tex, u, v, vl, wrap, &r, &g, &b, &a);
    if (chan_mask & 1) __riscv_vse32_v_f32m2(rgba, r, vl);
    if (chan_mask & 2) __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, vl);
    if (chan_mask & 4) __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, vl);
    if (chan_mask & 8) __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, vl);
    return;
}
do_trilinear:
    sgl_rvv_tap_trilinear_rows_m2(tex, lv, lod, frac, uv, rgba, vl, inv255, wrap, chan_mask);
    return;
do_bilinear:
    sgl_rvv_bilinear_rows_m2(lv, uv, rgba, vl, inv255, wrap, chan_mask);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_m2(const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v,
                                       size_t vl, float inv255, int min_filter, int wrap,
                                       const sgl_uv_deriv *duv,
                                       vfloat32m2_t *tr, vfloat32m2_t *tg,
                                       vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    if (__builtin_expect(tex->is_depth || sgl_sampler_mixed_filter(tex) || SGL_WRAP_HAS_MIRROR(wrap), 0))
        goto cold;

    if (min_filter == 1) {
        if (__builtin_expect(!sgl_bilinear_swar, 0))
            goto cold;
        const sgl_tex *lv = tex;
        sgl_tex lv_buf;
        if (duv) {
            if (__builtin_expect(tex->max_aniso > 1.f, 0))
                goto cold;
            if (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1) {
                float dudx = duv->dudx * (float)tex->w, dvdx = duv->dvdx * (float)tex->h;
                float dudy = duv->dudy * (float)tex->w, dvdy = duv->dvdy * (float)tex->h;
                float sx = dudx * dudx + dvdx * dvdx, sy = dudy * dudy + dvdy * dvdy;
#ifdef SGL_SAMPLER_REUSE_REFERENCE
                float px = __builtin_sqrtf(sx), py = __builtin_sqrtf(sy);
                float pmax = px > py ? px : py;
                float frac;
                int lod = sgl_rvv_pick_lod(tex, pmax, &frac);
                if (lod > 0) {
                    if (tex->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < tex->nmip)
                        goto cold;
                    lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                }
#else
                float s = sx > sy ? sx : sy;
                if (s > 1.0f) {
                    float frac;
                    int lod = sgl_rvv_pick_lod(tex, __builtin_sqrtf(s), &frac);
                    if (lod > 0) {
                        if (tex->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < tex->nmip)
                            goto cold;
                        lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                    }
                }
#endif
            }
        } else if (__builtin_expect((sgl_rvv_mag_downgrade_enabled ||
                                     (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1)) && vl >= 2, 0)) {
            goto cold;
        }
        sgl_rvv_sample2d_bilinear_cr_m2(lv, u, v, vl, inv255, wrap, 1, tr, tg, tb, ta);
        return;
    }

    sgl_rvv_sample2d_nearest_cr_m2(tex, u, v, vl, inv255, wrap, tr, tg, tb, ta);
    return;

cold: {
        float _uv[2 * SGL_SIMT_LANES], _rgba[4 * SGL_SIMT_LANES];
        __riscv_vse32_v_f32m2(_uv, u, vl);
        __riscv_vse32_v_f32m2(_uv + SGL_SIMT_LANES, v, vl);
        int _mask = (tr ? 1 : 0) | (tg ? 2 : 0) | (tb ? 4 : 0) | (ta ? 8 : 0);
        sgl_rvv_sample2d_cold_rows_m2(tex, _uv, _rgba, vl, inv255, min_filter, wrap, duv, _mask);
        if (tr) *tr = __riscv_vle32_v_f32m2(_rgba, vl);
        if (tg) *tg = __riscv_vle32_v_f32m2(_rgba + SGL_SIMT_LANES, vl);
        if (tb) *tb = __riscv_vle32_v_f32m2(_rgba + 2 * SGL_SIMT_LANES, vl);
        if (ta) *ta = __riscv_vle32_v_f32m2(_rgba + 3 * SGL_SIMT_LANES, vl);
    }
}

#ifndef SGL_SAMPLE_IS_M1
/* Direct Q0.15 (1.0 = 32768, e32m2) RGB 2D sampler for the fixed-point lighting
 * kernel: stays 100% in e32m2 (zero vsetvli mode switches, zero vnsrl/vwcvtu/
 * vmacc C helpers in QEMU TCG) and bypasses all 6 per-texture float converts
 * and inv255 scales in the SWAR bilinear and nearest paths. */
SGL_RVV_ALWAYS_INLINE void sgl_rvv_swar_to_q15_rgb_m2(
        vuint32m2_t rb, vuint32m2_t ga, size_t vl,
        vuint32m2_t *tr, vuint32m2_t *tg, vuint32m2_t *tb)
{
    /* Each 16-bit half is in [0, 255*256 = 65280].
     * (v * 32897u) >> 16 maps 0 -> 0 and 65280 -> 32768 (exact Q0.15 1.0)
     * using inline AVX2 vmul.vx + vsrl.vi with zero FP converts. */
    *tr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vand_vx_u32m2(rb, 0xFFFFu, vl), 32897u, vl), 16, vl);
    *tg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vand_vx_u32m2(ga, 0xFFFFu, vl), 32897u, vl), 16, vl);
    *tb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vsrl_vx_u32m2(rb, 16, vl), 32897u, vl), 16, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_unpack_rgb_q15_m2(
        vuint32m2_t word, size_t vl,
        vuint32m2_t *tr, vuint32m2_t *tg, vuint32m2_t *tb)
{
    vuint32m2_t r8 = __riscv_vand_vx_u32m2(word, 0xFFu, vl);
    vuint32m2_t g8 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(word, 8, vl), 0xFFu, vl);
    vuint32m2_t b8 = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(word, 16, vl), 0xFFu, vl);
    *tr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(r8, 32897u, vl), 8, vl);
    *tg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(g8, 32897u, vl), 8, vl);
    *tb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(b8, 32897u, vl), 8, vl);
}

SGL_RVV_ALWAYS_INLINE void sgl_rvv_sample2d_rgb_q15_m2(
        const sgl_tex *tex, vfloat32m2_t u, vfloat32m2_t v, size_t vl,
        int min_filter, int wrap, const sgl_uv_deriv *duv,
        vuint32m2_t *tr, vuint32m2_t *tg, vuint32m2_t *tb)
{
    if (__builtin_expect(tex->is_depth || sgl_sampler_mixed_filter(tex) || SGL_WRAP_HAS_MIRROR(wrap), 0))
        goto cold;

    if (min_filter == 1) {
        if (__builtin_expect(!sgl_bilinear_swar, 0))
            goto cold;
        const sgl_tex *lv = tex;
        sgl_tex lv_buf;
        if (duv) {
            if (__builtin_expect(tex->max_aniso > 1.f, 0))
                goto cold;
            if (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1) {
                float dudx = duv->dudx * (float)tex->w, dvdx = duv->dvdx * (float)tex->h;
                float dudy = duv->dudy * (float)tex->w, dvdy = duv->dvdy * (float)tex->h;
                float sx = dudx * dudx + dvdx * dvdx, sy = dudy * dudy + dvdy * dvdy;
                float s = sx > sy ? sx : sy;
                if (s > 1.0f) {
                    float frac;
                    int lod = sgl_rvv_pick_lod(tex, __builtin_sqrtf(s), &frac);
                    if (lod > 0) {
                        if (tex->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < tex->nmip)
                            goto cold;
                        lv = sgl_rvv_mip_view_ptr(tex, lod, &lv_buf);
                    }
                }
            }
        } else if (__builtin_expect((sgl_rvv_mag_downgrade_enabled ||
                                     (sgl_mip_enabled && tex->mip_filter && tex->nmip > 1)) && vl >= 2, 0)) {
            goto cold;
        }
        const int wrap_s_rep = sgl_wrap_axis(wrap, 0) == SGL_WRAP_REPEAT;
        const int wrap_t_rep = sgl_wrap_axis(wrap, 2) == SGL_WRAP_REPEAT;
        const int repeat_s = (wrap & SGL_WRAP_EXPLICIT) && wrap_s_rep;
        const int repeat_t = (wrap & SGL_WRAP_EXPLICIT) && wrap_t_rep;
        vuint32m2_t rb, ga;
        if (lv->h == 1) {
            u = sgl_rvv_wrap_cr_m2(u, vl, wrap_s_rep);
            vuint32m2_t x0u, x1u, wx;
            SGL_SMPL_FN(bilerp_fp_axis)(u, lv->w, repeat_s, vl, &x0u, &x1u, &wx);
            vuint32m2_t q0 = __riscv_vluxei32_v_u32m2(lv->texels, __riscv_vsll_vx_u32m2(x0u, 2, vl), vl);
            vuint32m2_t q1 = __riscv_vluxei32_v_u32m2(lv->texels, __riscv_vsll_vx_u32m2(x1u, 2, vl), vl);
            SGL_SMPL_FN(bilerp2_swar_rbga)(q0, q1, wx, vl, &rb, &ga);
            sgl_rvv_swar_to_q15_rgb_m2(rb, ga, vl, tr, tg, tb);
            return;
        }
        u = sgl_rvv_wrap_cr_m2(u, vl, wrap_s_rep);
        v = sgl_rvv_wrap_cr_m2(v, vl, wrap_t_rep);
        vuint32m2_t x0u, x1u, y0u, y1u, wx, wy;
        SGL_SMPL_FN(bilerp_fp_axis)(u, lv->w, repeat_s, vl, &x0u, &x1u, &wx);
        SGL_SMPL_FN(bilerp_fp_axis)(v, lv->h, repeat_t, vl, &y0u, &y1u, &wy);
        if (lv->w == 1) {
            vuint32m2_t q0 = sgl_rvv_tex_gather_m2(lv, x0u, y0u, vl);
            vuint32m2_t q1 = sgl_rvv_tex_gather_m2(lv, x0u, y1u, vl);
            SGL_SMPL_FN(bilerp2_swar_rbga)(q0, q1, wy, vl, &rb, &ga);
            sgl_rvv_swar_to_q15_rgb_m2(rb, ga, vl, tr, tg, tb);
            return;
        }
        vuint32m2_t p00, p10, p01, p11;
        sgl_rvv_quad_gather_m2(lv, x0u, x1u, y0u, y1u, vl, &p00, &p10, &p01, &p11);
        SGL_SMPL_FN(bilerp4_swar_rbga)(p00, p10, p01, p11, wx, wy, vl, &rb, &ga);
        sgl_rvv_swar_to_q15_rgb_m2(rb, ga, vl, tr, tg, tb);
        return;
    }

    /* Nearest CLAMP/REPEAT direct Q0.15 unpack. */
    {
        vuint32m2_t word = SGL_SMPL_FN(nearest_cr_word)(tex, u, v, vl, wrap);
        sgl_rvv_unpack_rgb_q15_m2(word, vl, tr, tg, tb);
        return;
    }

cold: {
        float _uv[2 * SGL_SIMT_LANES], _rgba[4 * SGL_SIMT_LANES];
        __riscv_vse32_v_f32m2(_uv, u, vl);
        __riscv_vse32_v_f32m2(_uv + SGL_SIMT_LANES, v, vl);
        sgl_rvv_sample2d_cold_rows_m2(tex, _uv, _rgba, vl, 1.f / 255.f, min_filter, wrap, duv, 7);
        vfloat32m2_t fr = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vle32_v_f32m2(_rgba, vl), 0.f, vl), 1.f, vl);
        vfloat32m2_t fg = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vle32_v_f32m2(_rgba + SGL_SIMT_LANES, vl), 0.f, vl), 1.f, vl);
        vfloat32m2_t fb = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vle32_v_f32m2(_rgba + 2 * SGL_SIMT_LANES, vl), 0.f, vl), 1.f, vl);
        *tr = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fr, 32768.f, vl), 0.5f, vl), vl);
        *tg = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fg, 32768.f, vl), 0.5f, vl), vl);
        *tb = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fb, 32768.f, vl), 0.5f, vl), vl);
    }
}
#endif
#undef SGL_SMPL_FN
#endif /* SGL_SAMPLE_CUBE_ONLY */

