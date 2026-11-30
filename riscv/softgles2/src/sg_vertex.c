#include "sgl_gl.h"
#include "sg_core.h"

/* Vertex range [*lo,*hi) owned by `worker` of `nworkers` (consolidated from
 * sg_vs_range.c). Returns 0 when this worker has nothing to do. */
int sg_vs_mt_range(int count, int worker, int nworkers, int *lo, int *hi)
{
    int per, l, h;

    if (count <= 0 || nworkers <= 0 || worker < 0 || worker >= nworkers)
        return 0;
    per = (count + nworkers - 1) / nworkers;
    per = (per + SGL_SIMT_LANES - 1) & ~(SGL_SIMT_LANES - 1);
    l = worker * per;
    if (l >= count) return 0;
    h = l + per;
    if (h > count) h = count;
    *lo = l; *hi = h;
    return 1;
}

#if !defined(SG_VS_RANGE_ONLY)
/* ---- Homogeneous near/frustum clipping (consolidated from sg_clip.c) ---- */

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define SG_CLIP_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define SG_CLIP_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#    define SG_CLIP_VLMAX_E8MF2 ((size_t)(__riscv_v_fixed_vlen / 16))
#  else
#    define SG_CLIP_VLMAX_E32M2 (__riscv_vsetvlmax_e32m2())
#    define SG_CLIP_VLMAX_E8MF2 (__riscv_vsetvlmax_e8mf2())
#  endif
#else
#  define SG_CLIP_RVV 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#  define SG_CLIP_NO_SLP __attribute__((optimize("no-tree-slp-vectorize")))
#else
#  define SG_CLIP_NO_SLP
#endif

static inline void clip_copy4(float dst[4], const float src[4])
{
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
}

static inline void clip_lerp4(float dst[4], const float a[4], const float b[4], float t)
{
    dst[0] = a[0] + t * (b[0] - a[0]);
    dst[1] = a[1] + t * (b[1] - a[1]);
    dst[2] = a[2] + t * (b[2] - a[2]);
    dst[3] = a[3] + t * (b[3] - a[3]);
}

static inline void clip_copy_vary(float *dst, const float *src, int nvary)
{
#if SG_CLIP_RVV
    const size_t vlmax = SG_CLIP_VLMAX_E32M2;
    int k = 0;
    for (; nvary - k >= (int)vlmax; k += (int)vlmax)
        __riscv_vse32_v_f32m2(dst + k, __riscv_vle32_v_f32m2(src + k, vlmax), vlmax);
    if (k < nvary) {
        size_t l = __riscv_vsetvl_e32m2((size_t)(nvary - k));
        __riscv_vse32_v_f32m2(dst + k, __riscv_vle32_v_f32m2(src + k, l), l);
    }
#else
    for (int k = 0; k < nvary; ++k) dst[k] = src[k];
#endif
}

static inline void clip_lerp_vary(float *dst, const float *a, const float *b,
                                  float t, int nvary)
{
#if SG_CLIP_RVV
    const size_t vlmax = SG_CLIP_VLMAX_E32M2;
    int k = 0;
    for (; nvary - k >= (int)vlmax; k += (int)vlmax) {
        vfloat32m2_t va = __riscv_vle32_v_f32m2(a + k, vlmax);
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + k, vlmax);
        vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2(va, t, __riscv_vfsub_vv_f32m2(vb, va, vlmax), vlmax);
        __riscv_vse32_v_f32m2(dst + k, r, vlmax);
    }
    if (k < nvary) {
        size_t l = __riscv_vsetvl_e32m2((size_t)(nvary - k));
        vfloat32m2_t va = __riscv_vle32_v_f32m2(a + k, l);
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + k, l);
        vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2(va, t, __riscv_vfsub_vv_f32m2(vb, va, l), l);
        __riscv_vse32_v_f32m2(dst + k, r, l);
    }
#else
    for (int k = 0; k < nvary; ++k) dst[k] = a[k] + t * (b[k] - a[k]);
#endif
}

static __attribute__((noinline)) void clip_copy_vary_masked_slow(
    float *dst, const float *src, int nvary, unsigned int vary_mask)
{
#if SG_CLIP_RVV
    const size_t vlmax = SG_CLIP_VLMAX_E32M2;
    const uint32_t full_chunk = (vlmax >= 32u) ? ~0u : ((1u << vlmax) - 1u);
    int k = 0;
    for (; nvary - k >= (int)vlmax; k += (int)vlmax) {
        uint32_t cm = vary_mask >> k;
        if (!cm) return;
        uint32_t m = cm & full_chunk;
        if (m == full_chunk) {
            __riscv_vse32_v_f32m2(dst + k, __riscv_vle32_v_f32m2(src + k, vlmax), vlmax);
        } else if (m) {
            vbool16_t vm = __riscv_vlm_v_b16((const uint8_t *)&m, vlmax);
            vfloat32m2_t v = __riscv_vle32_v_f32m2_m(vm, src + k, vlmax);
            __riscv_vse32_v_f32m2_m(vm, dst + k, v, vlmax);
        }
    }
    if (k < nvary) {
        uint32_t cm = vary_mask >> k;
        if (!cm) return;
        size_t l = __riscv_vsetvl_e32m2((size_t)(nvary - k));
        uint32_t lmask = (l >= 32u) ? ~0u : ((1u << l) - 1u);
        uint32_t m = cm & lmask;
        if (m == lmask) {
            __riscv_vse32_v_f32m2(dst + k, __riscv_vle32_v_f32m2(src + k, l), l);
        } else if (m) {
            vbool16_t vm = __riscv_vlm_v_b16((const uint8_t *)&m, l);
            vfloat32m2_t v = __riscv_vle32_v_f32m2_m(vm, src + k, l);
            __riscv_vse32_v_f32m2_m(vm, dst + k, v, l);
        }
    }
#else
    (void)nvary;
    unsigned int m = vary_mask;
    while (m) {
        int k = sgl_ctz32(m);
        m &= m - 1u;
        dst[k] = src[k];
    }
#endif
}

static inline void clip_copy_vary_masked(float *dst, const float *src,
                                         int nvary, unsigned int vary_mask)
{
    if (!vary_mask) clip_copy_vary(dst, src, nvary);
    else            clip_copy_vary_masked_slow(dst, src, nvary, vary_mask);
}

static __attribute__((noinline)) void clip_lerp_vary_masked_slow(
    float *dst, const float *a, const float *b, float t, int nvary, unsigned int vary_mask)
{
#if SG_CLIP_RVV
    const size_t vlmax = SG_CLIP_VLMAX_E32M2;
    const uint32_t full_chunk = (vlmax >= 32u) ? ~0u : ((1u << vlmax) - 1u);
    int k = 0;
    for (; nvary - k >= (int)vlmax; k += (int)vlmax) {
        uint32_t cm = vary_mask >> k;
        if (!cm) return;
        uint32_t m = cm & full_chunk;
        if (m == full_chunk) {
            vfloat32m2_t va = __riscv_vle32_v_f32m2(a + k, vlmax);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + k, vlmax);
            vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2(va, t, __riscv_vfsub_vv_f32m2(vb, va, vlmax), vlmax);
            __riscv_vse32_v_f32m2(dst + k, r, vlmax);
        } else if (m) {
            vbool16_t vm = __riscv_vlm_v_b16((const uint8_t *)&m, vlmax);
            vfloat32m2_t va = __riscv_vle32_v_f32m2_m(vm, a + k, vlmax);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2_m(vm, b + k, vlmax);
            vfloat32m2_t df = __riscv_vfsub_vv_f32m2_m(vm, vb, va, vlmax);
            vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2_m(vm, va, t, df, vlmax);
            __riscv_vse32_v_f32m2_m(vm, dst + k, r, vlmax);
        }
    }
    if (k < nvary) {
        uint32_t cm = vary_mask >> k;
        if (!cm) return;
        size_t l = __riscv_vsetvl_e32m2((size_t)(nvary - k));
        uint32_t lmask = (l >= 32u) ? ~0u : ((1u << l) - 1u);
        uint32_t m = cm & lmask;
        if (m == lmask) {
            vfloat32m2_t va = __riscv_vle32_v_f32m2(a + k, l);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + k, l);
            vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2(va, t, __riscv_vfsub_vv_f32m2(vb, va, l), l);
            __riscv_vse32_v_f32m2(dst + k, r, l);
        } else if (m) {
            vbool16_t vm = __riscv_vlm_v_b16((const uint8_t *)&m, l);
            vfloat32m2_t va = __riscv_vle32_v_f32m2_m(vm, a + k, l);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2_m(vm, b + k, l);
            vfloat32m2_t df = __riscv_vfsub_vv_f32m2_m(vm, vb, va, l);
            vfloat32m2_t r  = __riscv_vfmacc_vf_f32m2_m(vm, va, t, df, l);
            __riscv_vse32_v_f32m2_m(vm, dst + k, r, l);
        }
    }
#else
    (void)nvary;
    unsigned int m = vary_mask;
    while (m) {
        int k = sgl_ctz32(m);
        m &= m - 1u;
        dst[k] = a[k] + t * (b[k] - a[k]);
    }
#endif
}

static inline void clip_lerp_vary_masked(float *dst, const float *a, const float *b,
                                         float t, int nvary, unsigned int vary_mask)
{
    if (!vary_mask) clip_lerp_vary(dst, a, b, t, nvary);
    else            clip_lerp_vary_masked_slow(dst, a, b, t, nvary, vary_mask);
}

#if SG_CLIP_RVV
static inline int clip_need_clip_chunk_m2(const sgl_pvert *pv, ptrdiff_t stride,
                                          float z_thresh, size_t l)
{
    vfloat32m2_t invw = __riscv_vlse32_v_f32m2(&pv->invw, stride, l);
    vfloat32m2_t z    = __riscv_vlse32_v_f32m2(&pv->z,    stride, l);
    vfloat32m2_t x    = __riscv_vlse32_v_f32m2(&pv->x,    stride, l);
    vfloat32m2_t y    = __riscv_vlse32_v_f32m2(&pv->y,    stride, l);

    vbool16_t clean = __riscv_vmand_mm_b16(
        __riscv_vmfgt_vf_f32m2_b16(invw, 0.f, l),
        __riscv_vmfge_vf_f32m2_b16(z, z_thresh, l), l);
    clean = __riscv_vmand_mm_b16(clean, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, l), SGL_CLIP_GUARD_PX, l), l);
    clean = __riscv_vmand_mm_b16(clean, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(y, l), SGL_CLIP_GUARD_PX, l), l);

    return __riscv_vcpop_m_b16(clean, l) != l;
}

static inline void clip_prescan_chunk_m2(const sgl_pvert *pv, ptrdiff_t stride,
                                         float z_thresh, float fbw, float fbh,
                                         int *all_clean, unsigned *rej, size_t l)
{
    vfloat32m2_t invw = __riscv_vlse32_v_f32m2(&pv->invw, stride, l);
    vfloat32m2_t z    = __riscv_vlse32_v_f32m2(&pv->z,    stride, l);
    vfloat32m2_t x    = __riscv_vlse32_v_f32m2(&pv->x,    stride, l);
    vfloat32m2_t y    = __riscv_vlse32_v_f32m2(&pv->y,    stride, l);

    if (*all_clean) {
        vbool16_t clean = __riscv_vmand_mm_b16(
            __riscv_vmfgt_vf_f32m2_b16(invw, 0.f, l),
            __riscv_vmfge_vf_f32m2_b16(z, z_thresh, l), l);
        clean = __riscv_vmand_mm_b16(clean, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, l), SGL_CLIP_GUARD_PX, l), l);
        clean = __riscv_vmand_mm_b16(clean, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(y, l), SGL_CLIP_GUARD_PX, l), l);
        if (__riscv_vcpop_m_b16(clean, l) == l) {
            unsigned r = *rej & ~(SGL_OC_WNEG | SGL_OC_NEAR);
            if (r) {
                if ((r & SGL_OC_OFF_L) && __riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(x, 0.f, l), l) != l)
                    r &= ~SGL_OC_OFF_L;
                if ((r & SGL_OC_OFF_R) && __riscv_vcpop_m_b16(__riscv_vmfge_vf_f32m2_b16(x, fbw, l), l) != l)
                    r &= ~SGL_OC_OFF_R;
                if ((r & SGL_OC_OFF_T) && __riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(y, 0.f, l), l) != l)
                    r &= ~SGL_OC_OFF_T;
                if ((r & SGL_OC_OFF_B) && __riscv_vcpop_m_b16(__riscv_vmfge_vf_f32m2_b16(y, fbh, l), l) != l)
                    r &= ~SGL_OC_OFF_B;
                *rej = r;
            }
            return;
        }
        *all_clean = 0;
    }

    unsigned r = *rej;
    if (!r) return;
    vbool16_t notnan = __riscv_vmand_mm_b16(
        __riscv_vmand_mm_b16(__riscv_vmfeq_vv_f32m2_b16(x, x, l),
                             __riscv_vmfeq_vv_f32m2_b16(y, y, l), l),
        __riscv_vmfeq_vv_f32m2_b16(z, z, l), l);
    if (__riscv_vcpop_m_b16(notnan, l) != l) {
        *rej = 0u;
        return;
    }
    if (r & SGL_OC_WNEG) {
        if (__riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(invw, 0.f, l), l) != l)
            r &= ~SGL_OC_WNEG;
    }
    if (r & ~SGL_OC_WNEG) {
        if (__riscv_vcpop_m_b16(__riscv_vmfgt_vf_f32m2_b16(invw, 0.f, l), l) != l) {
            r &= SGL_OC_WNEG;
        } else {
            if ((r & SGL_OC_NEAR)  && __riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(z, z_thresh, l), l) != l)
                r &= ~SGL_OC_NEAR;
            if ((r & SGL_OC_OFF_L) && __riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(x, 0.f, l), l) != l)
                r &= ~SGL_OC_OFF_L;
            if ((r & SGL_OC_OFF_R) && __riscv_vcpop_m_b16(__riscv_vmfge_vf_f32m2_b16(x, fbw, l), l) != l)
                r &= ~SGL_OC_OFF_R;
            if ((r & SGL_OC_OFF_T) && __riscv_vcpop_m_b16(__riscv_vmflt_vf_f32m2_b16(y, 0.f, l), l) != l)
                r &= ~SGL_OC_OFF_T;
            if ((r & SGL_OC_OFF_B) && __riscv_vcpop_m_b16(__riscv_vmfge_vf_f32m2_b16(y, fbh, l), l) != l)
                r &= ~SGL_OC_OFF_B;
        }
    }
    *rej = r;
}

static inline void clip_outcodes_chunk_m2(const sgl_pvert *pv, ptrdiff_t stride,
                                          float z_thresh, float fbw, float fbh,
                                          vuint8mf2_t vzero, uint8_t *outcode, size_t l)
{
    vfloat32m2_t invw = __riscv_vlse32_v_f32m2(&pv->invw, stride, l);
    vfloat32m2_t z    = __riscv_vlse32_v_f32m2(&pv->z,    stride, l);
    vfloat32m2_t x    = __riscv_vlse32_v_f32m2(&pv->x,    stride, l);
    vfloat32m2_t y    = __riscv_vlse32_v_f32m2(&pv->y,    stride, l);

    vbool16_t notnan = __riscv_vmand_mm_b16(
        __riscv_vmand_mm_b16(__riscv_vmfeq_vv_f32m2_b16(x, x, l),
                             __riscv_vmfeq_vv_f32m2_b16(y, y, l), l),
        __riscv_vmfeq_vv_f32m2_b16(z, z, l), l);
    vbool16_t wpos = __riscv_vmand_mm_b16(__riscv_vmfgt_vf_f32m2_b16(invw, 0.f, l), notnan, l);
    vbool16_t wneg = __riscv_vmand_mm_b16(__riscv_vmflt_vf_f32m2_b16(invw, 0.f, l), notnan, l);

    vbool16_t in_guard = wpos;
    in_guard = __riscv_vmand_mm_b16(in_guard, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(x, l), SGL_CLIP_GUARD_PX, l), l);
    in_guard = __riscv_vmand_mm_b16(in_guard, __riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(y, l), SGL_CLIP_GUARD_PX, l), l);
    vbool16_t graze  = __riscv_vmnor_mm_b16(in_guard, wneg, l);
    vbool16_t near_m = __riscv_vmand_mm_b16(wpos, __riscv_vmflt_vf_f32m2_b16(z, z_thresh, l), l);
    vbool16_t off_l  = __riscv_vmand_mm_b16(wpos, __riscv_vmflt_vf_f32m2_b16(x, 0.f, l), l);
    vbool16_t off_r  = __riscv_vmand_mm_b16(wpos, __riscv_vmfge_vf_f32m2_b16(x, fbw, l), l);
    vbool16_t off_t  = __riscv_vmand_mm_b16(wpos, __riscv_vmflt_vf_f32m2_b16(y, 0.f, l), l);
    vbool16_t off_b  = __riscv_vmand_mm_b16(wpos, __riscv_vmfge_vf_f32m2_b16(y, fbh, l), l);

    /* Keep all e32m2 compares ahead of the single e8mf2 bit-pack phase. */
    __asm__("" : "+vr"(wneg), "+vr"(near_m), "+vr"(graze),
                 "+vr"(off_l), "+vr"(off_r), "+vr"(off_t), "+vr"(off_b));

    vuint8mf2_t oc = __riscv_vor_vx_u8mf2_mu(wneg,   vzero, vzero, SGL_OC_WNEG,  l);
    oc = __riscv_vor_vx_u8mf2_mu(near_m, oc, oc, SGL_OC_NEAR,  l);
    oc = __riscv_vor_vx_u8mf2_mu(graze,  oc, oc, SGL_OC_GRAZE, l);
    oc = __riscv_vor_vx_u8mf2_mu(off_l,  oc, oc, SGL_OC_OFF_L, l);
    oc = __riscv_vor_vx_u8mf2_mu(off_r,  oc, oc, SGL_OC_OFF_R, l);
    oc = __riscv_vor_vx_u8mf2_mu(off_t,  oc, oc, SGL_OC_OFF_T, l);
    oc = __riscv_vor_vx_u8mf2_mu(off_b,  oc, oc, SGL_OC_OFF_B, l);
    __riscv_vse8_v_u8mf2(outcode, oc, l);
}
#endif

int sgl_clip_any_need_clip(const sgl_pvert *pv, int count, float depth_near,
                           float depth_far)
{
    if (!pv || count <= 0) return 0;
    const float zs = depth_far - depth_near;
    const float z_thresh = depth_near - 1e-6f * zs;
#if SG_CLIP_RVV
    if (zs > 0.f) {
        const ptrdiff_t stride = (ptrdiff_t)sizeof(sgl_pvert);
        const size_t vlmax = SG_CLIP_VLMAX_E32M2;
        int i = 0;
        for (; count - i >= (int)vlmax; i += (int)vlmax) {
            if (clip_need_clip_chunk_m2(pv + i, stride, z_thresh, vlmax))
                return 1;
        }
        if (i < count) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
            if (clip_need_clip_chunk_m2(pv + i, stride, z_thresh, l))
                return 1;
        }
        return 0;
    }
#endif
    for (int i = 0; i < count; ++i) {
        const sgl_pvert *v = &pv[i];
        int ok = (v->invw > 0.f) &&
                 (v->x >= -SGL_CLIP_GUARD_PX && v->x <= SGL_CLIP_GUARD_PX) &&
                 (v->y >= -SGL_CLIP_GUARD_PX && v->y <= SGL_CLIP_GUARD_PX);
        if (zs > 0.f)      ok = ok && (v->z >= z_thresh);
        else if (zs < 0.f) ok = ok && (v->z <= z_thresh);
        else               ok = ok && (v->z == v->z);
        if (!ok) return 1;
    }
    return 0;
}

int sgl_clip_prescan_pv(const sgl_pvert *pv, int count, float depth_near,
                        float depth_far, int fb_w, int fb_h, int offscreen_ok)
{
    if (!pv || count <= 0) return 0;
    const float zs = depth_far - depth_near;
    const float z_thresh = depth_near - 1e-6f * zs;
    const float fbw = (float)fb_w;
    const float fbh = (float)fb_h;
    int all_clean = 1;
    unsigned rej = SGL_OC_WNEG | SGL_OC_NEAR |
                   (offscreen_ok ? (SGL_OC_OFF_L | SGL_OC_OFF_R | SGL_OC_OFF_T | SGL_OC_OFF_B) : 0u);
#if SG_CLIP_RVV
    if (zs > 0.f) {
        const ptrdiff_t stride = (ptrdiff_t)sizeof(sgl_pvert);
        const size_t vlmax = SG_CLIP_VLMAX_E32M2;
        int i = 0;
        for (; count - i >= (int)vlmax; i += (int)vlmax) {
            clip_prescan_chunk_m2(pv + i, stride, z_thresh, fbw, fbh, &all_clean, &rej, vlmax);
            if (!all_clean && !rej) return 1;
        }
        if (i < count) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
            clip_prescan_chunk_m2(pv + i, stride, z_thresh, fbw, fbh, &all_clean, &rej, l);
        }
        if (rej) return 2;
        return all_clean ? 0 : 1;
    }
#endif
    for (int i = 0; i < count; ++i) {
        const sgl_pvert *v = &pv[i];
        int notnan = (v->x == v->x) && (v->y == v->y) && (v->z == v->z);
        int wpos = notnan && (v->invw > 0.f);
        int wneg = notnan && (v->invw < 0.f);
        unsigned oc = 0u;
        if (wneg) {
            oc = SGL_OC_WNEG;
            all_clean = 0;
        } else if (wpos) {
            int near_bad = zs > 0.f ? (v->z < z_thresh) : (zs < 0.f && v->z > z_thresh);
            if (near_bad) { oc |= SGL_OC_NEAR; all_clean = 0; }
            if (v->x < -SGL_CLIP_GUARD_PX || v->x > SGL_CLIP_GUARD_PX ||
                v->y < -SGL_CLIP_GUARD_PX || v->y > SGL_CLIP_GUARD_PX)
                all_clean = 0;
            if (offscreen_ok) {
                if (v->x < 0.f)  oc |= SGL_OC_OFF_L;
                if (v->x >= fbw) oc |= SGL_OC_OFF_R;
                if (v->y < 0.f)  oc |= SGL_OC_OFF_T;
                if (v->y >= fbh) oc |= SGL_OC_OFF_B;
            }
        } else {
            all_clean = 0;
        }
        rej &= oc;
        if (!all_clean && !rej) return 1;
    }
    if (rej) return 2;
    return all_clean ? 0 : 1;
}

void sgl_clip_outcodes_pv(const sgl_pvert *pv, int count, float depth_near,
                          float depth_far, int fb_w, int fb_h, int offscreen_ok,
                          uint8_t *outcode)
{
    if (!pv || !outcode || count <= 0) return;
    const float zs = depth_far - depth_near;
    const float z_thresh = depth_near - 1e-6f * zs;
    const float fbw = (float)fb_w;
    const float fbh = (float)fb_h;
#if SG_CLIP_RVV
    /* Common case (normal depth range + viewport inside fb): branch-free e32m2
     * compares + direct e8mf2 bit-pack (16 lanes @ VLEN=256, 8 @ VLEN=128). */
    if (zs > 0.f && offscreen_ok) {
        const ptrdiff_t stride = (ptrdiff_t)sizeof(sgl_pvert);
        const size_t vlmax = SG_CLIP_VLMAX_E32M2;
        vuint8mf2_t vzero = __riscv_vmv_v_x_u8mf2(0u, SG_CLIP_VLMAX_E8MF2);
        int i = 0;
        for (; count - i >= (int)vlmax; i += (int)vlmax)
            clip_outcodes_chunk_m2(pv + i, stride, z_thresh, fbw, fbh, vzero, outcode + i, vlmax);
        if (i < count) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
            clip_outcodes_chunk_m2(pv + i, stride, z_thresh, fbw, fbh, vzero, outcode + i, l);
        }
        return;
    }
#endif
    for (int i = 0; i < count; ++i) {
        const sgl_pvert *v = &pv[i];
        int notnan = (v->x == v->x) && (v->y == v->y) && (v->z == v->z);
        int wpos = notnan && (v->invw > 0.f);
        int wneg = notnan && (v->invw < 0.f);
        uint8_t oc = 0u;
        if (wneg) {
            oc |= SGL_OC_WNEG;
        } else if (wpos) {
            if (v->x < -SGL_CLIP_GUARD_PX || v->x > SGL_CLIP_GUARD_PX ||
                v->y < -SGL_CLIP_GUARD_PX || v->y > SGL_CLIP_GUARD_PX)
                oc |= SGL_OC_GRAZE;
            if (zs > 0.f ? (v->z < z_thresh) : (zs < 0.f && v->z > z_thresh))
                oc |= SGL_OC_NEAR;
            if (offscreen_ok) {
                if (v->x < 0.f)  oc |= SGL_OC_OFF_L;
                if (v->x >= fbw) oc |= SGL_OC_OFF_R;
                if (v->y < 0.f)  oc |= SGL_OC_OFF_T;
                if (v->y >= fbh) oc |= SGL_OC_OFF_B;
            }
        } else {
            oc |= SGL_OC_GRAZE;
        }
        outcode[i] = oc;
    }
}

/* Sutherland-Hodgman against the single near plane (keep z + w >= 0).
 *
 * Walk the triangle's edges (0->1->2->0). For each edge, emit the start vertex
 * if it is inside, then emit the intersection if the edge crosses the plane.
 * A triangle clipped by one plane yields 0, 3, or 4 output vertices:
 *   all inside      -> 3 (unchanged)
 *   all outside     -> 0
 *   1 inside,2 out  -> 3 (1 original + 2 intersections)
 *   2 inside,1 out  -> 4 (2 originals + 2 intersections) */
SG_CLIP_NO_SLP
int sgl_clip_near_tri_masked(const float in_pos[3][4], const float *const in_vary[3],
                             int nvary, unsigned int vary_mask,
                             float out_pos[4][4], float *out_vary)
{
    if (nvary > SGL_MAX_VARY) nvary = SGL_MAX_VARY;
    if (nvary < 0) nvary = 0;
    if (nvary > 0 && vary_mask) {
        unsigned int all_m = (nvary >= 32) ? ~0u : ((1u << nvary) - 1u);
        vary_mask &= all_m;
        if (!vary_mask) nvary = 0;
        else if (vary_mask == all_m) vary_mask = 0u;
    } else {
        vary_mask = 0u;
    }

    float d[3];
    for (int i = 0; i < 3; ++i)
        d[i] = in_pos[i][2] + in_pos[i][3];   /* signed distance to near plane: z + w */

    int n = 0;
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1 < 3) ? i + 1 : 0;
        int in_i = d[i] >= 0.f;
        int in_j = d[j] >= 0.f;

        if (in_i) {
            clip_copy4(out_pos[n], in_pos[i]);
            if (nvary > 0) clip_copy_vary_masked(out_vary + n * nvary, in_vary[i], nvary, vary_mask);
            ++n;
        }
        if (in_i != in_j) {
            /* Edge crosses the plane. d[i] - d[j] != 0 because the signs differ.
             * t in [0,1] is the parametric crossing along i->j. */
            float t = d[i] / (d[i] - d[j]);
            clip_lerp4(out_pos[n], in_pos[i], in_pos[j], t);
            if (nvary > 0)
                clip_lerp_vary_masked(out_vary + n * nvary, in_vary[i], in_vary[j], t, nvary, vary_mask);
            ++n;
            if (n >= 4) break;   /* convex result of one plane is at most a quad */
        }
    }
    return n;
}

int sgl_clip_near_tri(const float in_pos[3][4], const float *const in_vary[3],
                      int nvary, float out_pos[4][4], float *out_vary)
{
    return sgl_clip_near_tri_masked(in_pos, in_vary, nvary, 0u, out_pos, out_vary);
}

/* Guard-band frustum clip: the near plane PLUS the four side planes at a generous
 * guard band |x|,|y| <= guard*w (guard >= 1, so nothing inside the viewport --
 * NDC [-1,1] -- is ever touched). Its job is not viewport culling but NUMERIC
 * safety: a grazing triangle with a vertex whose w is tiny-but-positive is NOT
 * behind the near plane, so the near-only clip passes it through; after the
 * perspective divide that vertex lands tens of thousands of pixels off-screen,
 * and the rasteriser's edge functions then lose all precision and paint garbage.
 * Clipping to the guard band bounds every output screen coord to ~guard*viewport,
 * killing the garbage while leaving all visible geometry bit-identical.
 *
 * Sutherland-Hodgman polygon clip against 5 planes; a triangle grows to at most
 * SGL_CLIP_MAXV vertices, returned as a fan (0-1-2, 0-2-3, ...). Linear clip-space
 * interpolation (perspective correction stays the rasteriser's, via invw). */
static inline float clip_plane_dist(const float p[4], int plane, float guard)
{
    switch (plane) {
    case 0:  return p[2] + p[3];          /* near:  z + w >= 0 */
    case 1:  return guard * p[3] - p[0];  /* +x:    x <= guard*w */
    case 2:  return guard * p[3] + p[0];  /* -x:    x >= -guard*w */
    case 3:  return guard * p[3] - p[1];  /* +y:    y <= guard*w */
    default: return guard * p[3] + p[1];  /* -y:    y >= -guard*w */
    }
}

static inline unsigned clip_frustum_outcode(const float p[4], float guard)
{
    unsigned oc = 0u;
    float gw = guard * p[3];
    if (!((p[2] + p[3]) >= 0.f)) oc |= 1u;
    if (!((gw - p[0])   >= 0.f)) oc |= 2u;
    if (!((gw + p[0])   >= 0.f)) oc |= 4u;
    if (!((gw - p[1])   >= 0.f)) oc |= 8u;
    if (!((gw + p[1])   >= 0.f)) oc |= 16u;
    return oc;
}

/* Position-only guard-band clip (nvary == 0): keeps the 2KB varying ping-pong
 * buffers off the stack for depth-only and shadow-volume triangles.
 * plane_mask carries (oc0|oc1|oc2): by linearity of clip-space half-spaces, any
 * plane satisfied by all 3 input vertices is satisfied by every convex clip cut. */
SG_CLIP_NO_SLP
static int clip_frustum_pos_only(const float in_pos[3][4],
                                 float out_pos[SGL_CLIP_MAXV][4],
                                 float guard, unsigned plane_mask)
{
    float posA[SGL_CLIP_MAXV][4], posB[SGL_CLIP_MAXV][4];
    int n = 3;
    for (int i = 0; i < 3; ++i)
        clip_copy4(posA[i], in_pos[i]);

    float (*sp)[4] = posA, (*dp)[4] = posB;
    for (int plane = 0; plane < 5 && n > 0; ++plane) {
        if (!(plane_mask & (1u << plane))) continue;
        float d[SGL_CLIP_MAXV];
        int all_in = 1, any_in = 0;
        for (int i = 0; i < n; ++i) {
            d[i] = clip_plane_dist(sp[i], plane, guard);
            if (d[i] >= 0.f) any_in = 1;
            else             all_in = 0;
        }
        if (!any_in) return 0;
        if (all_in) continue;

        int m = 0;
        for (int i = 0; i < n; ++i) {
            int j = (i + 1 < n) ? i + 1 : 0;
            int in_i = d[i] >= 0.f, in_j = d[j] >= 0.f;
            if (in_i && m < SGL_CLIP_MAXV) {
                clip_copy4(dp[m], sp[i]);
                ++m;
            }
            if (in_i != in_j && m < SGL_CLIP_MAXV) {
                float t = d[i] / (d[i] - d[j]);
                clip_lerp4(dp[m], sp[i], sp[j], t);
                ++m;
            }
        }
        n = m;
        float (*tp)[4] = sp; sp = dp; dp = tp;
    }

    if (n < 3) return 0;
    if (n > SGL_CLIP_MAXV) n = SGL_CLIP_MAXV;
    for (int i = 0; i < n; ++i)
        clip_copy4(out_pos[i], sp[i]);
    return n;
}

/* Varying-carrying guard-band clip kept out-of-line so nvary == 0 (depth-only
 * and shadow-volume triangles) never allocates the 2KB varying ping-pong stack frame. */
SG_CLIP_NO_SLP
static __attribute__((noinline)) int clip_frustum_with_vary(
    const float in_pos[3][4], const float *const in_vary[3],
    int nvary, unsigned int vary_mask,
    float out_pos[SGL_CLIP_MAXV][4], float *out_vary,
    float guard, unsigned plane_mask)
{
    /* two ping-pong polygons: positions + flat varyings */
    float posA[SGL_CLIP_MAXV][4], posB[SGL_CLIP_MAXV][4];
    float varA[SGL_CLIP_MAXV * SGL_MAX_VARY], varB[SGL_CLIP_MAXV * SGL_MAX_VARY];

    int n = 3;
    for (int i = 0; i < 3; ++i) {
        clip_copy4(posA[i], in_pos[i]);
        clip_copy_vary_masked(varA + i * nvary, in_vary[i], nvary, vary_mask);
    }

    float (*sp)[4] = posA, (*dp)[4] = posB;
    float *sv = varA, *dv = varB;

    for (int plane = 0; plane < 5 && n > 0; ++plane) {
        if (!(plane_mask & (1u << plane))) continue;
        float d[SGL_CLIP_MAXV];
        int all_in = 1, any_in = 0;
        for (int i = 0; i < n; ++i) {
            d[i] = clip_plane_dist(sp[i], plane, guard);
            if (d[i] >= 0.f) any_in = 1;
            else             all_in = 0;
        }
        if (!any_in) return 0;
        if (all_in) continue;

        int m = 0;
        for (int i = 0; i < n; ++i) {
            int j = (i + 1 < n) ? i + 1 : 0;
            int in_i = d[i] >= 0.f, in_j = d[j] >= 0.f;
            if (in_i && m < SGL_CLIP_MAXV) {
                clip_copy4(dp[m], sp[i]);
                clip_copy_vary_masked(dv + m * nvary, sv + i * nvary, nvary, vary_mask);
                ++m;
            }
            if (in_i != in_j && m < SGL_CLIP_MAXV) {
                float t = d[i] / (d[i] - d[j]);
                clip_lerp4(dp[m], sp[i], sp[j], t);
                clip_lerp_vary_masked(dv + m * nvary, sv + i * nvary, sv + j * nvary, t, nvary, vary_mask);
                ++m;
            }
        }
        n = m;
        float (*tp)[4] = sp; sp = dp; dp = tp;
        float *tv = sv; sv = dv; dv = tv;
    }

    if (n < 3) return 0;
    if (n > SGL_CLIP_MAXV) n = SGL_CLIP_MAXV;
    for (int i = 0; i < n; ++i) {
        clip_copy4(out_pos[i], sp[i]);
        clip_copy_vary_masked(out_vary + i * nvary, sv + i * nvary, nvary, vary_mask);
    }
    return n;
}

SG_CLIP_NO_SLP
int sgl_clip_frustum_tri_masked(const float in_pos[3][4], const float *const in_vary[3],
                                int nvary, unsigned int vary_mask,
                                float out_pos[SGL_CLIP_MAXV][4], float *out_vary,
                                float guard)
{
    if (nvary > SGL_MAX_VARY) nvary = SGL_MAX_VARY;
    if (nvary < 0) nvary = 0;
    if (nvary > 0 && vary_mask) {
        unsigned int all_m = (nvary >= 32) ? ~0u : ((1u << nvary) - 1u);
        vary_mask &= all_m;
        if (!vary_mask) nvary = 0;
        else if (vary_mask == all_m) vary_mask = 0u;
    } else {
        vary_mask = 0u;
    }

    unsigned oc0 = clip_frustum_outcode(in_pos[0], guard);
    unsigned oc1 = clip_frustum_outcode(in_pos[1], guard);
    unsigned oc2 = clip_frustum_outcode(in_pos[2], guard);
    if (oc0 & oc1 & oc2) return 0;
    unsigned plane_mask = oc0 | oc1 | oc2;
    if (plane_mask == 0u) {
        for (int i = 0; i < 3; ++i) {
            clip_copy4(out_pos[i], in_pos[i]);
            if (nvary > 0) clip_copy_vary_masked(out_vary + i * nvary, in_vary[i], nvary, vary_mask);
        }
        return 3;
    }

    if (nvary == 0)
        return clip_frustum_pos_only(in_pos, out_pos, guard, plane_mask);

    return clip_frustum_with_vary(in_pos, in_vary, nvary, vary_mask, out_pos, out_vary, guard, plane_mask);
}

int sgl_clip_frustum_tri(const float in_pos[3][4], const float *const in_vary[3],
                         int nvary, float out_pos[SGL_CLIP_MAXV][4], float *out_vary,
                         float guard)
{
    return sgl_clip_frustum_tri_masked(in_pos, in_vary, nvary, 0u, out_pos, out_vary, guard);
}

#if !defined(SG_CLIP_ONLY)
#include "glsl.h"

#include <stdint.h>
#include <string.h>
#include <stdlib.h>

/* Post-transform vertex dedupe (see sg_vertex_prog_simt_dedup).
 * MIN_VERTS: below this the hash build outweighs the transforms saved.
 * MAX_PCT:   give up when uniques exceed this percentage of corners, i.e. when
 *            there is too little reuse for the expansion copies to pay off.
 *            A closed indexed mesh sits near 33%; 90% only rejects the
 *            pathological all-distinct case. */
#ifndef SGL_VS_DEDUP_MIN_VERTS
#define SGL_VS_DEDUP_MIN_VERTS 64
#endif

/* Runtime-settable so a test can render the SAME scene with the optimisation on
 * and off IN ONE PROCESS and compare exactly -- the only way to check a claim of
 * "bit-exact by construction", which is an argument, not a measurement. Read
 * once per DRAW, never per vertex, so this costs nothing measurable. Raise it
 * above any real draw's vertex count to disable the path. */
int sgl_vs_dedup_min_verts = SGL_VS_DEDUP_MIN_VERTS;

/* Defined below; declared here so the dedupe path can route its (already
 * shrunk) unique-vertex list through the hart pool too. */
static int sg_vertex_prog_simt_mt(GLsizei count, const int *idx,
                                  sgl_pvert *pv, float *vb,
                                  const sg_vertex_batch_desc *d);

static int sg_vertex_prog_simt_seq(GLsizei count, const int *idx,
                                   sgl_pvert *pv, float *vb,
                                   const sg_vertex_batch_desc *d,
                                   int check_min_count);

/* Parallel when the draw is big enough to amortise a dispatch, serial
 * otherwise. One place so every caller gets the same policy. */
#define SG_VS_SIMT(count, idx, pv, vb, d) \
    (sg_vertex_prog_simt_mt((count), (idx), (pv), (vb), (d)) || \
     sg_vertex_prog_simt_seq((count), (idx), (pv), (vb), (d), 1))
#ifndef SGL_VS_DEDUP_MAX_PCT
#define SGL_VS_DEDUP_MAX_PCT   90u
#endif

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  include "sg_math.h"
#  define SG_VERTEX_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define SG_VERTEX_VLMAX       ((size_t)(__riscv_v_fixed_vlen / 16))
#    define SG_VERTEX_VLMAX_E32M4 ((size_t)(__riscv_v_fixed_vlen / 8))
#  else
#    define SG_VERTEX_VLMAX       (__riscv_vsetvlmax_e32m2())
#    define SG_VERTEX_VLMAX_E32M4 (__riscv_vsetvlmax_e32m4())
#  endif
#else
#  define SG_VERTEX_RVV 0
#endif

#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#endif

volatile unsigned long sgl_dbg_vs_simt = 0;
volatile unsigned long sgl_dbg_vs_scalar = 0;
volatile unsigned long sgl_dbg_vs_cache_hit = 0;
volatile unsigned long sgl_dbg_vs_cache_miss = 0;
volatile unsigned long sgl_prof_vs_simt_draws = 0, sgl_prof_vs_simt_verts = 0;

/* Draw-size distribution for the vertex stage.
 *
 * The vertex transform is the last SERIAL stage in the frame: FrameBin moved
 * raster onto all harts, but pv[] is still built on the submitting hart while
 * the other five idle (~800ms serial against ~2489ms parallel raster).
 *
 * How to fix it depends entirely on the SHAPE of the workload, which the mean
 * cannot tell you: 91761 verts over 994 draws averages 92, comfortably under
 * any per-draw MT threshold -- but if a handful of large draws carry most of
 * the vertices, dispatching just those to the hart pool is a few lines, whereas
 * a uniform distribution forces the full deferred-vertex refactor (copy
 * attributes at record time, transform in parallel at flush; it cannot simply
 * defer the FETCH because Doom 3 uses client-side arrays -- vbo:0 every frame --
 * and refills them between draws).
 *
 * So: count draws and verts per size bucket, and report what fraction of all
 * vertices live in draws big enough to be worth dispatching. Buckets are
 * powers of two from <64 up to >=4096. */
#define SGL_VS_HIST_BUCKETS 8
volatile unsigned long sgl_prof_vs_hist_draws[SGL_VS_HIST_BUCKETS];
volatile unsigned long sgl_prof_vs_hist_verts[SGL_VS_HIST_BUCKETS];

static void sg_vs_hist_add(GLsizei count)
{
    unsigned b = 0;
    unsigned long c = (unsigned long)(count > 0 ? count : 0);
    unsigned long n = c >> 6;            /* bucket 0 = <64 */
    while (n && b < SGL_VS_HIST_BUCKETS - 1) { n >>= 1; ++b; }
    sgl_prof_vs_hist_draws[b]++;
    sgl_prof_vs_hist_verts[b] += c;
}
volatile unsigned long sgl_prof_vs_scalar_draws = 0, sgl_prof_vs_scalar_verts = 0;

typedef struct {
    alignas(SG_RVV_ALIGN) float c[GLSL_MAX_ATTRIBS][4][SGL_SIMT_LANES];
} sg_vertex_attr_soa;

static void sg_vertex_fetch_4(void *fetch_ctx, sg_vertex_fetch_fn fetch, int loc, int vi, float out[4])
{
    static const float def[4] = {0, 0, 0, 1};
    fetch(fetch_ctx, loc, vi, out, 4, def);
}

/* Runtime-tunable register-group split policy for the VS SIMT path.
 * Defaults are exported for benchmark-driven tuning and kept stable so existing
 * behavior is unchanged unless explicitly overridden via
 * sg_vertex_simt_lmul_policy_set().
 */
static sg_vertex_simt_lmul_policy g_vs_simt_policy;
static int g_vs_simt_policy_set;

sg_vertex_simt_lmul_policy sg_vertex_simt_lmul_policy_default(void)
{
#if SG_VERTEX_RVV
    int lanes = sgl_rvv_batch_lanes_m2();
#else
    int lanes = SGL_SIMT_LANES;
#endif
    sg_vertex_simt_lmul_policy p = {
        16, 32, lanes / 4,
        16, 32, lanes / 2,
        lanes
    };
    return p;
}

sg_vertex_simt_lmul_policy sg_vertex_simt_lmul_policy_get(void)
{
    return g_vs_simt_policy_set ? g_vs_simt_policy : sg_vertex_simt_lmul_policy_default();
}

void sg_vertex_simt_lmul_policy_set(const sg_vertex_simt_lmul_policy *policy)
{
    g_vs_simt_policy_set = policy != NULL;
    if (!policy) return;
    g_vs_simt_policy = *policy;
    if (g_vs_simt_policy.quarter_lanes < 1) g_vs_simt_policy.quarter_lanes = 1;
    if (g_vs_simt_policy.half_lanes < 1) g_vs_simt_policy.half_lanes = 1;
    if (g_vs_simt_policy.full_lanes < 1) g_vs_simt_policy.full_lanes = 1;
    if (g_vs_simt_policy.quarter_lanes > g_vs_simt_policy.half_lanes)
        g_vs_simt_policy.quarter_lanes = g_vs_simt_policy.half_lanes;
    if (g_vs_simt_policy.half_lanes > g_vs_simt_policy.full_lanes)
        g_vs_simt_policy.half_lanes = g_vs_simt_policy.full_lanes;
}

int sg_vertex_simt_pressure_score(const glsl_program *gp, int attr_slots, int used_vary)
{
    if (!gp || !glsl_vs_simt_ok(gp)) return 0;
    if (gp->linked && attr_slots == gp->vs_attr_slots && used_vary == gp->nvaryfloats)
        return gp->vs_pressure_score;
    const ir_prog *ir = &gp->vs_ir;
    int score = attr_slots * 3 + used_vary * 2 + ir->nlocal + ir->nreg + ir->ninst / 2;

    for (int i = 0; i < ir->ninst; ++i) {
        const ir_inst *o = &ir->inst[i];
        if (o->op == IR_LOADU && o->i1 > 4) score += 8;
        if (o->op == IR_BIN && o->i0 == '*') score += 5;
        if (o->op == IR_BUILTIN) {
            switch (o->i0) {
            case BI_NORMALIZE:
            case BI_DISTANCE:
            case BI_LENGTH:
            case BI_REFLECT:
            case BI_SMOOTHSTEP:
                score += 6;
                break;
            case BI_TEXTURE2D:
            case BI_TEXTURE2DPROJ:
            case BI_TEXTURECUBE:
                score += 12;
                break;
            default:
                score += 2;
                break;
            }
        }
    }

    return score;
}

/* Active-lane batch policy used for the VS SIMT hot-path. The current VS
 * kernels still use m2 register groups; this does not change their LMUL.
 *   - high register pressure -> quarter width
 *   - medium register pressure -> half width
 *   - default -> full width.
 */
int sg_vertex_simt_chunk_lanes_for(const glsl_program *gp, int attr_slots, int used_vary)
{
    if (!gp || !glsl_vs_simt_ok(gp)) return 1;

    int pressure = (gp->linked && attr_slots == gp->vs_attr_slots && used_vary == gp->nvaryfloats)
        ? gp->vs_pressure_score
        : sg_vertex_simt_pressure_score(gp, attr_slots, used_vary);
    if (!g_vs_simt_policy_set) {
#if SG_VERTEX_RVV
        int lanes = sgl_rvv_batch_lanes_m2();
#else
        int lanes = SGL_SIMT_LANES;
#endif
        if (pressure >= 256 || attr_slots > 16 || used_vary > 32)
            return lanes / 4;
        if (pressure >= 192)
            return lanes / 2;
        return lanes;
    }

    const sg_vertex_simt_lmul_policy *policy = &g_vs_simt_policy;
    if (pressure >= 256 ||
        attr_slots > policy->quarter_attr_slots ||
        used_vary > policy->quarter_vary_slots)
        return policy->quarter_lanes;
    if (pressure >= 192 ||
        attr_slots > policy->half_attr_slots ||
        used_vary > policy->half_vary_slots)
        return policy->half_lanes;
    return policy->full_lanes;
}

static __attribute__((noinline)) void sg_vertex_prog_once(
    sgl_pvert *dst, int vi, float *varybuf, const sg_vertex_batch_desc *d)
{
    float attribs[GLSL_MAX_ATTRIBS][4];
    float clip[4];
    float vary_dump[SGL_MAX_VARY];
    int direct = (d->nvary_out > 0 && varybuf && !d->vary_mask);
    float *vout = direct ? varybuf : vary_dump;

    for (int i = 0; i < GLSL_MAX_ATTRIBS && i < SGL_MAX_VERTEX_ATTRIBS; ++i) {
        sg_vertex_fetch_4(d->fetch_ctx, d->fetch, i, vi, attribs[i]);
    }

    glsl_run_vertex(d->gp, (const float (*)[4])attribs, clip, vout);

    if (d->nvary_out > 0 && varybuf && d->vary_mask) {
        unsigned int all_m = (d->nvary_out >= 32) ? ~0u : ((1u << d->nvary_out) - 1u);
        unsigned int m = d->vary_mask & all_m;
        while (m) {
            int k = sgl_ctz32(m);
            m &= m - 1u;
            varybuf[k] = vary_dump[k];
        }
    }

    float invw = (clip[3] != 0.f) ? 1.f / clip[3] : 1.f;
    float ndcx = clip[0] * invw;
    float ndcy = clip[1] * invw;
    float ndcz = clip[2] * invw;

    dst->x = (float)d->vp_x + (ndcx * 0.5f + 0.5f) * (float)d->vp_w;
    dst->y = (float)d->vp_y + (1.f - (ndcy * 0.5f + 0.5f)) * (float)d->vp_h;
    dst->z = d->depth_near + (ndcz * 0.5f + 0.5f) * (d->depth_far - d->depth_near);   /* glDepthRangef (C4) */
    dst->invw = invw;
    dst->vary = (d->nvary_out > 0) ? varybuf : NULL;
}

#if SG_VERTEX_RVV
/* Compute viewport+depth+invw at full VLMAX (inline AVX2 gvec on QEMU TCG) and
 * store only store_vl elements so small draws and tails never drop out of gvec. */
static inline void sg_vertex_postprocess_chunk_m2(sgl_pvert *dst, const float *clip,
                                                  int off, size_t calc_vl, size_t store_vl,
                                                  float vpx, float vpy,
                                                  float vpw, float vph,
                                                  float zn, float zs)
{
    vfloat32m2_t w = __riscv_vle32_v_f32m2(&clip[3 * SGL_SIMT_LANES + off], calc_vl);
    vfloat32m2_t invw = __riscv_vfrdiv_vf_f32m2(w, 1.f, calc_vl);
    invw = __riscv_vfmerge_vfm_f32m2(invw, 1.f, __riscv_vmfeq_vf_f32m2_b16(w, 0.f, calc_vl), calc_vl);

    vfloat32m2_t ndcx = __riscv_vfmul_vv_f32m2(
        __riscv_vle32_v_f32m2(&clip[0 * SGL_SIMT_LANES + off], calc_vl), invw, calc_vl);
    vfloat32m2_t ndcy = __riscv_vfmul_vv_f32m2(
        __riscv_vle32_v_f32m2(&clip[1 * SGL_SIMT_LANES + off], calc_vl), invw, calc_vl);
    vfloat32m2_t ndcz = __riscv_vfmul_vv_f32m2(
        __riscv_vle32_v_f32m2(&clip[2 * SGL_SIMT_LANES + off], calc_vl), invw, calc_vl);

    vfloat32m2_t x = __riscv_vfmul_vf_f32m2(
        __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(ndcx, 0.5f, calc_vl), 0.5f, calc_vl), vpw, calc_vl);
    x = __riscv_vfadd_vf_f32m2(x, vpx, calc_vl);

    vfloat32m2_t y = __riscv_vfmul_vf_f32m2(
        __riscv_vfrsub_vf_f32m2(__riscv_vfmul_vf_f32m2(ndcy, 0.5f, calc_vl), 0.5f, calc_vl), vph, calc_vl);
    y = __riscv_vfadd_vf_f32m2(y, vpy, calc_vl);

    vfloat32m2_t z = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(ndcz, 0.5f, calc_vl), 0.5f, calc_vl);
    z = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(z, zs, calc_vl), zn, calc_vl);   /* depth range */

    _Static_assert(offsetof(sgl_pvert, y) == offsetof(sgl_pvert, x) + sizeof(float) &&
                   offsetof(sgl_pvert, z) == offsetof(sgl_pvert, x) + 2 * sizeof(float) &&
                   offsetof(sgl_pvert, invw) == offsetof(sgl_pvert, x) + 3 * sizeof(float),
                   "projected position must be four consecutive floats");
    vfloat32m2x4_t xyzw = __riscv_vcreate_v_f32m2x4(x, y, z, invw);
    __riscv_vssseg4e32_v_f32m2x4(&dst->x, sizeof(*dst), xyzw, store_vl);
}

static inline void sg_vertex_store_vary_chunk_m2(float *vdst, ptrdiff_t vstr,
                                                 const sg_vary_soa *vary_soa,
                                                 int off, size_t l,
                                                 int vary_copy, int vstride,
                                                 unsigned int vary_mask)
{
    if (vary_mask) {
        unsigned int m = vary_mask;
        while (m) {
            int k = sgl_ctz32(m);
            m &= m - 1u;
            __riscv_vsse32_v_f32m2(vdst + k, vstr,
                                   __riscv_vle32_v_f32m2(&vary_soa->c[k][off], l), l);
        }
    } else {
        for (int k = 0; k < vary_copy; ++k)
            __riscv_vsse32_v_f32m2(vdst + k, vstr,
                                   __riscv_vle32_v_f32m2(&vary_soa->c[k][off], l), l);
        if (vstride > vary_copy) {
            vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, l);
            for (int k = vary_copy; k < vstride; ++k)
                __riscv_vsse32_v_f32m2(vdst + k, vstr, z, l);
        }
    }
}
#endif

static void sg_vertex_postprocess_batch(sgl_pvert *pv, GLsizei base, int vl,
                                        const float *clip,
                                        const sg_vertex_batch_desc *d)
{
    /* glDepthRangef: window-Z = near + z01*(far-near). Threaded as params (keeps
     * sg_vertex.c decoupled from the GL context). Default [0,1] => identity. */
    const float zn = d->depth_near, zs = d->depth_far - d->depth_near;
    const float vpx = (float)d->vp_x, vpy = (float)d->vp_y;
    const float vpw = (float)d->vp_w, vph = (float)d->vp_h;
#if SG_VERTEX_RVV
    const size_t vlmax = SG_VERTEX_VLMAX;
    if (vl == (int)vlmax) {
        sg_vertex_postprocess_chunk_m2(pv + base, clip, 0, vlmax, vlmax, vpx, vpy, vpw, vph, zn, zs);
        return;
    }
    if (vl > 0 && vl < (int)vlmax) {
        size_t l = __riscv_vsetvl_e32m2((size_t)vl);
        sg_vertex_postprocess_chunk_m2(pv + base, clip, 0, vlmax, l, vpx, vpy, vpw, vph, zn, zs);
        return;
    }
#  if !defined(__riscv_v_fixed_vlen)
    for (int i = 0; i < vl; ) {
        size_t l = __riscv_vsetvl_e32m2((size_t)(vl - i));
        sg_vertex_postprocess_chunk_m2(pv + base + i, clip, i, l, l, vpx, vpy, vpw, vph, zn, zs);
        i += (int)l;
    }
#  endif
#else
    for (int lane = 0; lane < vl; ++lane) {
        float w = clip[3 * SGL_SIMT_LANES + lane];
        float invw = (w != 0.f) ? 1.f / w : 1.f;
        float ndcx = clip[0 * SGL_SIMT_LANES + lane] * invw;
        float ndcy = clip[1 * SGL_SIMT_LANES + lane] * invw;
        float ndcz = clip[2 * SGL_SIMT_LANES + lane] * invw;
        pv[base + lane].x = vpx + (ndcx * 0.5f + 0.5f) * vpw;
        pv[base + lane].y = vpy + (1.f - (ndcy * 0.5f + 0.5f)) * vph;
        pv[base + lane].z = zn + (ndcz * 0.5f + 0.5f) * zs;
        pv[base + lane].invw = invw;
    }
#endif
}

#if SG_VERTEX_RVV
static inline void sg_vertex_pad_idx(int idx_pad[SGL_SIMT_LANES],
                                     const int *src, int vl, int pad_vl)
{
    int last = src[vl - 1];
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC novector
#endif
    for (int i = 0; i < vl; ++i) idx_pad[i] = src[i];
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC novector
#endif
    for (int i = vl; i < pad_vl; ++i) idx_pad[i] = last;
}

/* Position-only SIMT fast path for depth-only / shadow-prepass draws
 * (nvary_out == 0) whose classified gl4es VS kernel computes
 * gl_Position = MVP * Vertex. Fetches ONLY the position attribute, pads tail
 * chunks to compile-time VLMAX so fetch+MVP+viewport math stay 100% inline
 * AVX2, and skips all varying computation, SoA->AoS transpose, and vb[] writes. */
static __attribute__((noinline)) int sg_vertex_prog_simt_pos_only(
    GLsizei count, const int *idx, sgl_pvert *pv,
    const sg_vertex_batch_desc *d)
{
    glsl_program *gp = d->gp;
    const sg_vertex_fetch_batch_fn fetch_batch = d->fetch_batch;
    if (!gp->vs_kernel || !fetch_batch) return 0;
    int vloc = gp->kernel_binding[KB_Vertex];
    int mi = gp->kernel_binding[KB_ModelViewProjectionMatrix];
    if (vloc < 0 || vloc >= SGL_MAX_VERTEX_ATTRIBS ||
        mi < 0 || mi >= gp->nuni || gp->uni[mi].type != T_MAT4)
        return 0;

    static const float def[4] = {0, 0, 0, 1};
    void *const fetch_ctx = d->fetch_ctx;
    const float *const mvp = &gp->ustore[gp->uni[mi].offset];
    const size_t vlmax = SG_VERTEX_VLMAX;
    const int batch_lanes = (int)vlmax;
    alignas(SG_RVV_ALIGN) float pos[4][SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) int idx_pad[SGL_SIMT_LANES];
    sg_vec4_soa clip_soa;
    float *clip = &clip_soa.c[0][0];

    for (GLsizei base = 0; base < count; base += batch_lanes) {
        int vl = (count - base > batch_lanes) ? batch_lanes : (int)(count - base);
        const int *bidx = idx + base;
        if (vl < batch_lanes) {
            sg_vertex_pad_idx(idx_pad, bidx, vl, batch_lanes);
            bidx = idx_pad;
        }
        uint64_t pf_g0 = sgl_prof_now();
        fetch_batch(fetch_ctx, vloc, bidx, batch_lanes,
                    pos[0], pos[1], pos[2], pos[3], def);
        if (sgl_prof_enabled)
            __atomic_fetch_add(&sgl_prof_vs_gather, sgl_prof_now() - pf_g0, __ATOMIC_RELAXED);

        vfloat32m2_t px = __riscv_vle32_v_f32m2(pos[0], vlmax);
        vfloat32m2_t py = __riscv_vle32_v_f32m2(pos[1], vlmax);
        vfloat32m2_t pz = __riscv_vle32_v_f32m2(pos[2], vlmax);
        vfloat32m2_t pw = __riscv_vle32_v_f32m2(pos[3], vlmax);
        sgl_rvv_mat4xvec4_m2(&clip_soa.c[0], &clip_soa.c[1],
                             &clip_soa.c[2], &clip_soa.c[3],
                             mvp, px, py, pz, pw, vlmax);
        if (sgl_diag_enabled) sgl_dbg_vs_simt += (unsigned long)vl;
        sg_vertex_postprocess_batch(pv, base, vl, clip, d);
        for (int lane = 0; lane < vl; ++lane)
            pv[base + lane].vary = NULL;
    }
    return 1;
}
#endif

static __attribute__((noinline)) void sg_vertex_fetch_attr_scalar_lane(
    const sg_vertex_batch_desc *d, int loc, const int *idx, int vl, int pad_vl,
    float *c0, float *c1, float *c2, float *c3)
{
    static const float def[4] = {0, 0, 0, 1};
    for (int lane = 0; lane < vl; ++lane) {
        float a[4];
        if (loc < SGL_MAX_VERTEX_ATTRIBS) sg_vertex_fetch_4(d->fetch_ctx, d->fetch, loc, idx[lane], a);
        else { a[0] = def[0]; a[1] = def[1]; a[2] = def[2]; a[3] = def[3]; }
        c0[lane] = a[0]; c1[lane] = a[1]; c2[lane] = a[2]; c3[lane] = a[3];
    }
    if (pad_vl > vl && vl > 0) {
        float a0 = c0[vl - 1], a1 = c1[vl - 1], a2 = c2[vl - 1], a3 = c3[vl - 1];
        for (int lane = vl; lane < pad_vl; ++lane) {
            c0[lane] = a0; c1[lane] = a1; c2[lane] = a2; c3[lane] = a3;
        }
    }
}

static __attribute__((noinline)) void sg_vertex_prog_simt_novary(
    GLsizei count, const int *idx, sgl_pvert *pv,
    const sg_vertex_batch_desc *d, int simt_lanes, int batch_lanes)
{
    static const float def[4] = {0, 0, 0, 1};
    glsl_program *const gp = d->gp;
    const int *const used_locs = gp->vs_used_locs;
    const int nused_locs = gp->vs_nused_locs;
    const int compact_attr = gp->vs_compact_attr;
    const int attr_slots = gp->vs_attr_slots;
    const int *const loc_to_attr = gp->vs_loc_to_attr;
    const sg_vertex_fetch_batch_fn fetch_batch = d->fetch_batch;
    void *const fetch_ctx = d->fetch_ctx;
    sg_vertex_attr_soa attrs_soa;
    float *attrs = &attrs_soa.c[0][0][0];
    sg_vec4_soa clip_soa;
    float *clip = &clip_soa.c[0][0];
#if SG_VERTEX_RVV
    alignas(SG_RVV_ALIGN) int idx_pad[SGL_SIMT_LANES];
    const int pad_full = (simt_lanes == batch_lanes);
#else
    (void)batch_lanes;
#endif

    for (GLsizei base = 0; base < count; base += simt_lanes) {
        int vl = (count - base > simt_lanes) ? simt_lanes : (int)(count - base);
        int run_vl = vl;
        const int *bidx = idx + base;
#if SG_VERTEX_RVV
        if (pad_full && vl < batch_lanes) {
            sg_vertex_pad_idx(idx_pad, bidx, vl, batch_lanes);
            bidx = idx_pad;
            run_vl = batch_lanes;
        }
#endif
        uint64_t pf_g0 = sgl_prof_now();
        for (int u = 0; u < nused_locs; ++u) {
            int loc = used_locs[u];
            if (loc >= GLSL_MAX_ATTRIBS) continue;
            int row = compact_attr ? u : loc;
            if (row < 0 || row >= attr_slots) continue;
            if (fetch_batch && loc < SGL_MAX_VERTEX_ATTRIBS) {
                fetch_batch(fetch_ctx, loc, bidx, run_vl,
                            attrs_soa.c[row][0], attrs_soa.c[row][1],
                            attrs_soa.c[row][2], attrs_soa.c[row][3], def);
            } else {
                sg_vertex_fetch_attr_scalar_lane(d, loc, idx + base, vl, run_vl,
                                                 attrs_soa.c[row][0], attrs_soa.c[row][1],
                                                 attrs_soa.c[row][2], attrs_soa.c[row][3]);
            }
        }
        if (sgl_prof_enabled) __atomic_fetch_add(&sgl_prof_vs_gather, sgl_prof_now() - pf_g0, __ATOMIC_RELAXED);

        if (compact_attr) glsl_run_vertex_simt_mapped(gp, attrs, loc_to_attr, run_vl, clip, 0);
        else glsl_run_vertex_simt(gp, attrs, run_vl, clip, 0);
        if (sgl_diag_enabled) sgl_dbg_vs_simt += (unsigned long)vl;
        sg_vertex_postprocess_batch(pv, base, vl, clip, d);
        for (int lane = 0; lane < vl; ++lane)
            pv[base + lane].vary = NULL;
    }
}

static __attribute__((noinline)) int sg_vertex_prog_simt_seq(
    GLsizei count, const int *idx, sgl_pvert *pv, float *vb,
    const sg_vertex_batch_desc *d, int check_min_count)
{
    glsl_program *const gp = d->gp;
    if (count < 1 || !idx || !pv || !gp || !d->fetch)
        return 0;
    if (!glsl_vs_simt_ok(gp))
        return 0;

    int used_vary = glsl_num_varying_floats(gp);
    if (used_vary < 0) used_vary = 0;
    if (used_vary > SGL_MAX_VARY)
        return 0;

    int nvary_out = d->nvary_out;
    if (nvary_out < 0) nvary_out = 0;
    if (nvary_out > used_vary) nvary_out = used_vary;
    const int vstride = d->vstride;
    if (nvary_out > 0 && (!vb || nvary_out > vstride || vstride <= 0))
        return 0;

#if SG_VERTEX_RVV
    if (nvary_out == 0 && sg_vertex_prog_simt_pos_only(count, idx, pv, d))
        return 1;
#endif

    const int *const used_locs = gp->vs_used_locs;
    const int nused_locs = gp->vs_nused_locs;
    const int compact_attr = gp->vs_compact_attr;
    const int attr_slots = gp->vs_attr_slots;
    const int *const loc_to_attr = gp->vs_loc_to_attr;
    int simt_lanes = sg_vertex_simt_chunk_lanes_for(gp, attr_slots, used_vary);
#if SG_VERTEX_RVV
    const int batch_lanes = (int)SG_VERTEX_VLMAX;
#else
    const int batch_lanes = SGL_SIMT_LANES;
#endif
    if (simt_lanes < 1 || simt_lanes > batch_lanes) simt_lanes = batch_lanes;
    /* Register-resident kernels have no generic IR register-file setup and win
     * even on a single triangle. Keep the two-chunk crossover for top-level
     * serial generic VM calls. */
    if (check_min_count && !gp->vs_kernel && count < (GLsizei)(simt_lanes * 2))
        return 0;

    if (used_vary == 0) {
        sg_vertex_prog_simt_novary(count, idx, pv, d, simt_lanes, batch_lanes);
        return 1;
    }

    static const float def[4] = {0, 0, 0, 1};
    const sg_vertex_fetch_batch_fn fetch_batch = d->fetch_batch;
    void *const fetch_ctx = d->fetch_ctx;
    sg_vertex_attr_soa attrs_soa;
    float *attrs = &attrs_soa.c[0][0][0];
    sg_vec4_soa clip_soa;
    float *clip = &clip_soa.c[0][0];
    sg_vary_soa vary_soa;
    float *vary_src = &vary_soa.c[0][0];
#if SG_VERTEX_RVV
    alignas(SG_RVV_ALIGN) int idx_pad[SGL_SIMT_LANES];
    const int pad_full = (simt_lanes == batch_lanes);
    const size_t vlmax = SG_VERTEX_VLMAX;
    const ptrdiff_t vstr = (ptrdiff_t)vstride * (ptrdiff_t)sizeof(float);
#endif

    const int vary_copy = nvary_out < vstride ? nvary_out : vstride;
    unsigned int all_vary_mask = (vary_copy >= 32) ? ~0u : (vary_copy > 0 ? ((1u << vary_copy) - 1u) : 0u);
    unsigned int write_mask = (d->vary_mask && nvary_out > 0) ? (d->vary_mask & all_vary_mask) : 0u;
    if (write_mask == all_vary_mask) write_mask = 0u;

    for (GLsizei base = 0; base < count; base += simt_lanes) {
        int vl = (count - base > simt_lanes) ? simt_lanes : (int)(count - base);
        int run_vl = vl;
        const int *bidx = idx + base;
#if SG_VERTEX_RVV
        /* Pad partial tail / small draws (< VLMAX) with the last valid vertex
         * index so attribute gather, VS kernel/VM, and viewport math all run
         * at compile-time VLMAX (100% inline AVX2 on patched QEMU). */
        if (pad_full && vl < batch_lanes) {
            sg_vertex_pad_idx(idx_pad, bidx, vl, batch_lanes);
            bidx = idx_pad;
            run_vl = batch_lanes;
        }
#endif
        uint64_t pf_g0 = sgl_prof_now();
        for (int u = 0; u < nused_locs; ++u) {
            int loc = used_locs[u];
            if (loc >= GLSL_MAX_ATTRIBS) continue;
            int row = compact_attr ? u : loc;
            if (row < 0 || row >= attr_slots) continue;
            if (fetch_batch && loc < SGL_MAX_VERTEX_ATTRIBS) {
                fetch_batch(fetch_ctx, loc, bidx, run_vl,
                            attrs_soa.c[row][0], attrs_soa.c[row][1],
                            attrs_soa.c[row][2], attrs_soa.c[row][3], def);
            } else {
                sg_vertex_fetch_attr_scalar_lane(d, loc, idx + base, vl, run_vl,
                                                 attrs_soa.c[row][0], attrs_soa.c[row][1],
                                                 attrs_soa.c[row][2], attrs_soa.c[row][3]);
            }
        }
        if (sgl_prof_enabled) __atomic_fetch_add(&sgl_prof_vs_gather, sgl_prof_now() - pf_g0, __ATOMIC_RELAXED);

        if (compact_attr) glsl_run_vertex_simt_mapped(gp, attrs, loc_to_attr, run_vl, clip, vary_src);
        else glsl_run_vertex_simt(gp, attrs, run_vl, clip, vary_src);
        if (sgl_diag_enabled) sgl_dbg_vs_simt += (unsigned long)vl;
        sg_vertex_postprocess_batch(pv, base, vl, clip, d);
        if (nvary_out == 0) {
            for (int lane = 0; lane < vl; ++lane)
                pv[base + lane].vary = NULL;
            continue;
        }
        float *vbase = vb + (size_t)base * (size_t)vstride;
        for (int lane = 0; lane < vl; ++lane)
            pv[base + lane].vary = vbase + (size_t)lane * (size_t)vstride;
#if SG_VERTEX_RVV
        if (vl == (int)vlmax) {
            sg_vertex_store_vary_chunk_m2(vbase, vstr, &vary_soa, 0, vlmax,
                                          vary_copy, vstride, write_mask);
        } else {
            for (int i = 0; i < vl; ) {
                size_t l = __riscv_vsetvl_e32m2((size_t)(vl - i));
                sg_vertex_store_vary_chunk_m2(vbase + (size_t)i * (size_t)vstride,
                                              vstr, &vary_soa, i, l,
                                              vary_copy, vstride, write_mask);
                i += (int)l;
            }
        }
#else
        if (write_mask) {
            for (int lane = 0; lane < vl; ++lane) {
                float *vary = vbase + (size_t)lane * (size_t)vstride;
                unsigned int m = write_mask;
                while (m) {
                    int k = sgl_ctz32(m);
                    m &= m - 1u;
                    vary[k] = vary_soa.c[k][lane];
                }
            }
        } else {
            for (int lane = 0; lane < vl; ++lane) {
                float *vary = vbase + (size_t)lane * (size_t)vstride;
                for (int k = 0; k < vary_copy; ++k) vary[k] = vary_soa.c[k][lane];
                for (int k = vary_copy; k < vstride; ++k) vary[k] = 0.f;
            }
        }
#endif
    }
    return 1;
}

/* Count slots for a hash table with at most 50% occupancy. */
static size_t sg_vs_cache_capacity(GLsizei count)
{
    size_t cap = 1;
    while (cap < (size_t)count * 2u) {
        if (cap > SIZE_MAX / 2u) return 0;
        cap *= 2u;
    }
    return cap;
}

static __attribute__((noinline)) int sg_vertex_prog_simt_dedup(
    GLsizei count, const int *idx, sgl_pvert *pv, float *vb,
    const sg_vertex_batch_desc *d)
{
    /* Below this the hash build costs more than the transforms it saves. */
    if (count < sgl_vs_dedup_min_verts || d->vstride < 0)
        return 0;
    if (!glsl_vs_simt_ok(d->gp))
        return 0;
    size_t cap = sg_vs_cache_capacity(count);
    if (!cap) return 0;
    size_t mark = sg_frame_mark();

    int *slot = sg_frame_alloc_array(cap, sizeof(*slot));
    int *uidx = sg_frame_alloc_array((size_t)count, sizeof(*uidx));
    int *map = sg_frame_alloc_array((size_t)count, sizeof(*map));
    if (!slot || !uidx || !map) {
        sg_frame_rewind(mark);
        return 0;
    }
#if SG_VERTEX_RVV
    {
        const size_t vlmax = SG_VERTEX_VLMAX_E32M4;
        vint32m4_t neg1 = __riscv_vmv_v_x_i32m4(-1, vlmax);
        size_t i = 0;
        for (; cap - i >= vlmax; i += vlmax)
            __riscv_vse32_v_i32m4(slot + i, neg1, vlmax);
        if (i < cap) {
            size_t l = __riscv_vsetvl_e32m4(cap - i);
            __riscv_vse32_v_i32m4(slot + i, neg1, l);
        }
    }
#else
    for (size_t i = 0; i < cap; ++i) slot[i] = -1;
#endif

    const size_t cap_mask = cap - 1u;
    GLsizei nuniq = 0;
    for (GLsizei i = 0; i < count; ++i) {
        int key = idx[i];
        size_t h = ((unsigned)key * 2654435761u) & cap_mask;
        while (slot[h] >= 0 && uidx[slot[h]] != key) h = (h + 1u) & cap_mask;
        if (slot[h] < 0) {
            slot[h] = nuniq;
            uidx[nuniq] = key;
            ++nuniq;
        }
        map[i] = slot[h];
    }

    /* Not enough reuse to be worth the copies. A closed mesh sits near 3x; this
     * bails out on the degenerate "every corner distinct" case, where deduping
     * would be pure overhead. */
    if ((uint64_t)nuniq * 100u > (uint64_t)count * SGL_VS_DEDUP_MAX_PCT) {
        sg_frame_rewind(mark);
        return 0;
    }

    sgl_pvert *upv = sg_frame_alloc_array((size_t)nuniq, sizeof(*upv));
    if (!upv) {
        sg_frame_rewind(mark);
        return 0;
    }

    /* Write unique vertices' varyings directly into the caller's frame-arena vb[]
     * (nuniq <= count, and pv[].vary is immutable const float *). Expanding corners
     * then copies only the 24B sgl_pvert struct with ZERO varying memcpy and 3x
     * tighter varying cache locality downstream. Bit-identical. */
    if (!SG_VS_SIMT(nuniq, uidx, upv, vb, d)) {
        sg_frame_rewind(mark);
        return 0;
    }

    for (GLsizei i = 0; i < count; ++i)
        pv[i] = upv[map[i]];

    if (sgl_diag_enabled) {
        sgl_dbg_vs_cache_hit  += (unsigned long)(count - nuniq);
        sgl_dbg_vs_cache_miss += (unsigned long)nuniq;
    }

    sg_frame_rewind(mark);
    return 1;
}

#ifndef SGL_VS_MT_MIN_VERTS
/* 256 unique verts: Pass 5 [nsprof] showed lowering to 96 regressed vertex time
 * by +10 ms/f (22.7 -> 32.8 ms/f at VLEN=256) because waking 7 worker harts for
 * 96-255 vert draws costs more in barrier sync than it saves. */
#define SGL_VS_MT_MIN_VERTS 256
#endif

/* Runtime-settable, same reasoning as sgl_vs_dedup_min_verts above. */
int sgl_vs_mt_min_verts = SGL_VS_MT_MIN_VERTS;

typedef struct {
    GLsizei count;
    const int *idx;
    sgl_pvert *pv;
    float *vb;
    const sg_vertex_batch_desc *d;
    volatile int failed;
} sg_vs_mt_ctx;

#if defined(SGL_BAREMETAL)
static void sg_vs_mt_work(void *vctx, int worker, int nworkers)
{
    sg_vs_mt_ctx *c = (sg_vs_mt_ctx *)vctx;
    int lo, hi;

    if (!sg_vs_mt_range((int)c->count, worker, nworkers, &lo, &hi))
        return;

    float *vb_slice = (c->vb && c->d->vstride > 0)
        ? (c->vb + (size_t)lo * (size_t)c->d->vstride) : NULL;
    if (!sg_vertex_prog_simt_seq(hi - lo, c->idx + lo, c->pv + lo, vb_slice, c->d, 0))
        __atomic_store_n(&c->failed, 1, __ATOMIC_RELAXED);
}
#endif

static int sg_vertex_prog_simt_mt(GLsizei count, const int *idx,
                                  sgl_pvert *pv, float *vb,
                                  const sg_vertex_batch_desc *d)
{
#if defined(SGL_BAREMETAL)
    sg_vs_mt_ctx c;

    {
        /* BAREMETAL_TILE_AB=5: even frames 64 vertices, odd frames 256 (the
         * default), to find the per-draw dispatch break-even. */
        extern int sgl_mt_tile_ab, sgl_mt_tile_ab_phase;
        int min_verts = sgl_vs_mt_min_verts;
        if (sgl_mt_tile_ab == 5) min_verts = (sgl_mt_tile_ab_phase & 1) ? 256 : 64;
        if (count < min_verts)
            return 0;
    }
    /* Re-entering sg_mt_sched_run() from inside a parallel section deadlocks on
     * its single gen/done handshake. */
    if (sg_mt_sched_busy() || sg_mt_sched_nharts() < 2)
        return 0;
    /* Every worker must agree to take the SIMT path, or some ranges would be
     * transformed and others left untouched. Ask once, up front. */
    if (!glsl_vs_simt_ok(d->gp))
        return 0;

    c.count = count;
    c.idx = idx;
    c.pv = pv;
    c.vb = vb;
    c.d = d;
    c.failed = 0;

    {
        SG_NSZ_SCOPE(vs_mt);
        sg_mt_sched_run(sg_vs_mt_work, &c);
    }
    return !c.failed;
#else
    (void)count; (void)idx; (void)pv; (void)vb; (void)d;
    return 0;
#endif
}

/* Cold scalar fallback (non-SIMT shaders or small VM draws): kept out-of-line
 * so the hot SIMT dispatcher stays spill-free with a minimal stack frame. */
static __attribute__((noinline)) void sg_vertex_prog_scalar_fallback(
    GLsizei count, const int *idx, sgl_pvert *pv, float *vb,
    const sg_vertex_batch_desc *d, int sequential, uint64_t phase0)
{
    const int has_vary = (d->nvary_out > 0 && vb && d->vstride > 0);
    const size_t vstride = has_vary ? (size_t)d->vstride : 0u;

    if (sequential) {
        for (GLsizei i = 0; i < count; ++i)
            sg_vertex_prog_once(&pv[i], idx[i], has_vary ? (vb + (size_t)i * vstride) : NULL, d);
        if (sgl_prof_enabled) sgl_prof_vs_scalar += sgl_prof_now() - phase0;
        if (sgl_diag_enabled) sgl_dbg_vs_scalar += (unsigned long)count;
        if (sgl_prof_enabled) { ++sgl_prof_vs_scalar_draws; sgl_prof_vs_scalar_verts += (unsigned long)count; }
        return;
    }

    int probe = count < 64 ? count : 64;
    int likely_reuse = 0;
    for (int i = 0; i < probe && !likely_reuse; ++i) {
        for (int j = i + 1; j < probe; ++j) {
            if (idx[i] == idx[j]) { likely_reuse = 1; break; }
        }
    }
    if (!likely_reuse && count < 1024) {
        for (GLsizei i = 0; i < count; ++i)
            sg_vertex_prog_once(&pv[i], idx[i], has_vary ? (vb + (size_t)i * vstride) : NULL, d);
        if (sgl_prof_enabled) sgl_prof_vs_scalar += sgl_prof_now() - phase0;
        if (sgl_diag_enabled) sgl_dbg_vs_scalar += (unsigned long)count;
        if (sgl_prof_enabled) { ++sgl_prof_vs_scalar_draws; sgl_prof_vs_scalar_verts += (unsigned long)count; }
        return;
    }

    size_t cap = sg_vs_cache_capacity(count);
    size_t mark = sg_frame_mark();
    int *keys = cap ? sg_frame_alloc_array(cap, sizeof(*keys)) : NULL;
    uint8_t *used = cap ? sg_frame_alloc_array(cap, sizeof(*used)) : NULL;
    sgl_pvert *cache_pv = cap ? sg_frame_alloc_array(cap, sizeof(*cache_pv)) : NULL;
    if (!keys || !used || !cache_pv) {
        sg_frame_rewind(mark);
        for (GLsizei i = 0; i < count; ++i)
            sg_vertex_prog_once(&pv[i], idx[i], has_vary ? (vb + (size_t)i * vstride) : NULL, d);
        if (sgl_prof_enabled) sgl_prof_vs_scalar += sgl_prof_now() - phase0;
        if (sgl_diag_enabled) sgl_dbg_vs_scalar += (unsigned long)count;
        if (sgl_prof_enabled) { ++sgl_prof_vs_scalar_draws; sgl_prof_vs_scalar_verts += (unsigned long)count; }
        return;
    }

    memset(used, 0, cap);

    /* Write unique vertices' varyings directly into vb[0..nuniq*vstride) with
     * zero cache_vary allocation and zero per-hit varying memcpy. */
    unsigned long cache_hit = 0, cache_miss = 0;
    for (GLsizei i = 0; i < count; ++i) {
        int key = idx[i];
        size_t h = ((unsigned)key * 2654435761u) & (cap - 1u);
        while (used[h] && keys[h] != key) h = (h + 1u) & (cap - 1u);

        if (used[h]) {
            pv[i] = cache_pv[h];
            cache_hit++;
        } else {
            used[h] = 1;
            keys[h] = key;
            float *dst_vary = has_vary ? (vb + (size_t)cache_miss * vstride) : NULL;
            sg_vertex_prog_once(&pv[i], key, dst_vary, d);
            cache_pv[h] = pv[i];
            cache_miss++;
        }
    }

    if (sgl_diag_enabled) {
        sgl_dbg_vs_cache_hit += cache_hit;
        sgl_dbg_vs_cache_miss += cache_miss;
    }
    if (sgl_prof_enabled) { ++sgl_prof_vs_scalar_draws; sgl_prof_vs_scalar_verts += cache_miss; }
    if (sgl_prof_enabled) sgl_prof_vs_cache += sgl_prof_now() - phase0;
    sg_frame_rewind(mark);
}

__attribute__((noinline))
void sg_vertex_prog_batch_ex(GLsizei count, const int *idx,
                             sgl_pvert *pv, float *vb,
                             const sg_vertex_batch_desc *d)
{
    SG_NSZ_SCOPE(vertex);
    if (!pv || !idx || !d || !d->gp || !d->fetch) return;
    if (d->nvary_out > 0 && !vb) return;
    if (!count) return;
    if (sgl_prof_enabled) sg_vs_hist_add(count);

    uint64_t phase0 = sgl_prof_now();
    int sequential = 1;
    if (!d->known_sequential) {
        int base0 = idx[0];
        if (count > 1 && idx[1] != base0 + 1) {
            sequential = 0;
        } else {
#if SG_VERTEX_RVV
            const size_t vlmax = SG_VERTEX_VLMAX;
            vuint32m2_t vid = __riscv_vid_v_u32m2(vlmax);
            GLsizei i = 0;
            for (; count - i >= (GLsizei)vlmax; i += (GLsizei)vlmax) {
                vuint32m2_t v   = __riscv_vle32_v_u32m2((const uint32_t *)&idx[i], vlmax);
                vuint32m2_t rmp = __riscv_vadd_vx_u32m2(vid, (uint32_t)(base0 + i), vlmax);
                if (sgl_rvv_any_b16(__riscv_vmsne_vv_u32m2_b16(v, rmp, vlmax), vlmax)) {
                    sequential = 0; break;
                }
            }
            if (sequential && i < count) {
                size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
                vuint32m2_t v   = __riscv_vle32_v_u32m2((const uint32_t *)&idx[i], l);
                vuint32m2_t rmp = __riscv_vadd_vx_u32m2(__riscv_vid_v_u32m2(l), (uint32_t)(base0 + i), l);
                if (sgl_rvv_any_b16(__riscv_vmsne_vv_u32m2_b16(v, rmp, l), l))
                    sequential = 0;
            }
#else
            for (GLsizei i = 2; i < count; ++i) {
                if (idx[i] != base0 + (int)i) { sequential = 0; break; }
            }
#endif
        }
    }
    if (sgl_prof_enabled) sgl_prof_vs_index += sgl_prof_now() - phase0;

    phase0 = sgl_prof_now();
    if (sequential) {
        if (SG_VS_SIMT(count, idx, pv, vb, d)) {
            if (sgl_prof_enabled) {
                sgl_prof_vs_simt += sgl_prof_now() - phase0;
                ++sgl_prof_vs_simt_draws;
                sgl_prof_vs_simt_verts += (unsigned long)count;
            }
            return;
        }
        sg_vertex_prog_scalar_fallback(count, idx, pv, vb, d, 1, phase0);
        return;
    }

    if (sg_vertex_prog_simt_dedup(count, idx, pv, vb, d) ||
        SG_VS_SIMT(count, idx, pv, vb, d)) {
        if (sgl_prof_enabled) {
            sgl_prof_vs_simt += sgl_prof_now() - phase0;
            ++sgl_prof_vs_simt_draws;
            sgl_prof_vs_simt_verts += (unsigned long)count;
        }
        return;
    }

    sg_vertex_prog_scalar_fallback(count, idx, pv, vb, d, 0, phase0);
}

void sg_vertex_prog_cached(GLsizei count, const int *idx, glsl_program *gp,
                          int vstride, sgl_pvert *pv, float *vb,
                          int mvp_set, const float *mvp,
                          int vp_x, int vp_y, int vp_w, int vp_h,
                          float depth_near, float depth_far,
                          sg_vertex_fetch_fn fetch, void *fetch_ctx)
{
    sg_vertex_prog_cached_batch(count, idx, gp, vstride, pv, vb, mvp_set, mvp,
                                vp_x, vp_y, vp_w, vp_h, depth_near, depth_far,
                                fetch, NULL, fetch_ctx);
}

void sg_vertex_prog_cached_batch(GLsizei count, const int *idx, glsl_program *gp,
                                 int vstride, sgl_pvert *pv, float *vb,
                                 int mvp_set, const float *mvp,
                                 int vp_x, int vp_y, int vp_w, int vp_h,
                                 float depth_near, float depth_far,
                                 sg_vertex_fetch_fn fetch,
                                 sg_vertex_fetch_batch_fn fetch_batch,
                                 void *fetch_ctx)
{
    (void)mvp_set;
    (void)mvp;
    int nvary = gp ? glsl_num_varying_floats(gp) : 0;
    if (nvary > SGL_MAX_VARY) nvary = SGL_MAX_VARY;
    if (nvary < 0) nvary = 0;
    sg_vertex_batch_desc desc;
    desc.gp = gp;
    desc.vstride = vstride;
    desc.nvary_out = nvary;
    desc.vary_mask = 0u;
    desc.vp_x = vp_x;
    desc.vp_y = vp_y;
    desc.vp_w = vp_w;
    desc.vp_h = vp_h;
    desc.depth_near = depth_near;
    desc.depth_far = depth_far;
    desc.fetch = fetch;
    desc.fetch_batch = fetch_batch;
    desc.fetch_ctx = fetch_ctx;
    desc.known_sequential = 0;
    sg_vertex_prog_batch_ex(count, idx, pv, vb, &desc);
}
#endif /* !SG_CLIP_ONLY */
#endif /* !SG_VS_RANGE_ONLY */
