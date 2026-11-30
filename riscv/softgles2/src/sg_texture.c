#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#endif

#include "sg_core.h"
#include "sgl_native_texture.h"
#if defined(SGL_BAREMETAL)
#include "dos/engine/texture_profile.h"
#endif

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define SG_TEX_RVV 1
#else
#  define SG_TEX_RVV 0
#endif
#ifndef SGL_UPLOAD_RVV
#define SGL_UPLOAD_RVV SG_TEX_RVV
#endif
#ifndef SGL_DXT_RVV
#define SGL_DXT_RVV SG_TEX_RVV
#endif
#ifndef SGL_DXT_VECTOR_DEFAULT
#define SGL_DXT_VECTOR_DEFAULT 0
#endif
/* Keep the batch implementation available for hardware A/B runs. The measured
 * QEMU default uses scalar block decoding; other rendering RVV paths are intact. */
int sgl_dxt_vector_decode = SGL_DXT_VECTOR_DEFAULT;
#if defined(__GNUC__) && !defined(__clang__) && defined(__riscv_vector)
/* Four/eight-entry tables and sixteen pixels are too small to amortize the
 * automatic gather/SLP sequences emitted by GCC 16 in the tested QEMU paths. */
#define DXT_SMALL_SCALAR __attribute__((optimize("no-tree-vectorize")))
#else
#define DXT_SMALL_SCALAR
#endif

tex_obj g_textures[MAX_TEXTURES];
int sgl_tex_microtile = 1;       /* 1 = 4x4 micro-tiled PO2 RGBA8 storage; 0 = linear */
int sgl_tex_morton_enabled = 1;  /* runtime toggle for 4x4 tiled/Morton RGBA8 storage (default 1) */

/* ---- mip pyramid -------------------------------------------------------- */

/* Drop levels 1..n. Level 0 is owned by tx->texels and freed by the caller;
 * mip[0] only aliases it. */
static void mip_free_upper(sgl_tex *tx)
{
    if (tx->mips) {
        for (int l = 1; l < SGL_MAX_MIP; ++l) {
            if (tx->mips[l].texels) free(tx->mips[l].texels);
            tx->mips[l].texels = 0;
            tx->mips[l].w = tx->mips[l].h = 0;
        }
    }
    tx->mip_microtile_mask &= 1u;
    tx->nmip = tx->texels ? 1 : 0;
}

/* Allocate the level table lazily: textures that never receive a level > 0 and
 * never see glGenerateMipmap pay nothing at all. */
static int mip_table(sgl_tex *tx)
{
    if (!tx->mips) {
        tx->mips = (struct sgl_mip_level *)malloc(sizeof(*tx->mips) * SGL_MAX_MIP);
        if (!tx->mips) return 0;
        memset(tx->mips, 0, sizeof(*tx->mips) * SGL_MAX_MIP);
    }
    return 1;
}

/* Republish level 0 into mip[0] after any change to w/h/texels. */
static void mip_sync0(sgl_tex *tx)
{
    if (tx->mips) {
        tx->mips[0].w = tx->w;
        tx->mips[0].h = tx->h;
        tx->mips[0].texels = tx->texels;
    }
    if (tx->microtile) tx->mip_microtile_mask |= 1u;
    else tx->mip_microtile_mask &= (uint16_t)~1u;
    if (tx->texels && tx->nmip < 1) tx->nmip = 1;
}

/* Track application-supplied and generated mip levels separately. */
unsigned long sgl_dbg_mip_levels_stored = 0;
unsigned long sgl_dbg_mip_generated = 0;

static __attribute__((noinline)) void mip_replace_level(sgl_tex *tx, int level, const sgl_tex *image)
{
    if (level == 0) {
        mip_free_upper(tx);
        if (tx->texels && tx->texels != image->texels) free(tx->texels);
        tx->w = image->w;
        tx->h = image->h;
        tx->texels = image->texels;
        tx->is_depth = image->is_depth;
        tx->opaque_alpha = image->opaque_alpha;
        tx->microtile = image->microtile;
        tx->mip_microtile_mask = image->microtile ? 1u : 0u;
        tx->nmip = tx->texels ? 1 : 0;
    } else {
        if (tx->mips[level].texels && tx->mips[level].texels != image->texels)
            free(tx->mips[level].texels);
        tx->mips[level] = (struct sgl_mip_level){image->w, image->h, image->texels};
        if (image->microtile) tx->mip_microtile_mask |= (uint16_t)(1u << level);
        else tx->mip_microtile_mask &= (uint16_t)~(1u << level);
        if (level + 1 > tx->nmip) tx->nmip = level + 1;
        ++sgl_dbg_mip_levels_stored;
    }
    mip_sync0(tx);
}

/* Bit-exact 4-texel RGBA8 box average: ((a_c + b_c + c_c + d_c + 2) >> 2) per channel. */
static inline uint32_t mip_box4_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint32_t rb = (((a & 0x00FF00FFu) + (b & 0x00FF00FFu) +
                    (c & 0x00FF00FFu) + (d & 0x00FF00FFu) + 0x00020002u) >> 2) & 0x00FF00FFu;
    uint32_t ga = ((((a >> 8) & 0x00FF00FFu) + ((b >> 8) & 0x00FF00FFu) +
                    ((c >> 8) & 0x00FF00FFu) + ((d >> 8) & 0x00FF00FFu) + 0x00020002u) >> 2) & 0x00FF00FFu;
    return rb | (ga << 8);
}

/* Disable GCC SLP auto-vectorization on tiny scalar 4x4 tile fallbacks:
 * GCC emits partial-vl e32mf2 + vslideup/vslidedown C helper sequences. */
static DXT_SMALL_SCALAR void mip_box_tile_scalar(const uint32_t *t, uint32_t *dst,
                                                 int dst_mt, int dtx_n, int dw,
                                                 int tx_i, int ty)
{
    uint32_t p00 = mip_box4_u32(t[0], t[1], t[4], t[5]);
    uint32_t p10 = mip_box4_u32(t[2], t[3], t[6], t[7]);
    uint32_t p01 = mip_box4_u32(t[8], t[9], t[12], t[13]);
    uint32_t p11 = mip_box4_u32(t[10], t[11], t[14], t[15]);
    if (dst_mt) {
        uint32_t *dt = dst + (((size_t)(ty >> 1) * (size_t)dtx_n + (size_t)(tx_i >> 1)) << 4);
        size_t o = ((size_t)(ty & 1) << 3) | ((size_t)(tx_i & 1) << 1);
        dt[o]     = p00; dt[o + 1] = p10;
        dt[o + 4] = p01; dt[o + 5] = p11;
    } else {
        int dx = tx_i << 1, dy = ty << 1;
        dst[(size_t)dy * (size_t)dw + (size_t)dx]             = p00;
        dst[(size_t)dy * (size_t)dw + (size_t)(dx + 1)]       = p10;
        dst[(size_t)(dy + 1) * (size_t)dw + (size_t)dx]       = p01;
        dst[(size_t)(dy + 1) * (size_t)dw + (size_t)(dx + 1)] = p11;
    }
}

#if SG_TEX_RVV
/* For VLMAX <= 31, a compile-time constant emits vsetivli (0 GPRs, 0 vdyn).
 * For VLMAX > 31 (e.g. e16m4=64, e8m2=64 @ VLEN=256), __riscv_vsetvlmax_*()
 * emits vsetvli rd, zero (rs1==zero static VLMAX, 0 vdyn) instead of li+vsetvli. */
#if defined(__riscv_v_fixed_vlen)
#  define SG_TEX_VLM1     ((size_t)(__riscv_v_fixed_vlen / 32))
#  define SG_TEX_VL_E64M4 ((size_t)(__riscv_v_fixed_vlen / 16))
#  define SG_TEX_VL_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#  if (__riscv_v_fixed_vlen / 8) <= 31
#    define SG_TEX_VL_E32M4 ((size_t)(__riscv_v_fixed_vlen / 8))
#  else
#    define SG_TEX_VL_E32M4 (__riscv_vsetvlmax_e32m4())
#  endif
#  if (__riscv_v_fixed_vlen / 4) <= 31
#    define SG_TEX_VL_E16M4 ((size_t)(__riscv_v_fixed_vlen / 4))
#    define SG_TEX_VL_E8M2  ((size_t)(__riscv_v_fixed_vlen / 4))
#  else
#    define SG_TEX_VL_E16M4 (__riscv_vsetvlmax_e16m4())
#    define SG_TEX_VL_E8M2  (__riscv_vsetvlmax_e8m2())
#  endif
#  if (__riscv_v_fixed_vlen / 2) <= 31
#    define SG_TEX_VL_E8M4  ((size_t)(__riscv_v_fixed_vlen / 2))
#  else
#    define SG_TEX_VL_E8M4  (__riscv_vsetvlmax_e8m4())
#  endif
#else
#  define SG_TEX_VLM1     (__riscv_vsetvlmax_e32m1())
#  define SG_TEX_VL_E16M4 (__riscv_vsetvlmax_e16m4())
#  define SG_TEX_VL_E64M4 (__riscv_vsetvlmax_e64m4())
#  define SG_TEX_VL_E32M2 (__riscv_vsetvlmax_e32m2())
#  define SG_TEX_VL_E32M4 (__riscv_vsetvlmax_e32m4())
#  define SG_TEX_VL_E8M2  (__riscv_vsetvlmax_e8m2())
#  define SG_TEX_VL_E8M4  (__riscv_vsetvlmax_e8m4())
#endif

/* 100% inline-GVEC bit-exact 2x2 RGBA8 box filter on paired rows (a = top row,
 * b = bottom row): each even 32-bit output lane holds mip_box4_u32(a[2k], a[2k+1],
 * b[2k], b[2k+1]). Uses only e16m4 + e64m4 with compile-time VLMAX so zero
 * dynamic vsetvli is emitted on either VLEN=128 or VLEN=256. */
static inline __attribute__((always_inline)) vuint64m4_t mip_box2x2_e16m4(vuint16m4_t a16, vuint16m4_t b16)
{
    const size_t vl16 = SG_TEX_VL_E16M4;
    const size_t vl64 = SG_TEX_VL_E64M4;
    vuint16m4_t rb = __riscv_vadd_vv_u16m4(__riscv_vand_vx_u16m4(a16, 0x00FFu, vl16),
                                           __riscv_vand_vx_u16m4(b16, 0x00FFu, vl16), vl16);
    vuint16m4_t ga = __riscv_vadd_vv_u16m4(__riscv_vsrl_vx_u16m4(a16, 8, vl16),
                                           __riscv_vsrl_vx_u16m4(b16, 8, vl16), vl16);
    vuint64m4_t rb64 = __riscv_vreinterpret_v_u16m4_u64m4(rb);
    vuint64m4_t ga64 = __riscv_vreinterpret_v_u16m4_u64m4(ga);
    rb64 = __riscv_vadd_vv_u64m4(rb64, __riscv_vsrl_vx_u64m4(rb64, 32, vl64), vl64);
    ga64 = __riscv_vadd_vv_u64m4(ga64, __riscv_vsrl_vx_u64m4(ga64, 32, vl64), vl64);
    rb = __riscv_vsrl_vx_u16m4(__riscv_vadd_vx_u16m4(__riscv_vreinterpret_v_u64m4_u16m4(rb64), 2u, vl16), 2, vl16);
    ga = __riscv_vsll_vx_u16m4(__riscv_vsrl_vx_u16m4(__riscv_vadd_vx_u16m4(__riscv_vreinterpret_v_u64m4_u16m4(ga64), 2u, vl16), 2, vl16), 8, vl16);
    return __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vor_vv_u16m4(rb, ga, vl16));
}

static inline __attribute__((always_inline)) void mip_mt_pair_v128(const uint32_t *t0, uint32_t *out8)
{
    /* VLEN=128: e32m1 == 4 u32 == 1 tile row (16 B = 1 MO_128), e64m4 == 8 u64. */
    const size_t vl1 = SG_TEX_VLM1;
    const size_t vl64 = SG_TEX_VL_E64M4;
    vuint32m1_t r0 = __riscv_vle32_v_u32m1(t0 + 0, vl1);
    vuint32m1_t r2 = __riscv_vle32_v_u32m1(t0 + 16, vl1);
    vuint32m1_t r4 = __riscv_vle32_v_u32m1(t0 + 8, vl1);
    vuint32m1_t r6 = __riscv_vle32_v_u32m1(t0 + 24, vl1);
    vuint32m4_t ev = __riscv_vcreate_v_u32m1_u32m4(r0, r2, r4, r6);
    vuint32m1_t r1 = __riscv_vle32_v_u32m1(t0 + 4, vl1);
    vuint32m1_t r3 = __riscv_vle32_v_u32m1(t0 + 20, vl1);
    vuint32m1_t r5 = __riscv_vle32_v_u32m1(t0 + 12, vl1);
    vuint32m1_t r7 = __riscv_vle32_v_u32m1(t0 + 28, vl1);
    vuint32m4_t od = __riscv_vcreate_v_u32m1_u32m4(r1, r3, r5, r7);
    alignas(SG_RVV_ALIGN) uint64_t tmp64[8];
    __riscv_vse64_v_u64m4(tmp64, mip_box2x2_e16m4(
        __riscv_vreinterpret_v_u32m4_u16m4(ev),
        __riscv_vreinterpret_v_u32m4_u16m4(od)), vl64);
    const uint32_t *tmp = (const uint32_t *)(const void *)tmp64;
    uint64_t *o64 = (uint64_t *)(void *)out8;
    o64[0] = (uint64_t)tmp[0]  | ((uint64_t)tmp[2]  << 32);
    o64[1] = (uint64_t)tmp[4]  | ((uint64_t)tmp[6]  << 32);
    o64[2] = (uint64_t)tmp[8]  | ((uint64_t)tmp[10] << 32);
    o64[3] = (uint64_t)tmp[12] | ((uint64_t)tmp[14] << 32);
}

static inline __attribute__((always_inline)) uint32_t mip_pack_hsum64(uint64_t a, uint64_t b)
{
    uint64_t s = a + b + 0x0002000200020002ULL;
    uint32_t rb = (uint32_t)((s >> 2) & 0x00FF00FFu);
    uint32_t ga = (uint32_t)((s >> 34) & 0x00FF00FFu);
    return rb | (ga << 8);
}

static inline __attribute__((always_inline)) void mip_mt_pair_v256(const uint32_t *t0, uint32_t *out8)
{
    /* VLEN=256: 1 single e16m4 load (32 u32 = 2 complete 4x4 tiles, 8 MO_128),
     * 100% lane-efficient horizontal-first e16+e64 fold using compile-time VLMAX
     * (zero dynamic vsetvli, inline AVX2 gvec + MO_128), then 4x 64-bit stores. */
    const size_t vl16 = SG_TEX_VL_E16M4;
    const size_t vl64 = SG_TEX_VL_E64M4;
    vuint16m4_t v16 = __riscv_vle16_v_u16m4((const uint16_t *)(const void *)t0, vl16);
    vuint64m4_t rb64 = __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vand_vx_u16m4(v16, 0x00FFu, vl16));
    vuint64m4_t ga64 = __riscv_vreinterpret_v_u16m4_u64m4(__riscv_vsrl_vx_u16m4(v16, 8, vl16));
    rb64 = __riscv_vadd_vv_u64m4(rb64, __riscv_vsrl_vx_u64m4(rb64, 32, vl64), vl64);
    ga64 = __riscv_vadd_vv_u64m4(ga64, __riscv_vsrl_vx_u64m4(ga64, 32, vl64), vl64);
    rb64 = __riscv_vsrl_vx_u64m4(__riscv_vsll_vx_u64m4(rb64, 32, vl64), 32, vl64);
    vuint64m4_t pk = __riscv_vor_vv_u64m4(rb64, __riscv_vsll_vx_u64m4(ga64, 32, vl64), vl64);
    alignas(SG_RVV_ALIGN) uint64_t p[16];
    __riscv_vse64_v_u64m4(p, pk, vl64);
    uint64_t *o64 = (uint64_t *)(void *)out8;
    o64[0] = (uint64_t)mip_pack_hsum64(p[0],  p[2])  | ((uint64_t)mip_pack_hsum64(p[1],  p[3])  << 32);
    o64[1] = (uint64_t)mip_pack_hsum64(p[8],  p[10]) | ((uint64_t)mip_pack_hsum64(p[9],  p[11]) << 32);
    o64[2] = (uint64_t)mip_pack_hsum64(p[4],  p[6])  | ((uint64_t)mip_pack_hsum64(p[5],  p[7])  << 32);
    o64[3] = (uint64_t)mip_pack_hsum64(p[12], p[14]) | ((uint64_t)mip_pack_hsum64(p[13], p[15]) << 32);
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void mip_generate_mt_v128(
    const uint32_t *src, uint32_t *dst, int stx_n, int dtx_n, int dty_n)
{
    for (int dty = 0; dty < dty_n; ++dty) {
        const uint32_t *sr0 = src + (((size_t)(dty << 1) * (size_t)stx_n) << 4);
        const uint32_t *sr1 = sr0 + ((size_t)stx_n << 4);
        uint32_t *dt = dst + (((size_t)dty * (size_t)dtx_n) << 4);
        for (int dtx = 0; dtx < dtx_n; ++dtx, sr0 += 32, sr1 += 32, dt += 16) {
            mip_mt_pair_v128(sr0, dt);
            mip_mt_pair_v128(sr1, dt + 8);
        }
    }
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void mip_generate_mt_v256(
    const uint32_t *src, uint32_t *dst, int stx_n, int dtx_n, int dty_n)
{
    for (int dty = 0; dty < dty_n; ++dty) {
        const uint32_t *sr0 = src + (((size_t)(dty << 1) * (size_t)stx_n) << 4);
        const uint32_t *sr1 = sr0 + ((size_t)stx_n << 4);
        uint32_t *dt = dst + (((size_t)dty * (size_t)dtx_n) << 4);
        for (int dtx = 0; dtx < dtx_n; ++dtx, sr0 += 32, sr1 += 32, dt += 16) {
            mip_mt_pair_v256(sr0, dt);
            mip_mt_pair_v256(sr1, dt + 8);
        }
    }
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void mip_generate_linear_m4(
    const uint32_t *src, uint32_t *dst, int sw, int sh, int dw, int dh)
{
    const size_t vl64 = SG_TEX_VL_E64M4;
    const int step = (int)vl64; /* 16 dst pixels @ VLEN=256, 8 @ VLEN=128 */
    alignas(SG_RVV_ALIGN) uint64_t tmp64[16];
    const uint32_t *tmp = (const uint32_t *)(const void *)tmp64;
    for (int y = 0; y < dh; ++y) {
        int y0 = (sh > 1) ? (y * 2) : 0;
        int y1 = (sh > 1 && y0 + 1 < sh) ? y0 + 1 : y0;
        const uint32_t *r0 = src + (size_t)y0 * (size_t)sw;
        const uint32_t *r1 = src + (size_t)y1 * (size_t)sw;
        uint32_t *out_row = dst + (size_t)y * (size_t)dw;
        int x = 0;
        for (; x + step <= dw; x += step) {
            const size_t vl16 = SG_TEX_VL_E16M4;
            vuint16m4_t a = __riscv_vle16_v_u16m4((const uint16_t *)(const void *)(r0 + (size_t)x * 2u), vl16);
            vuint16m4_t b = __riscv_vle16_v_u16m4((const uint16_t *)(const void *)(r1 + (size_t)x * 2u), vl16);
            __riscv_vse64_v_u64m4(tmp64, mip_box2x2_e16m4(a, b), vl64);
            for (int k = 0; k < step; ++k) out_row[x + k] = tmp[k * 2];
        }
        for (; x < dw; ++x) {
            int x0 = x * 2;
            int x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
            out_row[x] = mip_box4_u32(r0[x0], r0[x1], r1[x0], r1[x1]);
        }
    }
}

#if !defined(__riscv_v_fixed_vlen) || (__riscv_v_fixed_vlen != 128 && __riscv_v_fixed_vlen != 256)
static __attribute__((noinline)) void mip_generate_linear_generic(
    const uint32_t *src, uint32_t *dst, int sw, int sh, int dw, int dh)
{
    for (int y = 0; y < dh; ++y) {
        int y0 = (sh > 1) ? (y * 2) : 0;
        int y1 = (sh > 1 && y0 + 1 < sh) ? y0 + 1 : y0;
        const uint32_t *r0 = src + (size_t)y0 * (size_t)sw;
        const uint32_t *r1 = src + (size_t)y1 * (size_t)sw;
        uint32_t *out_row = dst + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(dw - x));
            vuint32m4x2_t p0 = __riscv_vlseg2e32_v_u32m4x2(r0 + (size_t)x * 2, vl);
            vuint32m4x2_t p1 = __riscv_vlseg2e32_v_u32m4x2(r1 + (size_t)x * 2, vl);
            vuint32m4_t a = __riscv_vget_v_u32m4x2_u32m4(p0, 0);
            vuint32m4_t b = __riscv_vget_v_u32m4x2_u32m4(p0, 1);
            vuint32m4_t c = __riscv_vget_v_u32m4x2_u32m4(p1, 0);
            vuint32m4_t d = __riscv_vget_v_u32m4x2_u32m4(p1, 1);
            vuint32m4_t rb = __riscv_vadd_vv_u32m4(
                __riscv_vadd_vv_u32m4(__riscv_vand_vx_u32m4(a, 0x00FF00FFu, vl),
                                      __riscv_vand_vx_u32m4(b, 0x00FF00FFu, vl), vl),
                __riscv_vadd_vv_u32m4(__riscv_vand_vx_u32m4(c, 0x00FF00FFu, vl),
                                      __riscv_vand_vx_u32m4(d, 0x00FF00FFu, vl), vl), vl);
            rb = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(__riscv_vadd_vx_u32m4(rb, 0x00020002u, vl), 2, vl), 0x00FF00FFu, vl);
            vuint32m4_t ga = __riscv_vadd_vv_u32m4(
                __riscv_vadd_vv_u32m4(__riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(a, 8, vl), 0x00FF00FFu, vl),
                                      __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(b, 8, vl), 0x00FF00FFu, vl), vl),
                __riscv_vadd_vv_u32m4(__riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(c, 8, vl), 0x00FF00FFu, vl),
                                      __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(d, 8, vl), 0x00FF00FFu, vl), vl), vl);
            ga = __riscv_vsll_vx_u32m4(__riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(__riscv_vadd_vx_u32m4(ga, 0x00020002u, vl), 2, vl), 0x00FF00FFu, vl), 8, vl);
            __riscv_vse32_v_u32m4(out_row + x, __riscv_vor_vv_u32m4(rb, ga, vl), vl);
            x += (int)vl;
        }
    }
}
#endif
#endif

/* Box-filter the pyramid down from level 0, for glGenerateMipmap. Averages in
 * integer space per channel; odd dimensions clamp (the extra row/column is
 * sampled twice), which is what GL's "round down, filter over available texels"
 * amounts to for our purposes. */
static void mip_generate(sgl_tex *tx)
{
    SG_NSZ_SCOPE(mip_generate);
    if (!tx->texels || tx->w <= 0 || tx->h <= 0) return;
    if (!mip_table(tx)) return;
    ++sgl_dbg_mip_generated;
    mip_free_upper(tx);
    mip_sync0(tx);
    int sw = tx->w, sh = tx->h;
    int src_mt = tx->microtile;
    const uint32_t *src = tx->texels;
    for (int level = 1; level < SGL_MAX_MIP && (sw > 1 || sh > 1); ++level) {
        int dw = sw > 1 ? sw >> 1 : 1;
        int dh = sh > 1 ? sh >> 1 : 1;
        int dst_mt = (sgl_tex_microtile && sgl_tex_morton_enabled) && sgl_tex_microtile_eligible(dw, dh, 0);
        uint32_t *dst = (uint32_t *)malloc((size_t)dw * dh * 4);
        if (!dst) return;
        if (src_mt && sw >= 4 && sh >= 4) {
            int stx_n = sw >> 2, sty_n = sh >> 2;
            int dtx_n = dw >> 2;
#if SG_TEX_RVV
            const size_t vl_m1 = SG_TEX_VLM1;
            if (dst_mt && vl_m1 == 4) {
                mip_generate_mt_v128(src, dst, stx_n, dtx_n, dh >> 2);
            } else if (dst_mt && vl_m1 == 8) {
                mip_generate_mt_v256(src, dst, stx_n, dtx_n, dh >> 2);
            } else
#endif
            {
                /* Tile-native 4x4 -> 2x2 box downsample: sequential 64 B tile reads. */
                for (int ty = 0; ty < sty_n; ++ty) {
                    for (int tx_i = 0; tx_i < stx_n; ++tx_i) {
                        const uint32_t *t = src + (((size_t)ty * (size_t)stx_n + (size_t)tx_i) << 4);
                        mip_box_tile_scalar(t, dst, dst_mt, dtx_n, dw, tx_i, ty);
                    }
                }
            }
        } else if (src_mt || dst_mt) {
            for (int y = 0; y < dh; ++y) {
                int y0 = (sh > 1) ? (y * 2) : 0;
                int y1 = (sh > 1 && y0 + 1 < sh) ? y0 + 1 : y0;
                for (int x = 0; x < dw; ++x) {
                    int x0 = (sw > 1) ? (x * 2) : 0;
                    int x1 = (sw > 1 && x0 + 1 < sw) ? x0 + 1 : x0;
                    uint32_t a = src[src_mt ? sgl_tex_microtile_index(sw, x0, y0) : (size_t)y0 * sw + x0];
                    uint32_t b = src[src_mt ? sgl_tex_microtile_index(sw, x1, y0) : (size_t)y0 * sw + x1];
                    uint32_t c = src[src_mt ? sgl_tex_microtile_index(sw, x0, y1) : (size_t)y1 * sw + x0];
                    uint32_t d = src[src_mt ? sgl_tex_microtile_index(sw, x1, y1) : (size_t)y1 * sw + x1];
                    dst[dst_mt ? sgl_tex_microtile_index(dw, x, y) : (size_t)y * dw + x] =
                        mip_box4_u32(a, b, c, d);
                }
            }
        } else {
#if SG_TEX_RVV
            if (sw > 1 && (SG_TEX_VLM1 == 4 || SG_TEX_VLM1 == 8)) {
                mip_generate_linear_m4(src, dst, sw, sh, dw, dh);
            }
#  if !defined(__riscv_v_fixed_vlen) || (__riscv_v_fixed_vlen != 128 && __riscv_v_fixed_vlen != 256)
            else if (sw > 1) {
                mip_generate_linear_generic(src, dst, sw, sh, dw, dh);
            }
#  endif
            else
#endif
            {
                for (int y = 0; y < dh; ++y) {
                    int y0 = (sh > 1) ? (y * 2) : 0;
                    int y1 = (sh > 1 && y0 + 1 < sh) ? y0 + 1 : y0;
                    const uint32_t *r0 = src + (size_t)y0 * sw;
                    const uint32_t *r1 = src + (size_t)y1 * sw;
                    uint32_t *out_row = dst + (size_t)y * dw;
                    for (int x = 0; x < dw; ++x) {
                        int x0 = (sw > 1) ? (x * 2) : 0;
                        int x1 = (sw > 1 && x0 + 1 < sw) ? x0 + 1 : x0;
                        out_row[x] = mip_box4_u32(r0[x0], r0[x1], r1[x0], r1[x1]);
                    }
                }
            }
        }
        tx->mips[level].texels = dst;
        tx->mips[level].w = dw;
        tx->mips[level].h = dh;
        if (dst_mt) tx->mip_microtile_mask |= (uint16_t)(1u << level);
        else tx->mip_microtile_mask &= (uint16_t)~(1u << level);
        tx->nmip = level + 1;
        src = dst; sw = dw; sh = dh; src_mt = dst_mt;
    }
}

static void free_tex_storage(tex_obj *o)
{
    memset(o->compressed_format, 0, sizeof(o->compressed_format));
    mip_free_upper(&o->tex);
    free(o->tex.mips); o->tex.mips = 0;
    free(o->tex.texels);
    o->tex.texels = 0;
    o->tex.nmip = 0;
    o->tex.microtile = 0;
    o->tex.mip_microtile_mask = 0;
    for (int i = 0; i < 6; ++i) {
        mip_free_upper(&o->cube[i]);
        free(o->cube[i].mips); o->cube[i].mips = 0;
        free(o->cube[i].texels);
        o->cube[i].texels = 0;
        o->cube[i].nmip = 0;
        o->cube[i].microtile = 0;
        o->cube[i].mip_microtile_mask = 0;
    }
    o->cube_mask = 0;
    o->tex.is_cube = 0;
    o->tex.is_norm_cube = 0;
    o->tex.left_edge_zero_rgb = 0;
    for (int i = 0; i < 6; ++i) o->tex.cube_faces[i] = 0;
}

static __attribute__((noinline)) void tex_update_norm_cube(tex_obj *o)
{
    if (!o->tex.is_cube || o->cube_mask != 0x3fu) {
        o->tex.is_norm_cube = 0;
        return;
    }
    o->tex.is_norm_cube = sgl_tex_detect_norm_cube(&o->tex);
}

static void tex_unswizzle_level(sgl_tex *tx)
{
    if (!tx->microtile || !tx->texels || tx->w <= 0 || tx->h <= 0) return;
    size_t n = (size_t)tx->w * (size_t)tx->h;
    uint32_t *lin = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!lin) return;
    for (int y = 0; y < tx->h; ++y) {
        uint32_t *dst = lin + (size_t)y * (size_t)tx->w;
        size_t ty_base = ((size_t)(y >> 2) * (size_t)(tx->w >> 2)) << 4;
        size_t ly_off = (size_t)(y & 3) << 2;
        for (int x = 0; x < tx->w; ++x)
            dst[x] = tx->texels[ty_base + (((size_t)(x >> 2)) << 4) + ly_off + (size_t)(x & 3)];
    }
    memcpy(tx->texels, lin, n * sizeof(uint32_t));
    free(lin);
    tx->microtile = 0;
    mip_sync0(tx);
}

static void release_retired_texture(tex_obj *o)
{
    if (o->delete_pending && !o->attachment_refs) {
        free_tex_storage(o);
        *o = (tex_obj){0};
    }
}

void sg_texture_fbo_attach(GLuint id)
{
    if (id) {
        tex_obj *o = &g_textures[id];
        ++o->attachment_refs;
        /* FBO attachments are rendered and read linearly via fb->view.color. */
        if (o->tex.microtile) tex_unswizzle_level(&o->tex);
        for (int i = 0; i < 6; ++i)
            if (o->cube[i].microtile) tex_unswizzle_level(&o->cube[i]);
    }
}

void sg_texture_fbo_detach(GLuint id)
{
    if (id) {
        tex_obj *o = &g_textures[id];
        --o->attachment_refs;
        release_retired_texture(o);
    }
}

int cube_face_index(GLenum target)
{
    if (target < GL_TEXTURE_CUBE_MAP_POSITIVE_X || target > GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        return -1;
    return (int)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X);
}

static int tex_target_ok(GLenum target)
{
    return target == GL_TEXTURE_2D || target == GL_TEXTURE_CUBE_MAP;
}

sgl_tex *tex_for_target(GLuint id, GLenum target)
{
    if (!id || id >= MAX_TEXTURES || !g_textures[id].used) return 0;
    int face = cube_face_index(target);
    if (target == GL_TEXTURE_2D) return &g_textures[id].tex;
    if (face >= 0) return &g_textures[id].cube[face];
    return 0;
}

int tex_has_storage(const tex_obj *o)
{
    return (o->tex.texels != 0) || (o->tex.is_cube && o->cube_mask != 0);
}

static size_t pixel_row_stride(GLsizei width, int bytes_per_pixel, GLint alignment)
{
    size_t row = (size_t)width * (size_t)bytes_per_pixel;
    size_t align = alignment ? (size_t)alignment : 4;
    return (row + align - 1) & ~(align - 1);
}

static int compressed_format_block_bytes(GLenum format)
{
    switch (format) {
    case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
    case GL_COMPRESSED_RGBA_S3TC_DXT1_EXT:
        return 8;
    case GL_COMPRESSED_RGBA_S3TC_DXT3_EXT:
    case GL_COMPRESSED_RGBA_S3TC_DXT5_EXT:
        return 16;
    default:
        return 0;
    }
}

static uint8_t expand5(unsigned v) { return (uint8_t)((v << 3) | (v >> 2)); }
static uint8_t expand6(unsigned v) { return (uint8_t)((v << 2) | (v >> 4)); }
static uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

static uint16_t rd16le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd32le(const uint8_t *p) { return (uint32_t)rd16le(p) | ((uint32_t)rd16le(p + 2) << 16); }

/* mode: 0 = DXT1 RGB, 1 = DXT1 RGBA, 2 = DXT3/5 four-color block. */
static DXT_SMALL_SCALAR uint32_t dxt_color_palette(const uint8_t *block, int mode, uint32_t pal[4])
{
    uint16_t c0 = rd16le(block + 0);
    uint16_t c1 = rd16le(block + 2);
    unsigned r0 = expand5(c0 >> 11), g0 = expand6((c0 >> 5) & 0x3f), b0 = expand5(c0 & 0x1f);
    unsigned r1 = expand5(c1 >> 11), g1 = expand6((c1 >> 5) & 0x3f), b1 = expand5(c1 & 0x1f);
    pal[0] = pack_rgba8((uint8_t)r0, (uint8_t)g0, (uint8_t)b0, 255);
    pal[1] = pack_rgba8((uint8_t)r1, (uint8_t)g1, (uint8_t)b1, 255);
    if (mode == 2 || c0 > c1) {
        pal[2] = pack_rgba8((uint8_t)((2u * r0 + r1) / 3u), (uint8_t)((2u * g0 + g1) / 3u), (uint8_t)((2u * b0 + b1) / 3u), 255);
        pal[3] = pack_rgba8((uint8_t)((r0 + 2u * r1) / 3u), (uint8_t)((g0 + 2u * g1) / 3u), (uint8_t)((b0 + 2u * b1) / 3u), 255);
    } else {
        pal[2] = pack_rgba8((uint8_t)((r0 + r1) >> 1), (uint8_t)((g0 + g1) >> 1), (uint8_t)((b0 + b1) >> 1), 255);
        pal[3] = mode == 1 ? 0 : 0xff000000u;
    }
    return rd32le(block + 4);
}

static DXT_SMALL_SCALAR uint64_t dxt_alpha_palette(const uint8_t *block, uint32_t pal[8])
{
    unsigned a0=block[0], a1=block[1];
    pal[0]=a0;pal[1]=a1;
    if(a0>a1) for(unsigned i=2;i<8;++i)pal[i]=((8u-i)*a0+(i-1u)*a1)/7u;
    else {
        for(unsigned i=2;i<6;++i)pal[i]=((6u-i)*a0+(i-1u)*a1)/5u;
        pal[6]=0;pal[7]=255;
    }
    uint64_t bits=0;
    for(int i=0;i<6;++i)bits|=(uint64_t)block[2+i]<<(i*8);
    return bits;
}

static DXT_SMALL_SCALAR void decode_dxt_block(GLenum format, const uint8_t *block, uint32_t out[16])
{
    int kind=(int)(format-GL_COMPRESSED_RGB_S3TC_DXT1_EXT);
    uint32_t pal[4];
    uint32_t code=dxt_color_palette(block+(kind>=2?8:0),kind<2?kind:2,pal);
    if (kind < 2) {
        for (int i = 0; i < 16; ++i, code >>= 2)
            out[i] = pal[code & 3u];
        return;
    }
    pal[0] &= 0xffffffu; pal[1] &= 0xffffffu;
    pal[2] &= 0xffffffu; pal[3] &= 0xffffffu;
    if (kind == 2) {
        uint64_t bits = (uint64_t)rd32le(block) | ((uint64_t)rd32le(block + 4) << 32);
        for (int i = 0; i < 16; ++i, code >>= 2, bits >>= 4)
            out[i] = pal[code & 3u] | ((((uint32_t)bits & 15u) * 17u) << 24);
    } else {
        uint32_t alpha[8];
        uint64_t bits = dxt_alpha_palette(block, alpha);
        for (int i = 0; i < 8; ++i) alpha[i] <<= 24;
        for (int i = 0; i < 16; ++i, code >>= 2, bits >>= 3)
            out[i] = pal[code & 3u] | alpha[bits & 7u];
    }
}

#if SG_TEX_RVV && SGL_DXT_RVV
/* Decode several neighbouring blocks in one vector, then gather each output
 * row for contiguous stores. Palette construction is per block, not per pixel.
 * Small VLENs/images use the scalar block path rather than underfilled vectors. */
static int decode_dxt_batch(sgl_tex *tx, int x, int y, const uint8_t *source,
                            int available, GLenum format)
{
    size_t capacity=__riscv_vsetvlmax_e32m2();
    int n=(int)(capacity/16);
    if(n>16)n=16;
    if(n>available)n=available;
    if(n<1)return 0;
    int kind=(int)(format-GL_COMPRESSED_RGB_S3TC_DXT1_EXT);
    int bytes=kind<2?8:16;
    uint32_t palettes[64],codes[16],alphas[128];
    uint64_t alphaBits[16];
    for(int block=0;block<n;++block) {
        const uint8_t *p=source+block*bytes;
        codes[block]=dxt_color_palette(p+(kind>=2?8:0),kind<2?kind:2,palettes+block*4);
        if(kind==2)alphaBits[block]=(uint64_t)rd32le(p)|((uint64_t)rd32le(p+4)<<32);
        if(kind==3)alphaBits[block]=dxt_alpha_palette(p,alphas+block*8);
    }
    size_t vl=(size_t)n*16;
    vuint32m2_t lane=__riscv_vid_v_u32m2(vl);
    vuint32m2_t block=__riscv_vsrl_vx_u32m2(lane,4,vl);
    vuint32m2_t within=__riscv_vand_vx_u32m2(lane,15,vl);
    vuint32m2_t code=__riscv_vluxei32_v_u32m2(codes,__riscv_vsll_vx_u32m2(block,2,vl),vl);
    vuint32m2_t index=__riscv_vand_vx_u32m2(__riscv_vsrl_vv_u32m2(code,__riscv_vsll_vx_u32m2(within,1,vl),vl),3,vl);
    index=__riscv_vadd_vv_u32m2(index,__riscv_vsll_vx_u32m2(block,2,vl),vl);
    vuint32m2_t pal=__riscv_vle32_v_u32m2(palettes,(size_t)n*4);
    vuint32m2_t pixels=__riscv_vrgather_vv_u32m2(pal,index,vl);
    if(kind>=2) {
        vuint64m4_t bits=__riscv_vluxei32_v_u64m4(alphaBits,__riscv_vsll_vx_u32m2(block,3,vl),vl);
        vuint64m4_t shift=__riscv_vwaddu_vx_u64m4(within,0,vl);
        shift=__riscv_vmul_vx_u64m4(shift,kind==2?4:3,vl);
        vuint32m2_t ai=__riscv_vnsrl_wx_u32m2(__riscv_vsrl_vv_u64m4(bits,shift,vl),0,vl);
        ai=__riscv_vand_vx_u32m2(ai,kind==2?15:7,vl);
        vuint32m2_t alpha;
        if(kind==2)alpha=__riscv_vmul_vx_u32m2(ai,17,vl);
        else {
            ai=__riscv_vadd_vv_u32m2(ai,__riscv_vsll_vx_u32m2(block,3,vl),vl);
            alpha=__riscv_vrgather_vv_u32m2(__riscv_vle32_v_u32m2(alphas,(size_t)n*8),ai,vl);
        }
        pixels=__riscv_vor_vv_u32m2(__riscv_vand_vx_u32m2(pixels,0xffffffu,vl),__riscv_vsll_vx_u32m2(alpha,24,vl),vl);
    }
    size_t rowVl=(size_t)n*4;
    vuint32m2_t col=__riscv_vid_v_u32m2(rowVl);
    vuint32m2_t rowIndex=__riscv_vadd_vv_u32m2(__riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(col,2,rowVl),4,rowVl),__riscv_vand_vx_u32m2(col,3,rowVl),rowVl);
    for(int row=0;row<4;++row) {
        vuint32m2_t idx=__riscv_vadd_vx_u32m2(rowIndex,row*4,rowVl);
        __riscv_vse32_v_u32m2(tx->texels+(size_t)(y+row)*tx->w+x,__riscv_vrgather_vv_u32m2(pixels,idx,rowVl),rowVl);
    }
    return n;
}
#endif

static int upload_compressed_rect(sgl_tex *tx, GLint xoffset, GLint yoffset,
                                  GLsizei w, GLsizei h, GLenum format,
                                  GLsizei imageSize, const void *data)
{
    int block_bytes = compressed_format_block_bytes(format);
    if (!block_bytes) { set_err(GL_INVALID_ENUM); return 0; }
    if (!data) return 1;
    int bw = (w + 3) / 4;
    int bh = (h + 3) / 4;
    size_t need = (size_t)bw * (size_t)bh * (size_t)block_bytes;
    if (imageSize < 0 || (size_t)imageSize < need) { set_err(GL_INVALID_VALUE); return 0; }
    const uint8_t *src = (const uint8_t *)data;
#if SG_TEX_RVV && SGL_DXT_RVV
    const int use_batch = !tx->microtile && sgl_dxt_vector_decode && __riscv_vsetvlmax_e32m2() >= 32;
#endif
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
#if SG_TEX_RVV && SGL_DXT_RVV
            if (use_batch && by*4+3<h && bx<w/4) {
                int done=decode_dxt_batch(tx,xoffset+bx*4,yoffset+by*4,
                    src+((size_t)by*bw+bx)*block_bytes,w/4-bx,format);
                if(done) { bx+=done-1;continue; }
            }
#endif
            const uint8_t *blk_src = src + ((size_t)by * (size_t)bw + (size_t)bx) * (size_t)block_bytes;
            if (tx->microtile && by * 4 + 3 < h && bx * 4 + 3 < w && ((xoffset | yoffset) & 3) == 0) {
                /* Each 4x4 DXT block maps 1:1 onto one contiguous 16-texel micro-tile. */
                uint32_t *tile = &tx->texels[(((size_t)((yoffset >> 2) + by) * (size_t)(tx->w >> 2) +
                                               (size_t)((xoffset >> 2) + bx)) << 4)];
                decode_dxt_block(format, blk_src, tile);
                continue;
            }
            uint32_t block[16];
            decode_dxt_block(format, blk_src, block);
            if (!tx->microtile && by * 4 + 3 < h && bx * 4 + 3 < w) {
                /* Interior block: all 16 texels in bounds -> drop the 32 per-texel
                 * bounds compares, write the 4x4 as four contiguous 4-texel rows. */
                for (int py = 0; py < 4; ++py) {
                    uint32_t *d = &tx->texels[(size_t)(yoffset + by * 4 + py) * (size_t)tx->w +
                                              (size_t)(xoffset + bx * 4)];
                    const uint32_t *s = &block[py * 4];
                    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                }
                continue;
            }
            for (int py = 0; py < 4; ++py) {
                int dy = by * 4 + py;
                if (dy >= h) continue;
                for (int px = 0; px < 4; ++px) {
                    int dx = bx * 4 + px;
                    if (dx >= w) continue;
                    size_t idx = tx->microtile
                        ? sgl_tex_microtile_index(tx->w, xoffset + dx, yoffset + dy)
                        : (size_t)(yoffset + dy) * (size_t)tx->w + (size_t)(xoffset + dx);
                    tx->texels[idx] = block[py * 4 + px];
                }
            }
        }
    }
    return 1;
}

static int upload_pixel_size(GLenum format, GLenum type)
{
    int components;
    switch (format) {
    case GL_RGBA: components = 4; break;
    case GL_RGB: components = 3; break;
    case GL_LUMINANCE_ALPHA: components = 2; break;
    case GL_LUMINANCE: case GL_ALPHA: components = 1; break;
    case GL_DEPTH_COMPONENT:
        if (type == GL_UNSIGNED_SHORT) return 2;
        if (type == GL_UNSIGNED_INT || type == GL_FLOAT) return 4;
        set_err(GL_INVALID_OPERATION);
        return 0;
    default: set_err(GL_INVALID_ENUM); return 0;
    }
    if (type == GL_UNSIGNED_BYTE) return components;
    if (type == GL_UNSIGNED_SHORT || type == GL_UNSIGNED_INT) {
        set_err(GL_INVALID_OPERATION);
        return 0;
    }
    if (type == GL_UNSIGNED_SHORT_5_6_5) {
        if (format == GL_RGB) return 2;
    } else if (type == GL_UNSIGNED_SHORT_4_4_4_4 || type == GL_UNSIGNED_SHORT_5_5_5_1) {
        if (format == GL_RGBA) return 2;
    } else {
        set_err(GL_INVALID_ENUM);
        return 0;
    }
    set_err(GL_INVALID_OPERATION);
    return 0;
}

static uint8_t pixel_expand5(unsigned v) { return (uint8_t)((v * 255u + 15u) / 31u); }

static uint32_t unpack_pixel(const uint8_t *p, GLenum type)
{
    uint16_t v;
    memcpy(&v, p, sizeof v);  /* Client storage can be unaligned. */
    if (type == GL_UNSIGNED_SHORT_5_6_5)
        return pack_rgba8(pixel_expand5(v >> 11), (uint8_t)(((v >> 5 & 63u) * 255u + 31u) / 63u),
                          pixel_expand5(v & 31u), 255);
    if (type == GL_UNSIGNED_SHORT_4_4_4_4)
        return pack_rgba8((uint8_t)((v >> 12) * 17u), (uint8_t)((v >> 8 & 15u) * 17u),
                          (uint8_t)((v >> 4 & 15u) * 17u), (uint8_t)((v & 15u) * 17u));
    return pack_rgba8(pixel_expand5(v >> 11), pixel_expand5(v >> 6 & 31u),
                      pixel_expand5(v >> 1 & 31u), v & 1u ? 255 : 0);
}

static float unpack_depth(const uint8_t *p, GLenum type)
{
    float value;
    if (type == GL_FLOAT) {
        memcpy(&value, p, sizeof value);
        value = value > 0.f ? (value < 1.f ? value : 1.f) : 0.f;
    } else if (type == GL_UNSIGNED_SHORT) {
        uint16_t v;
        memcpy(&v, p, sizeof v);
        value = (float)v / 65535.f;
    } else {
        uint32_t v;
        memcpy(&v, p, sizeof v);
        value = (float)((double)v / 4294967295.0);
    }
    return value;
}

/* Fast 4-texel (16-byte) RGBA8 row transfer for 4x4 micro-tile upload/copy.
 * On 64-bit targets with 8-byte alignment, 2x 64-bit loads/stores avoid QEMU
 * vreg-file roundtrips and fractional-LMUL tail fills; unaligned input uses
 * unaligned-safe RVV e8 MO_128 (or memcpy fallback). */
static inline DXT_SMALL_SCALAR void sg_tex_copy4_rgba_raw(uint32_t *dst, const uint8_t *src, int aligned)
{
    if (aligned >= 8 && ((uintptr_t)dst & 7u) == 0) {
        const uint64_t *s64 = (const uint64_t *)(const void *)src;
        uint64_t *d64 = (uint64_t *)(void *)dst;
        d64[0] = s64[0];
        d64[1] = s64[1];
        return;
    }
    if (aligned >= 4) {
        const uint32_t *s = (const uint32_t *)(const void *)src;
        dst[0] = s[0]; dst[1] = s[1]; dst[2] = s[2]; dst[3] = s[3];
        return;
    }
#if SG_TEX_RVV && SGL_UPLOAD_RVV
    if (SG_TEX_VLM1 == 4) {
        __riscv_vse8_v_u8m1((uint8_t *)(void *)dst, __riscv_vle8_v_u8m1(src, 16), 16);
        return;
    }
    if (SG_TEX_VLM1 == 8) {
        __riscv_vse8_v_u8mf2((uint8_t *)(void *)dst, __riscv_vle8_v_u8mf2(src, 16), 16);
        return;
    }
#endif
    memcpy(dst, src, 16);
}

static inline DXT_SMALL_SCALAR void sg_tex_copy4_rgba_opaque(uint32_t *dst, const uint8_t *src, int aligned)
{
    if (aligned >= 8 && ((uintptr_t)dst & 7u) == 0) {
        const uint64_t *s64 = (const uint64_t *)(const void *)src;
        uint64_t *d64 = (uint64_t *)(void *)dst;
        const uint64_t a64 = 0xff000000ff000000ULL;
        d64[0] = s64[0] | a64;
        d64[1] = s64[1] | a64;
        return;
    }
    if (aligned >= 4) {
        const uint32_t *s = (const uint32_t *)(const void *)src;
        dst[0] = s[0] | 0xff000000u; dst[1] = s[1] | 0xff000000u;
        dst[2] = s[2] | 0xff000000u; dst[3] = s[3] | 0xff000000u;
        return;
    }
#if SG_TEX_RVV && SGL_UPLOAD_RVV
    if (SG_TEX_VLM1 == 4) {
        vuint32m1_t v = __riscv_vreinterpret_v_u8m1_u32m1(__riscv_vle8_v_u8m1(src, 16));
        __riscv_vse32_v_u32m1(dst, __riscv_vor_vx_u32m1(v, 0xff000000u, 4), 4);
        return;
    }
    if (SG_TEX_VLM1 == 8) {
        vuint32mf2_t v = __riscv_vreinterpret_v_u8mf2_u32mf2(__riscv_vle8_v_u8mf2(src, 16));
        __riscv_vse32_v_u32mf2(dst, __riscv_vor_vx_u32mf2(v, 0xff000000u, 4), 4);
        return;
    }
#endif
    uint32_t t[4];
    memcpy(t, src, 16);
    dst[0] = t[0] | 0xff000000u; dst[1] = t[1] | 0xff000000u;
    dst[2] = t[2] | 0xff000000u; dst[3] = t[3] | 0xff000000u;
}

#if SG_TEX_RVV && SGL_UPLOAD_RVV
#define SG_STORE_4TILES(TILE, ST) do { \
    (TILE)[0]  = (ST)[0];  (TILE)[1]  = (ST)[1];  (TILE)[2]  = (ST)[8];  (TILE)[3]  = (ST)[9];  \
    (TILE)[4]  = (ST)[16]; (TILE)[5]  = (ST)[17]; (TILE)[6]  = (ST)[24]; (TILE)[7]  = (ST)[25]; \
    (TILE)[8]  = (ST)[2];  (TILE)[9]  = (ST)[3];  (TILE)[10] = (ST)[10]; (TILE)[11] = (ST)[11]; \
    (TILE)[12] = (ST)[18]; (TILE)[13] = (ST)[19]; (TILE)[14] = (ST)[26]; (TILE)[15] = (ST)[27]; \
    (TILE)[16] = (ST)[4];  (TILE)[17] = (ST)[5];  (TILE)[18] = (ST)[12]; (TILE)[19] = (ST)[13]; \
    (TILE)[20] = (ST)[20]; (TILE)[21] = (ST)[21]; (TILE)[22] = (ST)[28]; (TILE)[23] = (ST)[29]; \
    (TILE)[24] = (ST)[6];  (TILE)[25] = (ST)[7];  (TILE)[26] = (ST)[14]; (TILE)[27] = (ST)[15]; \
    (TILE)[28] = (ST)[22]; (TILE)[29] = (ST)[23]; (TILE)[30] = (ST)[30]; (TILE)[31] = (ST)[31]; \
} while (0)

static __attribute__((noinline)) DXT_SMALL_SCALAR void sg_tex_upload_mt_rvv_raw_a4(
        uint32_t *texels, size_t tile_stride, size_t x_tile_off, int yoffset,
        int h, int ntiles_x, const uint8_t *src0, ptrdiff_t row_step, int aligned)
{
    alignas(SG_RVV_ALIGN) uint64_t stage[32];
    const int nquad = ntiles_x & ~3;
    for (int y = 0; y < h; y += 4) {
        const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
        const uint8_t *r1 = r0 + row_step;
        const uint8_t *r2 = r1 + row_step;
        const uint8_t *r3 = r2 + row_step;
        uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
        int tx_i = 0;
        for (; tx_i < nquad; tx_i += 4, tile += 32, r0 += 64, r1 += 64, r2 += 64, r3 += 64) {
            if (SG_TEX_VLM1 == 8) {
                const size_t vlw = SG_TEX_VL_E32M2;
                vuint32m2_t w0 = __riscv_vle32_v_u32m2((const uint32_t *)(const void *)r0, vlw);
                vuint32m2_t w1 = __riscv_vle32_v_u32m2((const uint32_t *)(const void *)r1, vlw);
                vuint32m2_t w2 = __riscv_vle32_v_u32m2((const uint32_t *)(const void *)r2, vlw);
                vuint32m2_t w3 = __riscv_vle32_v_u32m2((const uint32_t *)(const void *)r3, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 0),  w0, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 8),  w1, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 16), w2, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 24), w3, vlw);
            } else {
                const size_t vlw = SG_TEX_VL_E32M4;
                vuint32m4_t w0 = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)r0, vlw);
                vuint32m4_t w1 = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)r1, vlw);
                vuint32m4_t w2 = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)r2, vlw);
                vuint32m4_t w3 = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)r3, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 0),  w0, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 8),  w1, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 16), w2, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 24), w3, vlw);
            }
            SG_STORE_4TILES(tile, stage);
        }
        for (; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
            uint32_t *t32 = (uint32_t *)(void *)tile;
            sg_tex_copy4_rgba_raw(t32 + 0,  r0, aligned);
            sg_tex_copy4_rgba_raw(t32 + 4,  r1, aligned);
            sg_tex_copy4_rgba_raw(t32 + 8,  r2, aligned);
            sg_tex_copy4_rgba_raw(t32 + 12, r3, aligned);
        }
    }
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void sg_tex_upload_mt_rvv_raw_u1(
        uint32_t *texels, size_t tile_stride, size_t x_tile_off, int yoffset,
        int h, int ntiles_x, const uint8_t *src0, ptrdiff_t row_step)
{
    alignas(SG_RVV_ALIGN) uint64_t stage[32];
    const int nquad = ntiles_x & ~3;
    for (int y = 0; y < h; y += 4) {
        const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
        const uint8_t *r1 = r0 + row_step;
        const uint8_t *r2 = r1 + row_step;
        const uint8_t *r3 = r2 + row_step;
        uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
        int tx_i = 0;
        for (; tx_i < nquad; tx_i += 4, tile += 32, r0 += 64, r1 += 64, r2 += 64, r3 += 64) {
            if (SG_TEX_VLM1 == 8) {
                const size_t vlb = SG_TEX_VL_E8M2;
                vuint8m2_t b0 = __riscv_vle8_v_u8m2(r0, vlb);
                vuint8m2_t b1 = __riscv_vle8_v_u8m2(r1, vlb);
                vuint8m2_t b2 = __riscv_vle8_v_u8m2(r2, vlb);
                vuint8m2_t b3 = __riscv_vle8_v_u8m2(r3, vlb);
                __riscv_vse8_v_u8m2((uint8_t *)(void *)(stage + 0),  b0, vlb);
                __riscv_vse8_v_u8m2((uint8_t *)(void *)(stage + 8),  b1, vlb);
                __riscv_vse8_v_u8m2((uint8_t *)(void *)(stage + 16), b2, vlb);
                __riscv_vse8_v_u8m2((uint8_t *)(void *)(stage + 24), b3, vlb);
            } else {
                const size_t vlb = SG_TEX_VL_E8M4;
                vuint8m4_t b0 = __riscv_vle8_v_u8m4(r0, vlb);
                vuint8m4_t b1 = __riscv_vle8_v_u8m4(r1, vlb);
                vuint8m4_t b2 = __riscv_vle8_v_u8m4(r2, vlb);
                vuint8m4_t b3 = __riscv_vle8_v_u8m4(r3, vlb);
                __riscv_vse8_v_u8m4((uint8_t *)(void *)(stage + 0),  b0, vlb);
                __riscv_vse8_v_u8m4((uint8_t *)(void *)(stage + 8),  b1, vlb);
                __riscv_vse8_v_u8m4((uint8_t *)(void *)(stage + 16), b2, vlb);
                __riscv_vse8_v_u8m4((uint8_t *)(void *)(stage + 24), b3, vlb);
            }
            SG_STORE_4TILES(tile, stage);
        }
        for (; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
            uint32_t *t32 = (uint32_t *)(void *)tile;
            sg_tex_copy4_rgba_raw(t32 + 0,  r0, 1);
            sg_tex_copy4_rgba_raw(t32 + 4,  r1, 1);
            sg_tex_copy4_rgba_raw(t32 + 8,  r2, 1);
            sg_tex_copy4_rgba_raw(t32 + 12, r3, 1);
        }
    }
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void sg_tex_upload_mt_rvv_opaque_a4(
        uint32_t *texels, size_t tile_stride, size_t x_tile_off, int yoffset,
        int h, int ntiles_x, const uint8_t *src0, ptrdiff_t row_step, int aligned)
{
    alignas(SG_RVV_ALIGN) uint64_t stage[32];
    const int nquad = ntiles_x & ~3;
    for (int y = 0; y < h; y += 4) {
        const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
        const uint8_t *r1 = r0 + row_step;
        const uint8_t *r2 = r1 + row_step;
        const uint8_t *r3 = r2 + row_step;
        uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
        int tx_i = 0;
        for (; tx_i < nquad; tx_i += 4, tile += 32, r0 += 64, r1 += 64, r2 += 64, r3 += 64) {
            if (SG_TEX_VLM1 == 8) {
                const size_t vlw = SG_TEX_VL_E32M2;
                vuint32m2_t w0 = __riscv_vor_vx_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)r0, vlw), 0xff000000u, vlw);
                vuint32m2_t w1 = __riscv_vor_vx_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)r1, vlw), 0xff000000u, vlw);
                vuint32m2_t w2 = __riscv_vor_vx_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)r2, vlw), 0xff000000u, vlw);
                vuint32m2_t w3 = __riscv_vor_vx_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)r3, vlw), 0xff000000u, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 0),  w0, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 8),  w1, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 16), w2, vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 24), w3, vlw);
            } else {
                const size_t vlw = SG_TEX_VL_E32M4;
                vuint32m4_t w0 = __riscv_vor_vx_u32m4(__riscv_vle32_v_u32m4((const uint32_t *)(const void *)r0, vlw), 0xff000000u, vlw);
                vuint32m4_t w1 = __riscv_vor_vx_u32m4(__riscv_vle32_v_u32m4((const uint32_t *)(const void *)r1, vlw), 0xff000000u, vlw);
                vuint32m4_t w2 = __riscv_vor_vx_u32m4(__riscv_vle32_v_u32m4((const uint32_t *)(const void *)r2, vlw), 0xff000000u, vlw);
                vuint32m4_t w3 = __riscv_vor_vx_u32m4(__riscv_vle32_v_u32m4((const uint32_t *)(const void *)r3, vlw), 0xff000000u, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 0),  w0, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 8),  w1, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 16), w2, vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 24), w3, vlw);
            }
            SG_STORE_4TILES(tile, stage);
        }
        for (; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
            uint32_t *t32 = (uint32_t *)(void *)tile;
            sg_tex_copy4_rgba_opaque(t32 + 0,  r0, aligned);
            sg_tex_copy4_rgba_opaque(t32 + 4,  r1, aligned);
            sg_tex_copy4_rgba_opaque(t32 + 8,  r2, aligned);
            sg_tex_copy4_rgba_opaque(t32 + 12, r3, aligned);
        }
    }
}

static __attribute__((noinline)) DXT_SMALL_SCALAR void sg_tex_upload_mt_rvv_opaque_u1(
        uint32_t *texels, size_t tile_stride, size_t x_tile_off, int yoffset,
        int h, int ntiles_x, const uint8_t *src0, ptrdiff_t row_step)
{
    alignas(SG_RVV_ALIGN) uint64_t stage[32];
    const int nquad = ntiles_x & ~3;
    for (int y = 0; y < h; y += 4) {
        const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
        const uint8_t *r1 = r0 + row_step;
        const uint8_t *r2 = r1 + row_step;
        const uint8_t *r3 = r2 + row_step;
        uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
        int tx_i = 0;
        for (; tx_i < nquad; tx_i += 4, tile += 32, r0 += 64, r1 += 64, r2 += 64, r3 += 64) {
            if (SG_TEX_VLM1 == 8) {
                const size_t vlb = SG_TEX_VL_E8M2;
                const size_t vlw = SG_TEX_VL_E32M2;
                vuint8m2_t b0 = __riscv_vle8_v_u8m2(r0, vlb);
                vuint8m2_t b1 = __riscv_vle8_v_u8m2(r1, vlb);
                vuint8m2_t b2 = __riscv_vle8_v_u8m2(r2, vlb);
                vuint8m2_t b3 = __riscv_vle8_v_u8m2(r3, vlb);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 0),  __riscv_vor_vx_u32m2(__riscv_vreinterpret_v_u8m2_u32m2(b0), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 8),  __riscv_vor_vx_u32m2(__riscv_vreinterpret_v_u8m2_u32m2(b1), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 16), __riscv_vor_vx_u32m2(__riscv_vreinterpret_v_u8m2_u32m2(b2), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m2((uint32_t *)(void *)(stage + 24), __riscv_vor_vx_u32m2(__riscv_vreinterpret_v_u8m2_u32m2(b3), 0xff000000u, vlw), vlw);
            } else {
                const size_t vlb = SG_TEX_VL_E8M4;
                const size_t vlw = SG_TEX_VL_E32M4;
                vuint8m4_t b0 = __riscv_vle8_v_u8m4(r0, vlb);
                vuint8m4_t b1 = __riscv_vle8_v_u8m4(r1, vlb);
                vuint8m4_t b2 = __riscv_vle8_v_u8m4(r2, vlb);
                vuint8m4_t b3 = __riscv_vle8_v_u8m4(r3, vlb);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 0),  __riscv_vor_vx_u32m4(__riscv_vreinterpret_v_u8m4_u32m4(b0), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 8),  __riscv_vor_vx_u32m4(__riscv_vreinterpret_v_u8m4_u32m4(b1), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 16), __riscv_vor_vx_u32m4(__riscv_vreinterpret_v_u8m4_u32m4(b2), 0xff000000u, vlw), vlw);
                __riscv_vse32_v_u32m4((uint32_t *)(void *)(stage + 24), __riscv_vor_vx_u32m4(__riscv_vreinterpret_v_u8m4_u32m4(b3), 0xff000000u, vlw), vlw);
            }
            SG_STORE_4TILES(tile, stage);
        }
        for (; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
            uint32_t *t32 = (uint32_t *)(void *)tile;
            sg_tex_copy4_rgba_opaque(t32 + 0,  r0, 1);
            sg_tex_copy4_rgba_opaque(t32 + 4,  r1, 1);
            sg_tex_copy4_rgba_opaque(t32 + 8,  r2, 1);
            sg_tex_copy4_rgba_opaque(t32 + 12, r3, 1);
        }
    }
}
#undef SG_STORE_4TILES
#endif

static __attribute__((noinline)) DXT_SMALL_SCALAR void sg_tex_upload_mt_scalar(
        uint32_t *texels, size_t tile_stride, size_t x_tile_off, int yoffset,
        int h, int ntiles_x, const uint8_t *src0, ptrdiff_t row_step,
        int opaque, int aligned, int align8)
{
    if (!opaque) {
        if (align8) {
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    const uint64_t *s0 = (const uint64_t *)(const void *)r0;
                    const uint64_t *s1 = (const uint64_t *)(const void *)r1;
                    const uint64_t *s2 = (const uint64_t *)(const void *)r2;
                    const uint64_t *s3 = (const uint64_t *)(const void *)r3;
                    tile[0] = s0[0]; tile[1] = s0[1];
                    tile[2] = s1[0]; tile[3] = s1[1];
                    tile[4] = s2[0]; tile[5] = s2[1];
                    tile[6] = s3[0]; tile[7] = s3[1];
                }
            }
        } else if (aligned >= 4) {
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint32_t *tile = texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off;
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 16, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    const uint32_t *s0 = (const uint32_t *)(const void *)r0;
                    const uint32_t *s1 = (const uint32_t *)(const void *)r1;
                    const uint32_t *s2 = (const uint32_t *)(const void *)r2;
                    const uint32_t *s3 = (const uint32_t *)(const void *)r3;
                    tile[0]  = s0[0]; tile[1]  = s0[1]; tile[2]  = s0[2]; tile[3]  = s0[3];
                    tile[4]  = s1[0]; tile[5]  = s1[1]; tile[6]  = s1[2]; tile[7]  = s1[3];
                    tile[8]  = s2[0]; tile[9]  = s2[1]; tile[10] = s2[2]; tile[11] = s2[3];
                    tile[12] = s3[0]; tile[13] = s3[1]; tile[14] = s3[2]; tile[15] = s3[3];
                }
            }
        } else {
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint32_t *tile = texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off;
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 16, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    sg_tex_copy4_rgba_raw(tile + 0,  r0, 1);
                    sg_tex_copy4_rgba_raw(tile + 4,  r1, 1);
                    sg_tex_copy4_rgba_raw(tile + 8,  r2, 1);
                    sg_tex_copy4_rgba_raw(tile + 12, r3, 1);
                }
            }
        }
    } else {
        if (align8) {
            const uint64_t a64 = 0xff000000ff000000ULL;
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint64_t *tile = (uint64_t *)(void *)(texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off);
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 8, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    const uint64_t *s0 = (const uint64_t *)(const void *)r0;
                    const uint64_t *s1 = (const uint64_t *)(const void *)r1;
                    const uint64_t *s2 = (const uint64_t *)(const void *)r2;
                    const uint64_t *s3 = (const uint64_t *)(const void *)r3;
                    tile[0] = s0[0] | a64; tile[1] = s0[1] | a64;
                    tile[2] = s1[0] | a64; tile[3] = s1[1] | a64;
                    tile[4] = s2[0] | a64; tile[5] = s2[1] | a64;
                    tile[6] = s3[0] | a64; tile[7] = s3[1] | a64;
                }
            }
        } else if (aligned >= 4) {
            const uint32_t a32 = 0xff000000u;
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint32_t *tile = texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off;
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 16, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    const uint32_t *s0 = (const uint32_t *)(const void *)r0;
                    const uint32_t *s1 = (const uint32_t *)(const void *)r1;
                    const uint32_t *s2 = (const uint32_t *)(const void *)r2;
                    const uint32_t *s3 = (const uint32_t *)(const void *)r3;
                    tile[0]  = s0[0] | a32; tile[1]  = s0[1] | a32; tile[2]  = s0[2] | a32; tile[3]  = s0[3] | a32;
                    tile[4]  = s1[0] | a32; tile[5]  = s1[1] | a32; tile[6]  = s1[2] | a32; tile[7]  = s1[3] | a32;
                    tile[8]  = s2[0] | a32; tile[9]  = s2[1] | a32; tile[10] = s2[2] | a32; tile[11] = s2[3] | a32;
                    tile[12] = s3[0] | a32; tile[13] = s3[1] | a32; tile[14] = s3[2] | a32; tile[15] = s3[3] | a32;
                }
            }
        } else {
            for (int y = 0; y < h; y += 4) {
                const uint8_t *r0 = src0 + (ptrdiff_t)y * row_step;
                const uint8_t *r1 = r0 + row_step;
                const uint8_t *r2 = r1 + row_step;
                const uint8_t *r3 = r2 + row_step;
                uint32_t *tile = texels + (size_t)((yoffset + y) >> 2) * tile_stride + x_tile_off;
                for (int tx_i = 0; tx_i < ntiles_x; ++tx_i, tile += 16, r0 += 16, r1 += 16, r2 += 16, r3 += 16) {
                    sg_tex_copy4_rgba_opaque(tile + 0,  r0, 1);
                    sg_tex_copy4_rgba_opaque(tile + 4,  r1, 1);
                    sg_tex_copy4_rgba_opaque(tile + 8,  r2, 1);
                    sg_tex_copy4_rgba_opaque(tile + 12, r3, 1);
                }
            }
        }
    }
}

/* 4-row-at-a-time 4x4 micro-tile upload dispatcher: keeps each RVV path and
 * the scalar fallback out-of-line so zero register spills or dynamic vsetvli
 * CSE bleed across branches. */
static DXT_SMALL_SCALAR void sg_tex_upload_microtile_rgba4(
        uint32_t *texels, int tex_w, int xoffset, int yoffset, int w, int h,
        const uint8_t *src0, ptrdiff_t row_step, int opaque, int aligned)
{
    const size_t tile_stride = (size_t)(tex_w >> 2) << 4;
    const size_t x_tile_off = (size_t)(xoffset >> 2) << 4;
    const int ntiles_x = w >> 2;
    const int align8 = (aligned >= 8) && (((uintptr_t)texels & 7u) == 0);
#if SG_TEX_RVV && SGL_UPLOAD_RVV
    if ((SG_TEX_VLM1 == 4 || SG_TEX_VLM1 == 8) && (ntiles_x >= 4) && (((uintptr_t)texels & 7u) == 0)) {
        if (!opaque) {
            if (aligned >= 4)
                sg_tex_upload_mt_rvv_raw_a4(texels, tile_stride, x_tile_off, yoffset, h, ntiles_x, src0, row_step, aligned);
            else
                sg_tex_upload_mt_rvv_raw_u1(texels, tile_stride, x_tile_off, yoffset, h, ntiles_x, src0, row_step);
        } else if (aligned >= 4) {
            sg_tex_upload_mt_rvv_opaque_a4(texels, tile_stride, x_tile_off, yoffset, h, ntiles_x, src0, row_step, aligned);
        } else {
            sg_tex_upload_mt_rvv_opaque_u1(texels, tile_stride, x_tile_off, yoffset, h, ntiles_x, src0, row_step);
        }
        return;
    }
#endif
    sg_tex_upload_mt_scalar(texels, tile_stride, x_tile_off, yoffset, h, ntiles_x, src0, row_step, opaque, aligned, align8);
}

static __attribute__((noinline)) void upload_tex_rect(
    sgl_tex *tx, GLint xoffset, GLint yoffset,
    GLsizei w, GLsizei h, GLenum format, GLenum type,
    int bytes_per_pixel, const void *pixels, size_t source_stride)
{
    if (!pixels || !w || !h) return;
#if defined(SGL_BAREMETAL)
    uint64_t profile_start = BM_TextureBegin ? BM_TextureBegin() : 0;
#endif
    const uint8_t *src = (const uint8_t *)pixels;
    size_t stride = source_stride ? source_stride : pixel_row_stride(w, bytes_per_pixel, C.unpack_alignment);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (tx->microtile && format == GL_RGBA && type == GL_UNSIGNED_BYTE &&
        ((xoffset | yoffset | w | h) & 3) == 0) {
        uintptr_t bits = (uintptr_t)src | (uintptr_t)stride;
        int aligned = (bits & 7u) == 0 ? 8 : ((bits & 3u) == 0 ? 4 : 1);
        sg_tex_upload_microtile_rgba4(tx->texels, tx->w, xoffset, yoffset, w, h,
                                      src, (ptrdiff_t)stride, tx->opaque_alpha, aligned);
#if defined(SGL_BAREMETAL)
        if (BM_TextureEnd) BM_TextureEnd(BM_TEX_COPY, profile_start, (uint64_t)w*h*4, 0);
#endif
        return;
    }
#endif
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = src + (size_t)y * stride;
        if (format == GL_DEPTH_COMPONENT) {
            /* Framebuffer rows descend from top to bottom. GL client rows
             * ascend from the lower-left origin. */
            float *dst = sgl_texture_depth(tx) + (size_t)(tx->h - 1 - (yoffset + y)) * tx->w + xoffset;
            for (int x = 0; x < w; ++x)
                dst[x] = unpack_depth(row + (size_t)x * bytes_per_pixel, type);
            continue;
        }
        if (tx->microtile) {
            int dy = yoffset + y;
            size_t ty_base = ((size_t)(dy >> 2) * (size_t)(tx->w >> 2)) << 4;
            size_t ly_off = (size_t)(dy & 3) << 2;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            if (format == GL_RGBA && type == GL_UNSIGNED_BYTE && ((xoffset | w) & 3) == 0) {
                int aligned = (((uintptr_t)row & 7u) == 0) ? 8 : ((((uintptr_t)row & 3u) == 0) ? 4 : 1);
                uint32_t *d = tx->texels + ty_base + (((size_t)(xoffset >> 2)) << 4) + ly_off;
                if (tx->opaque_alpha) {
                    for (int x = 0; x < w; x += 4, d += 16)
                        sg_tex_copy4_rgba_opaque(d, row + (size_t)x * 4, aligned);
                } else {
                    for (int x = 0; x < w; x += 4, d += 16)
                        sg_tex_copy4_rgba_raw(d, row + (size_t)x * 4, aligned);
                }
                continue;
            }
#endif
            for (int x = 0; x < w; ++x) {
                uint32_t px;
                if (type != GL_UNSIGNED_BYTE) {
                    px = unpack_pixel(row + (size_t)x * sizeof(uint16_t), type);
                } else {
                    const uint8_t *p = row + (size_t)x * bytes_per_pixel;
                    uint8_t r, g, b, a;
                    switch (format) {
                        case GL_RGBA:            r = p[0]; g = p[1]; b = p[2]; a = p[3]; break;
                        case GL_RGB:             r = p[0]; g = p[1]; b = p[2]; a = 255;  break;
                        case GL_LUMINANCE_ALPHA: r = g = b = p[0]; a = p[1]; break;
                        case GL_LUMINANCE:       r = g = b = p[0]; a = 255;  break;
                        default:                 r = g = b = 0;    a = p[0]; break;
                    }
                    if (tx->opaque_alpha) a = 255;
                    px = pack_rgba8(r, g, b, a);
                }
                int dx = xoffset + x;
                tx->texels[ty_base + (((size_t)(dx >> 2)) << 4) + ly_off + (size_t)(dx & 3)] = px;
            }
            continue;
        }
        uint32_t *dst = tx->texels + (size_t)(yoffset + y) * (size_t)tx->w + xoffset;
        if (type != GL_UNSIGNED_BYTE) {
            for (int x = 0; x < w; ++x)
                dst[x] = unpack_pixel(row + (size_t)x * sizeof(uint16_t), type);
            continue;
        }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        /* RGBA8 already matches storage. Preserve unpack padding, destination
         * stride and RGB's forced alpha; memcpy also accepts unaligned input. */
        if (format == GL_RGBA && !tx->opaque_alpha) {
#if SG_TEX_RVV && SGL_UPLOAD_RVV
            const size_t vl_b = __riscv_vsetvlmax_e8m4();
            size_t bytes_row = (size_t)w * 4, off = 0;
            if (vl_b <= 128) {
                uint8_t *db = (uint8_t *)(void *)dst;
                for (; off + vl_b <= bytes_row; off += vl_b)
                    __riscv_vse8_v_u8m4(db + off, __riscv_vle8_v_u8m4(row + off, vl_b), vl_b);
            }
            if (off < bytes_row) memcpy((uint8_t *)(void *)dst + off, row + off, bytes_row - off);
#else
            memcpy(dst, row, (size_t)w * 4);
#endif
            continue;
        }
#if SG_TEX_RVV && SGL_UPLOAD_RVV
        if (format == GL_RGBA && ((uintptr_t)row & 3u) == 0) {
            /* Aligned packed RGBA: full-width e32m4 (<=128 B at VLEN<=256 -> inline MO_128 + AVX2 vpor). */
            const size_t vlmax = __riscv_vsetvlmax_e32m4();
            size_t x = 0;
            for (; x + vlmax <= (size_t)w; x += vlmax) {
                vuint32m4_t p = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)row + x, vlmax);
                p = __riscv_vor_vx_u32m4(p, 0xff000000u, vlmax);
                __riscv_vse32_v_u32m4(dst + x, p, vlmax);
            }
            for (; x < (size_t)w;) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)w - x);
                vuint32m4_t p = __riscv_vle32_v_u32m4((const uint32_t *)(const void *)row + x, vl);
                p = __riscv_vor_vx_u32m4(p, 0xff000000u, vl);
                __riscv_vse32_v_u32m4(dst + x, p, vl);
                x += vl;
            }
            continue;
        }
#endif
#endif
        for (int x = 0; x < w; ++x) {
            const uint8_t *p = row + (size_t)x * bytes_per_pixel;
            uint8_t r, g, b, a;
            switch (format) {
                case GL_RGBA:            r = p[0]; g = p[1]; b = p[2]; a = p[3]; break;
                case GL_RGB:             r = p[0]; g = p[1]; b = p[2]; a = 255;  break;
                case GL_LUMINANCE_ALPHA: r = g = b = p[0]; a = p[1]; break;      /* (L,L,L,A) */
                case GL_LUMINANCE:       r = g = b = p[0]; a = 255;  break;      /* (L,L,L,1) */
                default:                 r = g = b = 0;    a = p[0]; break;      /* GL_ALPHA -> (0,0,0,A) */
            }
            if (tx->opaque_alpha) a = 255;
            dst[x] = pack_rgba8(r, g, b, a);
        }
    }
#if defined(SGL_BAREMETAL)
    if (BM_TextureEnd) BM_TextureEnd(BM_TEX_COPY, profile_start, (uint64_t)w*h*4, 0);
#endif
}

/* Depth-buffer capture: return the raw IEEE-754 bits of the window-z float, so a
 * depth texel holds bit-for-bit what glReadPixels(GL_DEPTH_COMPONENT,GL_FLOAT)
 * would return (top-to-bottom flip matching GL origin). */
static inline uint32_t fb_depth_at_gl(GLint x, GLint y)
{
    if (!C.fb || !C.fb->depth) return 0;
    if (x < 0 || y < 0 || x >= C.fb->w || y >= C.fb->h) return 0;
    int fy = C.fb->h - 1 - y;
    float d = C.fb->depth[(size_t)fy * (size_t)C.fb->w + (size_t)x];
    uint32_t bits;
    memcpy(&bits, &d, sizeof bits);
    return bits;
}

static int color_internalformat_ok(GLenum internalformat)
{
    return internalformat == GL_RGB || internalformat == GL_RGBA;
}

/* Depth formats used by the Doom 3 / gl4es _currentDepth capture. */
static int is_depth_internalformat(GLint f)
{
    return f == GL_DEPTH_COMPONENT || f == GL_DEPTH_COMPONENT16 || f == GL_DEPTH_COMPONENT24;
}

static int rect_fits(GLint x, GLint y, GLsizei w, GLsizei h, int width, int height)
{
    return x >= 0 && y >= 0 && w >= 0 && h >= 0 && x <= width && y <= height &&
           w <= width - x && h <= height - y;
}

static int source_rect_ok(GLint x, GLint y, GLsizei w, GLsizei h)
{
    return C.fb && rect_fits(x, y, w, h, C.fb->w, C.fb->h);
}

static int image_size_ok(int face, GLint level, GLsizei w, GLsizei h)
{
    return level >= 0 && level < SGL_MAX_MIP && w >= 0 && h >= 0 &&
           w <= (4096 >> level) && h <= (4096 >> level) && (face < 0 || w == h);
}

/* All installed image formats occupy one uint32_t per texel. */
static __attribute__((noinline)) int image_storage(sgl_tex *tx, GLint level, GLsizei w, GLsizei h,
                         int depth_float, int old_depth_float, uint32_t **pixels)
{
    if (level && !mip_table(tx)) {
        set_err(GL_OUT_OF_MEMORY);
        return 0;
    }
    const struct sgl_mip_level old = level ? tx->mips[level] :
        (struct sgl_mip_level){tx->w, tx->h, tx->texels};
    if (!w || !h) {
        *pixels = NULL;
        return 1;
    }
    *pixels = old.texels && old.w == w && old.h == h && depth_float == old_depth_float
        ? old.texels : malloc((size_t)w * (size_t)h * sizeof(**pixels));
    if (*pixels) return 1;
    set_err(GL_OUT_OF_MEMORY);
    return 0;
}

static int is_npot_image(GLsizei w, GLsizei h)
{
    return w > 0 && h > 0 && ((w & (w - 1)) || (h & (h - 1)));
}

static int texture_requires_npot_clamp(const tex_obj *o)
{
    if (SGL_TEXTURE_FULL_NPOT) return 0;
    if (is_npot_image(o->tex.w, o->tex.h)) return 1;
    for (int face = 0; face < 6; ++face)
        if ((o->cube_mask & (1u << face)) && is_npot_image(o->cube[face].w, o->cube[face].h))
            return 1;
    return 0;
}

void glGenTextures(GLsizei n, GLuint *textures)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    if (!textures && n) { set_err(GL_INVALID_VALUE); return; }
    for (GLsizei k = 0; k < n; ++k) {
        textures[k] = 0;
        for (GLuint i = 1; i < MAX_TEXTURES; ++i)
            if (!g_textures[i].used) {
                memset(&g_textures[i], 0, sizeof(g_textures[i]));
                g_textures[i].used = 1;
                g_textures[i].tex.wrap_s = SGL_WRAP_REPEAT;
                g_textures[i].tex.wrap_t = SGL_WRAP_REPEAT;
                g_textures[i].tex.wrap = SGL_WRAP_EXPLICIT | 5;
                g_textures[i].tex.mag_filter = 2;
                g_textures[i].tex.mip_filter = 2;
                textures[k] = i;
                break;
            }
        if (!textures[k]) set_err(GL_OUT_OF_MEMORY);
    }
}

void glDeleteTextures(GLsizei n, const GLuint *textures)
{
    if (n < 0 || (n && !textures)) { set_err(GL_INVALID_VALUE); return; }
    sg_framebin_barrier();   /* frees texels a recorded draw still points at */
    for (GLsizei k = 0; k < n; ++k) {
        GLuint t = textures[k];
        if (t && t < MAX_TEXTURES && g_textures[t].used && !g_textures[t].delete_pending) {
            tex_obj *o = &g_textures[t];
            o->delete_pending = 1;
            for (int unit = 0; unit < MAX_TEXUNITS; ++unit) {
                if (C.unit_tex[unit] == t) C.unit_tex[unit] = 0;
                if (C.unit_cube[unit] == t) C.unit_cube[unit] = 0;
            }
            if (C.framebuffer) sg_framebuffer_texture_changed(t, 1);
            release_retired_texture(o);
        }
    }
}

GLboolean glIsTexture(GLuint texture)
{
    return texture && texture < MAX_TEXTURES && g_textures[texture].used &&
           g_textures[texture].target && !g_textures[texture].delete_pending ? GL_TRUE : GL_FALSE;
}

void glActiveTexture(GLenum texture)
{
    GLuint u = texture - GL_TEXTURE0;
    if (u < MAX_TEXUNITS) C.active_unit = u; else set_err(GL_INVALID_ENUM);
}

/* Texture object bound at the active unit for an operation's target: cube-map
 * (incl. the 6 face targets) -> the unit's CUBE slot, else the 2D slot. Routing
 * by target (not by which slot gl4es last scratch-bound) keeps cube uploads /
 * params on the cube and 2D ops on the 2D texture. */
static GLuint cur_tex_for_target(GLenum target)
{
    return (target == GL_TEXTURE_CUBE_MAP || cube_face_index(target) >= 0)
           ? C.unit_cube[C.active_unit] : C.unit_tex[C.active_unit];
}

void glBindTexture(GLenum target, GLuint texture)
{
    if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP) { set_err(GL_INVALID_ENUM); return; }
    if (texture < MAX_TEXTURES && g_textures[texture].delete_pending) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    if (texture && texture < MAX_TEXTURES && g_textures[texture].used) {
        tex_obj *o = &g_textures[texture];
        if (!o->target) o->target = target;
        if (target == GL_TEXTURE_CUBE_MAP) o->tex.is_cube = 1;
    }
    /* GLES2 texture units have SEPARATE 2D and CUBE bind points; track them
     * separately so a samplerCube and a sampler2D at the same unit each resolve
     * to the right texture. gl4es scratch-binds a cube's name via GL_TEXTURE_2D
     * to set its params, then restores the prior 2D binding (realize_1texture),
     * so the cube must survive in its own slot — collapsing them loses it. */
    if (target == GL_TEXTURE_CUBE_MAP) C.unit_cube[C.active_unit] = texture;
    else                              C.unit_tex[C.active_unit]  = texture;
}

/* GL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE. Clamp to [1,16] and propagate to the
 * 6 cube faces (a cube's params are mirrored onto each face like min_filter/wrap).
 * Accepts the float value directly so glTexParameterf keeps fractional requests. */
#define SGL_GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
static void tex_set_max_aniso(tex_obj *o, float v)
{
    if (v < 1.f) v = 1.f; else if (v > 16.f) v = 16.f;
    o->tex.max_aniso = v;
    for (int i = 0; i < 6; ++i) o->cube[i].max_aniso = v;
}

static __attribute__((noinline)) void tex_sync_sampler_state(tex_obj *o)
{
    sgl_tex *tx = &o->tex;
    if (texture_requires_npot_clamp(o)) {
        tx->wrap_s = tx->wrap_t = SGL_WRAP_CLAMP;
        tx->mip_filter = 0;
    }
    if (!tx->wrap_s) tx->wrap_s = (uint8_t)sgl_wrap_axis(tx->wrap, 0);
    if (!tx->wrap_t) tx->wrap_t = (uint8_t)sgl_wrap_axis(tx->wrap, 2);
    tx->wrap = tx->wrap_s == SGL_WRAP_CLAMP && tx->wrap_t == SGL_WRAP_CLAMP ? 0 :
        SGL_WRAP_EXPLICIT | (tx->wrap_s - SGL_WRAP_CLAMP) |
        ((tx->wrap_t - SGL_WRAP_CLAMP) << 2);
    for (int i = 0; i < 6; ++i) {
        o->cube[i].min_filter = tx->min_filter;
        o->cube[i].mag_filter = tx->mag_filter;
        o->cube[i].mip_filter = tx->mip_filter;
        o->cube[i].wrap = tx->wrap;
        o->cube[i].wrap_s = tx->wrap_s;
        o->cube[i].wrap_t = tx->wrap_t;
    }
    tx->left_edge_zero_rgb = sgl_tex_detect_left_edge_zero(tx);
}

static int sampler_min_valid(GLenum filter)
{
    return filter == GL_NEAREST || filter == GL_LINEAR ||
           (filter >= GL_NEAREST_MIPMAP_NEAREST && filter <= GL_LINEAR_MIPMAP_LINEAR);
}

static void sampler_apply_min(sgl_tex *tx, GLenum filter)
{
    tx->min_filter = filter == GL_LINEAR || filter == GL_LINEAR_MIPMAP_NEAREST ||
                     filter == GL_LINEAR_MIPMAP_LINEAR;
    tx->mip_filter = filter <= GL_LINEAR ? 0 : filter <= GL_LINEAR_MIPMAP_NEAREST ? 1 : 2;
}

static uint8_t sampler_wrap(GLenum wrap)
{
    switch (wrap) {
    case GL_REPEAT: return SGL_WRAP_REPEAT;
    case GL_MIRRORED_REPEAT: return SGL_WRAP_MIRROR;
    case GL_CLAMP_TO_EDGE: return SGL_WRAP_CLAMP;
    default: return 0;
    }
}

void glTexParameteri(GLenum target, GLenum pname, GLint param)
{
    sg_framebin_barrier();   /* filter/wrap are read at shade time */
    if (!tex_target_ok(target)) { set_err(GL_INVALID_ENUM); return; }
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !glIsTexture(t)) return;
    tex_obj *o = &g_textures[t];
    sgl_tex *tx = &o->tex;
    if (pname == GL_TEXTURE_MAG_FILTER) {
        if (param != GL_NEAREST && param != GL_LINEAR) {
            set_err(GL_INVALID_ENUM);
            return;
        }
        tx->mag_filter = param == GL_LINEAR ? 2 : 1;
    } else if (pname == GL_TEXTURE_MIN_FILTER) {
        if (!sampler_min_valid((GLenum)param)) { set_err(GL_INVALID_ENUM); return; }
        sampler_apply_min(tx, (GLenum)param);
    } else if (pname == GL_TEXTURE_WRAP_S || pname == GL_TEXTURE_WRAP_T) {
        const uint8_t wrap = sampler_wrap((GLenum)param);
        if (!wrap) { set_err(GL_INVALID_ENUM); return; }
        if (pname == GL_TEXTURE_WRAP_S) tx->wrap_s = wrap;
        else tx->wrap_t = wrap;
    } else if (pname == SGL_GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        tex_set_max_aniso(o, (float)param);
        return;
    } else {
        set_err(GL_INVALID_ENUM);
        return;
    }
    tex_sync_sampler_state(o);
}

void glTexParameterf(GLenum target, GLenum pname, GLfloat param)
{
    sg_framebin_barrier();   /* filter/wrap are read at shade time */
    if (pname == SGL_GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        /* Accept the float value (Doom sends 8.0f); (GLint) truncation below would
         * still work for integers but loses fractional maxima. */
        if (!tex_target_ok(target)) { set_err(GL_INVALID_ENUM); return; }
        GLuint t = cur_tex_for_target(target);
        if (!t || t >= MAX_TEXTURES) return;
        tex_set_max_aniso(&g_textures[t], param);
        return;
    }
    if (!(param >= 0.f && param <= (float)UINT16_MAX)) { set_err(GL_INVALID_ENUM); return; }
    glTexParameteri(target, pname, (GLint)param);
}

void glTexParameteriv(GLenum target, GLenum pname, const GLint *params)
{
    sg_framebin_barrier();   /* filter/wrap are read at shade time */
    if (params) glTexParameteri(target, pname, params[0]);
}

void glTexParameterfv(GLenum target, GLenum pname, const GLfloat *params)
{
    sg_framebin_barrier();   /* filter/wrap are read at shade time */
    if (params) glTexParameterf(target, pname, params[0]);
}

void glGetTexParameteriv(GLenum target, GLenum pname, GLint *params)
{
    if (!params) return;
    *params = 0;
    if (!tex_target_ok(target)) { set_err(GL_INVALID_ENUM); return; }
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) return;
    sgl_tex *tx = &g_textures[t].tex;
    if (pname == GL_TEXTURE_MIN_FILTER) {
        static const GLint filters[][2] = {
            {GL_NEAREST, GL_LINEAR},
            {GL_NEAREST_MIPMAP_NEAREST, GL_LINEAR_MIPMAP_NEAREST},
            {GL_NEAREST_MIPMAP_LINEAR, GL_LINEAR_MIPMAP_LINEAR}
        };
        *params = filters[tx->mip_filter][tx->min_filter];
    } else if (pname == GL_TEXTURE_MAG_FILTER) {
        *params = tx->mag_filter == 2 ? GL_LINEAR : GL_NEAREST;
    } else if (pname == GL_TEXTURE_WRAP_S || pname == GL_TEXTURE_WRAP_T) {
        int mode = pname == GL_TEXTURE_WRAP_S ? tx->wrap_s : tx->wrap_t;
        *params = mode == SGL_WRAP_REPEAT ? GL_REPEAT :
                  mode == SGL_WRAP_MIRROR ? GL_MIRRORED_REPEAT : GL_CLAMP_TO_EDGE;
    } else if (pname == SGL_GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        *params = tx->max_aniso >= 1.f ? (GLint)tx->max_aniso : 1;
    } else {
        set_err(GL_INVALID_ENUM);
    }
}

void glGetTexParameterfv(GLenum target, GLenum pname, GLfloat *params)
{
    GLint v = 0;
    if (!params) return;
    glGetTexParameteriv(target, pname, &v);
    *params = (GLfloat)v;
}

void glPixelStorei(GLenum pname, GLint param)
{
    if (param != 1 && param != 2 && param != 4 && param != 8) { set_err(GL_INVALID_VALUE); return; }
    if (pname == GL_PACK_ALIGNMENT) C.pack_alignment = param;
    else if (pname == GL_UNPACK_ALIGNMENT) C.unpack_alignment = param;
    else set_err(GL_INVALID_ENUM);
}

static __attribute__((noinline)) void tex_clear_storage(
    sgl_tex *image, uint32_t *storage, size_t bytes, int depth)
{
    if (depth) {
        float *z = sgl_texture_depth(image);
        size_t count = bytes / sizeof(*z);
        for (size_t i = 0; i < count; ++i) z[i] = 0.f;
    } else if (image->opaque_alpha) {
        size_t count = bytes / sizeof(*storage);
#if SG_TEX_RVV
        const size_t vlmax = SG_TEX_VL_E32M2;
        vuint32m2_t black = __riscv_vmv_v_x_u32m2(0xff000000u, vlmax);
        size_t i = 0;
        for (; count - i >= vlmax; i += vlmax)
            __riscv_vse32_v_u32m2(storage + i, black, vlmax);
        if (i < count) {
            size_t vl = __riscv_vsetvl_e32m2(count - i);
            __riscv_vse32_v_u32m2(storage + i, black, vl);
        }
#else
        for (size_t i = 0; i < count; ++i) storage[i] = 0xff000000u;
#endif
    } else {
        memset(storage, 0, bytes);
    }
}

static __attribute__((noinline)) tex_obj *tex_image_2d_validate(
    GLuint t, GLenum target, GLint level, GLint internalformat,
    GLsizei w, GLsizei h, GLint border,
    GLenum format, GLenum type, const void *pixels,
    int *face_out, int *depth_out, int *bpp_out, GLenum *binding_out)
{
    int face = cube_face_index(target);
    if (target != GL_TEXTURE_2D && face < 0) { set_err(GL_INVALID_ENUM); return NULL; }
    if (border != 0 || !image_size_ok(face, level, w, h)) { set_err(GL_INVALID_VALUE); return NULL; }
    int depth = is_depth_internalformat(internalformat);
    if (depth && face >= 0) { set_err(GL_INVALID_OPERATION); return NULL; }
    if (!color_internalformat_ok(internalformat) && internalformat != GL_ALPHA &&
        internalformat != GL_LUMINANCE && internalformat != GL_LUMINANCE_ALPHA && !depth) {
        set_err(GL_INVALID_ENUM);
        return NULL;
    }

    /* Older Doom/gl4es paths specify an unsigned byte while reserving a
     * depth capture image without client data. */
    int depth_reserve = depth && !pixels && format == GL_DEPTH_COMPONENT && type == GL_UNSIGNED_BYTE;
    int bpp = depth_reserve ? 1 : upload_pixel_size(format, type);
    if (!bpp) return NULL;
    /* The byte RGBA-to-RGB conversion is used by the Doom bridge. */
    if ((depth && format != GL_DEPTH_COMPONENT) ||
        (!depth && (GLenum)internalformat != format &&
         !(internalformat == GL_RGB && format == GL_RGBA && type == GL_UNSIGNED_BYTE))) {
        set_err(GL_INVALID_OPERATION);
        return NULL;
    }

    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return NULL; }
    tex_obj *o = &g_textures[t];
    GLenum binding = face >= 0 ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    if (o->target && o->target != binding) { set_err(GL_INVALID_OPERATION); return NULL; }
    if (level && !SGL_TEXTURE_FULL_NPOT &&
        (is_npot_image(w, h) || texture_requires_npot_clamp(o))) {
        set_err(GL_INVALID_VALUE);
        return NULL;
    }
    *face_out = face;
    *depth_out = depth;
    *bpp_out = bpp;
    *binding_out = binding;
    return o;
}

static __attribute__((noinline)) void tex_image_2d_commit(
    tex_obj *o, sgl_tex *tx, GLuint t, int face, GLint level,
    GLint internalformat, GLenum binding, const sgl_tex *image)
{
    mip_replace_level(tx, level, image);
    uint8_t *compressed = o->compressed_format[face + 1];
    uint16_t *image_format = o->image_format[face + 1];
    if (level == 0) {
        memset(compressed, 0, SGL_MAX_MIP);
        memset(image_format, 0, sizeof(o->image_format[0]));
    } else compressed[level] = 0;
    image_format[level] = (uint16_t)internalformat;
    o->target = binding;
    if (face >= 0 && level == 0) {
        o->tex.is_cube = 1;
        o->cube_mask |= (uint8_t)(1u << face);
        o->tex.cube_faces[face] = tx;
        tex_update_norm_cube(o);
    }
    if (!level) tex_sync_sampler_state(o);
    else if (face < 0 && o->tex.nmip > 1) o->tex.left_edge_zero_rgb = 0;
    if (!level && C.framebuffer) sg_framebuffer_texture_changed(t, 0);
}

static __attribute__((noinline)) int tex_image_2d_impl(
    GLuint t, GLenum target, GLint level, GLint internalformat,
    GLsizei w, GLsizei h, GLint border,
    GLenum format, GLenum type, const void *pixels, int replacing_by_copy, size_t source_stride)
{
    int face, depth, bpp;
    GLenum binding;
    tex_obj *o = tex_image_2d_validate(t, target, level, internalformat, w, h, border,
                                       format, type, pixels, &face, &depth, &bpp, &binding);
    if (!o) return 0;

    sg_framebin_barrier();   /* finish draws referencing the old storage */
    sgl_tex *tx = face >= 0 ? &o->cube[face] : &o->tex;
    uint16_t *image_format = o->image_format[face + 1];
    int old_depth = level ? is_depth_internalformat(image_format[level]) : tx->is_depth == SGL_TEX_DEPTH_FLOAT;
    size_t bytes = (size_t)w * h * sizeof(uint32_t);
    uint32_t *storage;
    if (!image_storage(tx, level, w, h, depth, old_depth, &storage)) return 0;

    sgl_tex image;
    image.w = w;
    image.h = h;
    image.texels = storage;
    image.is_depth = depth ? SGL_TEX_DEPTH_FLOAT : 0;
    image.opaque_alpha = internalformat == GL_RGB;
    image.microtile = (uint8_t)(sgl_tex_microtile && sgl_tex_morton_enabled && !(level == 0 && o->attachment_refs) &&
                                sgl_tex_microtile_eligible(w, h, depth));
    if (bytes) {
        if (pixels) upload_tex_rect(&image, 0, 0, w, h, format, type, bpp, pixels, source_stride);
        else if (!replacing_by_copy) tex_clear_storage(&image, storage, bytes, depth);
    }
    tex_image_2d_commit(o, tx, t, face, level, internalformat, binding, &image);
    return 1;
}

void glTexImage2D(GLenum target, GLint level, GLint internalformat,
                  GLsizei w, GLsizei h, GLint border, GLenum format, GLenum type,
                  const void *pixels)
{
    SG_NSZ_SCOPE(tex_upload);
#if defined(SGL_BAREMETAL)
    uint64_t start = BM_TextureBegin ? BM_TextureBegin() : 0;
#endif
    tex_image_2d_impl(cur_tex_for_target(target), target, level, internalformat, w, h, border,
                      format, type, pixels, 0, 0);
#if defined(SGL_BAREMETAL)
    if (BM_TextureEnd) BM_TextureEnd(BM_TEX_SOFT, start,
        w>0 && h>0 ? (uint64_t)w*h*4 : 0, 0);
#endif
}

GLuint sgl_native_texture_create(GLenum target)
{
    if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP) {
        set_err(GL_INVALID_ENUM);
        return 0;
    }
    GLuint texture;
    glGenTextures(1, &texture);
    if (!texture) return 0;
    g_textures[texture].target = target;
    g_textures[texture].tex.is_cube = target == GL_TEXTURE_CUBE_MAP;
    return texture;
}

void sgl_native_texture_destroy(GLuint texture)
{
    glDeleteTextures(1, &texture);
}

int sgl_native_texture_upload_rgba8(GLuint texture, GLenum target, GLint level,
    GLenum internalformat, GLsizei w, GLsizei h, const void *pixels,
    size_t row_bytes, size_t bytes)
{
    if (!texture || texture >= MAX_TEXTURES || !g_textures[texture].used ||
        g_textures[texture].delete_pending) { set_err(GL_INVALID_OPERATION); return 0; }
    if (internalformat == GL_RGBA8) internalformat = GL_RGBA;
    if (internalformat == GL_RGB8) internalformat = GL_RGB;
    if (internalformat != GL_RGB && internalformat != GL_RGBA) { set_err(GL_INVALID_ENUM); return 0; }
    if (w < 1 || h < 1 || w > 4096 || h > 4096 || !pixels) { set_err(GL_INVALID_VALUE); return 0; }
    const size_t packed_row = (size_t)w * 4;
    if (row_bytes < packed_row || row_bytes > PTRDIFF_MAX || bytes < packed_row ||
        (size_t)(h - 1) > (bytes - packed_row) / row_bytes) {
        set_err(GL_INVALID_VALUE);
        return 0;
    }
    SG_NSZ_SCOPE(tex_upload);
    return tex_image_2d_impl(texture, target, level, internalformat, w, h, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, pixels, 0, row_bytes);
}

int sgl_native_texture_set_sampler(GLuint texture, const sgl_native_sampler *sampler)
{
    if (!glIsTexture(texture)) { set_err(GL_INVALID_OPERATION); return 0; }
    if (!sampler || !(sampler->anisotropy >= 1.f)) { set_err(GL_INVALID_VALUE); return 0; }
    const uint8_t wrap_s = sampler_wrap(sampler->wrap_s);
    const uint8_t wrap_t = sampler_wrap(sampler->wrap_t);
    if (!wrap_s || !wrap_t || !sampler_min_valid(sampler->min_filter) ||
        (sampler->mag_filter != GL_NEAREST && sampler->mag_filter != GL_LINEAR)) {
        set_err(GL_INVALID_ENUM);
        return 0;
    }

    /* One barrier for the whole descriptor. Queued draws retain sampler
     * pointers and must finish before any of these fields can change. */
    sg_framebin_barrier();
    tex_obj *o = &g_textures[texture];
    sampler_apply_min(&o->tex, sampler->min_filter);
    o->tex.mag_filter = sampler->mag_filter == GL_LINEAR ? 2 : 1;
    o->tex.wrap_s = wrap_s;
    o->tex.wrap_t = wrap_t;
    tex_set_max_aniso(o, sampler->anisotropy);
    tex_sync_sampler_state(o);
    return 1;
}


void glTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                     GLsizei w, GLsizei h, GLenum format, GLenum type,
                     const void *pixels)
{
    SG_NSZ_SCOPE(tex_upload);
    int face = cube_face_index(target);
    if (target != GL_TEXTURE_2D && face < 0) { set_err(GL_INVALID_ENUM); return; }
    if (level < 0 || level >= SGL_MAX_MIP || (w > 0 && h > 0 && !pixels)) {
        set_err(GL_INVALID_VALUE);
        return;
    }
    int bpp = upload_pixel_size(format, type);
    if (!bpp) return;
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return; }
    tex_obj *o = &g_textures[t];
    sgl_tex *tx = (face >= 0) ? &o->cube[face] : &o->tex;
    GLenum internalformat = o->image_format[face + 1][level];
    if (o->compressed_format[face + 1][level] ||
        (internalformat && internalformat != format &&
         !(internalformat == GL_RGB && format == GL_RGBA && type == GL_UNSIGNED_BYTE) &&
         !(is_depth_internalformat(internalformat) && format == GL_DEPTH_COMPONENT))) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    sgl_tex view = *tx;
    if (level) {
        if (!tx->mips) { set_err(GL_INVALID_OPERATION); return; }
        view.w = tx->mips[level].w;
        view.h = tx->mips[level].h;
        view.texels = tx->mips[level].texels;
        view.microtile = (uint8_t)((tx->mip_microtile_mask >> level) & 1u);
        view.opaque_alpha = internalformat == GL_RGB;
        view.is_depth = is_depth_internalformat(internalformat) ? SGL_TEX_DEPTH_FLOAT : 0;
    }
    if (!view.texels) { set_err(GL_INVALID_OPERATION); return; }
    if (format == GL_DEPTH_COMPONENT && view.is_depth != SGL_TEX_DEPTH_FLOAT) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    if (!rect_fits(xoffset, yoffset, w, h, view.w, view.h)) { set_err(GL_INVALID_VALUE); return; }
    sg_framebin_barrier();   /* overwrites texels a recorded draw points at */
    upload_tex_rect(&view, xoffset, yoffset, w, h, format, type, bpp, pixels, 0);
    if (face >= 0 && level == 0) tex_update_norm_cube(o);
    else if (face < 0 && level == 0 && xoffset == 0 && w > 0 && h > 0)
        o->tex.left_edge_zero_rgb = sgl_tex_detect_left_edge_zero(&o->tex);
    if (!level && w && h && view.is_depth && C.framebuffer) sg_framebuffer_texture_changed(t, 0);
}

/* Check sizes before touching existing storage, even for NULL client data. */
static int compressed_size_ok(GLsizei w, GLsizei h, GLenum format, GLsizei size)
{
    size_t bytes = (size_t)((w + 3) / 4) * (size_t)((h + 3) / 4) *
                   (size_t)compressed_format_block_bytes(format);
    if (size < 0 || (size_t)size != bytes) { set_err(GL_INVALID_VALUE); return 0; }
    return 1;
}

unsigned long sgl_dbg_dds_uploads, sgl_dbg_dds_mips, sgl_dbg_dds_bytes;

static void compressed_tex_image_2d_impl(GLenum target, GLint level, GLenum internalformat,
                            GLsizei w, GLsizei h, GLint border,
                            GLsizei imageSize, const void *data)
{
    int face = cube_face_index(target);
    if (target != GL_TEXTURE_2D && face < 0) { set_err(GL_INVALID_ENUM); return; }
    if (!compressed_format_block_bytes(internalformat)) { set_err(GL_INVALID_ENUM); return; }
    if (!image_size_ok(face, level, w, h)) { set_err(GL_INVALID_VALUE); return; }
    if (border != 0) { set_err(GL_INVALID_OPERATION); return; }
    if (!compressed_size_ok(w, h, internalformat, imageSize)) return;
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return; }
    tex_obj *o = &g_textures[t];
    GLenum binding = face >= 0 ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    if (o->target && o->target != binding) { set_err(GL_INVALID_OPERATION); return; }
    if (level && !SGL_TEXTURE_FULL_NPOT &&
        (is_npot_image(w, h) || texture_requires_npot_clamp(o))) {
        set_err(GL_INVALID_VALUE);
        return;
    }
    /* Deferred draws must consume the previous texels before replacement. */
    sg_framebin_barrier();
    sgl_tex *tx = face >= 0 ? &o->cube[face] : &o->tex;
    int old_depth = level ? is_depth_internalformat(o->image_format[face + 1][level]) :
                            tx->is_depth == SGL_TEX_DEPTH_FLOAT;
    size_t bytes = (size_t)w * (size_t)h * 4;
    uint32_t *pixels;
    if (!image_storage(tx, level, w, h, 0, old_depth, &pixels)) return;
    sgl_tex view = *tx;
    view.w = w; view.h = h; view.texels = pixels;
    view.microtile = (uint8_t)(sgl_tex_microtile && sgl_tex_morton_enabled && !(level == 0 && o->attachment_refs) &&
                               sgl_tex_microtile_eligible(w, h, 0));
    if (data && bytes) upload_compressed_rect(&view, 0, 0, w, h, internalformat, imageSize, data);
    else if (bytes) memset(pixels, 0, bytes);
    view.is_depth = 0;
    view.opaque_alpha = internalformat == GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
    mip_replace_level(tx, level, &view);
    if (level == 0) {
        memset(o->compressed_format[face + 1], 0, SGL_MAX_MIP);
        memset(o->image_format[face + 1], 0, sizeof(o->image_format[0]));
    }
    o->compressed_format[face + 1][level] = (uint8_t)(internalformat - GL_COMPRESSED_RGB_S3TC_DXT1_EXT + 1);
    o->image_format[face + 1][level] = (uint16_t)internalformat;
    o->target = binding;
    ++sgl_dbg_dds_uploads;
    if (level) ++sgl_dbg_dds_mips;
    sgl_dbg_dds_bytes += imageSize;
    if (face >= 0 && !level) {
        o->tex.is_cube = 1;
        o->cube_mask |= (uint8_t)(1u << face);
        o->tex.cube_faces[face] = tx;
        tex_update_norm_cube(o);
    }
    if (!level) tex_sync_sampler_state(o);
    else if (face < 0 && o->tex.nmip > 1) o->tex.left_edge_zero_rgb = 0;
    if (!level && C.framebuffer) sg_framebuffer_texture_changed(t, 0);
}

void glCompressedTexImage2D(GLenum target, GLint level, GLenum internalformat,
                            GLsizei w, GLsizei h, GLint border,
                            GLsizei imageSize, const void *data)
{
    SG_NSZ_SCOPE(tex_upload);
#if defined(SGL_BAREMETAL)
    uint64_t start = BM_TextureBegin ? BM_TextureBegin() : 0;
#endif
    compressed_tex_image_2d_impl(target, level, internalformat, w, h, border, imageSize, data);
#if defined(SGL_BAREMETAL)
    if (BM_TextureEnd) BM_TextureEnd(BM_TEX_SOFT, start,
        imageSize > 0 ? (uint64_t)imageSize : 0, "DDS");
#endif
}

void glCompressedTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                               GLsizei w, GLsizei h, GLenum format,
                               GLsizei imageSize, const void *data)
{
    int face = cube_face_index(target);
    if (target != GL_TEXTURE_2D && face < 0) { set_err(GL_INVALID_ENUM); return; }
    if (!compressed_format_block_bytes(format)) { set_err(GL_INVALID_ENUM); return; }
    if (level < 0 || level >= SGL_MAX_MIP || xoffset < 0 || yoffset < 0 || w < 0 || h < 0) {
        set_err(GL_INVALID_VALUE); return;
    }
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return; }
    tex_obj *o = &g_textures[t];
    sgl_tex *tx = face >= 0 ? &o->cube[face] : &o->tex;
    sgl_tex view = *tx;
    if (level > 0) {
        if (!tx->mips || level >= tx->nmip) { set_err(GL_INVALID_OPERATION); return; }
        view.w = tx->mips[level].w; view.h = tx->mips[level].h;
        view.texels = tx->mips[level].texels;
        view.microtile = (uint8_t)((tx->mip_microtile_mask >> level) & 1u);
    }
    if (!view.texels || o->compressed_format[face + 1][level] !=
        format - GL_COMPRESSED_RGB_S3TC_DXT1_EXT + 1) { set_err(GL_INVALID_OPERATION); return; }
    if (!rect_fits(xoffset, yoffset, w, h, view.w, view.h)) {
        set_err(GL_INVALID_VALUE); return;
    }
    if ((xoffset & 3) || (yoffset & 3) ||
        ((w & 3) && w != view.w - xoffset) || ((h & 3) && h != view.h - yoffset)) {
        set_err(GL_INVALID_OPERATION); return;
    }
    if (!compressed_size_ok(w, h, format, imageSize)) return;
    sg_framebin_barrier();
    if (data && w && h) {
        upload_compressed_rect(&view, xoffset, yoffset, w, h, format, imageSize, data);
        if (face >= 0 && level == 0) tex_update_norm_cube(o);
        else if (face < 0 && level == 0 && xoffset == 0)
            o->tex.left_edge_zero_rgb = sgl_tex_detect_left_edge_zero(&o->tex);
    }
}

static sgl_tex *bound_tex_for_target(GLenum target, tex_obj **owner)
{
    int face = cube_face_index(target);
    if (target != GL_TEXTURE_2D && face < 0) { set_err(GL_INVALID_ENUM); return 0; }
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return 0; }
    tex_obj *o = &g_textures[t];
    if (owner) *owner = o;
    return (face >= 0) ? &o->cube[face] : &o->tex;
}

void glCopyTexImage2D(GLenum target, GLint level, GLenum internalformat,
                      GLint x, GLint y, GLsizei w, GLsizei h, GLint border)
{
    sg_framebin_barrier();   /* READS the framebuffer AND overwrites texels */
    if (C.framebuffer && sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE) {
        set_err(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    if (level < 0 || border != 0 || !source_rect_ok(x, y, w, h)) { set_err(GL_INVALID_VALUE); return; }
    if (!color_internalformat_ok(internalformat)) { set_err(GL_INVALID_ENUM); return; }
    if (!C.fb->color) { set_err(GL_INVALID_OPERATION); return; }
    if (tex_image_2d_impl(cur_tex_for_target(target), target, level, internalformat, w, h, border,
                          internalformat, GL_UNSIGNED_BYTE, NULL, 1, 0) && w && h)
        glCopyTexSubImage2D(target, level, 0, 0, x, y, w, h);
}

void glCopyTexSubImage2D(GLenum target, GLint level, GLint xoffset, GLint yoffset,
                         GLint x, GLint y, GLsizei w, GLsizei h)
{
    if (level < 0 || level >= SGL_MAX_MIP) { set_err(GL_INVALID_VALUE); return; }
    if (C.framebuffer && sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE) {
        set_err(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    if (!source_rect_ok(x, y, w, h)) { set_err(GL_INVALID_VALUE); return; }
    tex_obj *o = 0;
    const sgl_tex *base = bound_tex_for_target(target, &o);
    if (!base) return;
    int face = cube_face_index(target);
    GLenum internalformat = o->image_format[face + 1][level];
    if (o->compressed_format[face + 1][level]) { set_err(GL_INVALID_OPERATION); return; }
    sgl_tex view = *base;
    sgl_tex *tx = &view;
    if (level) {
        if (!base->mips) { set_err(GL_INVALID_OPERATION); return; }
        view.w = base->mips[level].w;
        view.h = base->mips[level].h;
        view.texels = base->mips[level].texels;
        view.microtile = (uint8_t)((base->mip_microtile_mask >> level) & 1u);
        view.opaque_alpha = internalformat == GL_RGB;
        view.is_depth = is_depth_internalformat(internalformat) ? SGL_TEX_DEPTH_FLOAT : 0;
    }
    if (!tx->texels) { set_err(GL_INVALID_OPERATION); return; }
    if (!rect_fits(xoffset, yoffset, w, h, tx->w, tx->h)) {
        set_err(GL_INVALID_VALUE);
        return;
    }
    if (tx->is_depth ? !C.fb->depth : !C.fb->color) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    if (tx->is_depth == SGL_TEX_DEPTH_FLOAT && sgl_texture_depth(tx) == C.fb->depth) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    if (w == 0 || h == 0) return;
    /* Only flush tiles overlapping the copied framebuffer rect unless a queued
     * draw already samples the destination texture (whose texels we overwrite). */
    if (sg_framebin_has_tex(&o->tex))
        sg_framebin_barrier();
    else
        sg_framebin_flush_rect(x, C.fb->h - y - h, w, h);
    if (tx->is_depth == SGL_TEX_DEPTH_FLOAT) {
        float *pixels = sgl_texture_depth(tx);
        /* Preserve the Doom depth-capture path. Both images have native
         * float storage with the same top-down row convention. */
        for (int row = 0; row < h; ++row) {
            const float *src = C.fb->depth + (size_t)(C.fb->h - 1 - (y + row)) * C.fb->w + x;
            float *dst = pixels + (size_t)(tx->h - 1 - (yoffset + row)) * tx->w + xoffset;
            memcpy(dst, src, (size_t)w * sizeof(*dst));
        }
    } else if (tx->is_depth) {
        /* Capture scene depth: a depth texel = the window-z float's raw IEEE-754
         * bits (matches fb_depth_at_gl / glReadPixels). The source row and the
         * destination texel row are both contiguous and float->u32 is a bitwise
         * no-op, so copy each row straight (RVV e32m4 vle32/vse32 -> inline MO_128). */
        for (int row = 0; row < h; ++row) {
            uint32_t *dst = tx->texels + (size_t)(yoffset + row) * (size_t)tx->w + (size_t)xoffset;
#if SG_TEX_RVV
            int fy = C.fb->h - 1 - (y + row);
            const float *src = C.fb->depth + (size_t)fy * (size_t)C.fb->w + (size_t)x;
            const size_t vlmax = __riscv_vsetvlmax_e32m4();
            int col = 0;
            for (; col + (int)vlmax <= w; col += (int)vlmax) {
                vfloat32m4_t z = __riscv_vle32_v_f32m4(&src[col], vlmax);
                __riscv_vse32_v_u32m4(&dst[col], __riscv_vreinterpret_v_f32m4_u32m4(z), vlmax);
            }
            for (; col < w; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(w - col));
                vfloat32m4_t z = __riscv_vle32_v_f32m4(&src[col], vl);
                __riscv_vse32_v_u32m4(&dst[col], __riscv_vreinterpret_v_f32m4_u32m4(z), vl);
                col += (int)vl;
            }
#else
            for (int col = 0; col < w; ++col)
                dst[col] = fb_depth_at_gl(x + col, y + row);
#endif
        }
    } else if (tx->microtile) {
        if (((xoffset | yoffset | w | h) & 3) == 0) {
            const uint8_t *src0 = (const uint8_t *)(const void *)(
                C.fb->color + (size_t)(C.fb->h - 1 - y) * (size_t)C.fb->w + (size_t)x);
            ptrdiff_t row_step = -(ptrdiff_t)C.fb->w * (ptrdiff_t)sizeof(uint32_t);
            uintptr_t bits = (uintptr_t)src0 | (uintptr_t)(C.fb->w * sizeof(uint32_t));
            int aligned = (bits & 7u) == 0 ? 8 : 4;
            sg_tex_upload_microtile_rgba4(tx->texels, tx->w, xoffset, yoffset, w, h,
                                          src0, row_step, tx->opaque_alpha, aligned);
        } else {
            uint32_t alpha = tx->opaque_alpha ? 0xff000000u : 0;
            for (int row = 0; row < h; ++row) {
                const uint32_t *src = C.fb->color + (size_t)(C.fb->h - 1 - (y + row)) * (size_t)C.fb->w + (size_t)x;
                int dy = yoffset + row;
                size_t ty_base = ((size_t)(dy >> 2) * (size_t)(tx->w >> 2)) << 4;
                size_t ly_off = (size_t)(dy & 3) << 2;
                if (((xoffset | w) & 3) == 0) {
                    int aligned = (((uintptr_t)src & 7u) == 0) ? 8 : 4;
                    uint32_t *d = tx->texels + ty_base + (((size_t)(xoffset >> 2)) << 4) + ly_off;
                    if (alpha) {
                        for (int col = 0; col < w; col += 4, d += 16)
                            sg_tex_copy4_rgba_opaque(d, (const uint8_t *)(const void *)(src + col), aligned);
                    } else {
                        for (int col = 0; col < w; col += 4, d += 16)
                            sg_tex_copy4_rgba_raw(d, (const uint8_t *)(const void *)(src + col), aligned);
                    }
                } else {
                    for (int col = 0; col < w; ++col) {
                        int dx = xoffset + col;
                        tx->texels[ty_base + (((size_t)(dx >> 2)) << 4) + ly_off + (size_t)(dx & 3)] = src[col] | alpha;
                    }
                }
            }
        }
    } else {
        for (int row = 0; row < h; ++row) {
            uint32_t *dst = tx->texels + (size_t)(yoffset + row) * (size_t)tx->w + (size_t)xoffset;
            const uint32_t *src = C.fb->color + (size_t)(C.fb->h - 1 - (y + row)) * (size_t)C.fb->w + (size_t)x;
            uint32_t alpha = tx->opaque_alpha ? 0xff000000u : 0;
#if SG_TEX_RVV
            const size_t vlmax = __riscv_vsetvlmax_e32m4();
            int col = 0;
            if (alpha) {
                for (; col + (int)vlmax <= w; col += (int)vlmax) {
                    vuint32m4_t pixels = __riscv_vle32_v_u32m4(src + col, vlmax);
                    __riscv_vse32_v_u32m4(dst + col, __riscv_vor_vx_u32m4(pixels, alpha, vlmax), vlmax);
                }
                for (; col < w; ) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(w - col));
                    vuint32m4_t pixels = __riscv_vle32_v_u32m4(src + col, vl);
                    __riscv_vse32_v_u32m4(dst + col, __riscv_vor_vx_u32m4(pixels, alpha, vl), vl);
                    col += (int)vl;
                }
            } else {
                for (; col + (int)vlmax <= w; col += (int)vlmax)
                    __riscv_vse32_v_u32m4(dst + col, __riscv_vle32_v_u32m4(src + col, vlmax), vlmax);
                for (; col < w; ) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(w - col));
                    __riscv_vse32_v_u32m4(dst + col, __riscv_vle32_v_u32m4(src + col, vl), vl);
                    col += (int)vl;
                }
            }
#else
            for (int col = 0; col < w; ++col)
                dst[col] = src[col] | alpha;
#endif
        }
    }
    if (face >= 0 && level == 0) tex_update_norm_cube(o);
    else if (face < 0 && level == 0 && xoffset == 0 && w > 0 && h > 0)
        o->tex.left_edge_zero_rgb = sgl_tex_detect_left_edge_zero(&o->tex);
}

void glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height,
                  GLenum format, GLenum type, void *pixels)
{
    sg_framebin_barrier();   /* complete recorded draws before reading the framebuffer */
    if (!pixels) return;
    if (C.framebuffer && sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE) {
        set_err(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    if (!source_rect_ok(x, y, width, height)) { set_err(GL_INVALID_VALUE); return; }
    int bpp = 0;
    if ((format == GL_RGB || format == GL_RGBA) && type == GL_UNSIGNED_BYTE) bpp = (format == GL_RGB) ? 3 : 4;
    else if (format == GL_RGB && type == GL_UNSIGNED_SHORT_5_6_5) bpp = 2;
    else if (format == GL_DEPTH_COMPONENT && type == GL_FLOAT) bpp = 4;
    else if (format == GL_STENCIL_INDEX && type == GL_UNSIGNED_BYTE) bpp = 1;
    else { set_err(GL_INVALID_ENUM); return; }
    if ((format == GL_DEPTH_COMPONENT && !C.fb->depth) ||
        (format == GL_STENCIL_INDEX && !C.fb->stencil) ||
        ((format == GL_RGB || format == GL_RGBA) && !C.fb->color)) {
        set_err(GL_INVALID_OPERATION);
        return;
    }

    uint8_t *dst0 = (uint8_t *)pixels;
    size_t stride = pixel_row_stride(width, bpp, C.pack_alignment);
    for (int row = 0; row < height; ++row) {
        uint8_t *dst = dst0 + (size_t)row * stride;
        int fy = C.fb->h - 1 - (y + row);
        for (int col = 0; col < width; ++col) {
            int fx = x + col;
            if (format == GL_DEPTH_COMPONENT) {
                float z = C.fb->depth[(size_t)fy * (size_t)C.fb->w + (size_t)fx];
                memcpy(dst + (size_t)col * 4, &z, 4);
            } else if (format == GL_STENCIL_INDEX) {
                dst[col] = C.fb->stencil[(size_t)fy * (size_t)C.fb->w + (size_t)fx];
            } else {
                uint32_t c = C.fb->color[(size_t)fy * (size_t)C.fb->w + (size_t)fx];
                uint8_t r = (uint8_t)(c & 0xFF);
                uint8_t g = (uint8_t)((c >> 8) & 0xFF);
                uint8_t b = (uint8_t)((c >> 16) & 0xFF);
                if (type == GL_UNSIGNED_SHORT_5_6_5) {
                    uint16_t v = (uint16_t)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
                    memcpy(dst + (size_t)col * 2, &v, 2);
                } else {
                    uint8_t *p = dst + (size_t)col * bpp;
                    p[0] = r; p[1] = g; p[2] = b;
                    if (format == GL_RGBA) p[3] = (uint8_t)((c >> 24) & 0xFF);
                }
            }
        }
    }
}

void glGenerateMipmap(GLenum target)
{
    sg_framebin_barrier();   /* rewrites texel levels */
    if (!tex_target_ok(target)) { set_err(GL_INVALID_ENUM); return; }
    GLuint t = cur_tex_for_target(target);
    if (!t || t >= MAX_TEXTURES || !g_textures[t].used) { set_err(GL_INVALID_OPERATION); return; }
    tex_obj *o = &g_textures[t];
    if (texture_requires_npot_clamp(o) || o->tex.is_depth) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    if (o->tex.is_cube) {
        for (int f = 0; f < 6; ++f) {
            if (o->cube_mask & (1u << f)) {
                mip_generate(&o->cube[f]);
                for (int l = 1; l < o->cube[f].nmip; ++l) {
                    o->compressed_format[f + 1][l] = o->compressed_format[f + 1][0];
                    o->image_format[f + 1][l] = o->image_format[f + 1][0];
                }
            }
        }
        return;
    }
    mip_generate(&o->tex);
    if (o->tex.nmip > 1) o->tex.left_edge_zero_rgb = 0;
    for (int l = 1; l < o->tex.nmip; ++l) {
        o->compressed_format[0][l] = o->compressed_format[0][0];
        o->image_format[0][l] = o->image_format[0][0];
    }
}
