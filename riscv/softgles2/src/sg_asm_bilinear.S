/*
 * sg_asm_bilinear.S -- hand-written RVV bilinear 2D sampler for softgles2.
 *
 * Bit-exact port of sgl_rvv_sample2d_bilinear_m2() (sg_sample_rvv.inc) for
 * RGBA8 (non-depth) textures, including its 1-texel-high / 1-texel-wide fast
 * paths and the coherent-row unit-stride gather. Same instructions, same
 * operand order, same rounding modes: only the call/spill overhead around it
 * is gone (the C version is reached through a noinline call, and the RVV
 * calling convention makes every vector register caller-saved, so callers
 * spill their whole live set around each of the 7 samples per interaction
 * fragment).
 *
 * Vector-length agnostic: one vsetvli e32,m2 at entry with the caller's vl;
 * nothing assumes a VLEN. Row layout matches the SoA stride the caller uses.
 *
 * C prototype (sg_asm.h):
 *   void sgl_asm_bilinear_rows_m2(const uint32_t *texels, long w, long h,
 *                                 const float *uv, float *rgba, size_t vl,
 *                                 long flags, long row_bytes, float inv255);
 *     uv    : u row at uv, v row at uv + row_bytes
 *     rgba  : r,g,b,a rows at rgba + k*row_bytes
 *     flags : bit0 = wrap (repeat), bit1 = coherent-row gather allowed
 *
 * Register map (e32,m2: 16 groups, no spills):
 *   v2  u -> fx      v4  v -> fy      v6  dx       v8  dy
 *   v10 x0           v12 x1           v14 y0       v16 y1
 *   v18 p00/q0       v20 p10/q1       v22 p01      v24 p11
 *   v26 v28 v30 channel temporaries   v0 masks
 */
    /* FLOOR dst, src, tmpf: dst = (int)floor(src) with RDN-conversion semantics
     * but WITHOUT touching frm (under QEMU TCG every CSR write ends the TB and
     * returns to the main loop). rtz conversion, then -1 where src < trunc;
     * vssub saturates so x <= -2^31 / -inf stay INT_MIN as RDN gives; NaN and
     * +inf give INT_MAX from rtz exactly as from RDN. Clobbers v0. */
    .macro FLOOR dst, src, tmpf
    vfcvt.rtz.x.f.v \dst, \src
    vfcvt.f.x.v     \tmpf, \dst
    vmflt.vv        v0, \src, \tmpf
    vssub.vx        \dst, \dst, t1, v0.t
    .endm

    .text
    .option arch, +v
    .globl  sgl_asm_bilinear_rows_m2
    .type   sgl_asm_bilinear_rows_m2, @function
    .p2align 2
sgl_asm_bilinear_rows_m2:
    vsetvli     t0, a5, e32, m2, ta, mu      /* mu: FLOOR's masked vssub keeps the other lanes */

    vle32.v     v2, (a3)                /* u */
    add         t1, a3, a7
    vle32.v     v4, (t1)                /* v */

    /* ---- sgl_rvv_wrap01_m2 ---- */
    andi        t2, a6, 1
    beqz        t2, 1f
    li          t1, 1
    FLOOR       v26, v2, v30
    FLOOR       v28, v4, v30
    vfcvt.f.x.v v26, v26
    vfcvt.f.x.v v28, v28
    vfsub.vv    v2, v2, v26
    vfsub.vv    v4, v4, v28
1:
    fmv.w.x     ft0, zero               /* 0.0f */
    li          t2, 0x3f800000
    fmv.w.x     ft1, t2                 /* 1.0f */
    vfmax.vf    v2, v2, ft0
    vfmin.vf    v2, v2, ft1
    vfmax.vf    v4, v4, ft0
    vfmin.vf    v4, v4, ft1

    /* ---- fx = u*w - 0.5, fy = v*h - 0.5 (separate mul and sub) ---- */
    fcvt.s.l    ft2, a1                 /* (float)w */
    fcvt.s.l    ft3, a2                 /* (float)h */
    li          t2, 0x3f000000
    fmv.w.x     ft4, t2                 /* 0.5f */
    vfmul.vf    v2, v2, ft2
    vfsub.vf    v2, v2, ft4
    vfmul.vf    v4, v4, ft3
    vfsub.vf    v4, v4, ft4

    /* ---- x0 = floor(fx), y0 = floor(fy); dx/dy fractions ---- */
    li          t1, 1
    FLOOR       v10, v2, v30
    FLOOR       v14, v4, v30
    vfcvt.f.x.v v26, v10
    vfcvt.f.x.v v28, v14
    vfsub.vv    v6, v2, v26             /* dx */
    vfsub.vv    v8, v4, v28             /* dy */

    vadd.vi     v12, v10, 1             /* x1 */
    vadd.vi     v16, v14, 1             /* y1 */
    addi        t4, a1, -1              /* w-1 */
    addi        t5, a2, -1              /* h-1 */
    vmin.vx     v10, v10, t4
    vmax.vx     v10, v10, zero
    vmin.vx     v12, v12, t4
    vmax.vx     v12, v12, zero
    vmin.vx     v14, v14, t5
    vmax.vx     v14, v14, zero
    vmin.vx     v16, v16, t5
    vmax.vx     v16, v16, zero

    slli        t6, a1, 2               /* row stride in bytes = w*4 */
    li          t2, 1
    beq         a2, t2, .Lh1
    beq         a1, t2, .Lw1

    /* ---- four-corner gather (sgl_rvv_quad_gather_m2) ---- */
    andi        t2, a6, 2
    beqz        t2, .Lindexed
    vmv.x.s     t2, v14                 /* a = y0[0] */
    vmsne.vx    v0, v14, t2
    vfirst.m    t3, v0
    bgez        t3, .Lindexed
    vmv.x.s     t4, v16                 /* b = y1[0] */
    vmsne.vx    v0, v16, t4
    vfirst.m    t3, v0
    bgez        t3, .Lindexed
    vid.v       v26
    vmv.x.s     t5, v10                 /* c = x0[0] */
    vadd.vx     v28, v26, t5
    vmsne.vv    v0, v10, v28
    vfirst.m    t3, v0
    bgez        t3, .Lindexed
    vmv.x.s     t1, v12                 /* d = x1[0] */
    vadd.vx     v28, v26, t1
    vmsne.vv    v0, v12, v28
    vfirst.m    t3, v0
    bgez        t3, .Lindexed
    /* unit-stride: rows a and b, columns c and d */
    slli        t2, t2, 32
    srli        t2, t2, 32
    slli        t4, t4, 32
    srli        t4, t4, 32
    slli        t5, t5, 32
    srli        t5, t5, 32
    slli        t1, t1, 32
    srli        t1, t1, 32
    mul         t2, t2, t6
    add         t2, t2, a0              /* r0 */
    mul         t4, t4, t6
    add         t4, t4, a0              /* r1 */
    slli        t5, t5, 2
    slli        t1, t1, 2
    add         t3, t2, t5
    vle32.v     v18, (t3)               /* p00 */
    add         t3, t2, t1
    vle32.v     v20, (t3)               /* p10 */
    add         t3, t4, t5
    vle32.v     v22, (t3)               /* p01 */
    add         t3, t4, t1
    vle32.v     v24, (t3)               /* p11 */
    j           .Lchannels

.Lindexed:
    vmul.vx     v26, v14, t6            /* r0 = y0*stride */
    vmul.vx     v28, v16, t6            /* r1 = y1*stride */
    vsll.vi     v10, v10, 2
    vsll.vi     v12, v12, 2
    vadd.vv     v30, v26, v10
    vluxei32.v  v18, (a0), v30          /* p00 */
    vadd.vv     v30, v26, v12
    vluxei32.v  v20, (a0), v30          /* p10 */
    vadd.vv     v30, v28, v10
    vluxei32.v  v22, (a0), v30          /* p01 */
    vadd.vv     v30, v28, v12
    vluxei32.v  v24, (a0), v30          /* p11 */

.Lchannels:
    li          t2, 0xFF
    /* CH SHIFT OUTROW: c00,c10 -> h0 (v26); c01,c11 -> h1 (v28); out = lerp(h0,h1,dy) */
    .macro CHAN p, shift, mask, dst
    .if \shift
    vsrl.vi     \dst, \p, \shift
    .if \mask
    vand.vx     \dst, \dst, t2
    .endif
    .else
    vand.vx     \dst, \p, t2
    .endif
    vfcvt.f.xu.v \dst, \dst
    vfmul.vf    \dst, \dst, fa0
    .endm
    .macro BILERP shift, mask, outoff
    CHAN        v18, \shift, \mask, v26     /* c00 */
    CHAN        v20, \shift, \mask, v28     /* c10 */
    vfsub.vv    v28, v28, v26
    vfmacc.vv   v26, v6, v28                /* h0 = c00 + dx*(c10-c00) */
    CHAN        v22, \shift, \mask, v28     /* c01 */
    CHAN        v24, \shift, \mask, v30     /* c11 */
    vfsub.vv    v30, v30, v28
    vfmacc.vv   v28, v6, v30                /* h1 = c01 + dx*(c11-c01) */
    vfsub.vv    v28, v28, v26
    vfmacc.vv   v26, v8, v28                /* out = h0 + dy*(h1-h0) */
    vse32.v     v26, (\outoff)
    .endm
    mv          t3, a4
    BILERP      0, 1, t3
    add         t3, t3, a7
    BILERP      8, 1, t3
    add         t3, t3, a7
    BILERP      16, 1, t3
    add         t3, t3, a7
    BILERP      24, 0, t3
    ret


    /* ---- degenerate axis (sg_sample_rvv.inc "Degenerate-axis fast path") ----
     * h == 1: q0 = (x0,y0), q1 = (x1,y0), lerp in dx only.
     * w == 1: q0 = (x0,y0), q1 = (x0,y1), lerp in dy only.
     * Exact: a 1-texel axis clamps both corners to 0, so the outer lerp is
     * a + d*(a-a) == a for the finite non-negative channel values involved.
     * The pair is set up as (column qa, row ra) and (column qb, row rb):
     *   v26 = qa, v28 = qb, v30 = ra, v22 = rb, t0 = 1 for dx / 0 for dy.
     * Indexed gathers only: same texels as the C path's per-gather coherence
     * test (which is a speed choice, not a semantic one). */
.Lh1:
    vmv.v.v     v26, v10
    vmv.v.v     v28, v12
    vmv.v.v     v30, v14
    vmv.v.v     v22, v14
    li          t0, 1
    j           .Lpair
.Lw1:
    vmv.v.v     v26, v10
    vmv.v.v     v28, v10
    vmv.v.v     v30, v14
    vmv.v.v     v22, v16
    li          t0, 0
.Lpair:
    vmul.vx     v24, v30, t6
    vsll.vi     v30, v26, 2
    vadd.vv     v24, v24, v30
    vluxei32.v  v18, (a0), v24          /* q0 */
    vmul.vx     v24, v22, t6
    vsll.vi     v30, v28, 2
    vadd.vv     v24, v24, v30
    vluxei32.v  v20, (a0), v24          /* q1 */

    .macro LERP1 shift, mask, outoff, dreg
    CHAN        v18, \shift, \mask, v26
    CHAN        v20, \shift, \mask, v28
    vfsub.vv    v28, v28, v26
    vfmacc.vv   v26, \dreg, v28
    vse32.v     v26, (\outoff)
    .endm
    li          t2, 0xFF
    mv          t3, a4
    beqz        t0, .Lpair_dy
    LERP1       0, 1, t3, v6
    add         t3, t3, a7
    LERP1       8, 1, t3, v6
    add         t3, t3, a7
    LERP1       16, 1, t3, v6
    add         t3, t3, a7
    LERP1       24, 0, t3, v6
    ret
.Lpair_dy:
    LERP1       0, 1, t3, v8
    add         t3, t3, a7
    LERP1       8, 1, t3, v8
    add         t3, t3, a7
    LERP1       16, 1, t3, v8
    add         t3, t3, a7
    LERP1       24, 0, t3, v8
    ret
    .size   sgl_asm_bilinear_rows_m2, .-sgl_asm_bilinear_rows_m2
