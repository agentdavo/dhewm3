/* floor_bench.c -- vector floor under QEMU TCG: the dynamic-rounding-mode form
 * every sampler uses (fsrmi RDN; vfcvt.x.f; fsrm -- two CSR writes, each of
 * which ends the translation block) against a CSR-free form built on the
 * static-rounding vfcvt.rtz.x.f plus a compare-and-adjust. Checks every output
 * bit (integer floor AND the float fraction the samplers derive from it) over
 * hard inputs, then times both, interleaved, best-of-rounds. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include <stdint.h>
#include <riscv_vector.h>

#ifndef ITERS
#define ITERS 20000
#endif
#define N 64
static float xs[N] __attribute__((aligned(64)));
static int32_t oi_a[N], oi_b[N];
static float of_a[N], of_b[N];
static uint32_t lcg = 2463534242u;
static uint32_t rnd32(void) { lcg ^= lcg << 13; lcg ^= lcg >> 17; lcg ^= lcg << 5; return lcg; }

/* Two floors per block, the way GCC schedules the samplers' u/v pair. */
static inline void floor_rm(vfloat32m2_t x, size_t vl, vint32m2_t *fi, vfloat32m2_t *fr)
{
    *fi = __riscv_vfcvt_x_f_v_i32m2_rm(x, __RISCV_FRM_RDN, vl);
    *fr = __riscv_vfsub_vv_f32m2(x, __riscv_vfcvt_f_x_v_f32m2(*fi, vl), vl);
}

static inline void floor_rtz(vfloat32m2_t x, size_t vl, vint32m2_t *fi, vfloat32m2_t *fr)
{
    vint32m2_t t = __riscv_vfcvt_rtz_x_f_v_i32m2(x, vl);
    vfloat32m2_t tf = __riscv_vfcvt_f_x_v_f32m2(t, vl);
    vbool16_t m = __riscv_vmflt_vv_f32m2_b16(x, tf, vl);       /* trunc went up: x<0, non-integer */
    t = __riscv_vssub_vx_i32m2_mu(m, t, t, 1, vl);       /* saturate: INT_MIN stays INT_MIN, as RDN gives */
    tf = __riscv_vfcvt_f_x_v_f32m2(t, vl);
    *fi = t;
    *fr = __riscv_vfsub_vv_f32m2(x, tf, vl);
}

#define BODY(F, OI, OF) do {                                                       \
        for (size_t i = 0; i < N; i += vl) {                                       \
            vfloat32m2_t u = __riscv_vle32_v_f32m2(xs + i, vl);                    \
            vfloat32m2_t v = __riscv_vfadd_vf_f32m2(u, 0.25f, vl);                  \
            vint32m2_t ui, vi; vfloat32m2_t uf, vf;                                 \
            F(u, vl, &ui, &uf); F(v, vl, &vi, &vf);                                 \
            __riscv_vse32_v_i32m2(OI + i, __riscv_vadd_vv_i32m2(ui, vi, vl), vl);  \
            __riscv_vse32_v_f32m2(OF + i, __riscv_vfadd_vv_f32m2(uf, vf, vl), vl); \
        } } while (0)

static void __attribute__((noinline)) run_a(size_t vl) { BODY(floor_rm, oi_a, of_a); }
static void __attribute__((noinline)) run_b(size_t vl) { BODY(floor_rtz, oi_b, of_b); }

static int check(const char *what)
{
    size_t vl = __riscv_vsetvlmax_e32m2();
    run_a(vl); run_b(vl);
    for (int i = 0; i < N; ++i) {
        uint32_t fa, fb; memcpy(&fa, &of_a[i], 4); memcpy(&fb, &of_b[i], 4);
        if (oi_a[i] != oi_b[i] || fa != fb) {
            uint32_t xb; memcpy(&xb, &xs[i], 4);
            printf("[floor-bench] MISMATCH %s i=%d x=%08x int %d/%d frac %08x/%08x\n",
                   what, i, xb, (int)oi_a[i], (int)oi_b[i], fa, fb);
            return 1;
        }
    }
    return 0;
}

int kmain(void)
{
    static const float edge[] = { 0.f, -0.f, 1.f, -1.f, 0.5f, -0.5f, 1e-30f, -1e-30f,
        0.99999994f, -0.99999994f, 8388607.5f, -8388607.5f, 8388608.f, -8388609.f,
        16777216.f, -16777216.f, 1e9f, -1e9f, 2147483520.f, -2147483648.f, 63.75f, -63.75f };
    int fails = 0;
    size_t vl = __riscv_vsetvlmax_e32m2();
    printf("[floor-bench] vl=%lu\n", (unsigned long)vl);
    for (int i = 0; i < N; ++i) xs[i] = edge[i % (int)(sizeof edge / sizeof edge[0])];
    fails += check("edge");
    for (int r = 0; r < 4000 && !fails; ++r) {
        for (int i = 0; i < N; ++i) {
            uint32_t b = rnd32();
            if (r & 1) { float f = (float)(int32_t)(b & 0xffff) / 256.f - 128.f; xs[i] = f; continue; }
            if (r & 2) b &= 0xcfffffffu;     /* half the rounds stay near int32 range, half go anywhere */
            if ((b & 0x7f800000u) == 0x7f800000u) b ^= 0x40000000u;
            memcpy(&xs[i], &b, 4);
        }
        fails += check("random");
    }
    for (int i = 0; i < N; ++i) xs[i] = (float)(int32_t)(rnd32() & 0x3ff) / 7.f - 64.f;
    uint64_t best_a = ~0ull, best_b = ~0ull;
    for (int round = 0; round < 7; ++round) {
        uint64_t t0 = timer_ticks();
        for (int k = 0; k < ITERS; ++k) run_a(vl);
        uint64_t t1 = timer_ticks();
        for (int k = 0; k < ITERS; ++k) run_b(vl);
        uint64_t t2 = timer_ticks();
        if (t1 - t0 < best_a) best_a = t1 - t0;
        if (t2 - t1 < best_b) best_b = t2 - t1;
    }
    unsigned long long an = timer_ns_from_ticks(best_a) * 1000ull / ITERS / (N / vl * 2);
    unsigned long long bn = timer_ns_from_ticks(best_b) * 1000ull / ITERS / (N / vl * 2);
    printf("[floor-bench] per floor+frac: rm(fsrm) %llu.%03llu ns  rtz+adjust %llu.%03llu ns  ratio %llu%%\n",
           an / 1000, an % 1000, bn / 1000, bn % 1000, bn * 100 / (an ? an : 1));
    printf("[floor-bench] %s\n", fails ? "FAIL" : "ALL EXACT");
    return fails;
}
