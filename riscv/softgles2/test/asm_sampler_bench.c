/* asm_sampler_bench.c -- isolate the bilinear sampler: intrinsic C
 * (sgl_rvv_sample2d_bilinear_m2, inlined into the loop, no call/spill
 * overhead) vs the hand-written sgl_asm_bilinear_rows_m2, same inputs, same
 * process, interleaved rounds. Prints ns/call for each and checks every output
 * bit. Two input shapes: random texcoords (indexed gathers) and one coherent
 * row (unit-stride path). */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include <stdint.h>
#include "sgl.h"
#include "sg_math.h"
#include "sg_core.h"

#define TW 64
#define TH 64
#ifndef ITERS
#define ITERS 2000
#endif
static uint32_t texels[TW * TH];
static float uv[2 * SGL_SIMT_LANES] __attribute__((aligned(64)));
static float out_c[4 * SGL_SIMT_LANES] __attribute__((aligned(64)));
static float out_a[4 * SGL_SIMT_LANES] __attribute__((aligned(64)));
static uint32_t lcg = 2463534242u;
static uint32_t rnd32(void) { lcg ^= lcg << 13; lcg ^= lcg >> 17; lcg ^= lcg << 5; return lcg; }

static void __attribute__((noinline)) run_c(const sgl_tex *t, size_t vl, int wrap)
{
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, vl), v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, vl);
    vfloat32m2_t r, g, b, a;
    sgl_rvv_sample2d_bilinear_m2(t, u, v, vl, 1.f / 255.f, wrap, &r, &g, &b, &a);
    __riscv_vse32_v_f32m2(out_c, r, vl);
    __riscv_vse32_v_f32m2(out_c + SGL_SIMT_LANES, g, vl);
    __riscv_vse32_v_f32m2(out_c + 2 * SGL_SIMT_LANES, b, vl);
    __riscv_vse32_v_f32m2(out_c + 3 * SGL_SIMT_LANES, a, vl);
}

static void __attribute__((noinline)) run_a(const sgl_tex *t, size_t vl, int wrap)
{
    sgl_asm_bilinear_rows_m2(t->texels, t->w, t->h, uv, out_a, vl,
                             (wrap ? SGL_ASM_WRAP : 0) | (sgl_rvv_coherent_gather_enabled ? SGL_ASM_COHERENT : 0),
                             (long)(SGL_SIMT_LANES * sizeof(float)), 1.f / 255.f);
}

int kmain(void)
{
    sgl_tex t = { 0 };
    t.w = TW; t.h = TH; t.texels = texels; t.min_filter = 1;
    for (int i = 0; i < TW * TH; ++i) texels[i] = rnd32();
    size_t vl = __riscv_vsetvlmax_e32m2();
    printf("[asm-bench] VLEN=%lu lanes=%lu (SGL_SIMT_LANES=%d)\n",
           (unsigned long)(rv_get_platform_caps()->vlenb * 8), (unsigned long)vl, SGL_SIMT_LANES);
    int fails = 0;
    for (int shape = 0; shape < 2; ++shape)
    for (int wrap = 0; wrap < 2; ++wrap) {
        for (size_t l = 0; l < vl; ++l) {
            if (shape == 0) {   /* random: indexed gathers */
                uv[l] = (float)(rnd32() % 20000) / 10000.f - 0.5f;
                uv[SGL_SIMT_LANES + l] = (float)(rnd32() % 20000) / 10000.f - 0.5f;
            } else {            /* coherent: one row, consecutive texels */
                uv[l] = ((float)(5 + l) + 0.75f) / (float)TW;
                uv[SGL_SIMT_LANES + l] = (9.0f + 0.75f) / (float)TH;
            }
        }
        run_c(&t, vl, wrap); run_a(&t, vl, wrap);
        int bad = 0;
        for (size_t c = 0; c < 4; ++c) for (size_t l = 0; l < vl; ++l) {
            uint32_t x, y;
            memcpy(&x, out_c + c * SGL_SIMT_LANES + l, 4);
            memcpy(&y, out_a + c * SGL_SIMT_LANES + l, 4);
            bad += x != y;
        }
        fails += bad;
        uint64_t best[2] = { ~0ull, ~0ull };
        for (int round = 0; round < 6; ++round) {
            uint64_t t0 = timer_ticks();
            for (int i = 0; i < ITERS; ++i) run_c(&t, vl, wrap);
            uint64_t t1 = timer_ticks();
            for (int i = 0; i < ITERS; ++i) run_a(&t, vl, wrap);
            uint64_t t2 = timer_ticks();
            if (t1 - t0 < best[0]) best[0] = t1 - t0;
            if (t2 - t1 < best[1]) best[1] = t2 - t1;
        }
        uint64_t cn = timer_ns_from_ticks(best[0]) / ITERS, an = timer_ns_from_ticks(best[1]) / ITERS;
        printf("[asm-bench] %s wrap=%d: C %llu ns/call  asm %llu ns/call  (asm/C %llu.%02llu)  bits %s\n",
               shape ? "coherent" : "random  ", wrap, (unsigned long long)cn, (unsigned long long)an,
               (unsigned long long)(an * 100 / cn / 100), (unsigned long long)(an * 100 / cn % 100),
               bad ? "MISMATCH" : "exact");
    }
    printf("[asm-bench] %s\n", fails ? "FAIL" : "ALL EXACT");
    sbi_shutdown();
    return 0;
}
