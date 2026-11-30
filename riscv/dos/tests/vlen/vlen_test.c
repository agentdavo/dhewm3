/*
 * RVV width conformance payload: runs a battery of vector operations at every
 * SEW/LMUL and checks each against a scalar reference, at whatever VLEN the
 * hart has. Built once per VLEN (runtime.c panics on a vlenb that differs from
 * the zvl<N>b it was compiled for) by riscv/dos/tests/vlen/Makefile.
 *
 * Aimed at the edges a wider VLEN moves:
 *   - LMUL=8 groups: at VLEN=2048 one op spans 2048 bytes, TCG's gvec maximum
 *   - vsetvli rd, x0 (VLMAX request) and e8/m8 VLMAX = VLEN
 *   - masks with VLMAX bits (a full register at e8/m8)
 *   - vrgatherei16 indices past 255, slides by > 256 elements
 *   - whole-register vl8re32 / vs8r / vmv8r
 *   - reductions and vcompress across a full m8 group
 * Prints one [vlen] line per group and "[vlen] RESULT PASS/FAIL n".
 */
#include <stdint.h>
#include <riscv_vector.h>
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"

#ifndef EXPECT_VLEN
#error "build with -DEXPECT_VLEN=<bits>"
#endif

#define N_MAX (8 * 2048 / 8 * 3 + 7)   /* > 3 x e8/m8 VLMAX at VLEN 2048 */

static uint8_t  a8[N_MAX], b8[N_MAX], r8[N_MAX];
static uint16_t a16[N_MAX], b16[N_MAX], r16[N_MAX];
static uint32_t a32[N_MAX], b32[N_MAX], r32[N_MAX];
static uint64_t a64[N_MAX], b64[N_MAX], r64[N_MAX];
static float    af[N_MAX], bf[N_MAX], cf[N_MAX], rf[N_MAX];
static int g_fail, g_checks;

static void check(int ok, const char *what, long idx, long got, long want)
{
    g_checks++;
    if (!ok) {
        if (g_fail < 12)
            printf("[vlen]   MISMATCH %s at %ld: got %ld want %ld\n", what, idx, got, want);
        g_fail++;
    }
}

static uint32_t lcg = 12345u;
static uint32_t rnd(void) { lcg = lcg * 1664525u + 1013904223u; return lcg >> 7; }

static void fill(void)
{
    for (int i = 0; i < N_MAX; i++) {
        a8[i] = (uint8_t)rnd();  b8[i] = (uint8_t)rnd();
        a16[i] = (uint16_t)rnd(); b16[i] = (uint16_t)rnd();
        a32[i] = rnd();          b32[i] = rnd();
        a64[i] = ((uint64_t)rnd() << 32) ^ rnd();
        b64[i] = ((uint64_t)rnd() << 32) ^ rnd();
        /* small integers: products/sums stay exact in float */
        af[i] = (float)(int)(rnd() % 2001 - 1000);
        bf[i] = (float)(int)(rnd() % 61 - 30);
        cf[i] = (float)(int)(rnd() % 2001 - 1000);
    }
}

/* Strip-mined a*b+a at every SEW and LMUL. */
#define INT_OP(SEW, LM, T)                                                       \
static void int_##SEW##_##LM(int n)                                              \
{                                                                                \
    for (int i = 0; i < n;) {                                                    \
        size_t vl = __riscv_vsetvl_e##SEW##LM((size_t)(n - i));                  \
        vuint##SEW##LM##_t va = __riscv_vle##SEW##_v_u##SEW##LM(&a##SEW[i], vl); \
        vuint##SEW##LM##_t vb = __riscv_vle##SEW##_v_u##SEW##LM(&b##SEW[i], vl); \
        vuint##SEW##LM##_t vr = __riscv_vmacc_vv_u##SEW##LM(va, va, vb, vl);     \
        __riscv_vse##SEW##_v_u##SEW##LM(&r##SEW[i], vr, vl);                     \
        i += (int)vl;                                                            \
    }                                                                            \
    for (int i = 0; i < n; i++) {                                                \
        T want = (T)(a##SEW[i] + (T)(a##SEW[i] * b##SEW[i]));                    \
        check(r##SEW[i] == want, "vmacc.e" #SEW #LM, i, (long)r##SEW[i], (long)want); \
    }                                                                            \
}
INT_OP(8, m1, uint8_t)  INT_OP(8, m2, uint8_t)  INT_OP(8, m4, uint8_t)  INT_OP(8, m8, uint8_t)
INT_OP(16, m1, uint16_t) INT_OP(16, m2, uint16_t) INT_OP(16, m4, uint16_t) INT_OP(16, m8, uint16_t)
INT_OP(32, m1, uint32_t) INT_OP(32, m2, uint32_t) INT_OP(32, m4, uint32_t) INT_OP(32, m8, uint32_t)
INT_OP(64, m1, uint64_t) INT_OP(64, m2, uint64_t) INT_OP(64, m4, uint64_t) INT_OP(64, m8, uint64_t)

static void float_m8(int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t va = __riscv_vle32_v_f32m8(&af[i], vl);
        vfloat32m8_t vb = __riscv_vle32_v_f32m8(&bf[i], vl);
        vfloat32m8_t vc = __riscv_vle32_v_f32m8(&cf[i], vl);
        __riscv_vse32_v_f32m8(&rf[i], __riscv_vfmacc_vv_f32m8(vc, va, vb, vl), vl);
        i += (int)vl;
    }
    for (int i = 0; i < n; i++) {
        float want = cf[i] + af[i] * bf[i];
        check(rf[i] == want, "vfmacc.e32m8", i, (long)rf[i], (long)want);
    }
}

static void vlmax_checks(void)
{
    unsigned long vlenb = rv_get_platform_caps()->vlenb;
    size_t e8m8 = __riscv_vsetvlmax_e8m8();      /* vsetvli rd, x0 */
    size_t e64m1 = __riscv_vsetvlmax_e64m1();
    size_t e32m8 = __riscv_vsetvlmax_e32m8();
    printf("[vlen] vlenb=%lu VLEN=%lu  VLMAX e8m8=%lu e32m8=%lu e64m1=%lu\n",
           vlenb, vlenb * 8, (unsigned long)e8m8, (unsigned long)e32m8, (unsigned long)e64m1);
    check(vlenb * 8 == EXPECT_VLEN, "VLEN", 0, (long)(vlenb * 8), EXPECT_VLEN);
    check(e8m8 == vlenb * 8, "VLMAX e8m8", 0, (long)e8m8, (long)(vlenb * 8));
    check(e32m8 == vlenb * 2, "VLMAX e32m8", 0, (long)e32m8, (long)(vlenb * 2));
    check(e64m1 == vlenb / 8, "VLMAX e64m1", 0, (long)e64m1, (long)(vlenb / 8));
    /* AVL larger than any VLMAX must clamp to VLMAX. */
    size_t big = __riscv_vsetvl_e8m8(1u << 20);
    check(big == e8m8, "vsetvl clamp", 0, (long)big, (long)e8m8);
}

/* Full-group mask: compare at e8/m8 (VLMAX mask bits == VLEN), count with vcpop. */
static void mask_m8(void)
{
    size_t vl = __riscv_vsetvlmax_e8m8();
    vuint8m8_t va = __riscv_vle8_v_u8m8(a8, vl);
    vbool1_t m = __riscv_vmsltu_vx_u8m8_b1(va, 100, vl);
    long got = (long)__riscv_vcpop_m_b1(m, vl);
    long want = 0, first = -1;
    for (size_t i = 0; i < vl; i++) if (a8[i] < 100) { want++; if (first < 0) first = (long)i; }
    check(got == want, "vcpop.m b1", 0, got, want);
    long f = __riscv_vfirst_m_b1(m, vl);
    check(f == first, "vfirst.m b1", 0, f, first);
    /* vcompress the selected bytes across the whole group */
    vuint8m8_t vc = __riscv_vcompress_vm_u8m8(va, m, vl);
    __riscv_vse8_v_u8m8(r8, vc, (size_t)want);
    for (long i = 0, k = 0; i < (long)vl; i++)
        if (a8[i] < 100) { check(r8[k] == a8[i], "vcompress e8m8", k, r8[k], a8[i]); k++; }
}

/* Reverse a full e16/m8 group with vrgatherei16 (indices up to VLMAX-1 > 255). */
static void gather_m8(void)
{
    size_t vl = __riscv_vsetvlmax_e16m8();
    vuint16m8_t idx = __riscv_vrsub_vx_u16m8(__riscv_vid_v_u16m8(vl), (uint16_t)(vl - 1), vl);
    vuint16m8_t va = __riscv_vle16_v_u16m8(a16, vl);
    __riscv_vse16_v_u16m8(r16, __riscv_vrgather_vv_u16m8(va, idx, vl), vl);
    for (size_t i = 0; i < vl; i++)
        check(r16[i] == a16[vl - 1 - i], "vrgather e16m8", (long)i, r16[i], a16[vl - 1 - i]);
    /* e8 data with 16-bit indices (EMUL m8): needed once VLMAX > 256. */
    size_t vl8 = __riscv_vsetvlmax_e8m4();
    vuint16m8_t idx8 = __riscv_vrsub_vx_u16m8(__riscv_vid_v_u16m8(vl8), (uint16_t)(vl8 - 1), vl8);
    vuint8m4_t vb = __riscv_vle8_v_u8m4(b8, vl8);
    __riscv_vse8_v_u8m4(r8, __riscv_vrgatherei16_vv_u8m4(vb, idx8, vl8), vl8);
    for (size_t i = 0; i < vl8; i++)
        check(r8[i] == b8[vl8 - 1 - i], "vrgatherei16 e8m4", (long)i, r8[i], b8[vl8 - 1 - i]);
}

/* Slides by more than 256 elements across an m8 group. */
static void slide_m8(void)
{
    size_t vl = __riscv_vsetvlmax_e32m8();
    size_t off = vl / 2 + 3 < vl ? vl / 2 + 3 : vl - 1;
    vuint32m8_t va = __riscv_vle32_v_u32m8(a32, vl);
    __riscv_vse32_v_u32m8(r32, __riscv_vslidedown_vx_u32m8(va, off, vl), vl);
    for (size_t i = 0; i + off < vl; i++)
        check(r32[i] == a32[i + off], "vslidedown e32m8", (long)i, (long)r32[i], (long)a32[i + off]);
    vuint32m8_t vz = __riscv_vmv_v_x_u32m8(0, vl);
    __riscv_vse32_v_u32m8(r32, __riscv_vslideup_vx_u32m8(vz, va, off, vl), vl);
    for (size_t i = off; i < vl; i++)
        check(r32[i] == a32[i - off], "vslideup e32m8", (long)i, (long)r32[i], (long)a32[i - off]);
}

static void reduce_m8(void)
{
    size_t vl = __riscv_vsetvlmax_e32m8();
    vuint32m8_t va = __riscv_vle32_v_u32m8(a32, vl);
    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, 1);
    uint32_t got = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m8_u32m1(va, z, vl));
    uint32_t want = 0;
    for (size_t i = 0; i < vl; i++) want += a32[i];
    check(got == want, "vredsum e32m8", 0, (long)got, (long)want);
    vuint32m1_t mx = __riscv_vredmaxu_vs_u32m8_u32m1(va, z, vl);
    uint32_t wmax = 0;
    for (size_t i = 0; i < vl; i++) if (a32[i] > wmax) wmax = a32[i];
    check(__riscv_vmv_x_s_u32m1_u32(mx) == wmax, "vredmaxu e32m8", 0,
          (long)__riscv_vmv_x_s_u32m1_u32(mx), (long)wmax);
}

/* Whole-register group load / move / store, independent of vtype. */
static void whole_reg_m8(void)
{
    unsigned long vlenb = rv_get_platform_caps()->vlenb;
    size_t bytes = 8 * vlenb;
    memset(r8, 0, bytes);
    __asm__ __volatile__(
        "vl8re32.v v8, (%0)\n\t"
        "vmv8r.v   v16, v8\n\t"
        "vs8r.v    v16, (%1)\n\t"
        :: "r"(a8), "r"(r8) : "memory", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
           "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
    for (size_t i = 0; i < bytes; i++)
        check(r8[i] == a8[i], "vl8re32/vmv8r/vs8r", (long)i, r8[i], a8[i]);
}

int kmain(void)
{
    printf("\n[vlen] RVV width conformance, built for VLEN=%d\n", EXPECT_VLEN);
    fill();
    vlmax_checks();
    unsigned long vlenb = rv_get_platform_caps()->vlenb;
    int n = (int)(3 * 8 * vlenb + 5);   /* 3+ full e8/m8 strips plus a tail */
    int before = g_fail;
    int_8_m1(n); int_8_m2(n); int_8_m4(n); int_8_m8(n);
    int_16_m1(n); int_16_m2(n); int_16_m4(n); int_16_m8(n);
    int_32_m1(n); int_32_m2(n); int_32_m4(n); int_32_m8(n);
    int_64_m1(n); int_64_m2(n); int_64_m4(n); int_64_m8(n);
    printf("[vlen] int vmacc e8..e64 x m1..m8 over n=%d: %s\n", n, g_fail == before ? "ok" : "FAIL");
    before = g_fail; float_m8(n);
    printf("[vlen] float vfmacc e32m8: %s\n", g_fail == before ? "ok" : "FAIL");
    before = g_fail; mask_m8();
    printf("[vlen] mask b1 vcpop/vfirst/vcompress e8m8: %s\n", g_fail == before ? "ok" : "FAIL");
    before = g_fail; gather_m8();
    printf("[vlen] vrgather e16m8 reverse: %s\n", g_fail == before ? "ok" : "FAIL");
    before = g_fail; slide_m8();
    printf("[vlen] vslideup/down e32m8: %s\n", g_fail == before ? "ok" : "FAIL");
    before = g_fail; reduce_m8();
    printf("[vlen] vredsum/vredmaxu e32m8: %s\n", g_fail == before ? "ok" : "FAIL");
    before = g_fail; whole_reg_m8();
    printf("[vlen] vl8re32/vmv8r/vs8r: %s\n", g_fail == before ? "ok" : "FAIL");
    printf("[vlen] RESULT %s %d/%d checks failed (VLEN=%lu)\n",
           g_fail ? "FAIL" : "PASS", g_fail, g_checks, vlenb * 8);
    return 0;
}
