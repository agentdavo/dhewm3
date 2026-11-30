#ifndef SGL_NATIVE_INDEX_BOUNDS_H
#define SGL_NATIVE_INDEX_BOUNDS_H

#include <stddef.h>
#include <stdint.h>

/* Both paths deliberately keep the tail scalar. GCC otherwise introduces
 * dynamic vector lengths for the short tail and for smaller index lists. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static int native_index_scan(const int *indices, size_t count, int vertex_count, int use_rvv)
{
    unsigned greatest = 0;
    size_t at = 0;
#if SG_DRAW_RVV
    if (use_rvv) {
        const size_t lanes = SG_DRAW_VLMAX_E32M2;
        if (count >= lanes) {
            const size_t vl = __riscv_vsetvlmax_e32m2();
            const uint32_t *words = (const uint32_t *)indices;
            vuint32m2_t maximum = __riscv_vle32_v_u32m2(words, vl);
            for (at = lanes; count - at >= lanes; at += lanes) {
                const vuint32m2_t values = __riscv_vle32_v_u32m2(words + at, vl);
                maximum = __riscv_vmaxu_vv_u32m2(maximum, values, vl);
            }
            /* Lane zero is already included in the reduction, so using it
             * as the seed avoids a change in vector length just to zero it. */
            const vuint32m1_t seed = __riscv_vget_v_u32m2_u32m1(maximum, 0);
            const vuint32m1_t reduced = __riscv_vredmaxu_vs_u32m2_u32m1(maximum, seed, vl);
            greatest = __riscv_vmv_x_s_u32m1_u32(reduced);
        }
    }
#else
    (void)use_rvv;
#endif
    /* The caller has validated the aligned input span. Unsigned maximum
     * also rejects negative indices against the same positive bound. */
    for (; at < count; ++at) {
        const unsigned index = (unsigned)indices[at];
        if (index > greatest) greatest = index;
    }
    return greatest < (unsigned)vertex_count ? (int)greatest : -1;
}

#endif
