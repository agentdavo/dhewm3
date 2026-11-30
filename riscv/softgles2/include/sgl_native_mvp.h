#ifndef DOOM_NATIVE_MVP_H
#define DOOM_NATIVE_MVP_H

#include <stddef.h>
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

/* Column-major projection * model-view. Keep the exact fused operation
 * ordering of the reference RV64 matrix multiply. Output does not alias
 * either input. */
static inline void bm_native_mvp(const float *projection, const float *view, float *out)
{
#if defined(__riscv_vector)
    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vfloat32m1_t a = __riscv_vle32_v_f32m1(projection, vl);
    const vfloat32m1_t b = __riscv_vle32_v_f32m1(projection + 4, vl);
    const vfloat32m1_t c = __riscv_vle32_v_f32m1(projection + 8, vl);
    const vfloat32m1_t d = __riscv_vle32_v_f32m1(projection + 12, vl);
    for (int column = 0; column < 16; column += 4) {
        vfloat32m1_t value = __riscv_vfmul_vf_f32m1(b, view[column + 1], vl);
        value = __riscv_vfmacc_vf_f32m1(value, view[column], a, vl);
        value = __riscv_vfmacc_vf_f32m1(value, view[column + 2], c, vl);
        value = __riscv_vfmacc_vf_f32m1(value, view[column + 3], d, vl);
        __riscv_vse32_v_f32m1(out + column, value, vl);
    }
#else
    for (int column = 0; column < 16; column += 4) {
        for (int row = 0; row < 4; ++row) {
            float value = __builtin_fmaf(view[column], projection[row],
                                         view[column + 1] * projection[4 + row]);
            value = __builtin_fmaf(view[column + 2], projection[8 + row], value);
            out[column + row] = __builtin_fmaf(view[column + 3], projection[12 + row], value);
        }
    }
#endif
}

#endif
