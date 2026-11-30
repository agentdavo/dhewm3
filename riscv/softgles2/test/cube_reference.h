/* Pre-sharing sampler retained only as an independent equivalence oracle. */
SGL_RVV_ALWAYS_INLINE void cube_reference_m2(const sgl_tex *cube,
        vfloat32m2_t dx, vfloat32m2_t dy, vfloat32m2_t dz, size_t vl, float inv255,
        vfloat32m2_t *tr, vfloat32m2_t *tg, vfloat32m2_t *tb, vfloat32m2_t *ta)
{
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.f, vl);
    vfloat32m2_t half = __riscv_vfmv_v_f_f32m2(0.5f, vl);
    *tr = *tg = *tb = z;
    *ta = one;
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

    /* Face masks match sample_cube_tex major-axis ties. (No vbool arrays — GCC
     * RVV types are not array-able.) */
    vbool16_t m0 = __riscv_vmand_mm_b16(x_dom, __riscv_vmfge_vf_f32m2_b16(dx, 0.f, vl), vl);
    vbool16_t m1 = __riscv_vmand_mm_b16(x_dom, __riscv_vmflt_vf_f32m2_b16(dx, 0.f, vl), vl);
    vbool16_t m2 = __riscv_vmand_mm_b16(y_dom, __riscv_vmfge_vf_f32m2_b16(dy, 0.f, vl), vl);
    vbool16_t m3 = __riscv_vmand_mm_b16(y_dom, __riscv_vmflt_vf_f32m2_b16(dy, 0.f, vl), vl);
    vbool16_t m4 = __riscv_vmand_mm_b16(z_dom, __riscv_vmfge_vf_f32m2_b16(dz, 0.f, vl), vl);
    vbool16_t m5 = __riscv_vmand_mm_b16(z_dom, __riscv_vmflt_vf_f32m2_b16(dz, 0.f, vl), vl);

#define SGL_CUBE_FACE(MASK, FACE, MA, SC, TC) do { \
        if (__riscv_vcpop_m_b16((MASK), vl) == 0) break; \
        vfloat32m2_t _ma = (MA); \
        _ma = __riscv_vmerge_vvm_f32m2(_ma, one, __riscv_vmfeq_vf_f32m2_b16(_ma, 0.f, vl), vl); \
        vfloat32m2_t _u = __riscv_vfmacc_vf_f32m2(half, 0.5f, __riscv_vfdiv_vv_f32m2((SC), _ma, vl), vl); \
        vfloat32m2_t _v = __riscv_vfmacc_vf_f32m2(half, 0.5f, __riscv_vfdiv_vv_f32m2((TC), _ma, vl), vl); \
        const sgl_tex *_src = (cube->is_cube && cube->cube_faces[(FACE)]) \
            ? cube->cube_faces[(FACE)] : cube; \
        vfloat32m2_t _fr = z, _fg = z, _fb = z, _fa = one; \
        if (_src && _src->texels) \
            sgl_rvv_sample2d_m2(_src, _u, _v, vl, inv255, _src->min_filter, _src->wrap, \
                                (const sgl_uv_deriv *)0, &_fr, &_fg, &_fb, &_fa); \
        *tr = __riscv_vmerge_vvm_f32m2(*tr, _fr, (MASK), vl); \
        *tg = __riscv_vmerge_vvm_f32m2(*tg, _fg, (MASK), vl); \
        *tb = __riscv_vmerge_vvm_f32m2(*tb, _fb, (MASK), vl); \
        *ta = __riscv_vmerge_vvm_f32m2(*ta, _fa, (MASK), vl); \
    } while (0)

    SGL_CUBE_FACE(m0, 0, ax, __riscv_vfneg_v_f32m2(dz, vl), __riscv_vfneg_v_f32m2(dy, vl));
    SGL_CUBE_FACE(m1, 1, ax, dz,                            __riscv_vfneg_v_f32m2(dy, vl));
    SGL_CUBE_FACE(m2, 2, ay, dx,                            dz);
    SGL_CUBE_FACE(m3, 3, ay, dx,                            __riscv_vfneg_v_f32m2(dz, vl));
    SGL_CUBE_FACE(m4, 4, az, dx,                            __riscv_vfneg_v_f32m2(dy, vl));
    SGL_CUBE_FACE(m5, 5, az, __riscv_vfneg_v_f32m2(dx, vl), __riscv_vfneg_v_f32m2(dy, vl));
#undef SGL_CUBE_FACE
}
