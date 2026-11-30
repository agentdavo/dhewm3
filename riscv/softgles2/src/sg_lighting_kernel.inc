/* Shared arithmetic for ordinary and source-group-preserving lighting. */
static SGL_RVV_NO_SLP int SGL_LIGHTING_FN(glsl_program *p, const float *varys, int vl,
                                            const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                            const float *ustore, float *out)
{
#ifdef SGL_LIGHTING_COMPACT
    if (!iak_has_all_samplers(p)) return 0;

#ifdef SGL_LIGHTING_VLMAX
    (void)vl;
    const size_t VL = SGL_RVV_VLMAX_CONST;
#else
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#endif
    /* Hot interaction path: stage sampler I/O through reused stack buffers and
     * load uniform floats/texture pointers lazily right where consumed so zero
     * vector registers and minimal scalar registers stay live across calls. */
#ifdef SGL_LIGHTING_RGB_ONLY
#define SGL_IAK_NCH 3
#define SGL_IAK_FETCH_BUF iak_fetch_vary_rgb_buf
#else
#define SGL_IAK_NCH 4
#define SGL_IAK_FETCH_BUF iak_fetch_vary_rgba_buf
#endif
    int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    const int has_spec = (o1 < 0) ||
        (ustore[o1] != 0.f || ustore[o1 + 1] != 0.f || ustore[o1 + 2] != 0.f
#ifndef SGL_LIGHTING_RGB_ONLY
         || ustore[o1 + 3] != 0.f
#endif
        );
    const int gw_pos = (o21 < 0) || (ustore[o21 + 3] > 0.f);
    float ndl_buf[SGL_SIMT_LANES], ndh_buf[SGL_SIMT_LANES];
    float light_buf[SGL_IAK_NCH * SGL_SIMT_LANES];
    float buf0[SGL_IAK_NCH * SGL_SIMT_LANES], buf1[SGL_IAK_NCH * SGL_SIMT_LANES];
    float spec5_buf[SGL_IAK_NCH * SGL_SIMT_LANES];

    /* Phase 1 (Item 7C): coarse light attenuation — falloff (s2, tiny 1D/64x1)
     * and projection (s3, light cookie) BEFORE bump/cube/diffuse/specular.
     * All-zero attenuation returns 2 immediately; sparse active lanes (<=VL/2)
     * compact BEFORE bump/cube/N.L/N.H/diffuse/specular. 100% bit-exact vs VM. */
    {
        const float *u2p = iak_proj_uv_ptr(varys, 15, 12, 13, buf0, VL);
        SGL_IAK_FETCH_BUF(samplers[iak_sunit(p, KB_Sampler2D_2)], u2p, buf1, VL, -1, -1);

        uint8_t att_mask_bytes[(SGL_SIMT_LANES + 7) / 8];
        size_t n_a2 = VL;
        if (gw_pos) {
            vuint32m2_t a2_or = __riscv_vor_vv_u32m2(
                __riscv_vor_vv_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)buf1, VL),
                                     __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf1 + SGL_SIMT_LANES), VL), VL),
                __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf1 + 2 * SGL_SIMT_LANES), VL), VL);
#ifndef SGL_LIGHTING_RGB_ONLY
            a2_or = __riscv_vor_vv_u32m2(a2_or,
                __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf1 + 3 * SGL_SIMT_LANES), VL), VL);
#endif
            vbool16_t a2_nz = __riscv_vmsne_vx_u32m2_b16(__riscv_vsll_vx_u32m2(a2_or, 1, VL), 0u, VL);
            n_a2 = __riscv_vcpop_m_b16(a2_nz, VL);
            if (__builtin_expect(n_a2 == 0, 0)) {
                ++sgl_dbg_iak_att_skips;
                return iak_zero_out_m2(out, SGL_IAK_NCH, VL);
            }
            if (__builtin_expect(n_a2 < VL, 0))
                iak_store_mask_clean(att_mask_bytes, a2_nz, VL);
            if (__builtin_expect(n_a2 <= (VL >> 1), 0)) {
                int uc_c = iak_sunit(p, KB_SamplerCube_0);
                const sgl_tex *sc_c = (uc_c < GLSL_MAX_SAMPLERS) ? samplers[uc_c] : 0;
                if (iak_att_compact_safe(sc_c,
                                         samplers[iak_sunit(p, KB_Sampler2D_1)],
                                         samplers[iak_sunit(p, KB_Sampler2D_3)],
                                         samplers[iak_sunit(p, KB_Sampler2D_4)],
                                         samplers[iak_sunit(p, KB_Sampler2D_5)],
                                         samplers[iak_sunit(p, KB_Sampler2D_6)], has_spec)) {
                    uint32_t packed = (uint32_t)VL | ((uint32_t)n_a2 << 8)
                        | ((uint32_t)(has_spec != 0) << 16)
#ifdef SGL_LIGHTING_RGB_ONLY
                        | (1u << 17)
#endif
                        ;
                    return iak_finish_compact_att(p, varys, samplers, ustore, out,
                                                  buf1, (const float *)0, att_mask_bytes, packed);
                }
            }
        }

        const float *u3p = iak_proj_uv_ptr(varys, 19, 16, 17, light_buf, VL);
        SGL_IAK_FETCH_BUF(samplers[iak_sunit(p, KB_Sampler2D_3)], u3p, buf0, VL, -1, -1);

        if (gw_pos) {
            vuint32m2_t a3_or = __riscv_vor_vv_u32m2(
                __riscv_vor_vv_u32m2(__riscv_vle32_v_u32m2((const uint32_t *)(const void *)buf0, VL),
                                     __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf0 + SGL_SIMT_LANES), VL), VL),
                __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf0 + 2 * SGL_SIMT_LANES), VL), VL);
#ifndef SGL_LIGHTING_RGB_ONLY
            a3_or = __riscv_vor_vv_u32m2(a3_or,
                __riscv_vle32_v_u32m2((const uint32_t *)(const void *)(buf0 + 3 * SGL_SIMT_LANES), VL), VL);
#endif
            vbool16_t att_mask = __riscv_vmsne_vx_u32m2_b16(__riscv_vsll_vx_u32m2(a3_or, 1, VL), 0u, VL);
            if (__builtin_expect(n_a2 < VL, 0))
                att_mask = __riscv_vmand_mm_b16(__riscv_vlm_v_b16(att_mask_bytes, VL), att_mask, VL);
            size_t n_att = __riscv_vcpop_m_b16(att_mask, VL);
            if (__builtin_expect(n_att == 0, 0)) {
                ++sgl_dbg_iak_att_skips;
                return iak_zero_out_m2(out, SGL_IAK_NCH, VL);
            }
            if (__builtin_expect(n_att <= (VL >> 1), 0)) {
                iak_store_mask_clean(att_mask_bytes, att_mask, VL);
                int uc_c = iak_sunit(p, KB_SamplerCube_0);
                const sgl_tex *sc_c = (uc_c < GLSL_MAX_SAMPLERS) ? samplers[uc_c] : 0;
                if (iak_att_compact_safe(sc_c,
                                         samplers[iak_sunit(p, KB_Sampler2D_1)],
                                         (const sgl_tex *)0,
                                         samplers[iak_sunit(p, KB_Sampler2D_4)],
                                         samplers[iak_sunit(p, KB_Sampler2D_5)],
                                         samplers[iak_sunit(p, KB_Sampler2D_6)], has_spec)) {
                    uint32_t packed = (uint32_t)VL | ((uint32_t)n_att << 8)
                        | ((uint32_t)(has_spec != 0) << 16)
#ifdef SGL_LIGHTING_RGB_ONLY
                        | (1u << 17)
#endif
                        | (1u << 18);
                    return iak_finish_compact_att(p, varys, samplers, ustore, out,
                                                  buf1, buf0, att_mask_bytes, packed);
                }
            }
        }
    }

    /* Phase 2: bump normal (s1 -> light_buf) + normalization cube (-> spec5_buf)
     * -> N.L, light = (N.L * proj) * falloff, optional N.H, and post-N.L skip. */
    {
        iak_fetch_vary_gba_buf(samplers[iak_sunit(p, KB_Sampler2D_1)], varys + 8 * SIMT_MAXLANE, light_buf, VL, 8, 9);
        int uc = iak_sunit(p, KB_SamplerCube_0);
        const sgl_tex *sc = (uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
        vfloat32m2_t lx, ly, lz;
        if (__builtin_expect(sgl_norm_cube_analytic && sc && sc->is_norm_cube, 1)) {
            vfloat32m2_t t0x = GIK_V(4), t0y = GIK_V(5), t0z = GIK_V(6);
            vfloat32m2_t s0 = __riscv_vfmul_vv_f32m2(t0x, t0x, VL);
            s0 = __riscv_vfadd_vv_f32m2(s0, __riscv_vfmul_vv_f32m2(t0y, t0y, VL), VL);
            s0 = __riscv_vfadd_vv_f32m2(s0, __riscv_vfmul_vv_f32m2(t0z, t0z, VL), VL);
            vfloat32m2_t inv0 = __riscv_vmerge_vvm_f32m2(
                __riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(s0, VL),
                __riscv_vmfgt_vf_f32m2_b16(s0, 0.f, VL), VL);
            lx = __riscv_vfmul_vv_f32m2(t0x, inv0, VL);
            ly = __riscv_vfmul_vv_f32m2(t0y, inv0, VL);
            lz = __riscv_vfmul_vv_f32m2(t0z, inv0, VL);
        } else {
            iak_cube_rgb_rows_m2(sc, varys + 4 * SIMT_MAXLANE, spec5_buf, VL);
            lx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(spec5_buf, VL), 2.f, VL), -1.f, VL);
            ly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(spec5_buf + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            lz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(spec5_buf + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        }
        vfloat32m2_t nx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t ny = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(light_buf, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t nz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(light_buf + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t ndl = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, nx, VL), ly, ny, VL), lz, nz, VL);
#ifdef SGL_LIGHTING_RGB_ONLY
        if (gw_pos && (o21 < 0 || (ustore[o21] >= 0.f && ustore[o21 + 1] >= 0.f && ustore[o21 + 2] >= 0.f)) &&
            !sgl_rvv_any_b16(__riscv_vmfgt_vf_f32m2_b16(ndl, 0.f, VL), VL)) {
            int o0c = iak_uoff(p, KB_Fragment_ProgramEnv_0);
            if ((o0c < 0 || (ustore[o0c] >= 0.f && ustore[o0c + 1] >= 0.f && ustore[o0c + 2] >= 0.f)) &&
                (o1 < 0 || (ustore[o1] >= 0.f && ustore[o1 + 1] >= 0.f && ustore[o1 + 2] >= 0.f))) {
                vfloat32m2_t fmin = __riscv_vfmin_vv_f32m2(
                    __riscv_vfmin_vv_f32m2(GIK_V(0), GIK_V(1), VL), GIK_V(2), VL);
                if (!sgl_rvv_any_b16(__riscv_vmflt_vf_f32m2_b16(fmin, 0.f, VL), VL)) {
                    vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL);
                    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], z0, VL);
                    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], z0, VL);
                    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], z0, VL);
                    return 2;
                }
            }
        }
#endif
        __riscv_vse32_v_f32m2(ndl_buf, ndl, VL);
        if (has_spec) {
            vfloat32m2_t t6x = GIK_V(28), t6y = GIK_V(29), t6z = GIK_V(30);
            vfloat32m2_t sd = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, t6x, VL), t6y, t6y, VL), t6z, t6z, VL);
            vfloat32m2_t rinv = __riscv_vmerge_vvm_f32m2(
                __riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(sd, VL),
                __riscv_vmfgt_vf_f32m2_b16(sd, 0.f, VL), VL);
            vfloat32m2_t ndh = __riscv_vfmacc_vv_f32m2(
                __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(rinv, t6x, VL), nx, VL),
                                        __riscv_vfmul_vv_f32m2(rinv, t6y, VL), ny, VL),
                __riscv_vfmul_vv_f32m2(rinv, t6z, VL), nz, VL);
            __riscv_vse32_v_f32m2(ndh_buf, ndh, VL);
        }

        ndl = __riscv_vle32_v_f32m2(ndl_buf, VL);
        vfloat32m2_t lr = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(ndl, __riscv_vle32_v_f32m2(buf0, VL), VL), __riscv_vle32_v_f32m2(buf1, VL), VL);
        vfloat32m2_t lg = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(ndl, __riscv_vle32_v_f32m2(buf0 + SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + SGL_SIMT_LANES, VL), VL);
        vfloat32m2_t lb = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(ndl, __riscv_vle32_v_f32m2(buf0 + 2 * SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + 2 * SGL_SIMT_LANES, VL), VL);
#ifndef SGL_LIGHTING_RGB_ONLY
        vfloat32m2_t la = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(ndl, __riscv_vle32_v_f32m2(buf0 + 3 * SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + 3 * SGL_SIMT_LANES, VL), VL);
#endif
        if (gw_pos) {
            vbool16_t lit_mask;
#ifdef SGL_LIGHTING_RGB_ONLY
            int o0c = iak_uoff(p, KB_Fragment_ProgramEnv_0);
            if ((o21 < 0 || (ustore[o21] >= 0.f && ustore[o21 + 1] >= 0.f && ustore[o21 + 2] >= 0.f)) &&
                (o0c < 0 || (ustore[o0c] >= 0.f && ustore[o0c + 1] >= 0.f && ustore[o0c + 2] >= 0.f)) &&
                (o1 < 0 || (ustore[o1] >= 0.f && ustore[o1 + 1] >= 0.f && ustore[o1 + 2] >= 0.f))) {
                vfloat32m2_t fmin = __riscv_vfmin_vv_f32m2(
                    __riscv_vfmin_vv_f32m2(GIK_V(0), GIK_V(1), VL), GIK_V(2), VL);
                vbool16_t pos_l = __riscv_vmor_mm_b16(
                    __riscv_vmor_mm_b16(__riscv_vmfgt_vf_f32m2_b16(lr, 0.f, VL),
                                        __riscv_vmfgt_vf_f32m2_b16(lg, 0.f, VL), VL),
                    __riscv_vmfgt_vf_f32m2_b16(lb, 0.f, VL), VL);
                vbool16_t neg_fc = __riscv_vmflt_vf_f32m2_b16(fmin, 0.f, VL);
                if (!sgl_rvv_any_b16(neg_fc, VL)) {
                    lit_mask = pos_l;
                } else {
                    vbool16_t nz_l = __riscv_vmor_mm_b16(
                        __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lr, 0.f, VL),
                                            __riscv_vmfne_vf_f32m2_b16(lg, 0.f, VL), VL),
                        __riscv_vmfne_vf_f32m2_b16(lb, 0.f, VL), VL);
                    lit_mask = __riscv_vmor_mm_b16(pos_l, __riscv_vmand_mm_b16(neg_fc, nz_l, VL), VL);
                }
            } else {
                lit_mask = __riscv_vmor_mm_b16(
                    __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lr, 0.f, VL),
                                        __riscv_vmfne_vf_f32m2_b16(lg, 0.f, VL), VL),
                    __riscv_vmfne_vf_f32m2_b16(lb, 0.f, VL), VL);
            }
#else
            lit_mask = __riscv_vmor_mm_b16(
                __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lr, 0.f, VL),
                                    __riscv_vmfne_vf_f32m2_b16(lg, 0.f, VL), VL),
                __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lb, 0.f, VL),
                                    __riscv_vmfne_vf_f32m2_b16(la, 0.f, VL), VL), VL);
#endif
            size_t nlit = __riscv_vcpop_m_b16(lit_mask, VL);
            if (nlit == 0)
                return iak_zero_out_m2(out, SGL_IAK_NCH, VL);
            __riscv_vse32_v_f32m2(light_buf, lr, VL);
            __riscv_vse32_v_f32m2(light_buf + SGL_SIMT_LANES, lg, VL);
            __riscv_vse32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, lb, VL);
#ifndef SGL_LIGHTING_RGB_ONLY
            __riscv_vse32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, la, VL);
#endif
            if (__builtin_expect(nlit <= (VL >> 1), 0)) {
                uint8_t mask_bytes[(SGL_SIMT_LANES + 7) / 8];
                iak_store_mask_clean(mask_bytes, lit_mask, VL);
                const sgl_tex *s4 = samplers[iak_sunit(p, KB_Sampler2D_4)];
                const sgl_tex *s5 = samplers[iak_sunit(p, KB_Sampler2D_5)];
                const sgl_tex *s6 = samplers[iak_sunit(p, KB_Sampler2D_6)];
                if (iak_compact_safe(s4, s5, s6, has_spec)) {
                    uint32_t packed = (uint32_t)VL | ((uint32_t)nlit << 8)
                        | ((uint32_t)(has_spec != 0) << 16)
#ifdef SGL_LIGHTING_RGB_ONLY
                        | (1u << 17)
#endif
                        ;
                    return iak_finish_compact(p, varys, samplers, ustore, out,
                                              light_buf, ndh_buf, mask_bytes, packed);
                }
            }
        } else {
            __riscv_vse32_v_f32m2(light_buf, lr, VL);
            __riscv_vse32_v_f32m2(light_buf + SGL_SIMT_LANES, lg, VL);
            __riscv_vse32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, lb, VL);
#ifndef SGL_LIGHTING_RGB_ONLY
            __riscv_vse32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, la, VL);
#endif
        }
    }

    /* Phase 3: diffuse (s4) + optional specular (s6, s5) + final shade & gamma. */
    SGL_IAK_FETCH_BUF(samplers[iak_sunit(p, KB_Sampler2D_4)], varys + 20 * SIMT_MAXLANE, buf0, VL, 20, 21);
    int do_spec = 0;
    if (has_spec) {
        const sgl_tex *s6 = samplers[iak_sunit(p, KB_Sampler2D_6)];
        vfloat32m2_t ndh = __riscv_vle32_v_f32m2(ndh_buf, VL);
#ifdef SGL_LIGHTING_RGB_ONLY
        const uint8_t need_z = 1u;
#else
        const uint8_t need_z = (o1 >= 0 && ustore[o1 + 3] == 0.f) ? 1u : 2u;
#endif
        if (s6 && (s6->left_edge_zero_rgb & need_z) == need_z && s6->nmip <= 1 &&
            sgl_wrap_axis(s6->wrap, 0) == SGL_WRAP_CLAMP &&
            !sgl_rvv_any_b16(__riscv_vmfgt_vf_f32m2_b16(ndh, 0.f, VL), VL)) {
            ++sgl_dbg_iak_spec_skips;
        } else {
            do_spec = 1;
            if (s6 && s6->h == 1 && !s6->is_depth && !sgl_sampler_mixed_filter(s6) &&
                !SGL_WRAP_HAS_MIRROR(s6->wrap) && s6->nmip <= 1 && s6->max_aniso <= 1.f &&
                !sgl_rvv_mag_downgrade_enabled && !sgl_sampler_asm_enabled) {
                SGL_IAK_FETCH_BUF(s6, ndh_buf, buf1, VL, -1, -1);
            } else {
                __riscv_vse32_v_f32m2(spec5_buf, ndh, VL);
                __riscv_vse32_v_f32m2(spec5_buf + SGL_SIMT_LANES, ndh, VL);
                SGL_IAK_FETCH_BUF(s6, spec5_buf, buf1, VL, -1, -1);
            }
            SGL_IAK_FETCH_BUF(samplers[iak_sunit(p, KB_Sampler2D_5)], varys + 24 * SIMT_MAXLANE, spec5_buf, VL, 24, 25);
        }
    }

    int want_u8_mode = sgl_simt_want_u8_rgb;
    float gw = o21 >= 0 ? ustore[o21 + 3] : 1.f;
    const sgl_gamma_lut_cache *gamma_cache = 0;
    if (gw != 1.f && sgl_gamma_lut && gw > 0.f && gw != 0.5f)
        gamma_cache = sgl_gamma_lut_get(gw, gw < 0.8f);

    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    float d0 = o0 >= 0 ? ustore[o0] : 1.f, d1 = o0 >= 0 ? ustore[o0 + 1] : 1.f;
    float d2 = o0 >= 0 ? ustore[o0 + 2] : 1.f;
    float g0 = o21 >= 0 ? ustore[o21] : 1.f, g1 = o21 >= 0 ? ustore[o21 + 1] : 1.f;
    float g2 = o21 >= 0 ? ustore[o21 + 2] : 1.f;

    vfloat32m2_t cr2 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0, VL), d0, VL);
    vfloat32m2_t cg2 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0 + SGL_SIMT_LANES, VL), d1, VL);
    vfloat32m2_t cb2 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0 + 2 * SGL_SIMT_LANES, VL), d2, VL);
#ifndef SGL_LIGHTING_RGB_ONLY
    float d3 = o0 >= 0 ? ustore[o0 + 3] : 1.f;
    vfloat32m2_t ca2 = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0 + 3 * SGL_SIMT_LANES, VL), d3, VL);
#endif
    if (do_spec) {
        float p0 = o1 >= 0 ? ustore[o1] : 1.f, p1 = o1 >= 0 ? ustore[o1 + 1] : 1.f;
        float p2c = o1 >= 0 ? ustore[o1 + 2] : 1.f;
        vfloat32m2_t er = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1, VL), p0 + p0, VL);
        vfloat32m2_t eg = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1 + SGL_SIMT_LANES, VL), p1 + p1, VL);
        vfloat32m2_t eb = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1 + 2 * SGL_SIMT_LANES, VL), p2c + p2c, VL);
        cr2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(er, __riscv_vle32_v_f32m2(spec5_buf, VL), VL), cr2, VL);
        cg2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(eg, __riscv_vle32_v_f32m2(spec5_buf + SGL_SIMT_LANES, VL), VL), cg2, VL);
        cb2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(eb, __riscv_vle32_v_f32m2(spec5_buf + 2 * SGL_SIMT_LANES, VL), VL), cb2, VL);
#ifndef SGL_LIGHTING_RGB_ONLY
        float p3c = o1 >= 0 ? ustore[o1 + 3] : 1.f;
        vfloat32m2_t ea = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1 + 3 * SGL_SIMT_LANES, VL), p3c + p3c, VL);
        ca2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(ea, __riscv_vle32_v_f32m2(spec5_buf + 3 * SGL_SIMT_LANES, VL), VL), ca2, VL);
#endif
    }
    cr2 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf, VL), cr2, VL);
    cg2 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + SGL_SIMT_LANES, VL), cg2, VL);
    cb2 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, VL), cb2, VL);
#ifndef SGL_LIGHTING_RGB_ONLY
    ca2 = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, VL), ca2, VL);
    vfloat32m2_t ta = __riscv_vfmul_vv_f32m2(ca2, GIK_V(3), VL);
#else
    vfloat32m2_t ta = __riscv_vfmv_v_f_f32m2(0.f, VL);
#endif
    vfloat32m2_t tr = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(cr2, GIK_V(0), VL), g0, VL), 0.f, VL), 1.f, VL);
    vfloat32m2_t tg = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(cg2, GIK_V(1), VL), g1, VL), 0.f, VL), 1.f, VL);
    vfloat32m2_t tb = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(cb2, GIK_V(2), VL), g2, VL), 0.f, VL), 1.f, VL);
#ifdef SGL_LIGHTING_RGB_ONLY
    return iak_emit_gamma_out_m2(out, tr, tg, tb, ta, 0, want_u8_mode, gw, gamma_cache, VL);
#else
    return iak_emit_gamma_out_m2(out, tr, tg, tb, ta, 1, want_u8_mode, gw, gamma_cache, VL);
#endif
#undef SGL_IAK_FETCH_BUF
#undef SGL_IAK_NCH

#else /* !SGL_LIGHTING_COMPACT: diagnostic / grouped / A-B reference schedules */
    int uc = iak_sunit(p, KB_SamplerCube_0);
    int u1 = iak_sunit(p, KB_Sampler2D_1), u2 = iak_sunit(p, KB_Sampler2D_2);
    int u3 = iak_sunit(p, KB_Sampler2D_3), u4 = iak_sunit(p, KB_Sampler2D_4);
    int u5 = iak_sunit(p, KB_Sampler2D_5), u6 = iak_sunit(p, KB_Sampler2D_6);
    if (uc < 0 || u1 < 0 || u2 < 0 || u3 < 0 || u4 < 0 || u5 < 0 || u6 < 0) return 0;

    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    const float inv255 = 1.f / 255.f;
    const sgl_tex *sc = (uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
    const sgl_tex *s1 = samplers[u1], *s2 = samplers[u2], *s3 = samplers[u3];
    const sgl_tex *s4 = samplers[u4], *s5 = samplers[u5], *s6 = samplers[u6];

    if (__builtin_expect(sgl_light_probe_enabled, 0))
        iak_probe_header(p, ustore, sc, s1, s2, s3, s4, s5, s6, vl);

    /* Compute integer flags up front; defer all 12 uniform float loads until
     * after the 7 sampler calls so zero uniform FPRs spill across calls. */
    int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
    const int has_spec = (o1 < 0) ||
        (ustore[o1] != 0.f || ustore[o1 + 1] != 0.f ||
         ustore[o1 + 2] != 0.f || ustore[o1 + 3] != 0.f);
#if !defined(SGL_LIGHTING_GROUPED) && !defined(SGL_LIGHTING_AB_CLONES) && !defined(SGL_LIGHTING_HOT)
    const int hot_opts = (!sgl_light_probe_enabled && !sgl_dbg_iak_light_unity &&
                          sgl_fragment_late_vectors >= 2);
#endif

#ifndef SGL_LIGHTING_LATE
    vfloat32m2_t t6x = GIK_V(28), t6y = GIK_V(29), t6z = GIK_V(30);
    vfloat32m2_t sd = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, t6x, VL), t6y, t6y, VL), t6z, t6z, VL);
    vfloat32m2_t rinv = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(sd, VL), __riscv_vmfgt_vf_f32m2_b16(sd, 0.f, VL), VL);
    vfloat32m2_t hx = __riscv_vfmul_vv_f32m2(rinv, t6x, VL), hy = __riscv_vfmul_vv_f32m2(rinv, t6y, VL), hz = __riscv_vfmul_vv_f32m2(rinv, t6z, VL);
#endif

    vfloat32m2_t lx, ly, lz;
#if defined(SGL_LIGHTING_HOT) || (!defined(SGL_LIGHTING_GROUPED) && !defined(SGL_LIGHTING_AB_CLONES))
#ifdef SGL_LIGHTING_HOT
    if (__builtin_expect(sgl_norm_cube_analytic && sc && sc->is_norm_cube, 1))
#else
    if (hot_opts && sgl_norm_cube_analytic && sc && sc->is_norm_cube)
#endif
    {
        vfloat32m2_t t0x = GIK_V(4), t0y = GIK_V(5), t0z = GIK_V(6);
        vfloat32m2_t s0 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t0x, t0x, VL), t0y, t0y, VL), t0z, t0z, VL);
        vfloat32m2_t inv0 = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(s0, VL), __riscv_vmfgt_vf_f32m2_b16(s0, 0.f, VL), VL);
        lx = __riscv_vfmul_vv_f32m2(t0x, inv0, VL); ly = __riscv_vfmul_vv_f32m2(t0y, inv0, VL); lz = __riscv_vfmul_vv_f32m2(t0z, inv0, VL);
    } else
#endif
    {
        vfloat32m2_t cr, cg, cb;
#ifdef SGL_LIGHTING_GROUPED
        vfloat32m2_t ca_cube;
        if (sgl_fragment_direct_inputs & 1)
            iak_group_cube_vary(sc, varys + 4 * SIMT_MAXLANE, VL, inv255, &cr, &cg, &cb, &ca_cube);
        else
            sgl_cube_faces_m2(sc, GIK_V(4), GIK_V(5), GIK_V(6), VL, inv255, &cr, &cg, &cb, &ca_cube);
        (void)ca_cube;
#else
        float cube_rgb[3 * SGL_SIMT_LANES];
        iak_cube_rgb_rows_m2(sc, varys + 4 * SIMT_MAXLANE, cube_rgb, VL);
        cr = __riscv_vle32_v_f32m2(cube_rgb, VL);
        cg = __riscv_vle32_v_f32m2(cube_rgb + SGL_SIMT_LANES, VL);
        cb = __riscv_vle32_v_f32m2(cube_rgb + 2 * SGL_SIMT_LANES, VL);
#endif
        lx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(cr, 2.f, VL), -1.f, VL);
        ly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(cg, 2.f, VL), -1.f, VL);
        lz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(cb, 2.f, VL), -1.f, VL);
    }
#ifdef SGL_LIGHTING_LATE
    float l_buf[3 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(l_buf, lx, VL);
    __riscv_vse32_v_f32m2(l_buf + SGL_SIMT_LANES, ly, VL);
    __riscv_vse32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, lz, VL);
    if (__builtin_expect(sgl_light_probe_enabled, 0))
        iak_probe3_buf(LP_CUBE, l_buf, vl);
#endif

    vfloat32m2_t bg, bb, ba;
#ifdef SGL_LIGHTING_GROUPED
    vfloat32m2_t br;
    iak_sample2d_vary(s1, varys + 8 * SIMT_MAXLANE, VL, inv255, 8, 9, &br, &bg, &bb, &ba);
    (void)br;
#else
    iak_sample2d_vary_gba(s1, varys + 8 * SIMT_MAXLANE, VL, inv255, 8, 9, &bg, &bb, &ba);
#endif
    vfloat32m2_t nx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(ba, 2.f, VL), -1.f, VL);
    vfloat32m2_t ny = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(bg, 2.f, VL), -1.f, VL);
    vfloat32m2_t nz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(bb, 2.f, VL), -1.f, VL);

#ifdef SGL_LIGHTING_LATE
    lx = __riscv_vle32_v_f32m2(l_buf, VL);
    ly = __riscv_vle32_v_f32m2(l_buf + SGL_SIMT_LANES, VL);
    lz = __riscv_vle32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, VL);
#endif
    vfloat32m2_t ndl = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, nx, VL), ly, ny, VL), lz, nz, VL);
#ifdef SGL_LIGHTING_LATE
    float ndl_buf[SGL_SIMT_LANES], n_buf[3 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(ndl_buf, ndl, VL);
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(l_buf, nx, VL);
        __riscv_vse32_v_f32m2(l_buf + SGL_SIMT_LANES, ny, VL);
        __riscv_vse32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, nz, VL);
        iak_probe3_buf(LP_BUMP, l_buf, vl);
        iak_probe_ndl_rows(ndl_buf, vl);
        nx = __riscv_vle32_v_f32m2(l_buf, VL);
        ny = __riscv_vle32_v_f32m2(l_buf + SGL_SIMT_LANES, VL);
        nz = __riscv_vle32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, VL);
    }
#ifdef SGL_LIGHTING_HOT
    if (has_spec) {
        vfloat32m2_t t6x = GIK_V(28), t6y = GIK_V(29), t6z = GIK_V(30);
        vfloat32m2_t sd = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, t6x, VL), t6y, t6y, VL), t6z, t6z, VL);
        vfloat32m2_t rinv = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(sd, VL), __riscv_vmfgt_vf_f32m2_b16(sd, 0.f, VL), VL);
        vfloat32m2_t hx = __riscv_vfmul_vv_f32m2(rinv, t6x, VL), hy = __riscv_vfmul_vv_f32m2(rinv, t6y, VL), hz = __riscv_vfmul_vv_f32m2(rinv, t6z, VL);
        vfloat32m2_t spec_ndh = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(hx, nx, VL), hy, ny, VL), hz, nz, VL);
        __riscv_vse32_v_f32m2(n_buf, spec_ndh, VL);
    }
#else
    if (has_spec) {
        __riscv_vse32_v_f32m2(n_buf, nx, VL);
        __riscv_vse32_v_f32m2(n_buf + SGL_SIMT_LANES, ny, VL);
        __riscv_vse32_v_f32m2(n_buf + 2 * SGL_SIMT_LANES, nz, VL);
    }
#endif
#endif

    vfloat32m2_t a3r, a3g, a3b, a3a;
#ifdef SGL_LIGHTING_GROUPED
    iak_group_project_sample(s3, varys, 16, 19, VL, inv255, &a3r, &a3g, &a3b, &a3a);
#else
    {
        float puv[2 * SGL_SIMT_LANES], prgba[4 * SGL_SIMT_LANES];
        const float *u3p = iak_proj_uv_ptr(varys, 19, 16, 17, puv, VL);
        iak_fetch_vary_rgba_buf(s3, u3p, prgba, VL, -1, -1);
#ifdef SGL_LIGHTING_LATE
        if (__builtin_expect(sgl_light_probe_enabled, 0))
            iak_probe3_buf(LP_PROJ, prgba, vl);
#endif
        a3r = __riscv_vle32_v_f32m2(prgba, VL);
        a3g = __riscv_vle32_v_f32m2(prgba + SGL_SIMT_LANES, VL);
        a3b = __riscv_vle32_v_f32m2(prgba + 2 * SGL_SIMT_LANES, VL);
        a3a = __riscv_vle32_v_f32m2(prgba + 3 * SGL_SIMT_LANES, VL);
    }
#endif
#ifdef SGL_LIGHTING_LATE
    ndl = __riscv_vle32_v_f32m2(ndl_buf, VL);
#endif
    vfloat32m2_t lr = __riscv_vfmul_vv_f32m2(ndl, a3r, VL), lg = __riscv_vfmul_vv_f32m2(ndl, a3g, VL);
    vfloat32m2_t lb = __riscv_vfmul_vv_f32m2(ndl, a3b, VL), la = __riscv_vfmul_vv_f32m2(ndl, a3a, VL);
#ifdef SGL_LIGHTING_LATE
    float light_buf[4 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(light_buf, lr, VL);
    __riscv_vse32_v_f32m2(light_buf + SGL_SIMT_LANES, lg, VL);
    __riscv_vse32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, lb, VL);
    __riscv_vse32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, la, VL);
#ifdef SGL_LIGHTING_GROUPED
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(l_buf, a3r, VL);
        __riscv_vse32_v_f32m2(l_buf + SGL_SIMT_LANES, a3g, VL);
        __riscv_vse32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, a3b, VL);
        iak_probe3_buf(LP_PROJ, l_buf, vl);
    }
#endif
#endif
    vfloat32m2_t a2r, a2g, a2b, a2a;
#ifdef SGL_LIGHTING_GROUPED
    iak_group_project_sample(s2, varys, 12, 15, VL, inv255, &a2r, &a2g, &a2b, &a2a);
#else
    {
        float puv[2 * SGL_SIMT_LANES], prgba[4 * SGL_SIMT_LANES];
        const float *u2p = iak_proj_uv_ptr(varys, 15, 12, 13, puv, VL);
        iak_fetch_vary_rgba_buf(s2, u2p, prgba, VL, -1, -1);
#ifdef SGL_LIGHTING_LATE
        if (__builtin_expect(sgl_light_probe_enabled, 0))
            iak_probe3_buf(LP_FALL, prgba, vl);
#endif
        a2r = __riscv_vle32_v_f32m2(prgba, VL);
        a2g = __riscv_vle32_v_f32m2(prgba + SGL_SIMT_LANES, VL);
        a2b = __riscv_vle32_v_f32m2(prgba + 2 * SGL_SIMT_LANES, VL);
        a2a = __riscv_vle32_v_f32m2(prgba + 3 * SGL_SIMT_LANES, VL);
    }
#endif
#ifdef SGL_LIGHTING_LATE
    lr = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf, VL), a2r, VL);
    lg = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + SGL_SIMT_LANES, VL), a2g, VL);
    lb = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, VL), a2b, VL);
    la = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, VL), a2a, VL);
#else
    lr = __riscv_vfmul_vv_f32m2(lr, a2r, VL); lg = __riscv_vfmul_vv_f32m2(lg, a2g, VL);
    lb = __riscv_vfmul_vv_f32m2(lb, a2b, VL); la = __riscv_vfmul_vv_f32m2(la, a2a, VL);
#endif
#ifdef SGL_LIGHTING_HOT
    {
        int o21c = iak_uoff(p, KB_Fragment_ProgramEnv_21);
        float gwc = o21c >= 0 ? ustore[o21c + 3] : 1.f;
        if (gwc > 0.f) {
            vbool16_t lit_mask = __riscv_vmor_mm_b16(
                __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lr, 0.f, VL), __riscv_vmfne_vf_f32m2_b16(lg, 0.f, VL), VL),
                __riscv_vmor_mm_b16(__riscv_vmfne_vf_f32m2_b16(lb, 0.f, VL), __riscv_vmfne_vf_f32m2_b16(la, 0.f, VL), VL), VL);
            if (__riscv_vcpop_m_b16(lit_mask, VL) == 0)
                return iak_zero_out_m2(out, 4, VL);
        }
    }
#endif
#ifdef SGL_LIGHTING_LATE
    __riscv_vse32_v_f32m2(light_buf, lr, VL);
    __riscv_vse32_v_f32m2(light_buf + SGL_SIMT_LANES, lg, VL);
    __riscv_vse32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, lb, VL);
    __riscv_vse32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, la, VL);
#ifdef SGL_LIGHTING_GROUPED
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(l_buf, a2r, VL);
        __riscv_vse32_v_f32m2(l_buf + SGL_SIMT_LANES, a2g, VL);
        __riscv_vse32_v_f32m2(l_buf + 2 * SGL_SIMT_LANES, a2b, VL);
        iak_probe3_buf(LP_FALL, l_buf, vl);
    }
#endif
#endif

    vfloat32m2_t dr, dg, db, da;
#ifdef SGL_LIGHTING_LATE
    float col_buf[4 * SGL_SIMT_LANES];
#ifndef SGL_LIGHTING_GROUPED
    iak_fetch_vary_rgba_buf(s4, varys + 20 * SIMT_MAXLANE, col_buf, VL, 20, 21);
    if (__builtin_expect(sgl_light_probe_enabled, 0))
        iak_probe3_buf(LP_DIFF, col_buf, vl);
    dr = __riscv_vle32_v_f32m2(col_buf, VL);
    dg = __riscv_vle32_v_f32m2(col_buf + SGL_SIMT_LANES, VL);
    db = __riscv_vle32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, VL);
    da = __riscv_vle32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, VL);
#else
    iak_sample2d_vary(s4, varys + 20 * SIMT_MAXLANE, VL, inv255, 20, 21, &dr, &dg, &db, &da);
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(col_buf, dr, VL);
        __riscv_vse32_v_f32m2(col_buf + SGL_SIMT_LANES, dg, VL);
        __riscv_vse32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, db, VL);
        __riscv_vse32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, da, VL);
        iak_probe3_buf(LP_DIFF, col_buf, vl);
        dr = __riscv_vle32_v_f32m2(col_buf, VL);
        dg = __riscv_vle32_v_f32m2(col_buf + SGL_SIMT_LANES, VL);
        db = __riscv_vle32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, VL);
        da = __riscv_vle32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, VL);
    }
#endif
#else
    iak_sample2d_vary(s4, varys + 20 * SIMT_MAXLANE, VL, inv255, 20, 21, &dr, &dg, &db, &da);
#endif
    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    float d0 = o0 >= 0 ? ustore[o0] : 1.f, d1 = o0 >= 0 ? ustore[o0 + 1] : 1.f;
    float d2 = o0 >= 0 ? ustore[o0 + 2] : 1.f, d3 = o0 >= 0 ? ustore[o0 + 3] : 1.f;
    vfloat32m2_t cr2 = __riscv_vfmul_vf_f32m2(dr, d0, VL), cg2 = __riscv_vfmul_vf_f32m2(dg, d1, VL);
    vfloat32m2_t cb2 = __riscv_vfmul_vf_f32m2(db, d2, VL), ca2 = __riscv_vfmul_vf_f32m2(da, d3, VL);
#ifdef SGL_LIGHTING_LATE
    if (has_spec) {
        float e_buf[4 * SGL_SIMT_LANES];
        __riscv_vse32_v_f32m2(col_buf, cr2, VL);
        __riscv_vse32_v_f32m2(col_buf + SGL_SIMT_LANES, cg2, VL);
        __riscv_vse32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, cb2, VL);
        __riscv_vse32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, ca2, VL);
#ifdef SGL_LIGHTING_HOT
        vfloat32m2_t ndh = __riscv_vle32_v_f32m2(n_buf, VL);
#else
        vfloat32m2_t t6x = GIK_V(28), t6y = GIK_V(29), t6z = GIK_V(30);
        vfloat32m2_t sd = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, t6x, VL), t6y, t6y, VL), t6z, t6z, VL);
        vfloat32m2_t rinv = __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(sd, VL), __riscv_vmfgt_vf_f32m2_b16(sd, 0.f, VL), VL);
        vfloat32m2_t hx = __riscv_vfmul_vv_f32m2(rinv, t6x, VL), hy = __riscv_vfmul_vv_f32m2(rinv, t6y, VL), hz = __riscv_vfmul_vv_f32m2(rinv, t6z, VL);
        vfloat32m2_t ndh = __riscv_vfmacc_vv_f32m2(
            __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(hx, __riscv_vle32_v_f32m2(n_buf, VL), VL),
                                    hy, __riscv_vle32_v_f32m2(n_buf + SGL_SIMT_LANES, VL), VL),
            hz, __riscv_vle32_v_f32m2(n_buf + 2 * SGL_SIMT_LANES, VL), VL);
#endif
        vfloat32m2_t er, eg, eb, ea;
        iak_sample2d_or_default(s6, ndh, ndh, VL, inv255, -1, -1, &er, &eg, &eb, &ea);
        float p0 = o1 >= 0 ? ustore[o1] : 1.f, p1 = o1 >= 0 ? ustore[o1 + 1] : 1.f;
        float p2c = o1 >= 0 ? ustore[o1 + 2] : 1.f, p3c = o1 >= 0 ? ustore[o1 + 3] : 1.f;
        __riscv_vse32_v_f32m2(e_buf, __riscv_vfmul_vf_f32m2(er, p0, VL), VL);
        __riscv_vse32_v_f32m2(e_buf + SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(eg, p1, VL), VL);
        __riscv_vse32_v_f32m2(e_buf + 2 * SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(eb, p2c, VL), VL);
        __riscv_vse32_v_f32m2(e_buf + 3 * SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(ea, p3c, VL), VL);
        vfloat32m2_t mr, mg, mb, ma;
        iak_sample2d_vary(s5, varys + 24 * SIMT_MAXLANE, VL, inv255, 24, 25, &mr, &mg, &mb, &ma);
        mr = __riscv_vfadd_vv_f32m2(mr, mr, VL); mg = __riscv_vfadd_vv_f32m2(mg, mg, VL);
        mb = __riscv_vfadd_vv_f32m2(mb, mb, VL); ma = __riscv_vfadd_vv_f32m2(ma, ma, VL);
        cr2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(e_buf, VL), mr, VL), __riscv_vle32_v_f32m2(col_buf, VL), VL);
        cg2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(e_buf + SGL_SIMT_LANES, VL), mg, VL), __riscv_vle32_v_f32m2(col_buf + SGL_SIMT_LANES, VL), VL);
        cb2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(e_buf + 2 * SGL_SIMT_LANES, VL), mb, VL), __riscv_vle32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, VL), VL);
        ca2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(e_buf + 3 * SGL_SIMT_LANES, VL), ma, VL), __riscv_vle32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, VL), VL);
    }
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(col_buf, cr2, VL);
        __riscv_vse32_v_f32m2(col_buf + SGL_SIMT_LANES, cg2, VL);
        __riscv_vse32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, cb2, VL);
        __riscv_vse32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, ca2, VL);
        iak_probe3_buf(LP_COLOR, col_buf, vl);
        iak_probe3_buf(LP_LIGHT, light_buf, vl);
        iak_probe3_rows(LP_FRONT, &varys[0 * SIMT_MAXLANE], &varys[1 * SIMT_MAXLANE], &varys[2 * SIMT_MAXLANE], vl);
        cr2 = __riscv_vle32_v_f32m2(col_buf, VL);
        cg2 = __riscv_vle32_v_f32m2(col_buf + SGL_SIMT_LANES, VL);
        cb2 = __riscv_vle32_v_f32m2(col_buf + 2 * SGL_SIMT_LANES, VL);
        ca2 = __riscv_vle32_v_f32m2(col_buf + 3 * SGL_SIMT_LANES, VL);
    }
    lr = __riscv_vle32_v_f32m2(light_buf, VL);
    lg = __riscv_vle32_v_f32m2(light_buf + SGL_SIMT_LANES, VL);
    lb = __riscv_vle32_v_f32m2(light_buf + 2 * SGL_SIMT_LANES, VL);
    la = __riscv_vle32_v_f32m2(light_buf + 3 * SGL_SIMT_LANES, VL);
#else
    if (has_spec) {
        vfloat32m2_t ndh = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(hx, nx, VL), hy, ny, VL), hz, nz, VL);
        vfloat32m2_t er, eg, eb, ea;
        iak_sample2d_or_default(s6, ndh, ndh, VL, inv255, -1, -1, &er, &eg, &eb, &ea);
        float p0 = o1 >= 0 ? ustore[o1] : 1.f, p1 = o1 >= 0 ? ustore[o1 + 1] : 1.f;
        float p2c = o1 >= 0 ? ustore[o1 + 2] : 1.f, p3c = o1 >= 0 ? ustore[o1 + 3] : 1.f;
        er = __riscv_vfmul_vf_f32m2(er, p0, VL); eg = __riscv_vfmul_vf_f32m2(eg, p1, VL);
        eb = __riscv_vfmul_vf_f32m2(eb, p2c, VL); ea = __riscv_vfmul_vf_f32m2(ea, p3c, VL);
        vfloat32m2_t mr, mg, mb, ma;
        iak_sample2d_vary(s5, varys + 24 * SIMT_MAXLANE, VL, inv255, 24, 25, &mr, &mg, &mb, &ma);
        mr = __riscv_vfadd_vv_f32m2(mr, mr, VL); mg = __riscv_vfadd_vv_f32m2(mg, mg, VL);
        mb = __riscv_vfadd_vv_f32m2(mb, mb, VL); ma = __riscv_vfadd_vv_f32m2(ma, ma, VL);
        cr2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(er, mr, VL), cr2, VL);
        cg2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(eg, mg, VL), cg2, VL);
        cb2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(eb, mb, VL), cb2, VL);
        ca2 = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(ea, ma, VL), ca2, VL);
    }
    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        float _px[SGL_SIMT_LANES], _py[SGL_SIMT_LANES], _pz[SGL_SIMT_LANES];
#define LP3(slot, a, b, c) do { \
        __riscv_vse32_v_f32m2(_px, (a), VL); __riscv_vse32_v_f32m2(_py, (b), VL); \
        __riscv_vse32_v_f32m2(_pz, (c), VL); \
        iak_probe3_rows((slot), _px, _py, _pz, vl); \
    } while (0)
        LP3(LP_CUBE, lx, ly, lz); LP3(LP_BUMP, nx, ny, nz);
        __riscv_vse32_v_f32m2(_px, ndl, VL);
        iak_probe_ndl_rows(_px, vl);
        LP3(LP_PROJ, a3r, a3g, a3b); LP3(LP_FALL, a2r, a2g, a2b);
        LP3(LP_DIFF, dr, dg, db);
        LP3(LP_COLOR, cr2, cg2, cb2); LP3(LP_LIGHT, lr, lg, lb);
        LP3(LP_FRONT, GIK_V(0), GIK_V(1), GIK_V(2));
#undef LP3
    }
#endif

    if (sgl_dbg_iak_light_unity) { lr = lg = lb = la = __riscv_vfmv_v_f_f32m2(1.f, VL); }
    cr2 = __riscv_vfmul_vv_f32m2(lr, cr2, VL); cg2 = __riscv_vfmul_vv_f32m2(lg, cg2, VL);
    cb2 = __riscv_vfmul_vv_f32m2(lb, cb2, VL); ca2 = __riscv_vfmul_vv_f32m2(la, ca2, VL);
    vfloat32m2_t tr = __riscv_vfmul_vv_f32m2(cr2, GIK_V(0), VL), tg = __riscv_vfmul_vv_f32m2(cg2, GIK_V(1), VL);
    vfloat32m2_t tb = __riscv_vfmul_vv_f32m2(cb2, GIK_V(2), VL), ta = __riscv_vfmul_vv_f32m2(ca2, GIK_V(3), VL);

    if (__builtin_expect(sgl_light_probe_enabled, 0)) {
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
        __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ta, VL);
        iak_probe3_buf(LP_PREOUT, out, vl);
        tr = __riscv_vle32_v_f32m2(&out[0 * SIMT_MAXLANE], VL);
        tg = __riscv_vle32_v_f32m2(&out[1 * SIMT_MAXLANE], VL);
        tb = __riscv_vle32_v_f32m2(&out[2 * SIMT_MAXLANE], VL);
        ta = __riscv_vle32_v_f32m2(&out[3 * SIMT_MAXLANE], VL);
    }

    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    float g0 = o21 >= 0 ? ustore[o21] : 1.f, g1 = o21 >= 0 ? ustore[o21 + 1] : 1.f;
    float g2 = o21 >= 0 ? ustore[o21 + 2] : 1.f, gw = o21 >= 0 ? ustore[o21 + 3] : 1.f;
    tr = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(tr, g0, VL), 0.f, VL), 1.f, VL);
    tg = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(tg, g1, VL), 0.f, VL), 1.f, VL);
    tb = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(tb, g2, VL), 0.f, VL), 1.f, VL);
#if !defined(SGL_LIGHTING_GROUPED) && !defined(SGL_LIGHTING_AB_CLONES) && !defined(SGL_LIGHTING_HOT)
    if (hot_opts) {
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
        __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ta, VL);
        int want_u8_mode = sgl_simt_want_u8_rgb;
        const sgl_gamma_lut_cache *gamma_cache = 0;
        if (gw != 1.f && sgl_gamma_lut && gw > 0.f && gw != 0.5f)
            gamma_cache = sgl_gamma_lut_get(gw, gw < 0.8f);
        tr = __riscv_vle32_v_f32m2(&out[0 * SIMT_MAXLANE], VL);
        tg = __riscv_vle32_v_f32m2(&out[1 * SIMT_MAXLANE], VL);
        tb = __riscv_vle32_v_f32m2(&out[2 * SIMT_MAXLANE], VL);
        ta = __riscv_vle32_v_f32m2(&out[3 * SIMT_MAXLANE], VL);
        return iak_emit_gamma_out_m2(out, tr, tg, tb, ta, 1, want_u8_mode, gw, gamma_cache, VL);
    }
#endif
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ta, VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
    if (gw != 1.f) {
#ifdef SGL_LIGHTING_HOT
        if (sgl_gamma_lut && gw > 0.f) {
            if (gw == 0.5f) {
                tr = __riscv_vfsqrt_v_f32m2(tr, VL);
                tg = __riscv_vfsqrt_v_f32m2(tg, VL);
                tb = __riscv_vfsqrt_v_f32m2(tb, VL);
            } else {
                const float *lut = sgl_gamma_lut_get(gw, gw < 0.8f)->lut;
                if (gw < 0.8f) {
                    tr = __riscv_vfsqrt_v_f32m2(__riscv_vle32_v_f32m2(&out[0 * SIMT_MAXLANE], VL), VL);
                    tg = __riscv_vfsqrt_v_f32m2(__riscv_vle32_v_f32m2(&out[1 * SIMT_MAXLANE], VL), VL);
                    tb = __riscv_vfsqrt_v_f32m2(__riscv_vle32_v_f32m2(&out[2 * SIMT_MAXLANE], VL), VL);
                } else {
                    tr = __riscv_vle32_v_f32m2(&out[0 * SIMT_MAXLANE], VL);
                    tg = __riscv_vle32_v_f32m2(&out[1 * SIMT_MAXLANE], VL);
                    tb = __riscv_vle32_v_f32m2(&out[2 * SIMT_MAXLANE], VL);
                }
                tr = sgl_gamma_lut_lookup_m2(lut, tr, VL);
                tg = sgl_gamma_lut_lookup_m2(lut, tg, VL);
                tb = sgl_gamma_lut_lookup_m2(lut, tb, VL);
            }
            __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
            __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
            __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
        } else
#endif
        {
            iak_gamma_pow_rows_m2(out, gw, VL);
        }
    }
    return 1;
#endif /* SGL_LIGHTING_COMPACT */
}
