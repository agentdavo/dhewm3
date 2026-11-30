/* Host unit test for the generic near-plane clipper (sgl_clip_near_tri).
 *
 * Pure clip-space math, no GL/RVV/QEMU — the fast correctness gate for C3.
 * Verifies vertex counts, that intersections land exactly on the near plane
 * (z + w == 0), and that varyings interpolate linearly at the cuts. */
#include <stdio.h>
#include <math.h>
#include "sg_core.h"

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("  FAIL: %s\n", msg); fails++; } } while (0)
#define NEARF(a, b) (fabsf((a) - (b)) < 1e-4f)

/* Two varyings per vertex: [0] = a per-vertex ramp (to check interpolation),
 * [1] = a constant passthrough. */
static void run_case(const char *name, const float pos[3][4], const float vary[3][2],
                     int expect_n)
{
    const float *vp[3] = { vary[0], vary[1], vary[2] };
    float out_pos[4][4];
    float out_vary[4 * 2];
    int n = sgl_clip_near_tri(pos, vp, 2, out_pos, out_vary);

    printf("[nearclip] %-10s n=%d (expect %d)\n", name, n, expect_n);
    CHECK(n == expect_n, name);

    /* Every output vertex must be inside the kept half-space (z + w >= -eps). */
    for (int i = 0; i < n; ++i) {
        float zpw = out_pos[i][2] + out_pos[i][3];
        CHECK(zpw >= -1e-4f, "output vertex inside near half-space");
    }
}

int main(void)
{
    /* Case A: all three in front of the near plane -> unchanged triangle. */
    {
        float pos[3][4] = { { 0.f, 0.5f, 0.5f, 1.f },
                            { -0.5f, -0.5f, 0.5f, 1.f },
                            { 0.5f, -0.5f, 0.5f, 1.f } };
        float vary[3][2] = { { 0.f, 7.f }, { 10.f, 7.f }, { 20.f, 7.f } };
        const float *vp[3] = { vary[0], vary[1], vary[2] };
        float op[4][4], ov[8];
        int n = sgl_clip_near_tri(pos, vp, 2, op, ov);
        printf("[nearclip] %-10s n=%d (expect 3)\n", "all_front", n);
        CHECK(n == 3, "all_front count");
        for (int i = 0; i < 3; ++i) {
            for (int c = 0; c < 4; ++c) CHECK(NEARF(op[i][c], pos[i][c]), "all_front pos passthrough");
            CHECK(NEARF(ov[i * 2 + 0], vary[i][0]), "all_front vary passthrough");
            CHECK(NEARF(ov[i * 2 + 1], 7.f), "all_front const vary");
        }
    }

    /* Case B: one vertex behind near (v2) -> quad (4 verts). Intersections at
     * t=0.6 (edge 1->2) and t=0.4 (edge 2->0); ramp -> 16 and 12. */
    {
        float pos[3][4] = { { 0.f, 0.5f, 0.5f, 1.f },     /* d = 1.5 in  */
                            { -0.5f, -0.5f, 0.5f, 1.f },   /* d = 1.5 in  */
                            { 0.5f, -0.5f, -2.f, 1.f } };  /* d = -1  out */
        float vary[3][2] = { { 0.f, 7.f }, { 10.f, 7.f }, { 20.f, 7.f } };
        const float *vp[3] = { vary[0], vary[1], vary[2] };
        float op[4][4], ov[8];
        int n = sgl_clip_near_tri(pos, vp, 2, op, ov);
        printf("[nearclip] %-10s n=%d (expect 4)\n", "one_behind", n);
        CHECK(n == 4, "one_behind count");
        /* out order: v0, v1, I12, I20 */
        CHECK(NEARF(op[0][1], 0.5f), "one_behind v0");
        CHECK(NEARF(op[1][1], -0.5f), "one_behind v1");
        CHECK(NEARF(op[2][2] + op[2][3], 0.f), "I12 on near plane");
        CHECK(NEARF(op[3][2] + op[3][3], 0.f), "I20 on near plane");
        CHECK(NEARF(ov[2 * 2 + 0], 16.f), "I12 ramp interpolation");
        CHECK(NEARF(ov[3 * 2 + 0], 12.f), "I20 ramp interpolation");
        CHECK(NEARF(ov[2 * 2 + 1], 7.f) && NEARF(ov[3 * 2 + 1], 7.f), "const vary at cuts");
    }

    /* Case C: two vertices behind near (v1, v2) -> triangle (3 verts). */
    {
        float pos[3][4] = { { 0.f, 0.5f, 0.5f, 1.f },     /* d = 1.5 in  */
                            { -0.5f, -0.5f, -2.f, 1.f },   /* d = -1  out */
                            { 0.5f, -0.5f, -2.f, 1.f } };  /* d = -1  out */
        float vary[3][2] = { { 0.f, 7.f }, { 10.f, 7.f }, { 20.f, 7.f } };
        run_case("two_behind", pos, vary, 3);
    }

    /* Case D: all three behind near -> fully clipped (0 verts). */
    {
        float pos[3][4] = { { 0.f, 0.5f, -2.f, 1.f },
                            { -0.5f, -0.5f, -2.f, 1.f },
                            { 0.5f, -0.5f, -2.f, 1.f } };
        float vary[3][2] = { { 0.f, 7.f }, { 10.f, 7.f }, { 20.f, 7.f } };
        run_case("all_behind", pos, vary, 0);
    }

    /* Case E: vertex behind the camera (w < 0) -> must still clip cleanly and
     * the kept intersections must have z + w == 0 with w > 0. */
    {
        float pos[3][4] = { { 0.f, 0.5f, 1.f, 2.f },      /* d = 3   in  */
                            { -0.5f, -0.5f, 1.f, 2.f },    /* d = 3   in  */
                            { 0.5f, -0.5f, 1.f, -1.f } };  /* d = 0?  w<0 */
        /* v2: z+w = 1 + (-1) = 0 -> exactly on plane (treated as inside). Nudge
         * it behind: */
        pos[2][2] = -2.f;   /* z+w = -2 + (-1) = -3 out, w < 0 */
        float vary[3][2] = { { 0.f, 7.f }, { 10.f, 7.f }, { 20.f, 7.f } };
        const float *vp[3] = { vary[0], vary[1], vary[2] };
        float op[4][4], ov[8];
        int n = sgl_clip_near_tri(pos, vp, 2, op, ov);
        printf("[nearclip] %-10s n=%d (expect 4)\n", "w_negative", n);
        CHECK(n == 4, "w_negative count");
        for (int i = 0; i < n; ++i) {
            float zpw = op[i][2] + op[i][3];
            CHECK(zpw >= -1e-4f, "w_negative output inside half-space");
        }
    }

    /* Case F: sgl_clip_frustum_tri fast paths (accept, reject, multi-plane). */
    {
        float pos_in[3][4] = { { 0.f, 0.5f, 0.2f, 1.f },
                               { -0.5f, -0.5f, 0.2f, 1.f },
                               { 0.5f, -0.5f, 0.2f, 1.f } };
        float vary[3][2] = { { 1.f, 2.f }, { 3.f, 4.f }, { 5.f, 6.f } };
        const float *vp[3] = { vary[0], vary[1], vary[2] };
        float op[SGL_CLIP_MAXV][4], ov[SGL_CLIP_MAXV * 2];
        int n = sgl_clip_frustum_tri(pos_in, vp, 2, op, ov, 4.f);
        CHECK(n == 3, "frustum all-in count");
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < 4; ++c)
                CHECK(NEARF(op[i][c], pos_in[i][c]), "frustum all-in pos");

        float pos_out[3][4] = { { 6.f, 0.f, 0.f, 1.f },
                                { 7.f, 1.f, 0.f, 1.f },
                                { 8.f, -1.f, 0.f, 1.f } };
        n = sgl_clip_frustum_tri(pos_out, vp, 2, op, ov, 4.f);
        CHECK(n == 0, "frustum all-out +x reject");

        float pos_7v[3][4] = { { -11.f, 11.f, -3.f, 1.f },
                               {  10.f,  1.f,  0.f, 1.f },
                               { -10.f, -7.f,  1.f, 1.f } };
        n = sgl_clip_frustum_tri(pos_7v, vp, 2, op, ov, 4.f);
        CHECK(n == 7, "frustum 7-vert guard clip");
        for (int i = 0; i < n; ++i) {
            CHECK(op[i][2] + op[i][3] >= -1e-4f, "frustum 7v near");
            CHECK(4.f * op[i][3] - op[i][0] >= -1e-3f, "frustum 7v +x");
            CHECK(4.f * op[i][3] + op[i][0] >= -1e-3f, "frustum 7v -x");
            CHECK(4.f * op[i][3] - op[i][1] >= -1e-3f, "frustum 7v +y");
            CHECK(4.f * op[i][3] + op[i][1] >= -1e-3f, "frustum 7v -y");
        }
    }

    /* Case G: sgl_clip_any_need_clip & sgl_clip_outcodes_pv (incl. NaN / w<=0). */
    {
        float nanf_v = 0.f / 0.f;
        sgl_pvert clean[4] = {
            { 10.f, 20.f, 0.5f, 1.f, 0 },
            { 100.f, 50.f, 0.0f, 0.5f, 0 },
            { -50.f, 20.f, 0.25f, 1.f, 0 },   /* off-left, not grazing */
            { 200.f, 150.f, 0.99f, 2.f, 0 },  /* off-right/bottom, not grazing */
        };
        CHECK(sgl_clip_any_need_clip(clean, 4, 0.f, 1.f) == 0, "clean verts need no clip");

        sgl_pvert verts[10] = {
            { 10.f, 20.f, 0.5f, 1.f, 0 },        /* 0: clean on-screen */
            { 10.f, 20.f, 0.5f, -1.f, 0 },       /* 1: w < 0 */
            { 10.f, 20.f, 0.5f, 0.f, 0 },        /* 2: invw == 0 (invalid) */
            { 10.f, 20.f, -0.01f, 1.f, 0 },      /* 3: behind near */
            { -9000.f, 20.f, 0.5f, 1.f, 0 },     /* 4: grazing left + off-left */
            { 9000.f, 20.f, 0.5f, 1.f, 0 },      /* 5: grazing right + off-right */
            { nanf_v, 20.f, 0.5f, 1.f, 0 },      /* 6: NaN x */
            { 10.f, 20.f, 0.5f, nanf_v, 0 },     /* 7: NaN invw */
            { -5.f, 20.f, 0.5f, 1.f, 0 },        /* 8: off-left only (trivial accept if straddling) */
            { 10.f, 128.f, 0.5f, 1.f, 0 },       /* 9: off-bottom only */
        };
        CHECK(sgl_clip_any_need_clip(verts, 10, 0.f, 1.f) == 1, "mixed verts need clip");
        uint8_t oc[10];
        sgl_clip_outcodes_pv(verts, 10, 0.f, 1.f, 128, 128, 1, oc);
        CHECK(oc[0] == 0u, "oc[0] clean");
        CHECK(oc[1] == SGL_OC_WNEG, "oc[1] wneg");
        CHECK(oc[2] == SGL_OC_GRAZE, "oc[2] invw==0 forces clip, no reject");
        CHECK(oc[3] == SGL_OC_NEAR, "oc[3] behind near");
        CHECK(oc[4] == (SGL_OC_GRAZE | SGL_OC_OFF_L), "oc[4] graze+off_l");
        CHECK(oc[5] == (SGL_OC_GRAZE | SGL_OC_OFF_R), "oc[5] graze+off_r");
        CHECK(oc[6] == SGL_OC_GRAZE, "oc[6] NaN x forces clip, no reject");
        CHECK(oc[7] == SGL_OC_GRAZE, "oc[7] NaN invw forces clip, no reject");
        CHECK(oc[8] == SGL_OC_OFF_L, "oc[8] off_l only");
        CHECK(oc[9] == SGL_OC_OFF_B, "oc[9] off_b only");
        /* Reversed depth range (dn=1, df=0): z=1.01 is behind near. */
        sgl_pvert rev[2] = { { 10.f, 20.f, 0.5f, 1.f, 0 }, { 10.f, 20.f, 1.01f, 1.f, 0 } };
        uint8_t ro[2];
        CHECK(sgl_clip_any_need_clip(rev, 1, 1.f, 0.f) == 0, "rev depth clean");
        CHECK(sgl_clip_any_need_clip(rev, 2, 1.f, 0.f) == 1, "rev depth behind");
        sgl_clip_outcodes_pv(rev, 2, 1.f, 0.f, 128, 128, 0, ro);
        CHECK(ro[0] == 0u && ro[1] == SGL_OC_NEAR, "rev depth outcodes");
    }

    /* Case H: sparse vary_mask and nvary==0 NULL-varying clipping. */
    {
        float pos[3][4] = { { -11.f, 11.f, -3.f, 1.f },
                            {  10.f,  1.f,  0.f, 1.f },
                            { -10.f, -7.f,  1.f, 1.f } };
        const unsigned int mask = 0x7333B37Fu; /* sparse 32-channel mask */
        float v_ref[3][32], v_masked[3][32];
        float nanf_v = 0.f / 0.f;
        for (int i = 0; i < 3; ++i) {
            for (int k = 0; k < 32; ++k) {
                float val = (float)(i * 37 + k) * 0.25f - 3.f;
                v_ref[i][k] = val;
                v_masked[i][k] = (mask & (1u << k)) ? val : nanf_v;
            }
        }
        const float *vp_ref[3] = { v_ref[0], v_ref[1], v_ref[2] };
        const float *vp_m[3]   = { v_masked[0], v_masked[1], v_masked[2] };
        const float *vp_null[3] = { 0, 0, 0 };
        float op_ref[SGL_CLIP_MAXV][4], op_m[SGL_CLIP_MAXV][4], op_0[SGL_CLIP_MAXV][4];
        float ov_ref[SGL_CLIP_MAXV * 32], ov_m[SGL_CLIP_MAXV * 32];
        for (int i = 0; i < SGL_CLIP_MAXV * 32; ++i) ov_m[i] = -999.f;

        int nr = sgl_clip_frustum_tri(pos, vp_ref, 32, op_ref, ov_ref, 4.f);
        int nm = sgl_clip_frustum_tri_masked(pos, vp_m, 32, mask, op_m, ov_m, 4.f);
        int n0 = sgl_clip_frustum_tri_masked(pos, vp_null, 0, 0u, op_0, 0, 4.f);
        CHECK(nr == 7 && nm == 7 && n0 == 7, "masked/zero-vary frustum count");
        for (int i = 0; i < nr; ++i) {
            for (int c = 0; c < 4; ++c) {
                CHECK(NEARF(op_m[i][c], op_ref[i][c]), "masked frustum pos match");
                CHECK(NEARF(op_0[i][c], op_ref[i][c]), "nvary=0 frustum pos match");
            }
            for (int k = 0; k < 32; ++k) {
                if (mask & (1u << k))
                    CHECK(NEARF(ov_m[i * 32 + k], ov_ref[i * 32 + k]), "masked frustum live vary match");
                else
                    CHECK(ov_m[i * 32 + k] == -999.f, "masked frustum dead vary untouched");
            }
        }

        /* Also verify sgl_clip_near_tri_masked with sparse mask and nvary=0. */
        float npos[3][4] = { { 0.f, 0.5f, 0.5f, 1.f },
                             { -0.5f, -0.5f, 0.5f, 1.f },
                             { 0.5f, -0.5f, -2.f, 1.f } };
        float nop_r[4][4], nop_m[4][4], nop_0[4][4];
        float nov_r[4 * 32], nov_m[4 * 32];
        for (int i = 0; i < 4 * 32; ++i) nov_m[i] = -999.f;
        nr = sgl_clip_near_tri(npos, vp_ref, 32, nop_r, nov_r);
        nm = sgl_clip_near_tri_masked(npos, vp_m, 32, mask, nop_m, nov_m);
        n0 = sgl_clip_near_tri_masked(npos, vp_null, 0, 0u, nop_0, 0);
        CHECK(nr == 4 && nm == 4 && n0 == 4, "masked/zero-vary near count");
        for (int i = 0; i < nr; ++i) {
            for (int c = 0; c < 4; ++c) {
                CHECK(NEARF(nop_m[i][c], nop_r[i][c]), "masked near pos match");
                CHECK(NEARF(nop_0[i][c], nop_r[i][c]), "nvary=0 near pos match");
            }
            for (int k = 0; k < 32; ++k) {
                if (mask & (1u << k))
                    CHECK(NEARF(nov_m[i * 32 + k], nov_r[i * 32 + k]), "masked near live vary match");
                else
                    CHECK(nov_m[i * 32 + k] == -999.f, "masked near dead vary untouched");
            }
        }
    }

    if (fails == 0) printf("[nearclip] ALL PASS\n");
    else            printf("[nearclip] %d CHECK(S) FAILED\n", fails);
    return fails ? 1 : 0;
}
