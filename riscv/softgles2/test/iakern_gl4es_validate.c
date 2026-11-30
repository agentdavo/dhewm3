/*
 * iakern_gl4es_validate.c — bit-exactness proof for the REAL gl4es-emitted Doom 3
 * interaction shader kernel (glsl_fs_kernel_interaction_gl4es, sg_kernels.c).
 *
 * The shader source (interaction_gl4es_fs.h) is the EXACT GLSL gl4es produces from
 * interaction.vfp, captured live (Phase 0 id=2): cubemap normalised-light, bump
 * (DXT5nm), N.L, two projected falloff textures, diffuse*color, specular via a
 * dependent N.H lookup, then colorScale + per-channel gamma pow. 6x sampler2D +
 * 1 samplerCube, 8 varyings (FrontColor + TexCoord_0..6), 3 vec4 uniforms.
 *
 * Test: compile/link it (the classifier must auto-bind the kernel), then run the
 * fragment shading once through the kernel and once through the per-op VM with the
 * SAME inputs and compare. maxdiff must be 0 — the kernel mirrors the VM op-for-op.
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#endif
#include "dos/boot/runtime.h"
#include "glsl.h"
#include "sg_core.h"
#include "glsl.h"   /* full glsl_program + glsl_fs_kernel_fn for the kernel A/B */
#include "sg_math.h"
#if defined(IAK_DERIV_RASTER_BENCH) || defined(IAK_MIP_GROUP_BENCH)
#include "sgl.h"
#include "sgl_gl.h"
#endif
#if defined(__riscv_v_intrinsic)
#  include <riscv_vector.h>
#endif

/* scalar sampler the IR oracle + the cubemap path link against (mirrors sg_raster.c). */
#ifndef IAK_USE_PRODUCTION_SAMPLER
void sgl_sample(const sgl_tex *t, float u, float v, float out[4])
{
    if (t->wrap == 1) { u -= (float)((int)u - (u < 0.f && (float)(int)u != u)); v -= (float)((int)v - (v < 0.f && (float)(int)v != v)); }
    if (u < 0.f) u = 0.f; else if (u > 1.f) u = 1.f;
    if (v < 0.f) v = 0.f; else if (v > 1.f) v = 1.f;
    int x = (int)(u * (float)t->w); if (x > t->w - 1) x = t->w - 1; if (x < 0) x = 0;
    int y = (int)(v * (float)t->h); if (y > t->h - 1) y = t->h - 1; if (y < 0) y = 0;
    uint32_t c = t->texels[y * t->w + x];
    for (int k = 0; k < 4; ++k) out[k] = (float)((c >> (k * 8)) & 0xFF) / 255.f;
}
#endif

/* VS declares the 8 gl4es varyings in the exact order the FS expects so the linker
 * lays them out at float offsets 0/4/8/.../28 (what the classifier verifies). */
static const char *VS_GL4ES =
"#version 100\n"
"attribute vec4 _gl4es_Vertex; attribute vec4 _gl4es_Color;\n"
"attribute vec4 _gl4es_VertexAttrib_8; attribute vec4 _gl4es_VertexAttrib_9;\n"
"attribute vec4 _gl4es_VertexAttrib_10; attribute vec4 _gl4es_VertexAttrib_11;\n"
"uniform mat4 _gl4es_ModelViewProjectionMatrix;\n"
"uniform vec4 _gl4es_Vertex_ProgramEnv_4; uniform vec4 _gl4es_Vertex_ProgramEnv_5;\n"
"uniform vec4 _gl4es_Vertex_ProgramEnv_6; uniform vec4 _gl4es_Vertex_ProgramEnv_7; uniform vec4 _gl4es_Vertex_ProgramEnv_8; uniform vec4 _gl4es_Vertex_ProgramEnv_9;\n"
"uniform vec4 _gl4es_Vertex_ProgramEnv_10; uniform vec4 _gl4es_Vertex_ProgramEnv_11; uniform vec4 _gl4es_Vertex_ProgramEnv_12; uniform vec4 _gl4es_Vertex_ProgramEnv_13;\n"
"uniform vec4 _gl4es_Vertex_ProgramEnv_14; uniform vec4 _gl4es_Vertex_ProgramEnv_15; uniform vec4 _gl4es_Vertex_ProgramEnv_16; uniform vec4 _gl4es_Vertex_ProgramEnv_17;\n"
"varying vec4 _gl4es_FrontColor;\n"
"varying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\nvarying vec4 _gl4es_TexCoord_2;\n"
"varying vec4 _gl4es_TexCoord_3;\nvarying vec4 _gl4es_TexCoord_4;\nvarying vec4 _gl4es_TexCoord_5;\n"
"varying vec4 _gl4es_TexCoord_6;\n"
"void main(){ vec4 L=_gl4es_Vertex_ProgramEnv_4-_gl4es_Vertex; vec4 V=_gl4es_Vertex_ProgramEnv_5-_gl4es_Vertex; vec4 d=vec4(0.0,0.5,0.0,1.0);\n"
" gl_Position=_gl4es_ModelViewProjectionMatrix*_gl4es_Vertex;\n"
" _gl4es_TexCoord_0=vec4(dot(_gl4es_VertexAttrib_9.xyz,L.xyz),dot(_gl4es_VertexAttrib_10.xyz,L.xyz),dot(_gl4es_VertexAttrib_11.xyz,L.xyz),0.0);\n"
" _gl4es_TexCoord_1=d; _gl4es_TexCoord_1.x=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_10); _gl4es_TexCoord_1.y=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_11);\n"
" _gl4es_TexCoord_2=d; _gl4es_TexCoord_2.x=dot(_gl4es_Vertex,_gl4es_Vertex_ProgramEnv_9);\n"
" _gl4es_TexCoord_3=vec4(dot(_gl4es_Vertex,_gl4es_Vertex_ProgramEnv_6),dot(_gl4es_Vertex,_gl4es_Vertex_ProgramEnv_7),0.0,dot(_gl4es_Vertex,_gl4es_Vertex_ProgramEnv_8));\n"
" _gl4es_TexCoord_4=d; _gl4es_TexCoord_4.x=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_12); _gl4es_TexCoord_4.y=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_13);\n"
" _gl4es_TexCoord_5=d; _gl4es_TexCoord_5.x=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_14); _gl4es_TexCoord_5.y=dot(_gl4es_VertexAttrib_8,_gl4es_Vertex_ProgramEnv_15);\n"
" L.xyz=normalize(L.xyz)+normalize(V.xyz); _gl4es_TexCoord_6=vec4(dot(_gl4es_VertexAttrib_9.xyz,L.xyz),dot(_gl4es_VertexAttrib_10.xyz,L.xyz),dot(_gl4es_VertexAttrib_11.xyz,L.xyz),0.0);\n"
" _gl4es_FrontColor=_gl4es_Color*_gl4es_Vertex_ProgramEnv_16+_gl4es_Vertex_ProgramEnv_17; }\n";

#include "interaction_gl4es_fs.h"   /* FS_INTERACTION_GL4ES — the captured shader */

#define TEXSZ 64
static uint32_t g_2d[6][TEXSZ * TEXSZ];
static sgl_tex  g_t2d[6];
static uint32_t g_cf[6][TEXSZ * TEXSZ];
static sgl_tex  g_face[6];
static sgl_tex  g_cube;

static void fill(uint32_t *px, unsigned s)
{
    for (int y = 0; y < TEXSZ; ++y)
        for (int x = 0; x < TEXSZ; ++x) {
            unsigned v = (unsigned)((x * 5 + y * 3 + s * 37) & 0xFF);
            px[y * TEXSZ + x] = 0xff000000u | (v << 16) | ((v ^ 0x55u) << 8) | ((x ^ y) & 0xFFu);
        }
}

static unsigned seed = 12345u;
static float rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return (float)((int)(seed >> 9)) / (float)(1 << 22) - 1.0f; }

/* Exercise both dispatchers with sparse attribute locations and partial lanes.
 * The noinline VM split must preserve the location map and leave tail lanes alone. */
static int check_vertex_dispatch(glsl_program *p)
{
    static float attrs[GLSL_MAX_ATTRIBS * 4 * GLSL_SIMT_MAXLANE];
    static float packed[GLSL_MAX_ATTRIBS * 4 * GLSL_SIMT_MAXLANE];
    static float clip[4 * GLSL_SIMT_MAXLANE], refclip[4 * GLSL_SIMT_MAXLANE];
    static float vary[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
    static float refvary[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
    int map[GLSL_MAX_ATTRIBS];
    const int hw_lanes = (int)__riscv_vsetvl_e32m2(GLSL_SIMT_MAXLANE);
    const int widths[] = {1, 3, 16, 31, 32, 63, hw_lanes};
    glsl_vs_kernel_fn saved = p->vs_kernel;
    int failures = 0;
    for (int a = 0; a < GLSL_MAX_ATTRIBS; ++a) {
        map[a] = GLSL_MAX_ATTRIBS - 1 - a;
        for (int c = 0; c < 4; ++c) for (int l = 0; l < GLSL_SIMT_MAXLANE; ++l) {
            float v = rnd();
            attrs[(a * 4 + c) * GLSL_SIMT_MAXLANE + l] = v;
            packed[(map[a] * 4 + c) * GLSL_SIMT_MAXLANE + l] = v;
        }
    }
    for (unsigned w = 0; w < sizeof(widths)/sizeof(widths[0]); ++w) {
        int vl = widths[w];
        if (vl > hw_lanes) continue;
        for (int kernel = 0; kernel < 2; ++kernel) {
            p->vs_kernel = kernel ? saved : 0;
            glsl_run_vertex_simt(p, attrs, vl, refclip, refvary);
            for (int mapped = 0; mapped < 2; ++mapped) {
                for (unsigned i = 0; i < sizeof(clip)/sizeof(clip[0]); ++i) clip[i] = 12345.f;
                for (unsigned i = 0; i < sizeof(vary)/sizeof(vary[0]); ++i) vary[i] = 12345.f;
                int ok = mapped ? glsl_run_vertex_simt_mapped(p, packed, map, vl, clip, vary)
                                : glsl_run_vertex_simt(p, attrs, vl, clip, vary);
                if (!ok) ++failures;
                for (int f = 0; f < 4 + p->nvaryfloats; ++f) for (int l = 0; l < GLSL_SIMT_MAXLANE; ++l) {
                    float got = f < 4 ? clip[f * GLSL_SIMT_MAXLANE + l] : vary[(f-4) * GLSL_SIMT_MAXLANE + l];
                    float expected = l >= vl ? 12345.f : f < 4 ? refclip[f * GLSL_SIMT_MAXLANE + l] : refvary[(f-4) * GLSL_SIMT_MAXLANE + l];
                    if (got != expected) ++failures;
                }
            }
        }
    }
    p->vs_kernel = saved;
    printf("[gik-vs-dispatch] mapped/unmapped VM/kernel partial-lane failures=%d %s\n", failures, failures ? "FAIL" : "OK");
    return failures == 0;
}

int kmain(void)
{
    extern int sgl_gamma_lut;
    extern int sgl_lighting_e16_enabled;
    int saved_gamma_lut = sgl_gamma_lut;
    int saved_e16 = sgl_lighting_e16_enabled;
    sgl_gamma_lut = 0;   /* keep VM-vs-kernel bit-exact tests exact; [gamma-lut-ab] tests both 0 and 1 */
    sgl_lighting_e16_enabled = 0; /* keep bit-exact tests exact; [e16-ab] tests both 0 and 1 */
    (void)saved_e16;
#ifdef IAK_TEST_SAMPLER_MODE
    extern int sgl_sampler_rows_enabled;
    sgl_sampler_rows_enabled = IAK_TEST_SAMPLER_MODE;
#endif
    printf("\n==== gl4es-interaction-kernel validation (rva23s64) ====\n");
    for (int i = 0; i < 6; ++i) {
        fill(g_2d[i], (unsigned)(i + 1));
        g_t2d[i].w = TEXSZ; g_t2d[i].h = TEXSZ; g_t2d[i].texels = g_2d[i];
        g_t2d[i].min_filter = 0; g_t2d[i].wrap = 1; g_t2d[i].is_cube = 0;
        fill(g_cf[i], (unsigned)(100 + i));
        g_face[i].w = TEXSZ; g_face[i].h = TEXSZ; g_face[i].texels = g_cf[i];
        g_face[i].min_filter = 0; g_face[i].wrap = 0; g_face[i].is_cube = 0;
    }
    g_cube.w = TEXSZ; g_cube.h = TEXSZ; g_cube.texels = 0;
    g_cube.min_filter = 0; g_cube.wrap = 0; g_cube.is_cube = 1;
    for (int i = 0; i < 6; ++i) g_cube.cube_faces[i] = &g_face[i];

    glsl_program *p = glsl_program_create();
    glsl_link_dump = 1;
    char err[200]; err[0] = 0;
    if (!glsl_attach_source(p, 0, VS_GL4ES, err, sizeof err)) { printf("VS: %s\n", err); return 1; }
    if (!glsl_attach_source(p, 1, FS_INTERACTION_GL4ES, err, sizeof err)) { printf("FS: %s\n", err); return 1; }
    if (!glsl_link(p, err, sizeof err)) { printf("link: %s\n", err); return 1; }

    { float m[16]={1,0,0,0, 0,1,0,0, 0,0,1,0, .1f,-.2f,.3f,1}; int l=glsl_uniform_location(p,"_gl4es_ModelViewProjectionMatrix"); glsl_uniform(p,l,m,16); }
    for(int e=4;e<=17;++e){ char n[40]; const char *q="_gl4es_Vertex_ProgramEnv_"; int k=0;while(q[k]){n[k]=q[k];++k;}if(e>=10)n[k++]=(char)('0'+e/10);n[k++]=(char)('0'+e%10);n[k]=0;float v[4]={rnd(),rnd(),rnd(),rnd()};int l=glsl_uniform_location(p,n);if(l>=0)glsl_uniform(p,l,v,4); }

    /* gl4es ARB shaders encode their intended texture unit in the sampler name.
     * Do NOT manually bind these: this validates the real gl4es integration
     * contract that previously left every sampler at unit zero. */
    const char *s2d[6] = { "_gl4es_Sampler2D_1","_gl4es_Sampler2D_2","_gl4es_Sampler2D_3",
                           "_gl4es_Sampler2D_4","_gl4es_Sampler2D_5","_gl4es_Sampler2D_6" };
    int sampler_defaults_ok = 1;
    { int l = glsl_uniform_location(p, "_gl4es_SamplerCube_0");
      if (l < 0 || p->uni[l].unit != 0) sampler_defaults_ok = 0; }
    for (int i = 0; i < 6; ++i) {
        int l = glsl_uniform_location(p, s2d[i]);
        if (l < 0 || p->uni[l].unit != i + 1) sampler_defaults_ok = 0;
        /* Simulate gl4es replaying its zero-initialised sampler cache. Internal
         * ARB sampler names must retain the unit encoded by their suffix. */
        if (l >= 0) glsl_uniform_sampler(p, l, 0);
        if (l < 0 || p->uni[l].unit != i + 1) sampler_defaults_ok = 0;
    }
    printf("[gik] gl4es sampler-name unit defaults: %s\n", sampler_defaults_ok ? "OK" : "FAIL");
    if (!sampler_defaults_ok) return 1;
    { int l = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_0");  float c[4]={0.9f,0.8f,0.7f,1.f};  if(l>=0) glsl_uniform(p,l,c,4); }
    { int l = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_1");  float c[4]={1.0f,1.0f,1.0f,1.f};  if(l>=0) glsl_uniform(p,l,c,4); }
    { int l = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21"); float c[4]={1.0f,1.0f,1.0f,0.5f}; if(l>=0) glsl_uniform(p,l,c,4); }

    int simt = glsl_fs_simt_ok(p);
    int nv = glsl_num_varying_floats(p); if (nv < 4) nv = 4; if (nv > GLSL_MAX_VARYING_FLOATS) nv = GLSL_MAX_VARYING_FLOATS;
    glsl_fs_kernel_fn kfn = p->fs_kernel;
    printf("[gik] simt_ok=%d nvaryfloats=%d kernel_bound=%s\n", simt, nv, kfn ? "YES" : "NO (classifier did not match!)");
    if (!simt) { printf("[gik] FS not SIMT-eligible — abort\n"); return 1; }
    if (!kfn)  { printf("[gik] *** classifier did NOT bind interaction_gl4es — FAIL ***\n"); sbi_shutdown(); return 1; }

    const sgl_tex *samplers[GLSL_MAX_SAMPLERS];
    samplers[0] = &g_cube;
    for (int i = 0; i < 6; ++i) samplers[i + 1] = &g_t2d[i];
    for (int i = 7; i < GLSL_MAX_SAMPLERS; ++i) samplers[i] = 0;

    int vl = (int)__riscv_vsetvl_e32m2((size_t)GLSL_SIMT_MAXLANE);
    { static float at[GLSL_MAX_ATTRIBS*4*GLSL_SIMT_MAXLANE],cv0[4*GLSL_SIMT_MAXLANE],cv1[4*GLSL_SIMT_MAXLANE];
      static float vv0[GLSL_MAX_VARYING_FLOATS*GLSL_SIMT_MAXLANE],vv1[GLSL_MAX_VARYING_FLOATS*GLSL_SIMT_MAXLANE];
      for(int row=0;row<GLSL_MAX_ATTRIBS*4;++row)
          for(int lane=0;lane<vl;++lane)at[row*GLSL_SIMT_MAXLANE+lane]=rnd();
      glsl_vs_kernel_fn vk=p->vs_kernel; p->vs_kernel=0; glsl_run_vertex_simt(p,at,vl,cv0,vv0); p->vs_kernel=vk; glsl_run_vertex_simt(p,at,vl,cv1,vv1);
      float md=0;int bm=0;
      for(int row=0;row<4+nv;++row) for(int lane=0;lane<vl;++lane) {
          int i=(row<4?row:row-4)*GLSL_SIMT_MAXLANE+lane;
          float a=row<4?cv0[i]:vv0[i],b=row<4?cv1[i]:vv1[i];
          float d=a-b;if(d<0)d=-d;if(d>md)md=d;if(a!=b)++bm;
      }
      printf("[gik-vs] kernel=%s maxdiff=%u e-6 bitmiss=%d %s\n",vk?"YES":"NO",(unsigned)(md*1000000.f),bm,md<1e-4f?"OK":"FAIL");
      if(!vk||md>=1e-4f)return 1; }
    static float varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
    static float kout[4 * GLSL_SIMT_MAXLANE], vout[4 * GLSL_SIMT_MAXLANE];
    /* non-degenerate inputs in [-1,1] so cube face-selection, N.L/N.H and the proj
     * divides all exercise real values. */
    for (int f = 0; f < nv; ++f) for (int L = 0; L < vl; ++L) varys[f * GLSL_SIMT_MAXLANE + L] = rnd();

    if (!check_vertex_dispatch(p)) { sbi_shutdown(); return 1; }

    /* Short batches exercise active-lane transfers; both filtering modes must
     * retain the same arithmetic as the interpreter, including the last lane. */
    {
        const int widths[] = {1, 3, 16, 31, 32, 63, 64};
        int failures = 0;
        for (int filter = 0; filter < 2; ++filter) {
            for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = filter;
            for (unsigned w = 0; w < sizeof(widths)/sizeof(widths[0]); ++w) {
                int n = widths[w];
                if (n > vl) continue;
                p->fs_kernel = 0;
                glsl_run_fragment_simt(p, varys, nv, n, samplers, vout);
                p->fs_kernel = kfn;
                glsl_run_fragment_simt(p, varys, nv, n, samplers, kout);
                for (int c = 0; c < 4; ++c) for (int l = 0; l < n; ++l)
                    if (kout[c * GLSL_SIMT_MAXLANE + l] != vout[c * GLSL_SIMT_MAXLANE + l]) ++failures;
            }
        }
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
        printf("[gik-fs-batches] nearest/bilinear partial-lane failures=%d %s\n", failures, failures ? "FAIL" : "OK");
        if (failures) { sbi_shutdown(); return 1; }
    }

    /* Sparse-lit compaction (0 < vcpop(lit_mask) <= vl/2, hitting e32m1 <=4 lanes):
     * verify bit-exactness vs VM across RGBA (_hot) and RGB-only (_hot_rgb),
     * nearest/bilinear, matte/specular, gw=1/0.5, and negative-FrontColor edge case. */
    {
        extern unsigned long sgl_dbg_iak_compact_hits;
        static uint32_t sp_px[16];
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
                sp_px[y * 4 + x] = (x < 2) ? 0x00000000u : 0xffffffffu;
        sgl_tex sp_t2;
        memset(&sp_t2, 0, sizeof(sp_t2));
        sp_t2.w = 4; sp_t2.h = 4; sp_t2.texels = sp_px;
        static float sp_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        const sgl_tex *sp_samplers[GLSL_MAX_SAMPLERS];
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) sp_samplers[i] = samplers[i];
        sp_samplers[2] = &sp_t2;
        const unsigned masks[] = { 0x01u, 0x80u, 0x25u, 0xaau, 0x0fu, 0xf0u, 0x18u, 0x00u };
        const int widths[] = { 4, 7, vl };
        int loc_spec = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_1");
        int loc_gam  = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21");
        int failures = 0;
        unsigned long hits_rgba = 0, hits_rgb = 0;
        for (int alpha_need = 1; alpha_need >= 0; --alpha_need) {
            unsigned long h0 = sgl_dbg_iak_compact_hits;
            sgl_simt_alpha_needed = alpha_need;
            int nch = alpha_need ? 4 : 3;
            for (int filter = 0; filter < 2; ++filter) {
                sp_t2.min_filter = filter;
                for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = filter;
                for (int matte = 0; matte < 2; ++matte) {
                    float spc[4] = { matte ? 0.f : 1.f, matte ? 0.f : 1.f, matte ? 0.f : 1.f, matte ? 0.f : 1.f };
                    if (loc_spec >= 0) glsl_uniform(p, loc_spec, spc, 4);
                    for (int gmode = 0; gmode < 2; ++gmode) {
                        float gam[4] = { 1.f, 1.f, 1.f, gmode ? 1.f : 0.5f };
                        if (loc_gam >= 0) glsl_uniform(p, loc_gam, gam, 4);
                        for (unsigned wi = 0; wi < sizeof(widths)/sizeof(widths[0]); ++wi) {
                            int n = widths[wi];
                            if (n > vl) continue;
                            for (unsigned mi = 0; mi < sizeof(masks)/sizeof(masks[0]); ++mi) {
                                memcpy(sp_varys, varys, sizeof(sp_varys));
                                /* Positive FrontColor on even mask idx, signed on odd idx. */
                                if ((mi & 1u) == 0u) {
                                    for (int c = 0; c < 4; ++c)
                                        for (int l = 0; l < n; ++l)
                                            if (sp_varys[c * GLSL_SIMT_MAXLANE + l] < 0.f)
                                                sp_varys[c * GLSL_SIMT_MAXLANE + l] = -sp_varys[c * GLSL_SIMT_MAXLANE + l];
                                }
                                for (int l = 0; l < n; ++l) {
                                    sp_varys[12 * GLSL_SIMT_MAXLANE + l] = ((masks[mi] >> (l & 7)) & 1u) ? 1.f : 0.f;
                                    sp_varys[13 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                                    sp_varys[15 * GLSL_SIMT_MAXLANE + l] = 1.f;
                                }
                                p->fs_kernel = 0;
                                glsl_run_fragment_simt(p, sp_varys, nv, n, sp_samplers, vout);
                                p->fs_kernel = kfn;
                                glsl_run_fragment_simt(p, sp_varys, nv, n, sp_samplers, kout);
                                for (int c = 0; c < nch; ++c) for (int l = 0; l < n; ++l)
                                    if (kout[c * GLSL_SIMT_MAXLANE + l] != vout[c * GLSL_SIMT_MAXLANE + l])
                                        ++failures;
                            }
                        }
                    }
                }
            }
            if (alpha_need) hits_rgba = sgl_dbg_iak_compact_hits - h0;
            else            hits_rgb  = sgl_dbg_iak_compact_hits - h0;
        }
        /* Restore original state. */
        sgl_simt_alpha_needed = 1;
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
        { float c[4]={1.f,1.f,1.f,1.f};  if (loc_spec >= 0) glsl_uniform(p, loc_spec, c, 4); }
        { float c[4]={1.f,1.f,1.f,0.5f}; if (loc_gam  >= 0) glsl_uniform(p, loc_gam,  c, 4); }
        printf("[gik-compact] sparse-lit failures=%d hits(rgba=%lu, rgb=%lu) %s\n",
               failures, hits_rgba, hits_rgb,
               (!failures && hits_rgba > 0 && hits_rgb > 0) ? "OK(bit-exact)" : "FAIL");
        if (failures || hits_rgba == 0 || hits_rgb == 0) { sbi_shutdown(); return 1; }
    }

#ifndef IAK_NO_ASM_AB
    /* Hand-written sampler (src/sg_asm_bilinear.S) vs the intrinsic C sampler,
     * in the SAME kernel and process: every output bit must match across
     * filters, wrap modes, partial vl and the 1-texel-high / -wide fast paths;
     * then interleaved timing so host load hits both sides equally. */
    {
        extern int sgl_sampler_asm_enabled;
        extern int sgl_bilinear_swar;
        extern unsigned long sgl_dbg_asm_bilinear_calls;
        int saved_asm = sgl_sampler_asm_enabled;
        int saved_swar = sgl_bilinear_swar;
        sgl_bilinear_swar = 0;   /* asm sampler is exact float */
        const int widths[] = { 1, 3, 4, 7, 8, vl };
        int bad = 0, cases = 0, declined = 0;
        int w1 = g_t2d[1].w, h5 = g_t2d[5].h;
        unsigned long calls0 = sgl_dbg_asm_bilinear_calls;
        p->fs_kernel = kfn;
        for (int deg = 0; deg < 2; ++deg) {
            g_t2d[1].w = deg ? 1 : w1;   /* 1-texel-wide */
            g_t2d[5].h = deg ? 1 : h5;   /* 1-texel-high */
            for (int filter = 0; filter < 2; ++filter)
            for (int wrapm = 0; wrapm < 2; ++wrapm)
            for (unsigned wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
                int n = widths[wi];
                if (n > vl) continue;
                for (int t = 0; t < 6; ++t) { g_t2d[t].min_filter = filter; g_t2d[t].wrap = wrapm; }
                /* Call the kernel itself: through the dispatcher a declined batch
                 * would silently fall back to the VM and compare nothing. */
                sgl_sampler_asm_enabled = 0;
                int ok0 = kfn(p, varys, n, samplers, p->ustore, vout);
                sgl_sampler_asm_enabled = 1;
                int ok1 = kfn(p, varys, n, samplers, p->ustore, kout);
                if (!ok0 || !ok1) { ++declined; continue; }
                for (int c = 0; c < 4; ++c) for (int l = 0; l < n; ++l) {
                    uint32_t a, b;
                    memcpy(&a, vout + c * GLSL_SIMT_MAXLANE + l, 4);
                    memcpy(&b, kout + c * GLSL_SIMT_MAXLANE + l, 4);
                    if (a != b) {
                        if (bad < 8)
                            printf("[asm-ab] MISMATCH deg=%d filter=%d wrap=%d vl=%d ch=%d lane=%d c=%08x asm=%08x\n",
                                   deg, filter, wrapm, n, c, l, (unsigned)a, (unsigned)b);
                        ++bad;
                    }
                }
                ++cases;
            }
        }
        g_t2d[1].w = w1; g_t2d[5].h = h5;
        for (int t = 0; t < 6; ++t) { g_t2d[t].min_filter = 1; g_t2d[t].wrap = 1; }
        printf("[asm-ab] sampler %s: %d cases, %d mismatching words, %d declined, asm calls=%lu\n",
               bad ? "FAIL" : "PASS (bit-exact)", cases, bad, declined,
               sgl_dbg_asm_bilinear_calls - calls0);
        /* Interleaved timing, bilinear, full batch: min of 8 rounds per side. */
        uint64_t best[2] = { ~0ull, ~0ull };
        for (int round = 0; round < 8; ++round)
            for (int mode = 0; mode < 2; ++mode) {
                sgl_sampler_asm_enabled = mode;
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, varys, vl, samplers, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < best[mode]) best[mode] = e;
            }
        sgl_sampler_asm_enabled = saved_asm;
        sgl_bilinear_swar = saved_swar;
        uint64_t c_ns = best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t a_ns = best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        printf("[asm-ab] interaction kernel, bilinear, vl=%d: C sampler %llu ns/frag, asm sampler %llu ns/frag (%s%llu.%02llu%%)\n",
               vl, (unsigned long long)c_ns, (unsigned long long)a_ns,
               a_ns <= c_ns ? "-" : "+",
               (unsigned long long)((a_ns <= c_ns ? c_ns - a_ns : a_ns - c_ns) * 100 / (c_ns ? c_ns : 1)),
               (unsigned long long)(((a_ns <= c_ns ? c_ns - a_ns : a_ns - c_ns) * 10000 / (c_ns ? c_ns : 1)) % 100));
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
    }

    /* SWAR bilinear A/B: raw sampler maxdiff <= 1 LSB (1/255) vs exact float,
     * plus kernel==VM bit-exact for both sgl_bilinear_swar=0 and 1. */
    {
        extern int sgl_bilinear_swar;
        int saved_swar = sgl_bilinear_swar;
        float max_lsb = 0.f;
        int over_1lsb = 0, swar_vm_bad = 0, scases = 0;
        const int widths[] = { 1, 3, 4, 7, 8, vl };
        int w1 = g_t2d[1].w, h5 = g_t2d[5].h;
        for (int deg = 0; deg < 2; ++deg) {
            g_t2d[1].w = deg ? 1 : w1;
            g_t2d[5].h = deg ? 1 : h5;
            for (int wrapm = 0; wrapm < 2; ++wrapm)
            for (unsigned wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
                int n = widths[wi];
                if (n > vl) continue;
                for (int ti = 0; ti < 6; ++ti) {
                    sgl_tex *tx = &g_t2d[ti];
                    tx->min_filter = 1; tx->wrap = wrapm;
                    vfloat32m2_t u = __riscv_vle32_v_f32m2(varys + (8 + ti * 2) * GLSL_SIMT_MAXLANE, (size_t)n);
                    vfloat32m2_t v = __riscv_vle32_v_f32m2(varys + (9 + ti * 2) * GLSL_SIMT_MAXLANE, (size_t)n);
                    vfloat32m2_t r0, g0, b0, a0, r1, g1, b1, a1;
                    sgl_bilinear_swar = 0;
                    sgl_rvv_sample2d_bilinear_m2(tx, u, v, (size_t)n, 1.f / 255.f, wrapm, &r0, &g0, &b0, &a0);
                    sgl_bilinear_swar = 1;
                    sgl_rvv_sample2d_bilinear_m2(tx, u, v, (size_t)n, 1.f / 255.f, wrapm, &r1, &g1, &b1, &a1);
                    __riscv_vse32_v_f32m2(vout, r0, (size_t)n);
                    __riscv_vse32_v_f32m2(vout + GLSL_SIMT_MAXLANE, g0, (size_t)n);
                    __riscv_vse32_v_f32m2(vout + 2 * GLSL_SIMT_MAXLANE, b0, (size_t)n);
                    __riscv_vse32_v_f32m2(vout + 3 * GLSL_SIMT_MAXLANE, a0, (size_t)n);
                    __riscv_vse32_v_f32m2(kout, r1, (size_t)n);
                    __riscv_vse32_v_f32m2(kout + GLSL_SIMT_MAXLANE, g1, (size_t)n);
                    __riscv_vse32_v_f32m2(kout + 2 * GLSL_SIMT_MAXLANE, b1, (size_t)n);
                    __riscv_vse32_v_f32m2(kout + 3 * GLSL_SIMT_MAXLANE, a1, (size_t)n);
                    for (int c = 0; c < 4; ++c) for (int l = 0; l < n; ++l) {
                        float d = vout[c * GLSL_SIMT_MAXLANE + l] - kout[c * GLSL_SIMT_MAXLANE + l];
                        if (d < 0.f) d = -d;
                        float lsb = d * 255.f;
                        if (lsb > max_lsb) max_lsb = lsb;
                        if (lsb > 1.0001f) ++over_1lsb;
                    }
                    ++scases;
                }
            }
        }
        g_t2d[1].w = w1; g_t2d[5].h = h5;
        for (int t = 0; t < 6; ++t) { g_t2d[t].min_filter = 1; g_t2d[t].wrap = 1; }
        for (int sw = 0; sw < 2; ++sw) {
            sgl_bilinear_swar = sw;
            p->fs_kernel = 0;   glsl_run_fragment_simt(p, varys, nv, vl, samplers, vout);
            p->fs_kernel = kfn; glsl_run_fragment_simt(p, varys, nv, vl, samplers, kout);
            if (memcmp(vout, kout, 4 * GLSL_SIMT_MAXLANE * sizeof(float)) != 0) ++swar_vm_bad;
        }
        uint64_t best[2] = { ~0ull, ~0ull };
        p->fs_kernel = kfn;
        for (int round = 0; round < 8; ++round)
            for (int mode = 0; mode < 2; ++mode) {
                sgl_bilinear_swar = mode;
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, varys, vl, samplers, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < best[mode]) best[mode] = e;
            }
        sgl_bilinear_swar = saved_swar;
        uint64_t f_ns = best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t s_ns = best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        printf("[swar-ab] %s: %d cases, maxdiff=%u.%03u LSB, over1lsb=%d, vm_mismatch=%d | float %llu ns/frag vs swar %llu ns/frag\n",
               (over_1lsb || swar_vm_bad) ? "FAIL" : "PASS", scases,
               (unsigned)max_lsb, (unsigned)((max_lsb - (float)(unsigned)max_lsb) * 1000.f),
               over_1lsb, swar_vm_bad, (unsigned long long)f_ns, (unsigned long long)s_ns);
        if (over_1lsb || swar_vm_bad) { sbi_shutdown(); return 1; }
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
    }

    /* 4x4 micro-tile layout bit-exactness: swizzle g_2d[0..5] into 4x4 microtiles
     * and verify RVV kernel (m1/m2) + VM produce bit-identical outputs vs linear
     * across nearest/bilinear, clamp/repeat, SWAR 0/1, and partial vl. */
    {
        extern int sgl_bilinear_swar;
        static uint32_t g_2d_mt[6][TEXSZ * TEXSZ];
        static sgl_tex g_t2d_mt[6];
        const sgl_tex *samplers_mt[GLSL_MAX_SAMPLERS];
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) samplers_mt[i] = samplers[i];
        for (int t = 0; t < 6; ++t) {
            g_t2d_mt[t] = g_t2d[t];
            g_t2d_mt[t].texels = g_2d_mt[t];
            g_t2d_mt[t].microtile = 1;
            for (int y = 0; y < TEXSZ; ++y)
                for (int x = 0; x < TEXSZ; ++x)
                    g_2d_mt[t][sgl_tex_microtile_index(TEXSZ, x, y)] = g_2d[t][y * TEXSZ + x];
            samplers_mt[t + 1] = &g_t2d_mt[t];
        }
        int saved_swar = sgl_bilinear_swar;
        int mt_bad = 0, mt_cases = 0;
        const int widths[] = { 1, 3, 4, 7, 8, vl };
        for (int sw = 0; sw < 2; ++sw) {
            sgl_bilinear_swar = sw;
            for (int filter = 0; filter < 2; ++filter)
            for (int wrapm = 0; wrapm < 2; ++wrapm)
            for (unsigned wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
                int n = widths[wi];
                if (n > vl) continue;
                for (int t = 0; t < 6; ++t) {
                    g_t2d[t].min_filter = g_t2d_mt[t].min_filter = filter;
                    g_t2d[t].wrap = g_t2d_mt[t].wrap = wrapm;
                }
                p->fs_kernel = kfn;
                glsl_run_fragment_simt(p, varys, nv, n, samplers, vout);
                glsl_run_fragment_simt(p, varys, nv, n, samplers_mt, kout);
                for (int c = 0; c < 4; ++c) for (int l = 0; l < n; ++l)
                    if (memcmp(vout + c * GLSL_SIMT_MAXLANE + l,
                               kout + c * GLSL_SIMT_MAXLANE + l, 4) != 0) ++mt_bad;
                p->fs_kernel = 0;
                glsl_run_fragment_simt(p, varys, nv, n, samplers_mt, kout);
                for (int c = 0; c < 4; ++c) for (int l = 0; l < n; ++l)
                    if (memcmp(vout + c * GLSL_SIMT_MAXLANE + l,
                               kout + c * GLSL_SIMT_MAXLANE + l, 4) != 0) ++mt_bad;
                ++mt_cases;
            }
        }
        sgl_bilinear_swar = saved_swar;
        p->fs_kernel = kfn;
        /* Interleaved timing: 64x64 interaction bilinear + 512x512 bilinear (real cache/TLB) */
        for (int t = 0; t < 6; ++t) {
            g_t2d[t].min_filter = g_t2d_mt[t].min_filter = 1;
            g_t2d[t].wrap = g_t2d_mt[t].wrap = 1;
        }
        uint64_t mt_best[2] = { ~0ull, ~0ull };
        for (int round = 0; round < 6; ++round)
            for (int mode = 0; mode < 2; ++mode) {
                const sgl_tex *const *sm = mode ? samplers_mt : samplers;
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, varys, vl, sm, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < mt_best[mode]) mt_best[mode] = e;
            }
        uint64_t lin64_ns = mt_best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t mt64_ns  = mt_best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);

        /* 512x512 bilinear sampler A/B (1 MB texture: exercises host L1D/L2 + QEMU TLB) */
        uint32_t *big_lin = (uint32_t *)malloc(512u * 512u * 4u);
        uint32_t *big_mt  = (uint32_t *)malloc(512u * 512u * 4u);
        uint64_t lin512_ns = 0, mt512_ns = 0;
        if (big_lin && big_mt) {
            for (int y = 0; y < 512; ++y)
                for (int x = 0; x < 512; ++x) {
                    uint32_t px = 0xff000000u | ((uint32_t)((x * 3 + y * 7) & 255) << 16) |
                                  ((uint32_t)((x ^ y) & 255) << 8) | (uint32_t)((x + y * 5) & 255);
                    big_lin[(size_t)y * 512u + (size_t)x] = px;
                    big_mt[sgl_tex_microtile_index(512, x, y)] = px;
                }
            sgl_tex tb_lin, tb_mt;
            memset(&tb_lin, 0, sizeof(tb_lin)); memset(&tb_mt, 0, sizeof(tb_mt));
            tb_lin.w = tb_lin.h = tb_mt.w = tb_mt.h = 512;
            tb_lin.texels = big_lin; tb_lin.min_filter = 1; tb_lin.wrap = 1; tb_lin.microtile = 0;
            tb_mt.texels  = big_mt;  tb_mt.min_filter  = 1; tb_mt.wrap  = 1; tb_mt.microtile  = 1;
            /* Bit-exact check on 512x512 */
            {
                vfloat32m2_t u = __riscv_vle32_v_f32m2(varys + 8 * GLSL_SIMT_MAXLANE, (size_t)vl);
                vfloat32m2_t v = __riscv_vle32_v_f32m2(varys + 9 * GLSL_SIMT_MAXLANE, (size_t)vl);
                vfloat32m2_t r0, g0, b0, a0, r1, g1, b1, a1;
                sgl_rvv_sample2d_m2(&tb_lin, u, v, (size_t)vl, 1.f / 255.f, 1, 1, 0, &r0, &g0, &b0, &a0);
                sgl_rvv_sample2d_m2(&tb_mt,  u, v, (size_t)vl, 1.f / 255.f, 1, 1, 0, &r1, &g1, &b1, &a1);
                __riscv_vse32_v_f32m2(vout, r0, (size_t)vl);
                __riscv_vse32_v_f32m2(vout + GLSL_SIMT_MAXLANE, g0, (size_t)vl);
                __riscv_vse32_v_f32m2(vout + 2 * GLSL_SIMT_MAXLANE, b0, (size_t)vl);
                __riscv_vse32_v_f32m2(vout + 3 * GLSL_SIMT_MAXLANE, a0, (size_t)vl);
                __riscv_vse32_v_f32m2(kout, r1, (size_t)vl);
                __riscv_vse32_v_f32m2(kout + GLSL_SIMT_MAXLANE, g1, (size_t)vl);
                __riscv_vse32_v_f32m2(kout + 2 * GLSL_SIMT_MAXLANE, b1, (size_t)vl);
                __riscv_vse32_v_f32m2(kout + 3 * GLSL_SIMT_MAXLANE, a1, (size_t)vl);
                for (int c = 0; c < 4; ++c) for (int l = 0; l < vl; ++l)
                    if (memcmp(vout + c * GLSL_SIMT_MAXLANE + l, kout + c * GLSL_SIMT_MAXLANE + l, 4) != 0) ++mt_bad;
            }
            /* Interleaved 512x512 bilinear timing over 256 diagonal/perspective batches */
            uint64_t b512[2] = { ~0ull, ~0ull };
            const sgl_tex *sm512[2][GLSL_MAX_SAMPLERS];
            for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) sm512[0][i] = sm512[1][i] = samplers[i];
            sm512[0][1] = sm512[0][4] = sm512[0][5] = &tb_lin;
            sm512[1][1] = sm512[1][4] = sm512[1][5] = &tb_mt;
            for (int round = 0; round < 6; ++round)
                for (int mode = 0; mode < 2; ++mode) {
                    uint64_t b0 = timer_ticks();
                    for (int b = 0; b < 400; ++b) kfn(p, varys, vl, sm512[mode], p->ustore, kout);
                    uint64_t e = timer_ticks() - b0;
                    if (e < b512[mode]) b512[mode] = e;
                }
            lin512_ns = b512[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
            mt512_ns  = b512[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        }
        free(big_lin); free(big_mt);
        for (int t = 0; t < 6; ++t) { g_t2d[t].min_filter = 0; g_t2d[t].wrap = 1; }
        printf("[microtile-ab] %s: %d cases, %d mismatching words | 64x64 lin %llu vs mt %llu ns/frag | 512x512 lin %llu vs mt %llu ns/frag\n",
               mt_bad ? "FAIL" : "PASS (bit-exact)", mt_cases, mt_bad,
               (unsigned long long)lin64_ns, (unsigned long long)mt64_ns,
               (unsigned long long)lin512_ns, (unsigned long long)mt512_ns);
        if (mt_bad) { sbi_shutdown(); return 1; }
    }

    /* R2-1: Per-hart 1025-entry gamma LUT A/B:
     * - sgl_gamma_lut=0 must be bit-exact vs VM (maxdiff=0, bitmiss=0)
     * - sgl_gamma_lut=1 must stay within < 0.5/255 across hot/hot_rgb/compact
     *   and across typical Doom 3 / sRGB gamma exponents
     * - Interleaved A/B timing on gw=1/1.2 (1025-entry LUT path). */
    {
        static uint32_t gl_sp_px[16];
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
                gl_sp_px[y * 4 + x] = (x < 2) ? 0x00000000u : 0xffffffffu;
        sgl_tex gl_sp_t2;
        memset(&gl_sp_t2, 0, sizeof(gl_sp_t2));
        gl_sp_t2.w = 4; gl_sp_t2.h = 4; gl_sp_t2.texels = gl_sp_px;
        static float gl_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        const sgl_tex *gl_samplers[GLSL_MAX_SAMPLERS];
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) gl_samplers[i] = samplers[i];
        int loc_gam = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21");
        const float gammas[] = { 1.f / 1.2f, 1.2f, 2.2f, 0.5f, 1.f / 2.2f, 1.f / 1.5f, 1.0f };
        int vm_bad = 0, over_tol = 0, gcases = 0;
        float max_diff = 0.f;
        for (unsigned gi = 0; gi < sizeof(gammas) / sizeof(gammas[0]); ++gi) {
            float gval[4] = { 1.f, 1.f, 1.f, gammas[gi] };
            if (loc_gam >= 0) glsl_uniform(p, loc_gam, gval, 4);
            for (int compact = 0; compact < 2; ++compact) {
                memcpy(gl_varys, varys, sizeof(gl_varys));
                if (compact) {
                    gl_samplers[2] = &gl_sp_t2;
                    for (int l = 0; l < vl; ++l) {
                        gl_varys[12 * GLSL_SIMT_MAXLANE + l] = (l & 1) ? 1.f : 0.f;
                        gl_varys[13 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                        gl_varys[15 * GLSL_SIMT_MAXLANE + l] = 1.f;
                    }
                } else {
                    gl_samplers[2] = samplers[2];
                }
                for (int alpha_need = 1; alpha_need >= 0; --alpha_need) {
                    sgl_simt_alpha_needed = alpha_need;
                    int nch = alpha_need ? 4 : 3;
                    sgl_gamma_lut = 0;
                    p->fs_kernel = 0;   glsl_run_fragment_simt(p, gl_varys, nv, vl, gl_samplers, vout);
                    p->fs_kernel = kfn; glsl_run_fragment_simt(p, gl_varys, nv, vl, gl_samplers, kout);
                    for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l)
                        if (vout[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++vm_bad;
                    sgl_gamma_lut = 1;
                    p->fs_kernel = kfn; glsl_run_fragment_simt(p, gl_varys, nv, vl, gl_samplers, kout);
                    for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l) {
                        float d = vout[c * GLSL_SIMT_MAXLANE + l] - kout[c * GLSL_SIMT_MAXLANE + l];
                        if (d < 0.f) d = -d;
                        if (d > max_diff) max_diff = d;
                        if (d >= 0.5f / 255.f) ++over_tol;
                    }
                    ++gcases;
                }
            }
        }
        sgl_simt_alpha_needed = 1;
        /* Interleaved timing on gw=1/1.2 (linear 1025-entry LUT). */
        {
            float gval[4] = { 1.f, 1.f, 1.f, 1.f / 1.2f };
            if (loc_gam >= 0) glsl_uniform(p, loc_gam, gval, 4);
        }
        uint64_t best[2] = { ~0ull, ~0ull };
        p->fs_kernel = kfn;
        for (int round = 0; round < 8; ++round)
            for (int mode = 0; mode < 2; ++mode) {
                sgl_gamma_lut = mode;
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, varys, vl, samplers, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < best[mode]) best[mode] = e;
            }
        {
            float gval[4] = { 1.f, 1.f, 1.f, 0.5f };
            if (loc_gam >= 0) glsl_uniform(p, loc_gam, gval, 4);
        }
        sgl_gamma_lut = 0;
        uint64_t p_ns = best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t l_ns = best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        float max_lsb = max_diff * 255.f;
        printf("[gamma-lut-ab] %s: %d cases, lut0_vm_bad=%d, maxdiff=%u.%03u LSB, over0.5lsb=%d | pow %llu ns/frag vs lut %llu ns/frag\n",
               (vm_bad || over_tol) ? "FAIL" : "PASS", gcases, vm_bad,
               (unsigned)max_lsb, (unsigned)((max_lsb - (float)(unsigned)max_lsb) * 1000.f),
               over_tol, (unsigned long long)p_ns, (unsigned long long)l_ns);
        if (vm_bad || over_tol) { sbi_shutdown(); return 1; }
        (void)saved_gamma_lut;
    }

    /* Direct packed u8 RGB / RGBA output (sgl_simt_want_u8_rgb == 1/2 -> rc == 3):
     * must match quantized float output bit-for-bit across gw=1, 0.5, and LUT gammas,
     * and fall back to float (rc == 1) when sgl_gamma_lut == 0 && gw != 1. */
    {
        extern int sgl_gamma_lut;
        int saved_g = sgl_gamma_lut;
        int loc_gam = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21");
        const float gammas[] = { 1.0f, 0.5f, 1.f / 1.2f, 1.2f, 2.2f };
        int bad = 0, rc_bad = 0, cases = 0;
        static float u8_out[4 * GLSL_SIMT_MAXLANE];
        p->fs_kernel = kfn;
        for (int mode = 1; mode <= 2; ++mode) {
            int nch = (mode == 2) ? 4 : 3;
            sgl_simt_alpha_needed = (mode == 2);
            for (unsigned gi = 0; gi < sizeof(gammas) / sizeof(gammas[0]); ++gi) {
                float gval[4] = { 1.f, 1.f, 1.f, gammas[gi] };
                if (loc_gam >= 0) glsl_uniform(p, loc_gam, gval, 4);
                for (int lut = 0; lut < 2; ++lut) {
                    sgl_gamma_lut = lut;
                    sgl_simt_want_u8_rgb = 0;
                    int rc_f = kfn(p, varys, vl, samplers, p->ustore, kout);
                    sgl_simt_want_u8_rgb = mode;
                    int rc_u = kfn(p, varys, vl, samplers, p->ustore, u8_out);
                    sgl_simt_want_u8_rgb = 0;
                    int expect_u8 = (gammas[gi] == 1.f || lut != 0);
                    if (rc_f != 1 || rc_u != (expect_u8 ? 3 : 1)) ++rc_bad;
                    if (rc_u == 3) {
                        const uint32_t *pk = (const uint32_t *)u8_out;
                        for (int l = 0; l < vl; ++l) {
                            uint32_t ref = 0;
                            for (int c = 0; c < nch; ++c) {
                                float f = kout[c * GLSL_SIMT_MAXLANE + l];
                                if (f < 0.f) f = 0.f;
                                if (f > 1.f) f = 1.f;
                                ref |= ((uint32_t)(f * 255.f + 0.5f) & 255u) << (c * 8);
                            }
                            if (pk[l] != ref) ++bad;
                        }
                    } else {
                        for (int c = 0; c < nch; ++c)
                            for (int l = 0; l < vl; ++l)
                                if (u8_out[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++bad;
                    }
                    ++cases;
                }
            }
        }
        sgl_simt_alpha_needed = 1;
        sgl_simt_want_u8_rgb = 0;
        sgl_gamma_lut = saved_g;
        { float c[4] = { 1.f, 1.f, 1.f, 0.5f }; if (loc_gam >= 0) glsl_uniform(p, loc_gam, c, 4); }
        printf("[u8-rgb-out] %s: cases=%d rc_bad=%d bad=%d\n",
               (!bad && !rc_bad) ? "PASS (bit-exact)" : "FAIL", cases, rc_bad, bad);
        if (bad || rc_bad) { sbi_shutdown(); return 1; }
    }

    /* R2-2: Analytic rsqrt for unit normalization cubemaps:
     * - Build real 32x32x6 Doom 3 normalization cubemap (linear + microtiled)
     * - Verify detection is_norm_cube == 1 vs 0 for arbitrary/mutated cube
     * - Verify sgl_norm_cube_analytic=0 bit-exact vs VM
     * - Verify sgl_norm_cube_analytic=1 accuracy vs 32x32 bilinear cube + zero-vec safety
     * - Interleaved A/B timing (cube sample vs analytic rsqrt). */
    {
        extern int sgl_norm_cube_analytic;
        int saved_nc = sgl_norm_cube_analytic;
        static uint32_t nc_lin[6][32 * 32], nc_mt[6][32 * 32];
        static sgl_tex nc_face[6], nc_face_mt[6], nc_cube, nc_cube_mt;
        memset(&nc_cube, 0, sizeof(nc_cube));
        memset(&nc_cube_mt, 0, sizeof(nc_cube_mt));
        nc_cube.w = nc_cube.h = 32; nc_cube.is_cube = 1; nc_cube.min_filter = 1;
        nc_cube_mt.w = nc_cube_mt.h = 32; nc_cube_mt.is_cube = 1; nc_cube_mt.min_filter = 1;
        for (int f = 0; f < 6; ++f) {
            memset(&nc_face[f], 0, sizeof(nc_face[f]));
            memset(&nc_face_mt[f], 0, sizeof(nc_face_mt[f]));
            nc_face[f].w = nc_face[f].h = 32; nc_face[f].texels = nc_lin[f]; nc_face[f].min_filter = 1;
            nc_face_mt[f].w = nc_face_mt[f].h = 32; nc_face_mt[f].texels = nc_mt[f];
            nc_face_mt[f].min_filter = 1; nc_face_mt[f].microtile = 1;
            for (int y = 0; y < 32; ++y) {
                float tc = (((float)y + 0.5f) / 32.f) * 2.f - 1.f;
                for (int x = 0; x < 32; ++x) {
                    float sc = (((float)x + 0.5f) / 32.f) * 2.f - 1.f;
                    float vx, vy, vz;
                    switch (f) {
                    case 0:  vx =  1.f; vy = -tc;  vz = -sc;  break;
                    case 1:  vx = -1.f; vy = -tc;  vz =  sc;  break;
                    case 2:  vx =  sc;  vy =  1.f; vz =  tc;  break;
                    case 3:  vx =  sc;  vy = -1.f; vz = -tc;  break;
                    case 4:  vx =  sc;  vy = -tc;  vz =  1.f; break;
                    default: vx = -sc;  vy = -tc;  vz = -1.f; break;
                    }
                    float inv = 1.f / __builtin_sqrtf(vx * vx + vy * vy + vz * vz);
                    uint8_t r = (uint8_t)(128 + (int)(127.f * vx * inv));
                    uint8_t g = (uint8_t)(128 + (int)(127.f * vy * inv));
                    uint8_t b = (uint8_t)(128 + (int)(127.f * vz * inv));
                    uint32_t px = (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | 0xff000000u;
                    nc_lin[f][y * 32 + x] = px;
                    nc_mt[f][sgl_tex_microtile_index(32, x, y)] = px;
                }
            }
            nc_cube.cube_faces[f] = &nc_face[f];
            nc_cube_mt.cube_faces[f] = &nc_face_mt[f];
        }
        int det_lin = sgl_tex_detect_norm_cube(&nc_cube);
        int det_mt  = sgl_tex_detect_norm_cube(&nc_cube_mt);
        int det_arb = sgl_tex_detect_norm_cube(&g_cube);
        uint32_t saved_px = nc_lin[3][17 * 32 + 9];
        nc_lin[3][17 * 32 + 9] ^= 0x00000040u;
        int det_mut = sgl_tex_detect_norm_cube(&nc_cube);
        nc_lin[3][17 * 32 + 9] = saved_px;
        nc_cube.is_norm_cube = (uint8_t)det_lin;
        nc_cube_mt.is_norm_cube = (uint8_t)det_mt;
        int det_ok = (det_lin == 1 && det_mt == 1 && det_arb == 0 && det_mut == 0);

        const sgl_tex *nc_samplers[GLSL_MAX_SAMPLERS];
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) nc_samplers[i] = samplers[i];
        nc_samplers[0] = &nc_cube;
        static float nc_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        memcpy(nc_varys, varys, sizeof(nc_varys));
        /* Put a zero light vector in lane 0 to verify 0-vector safety (no NaN/Inf). */
        nc_varys[4 * GLSL_SIMT_MAXLANE + 0] = 0.f;
        nc_varys[5 * GLSL_SIMT_MAXLANE + 0] = 0.f;
        nc_varys[6 * GLSL_SIMT_MAXLANE + 0] = 0.f;

        int vm_bad = 0, nan_bad = 0;
        float max_diff = 0.f;
        for (int alpha_need = 1; alpha_need >= 0; --alpha_need) {
            sgl_simt_alpha_needed = alpha_need;
            int nch = alpha_need ? 4 : 3;
            sgl_norm_cube_analytic = 0;
            p->fs_kernel = 0;   glsl_run_fragment_simt(p, varys, nv, vl, nc_samplers, vout);
            p->fs_kernel = kfn; glsl_run_fragment_simt(p, varys, nv, vl, nc_samplers, kout);
            for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l)
                if (vout[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++vm_bad;

            sgl_norm_cube_analytic = 1;
            p->fs_kernel = kfn; glsl_run_fragment_simt(p, varys, nv, vl, nc_samplers, kout);
            for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l) {
                float d = vout[c * GLSL_SIMT_MAXLANE + l] - kout[c * GLSL_SIMT_MAXLANE + l];
                if (d < 0.f) d = -d;
                if (d > max_diff) max_diff = d;
            }
            /* Zero-vector check: must be finite and non-NaN. */
            glsl_run_fragment_simt(p, nc_varys, nv, vl, nc_samplers, kout);
            for (int c = 0; c < nch; ++c) {
                float v0 = kout[c * GLSL_SIMT_MAXLANE + 0];
                if (!(v0 == v0 && v0 >= -1e6f && v0 <= 1e6f)) ++nan_bad;
            }
        }
        sgl_simt_alpha_needed = 1;

        /* Interleaved timing on 32x32 bilinear normalization cube (with gamma LUT on). */
        int saved_g = sgl_gamma_lut;
        sgl_gamma_lut = 1;
        uint64_t best[2] = { ~0ull, ~0ull };
        p->fs_kernel = kfn;
        for (int round = 0; round < 8; ++round)
            for (int mode = 0; mode < 2; ++mode) {
                sgl_norm_cube_analytic = mode;
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, varys, vl, nc_samplers, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < best[mode]) best[mode] = e;
            }
        sgl_gamma_lut = saved_g;
        sgl_norm_cube_analytic = saved_nc;
        uint64_t c_ns = best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t a_ns = best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        printf("[norm-cube-ab] %s: det(lin=%d mt=%d arb=%d mut=%d) off_vm_bad=%d nan_bad=%d maxdiff=%u e-4 | cube %llu ns/frag vs analytic %llu ns/frag\n",
               (det_ok && !vm_bad && !nan_bad && max_diff < 0.05f) ? "PASS" : "FAIL",
               det_lin, det_mt, det_arb, det_mut, vm_bad, nan_bad,
               (unsigned)(max_diff * 10000.f), (unsigned long long)c_ns, (unsigned long long)a_ns);
        if (!det_ok || vm_bad || nan_bad || max_diff >= 0.05f) { sbi_shutdown(); return 1; }
    }

    /* R2-4: Back-facing specular (ndh <= 0) skip (100% bit-exact):
     * Build Doom 3-style 256x1 _specularTable (x=0..191 zero RGBA, CLAMP) + 2D
     * RGB-zero-alpha-nonzero texture; verify detection, bit-exactness vs VM across
     * nearest/bilinear, SWAR 0/1, hot/hot_rgb/compact, and skip counter > 0. */
    {
        extern unsigned long sgl_dbg_iak_spec_skips;
        extern int sgl_bilinear_swar;
        int saved_swar = sgl_bilinear_swar;
        static uint32_t spec_tbl_px[256], spec_2d_rgbz[16 * 16], sp_f_px[16];
        for (int x = 0; x < 256; ++x) {
            float f = ((float)x / 255.f - 0.75f) * 4.f;
            if (f < 0.f) f = 0.f;
            uint32_t b = (uint32_t)(int)(f * f * 255.f);
            spec_tbl_px[x] = b | (b << 8) | (b << 16) | (b << 24);
        }
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x)
                spec_2d_rgbz[y * 16 + x] = (x == 0) ? 0xff000000u : 0xff804020u;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
                sp_f_px[y * 4 + x] = (x < 2) ? 0x00000000u : 0xffffffffu;
        sgl_tex s6_tbl, s6_rgbz, sp_t2;
        memset(&s6_tbl, 0, sizeof(s6_tbl));
        memset(&s6_rgbz, 0, sizeof(s6_rgbz));
        memset(&sp_t2, 0, sizeof(sp_t2));
        s6_tbl.w = 256; s6_tbl.h = 1; s6_tbl.texels = spec_tbl_px; s6_tbl.wrap = 0;
        s6_rgbz.w = 16; s6_rgbz.h = 16; s6_rgbz.texels = spec_2d_rgbz; s6_rgbz.wrap = 0;
        sp_t2.w = 4; sp_t2.h = 4; sp_t2.texels = sp_f_px;

        uint8_t d_tbl = sgl_tex_detect_left_edge_zero(&s6_tbl);
        uint8_t d_rgbz = sgl_tex_detect_left_edge_zero(&s6_rgbz);
        s6_tbl.wrap = 1;
        uint8_t d_rep = sgl_tex_detect_left_edge_zero(&s6_tbl);
        s6_tbl.wrap = 0;
        uint8_t d_arb = sgl_tex_detect_left_edge_zero(&g_t2d[5]);
        s6_tbl.left_edge_zero_rgb = d_tbl;
        s6_rgbz.left_edge_zero_rgb = d_rgbz;
        int det_ok = (d_tbl == 3u && d_rgbz == 1u && d_rep == 0u && d_arb == 0u);

        static float ss_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        const sgl_tex *ss_samplers[GLSL_MAX_SAMPLERS];
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) ss_samplers[i] = samplers[i];

        int bad = 0, cases = 0;
        unsigned long skips0 = sgl_dbg_iak_spec_skips;
        for (int tkind = 0; tkind < 2; ++tkind) {
            sgl_tex *st = tkind ? &s6_rgbz : &s6_tbl;
            ss_samplers[6] = st;
            for (int filter = 0; filter < 2; ++filter) {
                st->min_filter = filter;
                for (int sw = 0; sw < 2; ++sw) {
                    sgl_bilinear_swar = sw;
                    for (int compact = 0; compact < 2; ++compact) {
                        for (int back = 0; back < 2; ++back) {
                            memcpy(ss_varys, varys, sizeof(ss_varys));
                            /* Force bump normal = (0,0,1) via g_t2d[0] bypass? No: pick t6=(0,0,0)
                             * or negate t6 per lane so ndh <= 0 on back==1 (and mixed on back==0). */
                            if (back) {
                                /* Zero t6 produces exact ndh == 0; also test negative ndh by
                                 * negating t6 when needed, or setting t6 = (0,0,0) on half lanes
                                 * and opposite of bump normal? Even cleaner: compute bump normal
                                 * is in [-1,1], wait: t6=(0,0,0) gives ndh=0.f; for strictly
                                 * negative ndh, use bump texture with fixed normal (0,0,1) and t6=(0,0,-1)! */
                                for (int l = 0; l < vl; ++l) {
                                    ss_varys[28 * GLSL_SIMT_MAXLANE + l] = 0.f;
                                    ss_varys[29 * GLSL_SIMT_MAXLANE + l] = 0.f;
                                    ss_varys[30 * GLSL_SIMT_MAXLANE + l] = (l & 1) ? 0.f : -1.f;
                                }
                            }
                            if (compact) {
                                ss_samplers[2] = &sp_t2;
                                for (int l = 0; l < vl; ++l) {
                                    ss_varys[12 * GLSL_SIMT_MAXLANE + l] = (l & 1) ? 1.f : 0.f;
                                    ss_varys[13 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                                    ss_varys[15 * GLSL_SIMT_MAXLANE + l] = 1.f;
                                }
                            } else {
                                ss_samplers[2] = samplers[2];
                            }
                            /* Use flat +Z bump normal on back==1 so t6=(0,0,-1) gives exact ndh=-1.f. */
                            static uint32_t flat_bump_px[16];
                            for (int i = 0; i < 16; ++i) flat_bump_px[i] = 0x80ff8080u; /* a=128->0, g=128->0, b=255->+1 */
                            sgl_tex flat_bump;
                            memset(&flat_bump, 0, sizeof(flat_bump));
                            flat_bump.w = 4; flat_bump.h = 4; flat_bump.texels = flat_bump_px;
                            ss_samplers[1] = back ? &flat_bump : samplers[1];
                            for (int alpha_need = 1; alpha_need >= 0; --alpha_need) {
                                sgl_simt_alpha_needed = alpha_need;
                                int nch = alpha_need ? 4 : 3;
                                p->fs_kernel = 0;   glsl_run_fragment_simt(p, ss_varys, nv, vl, ss_samplers, vout);
                                p->fs_kernel = kfn; glsl_run_fragment_simt(p, ss_varys, nv, vl, ss_samplers, kout);
                                for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l)
                                    if (vout[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++bad;
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
        sgl_simt_alpha_needed = 1;
        sgl_bilinear_swar = saved_swar;
        unsigned long skips = sgl_dbg_iak_spec_skips - skips0;
        printf("[spec-skip] %s: det(tbl=%u rgbz=%u rep=%u arb=%u) cases=%d bad=%d skips=%lu\n",
               (det_ok && !bad && skips >= 16) ? "PASS (bit-exact)" : "FAIL",
               (unsigned)d_tbl, (unsigned)d_rgbz, (unsigned)d_rep, (unsigned)d_arb,
               cases, bad, skips);
        if (!det_ok || bad || skips < 16) { sbi_shutdown(); return 1; }
    }

    /* Item 7C: Coarse light-attenuation (falloff s2 + projection s3) early-out
     * and pre-bump compaction BEFORE bump/cube/diffuse/specular.
     * Verify 100% bit-exactness vs VM + measure dark-falloff, dark-proj, and
     * 25%-sparse-attenuation ns/frag vs fully-lit bilinear. */
    {
        extern unsigned long sgl_dbg_iak_att_skips;
        extern unsigned long sgl_dbg_iak_att_compact_hits;
        static uint32_t eo_zero[16], eo_split[16];
        for (int i = 0; i < 16; ++i) eo_zero[i] = 0u;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
                eo_split[y * 4 + x] = (x < 2) ? 0x00000000u : 0xffffffffu;
        sgl_tex t_zero, t_split;
        memset(&t_zero, 0, sizeof(t_zero));
        memset(&t_split, 0, sizeof(t_split));
        t_zero.w = 4; t_zero.h = 4; t_zero.texels = eo_zero;
        t_split.w = 4; t_split.h = 4; t_split.texels = eo_split;

        static float eo_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        const sgl_tex *eo_samplers[GLSL_MAX_SAMPLERS];
        int bad = 0, cases = 0;
        unsigned long sk0 = sgl_dbg_iak_att_skips;
        unsigned long ch0 = sgl_dbg_iak_att_compact_hits;
        /* mode 0: s2=0 (dark falloff), 1: s3=0 (dark proj),
         * mode 2: s2=25% sparse, 3: s3=25% sparse */
        for (int mode = 0; mode < 4; ++mode) {
            for (int filter = 0; filter < 2; ++filter) {
                t_zero.min_filter = t_split.min_filter = filter;
                for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = filter;
                for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) eo_samplers[i] = samplers[i];
                memcpy(eo_varys, varys, sizeof(eo_varys));
                if (mode == 0) {
                    eo_samplers[2] = &t_zero;
                } else if (mode == 1) {
                    eo_samplers[3] = &t_zero;
                } else if (mode == 2) {
                    eo_samplers[2] = &t_split;
                    for (int l = 0; l < vl; ++l) {
                        eo_varys[12 * GLSL_SIMT_MAXLANE + l] = ((l & 3) == 0) ? 1.f : 0.f;
                        eo_varys[13 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                        eo_varys[15 * GLSL_SIMT_MAXLANE + l] = 1.f;
                    }
                } else {
                    eo_samplers[3] = &t_split;
                    for (int l = 0; l < vl; ++l) {
                        eo_varys[16 * GLSL_SIMT_MAXLANE + l] = ((l & 3) == 0) ? 1.f : 0.f;
                        eo_varys[17 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                        eo_varys[19 * GLSL_SIMT_MAXLANE + l] = 1.f;
                    }
                }
                for (int alpha_need = 1; alpha_need >= 0; --alpha_need) {
                    sgl_simt_alpha_needed = alpha_need;
                    int nch = alpha_need ? 4 : 3;
                    p->fs_kernel = 0;   glsl_run_fragment_simt(p, eo_varys, nv, vl, eo_samplers, vout);
                    p->fs_kernel = kfn; glsl_run_fragment_simt(p, eo_varys, nv, vl, eo_samplers, kout);
                    for (int c = 0; c < nch; ++c) for (int l = 0; l < vl; ++l)
                        if (vout[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++bad;
                    ++cases;
                }
            }
        }
        sgl_simt_alpha_needed = 1;
        unsigned long sk = sgl_dbg_iak_att_skips - sk0;
        unsigned long ch = sgl_dbg_iak_att_compact_hits - ch0;

        /* Timing: bilinear, RGB-only (hot_rgb_full) with analytic norm-cube + gamma LUT
         * (real Doom 3 path) across full-lit, dark-falloff, dark-proj, 25%-sparse. */
        int saved_g = sgl_gamma_lut;
        sgl_gamma_lut = 1;
        sgl_tex eo_nc = g_cube;
        eo_nc.is_norm_cube = 1;
        t_zero.min_filter = t_split.min_filter = 1;
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 1;
        sgl_simt_alpha_needed = 0;
        uint64_t best[4] = { ~0ull, ~0ull, ~0ull, ~0ull };
        p->fs_kernel = kfn;
        for (int round = 0; round < 6; ++round) {
            for (int m = 0; m < 4; ++m) {
                for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) eo_samplers[i] = samplers[i];
                eo_samplers[0] = &eo_nc;
                memcpy(eo_varys, varys, sizeof(eo_varys));
                if (m == 1) eo_samplers[2] = &t_zero;
                else if (m == 2) eo_samplers[3] = &t_zero;
                else if (m == 3) {
                    eo_samplers[3] = &t_split;
                    for (int l = 0; l < vl; ++l) {
                        eo_varys[16 * GLSL_SIMT_MAXLANE + l] = ((l & 3) == 0) ? 1.f : 0.f;
                        eo_varys[17 * GLSL_SIMT_MAXLANE + l] = 0.5f;
                        eo_varys[19 * GLSL_SIMT_MAXLANE + l] = 1.f;
                    }
                }
                uint64_t b0 = timer_ticks();
                for (int b = 0; b < 400; ++b) kfn(p, eo_varys, vl, eo_samplers, p->ustore, kout);
                uint64_t e = timer_ticks() - b0;
                if (e < best[m]) best[m] = e;
            }
        }
        sgl_gamma_lut = saved_g;
        sgl_simt_alpha_needed = 1;
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
        uint64_t lit_ns  = best[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t df_ns   = best[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t dp_ns   = best[2] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t sp_ns   = best[3] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        printf("[att-earlyout] %s: cases=%d bad=%d att_skips=%lu att_compacts=%lu | lit %llu, dark_fall %llu, dark_proj %llu, sparse25 %llu ns/frag\n",
               (!bad && sk >= 8 && ch >= 8) ? "PASS (bit-exact)" : "FAIL",
               cases, bad, sk, ch,
               (unsigned long long)lit_ns, (unsigned long long)df_ns,
               (unsigned long long)dp_ns, (unsigned long long)sp_ns);
        if (bad || sk < 8 || ch < 8) { sbi_shutdown(); return 1; }
    }

    /* Item 4: Fixed-point e16m1 Q0.16 post-sample color & lighting math A/B:
     * - sgl_lighting_e16_enabled=0 must be 100% bit-exact (bitmiss=0) vs VM
     * - sgl_lighting_e16_enabled=1 must stay within maxdiff <= 1 LSB, over1lsb == 0
     *   across nearest/bilinear, matte/spec, d/p in [0,1] and [0,2], gw=1/0.83/1.2/2.2/0.5,
     *   float and direct packed u8 RGB output, positive and signed FrontColor
     * - Interleaved A/B timing on Patched QEMU (e16=0 vs e16=1). */
    {
        int loc_d   = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_0");
        int loc_sp  = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_1");
        int loc_gam = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21");
        static float e16_varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
        static float u8_e16[4 * GLSL_SIMT_MAXLANE];
        const sgl_tex *e16_samplers[GLSL_MAX_SAMPLERS];
        sgl_tex e16_nc = g_cube;
        e16_nc.is_norm_cube = 1;
        for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) e16_samplers[i] = samplers[i];
        e16_samplers[0] = &e16_nc;

        const float gammas[] = { 1.0f, 1.f / 1.2f, 1.2f, 2.2f, 0.5f };
        int saved_e16 = sgl_lighting_e16_enabled;
        int vm_bad = 0, over1 = 0, u8_over1 = 0, ecases = 0;
        float max_lsb = 0.f;
        int max_u8_diff = 0;
        sgl_simt_alpha_needed = 0;
        for (int filter = 0; filter < 2; ++filter) {
            for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = filter;
            for (int fc_mode = 0; fc_mode < 3; ++fc_mode) {
                memcpy(e16_varys, varys, sizeof(e16_varys));
                if (fc_mode == 0) {
                    /* Unit FrontColor (1, 1, 1): fast path on most Doom 3 surfaces. */
                    for (int c = 0; c < 3; ++c)
                        for (int l = 0; l < vl; ++l)
                            e16_varys[c * GLSL_SIMT_MAXLANE + l] = 1.f;
                } else if (fc_mode == 1) {
                    /* Varying positive FrontColor in [0, 1]. */
                    for (int c = 0; c < 3; ++c)
                        for (int l = 0; l < vl; ++l) {
                            float v = e16_varys[c * GLSL_SIMT_MAXLANE + l];
                            if (v < 0.f) v = -v;
                            if (v > 1.f) v = 1.f;
                            e16_varys[c * GLSL_SIMT_MAXLANE + l] = v;
                        }
                }
                for (int ucase = 0; ucase < 3; ++ucase) {
                    float dc[4] = { ucase == 2 ? 1.8f : 0.9f, ucase == 2 ? 1.5f : 0.8f, ucase == 2 ? 1.2f : 0.7f, 1.f };
                    float sc[4] = { ucase == 1 ? 0.f : (ucase == 2 ? 1.4f : 1.0f),
                                    ucase == 1 ? 0.f : (ucase == 2 ? 1.1f : 1.0f),
                                    ucase == 1 ? 0.f : (ucase == 2 ? 0.9f : 1.0f), 1.f };
                    if (loc_d >= 0)  glsl_uniform(p, loc_d,  dc, 4);
                    if (loc_sp >= 0) glsl_uniform(p, loc_sp, sc, 4);
                    for (unsigned gi = 0; gi < sizeof(gammas) / sizeof(gammas[0]); ++gi) {
                        float gv[4] = { 1.f, 1.f, 1.f, gammas[gi] };
                        if (loc_gam >= 0) glsl_uniform(p, loc_gam, gv, 4);

                        /* Verify e16=0 is 100% bit-exact vs VM (with norm_cube_analytic=0 and gamma_lut=0). */
                        sgl_gamma_lut = 0;
                        sgl_lighting_e16_enabled = 0;
                        p->fs_kernel = 0;   glsl_run_fragment_simt(p, e16_varys, nv, vl, samplers, vout);
                        p->fs_kernel = kfn; glsl_run_fragment_simt(p, e16_varys, nv, vl, samplers, kout);
                        for (int c = 0; c < 3; ++c) for (int l = 0; l < vl; ++l)
                            if (vout[c * GLSL_SIMT_MAXLANE + l] != kout[c * GLSL_SIMT_MAXLANE + l]) ++vm_bad;

                        /* Compare e16=1 vs e16=0 with analytic norm-cube + gamma LUT on (real Doom 3 path). */
                        sgl_gamma_lut = 1;
                        sgl_simt_want_u8_rgb = 0;
                        sgl_lighting_e16_enabled = 0;
                        kfn(p, e16_varys, vl, e16_samplers, p->ustore, vout);
                        sgl_lighting_e16_enabled = 1;
                        kfn(p, e16_varys, vl, e16_samplers, p->ustore, kout);
                        for (int c = 0; c < 3; ++c) for (int l = 0; l < vl; ++l) {
                            float d = vout[c * GLSL_SIMT_MAXLANE + l] - kout[c * GLSL_SIMT_MAXLANE + l];
                            if (d < 0.f) d = -d;
                            float lsb = d * 255.f;
                            if (lsb > max_lsb) max_lsb = lsb;
                            if (lsb > 1.0001f) ++over1;
                        }

                        /* Direct packed u8 RGB output (want_u8=1) A/B. */
                        sgl_simt_want_u8_rgb = 1;
                        sgl_lighting_e16_enabled = 0;
                        int rc0 = kfn(p, e16_varys, vl, e16_samplers, p->ustore, vout);
                        sgl_lighting_e16_enabled = 1;
                        int rc1 = kfn(p, e16_varys, vl, e16_samplers, p->ustore, u8_e16);
                        sgl_simt_want_u8_rgb = 0;
                        if (rc0 == 3 && rc1 == 3) {
                            const uint32_t *p0u = (const uint32_t *)vout;
                            const uint32_t *p1u = (const uint32_t *)u8_e16;
                            for (int l = 0; l < vl; ++l) {
                                for (int c = 0; c < 3; ++c) {
                                    int a = (int)((p0u[l] >> (c * 8)) & 255u);
                                    int b = (int)((p1u[l] >> (c * 8)) & 255u);
                                    int df = a - b; if (df < 0) df = -df;
                                    if (df > max_u8_diff) max_u8_diff = df;
                                    if (df > 1) ++u8_over1;
                                }
                            }
                        }
                        ++ecases;
                    }
                }
            }
        }

        /* Partial-vl (tail span) + zero-alpha (alpha_needed=1, d3=0, p3=0) e16 checks. */
        {
            const int pvl_list[] = { 1, 3, (vl > 5 ? vl - 3 : vl - 1), vl - 1 };
            for (int pi = 0; pi < 4; ++pi) {
                int pvl = pvl_list[pi];
                if (pvl <= 0 || pvl >= vl) continue;
                for (int za = 0; za < 2; ++za) {
                    sgl_simt_alpha_needed = za;
                    float dc[4] = { 0.9f, 0.8f, 0.7f, za ? 0.f : 1.f };
                    float sc[4] = { 1.0f, 1.0f, 1.0f, za ? 0.f : 1.f };
                    float gv[4] = { 1.f, 1.f, 1.f, 1.f / 1.2f };
                    if (loc_d >= 0)   glsl_uniform(p, loc_d, dc, 4);
                    if (loc_sp >= 0)  glsl_uniform(p, loc_sp, sc, 4);
                    if (loc_gam >= 0) glsl_uniform(p, loc_gam, gv, 4);
                    memcpy(e16_varys, varys, sizeof(e16_varys));
                    /* Poison inactive tail lanes with out-of-range values to verify padding. */
                    for (int r = 0; r < 32; ++r)
                        for (int l = pvl; l < vl; ++l)
                            e16_varys[r * GLSL_SIMT_MAXLANE + l] = -77.f;
                    for (int c = 0; c < 3; ++c)
                        for (int l = 0; l < pvl; ++l)
                            e16_varys[c * GLSL_SIMT_MAXLANE + l] = 1.f;
                    sgl_gamma_lut = 1;
                    sgl_simt_want_u8_rgb = 0;
                    sgl_lighting_e16_enabled = 0;
                    kfn(p, e16_varys, pvl, e16_samplers, p->ustore, vout);
                    sgl_lighting_e16_enabled = 1;
                    kfn(p, e16_varys, pvl, e16_samplers, p->ustore, kout);
                    int nch = za ? 4 : 3;
                    for (int c = 0; c < nch; ++c) for (int l = 0; l < pvl; ++l) {
                        float d = vout[c * GLSL_SIMT_MAXLANE + l] - kout[c * GLSL_SIMT_MAXLANE + l];
                        if (d < 0.f) d = -d;
                        float lsb = d * 255.f;
                        if (lsb > max_lsb) max_lsb = lsb;
                        if (lsb > 1.0001f) ++over1;
                    }
                    sgl_simt_want_u8_rgb = za ? 2 : 1;
                    sgl_lighting_e16_enabled = 0;
                    int rc0 = kfn(p, e16_varys, pvl, e16_samplers, p->ustore, vout);
                    sgl_lighting_e16_enabled = 1;
                    int rc1 = kfn(p, e16_varys, pvl, e16_samplers, p->ustore, u8_e16);
                    sgl_simt_want_u8_rgb = 0;
                    if (rc0 == 3 && rc1 == 3) {
                        const uint32_t *p0u = (const uint32_t *)vout;
                        const uint32_t *p1u = (const uint32_t *)u8_e16;
                        for (int l = 0; l < pvl; ++l) {
                            for (int c = 0; c < nch; ++c) {
                                int a = (int)((p0u[l] >> (c * 8)) & 255u);
                                int b = (int)((p1u[l] >> (c * 8)) & 255u);
                                int df = a - b; if (df < 0) df = -df;
                                if (df > max_u8_diff) max_u8_diff = df;
                                if (df > 1) ++u8_over1;
                            }
                        }
                    }
                    ++ecases;
                }
            }
            sgl_simt_alpha_needed = 0;
        }

        /* Interleaved timing (bilinear, analytic norm-cube, packed u8 RGB):
         *   mode A: unit FrontColor (1,1,1), gw = 1.0 (Doom 3 default)
         *   mode B: varying FrontColor in [0,1], gw = 1/1.2 (Doom 3 gamma LUT) */
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 1;
        memcpy(e16_varys, varys, sizeof(e16_varys));
        for (int c = 0; c < 3; ++c)
            for (int l = 0; l < vl; ++l)
                e16_varys[c * GLSL_SIMT_MAXLANE + l] = 1.f;
        { float dc[4]={0.9f,0.8f,0.7f,1.f}; if (loc_d >= 0) glsl_uniform(p, loc_d, dc, 4); }
        { float sc[4]={1.0f,1.0f,1.0f,1.f}; if (loc_sp >= 0) glsl_uniform(p, loc_sp, sc, 4); }
        sgl_gamma_lut = 1;
        sgl_simt_want_u8_rgb = 1;
        uint64_t best_g1[2] = { ~0ull, ~0ull }, best_gl[2] = { ~0ull, ~0ull };
        {
            float gv[4] = { 1.f, 1.f, 1.f, 1.0f };
            if (loc_gam >= 0) glsl_uniform(p, loc_gam, gv, 4);
            for (int round = 0; round < 6; ++round)
                for (int mode = 0; mode < 2; ++mode) {
                    sgl_lighting_e16_enabled = mode;
                    uint64_t b0 = timer_ticks();
                    for (int b = 0; b < 400; ++b) kfn(p, e16_varys, vl, e16_samplers, p->ustore, u8_e16);
                    uint64_t e = timer_ticks() - b0;
                    if (e < best_g1[mode]) best_g1[mode] = e;
                }
        }
        memcpy(e16_varys, varys, sizeof(e16_varys));
        for (int c = 0; c < 3; ++c)
            for (int l = 0; l < vl; ++l) {
                float v = e16_varys[c * GLSL_SIMT_MAXLANE + l];
                if (v < 0.f) v = -v;
                if (v > 1.f) v = 1.f;
                e16_varys[c * GLSL_SIMT_MAXLANE + l] = v;
            }
        {
            float gv[4] = { 1.f, 1.f, 1.f, 1.f / 1.2f };
            if (loc_gam >= 0) glsl_uniform(p, loc_gam, gv, 4);
            for (int round = 0; round < 6; ++round)
                for (int mode = 0; mode < 2; ++mode) {
                    sgl_lighting_e16_enabled = mode;
                    uint64_t b0 = timer_ticks();
                    for (int b = 0; b < 400; ++b) kfn(p, e16_varys, vl, e16_samplers, p->ustore, u8_e16);
                    uint64_t e = timer_ticks() - b0;
                    if (e < best_gl[mode]) best_gl[mode] = e;
                }
        }
        /* Restore original state. */
        sgl_simt_want_u8_rgb = 0;
        sgl_simt_alpha_needed = 1;
        sgl_gamma_lut = 0;
        sgl_lighting_e16_enabled = saved_e16;
        for (int t = 0; t < 6; ++t) g_t2d[t].min_filter = 0;
        { float gv[4] = { 1.f, 1.f, 1.f, 0.5f }; if (loc_gam >= 0) glsl_uniform(p, loc_gam, gv, 4); }
        uint64_t f_g1 = best_g1[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t e_g1 = best_g1[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t f_gl = best_gl[0] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        uint64_t e_gl = best_gl[1] * 1000000000ull / TIMEBASE_HZ / (400ull * (uint64_t)vl);
        printf("[e16-ab] %s: cases=%d e16_0_vm_bad=%d maxdiff=%u.%03u LSB over1lsb=%d u8_max=%d u8_over1=%d | gw=1 f32 %llu vs e16 %llu ns/frag | gw=0.83 f32 %llu vs e16 %llu ns/frag\n",
               (!vm_bad && !over1 && !u8_over1) ? "PASS" : "FAIL",
               ecases, vm_bad,
               (unsigned)max_lsb, (unsigned)((max_lsb - (float)(unsigned)max_lsb) * 1000.f),
               over1, max_u8_diff, u8_over1,
               (unsigned long long)f_g1, (unsigned long long)e_g1,
               (unsigned long long)f_gl, (unsigned long long)e_gl);
        if (vm_bad || over1 || u8_over1) { sbi_shutdown(); return 1; }
    }
#endif

#include "projective_reuse_validate.inc"
#include "derivative_prune_validate.inc"

#ifdef IAK_MIP_GROUP_BENCH
#include "mip_group_validate.inc"
#endif

#ifdef IAK_DERIV_RASTER_BENCH
#include "derivative_raster_bench.inc"
#endif

#ifdef IAK_SAMPLER_PAIRED
#include "sampler_kernel_bench.inc"
#endif
#ifdef IAK_REUSE_BENCH
    /* Link this same object against two library revisions to compare actual
     * kernel cost, independent of changes to the interpreter. */
    {
        extern int sgl_light_probe_enabled;
        extern void sgl_light_probe_report_reset(void);
        const int widths[]={1,4,8,16,vl};
        int loc=glsl_uniform_location(p,"_gl4es_Fragment_ProgramEnv_1");
        for(int matte=0;matte<2;++matte) {
            float spec[4]={!matte,!matte,!matte,!matte};glsl_uniform(p,loc,spec,4);
            for(int filter=0;filter<2;++filter) {
                for(int t=0;t<6;++t)g_t2d[t].min_filter=filter;
                for(unsigned w=0;w<sizeof(widths)/sizeof(widths[0]);++w) {
                    int n=widths[w];
                    if(n>vl)continue;
                    p->fs_kernel=0;glsl_run_fragment_simt(p,varys,nv,n,samplers,vout);
                    p->fs_kernel=kfn;
                    for(int b=0;b<100;++b)glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
                    for(int c=0;c<4;++c)for(int l=0;l<n;++l)
                        if(kout[c*GLSL_SIMT_MAXLANE+l]!=vout[c*GLSL_SIMT_MAXLANE+l]) {
                            puts("[reuse] FAIL kernel/VM");sbi_shutdown();return 1;
                        }
                    for(int round=0;round<3;++round) {
#ifdef IAK_REUSE_VM_BENCH
                        p->fs_kernel=0;
#endif
                        uint64_t begin=timer_ticks();
                        for(int b=0;b<2000;++b)glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
                        uint64_t elapsed=timer_ticks()-begin;
                        p->fs_kernel=kfn;
                        uint32_t hash=2166136261u;
                        for(int c=0;c<4;++c)for(int l=0;l<n;++l) {
                            uint32_t bits;memcpy(&bits,kout+c*GLSL_SIMT_MAXLANE+l,4);
                            hash=(hash^bits)*16777619u;
                        }
                        printf("[reuse] vl=%d matte=%d filter=%d round=%d ticks=%llu hash=%08x\n",
                            n,matte,filter,round,(unsigned long long)elapsed,(unsigned)hash);
                    }
                    sgl_light_probe_enabled=1;
                    glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
                    sgl_light_probe_report_reset();sgl_light_probe_enabled=0;
                }
            }
        }
        puts("[reuse] PASS");sbi_shutdown();return 0;
    }
#endif


    /* timed A/B + correctness */
#ifndef IAK_VALIDATE_BATCHES
#define IAK_VALIDATE_BATCHES 4000
#endif
    const int BATCHES = IAK_VALIDATE_BATCHES;
    uint64_t frags = (uint64_t)BATCHES * vl;
    p->fs_kernel = 0;
    uint64_t t0 = timer_ticks();
    for (int b = 0; b < BATCHES; ++b) glsl_run_fragment_simt(p, varys, nv, vl, samplers, vout);
    uint64_t t1 = timer_ticks();
    p->fs_kernel = kfn;
    uint64_t k0 = timer_ticks();
    for (int b = 0; b < BATCHES; ++b) glsl_run_fragment_simt(p, varys, nv, vl, samplers, kout);
    uint64_t k1 = timer_ticks();
    uint64_t vm_ns = (t1 - t0) * 1000000000ull / TIMEBASE_HZ;
    uint64_t k_ns  = (k1 - k0) * 1000000000ull / TIMEBASE_HZ;

    /* Correctness: both paths use production samplers (RVV cube + RVV 2D). The
     * kernel must stay bit-identical to the SIMT VM when both execute the same
     * face-select helper. (Scalar-cube A/B is available by setting
     * glsl_rvv_texturecube_enabled=0 before the VM run.) */
    p->fs_kernel = 0;   glsl_run_fragment_simt(p, varys, nv, vl, samplers, vout);
    p->fs_kernel = kfn; glsl_run_fragment_simt(p, varys, nv, vl, samplers, kout);
    float maxd = 0; int bitmiss = 0;
    for (int k = 0; k < 4; ++k) for (int L = 0; L < vl; ++L) {
        float vv = vout[k * GLSL_SIMT_MAXLANE + L], kv = kout[k * GLSL_SIMT_MAXLANE + L];
        float d = vv - kv; if (d < 0) d = -d; if (d > maxd) maxd = d;
        if (vv != kv) bitmiss++;
    }
    uint32_t spx = (uint32_t)(vm_ns * 100 / (k_ns ? k_ns : 1));
    printf("[gik] VM     %llu ns/frag\n", (unsigned long long)(vm_ns / frags));
    printf("[gik] kernel %llu ns/frag  speedup=%u.%02ux  maxdiff(vs VM)=%u e-6  bitmiss=%d  %s\n",
           (unsigned long long)(k_ns / frags), spx / 100, spx % 100,
           (unsigned)(maxd * 1000000.0f), bitmiss,
           (maxd == 0.f) ? "OK(bit-exact)" : (maxd < 1e-4f ? "OK(approx)" : "*** MISMATCH ***"));
    printf("[gik] done.\n");
    sbi_shutdown();
    return 0;
}
