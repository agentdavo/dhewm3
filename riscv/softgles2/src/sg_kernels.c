/*
 * softgles2 â€” register-resident fragment kernels (the "Carmack lever").
 *
 * These are hand-written specialisations of whole shader archetypes that keep
 * every intermediate in vector registers, calling the same RVV helpers as the
 * per-op SIMT VM (simt_run_ir in glsl_simt.c) but WITHOUT spilling each IR op
 * through the ~1KB-per-register memory file. glsl_fs_classify() binds one only
 * when the linked fragment shader matches the kernel's exact verified layout;
 * any mismatch leaves fs_kernel==0 and the VM runs (zero behavioural risk).
 *
 * Split out of glsl_simt.c so the VM and its specialised replacements are
 * separate concerns. Two kernels today:
 *   - interaction: bump + diffuse + specular + projective light (5 textures)
 *   - overlay:     gl4es 2D blit  gl_FragColor = Color * texture2DProj(s, tc)
 *                  â€” THE shader that actually renders the demo every frame.
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#  include <stdio.h>
#endif

#include "glsl.h"
#include "sg_core.h"
#include "sg_math.h"
#define SGL_SAMPLE_M1
#include "sg_sample_rvv.inc"

/* Per-frame interaction-light pipeline probe.  Counters are atomic because
 * fragment batches execute on several worker harts.  This deliberately lives
 * beside the kernel so it observes the values actually consumed by RVV, not a
 * reconstructed approximation in the draw front end. */
int sgl_light_probe_enabled = 0;
enum { LP_BATCH, LP_LANE, LP_ALLTEX, LP_SC, LP_S1, LP_S2, LP_S3, LP_S4, LP_S5, LP_S6,
       LP_CUBE, LP_BUMP, LP_NDLP, LP_NDLN, LP_PROJ, LP_FALL, LP_DIFF, LP_COLOR,
       LP_LIGHT, LP_FRONT, LP_PREOUT, LP_DUNI, LP_GUNI, LP_COUNT };
static uint64_t sgl_lp[LP_COUNT];

void sgl_light_probe_report_reset(void)
{
    uint64_t v[LP_COUNT];
    for (int i = 0; i < LP_COUNT; ++i)
        v[i] = __atomic_exchange_n(&sgl_lp[i], 0, __ATOMIC_RELAXED);
    if (!v[LP_BATCH]) return;
    printf("[lprobe] batches=%lu lanes=%lu alltex=%lu bind(c,1..6)=%lu,%lu,%lu,%lu,%lu,%lu,%lu cube=%lu bump=%lu ndl+=%lu ndl-=%lu proj=%lu fall=%lu diff=%lu color=%lu light=%lu front=%lu preout=%lu uni(d,g)=%lu,%lu\n",
           (unsigned long)v[LP_BATCH], (unsigned long)v[LP_LANE],
           (unsigned long)v[LP_ALLTEX], (unsigned long)v[LP_SC], (unsigned long)v[LP_S1],
           (unsigned long)v[LP_S2], (unsigned long)v[LP_S3], (unsigned long)v[LP_S4],
           (unsigned long)v[LP_S5], (unsigned long)v[LP_S6], (unsigned long)v[LP_CUBE],
           (unsigned long)v[LP_BUMP], (unsigned long)v[LP_NDLP],
           (unsigned long)v[LP_NDLN], (unsigned long)v[LP_PROJ],
           (unsigned long)v[LP_FALL], (unsigned long)v[LP_DIFF], (unsigned long)v[LP_COLOR],
           (unsigned long)v[LP_LIGHT], (unsigned long)v[LP_FRONT],
           (unsigned long)v[LP_PREOUT], (unsigned long)v[LP_DUNI], (unsigned long)v[LP_GUNI]);
}

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define GLSL_SIMT_RVV 1
#else
#  define GLSL_SIMT_RVV 0
#endif
#define SIMT_MAXLANE GLSL_SIMT_MAXLANE

/* Diagnostic toggle: force the interaction light term to unity so the kernel outputs
 * diffuse*diffuseColor + spec with NO light modulation. Isolates whether the flat world
 * look comes from the light term (e.g. a null light-projection/falloff sampler ->
 * iak_sample2d_or_default returns {0,0,0,1} -> light multiplies to 0) versus the diffuse
 * sample itself. Set from the engine via the bm_iakLightUnity cvar (sys_dos.cpp). 0=off. */
int sgl_dbg_iak_light_unity = 0;
unsigned long sgl_dbg_iak_compact_hits = 0;     /* diagnostic: racy across harts by design */
unsigned long sgl_dbg_iak_spec_skips = 0;       /* diagnostic: racy across harts by design */
unsigned long sgl_dbg_iak_att_skips = 0;        /* diagnostic: pre-bump falloff/proj zero skips */
unsigned long sgl_dbg_iak_att_compact_hits = 0; /* diagnostic: pre-bump sparse-attenuation compactions */
int sgl_gamma_lut = 1;   /* 1025-entry per-hart cached gamma LUT (+-1 LSB); 0 = exact pow */
int sgl_norm_cube_analytic = 1;   /* analytic rsqrt for detected unit normalization cubemaps */
int sgl_lighting_e16_enabled = 1; /* fixed-point e16m1 Q0.16 RGB lighting math (<= 1 LSB); 0 = exact f32 */

/* ^ written by the engine (BM_SyncRendererCvars, sys_dos.cpp) on every build,
 * so it must be defined outside the GLSL_SIMT_RVV block below. */

#if GLSL_SIMT_RVV

/* Resolve immutable metadata once at link/classification time. Workers only
 * read this table: no per-batch strings, capacity misses, or lazy-cache writes.
 * Sampler entries hold uniform indices, so glUniform1i remains dynamic. */
static void iak_bind_metadata(glsl_program *p)
{
    static const struct { const char *name; int kind; } specs[] = {
        [KB_ModelViewProjectionMatrix] = {"_gl4es_ModelViewProjectionMatrix", 0},
        [KB_Vertex] = {"_gl4es_Vertex", 2},
        [KB_Color] = {"_gl4es_Color", 2},
        [KB_MultiTexCoord0] = {"_gl4es_MultiTexCoord0", 2},
        [KB_TextureMatrix_0] = {"_gl4es_TextureMatrix_0", 0},
        [KB_diffuseColor] = {"diffuseColor", 0},
        [KB_specularColor] = {"specularColor", 0},
        [KB_TexSampler_0] = {"_gl4es_TexSampler_0", 1},
        [KB_SamplerCube_0] = {"_gl4es_SamplerCube_0", 1},
        [KB_Sampler2D_0] = {"_gl4es_Sampler2D_0", 1},
        [KB_Sampler2D_1] = {"_gl4es_Sampler2D_1", 1},
        [KB_Sampler2D_2] = {"_gl4es_Sampler2D_2", 1},
        [KB_Fragment_ProgramEnv_0] = {"_gl4es_Fragment_ProgramEnv_0", 0},
        [KB_Fragment_ProgramEnv_1] = {"_gl4es_Fragment_ProgramEnv_1", 0},
        [KB_Fragment_ProgramEnv_21] = {"_gl4es_Fragment_ProgramEnv_21", 0},
        [KB_TexSampler_1] = {"_gl4es_TexSampler_1", 1},
        [KB_Sampler2D_3] = {"_gl4es_Sampler2D_3", 1},
        [KB_Sampler2D_4] = {"_gl4es_Sampler2D_4", 1},
        [KB_Sampler2D_5] = {"_gl4es_Sampler2D_5", 1},
        [KB_Sampler2D_6] = {"_gl4es_Sampler2D_6", 1},
        [KB_AlphaRef] = {"_gl4es_AlphaRef", 0},
        [KB_TextureEnvColor_1] = {"_gl4es_TextureEnvColor_1", 0},
        [KB_VertexAttrib_8] = {"_gl4es_VertexAttrib_8", 2},
        [KB_VertexAttrib_9] = {"_gl4es_VertexAttrib_9", 2},
        [KB_VertexAttrib_10] = {"_gl4es_VertexAttrib_10", 2},
        [KB_VertexAttrib_11] = {"_gl4es_VertexAttrib_11", 2},
        [KB_MultiTexCoord1] = {"_gl4es_MultiTexCoord1", 2},
        [KB_MultiTexCoord2] = {"_gl4es_MultiTexCoord2", 2},
        [KB_MultiTexCoord3] = {"_gl4es_MultiTexCoord3", 2},
        [KB_Vertex_ProgramEnv_4] = {"_gl4es_Vertex_ProgramEnv_4", 0},
        [KB_Vertex_ProgramEnv_5] = {"_gl4es_Vertex_ProgramEnv_5", 0},
        [KB_Vertex_ProgramEnv_6] = {"_gl4es_Vertex_ProgramEnv_6", 0},
        [KB_Vertex_ProgramEnv_7] = {"_gl4es_Vertex_ProgramEnv_7", 0},
        [KB_Vertex_ProgramEnv_8] = {"_gl4es_Vertex_ProgramEnv_8", 0},
        [KB_Vertex_ProgramEnv_9] = {"_gl4es_Vertex_ProgramEnv_9", 0},
        [KB_Vertex_ProgramEnv_10] = {"_gl4es_Vertex_ProgramEnv_10", 0},
        [KB_Vertex_ProgramEnv_11] = {"_gl4es_Vertex_ProgramEnv_11", 0},
        [KB_Vertex_ProgramEnv_12] = {"_gl4es_Vertex_ProgramEnv_12", 0},
        [KB_Vertex_ProgramEnv_13] = {"_gl4es_Vertex_ProgramEnv_13", 0},
        [KB_Vertex_ProgramEnv_14] = {"_gl4es_Vertex_ProgramEnv_14", 0},
        [KB_Vertex_ProgramEnv_15] = {"_gl4es_Vertex_ProgramEnv_15", 0},
        [KB_Vertex_ProgramEnv_16] = {"_gl4es_Vertex_ProgramEnv_16", 0},
        [KB_Vertex_ProgramEnv_17] = {"_gl4es_Vertex_ProgramEnv_17", 0},
    };
    for (int id = 0; id < SGL_KERNEL_BINDING_COUNT; ++id) {
        p->kernel_binding[id] = -1;
        if (specs[id].kind == 2) {
            for (int i = 0; i < p->vs.nglob; ++i)
                if (p->vs.globals[i].qual == Q_ATTRIB &&
                    !strcmp(p->vs.globals[i].name, specs[id].name)) {
                    p->kernel_binding[id] = p->vs.globals[i].location; break;
                }
        } else {
            for (int i = 0; i < p->nuni; ++i)
                if (!!p->uni[i].is_sampler == specs[id].kind &&
                    !strcmp(p->uni[i].name, specs[id].name)) {
                    p->kernel_binding[id] = i; break;
                }
        }
    }
}

static int iak_uoff(const glsl_program *p, int id)
{
    int i = p->kernel_binding[id];
    return i >= 0 ? p->uni[i].offset : -1;
}

/* True if the program derives any texcoord from glTexGen (OBJECT_LINEAR /
 * EYE_LINEAR object/eye planes). The overlay/mvp fast-path VS kernels read the
 * MultiTexCoord attribute and TextureMatrix only -- they do NOT evaluate texgen
 * -- so binding one to a texgen program (e.g. Doom 3's fog pass, whose distance
 * texcoord comes from glTexGen GL_OBJECT_PLANE) samples the wrong coordinate and
 * renders fog uniformly opaque. Such programs must fall to the VM VS. */
static int iak_uses_texgen(const glsl_program *p)
{
    for (int k = 0; k < p->nuni; ++k) {
        const char *n = p->uni[k].name;
        if (!p->uni[k].is_sampler &&
            (!strncmp(n, "_gl4es_ObjectPlane", 18) ||
             !strncmp(n, "_gl4es_EyePlane", 15)))
            return 1;
    }
    return 0;
}

static int iak_aloc(const glsl_program *p, int id)
{
    return p->kernel_binding[id];
}

/* Register-resident form of interaction.vfp's vertex program.  This removes a
 * ~96-register generic IR frame and 70+ interpreted ops from every interaction
 * draw while preserving the exact gl4es attribute/uniform/varying contract. */
static int __attribute__((unused)) glsl_vs_kernel_interaction_gl4es(glsl_program *p, const float *attrs,
                                             const int *amap, int vl,
                                             float *clip, float *vary)
{
    if (!vary) return 0;
    /* gl4es' live ARB converter preserves generic attribute numbers 8..11;
     * older synthetic tests used MultiTexCoord aliases. Prefer the real ABI and
     * retain aliases so both forms exercise the same kernel. */
    const int an[6]={KB_Vertex,KB_Color,KB_VertexAttrib_8,
                       KB_VertexAttrib_9,KB_VertexAttrib_10,KB_VertexAttrib_11};
    const int alias[6]={-1,-1,KB_MultiTexCoord0,KB_MultiTexCoord1,
                           KB_MultiTexCoord2,KB_MultiTexCoord3};
    int al[6];
    for(int i=0;i<6;++i){ al[i]=iak_aloc(p,an[i]); if(al[i]<0&&alias[i]>=0)al[i]=iak_aloc(p,alias[i]); if(al[i]<0)return 0; if(amap){al[i]=amap[al[i]];if(al[i]<0)return 0;} }
    int mo=iak_uoff(p, KB_ModelViewProjectionMatrix);
    /* Static literals rather than assembling each name char-by-char on every
     * vertex batch: this ran ~3600 times per lit frame, and the scratch buffer it
     * used was also what broke the lookup memo (see iak_memo_find). */
    static const int venv[18] = { 0, 0, 0, 0,
        KB_Vertex_ProgramEnv_4,  KB_Vertex_ProgramEnv_5,
        KB_Vertex_ProgramEnv_6,  KB_Vertex_ProgramEnv_7,
        KB_Vertex_ProgramEnv_8,  KB_Vertex_ProgramEnv_9,
        KB_Vertex_ProgramEnv_10, KB_Vertex_ProgramEnv_11,
        KB_Vertex_ProgramEnv_12, KB_Vertex_ProgramEnv_13,
        KB_Vertex_ProgramEnv_14, KB_Vertex_ProgramEnv_15,
        KB_Vertex_ProgramEnv_16, KB_Vertex_ProgramEnv_17 };
    int eo[18]; for(int i=4;i<=17;++i){ eo[i]=iak_uoff(p,venv[i]); if(eo[i]<0)return 0; }
    if(mo<0)return 0;
    size_t VL=__riscv_vsetvl_e32m2((size_t)vl);
#define AV(A,C) __riscv_vle32_v_f32m2(&attrs[((al[(A)]*4+(C))*SIMT_MAXLANE)],VL)
#define STO(O,C,V) __riscv_vse32_v_f32m2(&vary[((O)+(C))*SIMT_MAXLANE],(V),VL)
    vfloat32m2_t px=AV(0,0),py=AV(0,1),pz=AV(0,2),pw=AV(0,3);
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3*SIMT_MAXLANE],
                         &p->ustore[mo],px,py,pz,pw,VL);
    vfloat32m2_t z=__riscv_vfmv_v_f_f32m2(0.f,VL), half=__riscv_vfmv_v_f_f32m2(.5f,VL), one=__riscv_vfmv_v_f_f32m2(1.f,VL);
    for(int f=0;f<32;++f)__riscv_vse32_v_f32m2(&vary[f*SIMT_MAXLANE],z,VL);
    vfloat32m2_t lx=__riscv_vfrsub_vf_f32m2(px,p->ustore[eo[4]],VL);
    vfloat32m2_t ly=__riscv_vfrsub_vf_f32m2(py,p->ustore[eo[4]+1],VL);
    vfloat32m2_t lz=__riscv_vfrsub_vf_f32m2(pz,p->ustore[eo[4]+2],VL);
#define DOT3ATTR(A,X,Y,Z) __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(AV((A),0),(X),VL),AV((A),1),(Y),VL),(Z),AV((A),2),VL)
#define DP4U(O) __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmul_vf_f32m2(px,p->ustore[(O)],VL),p->ustore[(O)+1],py,VL),p->ustore[(O)+2],pz,VL),p->ustore[(O)+3],pw,VL)
#define DP4TC(O) __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmul_vf_f32m2(AV(2,0),p->ustore[(O)],VL),p->ustore[(O)+1],AV(2,1),VL),p->ustore[(O)+2],AV(2,2),VL),p->ustore[(O)+3],AV(2,3),VL)
    STO(4,0,DOT3ATTR(3,lx,ly,lz)); STO(4,1,DOT3ATTR(4,lx,ly,lz)); STO(4,2,DOT3ATTR(5,lx,ly,lz));
    STO(8,0,DP4TC(eo[10])); STO(8,1,DP4TC(eo[11])); STO(8,2,z); STO(8,3,one);
    STO(12,0,DP4U(eo[9])); STO(12,1,half); STO(12,2,z); STO(12,3,one);
    STO(16,0,DP4U(eo[6])); STO(16,1,DP4U(eo[7])); STO(16,3,DP4U(eo[8]));
    STO(20,0,DP4TC(eo[12])); STO(20,1,DP4TC(eo[13])); STO(20,2,z); STO(20,3,one);
    STO(24,0,DP4TC(eo[14])); STO(24,1,DP4TC(eo[15])); STO(24,2,z); STO(24,3,one);
    vfloat32m2_t s=__riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx,lx,VL),ly,ly,VL),lz,lz,VL);
    vfloat32m2_t ri=__riscv_vmerge_vvm_f32m2(z,sgl_rvv_rsqrt_fast_m2(s,VL),__riscv_vmfgt_vf_f32m2_b16(s,0.f,VL),VL);
    lx=__riscv_vfmul_vv_f32m2(lx,ri,VL);ly=__riscv_vfmul_vv_f32m2(ly,ri,VL);lz=__riscv_vfmul_vv_f32m2(lz,ri,VL);
    vfloat32m2_t vx=__riscv_vfrsub_vf_f32m2(px,p->ustore[eo[5]],VL),vy=__riscv_vfrsub_vf_f32m2(py,p->ustore[eo[5]+1],VL),vz=__riscv_vfrsub_vf_f32m2(pz,p->ustore[eo[5]+2],VL);
    s=__riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vx,vx,VL),vy,vy,VL),vz,vz,VL);
    ri=__riscv_vmerge_vvm_f32m2(z,sgl_rvv_rsqrt_fast_m2(s,VL),__riscv_vmfgt_vf_f32m2_b16(s,0.f,VL),VL);
    lx=__riscv_vfadd_vv_f32m2(lx,__riscv_vfmul_vv_f32m2(vx,ri,VL),VL);ly=__riscv_vfadd_vv_f32m2(ly,__riscv_vfmul_vv_f32m2(vy,ri,VL),VL);lz=__riscv_vfadd_vv_f32m2(lz,__riscv_vfmul_vv_f32m2(vz,ri,VL),VL);
    STO(28,0,DOT3ATTR(3,lx,ly,lz)); STO(28,1,DOT3ATTR(4,lx,ly,lz)); STO(28,2,DOT3ATTR(5,lx,ly,lz));
    for(int c=0;c<4;++c){vfloat32m2_t q=__riscv_vfmul_vf_f32m2(AV(1,c),p->ustore[eo[16]+c],VL);STO(0,c,__riscv_vfadd_vf_f32m2(q,p->ustore[eo[17]+c],VL));}
#undef DP4TC
#undef DP4U
#undef DOT3ATTR
#undef STO
#undef AV
    return 1;
}

/* Depth / shadow / z-fill vertex path: clip = MVP * Vertex. Optionally pass
 * Color as varying0 when present; otherwise leave varyings untouched/zeroed by
 * the caller. This rescues depth pre-pass and many non-textured draws from the
 * scalar VS hash-cache path without risking the interaction ABI. */
static int glsl_vs_kernel_mvp_gl4es(glsl_program *p, const float *attrs,
                                   const int *amap, int vl, float *clip, float *vary)
{
    int av = iak_aloc(p, KB_Vertex);
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix);
    if (av < 0 || mo < 0) return 0;
    if (amap) { av = amap[av]; if (av < 0) return 0; }
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define MAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2*SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3*SIMT_MAXLANE],
                         &p->ustore[mo], MAV(av,0), MAV(av,1), MAV(av,2), MAV(av,3), VL);
    if (vary) {
        int ac = iak_aloc(p, KB_Color);
        if (ac >= 0) {
            if (amap) { ac = amap[ac]; if (ac < 0) goto no_color; }
            for (int c = 0; c < 4; ++c)
                __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], MAV(ac, c), VL);
        } else {
no_color:
            { vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
              for (int c = 0; c < 4; ++c) __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], z, VL); }
        }
    }
#undef MAV
    return 1;
}

/* Helper: resolve a VS attribute or non-sampler uniform by name when not in
 * sg_kernel_bindings.h. Used only by rare/small VS kernels and link-time
 * classification. */
static int iak_aloc_name(const glsl_program *p, const char *name)
{
    for (int i = 0; i < p->vs.nglob; ++i)
        if (p->vs.globals[i].qual == Q_ATTRIB && !strcmp(p->vs.globals[i].name, name))
            return p->vs.globals[i].location;
    return -1;
}

static int iak_uoff_name(const glsl_program *p, const char *name, int want_type)
{
    for (int i = 0; i < p->nuni; ++i)
        if (!p->uni[i].is_sampler &&
            (want_type < 0 || p->uni[i].type == want_type) &&
            !strcmp(p->uni[i].name, name))
            return p->uni[i].offset;
    return -1;
}

/* Common gl4es fixed-function/FPE vertex path used by overlays, GUI, decals,
 * diffuse/ambient stages, and skybox/diffuse cube maps:
 *   gl_Position = MVP * Vertex
 *   Color       = _gl4es_Color
 *   TexCoord_0  = [TextureMatrix_0 *] MultiTexCoord0  (2..4 components)
 * _gl4es_TextureMatrix_0 is optional (absent when GL_TEXTURE is identity). */
static int glsl_vs_kernel_overlay_gl4es(glsl_program *p, const float *attrs,
                                        const int *amap, int vl, float *clip, float *vary)
{
    if (!vary) return 0;
    int av = iak_aloc(p, KB_Vertex), ac = iak_aloc(p, KB_Color), at = iak_aloc(p, KB_MultiTexCoord0);
    if (av < 0 || ac < 0 || at < 0) return 0;
    if (amap) { av = amap[av]; ac = amap[ac]; at = amap[at]; if (av < 0 || ac < 0 || at < 0) return 0; }
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix);
    if (mo < 0) return 0;
    int to = iak_uoff(p, KB_TextureMatrix_0);
    int tc_comp = (p->nvary >= 2 && p->vary[1].offset == 4) ? p->vary[1].comp : 4;
    if (tc_comp < 2 || tc_comp > 4) return 0;
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define OAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3 * SIMT_MAXLANE],
                         &p->ustore[mo], OAV(av,0), OAV(av,1), OAV(av,2), OAV(av,3), VL);
    for (int c = 0; c < 4; ++c)
        __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], OAV(ac, c), VL);
    if (to >= 0) {
        if (tc_comp == 4) {
            sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&vary[4 * SIMT_MAXLANE],
                                 (float(*)[SGL_SIMT_LANES])&vary[5 * SIMT_MAXLANE],
                                 (float(*)[SGL_SIMT_LANES])&vary[6 * SIMT_MAXLANE],
                                 (float(*)[SGL_SIMT_LANES])&vary[7 * SIMT_MAXLANE],
                                 &p->ustore[to], OAV(at,0), OAV(at,1), OAV(at,2), OAV(at,3), VL);
        } else {
            alignas(SG_RVV_ALIGN) float tmp[4][SGL_SIMT_LANES];
            sgl_rvv_mat4xvec4_m2(&tmp[0], &tmp[1], &tmp[2], &tmp[3],
                                 &p->ustore[to], OAV(at,0), OAV(at,1), OAV(at,2), OAV(at,3), VL);
            for (int c = 0; c < tc_comp; ++c)
                __riscv_vse32_v_f32m2(&vary[(4 + c) * SIMT_MAXLANE], __riscv_vle32_v_f32m2(tmp[c], VL), VL);
        }
    } else {
        for (int c = 0; c < tc_comp; ++c)
            __riscv_vse32_v_f32m2(&vary[(4 + c) * SIMT_MAXLANE], OAV(at, c), VL);
    }
#undef OAV
    return 1;
}

/* gl4es FPE vertex kernel for OBJECT_LINEAR texgen and/or 2-stage FPE draws
 * (Doom 3 fog lights, blend lights, TG_SCREEN/TG_SCREEN2, dual-proj/envcombine).
 * Evaluates MVP*Vertex, Color, and 1..2 texcoords where each channel is either
 * dot(Vertex, ObjectPlane{S,T,R,Q}_u) or MultiTexCoord{u}[c], followed by an
 * optional TextureMatrix_{u} transform. Bit-exact vs SIMT VM. */
static int glsl_vs_kernel_fpe_texgen_gl4es(glsl_program *p, const float *attrs,
                                           const int *amap, int vl, float *clip, float *vary)
{
    if (!vary || p->nvary < 2 || p->nvary > 3) return 0;
    int av = iak_aloc(p, KB_Vertex), ac = iak_aloc(p, KB_Color);
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix);
    if (av < 0 || ac < 0 || mo < 0) return 0;
    if (amap) { av = amap[av]; ac = amap[ac]; if (av < 0 || ac < 0) return 0; }

    int ntex = p->nvary - 1;
    int objp[2][4] = { { -1, -1, -1, -1 }, { -1, -1, -1, -1 } };
    int tmat[2] = { iak_uoff(p, KB_TextureMatrix_0), -1 };
    for (int k = 0; k < p->nuni; ++k) {
        if (p->uni[k].is_sampler) continue;
        const char *n = p->uni[k].name;
        if (n[0] != '_' || n[1] != 'g') continue;
        if (n[7] == 'O' && !strncmp(n, "_gl4es_ObjectPlane", 18) && n[19] == '_') {
            int u = n[20] - '0';
            if ((u == 0 || u == 1) && n[21] == '\0') {
                int ch = (n[18] == 'S') ? 0 : (n[18] == 'T') ? 1 :
                         (n[18] == 'R') ? 2 : (n[18] == 'Q') ? 3 : -1;
                if (ch >= 0) objp[u][ch] = p->uni[k].offset;
            }
        } else if (n[7] == 'T' && !strcmp(n, "_gl4es_TextureMatrix_1")) {
            tmat[1] = p->uni[k].offset;
        }
    }

    int mtc[2] = { iak_aloc(p, KB_MultiTexCoord0), iak_aloc(p, KB_MultiTexCoord1) };
    if (amap) {
        if (mtc[0] >= 0) mtc[0] = amap[mtc[0]];
        if (mtc[1] >= 0) mtc[1] = amap[mtc[1]];
    }
    /* Validate required MultiTexCoord attributes before writing any outputs. */
    for (int u = 0; u < ntex; ++u) {
        int comp = p->vary[1 + u].comp;
        if (comp < 2 || comp > 4) return 0;
        int ntc = (tmat[u] >= 0) ? 4 : comp;
        for (int c = 0; c < ntc; ++c)
            if (objp[u][c] < 0 && mtc[u] < 0) return 0;
    }

    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define FAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
#define FDP4(O) __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2( \
        __riscv_vfmul_vf_f32m2(px, p->ustore[(O)], VL), p->ustore[(O)+1], py, VL),       \
        p->ustore[(O)+2], pz, VL), p->ustore[(O)+3], pw, VL)
    vfloat32m2_t px = FAV(av, 0), py = FAV(av, 1), pz = FAV(av, 2), pw = FAV(av, 3);
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3 * SIMT_MAXLANE],
                         &p->ustore[mo], px, py, pz, pw, VL);
    for (int c = 0; c < 4; ++c)
        __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], FAV(ac, c), VL);

    for (int u = 0; u < ntex; ++u) {
        int voff = p->vary[1 + u].offset;
        int comp = p->vary[1 + u].comp;
        if (tmat[u] >= 0) {
            vfloat32m2_t t0 = (objp[u][0] >= 0) ? FDP4(objp[u][0]) : FAV(mtc[u], 0);
            vfloat32m2_t t1 = (objp[u][1] >= 0) ? FDP4(objp[u][1]) : FAV(mtc[u], 1);
            vfloat32m2_t t2 = (objp[u][2] >= 0) ? FDP4(objp[u][2]) : FAV(mtc[u], 2);
            vfloat32m2_t t3 = (objp[u][3] >= 0) ? FDP4(objp[u][3]) : FAV(mtc[u], 3);
            if (comp == 4) {
                sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&vary[(voff + 0) * SIMT_MAXLANE],
                                     (float(*)[SGL_SIMT_LANES])&vary[(voff + 1) * SIMT_MAXLANE],
                                     (float(*)[SGL_SIMT_LANES])&vary[(voff + 2) * SIMT_MAXLANE],
                                     (float(*)[SGL_SIMT_LANES])&vary[(voff + 3) * SIMT_MAXLANE],
                                     &p->ustore[tmat[u]], t0, t1, t2, t3, VL);
            } else {
                alignas(SG_RVV_ALIGN) float tmp[4][SGL_SIMT_LANES];
                sgl_rvv_mat4xvec4_m2(&tmp[0], &tmp[1], &tmp[2], &tmp[3],
                                     &p->ustore[tmat[u]], t0, t1, t2, t3, VL);
                for (int c = 0; c < comp; ++c)
                    __riscv_vse32_v_f32m2(&vary[(voff + c) * SIMT_MAXLANE],
                                          __riscv_vle32_v_f32m2(tmp[c], VL), VL);
            }
        } else {
            for (int c = 0; c < comp; ++c) {
                vfloat32m2_t tc = (objp[u][c] >= 0) ? FDP4(objp[u][c]) : FAV(mtc[u], c);
                __riscv_vse32_v_f32m2(&vary[(voff + c) * SIMT_MAXLANE], tc, VL);
            }
        }
    }
#undef FDP4
#undef FAV
    return 1;
}

/* Doom 3 glprogs/shadow.vp (stencil shadow volume extrusion):
 *   R0 = Vertex - env4; R0 = R0.wwww * env4 + R0;
 *   gl_Position[r] = dot(R0, TModelViewProjectionMatrix[r]).
 * Uses separate vfmul+vfadd to match SIMT VM rounding bit-for-bit. */
static int glsl_vs_kernel_shadow_gl4es(glsl_program *p, const float *attrs,
                                       const int *amap, int vl, float *clip, float *vary)
{
    (void)vary;
    int av = iak_aloc(p, KB_Vertex);
    int eo4 = iak_uoff(p, KB_Vertex_ProgramEnv_4);
    int tmo = iak_uoff_name(p, "_gl4es_TModelViewProjectionMatrix", T_MAT4);
    if (av < 0 || eo4 < 0 || tmo < 0) return 0;
    if (amap) { av = amap[av]; if (av < 0) return 0; }
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    const float *e4 = &p->ustore[eo4];
    const float *mt = &p->ustore[tmo];
#define SAV(C) __riscv_vle32_v_f32m2(&attrs[((av)*4+(C))*SIMT_MAXLANE], VL)
    vfloat32m2_t rx = __riscv_vfsub_vf_f32m2(SAV(0), e4[0], VL);
    vfloat32m2_t ry = __riscv_vfsub_vf_f32m2(SAV(1), e4[1], VL);
    vfloat32m2_t rz = __riscv_vfsub_vf_f32m2(SAV(2), e4[2], VL);
    vfloat32m2_t rw = __riscv_vfsub_vf_f32m2(SAV(3), e4[3], VL);
    rx = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(rw, e4[0], VL), rx, VL);
    ry = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(rw, e4[1], VL), ry, VL);
    rz = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(rw, e4[2], VL), rz, VL);
    rw = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(rw, e4[3], VL), rw, VL);
    for (int row = 0; row < 4; ++row) {
        const float *r = mt + row * 4;
        vfloat32m2_t acc = __riscv_vfmul_vf_f32m2(rx, r[0], VL);
        acc = __riscv_vfmacc_vf_f32m2(acc, r[1], ry, VL);
        acc = __riscv_vfmacc_vf_f32m2(acc, r[2], rz, VL);
        acc = __riscv_vfmacc_vf_f32m2(acc, r[3], rw, VL);
        __riscv_vse32_v_f32m2(&clip[row * SIMT_MAXLANE], acc, VL);
    }
#undef SAV
    return 1;
}

/* Doom 3 glprogs/environment.vfp VS:
 *   gl_Position = MVP * Vertex; FrontColor = Color;
 *   TexCoord_0 = vec4(Normal, 1.0); TexCoord_1 = env5 - Vertex. */
static int glsl_vs_kernel_environment_gl4es(glsl_program *p, const float *attrs,
                                            const int *amap, int vl, float *clip, float *vary)
{
    if (!vary) return 0;
    int av = iak_aloc(p, KB_Vertex), ac = iak_aloc(p, KB_Color);
    int an = iak_aloc_name(p, "_gl4es_Normal");
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix), e5 = iak_uoff(p, KB_Vertex_ProgramEnv_5);
    if (av < 0 || ac < 0 || an < 0 || mo < 0 || e5 < 0) return 0;
    if (amap) { av = amap[av]; ac = amap[ac]; an = amap[an]; if (av < 0 || ac < 0 || an < 0) return 0; }
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define EAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
    vfloat32m2_t px = EAV(av, 0), py = EAV(av, 1), pz = EAV(av, 2), pw = EAV(av, 3);
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3 * SIMT_MAXLANE],
                         &p->ustore[mo], px, py, pz, pw, VL);
    for (int c = 0; c < 4; ++c)
        __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], EAV(ac, c), VL);
    for (int c = 0; c < 3; ++c)
        __riscv_vse32_v_f32m2(&vary[(4 + c) * SIMT_MAXLANE], EAV(an, c), VL);
    __riscv_vse32_v_f32m2(&vary[7 * SIMT_MAXLANE], __riscv_vfmv_v_f_f32m2(1.f, VL), VL);
    const float *eye = &p->ustore[e5];
    __riscv_vse32_v_f32m2(&vary[8  * SIMT_MAXLANE], __riscv_vfrsub_vf_f32m2(px, eye[0], VL), VL);
    __riscv_vse32_v_f32m2(&vary[9  * SIMT_MAXLANE], __riscv_vfrsub_vf_f32m2(py, eye[1], VL), VL);
    __riscv_vse32_v_f32m2(&vary[10 * SIMT_MAXLANE], __riscv_vfrsub_vf_f32m2(pz, eye[2], VL), VL);
    __riscv_vse32_v_f32m2(&vary[11 * SIMT_MAXLANE], __riscv_vfrsub_vf_f32m2(pw, eye[3], VL), VL);
#undef EAV
    return 1;
}

/* Doom 3 glprogs/bumpyEnvironment.vfp VS:
 *   gl_Position = MVP * Vertex; TexCoord_0 = TC0;
 *   TexCoord_1 = dot3(env5 - Vertex, env6..8);
 *   TexCoord_2..4 = tangent/bitangent/normal transformed by modelMatrix (env6..8). */
static int glsl_vs_kernel_bumpy_env_gl4es(glsl_program *p, const float *attrs,
                                          const int *amap, int vl, float *clip, float *vary)
{
    if (!vary) return 0;
    int av = iak_aloc(p, KB_Vertex), an = iak_aloc_name(p, "_gl4es_Normal");
    int a8 = iak_aloc(p, KB_VertexAttrib_8);
    if (a8 < 0) a8 = iak_aloc(p, KB_MultiTexCoord0);
    int a9 = iak_aloc(p, KB_VertexAttrib_9);
    if (a9 < 0) a9 = iak_aloc(p, KB_MultiTexCoord1);
    int a10 = iak_aloc(p, KB_VertexAttrib_10);
    if (a10 < 0) a10 = iak_aloc(p, KB_MultiTexCoord2);
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix);
    int e5 = iak_uoff(p, KB_Vertex_ProgramEnv_5), e6 = iak_uoff(p, KB_Vertex_ProgramEnv_6);
    int e7 = iak_uoff(p, KB_Vertex_ProgramEnv_7), e8 = iak_uoff(p, KB_Vertex_ProgramEnv_8);
    if (av < 0 || an < 0 || a8 < 0 || a9 < 0 || a10 < 0 ||
        mo < 0 || e5 < 0 || e6 < 0 || e7 < 0 || e8 < 0) return 0;
    if (amap) {
        av = amap[av]; an = amap[an]; a8 = amap[a8]; a9 = amap[a9]; a10 = amap[a10];
        if (av < 0 || an < 0 || a8 < 0 || a9 < 0 || a10 < 0) return 0;
    }
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define BAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
#define BDP3(X,Y,Z,U) __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2( \
        __riscv_vfmul_vf_f32m2((X), p->ustore[(U)], VL), p->ustore[(U)+1], (Y), VL), \
        p->ustore[(U)+2], (Z), VL)
    vfloat32m2_t px = BAV(av, 0), py = BAV(av, 1), pz = BAV(av, 2), pw = BAV(av, 3);
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3 * SIMT_MAXLANE],
                         &p->ustore[mo], px, py, pz, pw, VL);
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
    for (int c = 0; c < 4; ++c)
        __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], BAV(a8, c), VL);
    vfloat32m2_t rx = __riscv_vfrsub_vf_f32m2(px, p->ustore[e5 + 0], VL);
    vfloat32m2_t ry = __riscv_vfrsub_vf_f32m2(py, p->ustore[e5 + 1], VL);
    vfloat32m2_t rz = __riscv_vfrsub_vf_f32m2(pz, p->ustore[e5 + 2], VL);
    __riscv_vse32_v_f32m2(&vary[4 * SIMT_MAXLANE], BDP3(rx, ry, rz, e6), VL);
    __riscv_vse32_v_f32m2(&vary[5 * SIMT_MAXLANE], BDP3(rx, ry, rz, e7), VL);
    __riscv_vse32_v_f32m2(&vary[6 * SIMT_MAXLANE], BDP3(rx, ry, rz, e8), VL);
    __riscv_vse32_v_f32m2(&vary[7 * SIMT_MAXLANE], z, VL);
    vfloat32m2_t t0x = BAV(a9, 0), t0y = BAV(a9, 1), t0z = BAV(a9, 2);
    __riscv_vse32_v_f32m2(&vary[8  * SIMT_MAXLANE], BDP3(t0x, t0y, t0z, e6), VL);
    __riscv_vse32_v_f32m2(&vary[12 * SIMT_MAXLANE], BDP3(t0x, t0y, t0z, e7), VL);
    __riscv_vse32_v_f32m2(&vary[16 * SIMT_MAXLANE], BDP3(t0x, t0y, t0z, e8), VL);
    vfloat32m2_t t1x = BAV(a10, 0), t1y = BAV(a10, 1), t1z = BAV(a10, 2);
    __riscv_vse32_v_f32m2(&vary[9  * SIMT_MAXLANE], BDP3(t1x, t1y, t1z, e6), VL);
    __riscv_vse32_v_f32m2(&vary[13 * SIMT_MAXLANE], BDP3(t1x, t1y, t1z, e7), VL);
    __riscv_vse32_v_f32m2(&vary[17 * SIMT_MAXLANE], BDP3(t1x, t1y, t1z, e8), VL);
    vfloat32m2_t nx = BAV(an, 0), ny = BAV(an, 1), nz = BAV(an, 2);
    __riscv_vse32_v_f32m2(&vary[10 * SIMT_MAXLANE], BDP3(nx, ny, nz, e6), VL);
    __riscv_vse32_v_f32m2(&vary[14 * SIMT_MAXLANE], BDP3(nx, ny, nz, e7), VL);
    __riscv_vse32_v_f32m2(&vary[18 * SIMT_MAXLANE], BDP3(nx, ny, nz, e8), VL);
    __riscv_vse32_v_f32m2(&vary[11 * SIMT_MAXLANE], z, VL);
    __riscv_vse32_v_f32m2(&vary[15 * SIMT_MAXLANE], z, VL);
    __riscv_vse32_v_f32m2(&vary[19 * SIMT_MAXLANE], z, VL);
#undef BDP3
#undef BAV
    return 1;
}

/* Doom 3 glprogs/heatHaze{,WithMask,WithMaskAndVertex}.vfp VS:
 *   nvary==2: TexCoord_1@0, TexCoord_2@4
 *   nvary==3: TexCoord_0@0, TexCoord_1@4, TexCoord_2@8
 *   nvary==4: FrontColor@0, TexCoord_0@4, TexCoord_1@8, TexCoord_2@12. */
static int glsl_vs_kernel_heathaze_gl4es(glsl_program *p, const float *attrs,
                                         const int *amap, int vl, float *clip, float *vary)
{
    if (!vary || p->nvary < 2 || p->nvary > 4) return 0;
    int av = iak_aloc(p, KB_Vertex);
    int at = iak_aloc(p, KB_VertexAttrib_8);
    if (at < 0) at = iak_aloc(p, KB_MultiTexCoord0);
    int ac = (p->nvary == 4) ? iak_aloc(p, KB_Color) : -1;
    int mo = iak_uoff(p, KB_ModelViewProjectionMatrix);
    int mv = iak_uoff_name(p, "_gl4es_TModelViewMatrix", T_MAT4);
    int pm = iak_uoff_name(p, "_gl4es_TProjectionMatrix", T_MAT4);
    int l0 = iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_0", -1);
    int l1 = iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_1", -1);
    if (av < 0 || at < 0 || (p->nvary == 4 && ac < 0) ||
        mo < 0 || mv < 0 || pm < 0 || l0 < 0 || l1 < 0) return 0;
    if (amap) {
        av = amap[av]; at = amap[at];
        if (p->nvary == 4) ac = amap[ac];
        if (av < 0 || at < 0 || (p->nvary == 4 && ac < 0)) return 0;
    }
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
#define HAV(L,C) __riscv_vle32_v_f32m2(&attrs[((L)*4+(C))*SIMT_MAXLANE], VL)
    vfloat32m2_t px = HAV(av, 0), py = HAV(av, 1), pz = HAV(av, 2), pw = HAV(av, 3);
    sgl_rvv_mat4xvec4_m2((float(*)[SGL_SIMT_LANES])&clip[0 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[1 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[2 * SIMT_MAXLANE],
                         (float(*)[SGL_SIMT_LANES])&clip[3 * SIMT_MAXLANE],
                         &p->ustore[mo], px, py, pz, pw, VL);
    int base = 0;
    if (p->nvary == 4) {
        for (int c = 0; c < 4; ++c)
            __riscv_vse32_v_f32m2(&vary[c * SIMT_MAXLANE], HAV(ac, c), VL);
        base = 4;
    }
    vfloat32m2_t tc0 = HAV(at, 0), tc1 = HAV(at, 1), tc2 = HAV(at, 2), tc3 = HAV(at, 3);
    if (p->nvary >= 3) {
        __riscv_vse32_v_f32m2(&vary[(base + 0) * SIMT_MAXLANE], tc0, VL);
        __riscv_vse32_v_f32m2(&vary[(base + 1) * SIMT_MAXLANE], tc1, VL);
        __riscv_vse32_v_f32m2(&vary[(base + 2) * SIMT_MAXLANE], tc2, VL);
        __riscv_vse32_v_f32m2(&vary[(base + 3) * SIMT_MAXLANE], tc3, VL);
        base += 4;
    }
    const float *loc0 = &p->ustore[l0], *loc1 = &p->ustore[l1];
    __riscv_vse32_v_f32m2(&vary[(base + 0) * SIMT_MAXLANE], __riscv_vfadd_vf_f32m2(tc0, loc0[0], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 1) * SIMT_MAXLANE], __riscv_vfadd_vf_f32m2(tc1, loc0[1], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 2) * SIMT_MAXLANE], __riscv_vfadd_vf_f32m2(tc2, loc0[2], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 3) * SIMT_MAXLANE], __riscv_vfadd_vf_f32m2(tc3, loc0[3], VL), VL);
    base += 4;

    const float *mv2 = &p->ustore[mv + 8];
    const float *p0  = &p->ustore[pm + 0];
    const float *p3  = &p->ustore[pm + 12];
    vfloat32m2_t r0z = __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(
        __riscv_vfmul_vf_f32m2(px, mv2[0], VL), mv2[1], py, VL), mv2[2], pz, VL), mv2[3], pw, VL);
    vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.f, VL);
    vfloat32m2_t one  = __riscv_vfmv_v_f_f32m2(1.f, VL);
    vfloat32m2_t r1 = __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(
        __riscv_vfmul_vf_f32m2(one, p0[0], VL), p0[1], zero, VL), p0[2], r0z, VL), p0[3], one, VL);
    vfloat32m2_t r2 = __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(
        __riscv_vfmul_vf_f32m2(one, p3[0], VL), p3[1], zero, VL), p3[2], r0z, VL), p3[3], one, VL);
    r2 = __riscv_vfmax_vf_f32m2(r2, 1.f, VL);
    r2 = __riscv_vfdiv_vv_f32m2(one, r2, VL);
    r1 = __riscv_vfmin_vf_f32m2(__riscv_vfmul_vv_f32m2(r1, r2, VL), 0.02f, VL);
    __riscv_vse32_v_f32m2(&vary[(base + 0) * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(r1, loc1[0], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 1) * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(r1, loc1[1], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 2) * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(r1, loc1[2], VL), VL);
    __riscv_vse32_v_f32m2(&vary[(base + 3) * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(r1, loc1[3], VL), VL);
#undef HAV
    return 1;
}

static inline vuint32m2_t iak_quant_u8_m2(vfloat32m2_t c, size_t VL)
{
    c = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(c, 0.f, VL), 1.f, VL);
    return __riscv_vfcvt_rtz_xu_f_v_u32m2(
        __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(c, 255.f, VL), 0.5f, VL), VL);
}

static inline vuint32m1_t iak_quant_u8_m1(vfloat32m1_t c, size_t VL)
{
    c = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(c, 0.f, VL), 1.f, VL);
    return __riscv_vfcvt_rtz_xu_f_v_u32m1(
        __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(c, 255.f, VL), 0.5f, VL), VL);
}

static inline void iak_pack_rgba8_out_m2(float *out, vfloat32m2_t r, vfloat32m2_t g,
                                         vfloat32m2_t b, vfloat32m2_t a, int mode, size_t VL)
{
    vuint32m2_t pk = __riscv_vor_vv_u32m2(
        __riscv_vor_vv_u32m2(iak_quant_u8_m2(r, VL),
                             __riscv_vsll_vx_u32m2(iak_quant_u8_m2(g, VL), 8, VL), VL),
        __riscv_vsll_vx_u32m2(iak_quant_u8_m2(b, VL), 16, VL), VL);
    if (mode == 2)
        pk = __riscv_vor_vv_u32m2(pk, __riscv_vsll_vx_u32m2(iak_quant_u8_m2(a, VL), 24, VL), VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vreinterpret_v_u32m2_f32m2(pk), VL);
}

/* gl_FragColor = Color (first varying). Depth pre-pass with cmask often never
 * calls this (cmask==0 skips shade), but lit solid / debug / simple materials
 * hit it every frame when gl4es emits a colour-only FPE shader. */
static int glsl_fs_kernel_color(glsl_program *p, const float *varys, int vl,
                                const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                const float *ustore, float *out)
{
    (void)p; (void)samplers; (void)ustore;
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    vfloat32m2_t cr = __riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL);
    vfloat32m2_t cg = __riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL);
    vfloat32m2_t cb = __riscv_vle32_v_f32m2(&varys[2 * SIMT_MAXLANE], VL);
    vfloat32m2_t ca = __riscv_vle32_v_f32m2(&varys[3 * SIMT_MAXLANE], VL);
    if (sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    return 1;
}

/* Interaction: bump + diffuse + specular + projective light/falloff.
 * Layout (verified by the classifier): 5 vec4 varyings TexBump/TexDiff/TexLight/
 * LightVec/ViewVec at float offsets 0/4/8/12/16; samplers 0..4; vec4 uniforms
 * diffuseColor + specularColor. */
/* Build the (dudx,dvdx,dudy,dvdy) derivative for a sampler whose texcoord is the
 * varying pair (iu,iv), from the rasteriser's per-batch analytic derivatives
 * (sgl_simt_vary_ddx/ddy). Returns NULL when derivatives are unavailable this
 * batch (mip/aniso disabled, or the immediate/VM paths that do not fill them) so
 * the sampler keeps its prior behaviour; iu<0 also returns NULL, for a dependent
 * or projective/scaled coordinate that has no direct varying derivative. */
static inline const sgl_uv_deriv *iak_uv_deriv(int iu, int iv, sgl_uv_deriv *out)
{
    if (!sgl_simt_deriv_valid || iu < 0 || iv < 0) return 0;
    out->dudx = sgl_simt_vary_ddx[iu]; out->dudy = sgl_simt_vary_ddy[iu];
    out->dvdx = sgl_simt_vary_ddx[iv]; out->dvdy = sgl_simt_vary_ddy[iv];
    return out;
}

static int iak_sunit(const glsl_program *p, int id)
{
    int i = p->kernel_binding[id];
    return i >= 0 ? p->uni[i].unit : -1;
}

SGL_RVV_ALWAYS_INLINE void iak_normalize3_m2(vfloat32m2_t *x, vfloat32m2_t *y,
                                             vfloat32m2_t *z, size_t VL)
{
    vfloat32m2_t s = __riscv_vfmacc_vv_f32m2(
        __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(*x, *x, VL), *y, *y, VL), *z, *z, VL);
    vfloat32m2_t inv = __riscv_vmerge_vvm_f32m2(
        __riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(s, VL),
        __riscv_vmfgt_vf_f32m2_b16(s, 0.f, VL), VL);
    *x = __riscv_vfmul_vv_f32m2(*x, inv, VL);
    *y = __riscv_vfmul_vv_f32m2(*y, inv, VL);
    *z = __riscv_vfmul_vv_f32m2(*z, inv, VL);
}

SGL_RVV_ALWAYS_INLINE void iak_reflect3_m2(vfloat32m2_t ex, vfloat32m2_t ey, vfloat32m2_t ez,
                                           vfloat32m2_t nx, vfloat32m2_t ny, vfloat32m2_t nz,
                                           size_t VL, vfloat32m2_t *rx, vfloat32m2_t *ry, vfloat32m2_t *rz)
{
    vfloat32m2_t d = __riscv_vfmacc_vv_f32m2(
        __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(ex, nx, VL), ey, ny, VL), ez, nz, VL);
    *rx = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(d, nx, VL), 2.f, VL), __riscv_vfneg_v_f32m2(ex, VL), VL);
    *ry = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(d, ny, VL), 2.f, VL), __riscv_vfneg_v_f32m2(ey, VL), VL);
    *rz = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(d, nz, VL), 2.f, VL), __riscv_vfneg_v_f32m2(ez, VL), VL);
}

SGL_RVV_ALWAYS_INLINE void iak_proj_sample_m2(const sgl_tex *t, const float *varys, int uoff,
                                              size_t VL, vfloat32m2_t *r, vfloat32m2_t *g,
                                              vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (t) {
        vfloat32m2_t q = __riscv_vle32_v_f32m2(&varys[(uoff + 3) * SIMT_MAXLANE], VL);
        vfloat32m2_t u = __riscv_vle32_v_f32m2(&varys[(uoff + 0) * SIMT_MAXLANE], VL);
        vfloat32m2_t v = __riscv_vle32_v_f32m2(&varys[(uoff + 1) * SIMT_MAXLANE], VL);
        if (sgl_rvv_any_b16(__riscv_vmfne_vf_f32m2_b16(q, 1.f, VL), VL)) {
            q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, VL),
                                         __riscv_vmfeq_vf_f32m2_b16(q, 0.f, VL), VL);
            u = __riscv_vfdiv_vv_f32m2(u, q, VL);
            v = __riscv_vfdiv_vv_f32m2(v, q, VL);
        }
        sgl_rvv_sample2d_m2(t, u, v, VL, 1.f / 255.f, t->min_filter, t->wrap,
                            (const sgl_uv_deriv *)0, r, g, b, a);
    } else {
        *r = *g = *b = __riscv_vfmv_v_f_f32m2(0.f, VL);
        *a = __riscv_vfmv_v_f_f32m2(1.f, VL);
    }
}

/* Forward declarations for out-of-line row helpers shared across all kernels. */
static __attribute__((noinline)) void iak_sample2d_rows(const sgl_tex *s, const float *uv,
                                           float *rgba, size_t VL, int iu, int iv);
static __attribute__((noinline)) void iak_sample2d_rows_rgb(const sgl_tex *s, const float *uv,
                                           float *rgb, size_t VL, int iu, int iv);
static __attribute__((noinline)) void iak_cube_rgb_rows_m2(const sgl_tex *sc, const float *xyz,
                                           float *rgb, size_t VL);
static __attribute__((noinline)) void iak_gamma_pow_rows_m2(float *out, float gw, size_t VL);

static __attribute__((noinline, cold)) void iak_fill_null_tex_f(
        float *buf, int nch, int alpha_one, size_t VL)
{
    vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
    for (int c = 0; c < nch; ++c)
        __riscv_vse32_v_f32m2(buf + c * SGL_SIMT_LANES,
                              (alpha_one && c == nch - 1) ? __riscv_vfmv_v_f_f32m2(1.f, VL) : z, VL);
}

SGL_RVV_ALWAYS_INLINE void iak_fetch_vary_rgb_buf(const sgl_tex *s, const float *uv,
        float *rgb, size_t VL, int iu, int iv)
{
    iak_sample2d_rows_rgb(s, uv, rgb, VL, iu, iv);
}

SGL_RVV_ALWAYS_INLINE void iak_fetch_vary_rgba_buf(const sgl_tex *s, const float *uv,
        float *rgba, size_t VL, int iu, int iv)
{
    iak_sample2d_rows(s, uv, rgba, VL, iu, iv);
}

SGL_RVV_ALWAYS_INLINE const float *iak_proj_uv_ptr(const float *varys, int qidx, int iu, int iv,
        float *uv, size_t VL)
{
    vfloat32m2_t q = __riscv_vle32_v_f32m2(&varys[qidx * SIMT_MAXLANE], VL);
    if (!sgl_rvv_any_b16(__riscv_vmfne_vf_f32m2_b16(q, 1.f, VL), VL))
        return varys + iu * SIMT_MAXLANE;
    q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, VL),
                                 __riscv_vmfeq_vf_f32m2_b16(q, 0.f, VL), VL);
    __riscv_vse32_v_f32m2(uv, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(&varys[iu * SIMT_MAXLANE], VL), q, VL), VL);
    __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, __riscv_vfdiv_vv_f32m2(__riscv_vle32_v_f32m2(&varys[iv * SIMT_MAXLANE], VL), q, VL), VL);
    return uv;
}

SGL_RVV_ALWAYS_INLINE void iak_emit_scale_gamma_pow_m2(float *out,
        vfloat32m2_t cr, vfloat32m2_t cg, vfloat32m2_t cb, vfloat32m2_t ca,
        const glsl_program *p, const float *ustore, int e21, size_t VL)
{
    (void)p;
    float g0 = e21 >= 0 ? ustore[e21] : 1.f, g1 = e21 >= 0 ? ustore[e21 + 1] : 1.f;
    float g2 = e21 >= 0 ? ustore[e21 + 2] : 1.f, gw = e21 >= 0 ? ustore[e21 + 3] : 1.f;
    cr = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(cr, g0, VL), 0.f, VL), 1.f, VL);
    cg = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(cg, g1, VL), 0.f, VL), 1.f, VL);
    cb = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(__riscv_vfmul_vf_f32m2(cb, g2, VL), 0.f, VL), 1.f, VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (gw != 1.f) iak_gamma_pow_rows_m2(out, gw, VL);
}

#define IAK_V(f) __riscv_vle32_v_f32m2(&varys[(f) * SIMT_MAXLANE], VL)
static int glsl_fs_kernel_interaction(glsl_program *p, const float *varys, int vl,
                                      const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                      const float *ustore, float *out)
{
    if (!samplers[0] || !samplers[1] || !samplers[2] || !samplers[3] || !samplers[4])
        return 0;   /* missing texture -> let the VM handle it */
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float ndl_buf[SGL_SIMT_LANES], spec_buf[SGL_SIMT_LANES];
    float buf0[3 * SGL_SIMT_LANES], buf1[3 * SGL_SIMT_LANES], buf2[3 * SGL_SIMT_LANES];

    /* Phase 1: bump normal, light/view/half vectors -> N.L and pow(N.H, 16). */
    iak_sample2d_rows_rgb(samplers[0], varys + 0 * SIMT_MAXLANE, buf0, VL, 0, 1);
    {
        vfloat32m2_t nx = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0, VL), 2.f, VL), 1.f, VL);
        vfloat32m2_t ny = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0 + SGL_SIMT_LANES, VL), 2.f, VL), 1.f, VL);
        vfloat32m2_t nz = __riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf0 + 2 * SGL_SIMT_LANES, VL), 2.f, VL), 1.f, VL);
        iak_normalize3_m2(&nx, &ny, &nz, VL);
        vfloat32m2_t lx = IAK_V(12), ly = IAK_V(13), lz = IAK_V(14);
        iak_normalize3_m2(&lx, &ly, &lz, VL);
        vfloat32m2_t vx = IAK_V(16), vy = IAK_V(17), vz = IAK_V(18);
        iak_normalize3_m2(&vx, &vy, &vz, VL);
        vfloat32m2_t hx = __riscv_vfadd_vv_f32m2(lx, vx, VL), hy = __riscv_vfadd_vv_f32m2(ly, vy, VL), hz = __riscv_vfadd_vv_f32m2(lz, vz, VL);
        iak_normalize3_m2(&hx, &hy, &hz, VL);
        vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL);
        vfloat32m2_t ndl = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(nx, lx, VL), ny, ly, VL), nz, lz, VL);
        ndl = __riscv_vmerge_vvm_f32m2(z0, ndl, __riscv_vmfgt_vf_f32m2_b16(ndl, 0.f, VL), VL);
        vfloat32m2_t ndh = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(nx, hx, VL), ny, hy, VL), nz, hz, VL);
        ndh = __riscv_vmerge_vvm_f32m2(z0, ndh, __riscv_vmfgt_vf_f32m2_b16(ndh, 0.f, VL), VL);
        __riscv_vse32_v_f32m2(ndl_buf, ndl, VL);
        __riscv_vse32_v_f32m2(spec_buf, sgl_rvv_pow_sf_m2(ndh, 16.f, VL), VL);
    }

    /* Phase 2: diffuse (s1) and specular (s2) -> combined surface reflectance in buf0. */
    iak_sample2d_rows_rgb(samplers[1], varys + 4 * SIMT_MAXLANE, buf1, VL, 4, 5);
    iak_sample2d_rows_rgb(samplers[2], varys + 4 * SIMT_MAXLANE, buf2, VL, 4, 5);
    {
        int doff = iak_uoff(p, KB_diffuseColor), soff = iak_uoff(p, KB_specularColor);
        float dcx = doff >= 0 ? ustore[doff] : 1.f, dcy = doff >= 0 ? ustore[doff + 1] : 1.f, dcz = doff >= 0 ? ustore[doff + 2] : 1.f;
        float scx = soff >= 0 ? ustore[soff] : 1.f, scy = soff >= 0 ? ustore[soff + 1] : 1.f, scz = soff >= 0 ? ustore[soff + 2] : 1.f;
        vfloat32m2_t ndl = __riscv_vle32_v_f32m2(ndl_buf, VL), spec = __riscv_vle32_v_f32m2(spec_buf, VL);
        vfloat32m2_t dr = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1, VL), dcx, VL);
        vfloat32m2_t dg = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1 + SGL_SIMT_LANES, VL), dcy, VL);
        vfloat32m2_t db = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf1 + 2 * SGL_SIMT_LANES, VL), dcz, VL);
        vfloat32m2_t sr = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf2, VL), scx, VL);
        vfloat32m2_t sg = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf2 + SGL_SIMT_LANES, VL), scy, VL);
        vfloat32m2_t sb = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(buf2 + 2 * SGL_SIMT_LANES, VL), scz, VL);
        __riscv_vse32_v_f32m2(buf0, __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(dr, ndl, VL), sr, spec, VL), VL);
        __riscv_vse32_v_f32m2(buf0 + SGL_SIMT_LANES, __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(dg, ndl, VL), sg, spec, VL), VL);
        __riscv_vse32_v_f32m2(buf0 + 2 * SGL_SIMT_LANES, __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(db, ndl, VL), sb, spec, VL), VL);
    }

    /* Phase 3: projective light (s3) and falloff (s4) -> final output. */
    const float *up3 = iak_proj_uv_ptr(varys, 11, 8, 9, buf2, VL);
    iak_sample2d_rows_rgb(samplers[3], up3, buf1, VL, -1, -1);
    iak_sample2d_rows_rgb(samplers[4], varys + 8 * SIMT_MAXLANE, buf2, VL, 8, 9);
    for (int c = 0; c < 3; ++c) {
        vfloat32m2_t l = __riscv_vfmul_vv_f32m2(
            __riscv_vle32_v_f32m2(buf1 + c * SGL_SIMT_LANES, VL),
            __riscv_vle32_v_f32m2(buf2 + c * SGL_SIMT_LANES, VL), VL);
        __riscv_vse32_v_f32m2(&out[c * SIMT_MAXLANE],
            __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(buf0 + c * SGL_SIMT_LANES, VL), l, VL), VL);
    }
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], __riscv_vfmv_v_f_f32m2(1.f, VL), VL);
    return 1;
}
#undef IAK_V

/* Shared gl4es GL_GREATER alpha-test discard mask:
 *   if (floor(ca*255.) <= _gl4es_AlphaRef) discard;
 * Writes kill mask (1=discard, 0=keep) to out row 4. Bit-exact vs VM. */
static inline void iak_emit_atest(const glsl_program *p, const float *ustore,
                                  vfloat32m2_t ca, size_t VL, float *out)
{
    int aoff = iak_uoff(p, KB_AlphaRef);
    float aref = aoff >= 0 ? ustore[aoff] : 0.f;
    vfloat32m2_t a255 = __riscv_vfmul_vf_f32m2(ca, 255.f, VL);
    vfloat32m2_t afl = __riscv_vfcvt_f_x_v_f32m2(sgl_vfloor_i32m2(a255, VL), VL);
    vbool16_t kill = __riscv_vmfle_vf_f32m2_b16(afl, aref, VL);
    __riscv_vse32_v_f32m2(&out[4 * SIMT_MAXLANE],
        __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL),
                                 __riscv_vfmv_v_f_f32m2(1.f, VL), kill, VL), VL);
}

/* gl_FragColor = Color * texture2D(s0, TexCoord.xy) — non-projective modulate.
 * Layout: Color@0, TexCoord@4 (vec4, uses .xy). Common ambient/GUI path. */
static __attribute__((noinline)) int modulate2d_core(glsl_program *p, const float *varys, int vl,
                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                           const float *ustore, float *out, int with_atest)
{
    int su = iak_sunit(p, KB_TexSampler_0);
    const sgl_tex *t = (su >= 0 && su < GLSL_MAX_SAMPLERS) ? samplers[su] : samplers[0];
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float buf[4 * SGL_SIMT_LANES];
    iak_fetch_vary_rgba_buf(t, varys + 4 * SIMT_MAXLANE, buf, VL, 4, 5);
    if (with_atest && __builtin_expect(sgl_simt_discard_only, 0)) {
        iak_emit_atest(p, ustore, __riscv_vfmul_vv_f32m2(
            __riscv_vle32_v_f32m2(varys + 3 * SIMT_MAXLANE, VL), __riscv_vle32_v_f32m2(buf + 3 * SGL_SIMT_LANES, VL), VL), VL, out);
        return 1;
    }
    vfloat32m2_t cr = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf, VL), VL);
    vfloat32m2_t cg = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf + SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t cb = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[2 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf + 2 * SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t ca = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[3 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf + 3 * SGL_SIMT_LANES, VL), VL);
    if (!with_atest && sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (with_atest) iak_emit_atest(p, ustore, ca, VL, out);
    return 1;
}

static int glsl_fs_kernel_modulate2d(glsl_program *p, const float *varys, int vl,
                                     const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                     const float *ustore, float *out)
{
    return modulate2d_core(p, varys, vl, samplers, ustore, out, 0);
}

static int glsl_fs_kernel_modulate2d_atest(glsl_program *p, const float *varys, int vl,
                                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                           const float *ustore, float *out)
{
    return modulate2d_core(p, varys, vl, samplers, ustore, out, 1);
}

/* FPE: fColor.rgb *= textureCube(s0, tc0.xyz); alpha unchanged from Color. */
#define SGL_SAMPLE_CUBE_ONLY
#include "sg_sample_rvv.inc"
static int glsl_fs_kernel_modulate_cube(glsl_program *p, const float *varys, int vl,
                                        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                        const float *ustore, float *out)
{
    (void)ustore;
    int su = iak_sunit(p, KB_TexSampler_0);
    if (su < 0) su = iak_sunit(p, KB_SamplerCube_0);
    const sgl_tex *t = (su >= 0 && su < GLSL_MAX_SAMPLERS) ? samplers[su] : samplers[0];
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float cbuf[3 * SGL_SIMT_LANES];
    iak_cube_rgb_rows_m2(t, varys + 4 * SIMT_MAXLANE, cbuf, VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE],
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(cbuf, VL), VL), VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE],
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(cbuf + SGL_SIMT_LANES, VL), VL), VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE],
        __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[2 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(cbuf + 2 * SGL_SIMT_LANES, VL), VL), VL);
    /* alpha = Color.a (FPE does fColor.rgb *= cube; not full * texture) */
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE],
        __riscv_vle32_v_f32m2(&varys[3 * SIMT_MAXLANE], VL), VL);
    return 1;
}

/* Shared heatHaze body. vary layout:
 *   with_mask==0 (plain):         TexCoord_1@0, TexCoord_2@4  (nvaryf=8)
 *   with_mask==1 (mask):          TexCoord_0@0, TexCoord_1@4, TexCoord_2@8  (nvaryf=12)
 *   with_mask==2 (mask+vertex):   FrontColor@0, TexCoord_0@4, TexCoord_1@8, TexCoord_2@12 (nvaryf=16)
 * with_mask>=1 samples Sampler2D_2 as mask, KIL if any < 0, then multiplies the
 * normal by mask; kill written to out row 4. */
static __attribute__((noinline)) int heathaze_core(glsl_program *p, const float *varys, int vl,
                         const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                         const float *ustore, float *out, int with_mask)
{
    int s0 = iak_sunit(p, KB_Sampler2D_0);
    int s1 = iak_sunit(p, KB_Sampler2D_1);
    int s2 = with_mask ? iak_sunit(p, KB_Sampler2D_2) : -1;
    const sgl_tex *t0 = (s0 >= 0 && s0 < GLSL_MAX_SAMPLERS) ? samplers[s0] : samplers[0];
    const sgl_tex *t1 = (s1 >= 0 && s1 < GLSL_MAX_SAMPLERS) ? samplers[s1] : samplers[1];
    const sgl_tex *t2 = (s2 >= 0 && s2 < GLSL_MAX_SAMPLERS) ? samplers[s2] : 0;
    int e0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    int e1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
    int e21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    if (e0 < 0 || e1 < 0) return 0;
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float mbuf[4 * SGL_SIMT_LANES], nbuf[4 * SGL_SIMT_LANES];

    if (with_mask) {
        int tc0 = (with_mask == 2) ? 4 : 0;
        iak_fetch_vary_rgba_buf(t2, varys + tc0 * SIMT_MAXLANE, mbuf, VL, -1, -1);
        vfloat32m2_t mx = __riscv_vle32_v_f32m2(mbuf, VL);
        vfloat32m2_t my = __riscv_vle32_v_f32m2(mbuf + SGL_SIMT_LANES, VL);
        vfloat32m2_t mz = __riscv_vle32_v_f32m2(mbuf + 2 * SGL_SIMT_LANES, VL);
        vfloat32m2_t mw = __riscv_vle32_v_f32m2(mbuf + 3 * SGL_SIMT_LANES, VL);
        if (with_mask == 2) {
            mx = __riscv_vfmul_vv_f32m2(mx, __riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL), VL);
            my = __riscv_vfmul_vv_f32m2(my, __riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL), VL);
        }
        mx = __riscv_vfsub_vf_f32m2(mx, 0.01f, VL);
        my = __riscv_vfsub_vf_f32m2(my, 0.01f, VL);
        __riscv_vse32_v_f32m2(mbuf, mx, VL);
        __riscv_vse32_v_f32m2(mbuf + SGL_SIMT_LANES, my, VL);
        vbool16_t kill = __riscv_vmor_mm_b16(
            __riscv_vmor_mm_b16(__riscv_vmflt_vf_f32m2_b16(mx, 0.f, VL),
                                __riscv_vmflt_vf_f32m2_b16(my, 0.f, VL), VL),
            __riscv_vmor_mm_b16(__riscv_vmflt_vf_f32m2_b16(mz, 0.f, VL),
                                __riscv_vmflt_vf_f32m2_b16(mw, 0.f, VL), VL), VL);
        __riscv_vse32_v_f32m2(&out[4 * SIMT_MAXLANE],
            __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, VL), __riscv_vfmv_v_f_f32m2(1.f, VL), kill, VL), VL);
    }

    int nbase = with_mask * 4, t2base = nbase + 4;
    iak_fetch_vary_rgba_buf(t1, varys + nbase * SIMT_MAXLANE, nbuf, VL, -1, -1);
    {
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.f, VL);
        vfloat32m2_t nx, ny;
        if (!sgl_heathaze_deform) {
            nx = zero; ny = zero;
        } else {
            nx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(nbuf + 3 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            ny = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(nbuf + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            if (with_mask) {
                nx = __riscv_vfmul_vv_f32m2(nx, __riscv_vle32_v_f32m2(mbuf, VL), VL);
                ny = __riscv_vfmul_vv_f32m2(ny, __riscv_vle32_v_f32m2(mbuf + SGL_SIMT_LANES, VL), VL);
            }
        }
        vfloat32m2_t r0x = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(sgl_simt_frag_x, VL), ustore[e1 + 0], VL);
        vfloat32m2_t r0y = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(sgl_simt_frag_y, VL), ustore[e1 + 1], VL);
        r0x = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(nx, __riscv_vle32_v_f32m2(&varys[(t2base + 0) * SIMT_MAXLANE], VL), VL), r0x, VL);
        r0y = __riscv_vfadd_vv_f32m2(__riscv_vfmul_vv_f32m2(ny, __riscv_vle32_v_f32m2(&varys[(t2base + 1) * SIMT_MAXLANE], VL), VL), r0y, VL);
        r0x = __riscv_vfmul_vf_f32m2(__riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(r0x, 0.f, VL), 1.f, VL), ustore[e0 + 0], VL);
        r0y = __riscv_vfmul_vf_f32m2(__riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(r0y, 0.f, VL), 1.f, VL), ustore[e0 + 1], VL);
        __riscv_vse32_v_f32m2(mbuf, r0x, VL);
        __riscv_vse32_v_f32m2(mbuf + SGL_SIMT_LANES, r0y, VL);
    }

    iak_fetch_vary_rgb_buf(t0, mbuf, nbuf, VL, -1, -1);
    iak_emit_scale_gamma_pow_m2(out,
        __riscv_vle32_v_f32m2(nbuf, VL),
        __riscv_vle32_v_f32m2(nbuf + SGL_SIMT_LANES, VL),
        __riscv_vle32_v_f32m2(nbuf + 2 * SGL_SIMT_LANES, VL),
        __riscv_vfmv_v_f_f32m2(0.f, VL), p, ustore, e21, VL);
    return 1;
}

static int glsl_fs_kernel_heathaze(glsl_program *p, const float *varys, int vl,
                                   const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                   const float *ustore, float *out)
{
    return heathaze_core(p, varys, vl, samplers, ustore, out, 0);
}

static int glsl_fs_kernel_heathaze_mask(glsl_program *p, const float *varys, int vl,
                                        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                        const float *ustore, float *out)
{
    return heathaze_core(p, varys, vl, samplers, ustore, out, 1);
}

static int glsl_fs_kernel_heathaze_mask_vtx(glsl_program *p, const float *varys, int vl,
                                            const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                            const float *ustore, float *out)
{
    return heathaze_core(p, varys, vl, samplers, ustore, out, 2);
}

/* FPE: fColor *= tex2DProj0; fColor *= tex2DProj1 (+ optional GL_GREATER alpha test). */
static __attribute__((noinline)) int dual_proj_mul_core(glsl_program *p, const float *varys, int vl,
                              const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                              const float *ustore, float *out, int with_atest)
{
    int s0 = iak_sunit(p, KB_TexSampler_0);
    int s1 = iak_sunit(p, KB_TexSampler_1);
    const sgl_tex *t0 = (s0 >= 0 && s0 < GLSL_MAX_SAMPLERS) ? samplers[s0] : samplers[0];
    const sgl_tex *t1 = (s1 >= 0 && s1 < GLSL_MAX_SAMPLERS) ? samplers[s1] : samplers[1];
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float buf0[4 * SGL_SIMT_LANES], buf1[4 * SGL_SIMT_LANES], uv_tmp[2 * SGL_SIMT_LANES];
    const float *u0 = iak_proj_uv_ptr(varys, 7, 4, 5, uv_tmp, VL);
    iak_fetch_vary_rgba_buf(t0, u0, buf0, VL, -1, -1);
    const float *u1 = iak_proj_uv_ptr(varys, 11, 8, 9, uv_tmp, VL);
    iak_fetch_vary_rgba_buf(t1, u1, buf1, VL, -1, -1);

    vfloat32m2_t cr = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf0, VL), VL), __riscv_vle32_v_f32m2(buf1, VL), VL);
    vfloat32m2_t cg = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf0 + SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t cb = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[2 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf0 + 2 * SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + 2 * SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t ca = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(&varys[3 * SIMT_MAXLANE], VL), __riscv_vle32_v_f32m2(buf0 + 3 * SGL_SIMT_LANES, VL), VL), __riscv_vle32_v_f32m2(buf1 + 3 * SGL_SIMT_LANES, VL), VL);
    if (!with_atest && sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (with_atest) iak_emit_atest(p, ustore, ca, VL, out);
    return 1;
}

static int glsl_fs_kernel_dual_proj_mul(glsl_program *p, const float *varys, int vl,
                                        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                        const float *ustore, float *out)
{
    return dual_proj_mul_core(p, varys, vl, samplers, ustore, out, 0);
}

static int glsl_fs_kernel_dual_proj_mul_atest(glsl_program *p, const float *varys, int vl,
                                              const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                              const float *ustore, float *out)
{
    return dual_proj_mul_core(p, varys, vl, samplers, ustore, out, 1);
}

/* The REAL gl4es-emitted Doom 3 interaction shader (interaction.vfp -> GLSL ES):
 * cubemap normalised-light lookup, bump (DXT5nm: normal.x in .w), N.L, two
 * projected light/falloff textures, diffuse*color, specular via a dependent N.H
 * lookup table * specColor * (specmap*2), then colorScale + per-channel gamma pow.
 * 8 varyings (FrontColor + TexCoord_0..6 = 32 floats), 6x sampler2D + 1 samplerCube,
 * 3 vec4 uniforms (Fragment_ProgramEnv_0/1/21). This is what the menu/intro AND
 * in-game lighting actually run; the classifier's old "interaction" archetype
 * (5 varyings, normalize(), no cube) never matches it, so without this kernel core
 * lighting runs the per-pixel VM at 133 ops/fragment.
 *
 * Bit-exact vs the VM: every op mirrors the VM's IR execution â€” separate
 * vfmul/vfadd (NOT fused vfmacc) for the shader's * and + (the VM runs each IR op
 * with its own rounding, -ffp-contract=off), vfmul+vfmacc dot order matching
 * sgl_rvv_dot3_v2_m2, sgl_rvv_rsqrt_fast_m2 for inversesqrt, sgl_rvv_pow_m2 for pow,
 * sgl_rvv_sample2d_m2 for 2D/proj, and sgl_rvv_sample_cube_m2 for the cubemap
 * (same face-select as sample_cube_tex; SIMT VM also uses the RVV cube helper). */
#define GIK_V(f) __riscv_vle32_v_f32m2(&varys[(f) * SIMT_MAXLANE], VL)
/* Sample a 2D texture, or return the VM's missing-texture default {0,0,0,1} when the
 * sampler is unbound. Bit-exact vs the SIMT VM null path (glsl_simt.c:330-333 writes
 * literal 0/0/0/1; the proj null path returns the same via the scalar fallback). Lets
 * the interaction kernel handle materials lacking spec/bump/etc. instead of bailing to
 * the slow VM. Generic: optional-sampler handling is standard GLES2, not Doom3-specific. */
/* iu/iv name the texcoord's varying floats so the sampler gets this batch's
 * analytic derivatives (mip-LOD + aniso); pass iu=iv=-1 for a dependent or
 * projective/scaled coordinate, which falls back (NULL -> prior behaviour). */
/* Scalar-pointer ABI keeps the out-of-line sampler from preserving fifteen
 * whole vector registers per call. Transfer only the active lanes; this also
 * bounds the interaction kernel's code size independently of sampler size. */
/* 0: m2 C row sampler; 1: active-lane m2 (+optional asm); 2: m1 for batches that fit. */
int sgl_sampler_rows_enabled = (SGL_SIMT_LANES <= 8) ? 2 : 1;

/* Compile-time VLMAX constants: for VLEN <= 512, literal constants let GCC
 * emit vsetivli zero, VLMAX (0 dynamic vsetvli, QEMU vl_eq_vlmax=true inline
 * AVX2 TCG gvec + inline MO_128 without holding a live vl register). */
#if SGL_SIMT_LANES <= 31
#define SGL_RVV_VLMAX_CONST ((size_t)SGL_SIMT_LANES)
#else
#define SGL_RVV_VLMAX_CONST (__riscv_vsetvlmax_e32m2())
#endif
#if SGL_SIMT_LANES <= 62
#define SGL_RVV_VLMAX_M1_CONST ((size_t)(SGL_SIMT_LANES / 2))
#else
#define SGL_RVV_VLMAX_M1_CONST (__riscv_vsetvlmax_e32m1())
#endif

static inline int iak_is_1d_fast(const sgl_tex *s)
{
    return s->h == 1 && !s->is_depth && !sgl_sampler_mixed_filter(s) &&
           !SGL_WRAP_HAS_MIRROR(s->wrap) && s->nmip <= 1 &&
           s->max_aniso <= 1.f && !sgl_rvv_mag_downgrade_enabled;
}

static inline int iak_m1_pad_safe(const sgl_tex *t, int has_deriv)
{
    if (!t || t->is_depth) return 0;
    if (has_deriv) return 1;
    if (sgl_sampler_mixed_filter(t)) return 0;
    if (t->min_filter != 1) return 1;
    if (sgl_rvv_mag_downgrade_enabled) return 0;
    if (sgl_mip_enabled && t->mip_filter && t->nmip > 1) return 0;
    return 1;
}

static __attribute__((noinline)) void iak_sample2d_rows_m1(const sgl_tex *s,
                                           const float *uv, float *rgba,
                                           size_t VL, int iu, int iv)
{
    const float inv255 = 1.f / 255.f;
    sgl_uv_deriv d;
    const sgl_uv_deriv *duv = iak_uv_deriv(iu, iv, &d);
    const size_t VLM1 = SGL_RVV_VLMAX_M1_CONST;
    if (__builtin_expect(VL > 0 && iak_m1_pad_safe(s, duv != 0), 1)) {
        vfloat32m1_t u, v;
        if (VL == VLM1) {
            u = __riscv_vle32_v_f32m1(uv, VLM1);
            v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m1(uv + SGL_SIMT_LANES, VLM1);
        } else {
            vbool32_t act = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VLM1), (uint32_t)VL, VLM1);
            u = __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[0], VLM1), uv, VLM1);
            v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[SGL_SIMT_LANES], VLM1), uv + SGL_SIMT_LANES, VLM1);
        }
        vfloat32m1_t r, g, b, a;
        sgl_rvv_sample2d_m1(s, u, v, VLM1, inv255, s->min_filter, s->wrap, duv, &r, &g, &b, &a);
        __riscv_vse32_v_f32m1(rgba, r, VLM1);
        __riscv_vse32_v_f32m1(rgba + SGL_SIMT_LANES, g, VLM1);
        __riscv_vse32_v_f32m1(rgba + 2 * SGL_SIMT_LANES, b, VLM1);
        __riscv_vse32_v_f32m1(rgba + 3 * SGL_SIMT_LANES, a, VLM1);
        return;
    }
    sgl_rvv_sample2d_cold_rows_m1(s, uv, rgba, VL, inv255, s->min_filter, s->wrap, duv, 15);
}

#ifndef SGL_SAMPLER_ASM_DEFAULT
#define SGL_SAMPLER_ASM_DEFAULT 0   /* bit-exact but 7-16% slower than GCC on TCG (asm_sampler_bench) */
#endif
int sgl_sampler_asm_enabled = SGL_SAMPLER_ASM_DEFAULT;
unsigned long sgl_dbg_asm_bilinear_calls;   /* diagnostic: racy across harts by design */
static int iak_sample2d_rows_asm(const sgl_tex *s, const float *uv, float *rgba,
                                 size_t VL, float inv255, int iu, int iv)
{
    if (s->is_depth || s->min_filter != 1 || sgl_sampler_mixed_filter(s) ||
        (s->wrap & SGL_WRAP_EXPLICIT) || s->microtile) return 0;
    const uint32_t *texels = s->texels;
    long tw = s->w, th = s->h;
    sgl_uv_deriv d;
    const sgl_uv_deriv *duv = iak_uv_deriv(iu, iv, &d);
    if (duv) {
        float aniso = s->max_aniso; if (aniso < 1.f) aniso = 1.f;
        if (aniso > 1.f) return 0;
        if (sgl_mip_enabled && s->mip_filter && s->nmip > 1) {
            float dudx = duv->dudx * (float)s->w, dvdx = duv->dvdx * (float)s->h;
            float dudy = duv->dudy * (float)s->w, dvdy = duv->dvdy * (float)s->h;
            float sx = dudx*dudx + dvdx*dvdx, sy = dudy*dudy + dvdy*dvdy;
            float frac;
            int lod = sgl_rvv_pick_lod(s, __builtin_sqrtf(sx > sy ? sx : sy), &frac);
            if (lod > 0) {
                if (s->mip_filter == 2 && sgl_mip_trilinear_enabled && frac > 0.f && lod + 1 < s->nmip)
                    return 0;
                if (lod < s->nmip && s->mips && s->mips[lod].texels) {
                    if ((s->mip_microtile_mask >> lod) & 1u) return 0;
                    tw = s->mips[lod].w; th = s->mips[lod].h; texels = s->mips[lod].texels;
                }
            }
        }
    } else if ((sgl_rvv_mag_downgrade_enabled || (sgl_mip_enabled && s->nmip > 1)) && VL >= 2) {
        return 0;
    }
    ++sgl_dbg_asm_bilinear_calls;
    sgl_asm_bilinear_rows_m2(texels, tw, th, uv, rgba, VL,
                             (s->wrap ? SGL_ASM_WRAP : 0) |
                             (sgl_rvv_coherent_gather_enabled ? SGL_ASM_COHERENT : 0),
                             (long)(SGL_SIMT_LANES * sizeof(float)), inv255);
    return 1;
}

/* Shared out-of-line fallback for partial-lane m2 batches (VL < VLMAX) and
 * rare 3-channel asm-sampler copies so full-width dispatchers stay frame-free. */
static __attribute__((noinline)) int iak_sample2d_rows_asm_sub(
        const sgl_tex *s, const float *uv, float *dst, size_t VL,
        int iu, int iv, int is_gba)
{
    float rgba[4 * SGL_SIMT_LANES];
    if (!iak_sample2d_rows_asm(s, uv, rgba, VL, 1.f / 255.f, iu, iv)) return 0;
    const float *src = rgba + (is_gba ? SGL_SIMT_LANES : 0);
    __riscv_vse32_v_f32m2(dst, __riscv_vle32_v_f32m2(src, VL), VL);
    __riscv_vse32_v_f32m2(dst + SGL_SIMT_LANES, __riscv_vle32_v_f32m2(src + SGL_SIMT_LANES, VL), VL);
    __riscv_vse32_v_f32m2(dst + 2 * SGL_SIMT_LANES, __riscv_vle32_v_f32m2(src + 2 * SGL_SIMT_LANES, VL), VL);
    return 1;
}

static __attribute__((noinline)) void iak_sample2d_rows_partial(
        const sgl_tex *s, const float *uv, float *dst, size_t VL,
        int iu, int iv, int chan_mask)
{
    const float inv255 = 1.f / 255.f;
    sgl_uv_deriv d;
    const float *uvp = uv;
    float uv2[2 * SGL_SIMT_LANES];
    if (iak_is_1d_fast(s)) {
        vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, VL);
        __riscv_vse32_v_f32m2(uv2, u, VL);
        __riscv_vse32_v_f32m2(uv2 + SGL_SIMT_LANES, u, VL);
        uvp = uv2;
    }
    if (chan_mask == 14) {
        float rgba[4 * SGL_SIMT_LANES];
        sgl_rvv_sample2d_cold_rows_m2(s, uvp, rgba, VL, inv255, s->min_filter, s->wrap,
                                      iak_uv_deriv(iu, iv, &d), 14);
        __riscv_vse32_v_f32m2(dst, __riscv_vle32_v_f32m2(rgba + SGL_SIMT_LANES, VL), VL);
        __riscv_vse32_v_f32m2(dst + SGL_SIMT_LANES, __riscv_vle32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, VL), VL);
        __riscv_vse32_v_f32m2(dst + 2 * SGL_SIMT_LANES, __riscv_vle32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, VL), VL);
    } else {
        sgl_rvv_sample2d_cold_rows_m2(s, uvp, dst, VL, inv255, s->min_filter, s->wrap,
                                      iak_uv_deriv(iu, iv, &d), chan_mask);
    }
}

/* Full-width vsetvlmax_e32m2 samplers (0 dynamic vsetvli -> QEMU vl_eq_vlmax
 * inline AVX2 TCG gvec + inline MO_128 vle32/vse32). */
static __attribute__((noinline)) void iak_sample2d_rows_full(
        const sgl_tex *s, const float *uv, float *rgba, int iu, int iv)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, VL);
    vfloat32m2_t v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, VL);
    vfloat32m2_t r, g, b, a;
    sgl_uv_deriv d;
    sgl_rvv_sample2d_m2(s, u, v, VL, 1.f / 255.f, s->min_filter, s->wrap,
                        iak_uv_deriv(iu, iv, &d), &r, &g, &b, &a);
    __riscv_vse32_v_f32m2(rgba, r, VL);
    __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, VL);
    __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, VL);
    __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, VL);
}

static __attribute__((noinline)) void iak_sample2d_rows(const sgl_tex *s,
                                           const float *uv, float *rgba,
                                           size_t VL, int iu, int iv)
{
    if (__builtin_expect(!s, 0)) { iak_fill_null_tex_f(rgba, 4, 1, VL); return; }
    if (__builtin_expect(sgl_sampler_asm_enabled && sgl_sampler_rows_enabled, 0) &&
        iak_sample2d_rows_asm(s, uv, rgba, VL, 1.f / 255.f, iu, iv))
        return;
    if (__builtin_expect(VL == SGL_RVV_VLMAX_E32M2, 1)) {
        iak_sample2d_rows_full(s, uv, rgba, iu, iv);
        return;
    }
    if (sgl_sampler_rows_enabled == 2 && VL <= SGL_RVV_VLMAX_E32M1) {
        iak_sample2d_rows_m1(s, uv, rgba, VL, iu, iv);
        return;
    }
    iak_sample2d_rows_partial(s, uv, rgba, VL, iu, iv, 15);
}

SGL_RVV_ALWAYS_INLINE void iak_sample2d_or_default(const sgl_tex *s, vfloat32m2_t u, vfloat32m2_t v,
                                           size_t VL, float inv255, int iu, int iv,
                                           vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    (void)inv255;
    if (s) {
        float uv[2 * SGL_SIMT_LANES], rgba[4 * SGL_SIMT_LANES];
        __riscv_vse32_v_f32m2(uv, u, VL);
        __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, v, VL);
        iak_sample2d_rows(s, uv, rgba, VL, iu, iv);
        *r = __riscv_vle32_v_f32m2(rgba, VL);
        *g = __riscv_vle32_v_f32m2(rgba + SGL_SIMT_LANES, VL);
        *b = __riscv_vle32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, VL);
        *a = __riscv_vle32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, VL);
    } else {
        vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, VL);
        *r = z; *g = z; *b = z; *a = __riscv_vfmv_v_f_f32m2(1.f, VL);
    }
}

static __attribute__((noinline)) void iak_sample2d_rows_gba_m1(const sgl_tex *s,
                                           const float *uv, float *gba,
                                           size_t VL, int iu, int iv)
{
    const float inv255 = 1.f / 255.f;
    sgl_uv_deriv d;
    const sgl_uv_deriv *duv = iak_uv_deriv(iu, iv, &d);
    const size_t VLM1 = SGL_RVV_VLMAX_M1_CONST;
    if (__builtin_expect(VL > 0 && iak_m1_pad_safe(s, duv != 0), 1)) {
        vfloat32m1_t u, v;
        if (VL == VLM1) {
            u = __riscv_vle32_v_f32m1(uv, VLM1);
            v = __riscv_vle32_v_f32m1(uv + SGL_SIMT_LANES, VLM1);
        } else {
            vbool32_t act = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VLM1), (uint32_t)VL, VLM1);
            u = __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[0], VLM1), uv, VLM1);
            v = __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[SGL_SIMT_LANES], VLM1), uv + SGL_SIMT_LANES, VLM1);
        }
        vfloat32m1_t g, b, a;
        sgl_rvv_sample2d_m1(s, u, v, VLM1, inv255, s->min_filter, s->wrap, duv, (vfloat32m1_t *)0, &g, &b, &a);
        __riscv_vse32_v_f32m1(gba, g, VLM1);
        __riscv_vse32_v_f32m1(gba + SGL_SIMT_LANES, b, VLM1);
        __riscv_vse32_v_f32m1(gba + 2 * SGL_SIMT_LANES, a, VLM1);
        return;
    }
    float rgba[4 * SGL_SIMT_LANES];
    sgl_rvv_sample2d_cold_rows_m1(s, uv, rgba, VL, inv255, s->min_filter, s->wrap, duv, 14);
    __riscv_vse32_v_f32m1(gba, __riscv_vle32_v_f32m1(rgba + SGL_SIMT_LANES, VL), VL);
    __riscv_vse32_v_f32m1(gba + SGL_SIMT_LANES, __riscv_vle32_v_f32m1(rgba + 2 * SGL_SIMT_LANES, VL), VL);
    __riscv_vse32_v_f32m1(gba + 2 * SGL_SIMT_LANES, __riscv_vle32_v_f32m1(rgba + 3 * SGL_SIMT_LANES, VL), VL);
}

static __attribute__((noinline)) void iak_sample2d_rows_gba_full(
        const sgl_tex *s, const float *uv, float *gba, int iu, int iv)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, VL);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, VL);
    vfloat32m2_t g, b, a;
    sgl_uv_deriv d;
    sgl_rvv_sample2d_m2(s, u, v, VL, 1.f / 255.f, s->min_filter, s->wrap,
                        iak_uv_deriv(iu, iv, &d), (vfloat32m2_t *)0, &g, &b, &a);
    __riscv_vse32_v_f32m2(gba, g, VL);
    __riscv_vse32_v_f32m2(gba + SGL_SIMT_LANES, b, VL);
    __riscv_vse32_v_f32m2(gba + 2 * SGL_SIMT_LANES, a, VL);
}

static __attribute__((noinline)) void iak_sample2d_rows_gba(const sgl_tex *s,
                                           const float *uv, float *gba,
                                           size_t VL, int iu, int iv)
{
    if (__builtin_expect(!s, 0)) { iak_fill_null_tex_f(gba, 3, 1, VL); return; }
    if (__builtin_expect(sgl_sampler_asm_enabled && sgl_sampler_rows_enabled, 0) &&
        iak_sample2d_rows_asm_sub(s, uv, gba, VL, iu, iv, 1))
        return;
    if (__builtin_expect(VL == SGL_RVV_VLMAX_E32M2, 1)) {
        iak_sample2d_rows_gba_full(s, uv, gba, iu, iv);
        return;
    }
    if (sgl_sampler_rows_enabled == 2 && VL <= SGL_RVV_VLMAX_E32M1) {
        iak_sample2d_rows_gba_m1(s, uv, gba, VL, iu, iv);
        return;
    }
    iak_sample2d_rows_partial(s, uv, gba, VL, iu, iv, 14);
}

SGL_RVV_ALWAYS_INLINE void iak_sample2d_vary_gba(const sgl_tex *s, const float *uv,
        size_t vl, float inv255, int iu, int iv,
        vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    (void)inv255;
    if (!s) {
        *g = *b = __riscv_vfmv_v_f_f32m2(0.f, vl); *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
        return;
    }
    float gba[3 * SGL_SIMT_LANES];
    iak_sample2d_rows_gba(s, uv, gba, vl, iu, iv);
    *g = __riscv_vle32_v_f32m2(gba, vl);
    *b = __riscv_vle32_v_f32m2(gba + SGL_SIMT_LANES, vl);
    *a = __riscv_vle32_v_f32m2(gba + 2 * SGL_SIMT_LANES, vl);
}

SGL_RVV_ALWAYS_INLINE void iak_sample2d_vary(const sgl_tex *s, const float *uv,
        size_t vl, float inv255, int iu, int iv, vfloat32m2_t *r, vfloat32m2_t *g,
        vfloat32m2_t *b, vfloat32m2_t *a)
{
    (void)inv255;
    if (!s) {
        *r = *g = *b = __riscv_vfmv_v_f_f32m2(0.f, vl); *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
        return;
    }
    float rgba[4 * SGL_SIMT_LANES];
    iak_sample2d_rows(s, uv, rgba, vl, iu, iv);
    *r = __riscv_vle32_v_f32m2(rgba, vl);
    *g = __riscv_vle32_v_f32m2(rgba + SGL_SIMT_LANES, vl);
    *b = __riscv_vle32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, vl);
    *a = __riscv_vle32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, vl);
}

static __attribute__((noinline)) void iak_sample2d_rows_rgb_m1(const sgl_tex *s,
                                           const float *uv, float *rgb,
                                           size_t VL, int iu, int iv)
{
    const float inv255 = 1.f / 255.f;
    sgl_uv_deriv d;
    const sgl_uv_deriv *duv = iak_uv_deriv(iu, iv, &d);
    const size_t VLM1 = SGL_RVV_VLMAX_M1_CONST;
    if (__builtin_expect(VL > 0 && iak_m1_pad_safe(s, duv != 0), 1)) {
        vfloat32m1_t u, v;
        if (VL == VLM1) {
            u = __riscv_vle32_v_f32m1(uv, VLM1);
            v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m1(uv + SGL_SIMT_LANES, VLM1);
        } else {
            vbool32_t act = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VLM1), (uint32_t)VL, VLM1);
            u = __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[0], VLM1), uv, VLM1);
            v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m1_tumu(act, __riscv_vfmv_v_f_f32m1(uv[SGL_SIMT_LANES], VLM1), uv + SGL_SIMT_LANES, VLM1);
        }
        vfloat32m1_t r, g, b;
        sgl_rvv_sample2d_m1(s, u, v, VLM1, inv255, s->min_filter, s->wrap, duv, &r, &g, &b, (vfloat32m1_t *)0);
        __riscv_vse32_v_f32m1(rgb, r, VLM1);
        __riscv_vse32_v_f32m1(rgb + SGL_SIMT_LANES, g, VLM1);
        __riscv_vse32_v_f32m1(rgb + 2 * SGL_SIMT_LANES, b, VLM1);
        return;
    }
    sgl_rvv_sample2d_cold_rows_m1(s, uv, rgb, VL, inv255, s->min_filter, s->wrap, duv, 7);
}

static __attribute__((noinline)) void iak_sample2d_rows_rgb_full(
        const sgl_tex *s, const float *uv, float *rgb, int iu, int iv)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, VL);
    vfloat32m2_t v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, VL);
    vfloat32m2_t r, g, b;
    sgl_uv_deriv d;
    sgl_rvv_sample2d_m2(s, u, v, VL, 1.f / 255.f, s->min_filter, s->wrap,
                        iak_uv_deriv(iu, iv, &d), &r, &g, &b, (vfloat32m2_t *)0);
    __riscv_vse32_v_f32m2(rgb, r, VL);
    __riscv_vse32_v_f32m2(rgb + SGL_SIMT_LANES, g, VL);
    __riscv_vse32_v_f32m2(rgb + 2 * SGL_SIMT_LANES, b, VL);
}

static __attribute__((noinline)) void iak_sample2d_rows_rgb_q15_full(
        const sgl_tex *s, const float *uv, uint32_t *rgb, int iu, int iv)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    if (__builtin_expect(!s, 0)) {
        vuint32m2_t z = __riscv_vmv_v_x_u32m2(0u, VL);
        __riscv_vse32_v_u32m2(rgb, z, VL);
        __riscv_vse32_v_u32m2(rgb + SGL_SIMT_LANES, z, VL);
        __riscv_vse32_v_u32m2(rgb + 2 * SGL_SIMT_LANES, z, VL);
        return;
    }
    vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, VL);
    vfloat32m2_t v = iak_is_1d_fast(s) ? u : __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, VL);
    vuint32m2_t r, g, b;
    sgl_uv_deriv d;
    sgl_rvv_sample2d_rgb_q15_m2(s, u, v, VL, s->min_filter, s->wrap,
                                iak_uv_deriv(iu, iv, &d), &r, &g, &b);
    __riscv_vse32_v_u32m2(rgb, r, VL);
    __riscv_vse32_v_u32m2(rgb + SGL_SIMT_LANES, g, VL);
    __riscv_vse32_v_u32m2(rgb + 2 * SGL_SIMT_LANES, b, VL);
}

SGL_RVV_ALWAYS_INLINE void iak_fetch_vary_rgb_q15_full(
        const sgl_tex *s, const float *uv, uint32_t *rgb, int iu, int iv)
{
    iak_sample2d_rows_rgb_q15_full(s, uv, rgb, iu, iv);
}

static __attribute__((noinline)) void iak_sample2d_rows_rgb(const sgl_tex *s,
                                           const float *uv, float *rgb,
                                           size_t VL, int iu, int iv)
{
    if (__builtin_expect(!s, 0)) { iak_fill_null_tex_f(rgb, 3, 0, VL); return; }
    if (__builtin_expect(sgl_sampler_asm_enabled && sgl_sampler_rows_enabled, 0) &&
        iak_sample2d_rows_asm_sub(s, uv, rgb, VL, iu, iv, 0))
        return;
    if (__builtin_expect(VL == SGL_RVV_VLMAX_E32M2, 1)) {
        iak_sample2d_rows_rgb_full(s, uv, rgb, iu, iv);
        return;
    }
    if (sgl_sampler_rows_enabled == 2 && VL <= SGL_RVV_VLMAX_E32M1) {
        iak_sample2d_rows_rgb_m1(s, uv, rgb, VL, iu, iv);
        return;
    }
    iak_sample2d_rows_partial(s, uv, rgb, VL, iu, iv, 7);
}

/* Out-of-line cubemap row helpers: keep caller kernels spill-free. */
static __attribute__((noinline)) void iak_cube_rgb_rows_m2(
        const sgl_tex *sc, const float *xyz, float *rgb, size_t VL)
{
    vfloat32m2_t dx = __riscv_vle32_v_f32m2(xyz, VL);
    vfloat32m2_t dy = __riscv_vle32_v_f32m2(xyz + SGL_SIMT_LANES, VL);
    vfloat32m2_t dz = __riscv_vle32_v_f32m2(xyz + 2 * SGL_SIMT_LANES, VL);
    vfloat32m2_t cr, cg, cb;
    sgl_cube_faces_m2(sc, dx, dy, dz, VL, 1.f / 255.f, &cr, &cg, &cb, (vfloat32m2_t *)0);
    __riscv_vse32_v_f32m2(rgb, cr, VL);
    __riscv_vse32_v_f32m2(rgb + SGL_SIMT_LANES, cg, VL);
    __riscv_vse32_v_f32m2(rgb + 2 * SGL_SIMT_LANES, cb, VL);
}

static __attribute__((noinline)) void iak_cube_rgba_rows_m2(
        const sgl_tex *sc, const float *xyz, float *rgba, size_t VL)
{
    vfloat32m2_t dx = __riscv_vle32_v_f32m2(xyz, VL);
    vfloat32m2_t dy = __riscv_vle32_v_f32m2(xyz + SGL_SIMT_LANES, VL);
    vfloat32m2_t dz = __riscv_vle32_v_f32m2(xyz + 2 * SGL_SIMT_LANES, VL);
    vfloat32m2_t cr, cg, cb, ca;
    sgl_cube_faces_m2(sc, dx, dy, dz, VL, 1.f / 255.f, &cr, &cg, &cb, &ca);
    __riscv_vse32_v_f32m2(rgba, cr, VL);
    __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, cg, VL);
    __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, cb, VL);
    __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, ca, VL);
}

SGL_RVV_ALWAYS_INLINE void iak_fetch_vary_gba_buf(const sgl_tex *s, const float *uv,
        float *gba, size_t VL, int iu, int iv)
{
    iak_sample2d_rows_gba(s, uv, gba, VL, iu, iv);
}

/* Compaction is bit-exact whenever s4/s5/s6 do not use the cross-lane endpoint
 * LOD/filter estimate (which only runs when duv==NULL and mixed_filter,
 * mag_downgrade, or mipmaps are active on that sampler). */
static inline int iak_tex_compact_safe(const sgl_tex *t, int has_deriv)
{
    if (!t || has_deriv) return 1;
    if (sgl_sampler_mixed_filter(t)) return 0;
    if (t->min_filter != 1) return 1;
    if (sgl_rvv_mag_downgrade_enabled) return 0;
    if (sgl_mip_enabled && t->mip_filter && t->nmip > 1) return 0;
    return 1;
}

static __attribute__((noinline)) int iak_compact_safe(const sgl_tex *s4, const sgl_tex *s5,
                                   const sgl_tex *s6, int has_spec)
{
    int hd = sgl_simt_deriv_valid;
    if (!iak_tex_compact_safe(s4, hd)) return 0;
    if (has_spec && (!iak_tex_compact_safe(s5, hd) || !iak_tex_compact_safe(s6, 0)))
        return 0;
    return 1;
}

static inline int iak_cube_compact_safe(const sgl_tex *sc)
{
    if (!sc) return 1;
    if (sgl_norm_cube_analytic && sc->is_norm_cube) return 1;
    if (sc->is_cube) {
        for (int f = 0; f < 6; ++f)
            if (sc->cube_faces[f] && !iak_tex_compact_safe(sc->cube_faces[f], 0))
                return 0;
        return 1;
    }
    return iak_tex_compact_safe(sc, 0);
}

static __attribute__((noinline)) int iak_att_compact_safe(
        const sgl_tex *sc, const sgl_tex *s1, const sgl_tex *s3,
        const sgl_tex *s4, const sgl_tex *s5, const sgl_tex *s6, int has_spec)
{
    int hd = sgl_simt_deriv_valid;
    if (!iak_cube_compact_safe(sc)) return 0;
    if (!iak_tex_compact_safe(s1, hd)) return 0;
    if (s3 && !iak_tex_compact_safe(s3, 0)) return 0;
    return iak_compact_safe(s4, s5, s6, has_spec);
}

/* Per-hart cached 1025-entry gamma LUT keyed on scalar uniform gw.
 * Race-free across worker harts via SG_FRAG_TLS. For gw >= 0.8f, uniform
 * indexing c*1024 stays < 0.5/255 across [0,1]; for gw == 0.5f, vfsqrt is a
 * single op and exact; for 0 < gw < 0.8f, sqrt(c)*1024 with lut[i] =
 * pow(i/1024, 2*gw) keeps error < 0.25/255 near black where x^gw is steep. */
typedef struct {
    float gw;
    uint8_t sqrt_idx;
    float lut[1025];
    uint32_t lut_u8[1025];
} sgl_gamma_lut_cache;
static SG_FRAG_TLS sgl_gamma_lut_cache sgl_gamma_tls;

static __attribute__((noinline)) const sgl_gamma_lut_cache *sgl_gamma_lut_fill(float gw, int sqrt_idx)
{
    sgl_gamma_lut_cache *c = &sgl_gamma_tls;
    float exp = sqrt_idx ? (gw + gw) : gw;
    c->lut[0] = 0.f;
    c->lut_u8[0] = 0u;
    for (int i = 1; i < 1024; ++i) {
        float v = sgl_math_pow_f((float)i * (1.f / 1024.f), exp);
        c->lut[i] = v;
        c->lut_u8[i] = (uint32_t)(v * 255.f + 0.5f);
    }
    c->lut[1024] = 1.f;
    c->lut_u8[1024] = 255u;
    c->gw = gw;
    c->sqrt_idx = (uint8_t)sqrt_idx;
    return c;
}

static inline const sgl_gamma_lut_cache *sgl_gamma_lut_get(float gw, int sqrt_idx)
{
    const sgl_gamma_lut_cache *c = &sgl_gamma_tls;
    if (__builtin_expect(c->gw == gw && c->sqrt_idx == (uint8_t)sqrt_idx, 1))
        return c;
    return sgl_gamma_lut_fill(gw, sqrt_idx);
}

static inline vfloat32m2_t sgl_gamma_lut_lookup_m2(const float *lut, vfloat32m2_t c, size_t VL)
{
    vuint32m2_t idx = __riscv_vfcvt_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(c, 1024.f, VL), VL);
    return __riscv_vluxei32_v_f32m2(lut, __riscv_vsll_vx_u32m2(idx, 2, VL), VL);
}

static inline vuint32m2_t sgl_gamma_lut_lookup_u8_m2(const uint32_t *lut_u8, vfloat32m2_t c, size_t VL)
{
    vuint32m2_t idx = __riscv_vfcvt_xu_f_v_u32m2(__riscv_vfmul_vf_f32m2(c, 1024.f, VL), VL);
    return __riscv_vluxei32_v_u32m2(lut_u8, __riscv_vsll_vx_u32m2(idx, 2, VL), VL);
}

static inline vfloat32m1_t sgl_gamma_lut_lookup_m1(const float *lut, vfloat32m1_t c, size_t VL)
{
    vuint32m1_t idx = __riscv_vfcvt_xu_f_v_u32m1(__riscv_vfmul_vf_f32m1(c, 1024.f, VL), VL);
    return __riscv_vluxei32_v_f32m1(lut, __riscv_vsll_vx_u32m1(idx, 2, VL), VL);
}

static inline vuint32m1_t sgl_gamma_lut_lookup_u8_m1(const uint32_t *lut_u8, vfloat32m1_t c, size_t VL)
{
    vuint32m1_t idx = __riscv_vfcvt_xu_f_v_u32m1(__riscv_vfmul_vf_f32m1(c, 1024.f, VL), VL);
    return __riscv_vluxei32_v_u32m1(lut_u8, __riscv_vsll_vx_u32m1(idx, 2, VL), VL);
}

/* Out-of-line exact gamma pow fallback (sgl_gamma_lut == 0 or gw <= 0): keeps
 * the 3x log2/exp2 chains out of the hot interaction kernel's register allocator. */
static __attribute__((noinline)) void iak_gamma_pow_rows_m2(float *out, float gw, size_t VL)
{
    vfloat32m2_t r = __riscv_vle32_v_f32m2(&out[0 * SIMT_MAXLANE], VL);
    vfloat32m2_t g = __riscv_vle32_v_f32m2(&out[1 * SIMT_MAXLANE], VL);
    vfloat32m2_t b = __riscv_vle32_v_f32m2(&out[2 * SIMT_MAXLANE], VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], sgl_rvv_pow_sf_m2(r, gw, VL), VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], sgl_rvv_pow_sf_m2(g, gw, VL), VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], sgl_rvv_pow_sf_m2(b, gw, VL), VL);
}

static __attribute__((noinline)) void iak_gamma_pow_rows_m1(float *rgb, float gw, size_t VL)
{
    vfloat32m1_t r = __riscv_vle32_v_f32m1(rgb, VL);
    vfloat32m1_t g = __riscv_vle32_v_f32m1(rgb + SGL_SIMT_LANES, VL);
    vfloat32m1_t b = __riscv_vle32_v_f32m1(rgb + 2 * SGL_SIMT_LANES, VL);
    __riscv_vse32_v_f32m1(rgb, sgl_rvv_pow_sf_m1(r, gw, VL), VL);
    __riscv_vse32_v_f32m1(rgb + SGL_SIMT_LANES, sgl_rvv_pow_sf_m1(g, gw, VL), VL);
    __riscv_vse32_v_f32m1(rgb + 2 * SGL_SIMT_LANES, sgl_rvv_pow_sf_m1(b, gw, VL), VL);
}

/* Shared clamped-RGB gamma + optional direct packed u8 RGB/RGBA8 output epilogue.
 * `want_u8_mode` and `gamma_cache` must be pre-resolved by the caller while zero
 * vectors are live so __emutls_get_address never fires across live vector regs. */
SGL_RVV_ALWAYS_INLINE int iak_emit_gamma_out_m2(
        float *out, vfloat32m2_t tr, vfloat32m2_t tg, vfloat32m2_t tb,
        vfloat32m2_t ta, int has_alpha, int want_u8_mode,
        float gw, const sgl_gamma_lut_cache *gamma_cache, size_t VL)
{
    int want_u8 = has_alpha ? want_u8_mode : (want_u8_mode == 1);
    if (want_u8 && (gw == 1.f || (sgl_gamma_lut && gw > 0.f))) {
        vuint32m2_t R, G, B;
        if (gw == 1.f || gw == 0.5f) {
            if (gw == 0.5f) {
                tr = __riscv_vfsqrt_v_f32m2(tr, VL);
                tg = __riscv_vfsqrt_v_f32m2(tg, VL);
                tb = __riscv_vfsqrt_v_f32m2(tb, VL);
            }
            R = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(tr, 255.f, VL), 0.5f, VL), VL);
            G = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(tg, 255.f, VL), 0.5f, VL), VL);
            B = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(tb, 255.f, VL), 0.5f, VL), VL);
        } else {
            const uint32_t *lut_u8 = gamma_cache->lut_u8;
            if (gw < 0.8f) {
                tr = __riscv_vfsqrt_v_f32m2(tr, VL);
                tg = __riscv_vfsqrt_v_f32m2(tg, VL);
                tb = __riscv_vfsqrt_v_f32m2(tb, VL);
            }
            R = sgl_gamma_lut_lookup_u8_m2(lut_u8, tr, VL);
            G = sgl_gamma_lut_lookup_u8_m2(lut_u8, tg, VL);
            B = sgl_gamma_lut_lookup_u8_m2(lut_u8, tb, VL);
        }
        vuint32m2_t pk = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(R, __riscv_vsll_vx_u32m2(G, 8, VL), VL),
            __riscv_vsll_vx_u32m2(B, 16, VL), VL);
        if (has_alpha && want_u8_mode == 2)
            pk = __riscv_vor_vv_u32m2(pk, __riscv_vsll_vx_u32m2(iak_quant_u8_m2(ta, VL), 24, VL), VL);
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vreinterpret_v_u32m2_f32m2(pk), VL);
        return 3;
    }
    if (has_alpha) __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ta, VL);
    if (gw == 1.f) {
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
    } else if (sgl_gamma_lut && gw > 0.f) {
        if (gw == 0.5f) {
            tr = __riscv_vfsqrt_v_f32m2(tr, VL);
            tg = __riscv_vfsqrt_v_f32m2(tg, VL);
            tb = __riscv_vfsqrt_v_f32m2(tb, VL);
        } else if (gw >= 0.8f) {
            const float *gamma_lut = gamma_cache->lut;
            tr = sgl_gamma_lut_lookup_m2(gamma_lut, tr, VL);
            tg = sgl_gamma_lut_lookup_m2(gamma_lut, tg, VL);
            tb = sgl_gamma_lut_lookup_m2(gamma_lut, tb, VL);
        } else {
            const float *gamma_lut = gamma_cache->lut;
            tr = sgl_gamma_lut_lookup_m2(gamma_lut, __riscv_vfsqrt_v_f32m2(tr, VL), VL);
            tg = sgl_gamma_lut_lookup_m2(gamma_lut, __riscv_vfsqrt_v_f32m2(tg, VL), VL);
            tb = sgl_gamma_lut_lookup_m2(gamma_lut, __riscv_vfsqrt_v_f32m2(tb, VL), VL);
        }
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
    } else {
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], tr, VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], tg, VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], tb, VL);
        iak_gamma_pow_rows_m2(out, gw, VL);
    }
    return 1;
}

/* Store zero across nch (3 or 4) output rows for early-out dark spans. */
SGL_RVV_ALWAYS_INLINE int iak_zero_out_m2(float *out, int nch, size_t VL)
{
    vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL);
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], z0, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], z0, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], z0, VL);
    if (nch > 3) __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], z0, VL);
    return 2;
}

/* Clear mask bits >= vl before writing mask_bytes so compacted helpers can run
 * unconditionally at VLMAX (0 dynamic vsetvli). Folds to a single vsm on _full. */
SGL_RVV_ALWAYS_INLINE void iak_store_mask_clean(uint8_t *dst, vbool16_t m, size_t vl)
{
    const size_t VL2 = SGL_RVV_VLMAX_CONST;
    if (vl < VL2) {
        vbool16_t act = __riscv_vmsltu_vx_u32m2_b16(__riscv_vid_v_u32m2(VL2), (uint32_t)vl, VL2);
        m = __riscv_vmand_mm_b16(m, act, VL2);
    }
    __riscv_vsm_v_b16(dst, m, VL2);
}

/* Check all 7 interaction sampler bindings without keeping 7 ints live. */
SGL_RVV_ALWAYS_INLINE int iak_has_all_samplers(const glsl_program *p)
{
    return (iak_sunit(p, KB_SamplerCube_0) | iak_sunit(p, KB_Sampler2D_1) |
            iak_sunit(p, KB_Sampler2D_2)   | iak_sunit(p, KB_Sampler2D_3) |
            iak_sunit(p, KB_Sampler2D_4)   | iak_sunit(p, KB_Sampler2D_5) |
            iak_sunit(p, KB_Sampler2D_6)) >= 0;
}

/* Unified out-of-line e32m1 compacted tail for interaction_gl4es_hot/_hot_rgb
 * when 0 < vcpop(lit_mask) <= VL/2. Runs ALL e32m1 and e32m2 vector ops at
 * static VLMAX (0 dynamic vsetvli -> inline AVX2 TCG gvec + MO_128), masking
 * reductions to [0, nlit). Uniforms load after sampling -> 0 FP spills. */
static __attribute__((noinline)) int iak_finish_compact(
        const glsl_program *p, const float *varys,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out, const float *light_buf,
        const float *ndh_buf, const uint8_t *mask_bytes, uint32_t packed)
{
    ++sgl_dbg_iak_compact_hits;
    const size_t VL2 = SGL_RVV_VLMAX_CONST;
    const size_t VL1 = SGL_RVV_VLMAX_M1_CONST;
    size_t nlit = (size_t)((packed >> 8) & 0xffu);
    int has_spec = (int)((packed >> 16) & 1u);
    int rgb_only = (int)((packed >> 17) & 1u);
    int pre_comp = (int)((packed >> 18) & 1u);

    const sgl_tex *s4 = samplers[iak_sunit(p, KB_Sampler2D_4)];
    const sgl_tex *s5 = samplers[iak_sunit(p, KB_Sampler2D_5)];
    const sgl_tex *s6 = samplers[iak_sunit(p, KB_Sampler2D_6)];
    int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);

    float uv[2 * SGL_SIMT_LANES], diff_buf[4 * SGL_SIMT_LANES];
    float spec6_buf[4 * SGL_SIMT_LANES], spec5_buf[4 * SGL_SIMT_LANES];
#define IAK_COMP_SAMPLE(TEX, DST, IU, IV) do { \
    if (rgb_only) { \
        if (sgl_sampler_asm_enabled) iak_sample2d_rows_rgb((TEX), uv, (DST), nlit, (IU), (IV)); \
        else                         iak_sample2d_rows_rgb_m1((TEX), uv, (DST), nlit, (IU), (IV)); \
    } else { \
        if (sgl_sampler_asm_enabled) iak_sample2d_rows((TEX), uv, (DST), nlit, (IU), (IV)); \
        else                         iak_sample2d_rows_m1((TEX), uv, (DST), nlit, (IU), (IV)); \
    } \
} while (0)
    if (s4) {
        vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
        vfloat32m2_t u4 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[20 * SIMT_MAXLANE], VL2), lm, VL2);
        vfloat32m2_t v4 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[21 * SIMT_MAXLANE], VL2), lm, VL2);
        __riscv_vse32_v_f32m1(uv, __riscv_vlmul_trunc_v_f32m2_f32m1(u4), VL1);
        __riscv_vse32_v_f32m1(uv + SGL_SIMT_LANES, __riscv_vlmul_trunc_v_f32m2_f32m1(v4), VL1);
        IAK_COMP_SAMPLE(s4, diff_buf, 20, 21);
    }
    int do_spec = 0;
    if (has_spec) {
        vfloat32m1_t ndh;
        if (pre_comp) {
            ndh = __riscv_vle32_v_f32m1(ndh_buf, VL1);
        } else {
            vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
            ndh = __riscv_vlmul_trunc_v_f32m2_f32m1(
                __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(ndh_buf, VL2), lm, VL2));
        }
        uint8_t need_z = (rgb_only || (o1 >= 0 && ustore[o1 + 3] == 0.f)) ? 1u : 2u;
        vbool32_t act1 = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VL1), (uint32_t)nlit, VL1);
        if (s6 && (s6->left_edge_zero_rgb & need_z) == need_z && s6->nmip <= 1 &&
            sgl_wrap_axis(s6->wrap, 0) == SGL_WRAP_CLAMP &&
            !sgl_rvv_any_b32(__riscv_vmand_mm_b32(__riscv_vmfgt_vf_f32m1_b32(ndh, 0.f, VL1), act1, VL1), VL1)) {
            ++sgl_dbg_iak_spec_skips;
        } else {
            do_spec = 1;
            if (s6) {
                __riscv_vse32_v_f32m1(uv, ndh, VL1);
                __riscv_vse32_v_f32m1(uv + SGL_SIMT_LANES, ndh, VL1);
                IAK_COMP_SAMPLE(s6, spec6_buf, -1, -1);
            }
            if (s5) {
                vbool16_t lm5 = __riscv_vlm_v_b16(mask_bytes, VL2);
                vfloat32m2_t u5 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[24 * SIMT_MAXLANE], VL2), lm5, VL2);
                vfloat32m2_t v5 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[25 * SIMT_MAXLANE], VL2), lm5, VL2);
                __riscv_vse32_v_f32m1(uv, __riscv_vlmul_trunc_v_f32m2_f32m1(u5), VL1);
                __riscv_vse32_v_f32m1(uv + SGL_SIMT_LANES, __riscv_vlmul_trunc_v_f32m2_f32m1(v5), VL1);
                IAK_COMP_SAMPLE(s5, spec5_buf, 24, 25);
            }
        }
    }
#undef IAK_COMP_SAMPLE

    /* Resolve TLS state (gamma LUT + want_u8_mode) before loading uniform floats
     * or vector regs -> 0 __emutls_get_address calls across live vectors/FPRs. */
    int want_u8_mode = sgl_simt_want_u8_rgb;
    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    float gw = o21 >= 0 ? ustore[o21 + 3] : 1.f;
    const sgl_gamma_lut_cache *gamma_cache = 0;
    if (gw != 1.f && sgl_gamma_lut && gw > 0.f && gw != 0.5f)
        gamma_cache = sgl_gamma_lut_get(gw, gw < 0.8f);

    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    float d0 = o0 >= 0 ? ustore[o0] : 1.f, d1 = o0 >= 0 ? ustore[o0 + 1] : 1.f;
    float d2 = o0 >= 0 ? ustore[o0 + 2] : 1.f, d3 = o0 >= 0 ? ustore[o0 + 3] : 1.f;
    float g0 = o21 >= 0 ? ustore[o21] : 1.f, g1 = o21 >= 0 ? ustore[o21 + 1] : 1.f;
    float g2 = o21 >= 0 ? ustore[o21 + 2] : 1.f;

    vfloat32m1_t cr2, cg2, cb2, ca2 = __riscv_vfmv_v_f_f32m1(0.f, VL1);
    if (s4) {
        cr2 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(diff_buf, VL1), d0, VL1);
        cg2 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(diff_buf + SGL_SIMT_LANES, VL1), d1, VL1);
        cb2 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(diff_buf + 2 * SGL_SIMT_LANES, VL1), d2, VL1);
        if (!rgb_only) ca2 = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(diff_buf + 3 * SGL_SIMT_LANES, VL1), d3, VL1);
    } else {
        cr2 = cg2 = cb2 = __riscv_vfmv_v_f_f32m1(0.f, VL1);
        if (!rgb_only) ca2 = __riscv_vfmv_v_f_f32m1(d3, VL1);
    }
    if (do_spec) {
        float p0 = o1 >= 0 ? ustore[o1] : 1.f, p1 = o1 >= 0 ? ustore[o1 + 1] : 1.f;
        float p2c = o1 >= 0 ? ustore[o1 + 2] : 1.f, p3c = o1 >= 0 ? ustore[o1 + 3] : 1.f;
        vfloat32m1_t er, eg, eb, ea = __riscv_vfmv_v_f_f32m1(0.f, VL1);
        if (s6) {
            er = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(spec6_buf, VL1), p0 + p0, VL1);
            eg = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(spec6_buf + SGL_SIMT_LANES, VL1), p1 + p1, VL1);
            eb = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(spec6_buf + 2 * SGL_SIMT_LANES, VL1), p2c + p2c, VL1);
            if (!rgb_only) ea = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(spec6_buf + 3 * SGL_SIMT_LANES, VL1), p3c + p3c, VL1);
        } else {
            er = eg = eb = __riscv_vfmv_v_f_f32m1(0.f, VL1);
            if (!rgb_only) ea = __riscv_vfmv_v_f_f32m1(p3c + p3c, VL1);
        }
        vfloat32m1_t mr, mg, mb, ma = __riscv_vfmv_v_f_f32m1(1.f, VL1);
        if (s5) {
            mr = __riscv_vle32_v_f32m1(spec5_buf, VL1);
            mg = __riscv_vle32_v_f32m1(spec5_buf + SGL_SIMT_LANES, VL1);
            mb = __riscv_vle32_v_f32m1(spec5_buf + 2 * SGL_SIMT_LANES, VL1);
            if (!rgb_only) ma = __riscv_vle32_v_f32m1(spec5_buf + 3 * SGL_SIMT_LANES, VL1);
        } else {
            mr = mg = mb = __riscv_vfmv_v_f_f32m1(0.f, VL1);
        }
        cr2 = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(er, mr, VL1), cr2, VL1);
        cg2 = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(eg, mg, VL1), cg2, VL1);
        cb2 = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(eb, mb, VL1), cb2, VL1);
        if (!rgb_only) ca2 = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(ea, ma, VL1), ca2, VL1);
    }

    vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
#define IAK_COMP_M1(PTR) __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2((PTR), VL2), lm, VL2))
    /* Batch all m2 vcompress ops before m1 math to avoid m2/m1 vsetvli ping-pong. */
    vfloat32m1_t fc0 = IAK_COMP_M1(&varys[0 * SIMT_MAXLANE]);
    vfloat32m1_t fc1 = IAK_COMP_M1(&varys[1 * SIMT_MAXLANE]);
    vfloat32m1_t fc2 = IAK_COMP_M1(&varys[2 * SIMT_MAXLANE]);
    vfloat32m1_t fc3 = rgb_only ? fc0 : IAK_COMP_M1(&varys[3 * SIMT_MAXLANE]);
    vfloat32m1_t lr, lg, lb, la = fc0;
    if (pre_comp) {
        lr = __riscv_vle32_v_f32m1(light_buf, VL1);
        lg = __riscv_vle32_v_f32m1(light_buf + SGL_SIMT_LANES, VL1);
        lb = __riscv_vle32_v_f32m1(light_buf + 2 * SGL_SIMT_LANES, VL1);
        if (!rgb_only) la = __riscv_vle32_v_f32m1(light_buf + 3 * SGL_SIMT_LANES, VL1);
    } else {
        lr = IAK_COMP_M1(light_buf);
        lg = IAK_COMP_M1(light_buf + SGL_SIMT_LANES);
        lb = IAK_COMP_M1(light_buf + 2 * SGL_SIMT_LANES);
        if (!rgb_only) la = IAK_COMP_M1(light_buf + 3 * SGL_SIMT_LANES);
    }
#undef IAK_COMP_M1
    vfloat32m1_t tr = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(lr, cr2, VL1), fc0, VL1);
    vfloat32m1_t tg = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(lg, cg2, VL1), fc1, VL1);
    vfloat32m1_t tb = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(lb, cb2, VL1), fc2, VL1);
    vfloat32m1_t ta = rgb_only ? __riscv_vfmv_v_f_f32m1(0.f, VL1)
        : __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(la, ca2, VL1), fc3, VL1);
    tr = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vfmul_vf_f32m1(tr, g0, VL1), 0.f, VL1), 1.f, VL1);
    tg = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vfmul_vf_f32m1(tg, g1, VL1), 0.f, VL1), 1.f, VL1);
    tb = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(__riscv_vfmul_vf_f32m1(tb, g2, VL1), 0.f, VL1), 1.f, VL1);

    int want_u8 = rgb_only ? (want_u8_mode == 1) : (want_u8_mode != 0);
    if (want_u8 && (gw == 1.f || (sgl_gamma_lut && gw > 0.f))) {
        vuint32m1_t R, G, B;
        if (gw == 1.f || gw == 0.5f) {
            if (gw == 0.5f) {
                tr = __riscv_vfsqrt_v_f32m1(tr, VL1);
                tg = __riscv_vfsqrt_v_f32m1(tg, VL1);
                tb = __riscv_vfsqrt_v_f32m1(tb, VL1);
            }
            R = __riscv_vfcvt_rtz_xu_f_v_u32m1(__riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(tr, 255.f, VL1), 0.5f, VL1), VL1);
            G = __riscv_vfcvt_rtz_xu_f_v_u32m1(__riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(tg, 255.f, VL1), 0.5f, VL1), VL1);
            B = __riscv_vfcvt_rtz_xu_f_v_u32m1(__riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(tb, 255.f, VL1), 0.5f, VL1), VL1);
        } else {
            const uint32_t *lut_u8 = gamma_cache->lut_u8;
            if (gw < 0.8f) {
                tr = __riscv_vfsqrt_v_f32m1(tr, VL1);
                tg = __riscv_vfsqrt_v_f32m1(tg, VL1);
                tb = __riscv_vfsqrt_v_f32m1(tb, VL1);
            }
            R = sgl_gamma_lut_lookup_u8_m1(lut_u8, tr, VL1);
            G = sgl_gamma_lut_lookup_u8_m1(lut_u8, tg, VL1);
            B = sgl_gamma_lut_lookup_u8_m1(lut_u8, tb, VL1);
        }
        vuint32m1_t pk1 = __riscv_vor_vv_u32m1(
            __riscv_vor_vv_u32m1(R, __riscv_vsll_vx_u32m1(G, 8, VL1), VL1),
            __riscv_vsll_vx_u32m1(B, 16, VL1), VL1);
        if (!rgb_only && want_u8_mode == 2)
            pk1 = __riscv_vor_vv_u32m1(pk1, __riscv_vsll_vx_u32m1(iak_quant_u8_m1(ta, VL1), 24, VL1), VL1);
        vuint32m2_t idx = __riscv_viota_m_u32m2(lm, VL2);
        vuint32m2_t pk = __riscv_vmerge_vvm_u32m2(
            __riscv_vmv_v_x_u32m2(0u, VL2),
            __riscv_vrgather_vv_u32m2(__riscv_vlmul_ext_v_u32m1_u32m2(pk1), idx, VL2), lm, VL2);
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vreinterpret_v_u32m2_f32m2(pk), VL2);
        return 3;
    }
    vuint32m2_t idx = __riscv_viota_m_u32m2(lm, VL2);
    vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL2);
    if (!rgb_only) {
        __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE],
            __riscv_vmerge_vvm_f32m2(z0, __riscv_vrgather_vv_f32m2(__riscv_vlmul_ext_v_f32m1_f32m2(ta), idx, VL2), lm, VL2), VL2);
    }
    if (gw != 1.f) {
        if (sgl_gamma_lut && gw > 0.f) {
            if (gw == 0.5f) {
                tr = __riscv_vfsqrt_v_f32m1(tr, VL1);
                tg = __riscv_vfsqrt_v_f32m1(tg, VL1);
                tb = __riscv_vfsqrt_v_f32m1(tb, VL1);
            } else if (gw >= 0.8f) {
                const float *gamma_lut = gamma_cache->lut;
                tr = sgl_gamma_lut_lookup_m1(gamma_lut, tr, VL1);
                tg = sgl_gamma_lut_lookup_m1(gamma_lut, tg, VL1);
                tb = sgl_gamma_lut_lookup_m1(gamma_lut, tb, VL1);
            } else {
                const float *gamma_lut = gamma_cache->lut;
                tr = sgl_gamma_lut_lookup_m1(gamma_lut, __riscv_vfsqrt_v_f32m1(tr, VL1), VL1);
                tg = sgl_gamma_lut_lookup_m1(gamma_lut, __riscv_vfsqrt_v_f32m1(tg, VL1), VL1);
                tb = sgl_gamma_lut_lookup_m1(gamma_lut, __riscv_vfsqrt_v_f32m1(tb, VL1), VL1);
            }
        } else {
            __riscv_vse32_v_f32m1(diff_buf, tr, VL1);
            __riscv_vse32_v_f32m1(diff_buf + SGL_SIMT_LANES, tg, VL1);
            __riscv_vse32_v_f32m1(diff_buf + 2 * SGL_SIMT_LANES, tb, VL1);
            iak_gamma_pow_rows_m1(diff_buf, gw, nlit);
            tr = __riscv_vle32_v_f32m1(diff_buf, VL1);
            tg = __riscv_vle32_v_f32m1(diff_buf + SGL_SIMT_LANES, VL1);
            tb = __riscv_vle32_v_f32m1(diff_buf + 2 * SGL_SIMT_LANES, VL1);
            lm = __riscv_vlm_v_b16(mask_bytes, VL2);
            idx = __riscv_viota_m_u32m2(lm, VL2);
            z0 = __riscv_vfmv_v_f_f32m2(0.f, VL2);
        }
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE],
        __riscv_vmerge_vvm_f32m2(z0, __riscv_vrgather_vv_f32m2(__riscv_vlmul_ext_v_f32m1_f32m2(tr), idx, VL2), lm, VL2), VL2);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE],
        __riscv_vmerge_vvm_f32m2(z0, __riscv_vrgather_vv_f32m2(__riscv_vlmul_ext_v_f32m1_f32m2(tg), idx, VL2), lm, VL2), VL2);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE],
        __riscv_vmerge_vvm_f32m2(z0, __riscv_vrgather_vv_f32m2(__riscv_vlmul_ext_v_f32m1_f32m2(tb), idx, VL2), lm, VL2), VL2);
    return 1;
}

/* Pre-bump e32m1 compacted path for interaction_gl4es_hot/_hot_rgb when coarse
 * light attenuation (falloff s2, or falloff*projection s2*s3) leaves 1..VL/2
 * active lanes: compacts s3 (if !have_a3), bump s1, cube/rsqrt, N.L, N.H, then
 * delegates diffuse/specular/gamma/scatter to iak_finish_compact. 0 dynamic vsetvli. */
static __attribute__((noinline)) int iak_finish_compact_att(
        const glsl_program *p, const float *varys,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out, const float *a2_full,
        const float *a3_full, const uint8_t *mask_bytes, uint32_t packed)
{
    ++sgl_dbg_iak_att_compact_hits;
    const size_t VL2 = SGL_RVV_VLMAX_CONST;
    const size_t VL1 = SGL_RVV_VLMAX_M1_CONST;
    size_t natt = (size_t)((packed >> 8) & 0xffu);
    int has_spec = (int)((packed >> 16) & 1u);
    int rgb_only = (int)((packed >> 17) & 1u);
    int have_a3 = (int)((packed >> 18) & 1u);

    float a2_m1[4 * SGL_SIMT_LANES], a3_m1[4 * SGL_SIMT_LANES];
    float bump_m1[3 * SGL_SIMT_LANES], tmp_m1[3 * SGL_SIMT_LANES];
    float light_m1[4 * SGL_SIMT_LANES], ndh_m1[SGL_SIMT_LANES];

    {
        vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
        vfloat32m1_t c0 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a2_full, VL2), lm, VL2));
        vfloat32m1_t c1 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a2_full + SGL_SIMT_LANES, VL2), lm, VL2));
        vfloat32m1_t c2 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a2_full + 2 * SGL_SIMT_LANES, VL2), lm, VL2));
        vfloat32m1_t c3 = rgb_only ? c0 : __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a2_full + 3 * SGL_SIMT_LANES, VL2), lm, VL2));
        __riscv_vse32_v_f32m1(a2_m1, c0, VL1);
        __riscv_vse32_v_f32m1(a2_m1 + SGL_SIMT_LANES, c1, VL1);
        __riscv_vse32_v_f32m1(a2_m1 + 2 * SGL_SIMT_LANES, c2, VL1);
        if (!rgb_only) __riscv_vse32_v_f32m1(a2_m1 + 3 * SGL_SIMT_LANES, c3, VL1);
        if (have_a3) {
            vfloat32m1_t d0 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a3_full, VL2), lm, VL2));
            vfloat32m1_t d1 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a3_full + SGL_SIMT_LANES, VL2), lm, VL2));
            vfloat32m1_t d2 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a3_full + 2 * SGL_SIMT_LANES, VL2), lm, VL2));
            vfloat32m1_t d3 = rgb_only ? d0 : __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(a3_full + 3 * SGL_SIMT_LANES, VL2), lm, VL2));
            __riscv_vse32_v_f32m1(a3_m1, d0, VL1);
            __riscv_vse32_v_f32m1(a3_m1 + SGL_SIMT_LANES, d1, VL1);
            __riscv_vse32_v_f32m1(a3_m1 + 2 * SGL_SIMT_LANES, d2, VL1);
            if (!rgb_only) __riscv_vse32_v_f32m1(a3_m1 + 3 * SGL_SIMT_LANES, d3, VL1);
        }
    }

    if (!have_a3) {
        const sgl_tex *s3 = samplers[iak_sunit(p, KB_Sampler2D_3)];
        if (s3) {
            {
                vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
                vfloat32m1_t q3 = __riscv_vlmul_trunc_v_f32m2_f32m1(
                    __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[19 * SIMT_MAXLANE], VL2), lm, VL2));
                vfloat32m1_t u3 = __riscv_vlmul_trunc_v_f32m2_f32m1(
                    __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[16 * SIMT_MAXLANE], VL2), lm, VL2));
                vfloat32m1_t v3 = __riscv_vlmul_trunc_v_f32m2_f32m1(
                    __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[17 * SIMT_MAXLANE], VL2), lm, VL2));
                vbool32_t act1 = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VL1), (uint32_t)natt, VL1);
                if (sgl_rvv_any_b32(__riscv_vmand_mm_b32(__riscv_vmfne_vf_f32m1_b32(q3, 1.f, VL1), act1, VL1), VL1)) {
                    q3 = __riscv_vmerge_vvm_f32m1(q3, __riscv_vfmv_v_f_f32m1(1.f, VL1),
                                                  __riscv_vmfeq_vf_f32m1_b32(q3, 0.f, VL1), VL1);
                    u3 = __riscv_vfdiv_vv_f32m1(u3, q3, VL1);
                    v3 = __riscv_vfdiv_vv_f32m1(v3, q3, VL1);
                }
                __riscv_vse32_v_f32m1(tmp_m1, u3, VL1);
                __riscv_vse32_v_f32m1(tmp_m1 + SGL_SIMT_LANES, v3, VL1);
            }
            if (rgb_only) {
                if (sgl_sampler_asm_enabled) iak_sample2d_rows_rgb(s3, tmp_m1, a3_m1, natt, -1, -1);
                else                         iak_sample2d_rows_rgb_m1(s3, tmp_m1, a3_m1, natt, -1, -1);
            } else {
                if (sgl_sampler_asm_enabled) iak_sample2d_rows(s3, tmp_m1, a3_m1, natt, -1, -1);
                else                         iak_sample2d_rows_m1(s3, tmp_m1, a3_m1, natt, -1, -1);
            }
        } else {
            vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.f, VL1);
            __riscv_vse32_v_f32m1(a3_m1, z, VL1);
            __riscv_vse32_v_f32m1(a3_m1 + SGL_SIMT_LANES, z, VL1);
            __riscv_vse32_v_f32m1(a3_m1 + 2 * SGL_SIMT_LANES, z, VL1);
            if (!rgb_only)
                __riscv_vse32_v_f32m1(a3_m1 + 3 * SGL_SIMT_LANES, __riscv_vfmv_v_f_f32m1(1.f, VL1), VL1);
        }
        vbool32_t act1 = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VL1), (uint32_t)natt, VL1);
        vbool32_t a3_nz = __riscv_vmor_mm_b32(
            __riscv_vmor_mm_b32(__riscv_vmfne_vf_f32m1_b32(__riscv_vle32_v_f32m1(a3_m1, VL1), 0.f, VL1),
                                __riscv_vmfne_vf_f32m1_b32(__riscv_vle32_v_f32m1(a3_m1 + SGL_SIMT_LANES, VL1), 0.f, VL1), VL1),
            __riscv_vmfne_vf_f32m1_b32(__riscv_vle32_v_f32m1(a3_m1 + 2 * SGL_SIMT_LANES, VL1), 0.f, VL1), VL1);
        if (!rgb_only)
            a3_nz = __riscv_vmor_mm_b32(a3_nz,
                __riscv_vmfne_vf_f32m1_b32(__riscv_vle32_v_f32m1(a3_m1 + 3 * SGL_SIMT_LANES, VL1), 0.f, VL1), VL1);
        if (!sgl_rvv_any_b32(__riscv_vmand_mm_b32(a3_nz, act1, VL1), VL1)) {
            ++sgl_dbg_iak_att_skips;
            vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL2);
            __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], z0, VL2);
            __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], z0, VL2);
            __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], z0, VL2);
            if (!rgb_only) __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], z0, VL2);
            return 2;
        }
    }

    /* Compacted bump fetch (s1, GBA) on natt lanes. */
    {
        const sgl_tex *s1 = samplers[iak_sunit(p, KB_Sampler2D_1)];
        if (s1) {
            {
                vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
                vfloat32m2_t u1 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[8 * SIMT_MAXLANE], VL2), lm, VL2);
                vfloat32m2_t v1 = __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[9 * SIMT_MAXLANE], VL2), lm, VL2);
                __riscv_vse32_v_f32m1(tmp_m1, __riscv_vlmul_trunc_v_f32m2_f32m1(u1), VL1);
                __riscv_vse32_v_f32m1(tmp_m1 + SGL_SIMT_LANES, __riscv_vlmul_trunc_v_f32m2_f32m1(v1), VL1);
            }
            if (sgl_sampler_asm_enabled) iak_sample2d_rows_gba(s1, tmp_m1, bump_m1, natt, 8, 9);
            else                         iak_sample2d_rows_gba_m1(s1, tmp_m1, bump_m1, natt, 8, 9);
        } else {
            vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.f, VL1);
            __riscv_vse32_v_f32m1(bump_m1, z, VL1);
            __riscv_vse32_v_f32m1(bump_m1 + SGL_SIMT_LANES, z, VL1);
            __riscv_vse32_v_f32m1(bump_m1 + 2 * SGL_SIMT_LANES, __riscv_vfmv_v_f_f32m1(1.f, VL1), VL1);
        }
    }

    /* Compacted normalization cube / analytic rsqrt + N.L + light + optional N.H. */
    {
        int uc = iak_sunit(p, KB_SamplerCube_0);
        const sgl_tex *sc = (uc >= 0 && uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
        const int analytic = sgl_norm_cube_analytic && sc && sc->is_norm_cube;
        if (!analytic) {
            float xyz[3 * SGL_SIMT_LANES];
            {
                vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
                vfloat32m1_t x0 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[4 * SIMT_MAXLANE], VL2), lm, VL2));
                vfloat32m1_t x1 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[5 * SIMT_MAXLANE], VL2), lm, VL2));
                vfloat32m1_t x2 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[6 * SIMT_MAXLANE], VL2), lm, VL2));
                __riscv_vse32_v_f32m1(xyz, x0, VL1);
                __riscv_vse32_v_f32m1(xyz + SGL_SIMT_LANES, x1, VL1);
                __riscv_vse32_v_f32m1(xyz + 2 * SGL_SIMT_LANES, x2, VL1);
            }
            iak_cube_rgb_rows_m2(sc, xyz, tmp_m1, natt);
        }

        vfloat32m1_t lx, ly, lz;
        if (__builtin_expect(analytic, 1)) {
            vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
            vfloat32m1_t t0x = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[4 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t t0y = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[5 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t t0z = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[6 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t s0 = __riscv_vfmul_vv_f32m1(t0x, t0x, VL1);
            s0 = __riscv_vfadd_vv_f32m1(s0, __riscv_vfmul_vv_f32m1(t0y, t0y, VL1), VL1);
            s0 = __riscv_vfadd_vv_f32m1(s0, __riscv_vfmul_vv_f32m1(t0z, t0z, VL1), VL1);
            vfloat32m1_t inv0 = __riscv_vmerge_vvm_f32m1(
                __riscv_vfmv_v_f_f32m1(0.f, VL1), sgl_rvv_rsqrt_fast_m1(s0, VL1),
                __riscv_vmfgt_vf_f32m1_b32(s0, 0.f, VL1), VL1);
            lx = __riscv_vfmul_vv_f32m1(t0x, inv0, VL1);
            ly = __riscv_vfmul_vv_f32m1(t0y, inv0, VL1);
            lz = __riscv_vfmul_vv_f32m1(t0z, inv0, VL1);
        } else {
            lx = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(tmp_m1, VL1), 2.f, VL1), -1.f, VL1);
            ly = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(tmp_m1 + SGL_SIMT_LANES, VL1), 2.f, VL1), -1.f, VL1);
            lz = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(tmp_m1 + 2 * SGL_SIMT_LANES, VL1), 2.f, VL1), -1.f, VL1);
        }

        vfloat32m1_t nx = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(bump_m1 + 2 * SGL_SIMT_LANES, VL1), 2.f, VL1), -1.f, VL1);
        vfloat32m1_t ny = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(bump_m1, VL1), 2.f, VL1), -1.f, VL1);
        vfloat32m1_t nz = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(bump_m1 + SGL_SIMT_LANES, VL1), 2.f, VL1), -1.f, VL1);
        vfloat32m1_t ndl = __riscv_vfmacc_vv_f32m1(__riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(lx, nx, VL1), ly, ny, VL1), lz, nz, VL1);

        vfloat32m1_t lr = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(ndl, __riscv_vle32_v_f32m1(a3_m1, VL1), VL1), __riscv_vle32_v_f32m1(a2_m1, VL1), VL1);
        vfloat32m1_t lg = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(ndl, __riscv_vle32_v_f32m1(a3_m1 + SGL_SIMT_LANES, VL1), VL1), __riscv_vle32_v_f32m1(a2_m1 + SGL_SIMT_LANES, VL1), VL1);
        vfloat32m1_t lb = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(ndl, __riscv_vle32_v_f32m1(a3_m1 + 2 * SGL_SIMT_LANES, VL1), VL1), __riscv_vle32_v_f32m1(a2_m1 + 2 * SGL_SIMT_LANES, VL1), VL1);
        vbool32_t act1 = __riscv_vmsltu_vx_u32m1_b32(__riscv_vid_v_u32m1(VL1), (uint32_t)natt, VL1);
        int all_unlit = 0;
        if (rgb_only) {
            vbool32_t pos_l = __riscv_vmor_mm_b32(
                __riscv_vmor_mm_b32(__riscv_vmfgt_vf_f32m1_b32(lr, 0.f, VL1),
                                    __riscv_vmfgt_vf_f32m1_b32(lg, 0.f, VL1), VL1),
                __riscv_vmfgt_vf_f32m1_b32(lb, 0.f, VL1), VL1);
            if (__builtin_expect(!sgl_rvv_any_b32(__riscv_vmand_mm_b32(pos_l, act1, VL1), VL1), 0)) {
                vbool32_t nz_l = __riscv_vmand_mm_b32(__riscv_vmor_mm_b32(
                    __riscv_vmor_mm_b32(__riscv_vmfne_vf_f32m1_b32(lr, 0.f, VL1),
                                        __riscv_vmfne_vf_f32m1_b32(lg, 0.f, VL1), VL1),
                    __riscv_vmfne_vf_f32m1_b32(lb, 0.f, VL1), VL1), act1, VL1);
                if (!sgl_rvv_any_b32(nz_l, VL1)) {
                    all_unlit = 1;
                } else {
                    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
                    int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
                    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
                    if ((o21 < 0 || (ustore[o21] >= 0.f && ustore[o21 + 1] >= 0.f && ustore[o21 + 2] >= 0.f)) &&
                        (o0 < 0 || (ustore[o0] >= 0.f && ustore[o0 + 1] >= 0.f && ustore[o0 + 2] >= 0.f)) &&
                        (o1 < 0 || (ustore[o1] >= 0.f && ustore[o1 + 1] >= 0.f && ustore[o1 + 2] >= 0.f))) {
                        vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
                        vfloat32m1_t fc0 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[0 * SIMT_MAXLANE], VL2), lm, VL2));
                        vfloat32m1_t fc1 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[1 * SIMT_MAXLANE], VL2), lm, VL2));
                        vfloat32m1_t fc2 = __riscv_vlmul_trunc_v_f32m2_f32m1(__riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[2 * SIMT_MAXLANE], VL2), lm, VL2));
                        vfloat32m1_t fmin = __riscv_vfmin_vv_f32m1(__riscv_vfmin_vv_f32m1(fc0, fc1, VL1), fc2, VL1);
                        if (!sgl_rvv_any_b32(__riscv_vmand_mm_b32(__riscv_vmflt_vf_f32m1_b32(fmin, 0.f, VL1), nz_l, VL1), VL1))
                            all_unlit = 1;
                    }
                }
            }
        } else {
            vfloat32m1_t la = __riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(ndl, __riscv_vle32_v_f32m1(a3_m1 + 3 * SGL_SIMT_LANES, VL1), VL1), __riscv_vle32_v_f32m1(a2_m1 + 3 * SGL_SIMT_LANES, VL1), VL1);
            __riscv_vse32_v_f32m1(light_m1 + 3 * SGL_SIMT_LANES, la, VL1);
            vbool32_t any_lit = __riscv_vmor_mm_b32(
                __riscv_vmor_mm_b32(__riscv_vmfne_vf_f32m1_b32(lr, 0.f, VL1),
                                    __riscv_vmfne_vf_f32m1_b32(lg, 0.f, VL1), VL1),
                __riscv_vmor_mm_b32(__riscv_vmfne_vf_f32m1_b32(lb, 0.f, VL1),
                                    __riscv_vmfne_vf_f32m1_b32(la, 0.f, VL1), VL1), VL1);
            if (__builtin_expect(!sgl_rvv_any_b32(__riscv_vmand_mm_b32(any_lit, act1, VL1), VL1), 0))
                all_unlit = 1;
        }
        if (__builtin_expect(all_unlit, 0)) {
            vfloat32m2_t z0 = __riscv_vfmv_v_f_f32m2(0.f, VL2);
            __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], z0, VL2);
            __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], z0, VL2);
            __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], z0, VL2);
            if (!rgb_only) __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], z0, VL2);
            return 2;
        }
        __riscv_vse32_v_f32m1(light_m1, lr, VL1);
        __riscv_vse32_v_f32m1(light_m1 + SGL_SIMT_LANES, lg, VL1);
        __riscv_vse32_v_f32m1(light_m1 + 2 * SGL_SIMT_LANES, lb, VL1);

        if (has_spec) {
            vbool16_t lm = __riscv_vlm_v_b16(mask_bytes, VL2);
            vfloat32m1_t t6x = __riscv_vlmul_trunc_v_f32m2_f32m1(
                __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[28 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t t6y = __riscv_vlmul_trunc_v_f32m2_f32m1(
                __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[29 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t t6z = __riscv_vlmul_trunc_v_f32m2_f32m1(
                __riscv_vcompress_vm_f32m2(__riscv_vle32_v_f32m2(&varys[30 * SIMT_MAXLANE], VL2), lm, VL2));
            vfloat32m1_t sd = __riscv_vfmacc_vv_f32m1(__riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(t6x, t6x, VL1), t6y, t6y, VL1), t6z, t6z, VL1);
            vfloat32m1_t rinv = __riscv_vmerge_vvm_f32m1(
                __riscv_vfmv_v_f_f32m1(0.f, VL1), sgl_rvv_rsqrt_fast_m1(sd, VL1),
                __riscv_vmfgt_vf_f32m1_b32(sd, 0.f, VL1), VL1);
            vfloat32m1_t ndh = __riscv_vfmacc_vv_f32m1(
                __riscv_vfmacc_vv_f32m1(__riscv_vfmul_vv_f32m1(__riscv_vfmul_vv_f32m1(rinv, t6x, VL1), nx, VL1),
                                        __riscv_vfmul_vv_f32m1(rinv, t6y, VL1), ny, VL1),
                __riscv_vfmul_vv_f32m1(rinv, t6z, VL1), nz, VL1);
            __riscv_vse32_v_f32m1(ndh_m1, ndh, VL1);
        }
    }

    return iak_finish_compact(p, varys, samplers, ustore, out, light_m1, ndh_m1,
                              mask_bytes, packed | (1u << 18));
}

/* Cold out-of-line probe accumulators so sgl_light_probe_enabled never emits
 * auto-vectorized scalar loops or dynamic vsetvli inside lighting kernels. */
static __attribute__((noinline, cold)) void iak_probe_header(
        const glsl_program *p, const float *ustore,
        const sgl_tex *sc, const sgl_tex *s1, const sgl_tex *s2,
        const sgl_tex *s3, const sgl_tex *s4, const sgl_tex *s5,
        const sgl_tex *s6, int vl)
{
    __atomic_fetch_add(&sgl_lp[LP_BATCH], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&sgl_lp[LP_LANE], (uint64_t)vl, __ATOMIC_RELAXED);
    if (sc && s1 && s2 && s3 && s4 && s5 && s6)
        __atomic_fetch_add(&sgl_lp[LP_ALLTEX], (uint64_t)vl, __ATOMIC_RELAXED);
    const sgl_tex *bt[7] = {sc, s1, s2, s3, s4, s5, s6};
    for (int i = 0; i < 7; ++i)
        if (bt[i]) __atomic_fetch_add(&sgl_lp[LP_SC + i], (uint64_t)vl, __ATOMIC_RELAXED);
    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    float d0 = o0 >= 0 ? ustore[o0] : 1.f, d1 = o0 >= 0 ? ustore[o0 + 1] : 1.f, d2 = o0 >= 0 ? ustore[o0 + 2] : 1.f;
    float g0 = o21 >= 0 ? ustore[o21] : 1.f, g1 = o21 >= 0 ? ustore[o21 + 1] : 1.f, g2 = o21 >= 0 ? ustore[o21 + 2] : 1.f;
    if (d0 != 0.f || d1 != 0.f || d2 != 0.f) __atomic_fetch_add(&sgl_lp[LP_DUNI], (uint64_t)vl, __ATOMIC_RELAXED);
    if (g0 != 0.f || g1 != 0.f || g2 != 0.f) __atomic_fetch_add(&sgl_lp[LP_GUNI], (uint64_t)vl, __ATOMIC_RELAXED);
}

static __attribute__((noinline, cold)) SGL_RVV_NO_SLP void iak_probe3_rows(
        int slot, const float *x, const float *y, const float *z, int vl)
{
    uint64_t n = 0;
    for (int L = 0; L < vl; ++L)
        if (x[L] != 0.f || y[L] != 0.f || z[L] != 0.f) ++n;
    __atomic_fetch_add(&sgl_lp[slot], n, __ATOMIC_RELAXED);
}

static __attribute__((noinline, cold)) SGL_RVV_NO_SLP void iak_probe3_buf(
        int slot, const float *buf, int vl)
{
    iak_probe3_rows(slot, buf, buf + SGL_SIMT_LANES, buf + 2 * SGL_SIMT_LANES, vl);
}

static __attribute__((noinline, cold)) SGL_RVV_NO_SLP void iak_probe_ndl_rows(
        const float *x, int vl)
{
    uint64_t np = 0, nn = 0;
    for (int L = 0; L < vl; ++L) {
        np += x[L] > 0.f;
        nn += x[L] < 0.f;
    }
    __atomic_fetch_add(&sgl_lp[LP_NDLP], np, __ATOMIC_RELAXED);
    __atomic_fetch_add(&sgl_lp[LP_NDLN], nn, __ATOMIC_RELAXED);
}

/* When set, glsl_fs_classify refuses to bind the gl4es interaction FS+VS kernels,
 * forcing the reference per-op VM (glsl_simt.c) for Doom3 lighting. Kept as a
 * bisection switch for future interaction-shading differences. 0 = use the kernel. */
int sgl_dbg_disable_iak_kernel = 0;

/* Production builds compile only the static-VLMAX hot kernels (_hot_full,
 * _hot_rgb_full, _hot_rgb_e16_full) with a tiny VLMAX varying-padder for
 * partial-vl spans (0 dynamic vsetvli!), plus the instrumented late-vector
 * fallback and grouped direct/late pair.
 * Define SGL_LIGHTING_AB_CLONES=1 to also emit the historical factorial
 * schedules (_early, _clean, _ndh, _hot, _groups_hot) for A/B fixtures. */
#ifdef SGL_LIGHTING_AB_CLONES
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_early
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#endif
#define SGL_LIGHTING_LATE 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_late
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
/* Compile diagnostics out of the normal path. Dispatch below retains the
 * instrumented schedule whenever either diagnostic is requested. */
#define SGL_LIGHTING_HOT 1
#define SGL_LIGHTING_COMPACT 1
#define sgl_light_probe_enabled 0
#define sgl_dbg_iak_light_unity 0
#ifdef SGL_LIGHTING_AB_CLONES
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_hot
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#else
#define SGL_LIGHTING_VLMAX 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_hot_full
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#define SGL_LIGHTING_RGB_ONLY 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_hot_rgb_full
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef SGL_LIGHTING_RGB_ONLY
#undef SGL_LIGHTING_VLMAX
#endif
#undef SGL_LIGHTING_COMPACT
#undef SGL_LIGHTING_HOT
#ifdef SGL_LIGHTING_AB_CLONES
/* Diagnostics removed alone: retain the late N.H calculation. */
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_clean
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef sgl_dbg_iak_light_unity
#undef sgl_light_probe_enabled
/* N.H moved alone: retain the diagnostic-capable arithmetic. */
#define SGL_LIGHTING_HOT 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_gl4es_ndh
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef SGL_LIGHTING_HOT
#else
#undef sgl_dbg_iak_light_unity
#undef sgl_light_probe_enabled
#endif
#undef SGL_LIGHTING_LATE

#ifndef SGL_LIGHTING_AB_CLONES
static __attribute__((noinline)) int iak_finish_compact_att_q15(
        const glsl_program *p, const float *varys,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out,
        const uint32_t *a2_q15, const uint32_t *a3_q15,
        const uint8_t *mask_bytes, uint32_t packed)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    const float inv32768 = 1.f / 32768.f;
    float fa2[3 * SGL_SIMT_LANES], fa3[3 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(fa2, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a2_q15, VL), VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(fa2 + SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a2_q15 + SGL_SIMT_LANES, VL), VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(fa2 + 2 * SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a2_q15 + 2 * SGL_SIMT_LANES, VL), VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(fa3, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a3_q15, VL), VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(fa3 + SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a3_q15 + SGL_SIMT_LANES, VL), VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(fa3 + 2 * SGL_SIMT_LANES, __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(__riscv_vle32_v_u32m2(a3_q15 + 2 * SGL_SIMT_LANES, VL), VL), inv32768, VL), VL);
    return iak_finish_compact_att(p, varys, samplers, ustore, out, fa2, fa3, mask_bytes, packed);
}

typedef struct {
    const sgl_gamma_lut_cache *gamma_cache;
    uint32_t dg_q[3], pg_q[3];
    uint8_t d_rsh, p_rsh, has_spec, gw_is_one, want_u8_rgb1;
    float gw;
} iak_e16_params;

/* Pre-validate and quantize uniform color scales out-of-line (or at entry) so
 * zero scalar FP uniforms stay live across the 7 sampler calls in hot_rgb_e16. */
static __attribute__((noinline)) int iak_e16_prepare(
        const glsl_program *p, const float *ustore, iak_e16_params *ep, int zero_alpha)
{
    int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
    int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
    int o21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    float g0 = o21 >= 0 ? ustore[o21] : 1.f, g1 = o21 >= 0 ? ustore[o21 + 1] : 1.f;
    float g2 = o21 >= 0 ? ustore[o21 + 2] : 1.f, gw = o21 >= 0 ? ustore[o21 + 3] : 1.f;
    if (gw < 0.8f || g0 < 0.f || g1 < 0.f || g2 < 0.f || sgl_sampler_asm_enabled)
        return 0;

    float d0 = o0 >= 0 ? ustore[o0] : 1.f, d1 = o0 >= 0 ? ustore[o0 + 1] : 1.f;
    float d2 = o0 >= 0 ? ustore[o0 + 2] : 1.f;
    if (d0 < 0.f || d1 < 0.f || d2 < 0.f) return 0;
    float dg0 = d0 * g0, dg1 = d1 * g1, dg2 = d2 * g2;
    float dg_max = dg0 > dg1 ? (dg0 > dg2 ? dg0 : dg2) : (dg1 > dg2 ? dg1 : dg2);
    if (dg_max > 4.f) return 0;

    uint32_t d_shift = (dg_max > 2.f) ? 2u : (dg_max > 1.f ? 1u : 0u);
    float d_sc = (d_shift == 2u) ? 8192.f : (d_shift == 1u ? 16384.f : 32768.f);
    ep->dg_q[0] = (uint32_t)(dg0 * d_sc + 0.5f);
    ep->dg_q[1] = (uint32_t)(dg1 * d_sc + 0.5f);
    ep->dg_q[2] = (uint32_t)(dg2 * d_sc + 0.5f);
    ep->d_rsh = (uint8_t)(15u - d_shift);

    float p0 = o1 >= 0 ? ustore[o1] : 1.f, p1 = o1 >= 0 ? ustore[o1 + 1] : 1.f;
    float p2c = o1 >= 0 ? ustore[o1 + 2] : 1.f;
    int has_spec = (p0 != 0.f || p1 != 0.f || p2c != 0.f);
    ep->has_spec = (uint8_t)has_spec;
    ep->gw = gw;
    ep->gw_is_one = (uint8_t)(gw == 1.f);
    if (has_spec) {
        if (p0 < 0.f || p1 < 0.f || p2c < 0.f) return 0;
        float pg0 = (p0 + p0) * g0, pg1 = (p1 + p1) * g1, pg2 = (p2c + p2c) * g2;
        float pg_max = pg0 > pg1 ? (pg0 > pg2 ? pg0 : pg2) : (pg1 > pg2 ? pg1 : pg2);
        if (pg_max > 8.f) return 0;
        uint32_t p_shift = (pg_max > 4.f) ? 3u : (pg_max > 2.f ? 2u : (pg_max > 1.f ? 1u : 0u));
        float p_sc = (p_shift == 3u) ? 4096.f : (p_shift == 2u ? 8192.f : (p_shift == 1u ? 16384.f : 32768.f));
        ep->pg_q[0] = (uint32_t)(pg0 * p_sc + 0.5f);
        ep->pg_q[1] = (uint32_t)(pg1 * p_sc + 0.5f);
        ep->pg_q[2] = (uint32_t)(pg2 * p_sc + 0.5f);
        ep->p_rsh = (uint8_t)(15u - p_shift);
    }
    int wm = sgl_simt_want_u8_rgb;
    ep->want_u8_rgb1 = (uint8_t)(zero_alpha ? (wm != 0) : (wm == 1));
    ep->gamma_cache = (!ep->gw_is_one && sgl_gamma_lut) ? sgl_gamma_lut_get(gw, 0) : 0;
    return 1;
}

/* Item 4: Fixed-point Q0.15 (1.0 = 32768) full-width RGB interaction kernel.
 * Runs all 5 color textures directly to Q0.15 (skipping 30 FP converts + inv255
 * scales and eliminating vmacc/vmulhu/vsaddu/vnsrl/vwcvtu C helpers) and keeps
 * SEW=32 LMUL=2 throughout (zero vsetvli mode switches) so every multiply,
 * shift, add, and clamp compiles to single inline AVX2 ops in QEMU TCG
 * (vpmulld, vpsrld, vpaddd, vpminud). Gated behind sgl_lighting_e16_enabled;
 * falls back seamlessly to exact f32 hot_rgb_full outside provable <=1 LSB bounds. */
static SGL_RVV_NO_SLP __attribute__((noinline)) int glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_full(
        glsl_program *p, const float *varys, int vl,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out, int zero_alpha)
{
    if (!iak_has_all_samplers(p)) return 0;

    iak_e16_params ep;
    if (__builtin_expect(!iak_e16_prepare(p, ustore, &ep, zero_alpha), 0))
        return glsl_fs_kernel_interaction_gl4es_hot_rgb_full(p, varys, vl, samplers, ustore, out);

    const size_t VL = SGL_RVV_VLMAX_CONST;
    uint32_t a2_buf[3 * SGL_SIMT_LANES], a3_buf[3 * SGL_SIMT_LANES];
    union {
        uint32_t q15[3 * SGL_SIMT_LANES];
        float    f[3 * SGL_SIMT_LANES];
    } scratch_u;
    uint32_t *const spec5_q15 = scratch_u.q15;
    float *const fscratch = scratch_u.f;
    float ndh_buf[SGL_SIMT_LANES];

    /* Phase 1: Coarse light attenuation in Q0.15 e32m2 (zero FP converts). */
    {
        const float *u2p = iak_proj_uv_ptr(varys, 15, 12, 13, fscratch, VL);
        iak_fetch_vary_rgb_q15_full(samplers[iak_sunit(p, KB_Sampler2D_2)], u2p, a2_buf, -1, -1);
        vuint32m2_t a2_or = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(__riscv_vle32_v_u32m2(a2_buf, VL),
                                 __riscv_vle32_v_u32m2(a2_buf + SGL_SIMT_LANES, VL), VL),
            __riscv_vle32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, VL), VL);
        vbool16_t a2_nz = __riscv_vmsne_vx_u32m2_b16(a2_or, 0u, VL);
        size_t n_a2 = __riscv_vcpop_m_b16(a2_nz, VL);
        if (__builtin_expect(n_a2 == 0, 0)) {
            ++sgl_dbg_iak_att_skips;
            return iak_zero_out_m2(out, 3, VL);
        }
        uint8_t a2_mb[(SGL_SIMT_LANES + 7) / 8];
        if (__builtin_expect(n_a2 < VL, 0))
            __riscv_vsm_v_b16(a2_mb, a2_nz, VL);

        const float *u3p = iak_proj_uv_ptr(varys, 19, 16, 17, fscratch, VL);
        iak_fetch_vary_rgb_q15_full(samplers[iak_sunit(p, KB_Sampler2D_3)], u3p, a3_buf, -1, -1);
        vuint32m2_t a3_or = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(__riscv_vle32_v_u32m2(a3_buf, VL),
                                 __riscv_vle32_v_u32m2(a3_buf + SGL_SIMT_LANES, VL), VL),
            __riscv_vle32_v_u32m2(a3_buf + 2 * SGL_SIMT_LANES, VL), VL);
        vbool16_t att_nz = __riscv_vmsne_vx_u32m2_b16(a3_or, 0u, VL);
        if (__builtin_expect(n_a2 < VL, 0))
            att_nz = __riscv_vmand_mm_b16(__riscv_vlm_v_b16(a2_mb, VL), att_nz, VL);
        size_t natt = __riscv_vcpop_m_b16(att_nz, VL);
        if (__builtin_expect(natt == 0, 0)) {
            ++sgl_dbg_iak_att_skips;
            return iak_zero_out_m2(out, 3, VL);
        }
        if (__builtin_expect(natt <= (VL >> 1), 0)) {
            uint8_t mask_bytes[(SGL_SIMT_LANES + 7) / 8];
            __riscv_vsm_v_b16(mask_bytes, att_nz, VL);
            if (iak_att_compact_safe(samplers[iak_sunit(p, KB_SamplerCube_0)],
                                     samplers[iak_sunit(p, KB_Sampler2D_1)],
                                     (const sgl_tex *)0,
                                     samplers[iak_sunit(p, KB_Sampler2D_4)],
                                     samplers[iak_sunit(p, KB_Sampler2D_5)],
                                     samplers[iak_sunit(p, KB_Sampler2D_6)], ep.has_spec)) {
                uint32_t packed = (uint32_t)VL | ((uint32_t)natt << 8) | ((uint32_t)ep.has_spec << 16) | (1u << 17);
                return iak_finish_compact_att_q15(p, varys, samplers, ustore, out, a2_buf, a3_buf, mask_bytes, packed);
            }
        }
    }

    /* Fold afc = a3 * a2 * FrontColor into a2_buf (Q0.15, [0, 32768]).
     * Fast bitwise check for unit FrontColor (1, 1, 1) skips all 13 FP ops
     * and 3 multiplies on the common Doom 3 surface case. */
    {
        vuint32m2_t r = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(
            __riscv_vle32_v_u32m2(a3_buf, VL), __riscv_vle32_v_u32m2(a2_buf, VL), VL), 15, VL);
        vuint32m2_t g = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(
            __riscv_vle32_v_u32m2(a3_buf + SGL_SIMT_LANES, VL), __riscv_vle32_v_u32m2(a2_buf + SGL_SIMT_LANES, VL), VL), 15, VL);
        vuint32m2_t b = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(
            __riscv_vle32_v_u32m2(a3_buf + 2 * SGL_SIMT_LANES, VL), __riscv_vle32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, VL), VL), 15, VL);
        vfloat32m2_t fc0 = GIK_V(0), fc1 = GIK_V(1), fc2 = GIK_V(2);
        vuint32m2_t fc_diff = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(__riscv_vxor_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(fc0), 0x3F800000u, VL),
                                 __riscv_vxor_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(fc1), 0x3F800000u, VL), VL),
            __riscv_vxor_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(fc2), 0x3F800000u, VL), VL);
        if (__builtin_expect(sgl_rvv_any_b16(__riscv_vmsne_vx_u32m2_b16(fc_diff, 0u, VL), VL), 0)) {
            vfloat32m2_t fmin = __riscv_vfmin_vv_f32m2(__riscv_vfmin_vv_f32m2(fc0, fc1, VL), fc2, VL);
            vfloat32m2_t fmax = __riscv_vfmax_vv_f32m2(__riscv_vfmax_vv_f32m2(fc0, fc1, VL), fc2, VL);
            if (__builtin_expect(sgl_rvv_any_b16(__riscv_vmflt_vf_f32m2_b16(fmin, 0.f, VL), VL) ||
                                 sgl_rvv_any_b16(__riscv_vmfgt_vf_f32m2_b16(fmax, 1.f, VL), VL), 0))
                return glsl_fs_kernel_interaction_gl4es_hot_rgb_full(p, varys, vl, samplers, ustore, out);
            vuint32m2_t q0 = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fc0, 32768.f, VL), 0.5f, VL), VL);
            vuint32m2_t q1 = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fc1, 32768.f, VL), 0.5f, VL), VL);
            vuint32m2_t q2 = __riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(fc2, 32768.f, VL), 0.5f, VL), VL);
            r = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(r, q0, VL), 15, VL);
            g = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(g, q1, VL), 15, VL);
            b = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(b, q2, VL), 15, VL);
        }
        __riscv_vse32_v_u32m2(a2_buf, r, VL);
        __riscv_vse32_v_u32m2(a2_buf + SGL_SIMT_LANES, g, VL);
        __riscv_vse32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, b, VL);
    }

    /* Phase 2: Bump normal + normalization cube -> N.L, lfc_q15, optional N.H. */
    {
        iak_fetch_vary_gba_buf(samplers[iak_sunit(p, KB_Sampler2D_1)], varys + 8 * SIMT_MAXLANE, fscratch, VL, 8, 9);
        int uc = iak_sunit(p, KB_SamplerCube_0);
        const sgl_tex *sc = (uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
        const int analytic = sgl_norm_cube_analytic && sc && sc->is_norm_cube;
        vfloat32m2_t nx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t ny = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t nz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t ndl;
        if (__builtin_expect(analytic, 1)) {
            vfloat32m2_t t0x = GIK_V(4), t0y = GIK_V(5), t0z = GIK_V(6);
            vfloat32m2_t s0 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t0x, t0x, VL), t0y, t0y, VL), t0z, t0z, VL);
            vfloat32m2_t inv0 = __riscv_vmerge_vvm_f32m2(
                __riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(s0, VL),
                __riscv_vmfgt_vf_f32m2_b16(s0, 0.f, VL), VL);
            ndl = __riscv_vfmul_vv_f32m2(
                __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t0x, nx, VL), t0y, ny, VL), t0z, nz, VL),
                inv0, VL);
        } else {
            float cube_buf[3 * SGL_SIMT_LANES];
            iak_cube_rgb_rows_m2(sc, varys + 4 * SIMT_MAXLANE, cube_buf, VL);
            nx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            ny = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch, VL), 2.f, VL), -1.f, VL);
            nz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(fscratch + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            vfloat32m2_t lx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(cube_buf, VL), 2.f, VL), -1.f, VL);
            vfloat32m2_t ly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(cube_buf + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            vfloat32m2_t lz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(cube_buf + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
            ndl = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, nx, VL), ly, ny, VL), lz, nz, VL);
        }
        if (__builtin_expect(!analytic, 0) &&
            sgl_rvv_any_b16(__riscv_vmfgt_vf_f32m2_b16(ndl, 2.f, VL), VL))
            return glsl_fs_kernel_interaction_gl4es_hot_rgb_full(p, varys, vl, samplers, ustore, out);
        vint32m2_t ndl_i = __riscv_vfcvt_rtz_x_f_v_i32m2(
            __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(ndl, 32768.f, VL), 0.5f, VL), VL);
        vuint32m2_t ndl_q = __riscv_vreinterpret_v_i32m2_u32m2(__riscv_vmax_vx_i32m2(ndl_i, 0, VL));
        vuint32m2_t lr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(a2_buf, VL), ndl_q, VL), 15, VL);
        vuint32m2_t lg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(a2_buf + SGL_SIMT_LANES, VL), ndl_q, VL), 15, VL);
        vuint32m2_t lb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, VL), ndl_q, VL), 15, VL);
        vuint32m2_t lor = __riscv_vor_vv_u32m2(__riscv_vor_vv_u32m2(lr, lg, VL), lb, VL);
        if (__builtin_expect(!sgl_rvv_any_b16(__riscv_vmsne_vx_u32m2_b16(lor, 0u, VL), VL), 0))
            return iak_zero_out_m2(out, 3, VL);
        __riscv_vse32_v_u32m2(a2_buf, lr, VL);
        __riscv_vse32_v_u32m2(a2_buf + SGL_SIMT_LANES, lg, VL);
        __riscv_vse32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, lb, VL);

        if (ep.has_spec) {
            vfloat32m2_t t6x = GIK_V(28), t6y = GIK_V(29), t6z = GIK_V(30);
            vfloat32m2_t sd = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, t6x, VL), t6y, t6y, VL), t6z, t6z, VL);
            vfloat32m2_t rinv = __riscv_vmerge_vvm_f32m2(
                __riscv_vfmv_v_f_f32m2(0.f, VL), sgl_rvv_rsqrt_fast_m2(sd, VL),
                __riscv_vmfgt_vf_f32m2_b16(sd, 0.f, VL), VL);
            vfloat32m2_t ndh = __riscv_vfmul_vv_f32m2(
                __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(t6x, nx, VL), t6y, ny, VL), t6z, nz, VL),
                rinv, VL);
            __riscv_vse32_v_f32m2(ndh_buf, ndh, VL);
        }
    }

    /* Phase 3: Diffuse + optional specular in Q0.15 e32m2 (zero FP converts). */
    iak_fetch_vary_rgb_q15_full(samplers[iak_sunit(p, KB_Sampler2D_4)], varys + 20 * SIMT_MAXLANE, a3_buf, 20, 21);
    int do_spec = 0;
    uint32_t spec6_q15[3 * SGL_SIMT_LANES];
    if (ep.has_spec) {
        const sgl_tex *s6 = samplers[iak_sunit(p, KB_Sampler2D_6)];
        vfloat32m2_t ndh = __riscv_vle32_v_f32m2(ndh_buf, VL);
        if (s6 && (s6->left_edge_zero_rgb & 1u) == 1u && s6->nmip <= 1 &&
            sgl_wrap_axis(s6->wrap, 0) == SGL_WRAP_CLAMP &&
            !sgl_rvv_any_b16(__riscv_vmfgt_vf_f32m2_b16(ndh, 0.f, VL), VL)) {
            ++sgl_dbg_iak_spec_skips;
        } else {
            do_spec = 1;
            if (s6 && s6->h == 1 && !s6->is_depth && !sgl_sampler_mixed_filter(s6) &&
                !SGL_WRAP_HAS_MIRROR(s6->wrap) && s6->nmip <= 1 && s6->max_aniso <= 1.f &&
                !sgl_rvv_mag_downgrade_enabled) {
                iak_fetch_vary_rgb_q15_full(s6, ndh_buf, spec6_q15, -1, -1);
            } else {
                __riscv_vse32_v_f32m2(fscratch, ndh, VL);
                __riscv_vse32_v_f32m2(fscratch + SGL_SIMT_LANES, ndh, VL);
                iak_fetch_vary_rgb_q15_full(s6, fscratch, spec6_q15, -1, -1);
            }
            iak_fetch_vary_rgb_q15_full(samplers[iak_sunit(p, KB_Sampler2D_5)], varys + 24 * SIMT_MAXLANE, spec5_q15, 24, 25);
        }
    }

    /* 100% inline-GVEC e32m2 Q0.15 color combine (vmul, vsrl, vadd, vminu.vv):
     * zero C helper calls, zero vsetvli mode switches, zero FP spills, zero TLS calls. */
    vuint32m2_t lr = __riscv_vle32_v_u32m2(a2_buf, VL);
    vuint32m2_t lg = __riscv_vle32_v_u32m2(a2_buf + SGL_SIMT_LANES, VL);
    vuint32m2_t lb = __riscv_vle32_v_u32m2(a2_buf + 2 * SGL_SIMT_LANES, VL);
    size_t d_rsh = ep.d_rsh;
    vuint32m2_t dr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vle32_v_u32m2(a3_buf, VL), ep.dg_q[0], VL), 15, VL);
    vuint32m2_t dg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vle32_v_u32m2(a3_buf + SGL_SIMT_LANES, VL), ep.dg_q[1], VL), 15, VL);
    vuint32m2_t db = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(__riscv_vle32_v_u32m2(a3_buf + 2 * SGL_SIMT_LANES, VL), ep.dg_q[2], VL), 15, VL);
    vuint32m2_t cr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(dr, lr, VL), d_rsh, VL);
    vuint32m2_t cg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(dg, lg, VL), d_rsh, VL);
    vuint32m2_t cb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(db, lb, VL), d_rsh, VL);
    if (do_spec) {
        size_t p_rsh = ep.p_rsh;
        vuint32m2_t sr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(spec6_q15, VL), __riscv_vle32_v_u32m2(spec5_q15, VL), VL), 15, VL);
        vuint32m2_t sg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(spec6_q15 + SGL_SIMT_LANES, VL), __riscv_vle32_v_u32m2(spec5_q15 + SGL_SIMT_LANES, VL), VL), 15, VL);
        vuint32m2_t sb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(__riscv_vle32_v_u32m2(spec6_q15 + 2 * SGL_SIMT_LANES, VL), __riscv_vle32_v_u32m2(spec5_q15 + 2 * SGL_SIMT_LANES, VL), VL), 15, VL);
        sr = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(sr, ep.pg_q[0], VL), 15, VL);
        sg = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(sg, ep.pg_q[1], VL), 15, VL);
        sb = __riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(sb, ep.pg_q[2], VL), 15, VL);
        cr = __riscv_vadd_vv_u32m2(cr, __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(sr, lr, VL), p_rsh, VL), VL);
        cg = __riscv_vadd_vv_u32m2(cg, __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(sg, lg, VL), p_rsh, VL), VL);
        cb = __riscv_vadd_vv_u32m2(cb, __riscv_vsrl_vx_u32m2(__riscv_vmul_vv_u32m2(sb, lb, VL), p_rsh, VL), VL);
    }
    vuint32m2_t v32k = __riscv_vmv_v_x_u32m2(32768u, VL);
    cr = __riscv_vminu_vv_u32m2(cr, v32k, VL);
    cg = __riscv_vminu_vv_u32m2(cg, v32k, VL);
    cb = __riscv_vminu_vv_u32m2(cb, v32k, VL);

    /* Direct e32m2 Q0.15 epilogue: zero FP ops, zero vsetvli, zero TLS calls. */
    if (ep.want_u8_rgb1 && (ep.gw_is_one || ep.gamma_cache)) {
        vuint32m2_t R, G, B;
        if (ep.gw_is_one) {
            R = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vx_u32m2(cr, 255u, VL), 16384u, VL), 15, VL);
            G = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vx_u32m2(cg, 255u, VL), 16384u, VL), 15, VL);
            B = __riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vmul_vx_u32m2(cb, 255u, VL), 16384u, VL), 15, VL);
        } else {
            const uint32_t *lut_u8 = ep.gamma_cache->lut_u8;
            vuint32m2_t ir = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cr, 16u, VL), 3, VL), ~3u, VL);
            vuint32m2_t ig = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cg, 16u, VL), 3, VL), ~3u, VL);
            vuint32m2_t ib = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cb, 16u, VL), 3, VL), ~3u, VL);
            R = __riscv_vluxei32_v_u32m2(lut_u8, ir, VL);
            G = __riscv_vluxei32_v_u32m2(lut_u8, ig, VL);
            B = __riscv_vluxei32_v_u32m2(lut_u8, ib, VL);
        }
        vuint32m2_t pk = __riscv_vor_vv_u32m2(
            __riscv_vor_vv_u32m2(R, __riscv_vsll_vx_u32m2(G, 8, VL), VL),
            __riscv_vsll_vx_u32m2(B, 16, VL), VL);
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vreinterpret_v_u32m2_f32m2(pk), VL);
        return 3;
    }
    if (ep.gamma_cache) {
        const float *gamma_lut = ep.gamma_cache->lut;
        vuint32m2_t ir = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cr, 16u, VL), 3, VL), ~3u, VL);
        vuint32m2_t ig = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cg, 16u, VL), 3, VL), ~3u, VL);
        vuint32m2_t ib = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(cb, 16u, VL), 3, VL), ~3u, VL);
        __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vluxei32_v_f32m2(gamma_lut, ir, VL), VL);
        __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], __riscv_vluxei32_v_f32m2(gamma_lut, ig, VL), VL);
        __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], __riscv_vluxei32_v_f32m2(gamma_lut, ib, VL), VL);
        return 1;
    }
    const float inv32768 = 1.f / 32768.f;
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(cr, VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(cg, VL), inv32768, VL), VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(cb, VL), inv32768, VL), VL);
    if (!ep.gw_is_one) iak_gamma_pow_rows_m2(out, ep.gw, VL);
    return 1;
}
/* Replicate active lane vl-1 into inactive lanes [vl..VL-1] for the 21 (RGB)
 * or 22 (RGBA) varyings read by interaction_gl4es_hot*_full at static VLMAX
 * (0 dynamic vsetvli), preserving all lane-independent outputs and idempotent
 * any/all early-outs without duplicating 2000-insn dynamic-VL kernel bodies. */
static SGL_RVV_NO_SLP __attribute__((noinline)) void iak_pad_varys_tail(
        const float *varys, float *pv, int vl, int with_alpha)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    static const uint8_t rows[22] = {
        0, 1, 2,  4, 5, 6,  8, 9,  12, 13, 15,  16, 17, 19,  20, 21,  24, 25,  28, 29, 30,  3
    };
    const int nrows = with_alpha ? 22 : 21;
    vbool16_t act = __riscv_vmsltu_vx_u32m2_b16(__riscv_vid_v_u32m2(VL), (uint32_t)vl, VL);
    const size_t last = (size_t)(vl - 1);
    for (int i = 0; i < nrows; ++i) {
        size_t off = (size_t)rows[i] * SIMT_MAXLANE;
        vfloat32m2_t v = __riscv_vle32_v_f32m2(varys + off, VL);
        vfloat32m2_t fill = __riscv_vfmv_v_f_f32m2(varys[off + last], VL);
        __riscv_vse32_v_f32m2(pv + off, __riscv_vmerge_vvm_f32m2(fill, v, act, VL), VL);
    }
}

static SGL_RVV_NO_SLP __attribute__((noinline)) int glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_tail(
        glsl_program *p, const float *varys, int vl,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out, int zero_alpha)
{
    float pv[32 * SIMT_MAXLANE];
    iak_pad_varys_tail(varys, pv, vl, 0);
    return glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_full(
        p, pv, SGL_SIMT_LANES, samplers, ustore, out, zero_alpha);
}

static SGL_RVV_NO_SLP __attribute__((noinline)) int glsl_fs_kernel_interaction_gl4es_hot_tail(
        glsl_program *p, const float *varys, int vl,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, float *out, int rgb_only)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    float pv[32 * SIMT_MAXLANE];
    float tmp_out[4 * SIMT_MAXLANE];
    iak_pad_varys_tail(varys, pv, vl, !rgb_only);
    int rc = rgb_only
        ? glsl_fs_kernel_interaction_gl4es_hot_rgb_full(p, pv, SGL_SIMT_LANES, samplers, ustore, tmp_out)
        : glsl_fs_kernel_interaction_gl4es_hot_full(p, pv, SGL_SIMT_LANES, samplers, ustore, tmp_out);
    if (rc) {
        vbool16_t act = __riscv_vmsltu_vx_u32m2_b16(__riscv_vid_v_u32m2(VL), (uint32_t)vl, VL);
        int nch = (rc == 3) ? 1 : (rgb_only ? 3 : 4);
        for (int c = 0; c < nch; ++c) {
            float *dst = &out[c * SIMT_MAXLANE];
            vfloat32m2_t oldv = __riscv_vle32_v_f32m2(dst, VL);
            vfloat32m2_t newv = __riscv_vle32_v_f32m2(&tmp_out[c * SIMT_MAXLANE], VL);
            __riscv_vse32_v_f32m2(dst, __riscv_vmerge_vvm_f32m2(oldv, newv, act, VL), VL);
        }
    }
    return rc;
}
#endif

/* Select separately compiled schedules once per batch. A runtime branch inside
 * the arithmetic would keep the reference path's long vector lifetimes alive. */
static int glsl_fs_kernel_interaction_gl4es(glsl_program *p,const float *varys,int vl,
    const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],const float *ustore,float *out)
{
#ifdef SGL_LIGHTING_AB_CLONES
    if(sgl_fragment_late_vectors==4)
        return glsl_fs_kernel_interaction_gl4es_ndh(p,varys,vl,samplers,ustore,out);
    if(sgl_fragment_late_vectors>=2&&!sgl_light_probe_enabled&&!sgl_dbg_iak_light_unity) {
        if(sgl_fragment_late_vectors==3)
            return glsl_fs_kernel_interaction_gl4es_clean(p,varys,vl,samplers,ustore,out);
        return glsl_fs_kernel_interaction_gl4es_hot(p,varys,vl,samplers,ustore,out);
    }
    if(sgl_fragment_late_vectors)
        return glsl_fs_kernel_interaction_gl4es_late(p,varys,vl,samplers,ustore,out);
    return glsl_fs_kernel_interaction_gl4es_early(p,varys,vl,samplers,ustore,out);
#else
    if(sgl_fragment_late_vectors>=2&&!sgl_light_probe_enabled&&!sgl_dbg_iak_light_unity) {
        const int tail_pad_ok = (vl > 0) && !sgl_rvv_mag_downgrade_enabled &&
            (sgl_simt_deriv_valid || !sgl_mip_enabled);
        if(!sgl_simt_alpha_needed) {
            if(__builtin_expect(vl==SGL_SIMT_LANES,1)) {
                if(__builtin_expect(sgl_lighting_e16_enabled,1))
                    return glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_full(p,varys,vl,samplers,ustore,out,0);
                return glsl_fs_kernel_interaction_gl4es_hot_rgb_full(p,varys,vl,samplers,ustore,out);
            }
            if(__builtin_expect(tail_pad_ok, 1)) {
                if(sgl_lighting_e16_enabled)
                    return glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_tail(p,varys,vl,samplers,ustore,out,0);
                return glsl_fs_kernel_interaction_gl4es_hot_tail(p,varys,vl,samplers,ustore,out,1);
            }
            return glsl_fs_kernel_interaction_gl4es_late(p,varys,vl,samplers,ustore,out);
        }
        /* When alpha is requested but diffuse.a == 0 and spec.a == 0, gl_FragColor.a
         * is identically 0.0 -> share the fast Q0.15 RGB path + zero alpha row. */
        if(sgl_lighting_e16_enabled) {
            int o0 = iak_uoff(p, KB_Fragment_ProgramEnv_0);
            int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
            if(o0 >= 0 && ustore[o0 + 3] == 0.f && (o1 < 0 ? 0 : ustore[o1 + 3] == 0.f)) {
                int rc = 0;
                if(__builtin_expect(vl == SGL_SIMT_LANES, 1))
                    rc = glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_full(p, varys, vl, samplers, ustore, out, 1);
                else if(tail_pad_ok)
                    rc = glsl_fs_kernel_interaction_gl4es_hot_rgb_e16_tail(p, varys, vl, samplers, ustore, out, 1);
                if(rc) {
                    if(rc != 3) {
                        const size_t VL = SGL_RVV_VLMAX_CONST;
                        __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], __riscv_vfmv_v_f_f32m2(0.f, VL), VL);
                    }
                    return rc;
                }
            }
        }
        if(__builtin_expect(vl==SGL_SIMT_LANES,1))
            return glsl_fs_kernel_interaction_gl4es_hot_full(p,varys,vl,samplers,ustore,out);
        if(__builtin_expect(tail_pad_ok, 1))
            return glsl_fs_kernel_interaction_gl4es_hot_tail(p,varys,vl,samplers,ustore,out,0);
        return glsl_fs_kernel_interaction_gl4es_late(p,varys,vl,samplers,ustore,out);
    }
    return glsl_fs_kernel_interaction_gl4es_late(p,varys,vl,samplers,ustore,out);
#endif
}

/* Source-group-preserving sampling helpers for grouped lighting schedules
 * (consolidated from sg_lighting_groups.inc): fetch planning, m2/m1 run
 * fetchers, active-lane cube sampling, per-group setup reuse, and direct
 * independent-sampler dispatch. */

typedef struct {
    int linear, lod, taps;
    float frac, su, sv, invN;
} iak_fetch_plan;

static iak_fetch_plan iak_plan_fetch(const sgl_tex *s, const float *uv, int n,
                                     const sgl_uv_deriv *d)
{
    iak_fetch_plan p = {0, 0, 1, 0.f, 0.f, 0.f, 1.f};
    if (s->is_depth || s->min_filter != 1) return p;
    p.linear = 1;
    int mip = sgl_mip_enabled && s->mip_filter && s->nmip > 1;
    float rho = 0.f;
    if (d) {
        float aniso = s->max_aniso; if (aniso < 1.f) aniso = 1.f;
        if (!(aniso > 1.f) && !mip) return p;
        float fw = (float)s->w, fh = (float)s->h;
        float dudx = d->dudx * fw, dvdx = d->dvdx * fh;
        float dudy = d->dudy * fw, dvdy = d->dvdy * fh;
        float sx = dudx * dudx + dvdx * dvdx, sy = dudy * dudy + dvdy * dvdy;
        if (!(aniso > 1.f)) {
            float m2 = sx > sy ? sx : sy;
            if (m2 <= 1.0f) return p;
            rho = __builtin_sqrtf(m2);
        } else {
            float px = __builtin_sqrtf(sx), py = __builtin_sqrtf(sy);
            float hi = px > py ? px : py, lo = px < py ? px : py;
            rho = hi;
            if (lo > 0.f && hi > lo) {
                int N = (int)(hi / lo + .5f), maxN = (int)aniso;
                if (maxN < 1) maxN = 1;
                if (N < 1) N = 1;
                if (N > maxN) N = maxN;
                if (N > 1) {
                    p.taps = N; p.invN = 1.f / (float)N;
                    p.su = (px >= py ? d->dudx : d->dudy) * p.invN;
                    p.sv = (px >= py ? d->dvdx : d->dvdy) * p.invN;
                    p.lod = mip ? sgl_rvv_pick_lod(s, lo, &p.frac) : 0;
                    goto finish;
                }
            }
        }
    } else {
        if (!(sgl_rvv_mag_downgrade_enabled || (sgl_mip_enabled && s->nmip > 1)) || n < 2) return p;
        float du = uv[n - 1] - uv[0]; if (du < 0.f) du = -du;
        float dv = uv[SGL_SIMT_LANES + n - 1] - uv[SGL_SIMT_LANES]; if (dv < 0.f) dv = -dv;
        float inv = 1.f / (float)(n - 1);
        float tu = du * inv * (float)s->w, tv = dv * inv * (float)s->h;
        if (sgl_rvv_mag_downgrade_enabled && tu <= 1.f && tv <= 1.f) { p.linear = 0; return p; }
        rho = tu > tv ? tu : tv;
    }
    if (mip) p.lod = sgl_rvv_pick_lod(s, rho, &p.frac);
    if (!p.lod) p.frac = 0.f;
finish:
    if (s->mip_filter != 2 || !sgl_mip_trilinear_enabled || !(p.frac > 0.f) || p.lod + 1 >= s->nmip)
        p.frac = 0.f;
    return p;
}

#define IAK_DEFINE_FETCH_RUN(FN, VEC, VLMAX_C, VSETVL, VLE, VSE, VFMV, VFADD_VF, VFADD_VV, \
                             VFMUL_VF, VFMACC_VV, VFMACC_VF, VFSUB_VV, \
                             S_NEAR, S_BILIN_ROWS, S_TRILIN_ROWS) \
static __attribute__((noinline)) void FN##_trilin(const sgl_tex *s, const float *uv, float *rgba, \
    size_t n, float inv255, const iak_fetch_plan *p, const float *weights) \
{ \
    sgl_tex next = sgl_rvv_mip_view(s, p->lod + 1); \
    float tmp[4 * SGL_SIMT_LANES]; \
    S_BILIN_ROWS(&next, uv, tmp, n, inv255, s->wrap, 15); \
    for (int c = 0; c < 4; ++c) { \
        VEC c0 = VLE(rgba + c * SGL_SIMT_LANES, n); \
        VEC c1 = VLE(tmp + c * SGL_SIMT_LANES, n); \
        VEC d = VFSUB_VV(c1, c0, n); \
        VEC outv = weights ? VFMACC_VV(c0, VLE(weights, n), d, n) \
                           : VFMACC_VF(c0, p->frac, d, n); \
        VSE(rgba + c * SGL_SIMT_LANES, outv, n); \
    } \
} \
static __attribute__((noinline)) void FN##_aniso(const sgl_tex *s, const sgl_tex *level, \
    const float *uv, float *rgba, size_t n, float inv255, const iak_fetch_plan *p) \
{ \
    float acc[4 * SGL_SIMT_LANES], uvk[2 * SGL_SIMT_LANES], tap[4 * SGL_SIMT_LANES]; \
    VEC z0 = VFMV(0.f, n); \
    for (int c = 0; c < 4; ++c) VSE(acc + c * SGL_SIMT_LANES, z0, n); \
    float first = -.5f * (float)(p->taps - 1); \
    for (int k = 0; k < p->taps; ++k) { \
        float off = first + (float)k; \
        VSE(uvk, VFADD_VF(VLE(uv, n), off * p->su, n), n); \
        VSE(uvk + SGL_SIMT_LANES, VFADD_VF(VLE(uv + SGL_SIMT_LANES, n), off * p->sv, n), n); \
        S_TRILIN_ROWS(s, level, p->lod, p->frac, uvk, tap, n, inv255, s->wrap, 15); \
        for (int c = 0; c < 4; ++c) { \
            VEC ac = VLE(acc + c * SGL_SIMT_LANES, n); \
            VSE(acc + c * SGL_SIMT_LANES, VFADD_VV(ac, VLE(tap + c * SGL_SIMT_LANES, n), n), n); \
        } \
    } \
    for (int c = 0; c < 4; ++c) \
        VSE(rgba + c * SGL_SIMT_LANES, VFMUL_VF(VLE(acc + c * SGL_SIMT_LANES, n), p->invN, n), n); \
} \
static __attribute__((noinline)) void FN##_near(const sgl_tex *s, const float *uv, float *rgba, \
    size_t n, float inv255) \
{ \
    VEC u = VLE(uv, n), v = VLE(uv + SGL_SIMT_LANES, n); \
    VEC r, g, b, a; \
    S_NEAR(s, u, v, n, inv255, s->wrap, &r, &g, &b, &a); \
    VSE(rgba, r, n); VSE(rgba + SGL_SIMT_LANES, g, n); \
    VSE(rgba + 2 * SGL_SIMT_LANES, b, n); VSE(rgba + 3 * SGL_SIMT_LANES, a, n); \
} \
static __attribute__((noinline)) void FN(const sgl_tex *s, const float *uv, float *rgba, \
    int count, float inv255, const iak_fetch_plan *p, const float *weights) \
{ \
    sgl_tex level = sgl_rvv_mip_view(s, p->lod); \
    const size_t vlmax = VLMAX_C; \
    for (int base = 0; base < count;) { \
        size_t rem = (size_t)(count - base); \
        size_t n = (rem >= vlmax) ? vlmax : VSETVL(rem); \
        if (!p->linear) { \
            FN##_near(s, uv + base, rgba + base, n, inv255); \
        } else if (p->taps == 1) { \
            S_BILIN_ROWS(&level, uv + base, rgba + base, n, inv255, s->wrap, 15); \
            if (p->frac > 0.f) \
                FN##_trilin(s, uv + base, rgba + base, n, inv255, p, weights ? weights + base : 0); \
        } else { \
            FN##_aniso(s, &level, uv + base, rgba + base, n, inv255, p); \
        } \
        base += (int)n; \
    } \
}

IAK_DEFINE_FETCH_RUN(iak_fetch_run_m2, vfloat32m2_t, SGL_RVV_VLMAX_CONST, __riscv_vsetvl_e32m2,
    __riscv_vle32_v_f32m2, __riscv_vse32_v_f32m2, __riscv_vfmv_v_f_f32m2,
    __riscv_vfadd_vf_f32m2, __riscv_vfadd_vv_f32m2, __riscv_vfmul_vf_f32m2,
    __riscv_vfmacc_vv_f32m2, __riscv_vfmacc_vf_f32m2, __riscv_vfsub_vv_f32m2,
    sgl_rvv_sample2d_nearest_m2, sgl_rvv_bilinear_rows_m2, sgl_rvv_tap_trilinear_rows_m2)

IAK_DEFINE_FETCH_RUN(iak_fetch_run_m1, vfloat32m1_t, SGL_RVV_VLMAX_M1_CONST, __riscv_vsetvl_e32m1,
    __riscv_vle32_v_f32m1, __riscv_vse32_v_f32m1, __riscv_vfmv_v_f_f32m1,
    __riscv_vfadd_vf_f32m1, __riscv_vfadd_vv_f32m1, __riscv_vfmul_vf_f32m1,
    __riscv_vfmacc_vv_f32m1, __riscv_vfmacc_vf_f32m1, __riscv_vfsub_vv_f32m1,
    sgl_rvv_sample2d_nearest_m1, sgl_rvv_bilinear_rows_m1, sgl_rvv_tap_trilinear_rows_m1)

#undef IAK_DEFINE_FETCH_RUN

SGL_RVV_ALWAYS_INLINE void iak_load_rgba_rows_m2(const float *rgba, size_t vl,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    *r = __riscv_vle32_v_f32m2(rgba, vl);
    *g = __riscv_vle32_v_f32m2(rgba + SGL_SIMT_LANES, vl);
    *b = __riscv_vle32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, vl);
    *a = __riscv_vle32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, vl);
}

static __attribute__((noinline)) void iak_fetch_rows(const sgl_tex *s,
    const float *uv, float *rgba, int total, float inv255, int iu)
{
    int point = s->is_depth || s->min_filter != 1;
    if (point || (!sgl_rvv_mag_downgrade_enabled &&
       !(sgl_mip_enabled && s->mip_filter && s->nmip > 1) &&
       (iu < 0 || !(s->max_aniso > 1.f)))) {
        iak_fetch_plan plan = {!point, 0, 1, 0.f, 0.f, 0.f, 1.f};
        if (sgl_fragment_fetch_lanes == 32) iak_fetch_run_m1(s, uv, rgba, total, inv255, &plan, 0);
        else iak_fetch_run_m2(s, uv, rgba, total, inv255, &plan, 0);
        return;
    }
    int begin = 0, end = 0;
    float weights[SGL_SIMT_LANES];
    const int per_lane = sgl_fragment_fetch_weights;
    iak_fetch_plan pending = {0};
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        const sgl_sample_group *group = &sgl_simt_sample_groups[g];
        sgl_uv_deriv d, *dp = 0;
        int k = iu == 8 ? 0 : iu == 20 ? 2 : iu == 24 ? 4 : -1;
        if (group->deriv_valid && k >= 0) {
            d.dudx = group->dx[k]; d.dudy = group->dy[k];
            d.dvdx = group->dx[k + 1]; d.dvdy = group->dy[k + 1]; dp = &d;
        }
        iak_fetch_plan plan = iak_plan_fetch(s, uv + end, group->lanes, dp);
        int same = plan.linear == pending.linear && plan.lod == pending.lod && plan.taps == pending.taps;
        if (same) {
            if (plan.taps == 1) same = per_lane || !memcmp(&plan.frac, &pending.frac, sizeof(float));
            else same = !memcmp(&plan.frac, &pending.frac, 4 * sizeof(float));
        }
        if (end > begin && !same) {
            const float *w = per_lane && pending.taps == 1 ? weights + begin : 0;
            if (sgl_fragment_fetch_lanes == 32) iak_fetch_run_m1(s, uv + begin, rgba + begin, end - begin, inv255, &pending, w);
            else iak_fetch_run_m2(s, uv + begin, rgba + begin, end - begin, inv255, &pending, w);
            begin = end;
        }
        if (end == begin) pending = plan;
        else if (per_lane && plan.taps == 1 && plan.frac > 0.f) pending.frac = 1.f;
        if (per_lane && plan.taps == 1)
            __riscv_vse32_v_f32m2(weights + end, __riscv_vfmv_v_f_f32m2(plan.frac, group->lanes), group->lanes);
        end += group->lanes;
    }
    if (end > begin) {
        const float *w = per_lane && pending.taps == 1 ? weights + begin : 0;
        if (sgl_fragment_fetch_lanes == 32) iak_fetch_run_m1(s, uv + begin, rgba + begin, end - begin, inv255, &pending, w);
        else iak_fetch_run_m2(s, uv + begin, rgba + begin, end - begin, inv255, &pending, w);
    }
}

SGL_RVV_ALWAYS_INLINE void iak_cube_fetch_sample(const sgl_tex *s,
    vfloat32m2_t u, vfloat32m2_t v, size_t vl, float inv255, int filter, int wrap,
    const sgl_uv_deriv *d, vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    (void)filter; (void)wrap; (void)d;
    float uv[2 * SGL_SIMT_LANES], rgba[4 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(uv, u, vl); __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, v, vl);
    iak_fetch_rows(s, uv, rgba, (int)vl, inv255, -1);
    iak_load_rgba_rows_m2(rgba, vl, r, g, b, a);
}

#define sgl_cube_faces_m2 iak_cube_fetch_faces
#define sgl_rvv_sample2d_m2 iak_cube_fetch_sample
#define SGL_SAMPLE_CUBE_ONLY
#include "sg_sample_rvv.inc"
#undef sgl_cube_faces_m2
#undef sgl_rvv_sample2d_m2

/* Cube sampling has no analytic derivatives, so its saved plans are isotropic.
 * RGB-only: the lighting shader discards cube alpha. */
static __attribute__((noinline)) void iak_cube_fetch_rgb(const sgl_tex *s,
    const float *uv, float *rgb, int count, float inv255, const iak_fetch_plan *p,
    const float *weights)
{
    sgl_tex level = sgl_rvv_mip_view(s, p->lod);
    size_t n = (size_t)count;
    if (!p->linear) {
        vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, n);
        vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, n);
        vfloat32m2_t r, g, b;
        sgl_rvv_sample2d_nearest_m2(s, u, v, n, inv255, s->wrap, &r, &g, &b, (vfloat32m2_t *)0);
        __riscv_vse32_v_f32m2(rgb, r, n);
        __riscv_vse32_v_f32m2(rgb + SGL_SIMT_LANES, g, n);
        __riscv_vse32_v_f32m2(rgb + 2 * SGL_SIMT_LANES, b, n);
        return;
    }
    sgl_rvv_bilinear_rows_m2(&level, uv, rgb, n, inv255, s->wrap, 7);
    if (p->frac > 0.f) {
        sgl_tex next = sgl_rvv_mip_view(s, p->lod + 1);
        float tmp[3 * SGL_SIMT_LANES];
        sgl_rvv_bilinear_rows_m2(&next, uv, tmp, n, inv255, s->wrap, 7);
        vfloat32m2_t w = __riscv_vle32_v_f32m2(weights, n);
        for (int c = 0; c < 3; ++c) {
            vfloat32m2_t c0 = __riscv_vle32_v_f32m2(rgb + c * SGL_SIMT_LANES, n);
            vfloat32m2_t c1 = __riscv_vle32_v_f32m2(tmp + c * SGL_SIMT_LANES, n);
            __riscv_vse32_v_f32m2(rgb + c * SGL_SIMT_LANES,
                __riscv_vfmacc_vv_f32m2(c0, w, __riscv_vfsub_vv_f32m2(c1, c0, n), n), n);
        }
    }
}

static __attribute__((noinline)) void iak_cube_active_rows(const sgl_tex *s,
    const float *uv, const float *full, const uint32_t *indices, float *rgb,
    int active, int all, float inv255)
{
    float weights[SGL_SIMT_LANES];
    int source = 0, begin = 0, end = 0;
    iak_fetch_plan pending = {0};
    for (int k = 0; k < sgl_simt_sample_group_count; ++k) {
        int lanes = sgl_simt_sample_groups[k].lanes, next = end;
        if (all) next = end + lanes;
        else while (next < active && indices[next] < (uint32_t)(source + lanes)) ++next;
        if (next > end) {
            iak_fetch_plan p = iak_plan_fetch(s, full + source, lanes, 0);
            if (end > begin && (p.linear != pending.linear || p.lod != pending.lod)) {
                iak_cube_fetch_rgb(s, uv + begin, rgb + begin, end - begin, inv255, &pending, weights + begin);
                begin = end;
            }
            if (end == begin) pending = p;
            else if (p.frac > 0.f) pending.frac = 1.f;
            __riscv_vse32_v_f32m2(weights + end, __riscv_vfmv_v_f_f32m2(p.frac, next - end), next - end);
            end = next;
        }
        source += lanes;
    }
    if (end > begin) iak_cube_fetch_rgb(s, uv + begin, rgb + begin, end - begin, inv255, &pending, weights + begin);
}

SGL_RVV_ALWAYS_INLINE void iak_cube_active_sample(const sgl_tex *s,
    vfloat32m2_t u, vfloat32m2_t v, vbool16_t mask, size_t vl, float inv255,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    int active = (int)__riscv_vcpop_m_b16(mask, vl), all = active == (int)vl;
    float uv[2 * SGL_SIMT_LANES], original[2 * SGL_SIMT_LANES], rgb[3 * SGL_SIMT_LANES];
    uint32_t indices[SGL_SIMT_LANES];
    int point = s->is_depth || s->min_filter != 1;
    int independent = point || (!sgl_rvv_mag_downgrade_enabled &&
        !(sgl_mip_enabled && s->mip_filter && s->nmip > 1));
    if (all) {
        __riscv_vse32_v_f32m2(uv, u, vl);
        __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, v, vl);
    } else {
        if (!independent) {
            __riscv_vse32_v_f32m2(original, u, vl);
            __riscv_vse32_v_f32m2(original + SGL_SIMT_LANES, v, vl);
            vuint32m2_t ids = __riscv_vid_v_u32m2(vl);
            __riscv_vse32_v_u32m2(indices, __riscv_vcompress_vm_u32m2(ids, mask, vl), active);
        }
        __riscv_vse32_v_f32m2(uv, __riscv_vcompress_vm_f32m2(u, mask, vl), active);
        __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, __riscv_vcompress_vm_f32m2(v, mask, vl), active);
    }
    if (independent) {
        iak_fetch_plan p = {!point, 0, 1, 0.f, 0.f, 0.f, 1.f};
        iak_cube_fetch_rgb(s, uv, rgb, active, inv255, &p, 0);
    } else {
        iak_cube_active_rows(s, uv, all ? uv : original, indices, rgb, active, all, inv255);
    }
    if (all) {
        *r = __riscv_vle32_v_f32m2(rgb, vl);
        *g = __riscv_vle32_v_f32m2(rgb + SGL_SIMT_LANES, vl);
        *b = __riscv_vle32_v_f32m2(rgb + 2 * SGL_SIMT_LANES, vl);
    } else {
        vuint32m2_t offsets = __riscv_vsll_vx_u32m2(__riscv_viota_m_u32m2(mask, vl), 2, vl);
        vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.f, vl);
        *r = __riscv_vluxei32_v_f32m2_tumu(mask, zero, rgb, offsets, vl);
        *g = __riscv_vluxei32_v_f32m2_tumu(mask, zero, rgb + SGL_SIMT_LANES, offsets, vl);
        *b = __riscv_vluxei32_v_f32m2_tumu(mask, zero, rgb + 2 * SGL_SIMT_LANES, offsets, vl);
    }
    *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
}

SGL_RVV_ALWAYS_INLINE vbool16_t iak_cube_active_coord_mask(const sgl_tex *s,
    vbool16_t mask, size_t vl)
{
    if (vl > 64) return __riscv_vmset_m_b16(vl);
    if (!s || s->is_depth || s->min_filter != 1 ||
       !(sgl_rvv_mag_downgrade_enabled || (sgl_mip_enabled && s->mip_filter && s->nmip > 1)) ||
       __riscv_vcpop_m_b16(mask, vl) == vl) return mask;
    uint64_t bits = 0;
    __riscv_vsm_v_b16((uint8_t *)&bits, mask, vl);
    uint64_t needed = bits;
    int base = 0;
    for (int k = 0; k < sgl_simt_sample_group_count; ++k) {
        int lanes = sgl_simt_sample_groups[k].lanes;
        uint64_t selected = bits >> base;
        if (lanes < 64) selected &= ((uint64_t)1 << lanes) - 1;
        if (selected && lanes > 1) needed |= ((uint64_t)1 << base) | ((uint64_t)1 << (base + lanes - 1));
        base += lanes;
    }
    return __riscv_vlm_v_b16((const uint8_t *)&needed, vl);
}

#define sgl_cube_faces_m2 iak_cube_active_faces
#define SGL_CUBE_SAMPLE_FACE(S,U,V,M,N,I,R,G,B,A) iak_cube_active_sample(S,U,V,M,N,I,R,G,B,A)
#define SGL_CUBE_COORD_SETUP(S,M,N) vbool16_t _coord_mask=iak_cube_active_coord_mask(S,M,N);
#define SGL_CUBE_DIVIDE(NUM,DEN,N) __riscv_vfdiv_vv_f32m2_tumu(_coord_mask,z,NUM,DEN,N)
#define SGL_SAMPLE_CUBE_ONLY
#include "sg_sample_rvv.inc"
#undef SGL_CUBE_COORD_SETUP
#undef SGL_CUBE_DIVIDE
#undef SGL_CUBE_SAMPLE_FACE
#undef sgl_cube_faces_m2

/* Keep the two specialized cube dispatchers out-of-line so iak_group_cube_rows
 * never merges three full copies of sg_cube_rvv.inc into one function frame. */
#define IAK_DEFINE_CUBE_ROWS(FN, INNER) \
static __attribute__((noinline)) void FN(const sgl_tex *s, const float *xyz, float *rgba, size_t n, float inv255) \
{ \
    vfloat32m2_t r, g, b, a; \
    INNER(s, __riscv_vle32_v_f32m2(xyz, n), __riscv_vle32_v_f32m2(xyz + SGL_SIMT_LANES, n), \
          __riscv_vle32_v_f32m2(xyz + 2 * SGL_SIMT_LANES, n), n, inv255, &r, &g, &b, &a); \
    __riscv_vse32_v_f32m2(rgba, r, n); \
    __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, n); \
    __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, n); \
}
IAK_DEFINE_CUBE_ROWS(iak_cube_active_faces_rows, iak_cube_active_faces)
IAK_DEFINE_CUBE_ROWS(iak_cube_fetch_faces_rows, iak_cube_fetch_faces)
#undef IAK_DEFINE_CUBE_ROWS

/* Decision-independent sampler guard + out-of-line row sampler. */
SGL_RVV_ALWAYS_INLINE int iak_sample_independent(const sgl_tex *s, int iu)
{
    if (!s) return 0;
    if (s->is_depth || s->min_filter != 1) return 1;
    if (sgl_mip_enabled && s->mip_filter && s->nmip > 1) return 0;
    int analytic = iu == 8 || iu == 20 || iu == 24;
    if (analytic && s->max_aniso > 1.f) return 0;
    if (sgl_rvv_mag_downgrade_enabled) {
        if (!analytic) return 0;
        for (int g = 0; g < sgl_simt_sample_group_count; ++g)
            if (!sgl_simt_sample_groups[g].deriv_valid) return 0;
    }
    return 1;
}

static __attribute__((noinline)) void iak_independent_rows(const sgl_tex *s,
    const float *uv, float *rgba, size_t n, float inv255)
{
    if (s->is_depth || s->min_filter != 1) {
        vfloat32m2_t u = __riscv_vle32_v_f32m2(uv, n);
        vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES, n);
        vfloat32m2_t r, g, b, a;
        sgl_rvv_sample2d_nearest_m2(s, u, v, n, inv255, s->wrap, &r, &g, &b, &a);
        __riscv_vse32_v_f32m2(rgba, r, n);
        __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES, g, n);
        __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, b, n);
        __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES, a, n);
    } else {
        sgl_rvv_bilinear_rows_m2(s, uv, rgba, n, inv255, s->wrap, 15);
    }
}

static __attribute__((noinline)) void iak_group_setup_rows(const sgl_tex *s,
    const float *uv, float *rgba, float inv255, int iu)
{
    int last_valid = 0, base = 0;
    sgl_uv_deriv last_d = {0};
    iak_fetch_plan last_plan = {0};
    const int k = iu == 8 ? 0 : iu == 20 ? 2 : iu == 24 ? 4 : -1;
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        const sgl_sample_group *group = &sgl_simt_sample_groups[g];
        int n = group->lanes;
        sgl_uv_deriv d, *dp = 0;
        if (group->deriv_valid && k >= 0) {
            d.dudx = group->dx[k]; d.dudy = group->dy[k];
            d.dvdx = group->dx[k + 1]; d.dvdy = group->dy[k + 1]; dp = &d;
        }
        iak_fetch_plan p;
        if (dp && last_valid && !memcmp(dp, &last_d, sizeof d)) p = last_plan;
        else p = iak_plan_fetch(s, uv + base, n, dp);
        if (dp) { last_d = d; last_plan = p; last_valid = 1; }
        iak_fetch_run_m2(s, uv + base, rgba + base, n, inv255, &p, 0);
        base += n;
    }
}

int sgl_fragment_project_batch;

static __attribute__((noinline)) void iak_project_batch(const float *varys, int iu, int iv,
    vfloat32m2_t q, vbool16_t nonunit, size_t vl, vfloat32m2_t *u, vfloat32m2_t *v)
{
    uint64_t bits = 0;
    __riscv_vsm_v_b16((uint8_t *)&bits, nonunit, vl);
    const uint64_t full = UINT64_MAX >> (64 - vl);
    uint64_t divide = bits & full;
    if (divide != full) {
        unsigned base = 0;
        for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
            const unsigned lanes = (unsigned)sgl_simt_sample_groups[g].lanes;
            if (lanes) {
                const uint64_t span = (UINT64_MAX >> (64 - lanes)) << base;
                if (divide & span) divide |= span;
                base += lanes;
            }
        }
    }
    vfloat32m2_t su = __riscv_vle32_v_f32m2(varys + iu * SIMT_MAXLANE, vl);
    vfloat32m2_t sv = __riscv_vle32_v_f32m2(varys + iv * SIMT_MAXLANE, vl);
    if (divide == full) {
        *u = __riscv_vfdiv_vv_f32m2(su, q, vl);
        *v = __riscv_vfdiv_vv_f32m2(sv, q, vl);
    } else {
        /* Match the reference's whole-group decision, including unit q
         * lanes in a group containing at least one non-unit q. */
        vbool16_t mask = __riscv_vlm_v_b16((const uint8_t *)&divide, vl);
        *u = __riscv_vfdiv_vv_f32m2_tumu(mask, su, su, q, vl);
        *v = __riscv_vfdiv_vv_f32m2_tumu(mask, sv, sv, q, vl);
    }
}

SGL_RVV_ALWAYS_INLINE void iak_group_project(const float *varys, int iu, int iv,
    vfloat32m2_t q, size_t vl, vfloat32m2_t *u, vfloat32m2_t *v)
{
    vbool16_t nonunit = __riscv_vmfne_vf_f32m2_b16(q, 1.f, vl);
    if (!sgl_rvv_any_b16(nonunit, vl)) {
        *u = __riscv_vle32_v_f32m2(varys + iu * SGL_SIMT_LANES, vl);
        *v = __riscv_vle32_v_f32m2(varys + iv * SGL_SIMT_LANES, vl);
        return;
    }
    if (sgl_fragment_project_batch && vl <= 64 && sgl_simt_sample_group_count >= 4) {
        iak_project_batch(varys, iu, iv, q, nonunit, vl, u, v);
        return;
    }
    float qs[SGL_SIMT_LANES], us[SGL_SIMT_LANES], vs[SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(qs, q, vl);
    int base = 0;
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        size_t n = sgl_simt_sample_groups[g].lanes;
        vfloat32m2_t sq = __riscv_vle32_v_f32m2(qs + base, n);
        vfloat32m2_t su = __riscv_vle32_v_f32m2(varys + iu * SGL_SIMT_LANES + base, n);
        vfloat32m2_t sv = __riscv_vle32_v_f32m2(varys + iv * SGL_SIMT_LANES + base, n);
        if (sgl_rvv_any_b16(__riscv_vmfne_vf_f32m2_b16(sq, 1.f, n), n)) {
            su = __riscv_vfdiv_vv_f32m2(su, sq, n); sv = __riscv_vfdiv_vv_f32m2(sv, sq, n);
        }
        __riscv_vse32_v_f32m2(us + base, su, n); __riscv_vse32_v_f32m2(vs + base, sv, n);
        base += (int)n;
    }
    *u = __riscv_vle32_v_f32m2(us, vl); *v = __riscv_vle32_v_f32m2(vs, vl);
}

static __attribute__((noinline)) void iak_group_rows(const sgl_tex *s,
    const float *uv, float *rgba, size_t total, float inv255, int iu, int iv)
{
    if (sgl_fragment_fetch_groups) { iak_fetch_rows(s, uv, rgba, (int)total, inv255, iu); return; }
    if (sgl_fragment_sampler_reuse & 2) { iak_group_setup_rows(s, uv, rgba, inv255, iu); return; }
    (void)total; (void)iv;
    int base = 0;
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        const sgl_sample_group *group = &sgl_simt_sample_groups[g];
        size_t n = group->lanes;
        vfloat32m2_t u = __riscv_vle32_v_f32m2(uv + base, n);
        vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES + base, n);
        vfloat32m2_t r, green, b, a;
        sgl_uv_deriv d, *dp = 0;
        int k = iu == 8 ? 0 : iu == 20 ? 2 : iu == 24 ? 4 : -1;
        if (group->deriv_valid && k >= 0) {
            d.dudx = group->dx[k]; d.dudy = group->dy[k];
            d.dvdx = group->dx[k + 1]; d.dvdy = group->dy[k + 1]; dp = &d;
        }
        sgl_rvv_sample2d_m2(s, u, v, n, inv255, s->min_filter, s->wrap, dp, &r, &green, &b, &a);
        __riscv_vse32_v_f32m2(rgba + base, r, n);
        __riscv_vse32_v_f32m2(rgba + SGL_SIMT_LANES + base, green, n);
        __riscv_vse32_v_f32m2(rgba + 2 * SGL_SIMT_LANES + base, b, n);
        __riscv_vse32_v_f32m2(rgba + 3 * SGL_SIMT_LANES + base, a, n);
        base += (int)n;
    }
}

SGL_RVV_ALWAYS_INLINE void iak_group_sample2d_vary(const sgl_tex *s, const float *uv,
    size_t vl, float inv255, int iu, int iv, vfloat32m2_t *r, vfloat32m2_t *g,
    vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (!s) {
        *r = *g = *b = __riscv_vfmv_v_f_f32m2(0.f, vl); *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
        return;
    }
    float rgba[4 * SGL_SIMT_LANES];
    iak_group_rows(s, uv, rgba, vl, inv255, iu, iv);
    iak_load_rgba_rows_m2(rgba, vl, r, g, b, a);
}

SGL_RVV_ALWAYS_INLINE void iak_group_sample2d(const sgl_tex *s, vfloat32m2_t u, vfloat32m2_t v,
    size_t vl, float inv255, int iu, int iv, vfloat32m2_t *r, vfloat32m2_t *g,
    vfloat32m2_t *b, vfloat32m2_t *a)
{
    float uv[2 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(uv, u, vl); __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, v, vl);
    iak_group_sample2d_vary(s, uv, vl, inv255, iu, iv, r, g, b, a);
}

static __attribute__((noinline)) void iak_group_project_rows(const sgl_tex *s,
    const float *uv, const float *qs, float *rgba, size_t total, float inv255)
{
    vfloat32m2_t q = __riscv_vle32_v_f32m2(qs, total);
    vbool16_t nonunit = __riscv_vmand_mm_b16(__riscv_vmfne_vf_f32m2_b16(q, 0.f, total),
                                             __riscv_vmfne_vf_f32m2_b16(q, 1.f, total), total);
    if (!sgl_rvv_any_b16(nonunit, total)) {
        iak_group_rows(s, uv, rgba, total, inv255, -1, -1); return;
    }
    float projected[2 * SGL_SIMT_LANES];
    int base = 0;
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        size_t n = sgl_simt_sample_groups[g].lanes;
        vfloat32m2_t sq = __riscv_vle32_v_f32m2(qs + base, n);
        sq = __riscv_vmerge_vvm_f32m2(sq, __riscv_vfmv_v_f_f32m2(1.f, n), __riscv_vmfeq_vf_f32m2_b16(sq, 0.f, n), n);
        vfloat32m2_t u = __riscv_vle32_v_f32m2(uv + base, n);
        vfloat32m2_t v = __riscv_vle32_v_f32m2(uv + SGL_SIMT_LANES + base, n);
        if (sgl_rvv_any_b16(__riscv_vmfne_vf_f32m2_b16(sq, 1.f, n), n)) {
            u = __riscv_vfdiv_vv_f32m2(u, sq, n); v = __riscv_vfdiv_vv_f32m2(v, sq, n);
        }
        __riscv_vse32_v_f32m2(projected + base, u, n);
        __riscv_vse32_v_f32m2(projected + SGL_SIMT_LANES + base, v, n);
        base += (int)n;
    }
    iak_group_rows(s, projected, rgba, total, inv255, -1, -1);
}

static __attribute__((noinline)) void iak_group_project_sample(const sgl_tex *s,
    const float *varys, int iu, int iq, size_t vl, float inv255,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (s && (sgl_fragment_direct_inputs & 2)) {
        float rgba[4 * SGL_SIMT_LANES];
        iak_group_project_rows(s, varys + iu * SGL_SIMT_LANES, varys + iq * SGL_SIMT_LANES, rgba, vl, inv255);
        iak_load_rgba_rows_m2(rgba, vl, r, g, b, a);
        return;
    }
    vfloat32m2_t q = __riscv_vle32_v_f32m2(varys + iq * SGL_SIMT_LANES, vl), u, v;
    q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, vl), __riscv_vmfeq_vf_f32m2_b16(q, 0.f, vl), vl);
    iak_group_project(varys, iu, iu + 1, q, vl, &u, &v);
    iak_group_sample2d(s, u, v, vl, inv255, -1, -1, r, g, b, a);
}

static __attribute__((noinline)) void iak_group_cube_rows(const sgl_tex *s,
    const float *xyz, float *rgba, float inv255)
{
    if (sgl_fragment_cube_active || sgl_fragment_fetch_groups == 1) {
        size_t n = 0; for (int g = 0; g < sgl_simt_sample_group_count; ++g) n += sgl_simt_sample_groups[g].lanes;
        if (sgl_fragment_cube_active) iak_cube_active_faces_rows(s, xyz, rgba, n, inv255);
        else iak_cube_fetch_faces_rows(s, xyz, rgba, n, inv255);
        return;
    }
    int base = 0;
    for (int g = 0; g < sgl_simt_sample_group_count; ++g) {
        size_t n = sgl_simt_sample_groups[g].lanes;
        iak_cube_rgb_rows_m2(s, xyz + base, rgba + base, n);
        base += (int)n;
    }
}

SGL_RVV_ALWAYS_INLINE void iak_group_cube_vary(const sgl_tex *s,
    const float *xyz, size_t vl, float inv255,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    float rgba[3 * SGL_SIMT_LANES];
    iak_group_cube_rows(s, xyz, rgba, inv255);
    *r = __riscv_vle32_v_f32m2(rgba, vl); *g = __riscv_vle32_v_f32m2(rgba + SGL_SIMT_LANES, vl);
    *b = __riscv_vle32_v_f32m2(rgba + 2 * SGL_SIMT_LANES, vl); *a = __riscv_vfmv_v_f_f32m2(1.f, vl);
}

SGL_RVV_ALWAYS_INLINE void iak_group_cube(const sgl_tex *s,
    vfloat32m2_t x, vfloat32m2_t y, vfloat32m2_t z, size_t vl, float inv255,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    float xyz[3 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(xyz, x, vl); __riscv_vse32_v_f32m2(xyz + SGL_SIMT_LANES, y, vl);
    __riscv_vse32_v_f32m2(xyz + 2 * SGL_SIMT_LANES, z, vl);
    iak_group_cube_vary(s, xyz, vl, inv255, r, g, b, a);
}

/* Direct independent-sampler fast paths for glsl_fs_kernel_interaction_groups_direct. */
static __attribute__((noinline)) void iak_direct_sample2d_vary(const sgl_tex *s, const float *uv,
    size_t vl, float inv255, int iu, int iv, vfloat32m2_t *r, vfloat32m2_t *g,
    vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (iak_sample_independent(s, iu)) {
        float rgba[4 * SGL_SIMT_LANES];
        iak_independent_rows(s, uv, rgba, vl, inv255);
        iak_load_rgba_rows_m2(rgba, vl, r, g, b, a);
    } else iak_group_sample2d_vary(s, uv, vl, inv255, iu, iv, r, g, b, a);
}

static __attribute__((noinline)) void iak_direct_sample2d(const sgl_tex *s,
    vfloat32m2_t u, vfloat32m2_t v, size_t vl, float inv255, int iu, int iv,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    float uv[2 * SGL_SIMT_LANES];
    __riscv_vse32_v_f32m2(uv, u, vl); __riscv_vse32_v_f32m2(uv + SGL_SIMT_LANES, v, vl);
    iak_direct_sample2d_vary(s, uv, vl, inv255, iu, iv, r, g, b, a);
}

static __attribute__((noinline)) void iak_direct_project_sample(const sgl_tex *s,
    const float *varys, int iu, int iq, size_t vl, float inv255,
    vfloat32m2_t *r, vfloat32m2_t *g, vfloat32m2_t *b, vfloat32m2_t *a)
{
    if (iak_sample_independent(s, -1)) {
        vfloat32m2_t q = __riscv_vle32_v_f32m2(varys + iq * SGL_SIMT_LANES, vl), u, v;
        q = __riscv_vmerge_vvm_f32m2(q, __riscv_vfmv_v_f_f32m2(1.f, vl),
            __riscv_vmfeq_vf_f32m2_b16(q, 0.f, vl), vl);
        iak_group_project(varys, iu, iu + 1, q, vl, &u, &v);
        iak_direct_sample2d(s, u, v, vl, inv255, -1, -1, r, g, b, a);
    } else iak_group_project_sample(s, varys, iu, iq, vl, inv255, r, g, b, a);
}
#define SGL_LIGHTING_GROUPED 1
#define iak_sample2d_or_default iak_group_sample2d
#define iak_sample2d_vary iak_group_sample2d_vary
#define sgl_cube_faces_m2 iak_group_cube
#ifdef SGL_LIGHTING_AB_CLONES
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_early
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#endif
#define SGL_LIGHTING_LATE 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_late
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#ifdef SGL_LIGHTING_AB_CLONES
#define SGL_LIGHTING_HOT 1
#define sgl_light_probe_enabled 0
#define sgl_dbg_iak_light_unity 0
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_hot
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef SGL_LIGHTING_HOT
/* Diagnostics removed alone: retain the late N.H calculation. */
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_clean
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef sgl_dbg_iak_light_unity
#undef sgl_light_probe_enabled
/* N.H moved alone: retain the diagnostic-capable arithmetic. */
#define SGL_LIGHTING_HOT 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_ndh
#include "sg_lighting_kernel.inc"
#undef SGL_LIGHTING_FN
#undef SGL_LIGHTING_HOT
#endif
#undef SGL_LIGHTING_LATE
#undef SGL_LIGHTING_GROUPED
#undef sgl_cube_faces_m2
#undef iak_sample2d_vary
#undef iak_sample2d_or_default

/* Keep the reference kernel's allocation independent of the inline fast path. */
#define SGL_LIGHTING_GROUPED 1
#define SGL_LIGHTING_LATE 1
#define SGL_LIGHTING_FN glsl_fs_kernel_interaction_groups_direct
#define iak_sample2d_or_default iak_direct_sample2d
#define iak_sample2d_vary iak_direct_sample2d_vary
#define iak_group_project_sample iak_direct_project_sample
#define sgl_cube_faces_m2 iak_group_cube
#include "sg_lighting_kernel.inc"
#undef sgl_cube_faces_m2
#undef iak_group_project_sample
#undef iak_sample2d_vary
#undef iak_sample2d_or_default
#undef SGL_LIGHTING_FN
#undef SGL_LIGHTING_LATE
#undef SGL_LIGHTING_GROUPED

int glsl_fs_supports_sample_groups(const glsl_program *p)
{
    if(!p||p->fs_kernel!=glsl_fs_kernel_interaction_gl4es)return 0;
    const int bindings[7]={KB_SamplerCube_0,KB_Sampler2D_1,KB_Sampler2D_2,
        KB_Sampler2D_3,KB_Sampler2D_4,KB_Sampler2D_5,KB_Sampler2D_6};
    for(int i=0;i<7;++i) {
        int unit=iak_sunit(p,bindings[i]);
        if(unit<0||unit>=GLSL_MAX_SAMPLERS)return 0;
    }
    return 1;
}
int glsl_run_fragment_sample_groups(glsl_program *p,const float *varys,int vl,
    const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],const float *ustore,float *out)
{
    if(sgl_fragment_late_vectors==1&&(sgl_fragment_sampler_reuse&1))
        return glsl_fs_kernel_interaction_groups_direct(p,varys,vl,samplers,ustore,out);
#ifdef SGL_LIGHTING_AB_CLONES
    if(sgl_fragment_late_vectors==4)
        return glsl_fs_kernel_interaction_groups_ndh(p,varys,vl,samplers,ustore,out);
    if(sgl_fragment_late_vectors>=2&&!sgl_light_probe_enabled&&!sgl_dbg_iak_light_unity) {
        if(sgl_fragment_late_vectors==3)
            return glsl_fs_kernel_interaction_groups_clean(p,varys,vl,samplers,ustore,out);
        return glsl_fs_kernel_interaction_groups_hot(p,varys,vl,samplers,ustore,out);
    }
    if(sgl_fragment_late_vectors)
        return glsl_fs_kernel_interaction_groups_late(p,varys,vl,samplers,ustore,out);
    return glsl_fs_kernel_interaction_groups_early(p,varys,vl,samplers,ustore,out);
#else
    if((sgl_fragment_sampler_reuse&1)&&!sgl_light_probe_enabled&&!sgl_dbg_iak_light_unity)
        return glsl_fs_kernel_interaction_groups_direct(p,varys,vl,samplers,ustore,out);
    return glsl_fs_kernel_interaction_groups_late(p,varys,vl,samplers,ustore,out);
#endif
}
#undef GIK_V

/* 2D overlay (gl4es blit) + optional gl4es alpha test:
 *   fColor = Color * texture2DProj(sampler0, TexCoord_0);
 *   if (with_atest && floor(fColor.a*255.) <= _gl4es_AlphaRef) discard; */
#define I8K_V(f) __riscv_vle32_v_f32m2(&varys[(f) * SIMT_MAXLANE], VL)
static __attribute__((noinline)) int overlay_core_full(glsl_program *p, const float *varys,
                                                       const sgl_tex *t, const float *ustore,
                                                       float *out, int with_atest)
{
    const size_t VL = SGL_RVV_VLMAX_CONST;
    vfloat32m2_t tr, tg, tb, ta;
    iak_proj_sample_m2(t, varys, 4, VL, &tr, &tg, &tb, &ta);
    if (with_atest && __builtin_expect(sgl_simt_discard_only, 0)) {
        iak_emit_atest(p, ustore, __riscv_vfmul_vv_f32m2(
            __riscv_vle32_v_f32m2(varys + 3 * SIMT_MAXLANE, VL), ta, VL), VL, out);
        return 1;
    }
    vfloat32m2_t cr = __riscv_vfmul_vv_f32m2(I8K_V(0), tr, VL);
    vfloat32m2_t cg = __riscv_vfmul_vv_f32m2(I8K_V(1), tg, VL);
    vfloat32m2_t cb = __riscv_vfmul_vv_f32m2(I8K_V(2), tb, VL);
    vfloat32m2_t ca = __riscv_vfmul_vv_f32m2(I8K_V(3), ta, VL);
    if (!with_atest && sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (with_atest) iak_emit_atest(p, ustore, ca, VL, out);
    return 1;
}

static __attribute__((noinline)) int overlay_core(glsl_program *p, const float *varys, int vl,
                                                  const sgl_tex *t, const float *ustore,
                                                  float *out, int with_atest)
{
    if (__builtin_expect(vl == SGL_SIMT_LANES, 1))
        return overlay_core_full(p, varys, t, ustore, out, with_atest);
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float uv_tmp[2 * SGL_SIMT_LANES], buf[4 * SGL_SIMT_LANES];
    const float *uvp = iak_proj_uv_ptr(varys, 7, 4, 5, uv_tmp, VL);
    iak_fetch_vary_rgba_buf(t, uvp, buf, VL, -1, -1);
    if (with_atest && __builtin_expect(sgl_simt_discard_only, 0)) {
        iak_emit_atest(p, ustore, __riscv_vfmul_vv_f32m2(
            __riscv_vle32_v_f32m2(varys + 3 * SIMT_MAXLANE, VL), __riscv_vle32_v_f32m2(buf + 3 * SGL_SIMT_LANES, VL), VL), VL, out);
        return 1;
    }
    vfloat32m2_t cr = __riscv_vfmul_vv_f32m2(I8K_V(0), __riscv_vle32_v_f32m2(buf, VL), VL);
    vfloat32m2_t cg = __riscv_vfmul_vv_f32m2(I8K_V(1), __riscv_vle32_v_f32m2(buf + SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t cb = __riscv_vfmul_vv_f32m2(I8K_V(2), __riscv_vle32_v_f32m2(buf + 2 * SGL_SIMT_LANES, VL), VL);
    vfloat32m2_t ca = __riscv_vfmul_vv_f32m2(I8K_V(3), __riscv_vle32_v_f32m2(buf + 3 * SGL_SIMT_LANES, VL), VL);
    if (!with_atest && sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (with_atest) iak_emit_atest(p, ustore, ca, VL, out);
    return 1;
}

static int glsl_fs_kernel_overlay(glsl_program *p, const float *varys, int vl,
                                  const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                  const float *ustore, float *out)
{
    return overlay_core(p, varys, vl, samplers[0], ustore, out, 0);
}

static int glsl_fs_kernel_overlay_atest(glsl_program *p, const float *varys, int vl,
                                        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                        const float *ustore, float *out)
{
    int su = iak_sunit(p, KB_TexSampler_0);
    const sgl_tex *t = (su >= 0 && su < GLSL_MAX_SAMPLERS) ? samplers[su] : 0;
    return overlay_core(p, varys, vl, t, ustore, out, 1);
}

/* gl4es 2-stage texture-env combine (fsdump proj=2 nvaryf=12, optional alpha test):
 *   texColor0 = texture2DProj(s0, tc0);   // texColor1 (s1) is sampled-but-unused
 *   fColor.rgb = Color.rgb * texColor0.rgb;
 *   fColor.a   = with_atest ? (Color.a * texColor0.a) : Color.a;
 *   fColor *= _gl4es_TextureEnvColor_1;   // vec4 uniform, componentwise
 *   fColor = clamp(fColor, 0., 1.);
 *   if (with_atest && floor(fColor.a*255.) <= _gl4es_AlphaRef) discard; */
static __attribute__((noinline)) int envcombine_core(glsl_program *p, const float *varys, int vl,
                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                           const float *ustore, float *out, int with_atest)
{
    int su = iak_sunit(p, KB_TexSampler_0);
    const sgl_tex *t = (su >= 0 && su < GLSL_MAX_SAMPLERS) ? samplers[su] : 0;
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    int eoff = iak_uoff(p, KB_TextureEnvColor_1);
    float er = eoff >= 0 ? ustore[eoff]     : 1.f, eg = eoff >= 0 ? ustore[eoff + 1] : 1.f;
    float eb = eoff >= 0 ? ustore[eoff + 2] : 1.f, ea = eoff >= 0 ? ustore[eoff + 3] : 1.f;

    float uv_tmp[2 * SGL_SIMT_LANES], buf[4 * SGL_SIMT_LANES];
    const float *uvp = iak_proj_uv_ptr(varys, 7, 4, 5, uv_tmp, VL);
    iak_fetch_vary_rgba_buf(t, uvp, buf, VL, -1, -1);
    /* Separate muls match the VM's BIN op rounding, then clamp [0,1]. */
    vfloat32m2_t cr = __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(I8K_V(0), __riscv_vle32_v_f32m2(buf, VL), VL), er, VL);
    vfloat32m2_t cg = __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(I8K_V(1), __riscv_vle32_v_f32m2(buf + SGL_SIMT_LANES, VL), VL), eg, VL);
    vfloat32m2_t cb = __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(I8K_V(2), __riscv_vle32_v_f32m2(buf + 2 * SGL_SIMT_LANES, VL), VL), eb, VL);
    vfloat32m2_t ca = with_atest
        ? __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(I8K_V(3), __riscv_vle32_v_f32m2(buf + 3 * SGL_SIMT_LANES, VL), VL), ea, VL)
        : __riscv_vfmul_vf_f32m2(I8K_V(3), ea, VL);
    cr = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cr, 0.f, VL), 1.f, VL);
    cg = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cg, 0.f, VL), 1.f, VL);
    cb = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(cb, 0.f, VL), 1.f, VL);
    ca = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(ca, 0.f, VL), 1.f, VL);
    if (!with_atest && sgl_simt_want_u8_rgb) {
        iak_pack_rgba8_out_m2(out, cr, cg, cb, ca, sgl_simt_want_u8_rgb, VL);
        return 3;
    }
    __riscv_vse32_v_f32m2(&out[0 * SIMT_MAXLANE], cr, VL);
    __riscv_vse32_v_f32m2(&out[1 * SIMT_MAXLANE], cg, VL);
    __riscv_vse32_v_f32m2(&out[2 * SIMT_MAXLANE], cb, VL);
    __riscv_vse32_v_f32m2(&out[3 * SIMT_MAXLANE], ca, VL);
    if (with_atest) iak_emit_atest(p, ustore, ca, VL, out);
    return 1;
}

static int glsl_fs_kernel_envcombine(glsl_program *p, const float *varys, int vl,
                                     const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                     const float *ustore, float *out)
{
    return envcombine_core(p, varys, vl, samplers, ustore, out, 0);
}

static int glsl_fs_kernel_envcombine_atest(glsl_program *p, const float *varys, int vl,
                                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                           const float *ustore, float *out)
{
    return envcombine_core(p, varys, vl, samplers, ustore, out, 1);
}

/* Doom 3 glprogs/environment.vfp (TG_REFLECT_CUBE without bump map):
 *   normal = normalize(TexCoord_0.xyz); toEye = normalize(TexCoord_1.xyz);
 *   R0 = (dot(toEye, normal) * normal) * 2.0 + (-toEye);
 *   dhewm3tmpres = textureCube(SamplerCube_0, R0.xyz) * FrontColor;
 *   rgb = pow(clamp(env21.xyz * dhewm3tmpres.xyz, 0, 1), env21.w); a = dhewm3tmpres.w; */
static int glsl_fs_kernel_environment(glsl_program *p, const float *varys, int vl,
                                      const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                      const float *ustore, float *out)
{
    int uc = iak_sunit(p, KB_SamplerCube_0);
    if (uc < 0) return 0;
    const sgl_tex *sc = (uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
    int e21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float rbuf[3 * SGL_SIMT_LANES], cbuf[4 * SGL_SIMT_LANES];
    {
        vfloat32m2_t nx = I8K_V(4), ny = I8K_V(5), nz = I8K_V(6);
        iak_normalize3_m2(&nx, &ny, &nz, VL);
        vfloat32m2_t ex = I8K_V(8), ey = I8K_V(9), ez = I8K_V(10);
        iak_normalize3_m2(&ex, &ey, &ez, VL);
        vfloat32m2_t rx, ry, rz;
        iak_reflect3_m2(ex, ey, ez, nx, ny, nz, VL, &rx, &ry, &rz);
        __riscv_vse32_v_f32m2(rbuf, rx, VL);
        __riscv_vse32_v_f32m2(rbuf + SGL_SIMT_LANES, ry, VL);
        __riscv_vse32_v_f32m2(rbuf + 2 * SGL_SIMT_LANES, rz, VL);
    }
    iak_cube_rgba_rows_m2(sc, rbuf, cbuf, VL);
    vfloat32m2_t tr = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(cbuf, VL), I8K_V(0), VL);
    vfloat32m2_t tg = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(cbuf + SGL_SIMT_LANES, VL), I8K_V(1), VL);
    vfloat32m2_t tb = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(cbuf + 2 * SGL_SIMT_LANES, VL), I8K_V(2), VL);
    vfloat32m2_t ta = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(cbuf + 3 * SGL_SIMT_LANES, VL), I8K_V(3), VL);
    iak_emit_scale_gamma_pow_m2(out, tr, tg, tb, ta, p, ustore, e21, VL);
    return 1;
}

/* Doom 3 glprogs/bumpyEnvironment.vfp (TG_REFLECT_CUBE with bump map):
 *   localNormal = normalize((texture2D(s1, tc0.xy).agb * 2 - 1));
 *   globalNormal = (dot(localNormal, tc2), dot(localNormal, tc3), dot(localNormal, tc4));
 *   globalEye = normalize(tc1.xyz);
 *   R0 = (dot(globalEye, globalNormal) * globalNormal) * 2.0 + (-globalEye);
 *   rgb = pow(clamp(env21.xyz * textureCube(sc, R0).xyz, 0, 1), env21.w); a = 0; */
static int glsl_fs_kernel_bumpy_environment(glsl_program *p, const float *varys, int vl,
                                            const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                            const float *ustore, float *out)
{
    int uc = iak_sunit(p, KB_SamplerCube_0);
    int u1 = iak_sunit(p, KB_Sampler2D_1);
    if (uc < 0 || u1 < 0) return 0;
    const sgl_tex *sc = (uc < GLSL_MAX_SAMPLERS) ? samplers[uc] : 0;
    const sgl_tex *s1 = (u1 < GLSL_MAX_SAMPLERS) ? samplers[u1] : 0;
    int e21 = iak_uoff(p, KB_Fragment_ProgramEnv_21);
    size_t VL = __riscv_vsetvl_e32m2((size_t)vl);
    float bbuf[3 * SGL_SIMT_LANES], cbuf[3 * SGL_SIMT_LANES];
    iak_fetch_vary_gba_buf(s1, varys + 0 * SIMT_MAXLANE, bbuf, VL, -1, -1);
    {
        vfloat32m2_t lx = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(bbuf + 2 * SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t ly = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(bbuf, VL), 2.f, VL), -1.f, VL);
        vfloat32m2_t lz = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(bbuf + SGL_SIMT_LANES, VL), 2.f, VL), -1.f, VL);
        iak_normalize3_m2(&lx, &ly, &lz, VL);
        vfloat32m2_t gnx = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, I8K_V(8), VL), ly, I8K_V(9), VL), lz, I8K_V(10), VL);
        vfloat32m2_t gny = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, I8K_V(12), VL), ly, I8K_V(13), VL), lz, I8K_V(14), VL);
        vfloat32m2_t gnz = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(lx, I8K_V(16), VL), ly, I8K_V(17), VL), lz, I8K_V(18), VL);
        vfloat32m2_t ex = I8K_V(4), ey = I8K_V(5), ez = I8K_V(6);
        iak_normalize3_m2(&ex, &ey, &ez, VL);
        vfloat32m2_t rx, ry, rz;
        iak_reflect3_m2(ex, ey, ez, gnx, gny, gnz, VL, &rx, &ry, &rz);
        __riscv_vse32_v_f32m2(bbuf, rx, VL);
        __riscv_vse32_v_f32m2(bbuf + SGL_SIMT_LANES, ry, VL);
        __riscv_vse32_v_f32m2(bbuf + 2 * SGL_SIMT_LANES, rz, VL);
    }
    iak_cube_rgb_rows_m2(sc, bbuf, cbuf, VL);
    iak_emit_scale_gamma_pow_m2(out,
        __riscv_vle32_v_f32m2(cbuf, VL),
        __riscv_vle32_v_f32m2(cbuf + SGL_SIMT_LANES, VL),
        __riscv_vle32_v_f32m2(cbuf + 2 * SGL_SIMT_LANES, VL),
        __riscv_vfmv_v_f_f32m2(0.f, VL), p, ustore, e21, VL);
    return 1;
}
#undef I8K_V

/* True when the shader's discard condition matches gl4es GL_GREATER alpha test:
 * `if (floor(fColor.a*255.) <= _gl4es_AlphaRef) discard;` (IR_CMP with op 'L'). */
static int iak_has_atest_le(const glsl_program *p)
{
    if (!p->fs_has_discard || iak_uoff(p, KB_AlphaRef) < 0) return 0;
    const ir_prog *ir = &p->fs_ir;
    int has_le = 0, has_other = 0;
    for (int i = 0; i < ir->ninst; ++i) {
        if (ir->inst[i].op == IR_CMP) {
            if (ir->inst[i].i0 == 'L') has_le = 1;
            else has_other = 1;
        }
    }
    return has_le && !has_other;
}

/* Live varying-float slots read by glsl_fs_kernel_interaction_gl4es, spelled out
 * rather than as a hex constant so it can be diffed against the kernel's
 * GIK_V(n) uses by eye. Keep sorted. */
#define GIK_LIVE_SLOTS \
    L(0) L(1) L(2) L(3) L(4) L(5) L(6) L(8) L(9) L(12) L(13) L(15) \
    L(16) L(17) L(19) L(20) L(21) L(24) L(25) L(28) L(29) L(30)
#define L(n) | (1u << (n))
#define GIK_LIVE_MASK (0u GIK_LIVE_SLOTS)

/* True when the vertex shader strictly matches gl4es's non-lighting FPE VS ABI:
 *   gl_Position = MVP * Vertex; Color = _gl4es_Color;
 *   1..2 texcoords (_gl4es_TexCoord_0 [, _gl4es_TexCoord_1]) from MultiTexCoord
 *   and/or OBJECT_LINEAR ObjectPlane{S,T,R,Q}_{0,1}, with optional TextureMatrix_{0,1}.
 * Whitelisting p->vs.globals rejects lighting, eye-linear, sphere/reflect-map,
 * NPOT TexAdjust, clip planes, fog depth, and any custom vertex shaders. */
static int iak_fpe_vs_safe(const glsl_program *p)
{
    if (!p->vs_ir.ok || !p->vs_ir.simt_ok) return 0;
    if (p->nvary < 2 || p->nvary > 3) return 0;
    if (iak_aloc(p, KB_Vertex) < 0 || iak_aloc(p, KB_Color) < 0 ||
        iak_uoff(p, KB_ModelViewProjectionMatrix) < 0) return 0;
    if (p->vary[0].comp != 4 || p->vary[0].offset != 0 ||
        (strcmp(p->vary[0].name, "Color") && strcmp(p->vary[0].name, "_gl4es_FrontColor")))
        return 0;
    if (p->vary[1].offset != 4 || p->vary[1].comp < 2 || p->vary[1].comp > 4 ||
        strcmp(p->vary[1].name, "_gl4es_TexCoord_0"))
        return 0;
    if (p->nvary == 3 &&
        (p->vary[2].offset != 4 + p->vary[1].comp || p->vary[2].comp < 2 || p->vary[2].comp > 4 ||
         strcmp(p->vary[2].name, "_gl4es_TexCoord_1")))
        return 0;
    for (int i = 0; i < p->vs.nglob; ++i) {
        const glvar *g = &p->vs.globals[i];
        if (g->qual == Q_ATTRIB) {
            if (strcmp(g->name, "_gl4es_Vertex") &&
                strcmp(g->name, "_gl4es_Color") &&
                strcmp(g->name, "_gl4es_MultiTexCoord0") &&
                strcmp(g->name, "_gl4es_MultiTexCoord1"))
                return 0;
        } else if (g->qual == Q_UNIFORM) {
            const char *n = g->name;
            int ok = !strcmp(n, "_gl4es_ModelViewProjectionMatrix") ||
                     !strcmp(n, "_gl4es_TextureMatrix_0") ||
                     !strcmp(n, "_gl4es_TextureMatrix_1");
            if (!ok && !strncmp(n, "_gl4es_ObjectPlane", 18) && n[19] == '_' &&
                (n[18] == 'S' || n[18] == 'T' || n[18] == 'R' || n[18] == 'Q') &&
                (n[20] == '0' || n[20] == '1') && n[21] == '\0')
                ok = 1;
            if (!ok) return 0;
        }
    }
    for (int i = 0; i < p->vs_ir.ninst; ++i) {
        const ir_inst *o = &p->vs_ir.inst[i];
        if (o->op == IR_BIN && o->i0 == '/') return 0;
        if (o->op == IR_BUILTIN && o->i0 != BI_DOT) return 0;
        if (o->op == IR_LOADK && o->k != 0.f && o->k != 1.f) return 0;
    }
    return 1;
}

/* Exact match for Doom 3 glprogs/shadow.vp (stencil shadow volume extrusion).
 * Note: gl4es emits _gl4es_TModelViewProjectionMatrix[0..3] (IR_INDEX), which
 * clears vs_ir.simt_ok, so without this kernel every shadow-volume draw falls
 * back to the scalar tree-walk VS VM. Check vs_ir.ok (not simt_ok). */
static int iak_shadow_vs_match(const glsl_program *p)
{
    if (!p->vs_ir.ok || p->nvaryfloats != 0) return 0;
    if (iak_aloc(p, KB_Vertex) < 0 || iak_uoff(p, KB_Vertex_ProgramEnv_4) < 0 ||
        iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0) return 0;
    if (iak_uoff_name(p, "_gl4es_TModelViewProjectionMatrix", T_MAT4) < 0) return 0;
    for (int i = 0; i < p->vs.nglob; ++i) {
        const glvar *g = &p->vs.globals[i];
        if (g->qual == Q_ATTRIB && strcmp(g->name, "_gl4es_Vertex")) return 0;
        if (g->qual == Q_UNIFORM &&
            strcmp(g->name, "_gl4es_Vertex_ProgramEnv_4") &&
            strcmp(g->name, "_gl4es_TModelViewProjectionMatrix"))
            return 0;
    }
    int ndot = 0;
    for (int i = 0; i < p->vs_ir.ninst; ++i) {
        const ir_inst *o = &p->vs_ir.inst[i];
        if (o->op == IR_BIN && o->i0 == '/') return 0;
        if (o->op == IR_BUILTIN) {
            if (o->i0 != BI_DOT) return 0;
            ndot++;
        }
    }
    return ndot == 4;
}

void glsl_fs_classify(glsl_program *p)
{
    iak_bind_metadata(p);
    p->fs_kernel = 0;
    p->vs_kernel = 0;
    p->vary_live_mask = 0;
    p->dbg_kernel_name = "VM";
    p->fs_alpha_zero_if_color_zero = 0;

    /* Classify the vertex half independently. Previously this happened only
     * inside fragment archetype matches, so a non-SIMT fragment shader could
     * prevent its common gl4es MVP/colour/texcoord vertex shader from binding a
     * VS kernel. Those indexed draws then spent ~98% of vertex time in the
     * scalar hash-cache path. Names + uniform/varying layout form the gl4es ABI;
     * each kernel still validates every required location when invoked. */
    /* Do not classify the 32-float interaction VS from the vertex ABI alone.
     * Doom's ARB2 paths share that broad attribute/env layout with depth and
     * non-interaction programs whose varying semantics differ.  Binding the
     * interaction kernel to one of those programs corrupts the depth pre-pass,
     * so the real interaction draw subsequently produces no surviving
     * fragments.  The exact fragment fingerprint below remains the safe place
     * to bind the interaction VS+FS pair. */
    if (iak_shadow_vs_match(p))
        p->vs_kernel = glsl_vs_kernel_shadow_gl4es;
    else if (iak_fpe_vs_safe(p)) {
        if (p->nvary == 2 && !iak_uses_texgen(p) && iak_aloc(p, KB_MultiTexCoord0) >= 0)
            p->vs_kernel = glsl_vs_kernel_overlay_gl4es;
        else
            p->vs_kernel = glsl_vs_kernel_fpe_texgen_gl4es;
    } else if (p->nvaryfloats <= 4 && iak_aloc(p, KB_Vertex) >= 0 &&
               iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
               /* Depth / solid: no multi-texcoord ABI (those need overlay VS). */
               iak_aloc(p, KB_MultiTexCoord0) < 0 &&
               iak_aloc(p, KB_VertexAttrib_8) < 0)
        p->vs_kernel = glsl_vs_kernel_mvp_gl4es;

    const ir_prog *ir = &p->fs_ir;
    if (!ir->ok || !ir->simt_ok) return;
    int t2 = 0, tp = 0, tc = 0, nm = 0, pw = 0;
    for (int i = 0; i < ir->ninst; ++i) {
        const ir_inst *o = &ir->inst[i];
        if (o->op != IR_BUILTIN) continue;
        switch (o->i0) { case BI_TEXTURE2D: t2++; break; case BI_TEXTURE2DPROJ: tp++; break;
                         case BI_TEXTURECUBE: tc++; break;
                         case BI_NORMALIZE: nm++; break; case BI_POW: pw++; break; default: break; }
    }
    /* interaction archetype: 5 vec4 varyings @0/4/8/12/16, >=4 textures, >=3 normalize, >=1 pow */
    if ((t2 + tp) >= 4 && nm >= 3 && pw >= 1 && p->nvary == 5 && p->nvaryfloats == 20 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 && p->vary[4].offset == 16) {
        p->fs_kernel = glsl_fs_kernel_interaction;
        p->dbg_kernel_name = "interaction";
        return;
    }
    /* gl4es interaction archetype (the REAL Doom 3 lighting shader as gl4es emits
     * it): 8 varyings (FrontColor + TexCoord_0..6 @0..28), 4 tex2D + 2 proj + 1
     * cube + 3 pow â€” cube normalised-light, dual projected falloff, bump (DXT5nm),
     * diffuse, spec LUT, gamma. Uses inversesqrt(dot) so normalize-count is 0. */
    if (t2 == 4 && tp == 2 && tc == 1 && pw == 3 &&
        p->nvary == 8 && p->nvaryfloats == 32 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 && p->vary[7].offset == 28) {
        if (sgl_dbg_disable_iak_kernel) {           /* TEMP DIAGNOSTIC: force VM path */
            p->fs_kernel = 0; p->vs_kernel = 0; p->vary_live_mask = 0;
            p->dbg_kernel_name = "VM(iak-forced)";
            return;
        }
        p->fs_kernel = glsl_fs_kernel_interaction_gl4es;
        /* Exact FS fingerprint plus the kernel's live attribute-ABI checks make
         * this a safe paired specialisation. */
        p->vs_kernel = glsl_vs_kernel_interaction_gl4es;
        p->dbg_kernel_name = "interaction_gl4es";
        /* WARNING: this must list exactly the GIK_V(n) slots
         * glsl_fs_kernel_interaction_gl4es reads. It declares 32 varying floats
         * and reads these 18; the other 14 were being perspective-interpolated
         * every batch and thrown away. If you add a GIK_V() read to that kernel
         * you MUST add its slot here, or it will silently sample a stale lane
         * from the previous batch. sgl_vary_liveness_enabled=0 disables the
         * whole optimisation if you need to bisect a rendering difference. */
        p->vary_live_mask = GIK_LIVE_MASK;
        return;
    }
    /* overlay archetype: exactly one texture2DProj, no other builtins; 2 vec4
     * varyings Color@0 + TexCoord_0@4. (gl4es 2D blit, fsdump: proj=1 nvaryf=8.)
     * The alpha-test variant (same fingerprint + discard) must NOT match here â€” it
     * needs the discard kernel below, and binding the plain overlay would drop the
     * alpha test AND leave the kill-mask row uninitialised. */
    if (tp == 1 && t2 == 0 && nm == 0 && pw == 0 && !p->fs_has_discard &&
        p->nvary == 2 && p->nvaryfloats == 8 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4) {
        p->fs_kernel = glsl_fs_kernel_overlay;
        if (!p->vs_kernel && !iak_uses_texgen(p) &&
            iak_aloc(p, KB_MultiTexCoord0) >= 0 && iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0)
            p->vs_kernel = glsl_vs_kernel_overlay_gl4es;
        p->dbg_kernel_name = "overlay";
        /* gl_FragColor = Color * texture2DProj(...): out.a = Color.a * tex.a, so
         * out.a == 0 wherever Color.a (vary[3]) == 0 -> fully-transparent-layer skip. */
        p->fs_alpha_zero_if_color_zero = 1;
        return;
    }
    /* overlay + gl4es alpha test: same fingerprint as overlay but WITH discard. */
    if (tp == 1 && t2 == 0 && nm == 0 && pw == 0 && p->fs_has_discard &&
        p->nvary == 2 && p->nvaryfloats == 8 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4) {
        p->fs_kernel = glsl_fs_kernel_overlay_atest;
        if (!p->vs_kernel && !iak_uses_texgen(p) &&
            iak_aloc(p, KB_MultiTexCoord0) >= 0 && iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0)
            p->vs_kernel = glsl_vs_kernel_overlay_gl4es;
        p->dbg_kernel_name = "overlay_atest";
        return;
    }
    /* gl4es 2-stage env-combine: 2 texture2DProj (one dead), no other builtins, no
     * discard; 3 vec4 varyings Color@0 + TexCoord_0@4 + TexCoord_1@8 (proj=2 nvaryf=12).
     * REQUIRE _gl4es_TextureEnvColor_1: this kernel implements fColor = Color*tex0.rgb *
     * EnvColor_1 with alpha = Color.a*EnvColor_1.a (it drops tex0.a and never samples
     * tex1). The fog shader shares the same coarse fingerprint but computes
     * fColor = Color*tex0*tex1 (full vec4) with NO EnvColor_1 -- its distance gradient
     * lives in tex0.a, which this kernel would discard, hardcoding fog opacity to 1.0
     * (opaque amber everywhere). Gating on EnvColor_1 keeps fog on the correct VM path. */
    if (tp == 2 && t2 == 0 && tc == 0 && nm == 0 && pw == 0 &&
        (!p->fs_has_discard || iak_has_atest_le(p)) &&
        iak_uoff(p, KB_TextureEnvColor_1) >= 0 &&
        p->nvary == 3 && p->nvaryfloats == 12 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8) {
        p->fs_kernel = p->fs_has_discard ? glsl_fs_kernel_envcombine_atest : glsl_fs_kernel_envcombine;
        if (!p->vs_kernel && !iak_uses_texgen(p) &&
            iak_aloc(p, KB_MultiTexCoord0) >= 0 && iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0)
            p->vs_kernel = glsl_vs_kernel_overlay_gl4es;
        p->dbg_kernel_name = p->fs_has_discard ? "envcombine_atest" : "envcombine";
        return;
    }
    /* Colour * texture2D (non-proj modulate, with optional GL_GREATER alpha test). */
    if (t2 == 1 && tp == 0 && tc == 0 && nm == 0 && pw == 0 &&
        (!p->fs_has_discard || iak_has_atest_le(p)) &&
        p->nvary == 2 && p->nvaryfloats == 8 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4) {
        p->fs_kernel = p->fs_has_discard ? glsl_fs_kernel_modulate2d_atest : glsl_fs_kernel_modulate2d;
        if (!p->vs_kernel && !iak_uses_texgen(p) &&
            iak_aloc(p, KB_MultiTexCoord0) >= 0 && iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0)
            p->vs_kernel = glsl_vs_kernel_overlay_gl4es;
        p->dbg_kernel_name = p->fs_has_discard ? "modulate2d_atest" : "modulate2d";
        if (!p->fs_has_discard) p->fs_alpha_zero_if_color_zero = 1;
        return;
    }
    /* FPE: Color.rgb *= textureCube(s0, tc0); alpha from Color. */
    if (tc == 1 && t2 == 0 && tp == 0 && nm == 0 && pw == 0 && !p->fs_has_discard &&
        p->nvaryfloats >= 7 && p->nvaryfloats <= 8 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0) {
        p->fs_kernel = glsl_fs_kernel_modulate_cube;
        p->dbg_kernel_name = "modulate_cube";
        return;
    }
    /* Doom 3 environment.vfp (TG_REFLECT_CUBE without bump): 1 cube, 3 pow (gamma),
     * FrontColor@0 + TexCoord_0@4 (normal) + TexCoord_1@8 (toEye). */
    if (tc == 1 && t2 == 0 && tp == 0 && nm == 0 && pw == 3 && !p->fs_has_discard &&
        p->nvary == 3 && p->nvaryfloats == 12 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 && !strcmp(p->vary[0].name, "_gl4es_FrontColor") &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 && !strcmp(p->vary[1].name, "_gl4es_TexCoord_0") &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8 && !strcmp(p->vary[2].name, "_gl4es_TexCoord_1") &&
        iak_sunit(p, KB_SamplerCube_0) >= 0 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_21) >= 0) {
        p->fs_kernel = glsl_fs_kernel_environment;
        if (iak_aloc(p, KB_Vertex) >= 0 && iak_aloc(p, KB_Color) >= 0 &&
            iak_aloc_name(p, "_gl4es_Normal") >= 0 &&
            iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
            iak_uoff(p, KB_Vertex_ProgramEnv_5) >= 0)
            p->vs_kernel = glsl_vs_kernel_environment_gl4es;
        p->dbg_kernel_name = "environment";
        p->vary_live_mask = 0x077Fu;
        return;
    }
    /* Doom 3 bumpyEnvironment.vfp (TG_REFLECT_CUBE with bump): 1 tex2D + 1 cube + 3 pow,
     * TexCoord_0..4 @0..16. */
    if (tc == 1 && t2 == 1 && tp == 0 && nm == 0 && pw == 3 && !p->fs_has_discard &&
        p->nvary == 5 && p->nvaryfloats == 20 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 && !strcmp(p->vary[0].name, "_gl4es_TexCoord_0") &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 && !strcmp(p->vary[1].name, "_gl4es_TexCoord_1") &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8 && !strcmp(p->vary[2].name, "_gl4es_TexCoord_2") &&
        p->vary[3].comp == 4 && p->vary[3].offset == 12 && !strcmp(p->vary[3].name, "_gl4es_TexCoord_3") &&
        p->vary[4].comp == 4 && p->vary[4].offset == 16 && !strcmp(p->vary[4].name, "_gl4es_TexCoord_4") &&
        iak_sunit(p, KB_SamplerCube_0) >= 0 && iak_sunit(p, KB_Sampler2D_1) >= 0 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_21) >= 0) {
        p->fs_kernel = glsl_fs_kernel_bumpy_environment;
        if (iak_aloc(p, KB_Vertex) >= 0 && iak_aloc_name(p, "_gl4es_Normal") >= 0 &&
            (iak_aloc(p, KB_VertexAttrib_8) >= 0 || iak_aloc(p, KB_MultiTexCoord0) >= 0) &&
            (iak_aloc(p, KB_VertexAttrib_9) >= 0 || iak_aloc(p, KB_MultiTexCoord1) >= 0) &&
            (iak_aloc(p, KB_VertexAttrib_10) >= 0 || iak_aloc(p, KB_MultiTexCoord2) >= 0) &&
            iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
            iak_uoff(p, KB_Vertex_ProgramEnv_5) >= 0 && iak_uoff(p, KB_Vertex_ProgramEnv_6) >= 0 &&
            iak_uoff(p, KB_Vertex_ProgramEnv_7) >= 0 && iak_uoff(p, KB_Vertex_ProgramEnv_8) >= 0)
            p->vs_kernel = glsl_vs_kernel_bumpy_env_gl4es;
        p->dbg_kernel_name = "bumpy_environment";
        p->vary_live_mask = 0x77773u;
        return;
    }
    /* heatHaze: 2 tex2D, 3 pow (gamma), TexCoord_1@0 + TexCoord_2@4, env0/1/21. */
    if (t2 == 2 && tp == 0 && tc == 0 && nm == 0 && pw == 3 && !p->fs_has_discard &&
        p->nvaryfloats == 8 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_0) >= 0 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_1) >= 0 &&
        iak_sunit(p, KB_Sampler2D_0) >= 0 &&
        iak_sunit(p, KB_Sampler2D_1) >= 0) {
        p->fs_kernel = glsl_fs_kernel_heathaze;
        if (iak_aloc(p, KB_Vertex) >= 0 &&
            (iak_aloc(p, KB_VertexAttrib_8) >= 0 || iak_aloc(p, KB_MultiTexCoord0) >= 0) &&
            iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
            iak_uoff_name(p, "_gl4es_TModelViewMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_TProjectionMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_0", -1) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_1", -1) >= 0)
            p->vs_kernel = glsl_vs_kernel_heathaze_gl4es;
        p->dbg_kernel_name = "heathaze";
        return;
    }
    /* heatHazeWithMask: +mask sample + discard, 3 tex2D, nvaryf=12. */
    if (t2 == 3 && tp == 0 && tc == 0 && nm == 0 && pw == 3 && p->fs_has_discard &&
        p->nvaryfloats == 12 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_0) >= 0 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_1) >= 0 &&
        iak_sunit(p, KB_Sampler2D_0) >= 0 &&
        iak_sunit(p, KB_Sampler2D_1) >= 0 &&
        iak_sunit(p, KB_Sampler2D_2) >= 0) {
        p->fs_kernel = glsl_fs_kernel_heathaze_mask;
        if (iak_aloc(p, KB_Vertex) >= 0 &&
            (iak_aloc(p, KB_VertexAttrib_8) >= 0 || iak_aloc(p, KB_MultiTexCoord0) >= 0) &&
            iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
            iak_uoff_name(p, "_gl4es_TModelViewMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_TProjectionMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_0", -1) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_1", -1) >= 0)
            p->vs_kernel = glsl_vs_kernel_heathaze_gl4es;
        p->dbg_kernel_name = "heathaze_mask";
        return;
    }
    /* heatHazeWithMaskAndVertex: FrontColor@0 + TexCoord_0..2@4..12, 3 tex2D, discard. */
    if (t2 == 3 && tp == 0 && tc == 0 && nm == 0 && pw == 3 && p->fs_has_discard &&
        p->nvary == 4 && p->nvaryfloats == 16 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 && !strcmp(p->vary[0].name, "_gl4es_FrontColor") &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 && !strcmp(p->vary[1].name, "_gl4es_TexCoord_0") &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8 && !strcmp(p->vary[2].name, "_gl4es_TexCoord_1") &&
        p->vary[3].comp == 4 && p->vary[3].offset == 12 && !strcmp(p->vary[3].name, "_gl4es_TexCoord_2") &&
        iak_uoff(p, KB_Fragment_ProgramEnv_0) >= 0 &&
        iak_uoff(p, KB_Fragment_ProgramEnv_1) >= 0 &&
        iak_sunit(p, KB_Sampler2D_0) >= 0 &&
        iak_sunit(p, KB_Sampler2D_1) >= 0 &&
        iak_sunit(p, KB_Sampler2D_2) >= 0) {
        p->fs_kernel = glsl_fs_kernel_heathaze_mask_vtx;
        if (iak_aloc(p, KB_Vertex) >= 0 && iak_aloc(p, KB_Color) >= 0 &&
            (iak_aloc(p, KB_VertexAttrib_8) >= 0 || iak_aloc(p, KB_MultiTexCoord0) >= 0) &&
            iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0 &&
            iak_uoff_name(p, "_gl4es_TModelViewMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_TProjectionMatrix", T_MAT4) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_0", -1) >= 0 &&
            iak_uoff_name(p, "_gl4es_Vertex_ProgramLocal_1", -1) >= 0)
            p->vs_kernel = glsl_vs_kernel_heathaze_gl4es;
        p->dbg_kernel_name = "heathaze_mask_vtx";
        return;
    }
    /* FPE: fColor *= tex2DProj0; fColor *= tex2DProj1 (full multiply both, optional alpha test).
     * Distinct from envcombine (which multiplies EnvColor after one live sample). */
    if (tp == 2 && t2 == 0 && tc == 0 && nm == 0 && pw == 0 &&
        (!p->fs_has_discard || iak_has_atest_le(p)) &&
        p->nvary == 3 && p->nvaryfloats == 12 &&
        p->vary[0].comp == 4 && p->vary[0].offset == 0 &&
        p->vary[1].comp == 4 && p->vary[1].offset == 4 &&
        p->vary[2].comp == 4 && p->vary[2].offset == 8 &&
        iak_uoff(p, KB_TextureEnvColor_1) < 0) {
        p->fs_kernel = p->fs_has_discard ? glsl_fs_kernel_dual_proj_mul_atest : glsl_fs_kernel_dual_proj_mul;
        /* vs_kernel already bound above by iak_fpe_vs_safe() for both plain and
         * OBJECT_PLANE texgen (fog / blendLight). */
        p->dbg_kernel_name = p->fs_has_discard ? "dual_proj_mul_atest" : "dual_proj_mul";
        if (!p->fs_has_discard) p->fs_alpha_zero_if_color_zero = 1;
        return;
    }
    /* Colour-only FS: no textures / normalize / pow / discard. gl_FragColor =
     * Color (or a pure move of the first varying). Safe when IR has no BUILTIN
     * ops and at least one vec4 colour varying. */
    if (t2 == 0 && tp == 0 && tc == 0 && nm == 0 && pw == 0 && !p->fs_has_discard &&
        p->nvaryfloats >= 4 && p->vary[0].comp == 4 && p->vary[0].offset == 0) {
        int only_simple = 1;
        for (int i = 0; i < ir->ninst; ++i) {
            int op = ir->inst[i].op;
            if (op == IR_BUILTIN || op == IR_BIN || op == IR_CMP || op == IR_TERN ||
                op == IR_NEG || op == IR_NOT || op == IR_INDEX || op == IR_CONSTRUCT) {
                only_simple = 0; break;
            }
        }
        if (only_simple) {
            p->fs_kernel = glsl_fs_kernel_color;
            if (!p->vs_kernel && p->nvaryfloats <= 4 && iak_aloc(p, KB_Vertex) >= 0 &&
                iak_uoff(p, KB_ModelViewProjectionMatrix) >= 0)
                p->vs_kernel = glsl_vs_kernel_mvp_gl4es;
            p->dbg_kernel_name = "color";
            return;
        }
    }
}

/* Only these kernels consume analytic varying derivatives. The VM and other
 * kernels pass NULL to the sampler for dependent/projected coordinates. */
unsigned int glsl_fs_derivative_mask(const glsl_program *p)
{
    if (p->fs_kernel == glsl_fs_kernel_interaction_gl4es)
        return (3u << 8) | (3u << 20) | (3u << 24);
    /* The legacy interaction also samples falloff at varying floats 8/9. */
    if (p->fs_kernel == glsl_fs_kernel_interaction) return 3u | (3u << 4) | (3u << 8);
    if (p->fs_kernel == glsl_fs_kernel_modulate2d ||
        p->fs_kernel == glsl_fs_kernel_modulate2d_atest) return 3u << 4;
    return 0;
}

static int sampler_needs_derivatives(const sgl_tex *t)
{
    if (!t || t->is_depth || t->min_filter != 1) return 0;
    /* Supplying analytic derivatives also suppresses the optional endpoint
     * magnification downgrade. Retain them when that switch is active. */
    return sgl_rvv_mag_downgrade_enabled || t->max_aniso > 1.f ||
        (sgl_mip_enabled && t->mip_filter && t->nmip > 1);
}

static int bound_sampler_needs_derivatives(const glsl_program *p,int binding,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS])
{
    int unit=iak_sunit(p,binding);
    if (unit<0 || unit>=GLSL_MAX_SAMPLERS) return 1; /* conservative on invalid metadata */
    return sampler_needs_derivatives(samplers[unit]);
}

unsigned int glsl_fs_sampler_derivative_mask(const glsl_program *p,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS])
{
    if (!samplers) return glsl_fs_derivative_mask(p);
    if (p->fs_kernel == glsl_fs_kernel_interaction_gl4es) {
        unsigned mask=0;
        if(bound_sampler_needs_derivatives(p,KB_Sampler2D_1,samplers))mask|=3u<<8;
        if(bound_sampler_needs_derivatives(p,KB_Sampler2D_4,samplers))mask|=3u<<20;
        if(bound_sampler_needs_derivatives(p,KB_Sampler2D_5,samplers))mask|=3u<<24;
        return mask;
    }
    if (p->fs_kernel == glsl_fs_kernel_interaction) {
        unsigned mask=0;
        if(sampler_needs_derivatives(samplers[0]))mask|=3u;
        if(sampler_needs_derivatives(samplers[1])||sampler_needs_derivatives(samplers[2]))mask|=3u<<4;
        if(sampler_needs_derivatives(samplers[4]))mask|=3u<<8;
        return mask;
    }
    if (p->fs_kernel == glsl_fs_kernel_modulate2d ||
        p->fs_kernel == glsl_fs_kernel_modulate2d_atest) {
        int unit=iak_sunit(p,KB_TexSampler_0);
        if(unit<0 || unit>=GLSL_MAX_SAMPLERS)unit=0; /* same fallback as the kernel */
        return sampler_needs_derivatives(samplers[unit])?3u<<4:0;
    }
    return glsl_fs_derivative_mask(p);
}

unsigned int glsl_fs_draw_derivative_mask(const glsl_program *p,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, int cmask)
{
    unsigned int mask = glsl_fs_sampler_derivative_mask(p, samplers);
    if (!mask) return 0;
    /* Interaction draws with zero specular env1 never sample s5 (spec map). */
    if ((mask & (3u << 24)) && ustore && p->fs_kernel == glsl_fs_kernel_interaction_gl4es) {
        int o1 = iak_uoff(p, KB_Fragment_ProgramEnv_1);
        if (o1 >= 0 && ustore[o1] == 0.f && ustore[o1 + 1] == 0.f && ustore[o1 + 2] == 0.f &&
            (!(cmask & 8) || ustore[o1 + 3] == 0.f))
            mask &= ~(3u << 24);
    }
    return mask;
}

/* Only these layouts have direct analytic coordinates for every sampler that
 * may be grouped by mip choice. Projected/cube/dependent streams stay marked
 * -1 and must independently satisfy the ordinary batch-safety checks. */
int glsl_fs_batch_sampler_layout(const glsl_program *p,int units[7],int varying[7])
{
    if(p->fs_kernel==glsl_fs_kernel_interaction_gl4es) {
        const int binding[7]={KB_SamplerCube_0,KB_Sampler2D_1,KB_Sampler2D_2,
            KB_Sampler2D_3,KB_Sampler2D_4,KB_Sampler2D_5,KB_Sampler2D_6};
        const int uv[7]={-1,8,-1,-1,20,24,-1};
        for(int i=0;i<7;++i){units[i]=iak_sunit(p,binding[i]);varying[i]=uv[i];}
        return 7;
    }
    if(p->fs_kernel==glsl_fs_kernel_modulate2d) {
        units[0]=iak_sunit(p,KB_TexSampler_0);
        if(units[0]<0||units[0]>=GLSL_MAX_SAMPLERS)units[0]=0;
        varying[0]=4;return 1;
    }
    return 0;
}

SGL_RVV_NO_SLP void sg_frag_batch_mip_key(const sg_frag_ctx *ctx,const float *dx,const float *dy,uint32_t key[6])
{
    key[0]=0u; key[1]=0u; key[2]=0u; key[3]=0u; key[4]=0u; key[5]=0u;
    int n=ctx->batch_mip_count;
    if(!sgl_mip_enabled||n<=0)return;
    int trilin=sgl_mip_trilinear_enabled;
    for(int i=0;i<n;++i) {
        const sgl_tex *t=ctx->batch_mip_tex[i];
        int mf=t->mip_filter,nmip=t->nmip;
        if(!mf||nmip<=1)continue;
        int k=ctx->batch_mip_vary[i];
        float fw=(float)t->w,fh=(float)t->h;
        float dudx=dx[k]*fw,dvdx=dx[k+1]*fh;
        float dudy=dy[k]*fw,dvdy=dy[k+1]*fh;
        float sx=dudx*dudx+dvdx*dvdx,sy=dudy*dudy+dvdy*dvdy;
        float s=sx>sy?sx:sy;
        if(s<=1.0f)continue;
        float frac;
        int lod=sgl_rvv_pick_lod(t,__builtin_sqrtf(s),&frac);
        key[2*i]=(uint32_t)lod;
        /* The existing isotropic path ignores frac at level zero. Keep its
         * exact behavior, including missing-level views and the top level. */
        if(lod>0&&mf==2&&trilin&&frac>0.f&&lod+1<nmip) {
            uint32_t fbits;
            __builtin_memcpy(&fbits,&frac,sizeof fbits);
            key[2*i+1]=fbits;
        }
    }
}

#else  /* host / non-RVV: no register-resident kernels, the reference VM runs */
int glsl_fs_supports_sample_groups(const glsl_program *p) { (void)p;return 0; }
int glsl_run_fragment_sample_groups(glsl_program *p,const float *v,int n,
    const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],const float *u,float *out)
{ (void)p;(void)v;(void)n;(void)samplers;(void)u;(void)out;return 0; }
int glsl_fs_batch_sampler_layout(const glsl_program *p,int units[7],int varying[7])
{ (void)p;(void)units;(void)varying;return 0; }
void sg_frag_batch_mip_key(const sg_frag_ctx *ctx,const float *dx,const float *dy,uint32_t key[6])
{ (void)ctx;(void)dx;(void)dy;for(int i=0;i<6;++i)key[i]=0; }
unsigned int glsl_fs_derivative_mask(const glsl_program *p) { (void)p; return 0; }
unsigned int glsl_fs_sampler_derivative_mask(const glsl_program *p,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS]) { (void)p;(void)samplers;return 0; }
unsigned int glsl_fs_draw_derivative_mask(const glsl_program *p,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, int cmask) { (void)p;(void)samplers;(void)ustore;(void)cmask;return 0; }
void glsl_fs_classify(glsl_program *p) { p->fs_kernel = 0; p->vs_kernel = 0; p->dbg_kernel_name = "VM"; p->fs_alpha_zero_if_color_zero = 0; }
#endif
