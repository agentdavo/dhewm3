/*
 * atest_validate.c — bit-exactness proof for the gl4es alpha-test overlay (id=3)
 * and 2-stage env-combine (id=8) kernels (sg_kernels.c) vs the reference SIMT VM.
 *
 * These are the exact FPE_Shader-generated fragment shaders captured from the
 * engine ([fssrc] dump). The harness compiles each, asserts the classifier binds
 * the new kernel, and proves the kernel is BIT-IDENTICAL to the VM over a random
 * fragment batch — including the discard kill mask (row 4) for the alpha-test one.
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
#include "glsl.h"
#if defined(__riscv_v_intrinsic)
#  include <riscv_vector.h>
#endif

/* scalar texture sampler the IR oracle links against (mirrors sg_raster.c). */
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

/* id=8 VS: 3 varyings (Color, TexCoord_0, TexCoord_1 -> nvaryf=12). */
static const char *VS3 =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 aColor;\nattribute vec4 aTC0;\nattribute vec4 aTC1;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\n"
"void main(){ gl_Position = p; Color = aColor; _gl4es_TexCoord_0 = aTC0; _gl4es_TexCoord_1 = aTC1; }\n";
/* id=3 VS: 2 varyings (Color, TexCoord_0 -> nvaryf=8), matching the engine fsdump. */
static const char *VS2 =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 aColor;\nattribute vec4 aTC0;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\n"
"void main(){ gl_Position = p; Color = aColor; _gl4es_TexCoord_0 = aTC0; }\n";

/* id=3: overlay + gl4es alpha test (exact [fssrc] capture). */
static const char *FS_ATEST =
"#version 100\nprecision mediump float;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\n"
"uniform sampler2D _gl4es_TexSampler_0;\nuniform float _gl4es_AlphaRef;\n"
"void main(){ vec4 fColor = Color;\n"
"  vec4 texColor0 = texture2DProj(_gl4es_TexSampler_0, _gl4es_TexCoord_0);\n"
"  fColor *= texColor0;\n"
"  if (floor(fColor.a*255.) <= _gl4es_AlphaRef) discard;\n"
"  gl_FragColor = fColor; }\n";

/* id=8: 2-stage env-combine (exact [fssrc] capture; texColor1 dead). */
static const char *FS_ENV =
"#version 100\nprecision mediump float;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\n"
"uniform vec4 _gl4es_TextureEnvColor_1;\n"
"uniform sampler2D _gl4es_TexSampler_0;\nuniform sampler2D _gl4es_TexSampler_1;\n"
"void main(){ vec4 fColor = Color;\n"
"  vec4 texColor0 = texture2DProj(_gl4es_TexSampler_0, _gl4es_TexCoord_0);\n"
"  vec4 texColor1 = texture2DProj(_gl4es_TexSampler_1, _gl4es_TexCoord_1);\n"
"  vec4 Arg0, Arg1;\n"
"  fColor.rgb *= texColor0.rgb;\n"
"  Arg0 = fColor; Arg1 = _gl4es_TextureEnvColor_1;\n"
"  fColor = Arg0 * Arg1;\n"
"  fColor = clamp(fColor, 0., 1.);\n"
"  gl_FragColor = fColor; }\n";

/* 2-stage env-combine + GL_GREATER alpha test. */
static const char *FS_ENV_ATEST =
"#version 100\nprecision mediump float;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\n"
"uniform vec4 _gl4es_TextureEnvColor_1;\nuniform float _gl4es_AlphaRef;\n"
"uniform sampler2D _gl4es_TexSampler_0;\nuniform sampler2D _gl4es_TexSampler_1;\n"
"void main(){ vec4 fColor = Color;\n"
"  vec4 texColor0 = texture2DProj(_gl4es_TexSampler_0, _gl4es_TexCoord_0);\n"
"  vec4 texColor1 = texture2DProj(_gl4es_TexSampler_1, _gl4es_TexCoord_1);\n"
"  vec4 Arg0, Arg1;\n"
"  fColor *= texColor0;\n"
"  Arg0 = fColor; Arg1 = _gl4es_TextureEnvColor_1;\n"
"  fColor = Arg0 * Arg1;\n"
"  fColor = clamp(fColor, 0., 1.);\n"
"  if (floor(fColor.a*255.) <= _gl4es_AlphaRef) discard;\n"
"  gl_FragColor = fColor; }\n";

/* 2-stage dual_proj_mul + GL_GREATER alpha test. */
static const char *FS_DUAL_ATEST =
"#version 100\nprecision mediump float;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\n"
"uniform float _gl4es_AlphaRef;\n"
"uniform sampler2D _gl4es_TexSampler_0;\nuniform sampler2D _gl4es_TexSampler_1;\n"
"void main(){ vec4 fColor = Color;\n"
"  vec4 texColor0 = texture2DProj(_gl4es_TexSampler_0, _gl4es_TexCoord_0);\n"
"  vec4 texColor1 = texture2DProj(_gl4es_TexSampler_1, _gl4es_TexCoord_1);\n"
"  fColor *= texColor0; fColor *= texColor1;\n"
"  if (floor(fColor.a*255.) <= _gl4es_AlphaRef) discard;\n"
"  gl_FragColor = fColor; }\n";

/* non-proj modulate2d + GL_GREATER alpha test. */
static const char *FS_MOD2D_ATEST =
"#version 100\nprecision mediump float;\n"
"varying vec4 Color;\nvarying vec4 _gl4es_TexCoord_0;\n"
"uniform float _gl4es_AlphaRef;\nuniform sampler2D _gl4es_TexSampler_0;\n"
"void main(){ vec4 fColor = Color * texture2D(_gl4es_TexSampler_0, _gl4es_TexCoord_0.xy);\n"
"  if (floor(fColor.a*255.) <= _gl4es_AlphaRef) discard;\n"
"  gl_FragColor = fColor; }\n";

/* Doom 3 glprogs/environment.vfp (gl4es ARB->GLSL + dhewm3 gamma injection). */
static const char *VS_ENV_CUBE =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 aColor;\nattribute vec4 aTC0;\nattribute vec4 aTC1;\n"
"varying vec4 _gl4es_FrontColor;\nvarying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\n"
"void main(){ gl_Position = p; _gl4es_FrontColor = aColor; _gl4es_TexCoord_0 = aTC0; _gl4es_TexCoord_1 = aTC1; }\n";

static const char *FS_ENV_CUBE =
"#version 100\nprecision highp float;\n"
"varying lowp vec4 _gl4es_FrontColor;\n"
"varying highp vec4 _gl4es_TexCoord_0;\nvarying highp vec4 _gl4es_TexCoord_1;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_21;\n"
"uniform samplerCube _gl4es_SamplerCube_0;\n"
"void main(){\n"
"  vec4 dhewm3tmpres; vec4 toEye; vec4 normal; vec4 R0;\n"
"  vec4 scaleTwo = vec4(2.0, 2.0, 2.0, 2.0);\n"
"  R0 = vec4(dot(_gl4es_TexCoord_0.xyz, _gl4es_TexCoord_0.xyz));\n"
"  R0 = vec4(inversesqrt(R0.x));\n"
"  normal = _gl4es_TexCoord_0 * R0;\n"
"  R0 = vec4(dot(_gl4es_TexCoord_1.xyz, _gl4es_TexCoord_1.xyz));\n"
"  R0 = vec4(inversesqrt(R0.x));\n"
"  toEye = _gl4es_TexCoord_1 * R0;\n"
"  R0 = vec4(dot(toEye.xyz, normal.xyz));\n"
"  R0 = R0 * normal;\n"
"  R0 = (R0 * scaleTwo + -toEye);\n"
"  R0 = textureCube(_gl4es_SamplerCube_0, R0.xyz);\n"
"  dhewm3tmpres = R0 * _gl4es_FrontColor;\n"
"  dhewm3tmpres.xyz = clamp(_gl4es_Fragment_ProgramEnv_21.xyz * dhewm3tmpres.xyz, 0.0, 1.0);\n"
"  gl_FragColor.x = pow(dhewm3tmpres.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.y = pow(dhewm3tmpres.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.z = pow(dhewm3tmpres.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.w = dhewm3tmpres.w; }\n";

/* Doom 3 glprogs/bumpyEnvironment.vfp (gl4es ARB->GLSL + dhewm3 gamma injection). */
static const char *VS_BUMPY_ENV =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 a0;\nattribute vec4 a1;\nattribute vec4 a2;\nattribute vec4 a3;\nattribute vec4 a4;\n"
"varying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\nvarying vec4 _gl4es_TexCoord_2;\n"
"varying vec4 _gl4es_TexCoord_3;\nvarying vec4 _gl4es_TexCoord_4;\n"
"void main(){ gl_Position = p; _gl4es_TexCoord_0 = a0; _gl4es_TexCoord_1 = a1; _gl4es_TexCoord_2 = a2; _gl4es_TexCoord_3 = a3; _gl4es_TexCoord_4 = a4; }\n";

static const char *FS_BUMPY_ENV =
"#version 100\nprecision highp float;\n"
"varying highp vec4 _gl4es_TexCoord_0;\nvarying highp vec4 _gl4es_TexCoord_1;\n"
"varying highp vec4 _gl4es_TexCoord_2;\nvarying highp vec4 _gl4es_TexCoord_3;\n"
"varying highp vec4 _gl4es_TexCoord_4;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_21;\n"
"uniform sampler2D _gl4es_Sampler2D_1;\nuniform samplerCube _gl4es_SamplerCube_0;\n"
"void main(){\n"
"  vec4 dhewm3tmpres; vec4 globalEye; vec4 localNormal; vec4 globalNormal; vec4 R0; vec4 R1;\n"
"  vec4 subOne = vec4(-1.0, -1.0, -1.0, -1.0);\n"
"  vec4 scaleTwo = vec4(2.0, 2.0, 2.0, 2.0);\n"
"  localNormal = texture2D(_gl4es_Sampler2D_1, _gl4es_TexCoord_0.xy);\n"
"  localNormal.x = localNormal.w;\n"
"  localNormal = (localNormal * scaleTwo + subOne);\n"
"  R1 = vec4(dot(localNormal.xyz, localNormal.xyz));\n"
"  R1 = vec4(inversesqrt(R1.x));\n"
"  localNormal.xyz = localNormal.xyz * R1.xyz;\n"
"  globalNormal.x = dot(localNormal.xyz, _gl4es_TexCoord_2.xyz);\n"
"  globalNormal.y = dot(localNormal.xyz, _gl4es_TexCoord_3.xyz);\n"
"  globalNormal.z = dot(localNormal.xyz, _gl4es_TexCoord_4.xyz);\n"
"  R0 = vec4(dot(_gl4es_TexCoord_1.xyz, _gl4es_TexCoord_1.xyz));\n"
"  R0 = vec4(inversesqrt(R0.x));\n"
"  globalEye = _gl4es_TexCoord_1 * R0;\n"
"  R0 = vec4(dot(globalEye.xyz, globalNormal.xyz));\n"
"  R0 = R0 * globalNormal;\n"
"  R0 = (R0 * scaleTwo + -globalEye);\n"
"  R0 = textureCube(_gl4es_SamplerCube_0, R0.xyz);\n"
"  dhewm3tmpres.xyz = R0.xyz;\n"
"  dhewm3tmpres.xyz = clamp(_gl4es_Fragment_ProgramEnv_21.xyz * dhewm3tmpres.xyz, 0.0, 1.0);\n"
"  gl_FragColor.x = pow(dhewm3tmpres.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.y = pow(dhewm3tmpres.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.z = pow(dhewm3tmpres.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.w = dhewm3tmpres.w; }\n";

/* Doom 3 glprogs/heatHaze.vfp (gl4es ARB->GLSL + gamma). */
static const char *VS_HH =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 a1;\nattribute vec4 a2;\n"
"varying vec4 _gl4es_TexCoord_1;\nvarying vec4 _gl4es_TexCoord_2;\n"
"void main(){ gl_Position = p; _gl4es_TexCoord_1 = a1; _gl4es_TexCoord_2 = a2; }\n";

static const char *FS_HH =
"#version 100\nprecision highp float;\n"
"varying highp vec4 _gl4es_TexCoord_1;\nvarying highp vec4 _gl4es_TexCoord_2;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_0;\nuniform vec4 _gl4es_Fragment_ProgramEnv_1;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_21;\n"
"uniform sampler2D _gl4es_Sampler2D_0;\nuniform sampler2D _gl4es_Sampler2D_1;\n"
"void main(){\n"
"  vec4 dhewm3tmpres; vec4 localNormal; vec4 R0;\n"
"  vec4 subOne = vec4(-1.0, -1.0, -1.0, -1.0);\n"
"  vec4 scaleTwo = vec4(2.0, 2.0, 2.0, 2.0);\n"
"  localNormal = texture2D(_gl4es_Sampler2D_1, _gl4es_TexCoord_1.xy);\n"
"  localNormal.x = localNormal.w;\n"
"  localNormal = (localNormal * scaleTwo + subOne);\n"
"  R0 = gl_FragCoord * _gl4es_Fragment_ProgramEnv_1;\n"
"  R0 = clamp(localNormal * _gl4es_TexCoord_2 + R0, 0.0, 1.0);\n"
"  R0 = R0 * _gl4es_Fragment_ProgramEnv_0;\n"
"  dhewm3tmpres.xyz = texture2D(_gl4es_Sampler2D_0, R0.xy).xyz;\n"
"  dhewm3tmpres.xyz = clamp(_gl4es_Fragment_ProgramEnv_21.xyz * dhewm3tmpres.xyz, 0.0, 1.0);\n"
"  gl_FragColor.x = pow(dhewm3tmpres.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.y = pow(dhewm3tmpres.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.z = pow(dhewm3tmpres.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.w = dhewm3tmpres.w; }\n";

/* Doom 3 glprogs/heatHazeWithMask.vfp (gl4es ARB->GLSL + gamma). */
static const char *VS_HH_M =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 a0;\nattribute vec4 a1;\nattribute vec4 a2;\n"
"varying vec4 _gl4es_TexCoord_0;\nvarying vec4 _gl4es_TexCoord_1;\nvarying vec4 _gl4es_TexCoord_2;\n"
"void main(){ gl_Position = p; _gl4es_TexCoord_0 = a0; _gl4es_TexCoord_1 = a1; _gl4es_TexCoord_2 = a2; }\n";

static const char *FS_HH_M =
"#version 100\nprecision highp float;\n"
"varying highp vec4 _gl4es_TexCoord_0;\nvarying highp vec4 _gl4es_TexCoord_1;\nvarying highp vec4 _gl4es_TexCoord_2;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_0;\nuniform vec4 _gl4es_Fragment_ProgramEnv_1;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_21;\n"
"uniform sampler2D _gl4es_Sampler2D_0;\nuniform sampler2D _gl4es_Sampler2D_1;\nuniform sampler2D _gl4es_Sampler2D_2;\n"
"void main(){\n"
"  vec4 dhewm3tmpres; vec4 localNormal; vec4 mask; vec4 R0;\n"
"  vec4 subOne = vec4(-1.0, -1.0, -1.0, -1.0);\n"
"  vec4 scaleTwo = vec4(2.0, 2.0, 2.0, 2.0);\n"
"  mask = texture2D(_gl4es_Sampler2D_2, _gl4es_TexCoord_0.xy);\n"
"  mask.xy = mask.xy - 0.01;\n"
"  if ((mask.x < 0.) || (mask.y < 0.) || (mask.z < 0.) || (mask.w < 0.)) discard;\n"
"  localNormal = texture2D(_gl4es_Sampler2D_1, _gl4es_TexCoord_1.xy);\n"
"  localNormal.x = localNormal.w;\n"
"  localNormal = (localNormal * scaleTwo + subOne);\n"
"  localNormal = localNormal * mask;\n"
"  R0 = gl_FragCoord * _gl4es_Fragment_ProgramEnv_1;\n"
"  R0 = clamp(localNormal * _gl4es_TexCoord_2 + R0, 0.0, 1.0);\n"
"  R0 = R0 * _gl4es_Fragment_ProgramEnv_0;\n"
"  dhewm3tmpres.xyz = texture2D(_gl4es_Sampler2D_0, R0.xy).xyz;\n"
"  dhewm3tmpres.xyz = clamp(_gl4es_Fragment_ProgramEnv_21.xyz * dhewm3tmpres.xyz, 0.0, 1.0);\n"
"  gl_FragColor.x = pow(dhewm3tmpres.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.y = pow(dhewm3tmpres.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.z = pow(dhewm3tmpres.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.w = dhewm3tmpres.w; }\n";

/* Doom 3 glprogs/heatHazeWithMaskAndVertex.vfp (gl4es ARB->GLSL + gamma). */
static const char *VS_HH_MV =
"#version 100\n"
"attribute vec4 p;\nattribute vec4 aC;\nattribute vec4 a0;\nattribute vec4 a1;\nattribute vec4 a2;\n"
"varying vec4 _gl4es_FrontColor;\nvarying vec4 _gl4es_TexCoord_0;\n"
"varying vec4 _gl4es_TexCoord_1;\nvarying vec4 _gl4es_TexCoord_2;\n"
"void main(){ gl_Position = p; _gl4es_FrontColor = aC; _gl4es_TexCoord_0 = a0; _gl4es_TexCoord_1 = a1; _gl4es_TexCoord_2 = a2; }\n";

static const char *FS_HH_MV =
"#version 100\nprecision highp float;\n"
"varying lowp vec4 _gl4es_FrontColor;\n"
"varying highp vec4 _gl4es_TexCoord_0;\nvarying highp vec4 _gl4es_TexCoord_1;\nvarying highp vec4 _gl4es_TexCoord_2;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_0;\nuniform vec4 _gl4es_Fragment_ProgramEnv_1;\n"
"uniform vec4 _gl4es_Fragment_ProgramEnv_21;\n"
"uniform sampler2D _gl4es_Sampler2D_0;\nuniform sampler2D _gl4es_Sampler2D_1;\nuniform sampler2D _gl4es_Sampler2D_2;\n"
"void main(){\n"
"  vec4 dhewm3tmpres; vec4 localNormal; vec4 mask; vec4 R0;\n"
"  vec4 subOne = vec4(-1.0, -1.0, -1.0, -1.0);\n"
"  vec4 scaleTwo = vec4(2.0, 2.0, 2.0, 2.0);\n"
"  mask = texture2D(_gl4es_Sampler2D_2, _gl4es_TexCoord_0.xy);\n"
"  mask.xy = mask.xy * _gl4es_FrontColor.xy;\n"
"  mask.xy = mask.xy - 0.01;\n"
"  if ((mask.x < 0.) || (mask.y < 0.) || (mask.z < 0.) || (mask.w < 0.)) discard;\n"
"  localNormal = texture2D(_gl4es_Sampler2D_1, _gl4es_TexCoord_1.xy);\n"
"  localNormal.x = localNormal.w;\n"
"  localNormal = (localNormal * scaleTwo + subOne);\n"
"  localNormal = localNormal * mask;\n"
"  R0 = gl_FragCoord * _gl4es_Fragment_ProgramEnv_1;\n"
"  R0 = clamp(localNormal * _gl4es_TexCoord_2 + R0, 0.0, 1.0);\n"
"  R0 = R0 * _gl4es_Fragment_ProgramEnv_0;\n"
"  dhewm3tmpres.xyz = texture2D(_gl4es_Sampler2D_0, R0.xy).xyz;\n"
"  dhewm3tmpres.xyz = clamp(_gl4es_Fragment_ProgramEnv_21.xyz * dhewm3tmpres.xyz, 0.0, 1.0);\n"
"  gl_FragColor.x = pow(dhewm3tmpres.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.y = pow(dhewm3tmpres.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.z = pow(dhewm3tmpres.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
"  gl_FragColor.w = dhewm3tmpres.w; }\n";

#define TEXSZ 64
static unsigned g_texels[TEXSZ * TEXSZ];
static unsigned g_texels_a[TEXSZ * TEXSZ];
static sgl_tex  g_tex, g_tex_a;
static unsigned g_cface_px[6][TEXSZ * TEXSZ];
static sgl_tex  g_cface[6], g_cube;
static unsigned seed = 0x13579bdfu;
static float rnd(void){ seed^=seed<<13; seed^=seed>>17; seed^=seed<<5; return (float)((int)(seed>>9))/(float)(1<<22) - 1.0f; }

static float maxdiff_rows(const float *a, const float *b, int vl, int rows)
{
    float m = 0;
    for (int k = 0; k < rows; ++k) for (int L = 0; L < vl; ++L) {
        float d = a[k * GLSL_SIMT_MAXLANE + L] - b[k * GLSL_SIMT_MAXLANE + L];
        if (d < 0) d = -d;
        if (d > m) m = d;
    }
    return m;
}

static float varys[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
static float vm[8 * GLSL_SIMT_MAXLANE], ko[8 * GLSL_SIMT_MAXLANE];

static int run_one(const char *name, const char *vs, const char *fs, const char *want_kernel,
                   int rows, int set_alpharef, int set_env, int use_cube, int use_hh)
{
    glsl_program *p = glsl_program_create();
    char err[160]; err[0] = 0;
    if (!glsl_attach_source(p, 0, vs, err, sizeof err)) { printf("%s VS: %s\n", name, err); return 1; }
    if (!glsl_attach_source(p, 1, fs, err, sizeof err)) { printf("%s FS: %s\n", name, err); return 1; }
    if (!glsl_link(p, err, sizeof err)) { printf("%s link: %s\n", name, err); return 1; }
    { int l = glsl_uniform_location(p, "_gl4es_TexSampler_0"); if (l >= 0) glsl_uniform_sampler(p, l, 0); }
    { int l = glsl_uniform_location(p, "_gl4es_TexSampler_1"); if (l >= 0) glsl_uniform_sampler(p, l, 1); }
    if (set_alpharef) { int l = glsl_uniform_location(p, "_gl4es_AlphaRef"); float a = 96.f; if (l >= 0) glsl_uniform(p, l, &a, 1); }
    if (set_env) { int l = glsl_uniform_location(p, "_gl4es_TextureEnvColor_1"); float e[4] = {0.75f, 0.5f, 0.25f, 0.9f}; if (l >= 0) glsl_uniform(p, l, e, 4); }
    if (use_hh) {
        int l0 = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_0");
        int l1 = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_1");
        float e0[4] = {0.8f, 0.75f, 1.f, 1.f};
        float e1[4] = {1.f / 640.f, 1.f / 480.f, 0.f, 1.f};
        if (l0 >= 0) glsl_uniform(p, l0, e0, 4);
        if (l1 >= 0) glsl_uniform(p, l1, e1, 4);
    }
    { int l21 = glsl_uniform_location(p, "_gl4es_Fragment_ProgramEnv_21");
      float g[4] = {1.0f, 1.0f, 1.0f, 0.9f};
      if (l21 >= 0) glsl_uniform(p, l21, g, 4); }

    int simt = glsl_fs_simt_ok(p);
    const char *kn = p->dbg_kernel_name ? p->dbg_kernel_name : "?";
    int bound = p->fs_kernel && !strcmp(kn, want_kernel);
    printf("[%s] simt=%d nvaryf=%d kernel=%s (want %s) %s\n", name, simt,
           glsl_num_varying_floats(p), kn, want_kernel, bound ? "OK" : "*** FAIL ***");
    if (!simt || !bound) { return 1; }

    const sgl_tex *samplers[GLSL_MAX_SAMPLERS];
    for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) samplers[i] = 0;
    if (use_cube) {
        samplers[0] = &g_cube;
        samplers[1] = &g_tex_a;
    } else if (use_hh) {
        samplers[0] = &g_tex;
        samplers[1] = &g_tex_a;
        samplers[2] = &g_tex_a;
    } else {
        samplers[0] = set_alpharef ? &g_tex_a : &g_tex;
        samplers[1] = &g_tex_a;
    }
    int vl = (int)__riscv_vsetvl_e32m2((size_t)GLSL_SIMT_MAXLANE);
    int nv = glsl_num_varying_floats(p);
    for (int L = 0; L < vl; ++L) {
        sgl_simt_frag_x[L] = 100.5f + (float)L;
        sgl_simt_frag_y[L] = 200.5f;
    }
    for (int f = 0; f < nv; ++f)
        for (int L = 0; L < vl; ++L)
            varys[f * GLSL_SIMT_MAXLANE + L] = rnd();
    if (!use_cube && !use_hh) {
        for (int L = 0; L < vl; ++L) {
            for (int c = 0; c < 4; ++c) varys[c * GLSL_SIMT_MAXLANE + L] = rnd() * 0.5f + 0.5f;
            varys[4 * GLSL_SIMT_MAXLANE + L] = (rnd() * 0.5f + 0.5f) * 2.f;
            varys[5 * GLSL_SIMT_MAXLANE + L] = (rnd() * 0.5f + 0.5f) * 2.f;
            varys[6 * GLSL_SIMT_MAXLANE + L] = 0.f;
            varys[7 * GLSL_SIMT_MAXLANE + L] = rnd() * 0.4f + 0.6f;
            if (nv >= 12) {
                varys[8 * GLSL_SIMT_MAXLANE + L]  = rnd();
                varys[9 * GLSL_SIMT_MAXLANE + L]  = rnd();
                varys[10 * GLSL_SIMT_MAXLANE + L] = 0.f;
                varys[11 * GLSL_SIMT_MAXLANE + L] = 1.f;
            }
        }
    } else if (use_hh == 2) {
        /* Mix passing and failing mask lanes so both keep and discard paths execute. */
        for (int L = 0; L < vl; ++L) {
            varys[0 * GLSL_SIMT_MAXLANE + L] = (L & 1) ? 0.5f : 0.005f;
            varys[1 * GLSL_SIMT_MAXLANE + L] = (L & 2) ? 0.5f : 0.005f;
        }
    } else if (use_hh == 1 && nv == 12) {
        /* Mix passing (r>0, g>0, b==0!) and failing (r==0) mask texels for heatHazeWithMask. */
        for (int L = 0; L < vl; ++L) {
            varys[0 * GLSL_SIMT_MAXLANE + L] = (L & 1) ? (10.5f / (float)TEXSZ) : (0.5f / (float)TEXSZ);
            varys[1 * GLSL_SIMT_MAXLANE + L] = (L & 2) ? (10.5f / (float)TEXSZ) : (0.5f / (float)TEXSZ);
        }
    }

    glsl_fs_kernel_fn kfn = p->fs_kernel;
    float maxd = 0.f;
    for (int filt = 0; filt < 2; ++filt) {
        g_tex.min_filter = filt; g_tex_a.min_filter = filt;
        for (int f = 0; f < 6; ++f) g_cface[f].min_filter = filt;
        p->fs_kernel = 0;   glsl_run_fragment_simt(p, varys, nv, vl, samplers, vm);
        p->fs_kernel = kfn; glsl_run_fragment_simt(p, varys, nv, vl, samplers, ko);
        float d = maxdiff_rows(vm, ko, vl, rows);
        if (d > maxd) maxd = d;
        if (!strcmp(want_kernel, "overlay_atest") || !strcmp(want_kernel, "modulate2d_atest")) {
            for (int active = 1; active <= vl; ++active) {
                for (int row = 0; row < 5; ++row)
                    for (int lane = 0; lane < active; ++lane)
                        ko[row * GLSL_SIMT_MAXLANE + lane] = -77.0f;
                sgl_simt_discard_only = 0;
                glsl_run_fragment_simt(p, varys, nv, active, samplers, vm);
                sgl_simt_discard_only = 1;
                glsl_run_fragment_simt(p, varys, nv, active, samplers, ko);
                sgl_simt_discard_only = 0;
                if (memcmp(vm + 4 * GLSL_SIMT_MAXLANE, ko + 4 * GLSL_SIMT_MAXLANE,
                           (size_t)active * sizeof(float))) {
                    printf("[%s] discard-only mask mismatch at vl=%d filter=%d\n", name, active, filt);
                    return 1;
                }
                for (int row = 0; row < 4; ++row)
                    for (int lane = 0; lane < active; ++lane)
                        if (ko[row * GLSL_SIMT_MAXLANE + lane] != -77.0f) {
                            printf("[%s] discard-only color write at vl=%d filter=%d\n", name, active, filt);
                            return 1;
                        }
            }
        }
    }
    int ok = (maxd == 0.f);
    printf("[%s] maxdiff kernel-vs-VM over %d rows (nearest+bilinear) = %u e-6  %s\n",
           name, rows, (unsigned)(maxd * 1e6f), ok ? "PASS (bit-exact)" : "*** MISMATCH ***");
    return ok ? 0 : 1;
}

int kmain(void)
{
    printf("\n==== alpha-test / env-combine / Step 10 kernel validation (rva23s64) ====\n");
    for (int y = 0; y < TEXSZ; ++y) for (int x = 0; x < TEXSZ; ++x) {
        unsigned a = (unsigned)(((x * 7 + y * 5) & 0xFF));
        g_texels[y * TEXSZ + x]   = 0xff000000u | (((x * 4) & 0xFF) << 16) | (((y * 4) & 0xFF) << 8) | ((x ^ y) & 0xFF);
        g_texels_a[y * TEXSZ + x] = (a << 24)   | (((x * 4) & 0xFF) << 16) | (((y * 4) & 0xFF) << 8) | ((x ^ y) & 0xFF);
    }
    g_tex.texels = g_texels;     g_tex.w = TEXSZ;   g_tex.h = TEXSZ;   g_tex.min_filter = 0; g_tex.wrap = 1; g_tex.is_cube = 0;
    g_tex_a.texels = g_texels_a; g_tex_a.w = TEXSZ; g_tex_a.h = TEXSZ; g_tex_a.min_filter = 0; g_tex_a.wrap = 1; g_tex_a.is_cube = 0;
    for (int f = 0; f < 6; ++f) {
        for (int y = 0; y < TEXSZ; ++y) for (int x = 0; x < TEXSZ; ++x)
            g_cface_px[f][y * TEXSZ + x] = 0xff000000u | (((x * 3 + f * 31) & 0xFF) << 16) | (((y * 5 + f * 17) & 0xFF) << 8) | ((x + y + f) & 0xFF);
        g_cface[f].texels = g_cface_px[f]; g_cface[f].w = TEXSZ; g_cface[f].h = TEXSZ;
        g_cface[f].min_filter = 0; g_cface[f].wrap = 0; g_cface[f].is_cube = 0;
        g_cube.cube_faces[f] = &g_cface[f];
    }
    g_cube.w = TEXSZ; g_cube.h = TEXSZ; g_cube.texels = 0; g_cube.is_cube = 1;

    int fail = 0;
    fail |= run_one("atest",            VS2,          FS_ATEST,       "overlay_atest",       5, 1, 0, 0, 0);
    fail |= run_one("envcombine",       VS3,          FS_ENV,         "envcombine",          4, 0, 1, 0, 0);
    fail |= run_one("envcombine_atest", VS3,          FS_ENV_ATEST,   "envcombine_atest",    5, 1, 1, 0, 0);
    fail |= run_one("dual_proj_atest",  VS3,          FS_DUAL_ATEST,  "dual_proj_mul_atest", 5, 1, 0, 0, 0);
    fail |= run_one("modulate2d_atest", VS2,          FS_MOD2D_ATEST, "modulate2d_atest",    5, 1, 0, 0, 0);
    fail |= run_one("environment",      VS_ENV_CUBE,  FS_ENV_CUBE,    "environment",         4, 0, 0, 1, 0);
    fail |= run_one("bumpy_env",        VS_BUMPY_ENV, FS_BUMPY_ENV,   "bumpy_environment",   4, 0, 0, 1, 0);
    fail |= run_one("heathaze",         VS_HH,        FS_HH,          "heathaze",            4, 0, 0, 0, 1);
    fail |= run_one("heathaze_mask",    VS_HH_M,      FS_HH_M,        "heathaze_mask",       5, 0, 0, 0, 1);
    fail |= run_one("heathaze_mask_vtx",VS_HH_MV,     FS_HH_MV,       "heathaze_mask_vtx",   5, 0, 0, 0, 2);

    printf("[atest] %s\n", fail ? "*** FAIL ***" : "ALL PASS");
    sbi_shutdown();
    return fail;
}
