/*
 * sgl_direct_provider.c — gl4es-free direct OpenGL 1.x / ARB2 provider for SoftGLES2.
 *
 * Implements dos_gl_get_proc_address / dos_gl_bind_framebuffer / dos_gl_flush
 * directly on top of SoftGLES2 (sgl_direct.h + sgl_direct_shaders.h + sgl_native_mvp.h)
 * covering all 97 qgl* entry points used by Doom 3 (and any GL 1.x/ARB2 engine)
 * without libGL-riscv.a (gl4es) or riscv/gl4es-bridge/.
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#  include <stdio.h>
#endif

#include <math.h>
#include "sgl.h"
#include "sgl_gl.h"
#include "sgl_direct.h"
#include "sgl_direct_shaders.h"

/* ---- Direct GLES2 state & matrix stack ---- */

#define DP_MAX_DEPTH 16
#define DP_MAX_IMM_VERTS 1024
#define DP_MAX_IMM_INDICES 3072
#define DP_GL_MODELVIEW  0x1700
#define DP_GL_PROJECTION 0x1701
#define DP_GL_TEXTURE    0x1702
#define DP_GL_QUADS      0x0007
#define DP_GL_ALPHA_TEST 0x0BC0
#define DP_GL_VERTEX_ARRAY        0x8074
#define DP_GL_NORMAL_ARRAY        0x8075
#define DP_GL_COLOR_ARRAY         0x8076
#define DP_GL_TEXTURE_COORD_ARRAY 0x8078
#define DP_GL_TEXTURE_GEN_S       0x0C60
#define DP_GL_TEXTURE_GEN_T       0x0C61
#define DP_GL_TEXTURE_GEN_Q       0x0C63
#define DP_GL_VERTEX_PROGRAM_ARB   0x8620
#define DP_GL_FRAGMENT_PROGRAM_ARB 0x8804

typedef struct {
    const void *ptr;
    GLsizei stride;
    GLenum type;
    GLint size;
    int enabled;
} dp_client_array;

typedef struct {
    float x, y, z;
    float s, t;
    float r, g, b, a;
} dp_imm_vert;

static struct {
    float mv[DP_MAX_DEPTH][16];
    float proj[DP_MAX_DEPTH][16];
    float tex[DP_MAX_DEPTH][16];
    int mv_top, proj_top, tex_top;
    int mat_mode; /* 0=MV, 1=PROJ, 2=TEX */

    int alpha_test;
    float alpha_ref;
    GLuint bound_tex[8];
    int active_unit;
    int client_unit;

    /* Client arrays & FPE/ARB2 state */
    dp_client_array arr_pos;
    dp_client_array arr_norm;
    dp_client_array arr_col;
    dp_client_array arr_tex[8];
    int texgen_s, texgen_t, texgen_q;
    float plane_s[4], plane_t[4], plane_q[4];
    GLuint bound_vp, bound_fp;
    GLuint next_arb_prog;
    float vp_env[32][4];
    float fp_env[32][4];
    float vp_local[32][4];
    float fp_local[32][4];

    /* Immediate-mode batcher */
    dp_imm_vert imm_verts[DP_MAX_IMM_VERTS];
    int imm_indices[DP_MAX_IMM_INDICES];
    int imm_nverts;
    GLenum imm_mode;
    float cur_s, cur_t;
    float cur_r, cur_g, cur_b, cur_a;

    /* Compiled static GLSL programs */
    GLuint prog_mod2d;
    GLuint prog_atest;
    GLuint prog_fog;
    GLuint prog_cube;
    GLuint white_tex;
    int progs_ready;
} dp;

static void dp_mat_identity(float m[16])
{
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static float *dp_cur_mat(void)
{
    if (dp.mat_mode == 1) return dp.proj[dp.proj_top];
    if (dp.mat_mode == 2) return dp.tex[dp.tex_top];
    return dp.mv[dp.mv_top];
}

static GLuint dp_link_program(const char *vs_src, const char *fs_src)
{
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &vs_src, NULL);
    glCompileShader(vs);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &fs_src, NULL);
    glCompileShader(fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "a_pos");
    glBindAttribLocation(p, 1, "a_uv");
    glBindAttribLocation(p, 2, "a_col");
    glLinkProgram(p);
    return p;
}

static void dp_ensure_progs(void)
{
    if (dp.progs_ready) return;
    dp.prog_mod2d = dp_link_program(SGL_DIRECT_VS_MVP_COLOR_UV, SGL_DIRECT_FS_MODULATE_2D);
    dp.prog_atest = dp_link_program(SGL_DIRECT_VS_MVP_COLOR_UV, SGL_DIRECT_FS_MODULATE_2D_ATEST);
    dp.prog_fog   = dp_link_program(SGL_DIRECT_VS_FOG_PROJ, SGL_DIRECT_FS_FOG_PROJ);
    dp.prog_cube  = dp_link_program(SGL_DIRECT_VS_CUBE, SGL_DIRECT_FS_CUBE);
    dp.white_tex  = sgl_native_texture_create(GL_TEXTURE_2D);
    if (dp.white_tex) {
        static const uint32_t white_px = 0xFFFFFFFFu;
        sgl_native_sampler smp = {GL_NEAREST, GL_NEAREST, GL_CLAMP_TO_EDGE, GL_CLAMP_TO_EDGE, 1.0f};
        sgl_native_texture_upload_rgba8(dp.white_tex, GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, &white_px, 4, 4);
        sgl_native_texture_set_sampler(dp.white_tex, &smp);
    }
    dp.progs_ready = 1;
}

#ifdef SGL_DIRECT_PROVIDER_OWNS_DOS_GL
extern int bm_direct_stock_packet __attribute__((weak));
extern int bm_direct_depth_fill __attribute__((weak));
extern int bm_direct_cpu_shadows __attribute__((weak));
#endif

void sgl_direct_provider_init(sgl_framebuffer *fb)
{
    memset(&dp, 0, sizeof(dp));
    dp_mat_identity(dp.mv[0]);
    dp_mat_identity(dp.proj[0]);
    dp_mat_identity(dp.tex[0]);
    dp.cur_r = dp.cur_g = dp.cur_b = dp.cur_a = 1.0f;
#ifdef SGL_DIRECT_PROVIDER_OWNS_DOS_GL
    if (&bm_direct_stock_packet) bm_direct_stock_packet = 1;
    if (&bm_direct_depth_fill) bm_direct_depth_fill = 1;
    if (&bm_direct_cpu_shadows) bm_direct_cpu_shadows = 1;
#endif
    sglMakeCurrent(fb);
}

/* ---- Matrix stack entry points ---- */

static void dp_glMatrixMode(GLenum mode)
{
    if (mode == DP_GL_PROJECTION) dp.mat_mode = 1;
    else if (mode == DP_GL_TEXTURE) dp.mat_mode = 2;
    else dp.mat_mode = 0;
}

static void dp_glLoadIdentity(void) { dp_mat_identity(dp_cur_mat()); }

static void dp_glLoadMatrixf(const GLfloat *m)
{
    if (m) memcpy(dp_cur_mat(), m, 16 * sizeof(float));
}

static void dp_glPushMatrix(void)
{
    if (dp.mat_mode == 1) {
        if (dp.proj_top + 1 < DP_MAX_DEPTH) {
            memcpy(dp.proj[dp.proj_top + 1], dp.proj[dp.proj_top], 16 * sizeof(float));
            ++dp.proj_top;
        }
    } else if (dp.mat_mode == 2) {
        if (dp.tex_top + 1 < DP_MAX_DEPTH) {
            memcpy(dp.tex[dp.tex_top + 1], dp.tex[dp.tex_top], 16 * sizeof(float));
            ++dp.tex_top;
        }
    } else {
        if (dp.mv_top + 1 < DP_MAX_DEPTH) {
            memcpy(dp.mv[dp.mv_top + 1], dp.mv[dp.mv_top], 16 * sizeof(float));
            ++dp.mv_top;
        }
    }
}

static void dp_glPopMatrix(void)
{
    if (dp.mat_mode == 1) { if (dp.proj_top > 0) --dp.proj_top; }
    else if (dp.mat_mode == 2) { if (dp.tex_top > 0) --dp.tex_top; }
    else { if (dp.mv_top > 0) --dp.mv_top; }
}

static void dp_glOrtho(double l, double r, double b, double t, double zn, double zf)
{
    float o[16], res[16];
    memset(o, 0, sizeof(o));
    o[0]  = (float)( 2.0 / (r - l));
    o[5]  = (float)( 2.0 / (t - b));
    o[10] = (float)(-2.0 / (zf - zn));
    o[12] = (float)(-(r + l) / (r - l));
    o[13] = (float)(-(t + b) / (t - b));
    o[14] = (float)(-(zf + zn) / (zf - zn));
    o[15] = 1.0f;
    bm_native_mvp(dp_cur_mat(), o, res);
    memcpy(dp_cur_mat(), res, sizeof(res));
}

/* ---- Immediate-mode 2D/HUD batcher ---- */

static void dp_glBegin(GLenum mode) { dp.imm_mode = mode; dp.imm_nverts = 0; }
static void dp_glTexCoord2f(GLfloat s, GLfloat t) { dp.cur_s = s; dp.cur_t = t; }
static void dp_glTexCoord2fv(const GLfloat *v) { if (v) { dp.cur_s = v[0]; dp.cur_t = v[1]; } }
static void dp_glColor3f(GLfloat r, GLfloat g, GLfloat b) { dp.cur_r = r; dp.cur_g = g; dp.cur_b = b; dp.cur_a = 1.0f; }
static void dp_glColor3fv(const GLfloat *v) { if (v) dp_glColor3f(v[0], v[1], v[2]); }
static void dp_glColor4f(GLfloat r, GLfloat g, GLfloat b, GLfloat a) { dp.cur_r = r; dp.cur_g = g; dp.cur_b = b; dp.cur_a = a; }
static void dp_glColor4fv(const GLfloat *v) { if (v) dp_glColor4f(v[0], v[1], v[2], v[3]); }
static void dp_glColor4ubv(const GLubyte *v)
{
    if (v) dp_glColor4f(v[0] * (1.f / 255.f), v[1] * (1.f / 255.f), v[2] * (1.f / 255.f), v[3] * (1.f / 255.f));
}
static void dp_glVertex3f(GLfloat x, GLfloat y, GLfloat z)
{
    if (dp.imm_nverts >= DP_MAX_IMM_VERTS) return;
    dp.imm_verts[dp.imm_nverts++] = (dp_imm_vert){x, y, z, dp.cur_s, dp.cur_t, dp.cur_r, dp.cur_g, dp.cur_b, dp.cur_a};
}
static void dp_glVertex2f(GLfloat x, GLfloat y) { dp_glVertex3f(x, y, 0.0f); }
static void dp_glVertex3fv(const GLfloat *v) { if (v) dp_glVertex3f(v[0], v[1], v[2]); }

static void dp_glEnd(void)
{
    int nidx = 0;
    if (dp.imm_mode == GL_TRIANGLES) {
        int n = (dp.imm_nverts / 3) * 3;
        for (int i = 0; i < n && nidx < DP_MAX_IMM_INDICES; ++i) dp.imm_indices[nidx++] = i;
    } else if (dp.imm_mode == DP_GL_QUADS) {
        for (int i = 0; i + 3 < dp.imm_nverts && nidx + 6 <= DP_MAX_IMM_INDICES; i += 4) {
            dp.imm_indices[nidx++] = i;     dp.imm_indices[nidx++] = i + 1; dp.imm_indices[nidx++] = i + 2;
            dp.imm_indices[nidx++] = i;     dp.imm_indices[nidx++] = i + 2; dp.imm_indices[nidx++] = i + 3;
        }
    } else if (dp.imm_mode == GL_TRIANGLE_STRIP) {
        for (int i = 0; i + 2 < dp.imm_nverts && nidx + 3 <= DP_MAX_IMM_INDICES; ++i) {
            if (i & 1) { dp.imm_indices[nidx++] = i + 1; dp.imm_indices[nidx++] = i; dp.imm_indices[nidx++] = i + 2; }
            else       { dp.imm_indices[nidx++] = i; dp.imm_indices[nidx++] = i + 1; dp.imm_indices[nidx++] = i + 2; }
        }
    } else if (dp.imm_mode == GL_TRIANGLE_FAN) {
        for (int i = 1; i + 1 < dp.imm_nverts && nidx + 3 <= DP_MAX_IMM_INDICES; ++i) {
            dp.imm_indices[nidx++] = 0; dp.imm_indices[nidx++] = i; dp.imm_indices[nidx++] = i + 1;
        }
    }
    if (nidx < 3) { dp.imm_nverts = 0; return; }
    dp_ensure_progs();
    GLuint prog = dp.alpha_test ? dp.prog_atest : dp.prog_mod2d;
    float mvp[16];
    bm_native_mvp(dp.proj[dp.proj_top], dp.mv[dp.mv_top], mvp);
    glUseProgram(prog);
    glUniformMatrix4fv(glGetUniformLocation(prog, "u_mvp"), 1, GL_FALSE, mvp);
    glUniformMatrix4fv(glGetUniformLocation(prog, "u_texmat"), 1, GL_FALSE, dp.tex[dp.tex_top]);
    glUniform1i(glGetUniformLocation(prog, "u_tex0"), 0);
    if (dp.alpha_test) glUniform1f(glGetUniformLocation(prog, "u_alpha_ref"), dp.alpha_ref);

    sgl_direct_attrib attribs[3] = {
        {&dp.imm_verts[0].x, (GLsizei)sizeof(dp_imm_vert), GL_FLOAT, 3, 0, 1},
        {&dp.imm_verts[0].s, (GLsizei)sizeof(dp_imm_vert), GL_FLOAT, 2, 0, 1},
        {&dp.imm_verts[0].r, (GLsizei)sizeof(dp_imm_vert), GL_FLOAT, 4, 0, 1},
    };
    GLuint tex0 = dp.bound_tex[0] ? dp.bound_tex[0] : dp.white_tex;
    sgl_direct_draw_packet pkt = {
        prog, GL_TRIANGLES, attribs, 3,
        tex0 ? &tex0 : NULL, tex0 ? 1 : 0,
        dp.imm_indices, nidx, dp.imm_nverts
    };
    sgl_direct_draw_indexed(&pkt);
    dp.imm_nverts = 0;
}

/* ---- State & compatibility wrappers ---- */

static void dp_glClearDepth(double d) { glClearDepthf((GLfloat)d); }
static void dp_glDepthRange(double n, double f) { glDepthRangef((GLfloat)n, (GLfloat)f); }
static void dp_glAlphaFunc(GLenum func, GLfloat ref) { (void)func; dp.alpha_ref = ref; }
static void dp_glEnable(GLenum cap)
{
    if (cap == DP_GL_ALPHA_TEST) { dp.alpha_test = 1; return; }
    if (cap == DP_GL_TEXTURE_GEN_S) { dp.texgen_s = 1; return; }
    if (cap == DP_GL_TEXTURE_GEN_T) { dp.texgen_t = 1; return; }
    if (cap == DP_GL_TEXTURE_GEN_Q) { dp.texgen_q = 1; return; }
    if (cap == DP_GL_VERTEX_PROGRAM_ARB || cap == DP_GL_FRAGMENT_PROGRAM_ARB) return;
    glEnable(cap);
}
static void dp_glDisable(GLenum cap)
{
    if (cap == DP_GL_ALPHA_TEST) { dp.alpha_test = 0; return; }
    if (cap == DP_GL_TEXTURE_GEN_S) { dp.texgen_s = 0; return; }
    if (cap == DP_GL_TEXTURE_GEN_T) { dp.texgen_t = 0; return; }
    if (cap == DP_GL_TEXTURE_GEN_Q) { dp.texgen_q = 0; return; }
    if (cap == DP_GL_VERTEX_PROGRAM_ARB || cap == DP_GL_FRAGMENT_PROGRAM_ARB) return;
    glDisable(cap);
}
static void dp_glActiveTexture(GLenum tex)
{
    int u = (int)(tex - GL_TEXTURE0);
    if (u >= 0 && u < 8) dp.active_unit = u;
    glActiveTexture(tex);
}
static void dp_glClientActiveTexture(GLenum tex)
{
    int u = (int)(tex - GL_TEXTURE0);
    if (u >= 0 && u < 8) dp.client_unit = u;
}
static GLint dp_norm_internalformat(GLint internalformat, GLenum format)
{
    if (format == GL_RGBA) {
        if (internalformat == 0x8051 || internalformat == 0x8050 || internalformat == 3)
            return GL_RGB;
        return GL_RGBA;
    }
    switch (internalformat) {
        case 0x8058: case 0x8056: case 0x8057: case 4: return GL_RGBA;
        case 0x8051: case 0x8050: case 3:              return GL_RGB;
        case 0x8040: case 0x804B: case 0x8049: case 1: return GL_LUMINANCE;
        case 0x803C:                                   return GL_ALPHA;
        case 0x8045: case 2:                           return GL_LUMINANCE_ALPHA;
        default:     return (internalformat == GL_RGBA || internalformat == GL_RGB ||
                             internalformat == GL_LUMINANCE || internalformat == GL_ALPHA ||
                             internalformat == GL_LUMINANCE_ALPHA) ? internalformat : (GLint)format;
    }
}

static void dp_glTexImage2D(GLenum target, GLint level, GLint internalformat,
    GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const void *pixels)
{
    if (format == GL_RGBA && type == GL_UNSIGNED_BYTE && pixels && width > 0 && height > 0) {
        int mode = 0;
        if (internalformat == 0x803C || internalformat == GL_ALPHA) mode = 1;           /* ALPHA -> (255,255,255,A) */
        else if (internalformat == 0x804B || internalformat == 0x8049) mode = 2;        /* INTENSITY -> (R,R,R,R) */
        else if (internalformat == 0x8040 || internalformat == GL_LUMINANCE) mode = 3;  /* LUMINANCE -> (R,R,R,255) */
        else if (internalformat == 0x8045 || internalformat == GL_LUMINANCE_ALPHA) mode = 4; /* LA -> (R,R,R,A) */
        if (mode) {
            size_t n = (size_t)width * (size_t)height;
            uint8_t *tmp = (uint8_t *)malloc(n * 4u);
            if (tmp) {
                const uint8_t *src = (const uint8_t *)pixels;
                for (size_t i = 0; i < n; ++i) {
                    uint8_t r = src[i * 4u], a = src[i * 4u + 3u];
                    if (mode == 1)      { tmp[i*4u]=255; tmp[i*4u+1]=255; tmp[i*4u+2]=255; tmp[i*4u+3]=a; }
                    else if (mode == 2) { tmp[i*4u]=r;   tmp[i*4u+1]=r;   tmp[i*4u+2]=r;   tmp[i*4u+3]=r; }
                    else if (mode == 3) { tmp[i*4u]=r;   tmp[i*4u+1]=r;   tmp[i*4u+2]=r;   tmp[i*4u+3]=255; }
                    else                { tmp[i*4u]=r;   tmp[i*4u+1]=r;   tmp[i*4u+2]=r;   tmp[i*4u+3]=a; }
                }
                glTexImage2D(target, level, GL_RGBA, width, height, border, GL_RGBA, GL_UNSIGNED_BYTE, tmp);
                free(tmp);
                return;
            }
        }
    }
    GLint nf = dp_norm_internalformat(internalformat, format);
    glTexImage2D(target, level, nf, width, height, border, format, type, pixels);
}

static void dp_glTexParameteri(GLenum target, GLenum pname, GLint param)
{
    if (pname == GL_TEXTURE_WRAP_S || pname == GL_TEXTURE_WRAP_T) {
        if (param == 0x2900 || param == 0x812D) /* GL_CLAMP / GL_CLAMP_TO_BORDER */
            param = GL_CLAMP_TO_EDGE;
    }
    glTexParameteri(target, pname, param);
}

static void dp_glTexParameterf(GLenum target, GLenum pname, GLfloat param)
{
    if (pname == GL_TEXTURE_WRAP_S || pname == GL_TEXTURE_WRAP_T) {
        if ((int)param == 0x2900 || (int)param == 0x812D)
            param = (GLfloat)GL_CLAMP_TO_EDGE;
    }
    glTexParameterf(target, pname, param);
}

static void dp_glBindTexture(GLenum target, GLuint tex)
{
    if (target == GL_TEXTURE_2D && dp.active_unit >= 0 && dp.active_unit < 8)
        dp.bound_tex[dp.active_unit] = tex;
    glBindTexture(target, tex);
}

/* ---- Client arrays, FPE texgen/texenv, ARB2 programs & DrawElements ---- */

static void dp_glEnableClientState(GLenum arr)
{
    if (arr == DP_GL_VERTEX_ARRAY) dp.arr_pos.enabled = 1;
    else if (arr == DP_GL_NORMAL_ARRAY) dp.arr_norm.enabled = 1;
    else if (arr == DP_GL_COLOR_ARRAY) dp.arr_col.enabled = 1;
    else if (arr == DP_GL_TEXTURE_COORD_ARRAY && dp.client_unit >= 0 && dp.client_unit < 8)
        dp.arr_tex[dp.client_unit].enabled = 1;
}
static void dp_glDisableClientState(GLenum arr)
{
    if (arr == DP_GL_VERTEX_ARRAY) dp.arr_pos.enabled = 0;
    else if (arr == DP_GL_NORMAL_ARRAY) dp.arr_norm.enabled = 0;
    else if (arr == DP_GL_COLOR_ARRAY) dp.arr_col.enabled = 0;
    else if (arr == DP_GL_TEXTURE_COORD_ARRAY && dp.client_unit >= 0 && dp.client_unit < 8)
        dp.arr_tex[dp.client_unit].enabled = 0;
}
static void dp_glVertexPointer(GLint size, GLenum type, GLsizei stride, const void *ptr)
{
    dp.arr_pos.size = size; dp.arr_pos.type = type; dp.arr_pos.stride = stride; dp.arr_pos.ptr = ptr;
}
static void dp_glNormalPointer(GLenum type, GLsizei stride, const void *ptr)
{
    dp.arr_norm.size = 3; dp.arr_norm.type = type; dp.arr_norm.stride = stride; dp.arr_norm.ptr = ptr;
}
static void dp_glColorPointer(GLint size, GLenum type, GLsizei stride, const void *ptr)
{
    dp.arr_col.size = size; dp.arr_col.type = type; dp.arr_col.stride = stride; dp.arr_col.ptr = ptr;
}
static void dp_glTexCoordPointer(GLint size, GLenum type, GLsizei stride, const void *ptr)
{
    if (dp.client_unit >= 0 && dp.client_unit < 8) {
        dp_client_array *a = &dp.arr_tex[dp.client_unit];
        a->size = size; a->type = type; a->stride = stride; a->ptr = ptr;
    }
}
static void dp_glTexEnvi(GLenum target, GLenum pname, GLint param) { (void)target; (void)pname; (void)param; }
static void dp_glTexEnvfv(GLenum target, GLenum pname, const GLfloat *params) { (void)target; (void)pname; (void)params; }
static void dp_glTexGenf(GLenum coord, GLenum pname, GLfloat param) { (void)coord; (void)pname; (void)param; }
static void dp_glTexGenfv(GLenum coord, GLenum pname, const GLfloat *params)
{
    (void)pname;
    if (!params) return;
    if (coord == 0x2000) memcpy(dp.plane_s, params, 16);
    else if (coord == 0x2001) memcpy(dp.plane_t, params, 16);
    else if (coord == 0x2003) memcpy(dp.plane_q, params, 16);
}
static void dp_glGenProgramsARB(GLsizei n, GLuint *progs)
{
    if (!progs || n <= 0) return;
    if (dp.next_arb_prog == 0) dp.next_arb_prog = 1;
    for (GLsizei i = 0; i < n; ++i) progs[i] = dp.next_arb_prog++;
}
static void dp_glDeleteProgramsARB(GLsizei n, const GLuint *progs) { (void)n; (void)progs; }
static void dp_glBindProgramARB(GLenum target, GLuint prog)
{
    if (target == DP_GL_VERTEX_PROGRAM_ARB) dp.bound_vp = prog;
    else if (target == DP_GL_FRAGMENT_PROGRAM_ARB) dp.bound_fp = prog;
}
static void dp_glProgramStringARB(GLenum target, GLenum format, GLsizei len, const void *str)
{
    (void)target; (void)format; (void)len; (void)str;
}
static void dp_glProgramEnvParameter4fvARB(GLenum target, GLuint idx, const GLfloat *params)
{
    if (!params || idx >= 32) return;
    if (target == DP_GL_VERTEX_PROGRAM_ARB) memcpy(dp.vp_env[idx], params, 16);
    else if (target == DP_GL_FRAGMENT_PROGRAM_ARB) memcpy(dp.fp_env[idx], params, 16);
}
static void dp_glProgramLocalParameter4fvARB(GLenum target, GLuint idx, const GLfloat *params)
{
    if (!params || idx >= 32) return;
    if (target == DP_GL_VERTEX_PROGRAM_ARB) memcpy(dp.vp_local[idx], params, 16);
    else if (target == DP_GL_FRAGMENT_PROGRAM_ARB) memcpy(dp.fp_local[idx], params, 16);
}

static void dp_glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices)
{
    if (type != GL_UNSIGNED_INT || !indices || count < 3 || !dp.arr_pos.enabled || !dp.arr_pos.ptr) {
        glDrawElements(mode, count, type, indices);
        return;
    }
    dp_ensure_progs();
    float mvp[16];
    bm_native_mvp(dp.proj[dp.proj_top], dp.mv[dp.mv_top], mvp);
    GLuint prog = (dp.texgen_s && dp.texgen_t) ? dp.prog_fog :
                  (dp.alpha_test ? dp.prog_atest : dp.prog_mod2d);
    glUseProgram(prog);
    glUniformMatrix4fv(glGetUniformLocation(prog, "u_mvp"), 1, GL_FALSE, mvp);
    glUniformMatrix4fv(glGetUniformLocation(prog, "u_texmat"), 1, GL_FALSE, dp.tex[dp.tex_top]);
    glUniform1i(glGetUniformLocation(prog, "u_tex0"), 0);
    if (prog == dp.prog_fog) {
        glUniform4fv(glGetUniformLocation(prog, "u_plane_s"), 1, dp.plane_s);
        glUniform4fv(glGetUniformLocation(prog, "u_plane_t"), 1, dp.plane_t);
        glUniform4fv(glGetUniformLocation(prog, "u_plane_q"), 1, dp.plane_q);
        float col[4] = {dp.cur_r, dp.cur_g, dp.cur_b, dp.cur_a};
        glUniform4fv(glGetUniformLocation(prog, "u_color"), 1, col);
    } else if (prog == dp.prog_atest) {
        glUniform1f(glGetUniformLocation(prog, "u_alpha_ref"), dp.alpha_ref);
    }
    sgl_direct_attrib attribs[3];
    memset(attribs, 0, sizeof(attribs));
    attribs[0] = (sgl_direct_attrib){dp.arr_pos.ptr, dp.arr_pos.stride, dp.arr_pos.type, (uint8_t)dp.arr_pos.size, 0, 1};
    if (dp.arr_tex[0].enabled && dp.arr_tex[0].ptr)
        attribs[1] = (sgl_direct_attrib){dp.arr_tex[0].ptr, dp.arr_tex[0].stride, dp.arr_tex[0].type, (uint8_t)dp.arr_tex[0].size, 0, 1};
    if (dp.arr_col.enabled && dp.arr_col.ptr)
        attribs[2] = (sgl_direct_attrib){dp.arr_col.ptr, dp.arr_col.stride, dp.arr_col.type, (uint8_t)dp.arr_col.size, dp.arr_col.type == GL_UNSIGNED_BYTE ? 1 : 0, 1};
    else
        glVertexAttrib4f(2, dp.cur_r, dp.cur_g, dp.cur_b, dp.cur_a);
    const int *idx = (const int *)indices;
    int max_vi = 0;
    for (GLsizei i = 0; i < count; ++i) if (idx[i] > max_vi) max_vi = idx[i];
    GLuint tex0 = dp.bound_tex[0] ? dp.bound_tex[0] : dp.white_tex;
    sgl_direct_draw_packet pkt = {
        prog, mode, attribs, 3,
        tex0 ? &tex0 : NULL, tex0 ? 1 : 0,
        idx, count, max_vi + 1
    };
    sgl_direct_draw_indexed(&pkt);
}

/* ---- Debug / legacy no-op stubs ---- */
static void dp_noop_v(void) {}
static void dp_noop_1i(GLint a) { (void)a; }
static void dp_noop_2i(GLint a, GLint b) { (void)a; (void)b; }
static void dp_noop_2f(GLfloat a, GLfloat b) { (void)a; (void)b; }
static void dp_noop_drawpixels(GLsizei w, GLsizei h, GLenum f, GLenum t, const void *p) { (void)w; (void)h; (void)f; (void)t; (void)p; }
static void dp_noop_prioritize(GLsizei n, const GLuint *t, const GLfloat *p) { (void)n; (void)t; (void)p; }
static void dp_noop_gettex(GLenum t, GLint l, GLenum f, GLenum ty, void *p) { (void)t; (void)l; (void)f; (void)ty; (void)p; }
static void dp_noop_getctex(GLenum t, GLint l, void *p) { (void)t; (void)l; (void)p; }
static void dp_noop_tex3d(GLenum t, GLint l, GLint i, GLsizei w, GLsizei h, GLsizei d, GLint b, GLenum f, GLenum ty, const void *p)
{ (void)t; (void)l; (void)i; (void)w; (void)h; (void)d; (void)b; (void)f; (void)ty; (void)p; }
static void dp_noop_colortable(GLenum t, GLenum i, GLsizei w, GLenum f, GLenum ty, const void *p)
{ (void)t; (void)i; (void)w; (void)f; (void)ty; (void)p; }

static const GLubyte *dp_glGetString(GLenum name)
{
    if (name == GL_VENDOR) return (const GLubyte *)"SoftGLES2-Direct";
    if (name == GL_RENDERER) return (const GLubyte *)"SoftGLES2 RVV Direct (gl4es-free)";
    if (name == GL_VERSION) return (const GLubyte *)"2.1 SoftGLES2-Direct";
    if (name == GL_EXTENSIONS) return (const GLubyte *)
        "GL_ARB_multitexture GL_ARB_texture_env_combine GL_ARB_texture_cube_map "
        "GL_ARB_texture_env_dot3 GL_ARB_vertex_buffer_object GL_ARB_vertex_program "
        "GL_ARB_fragment_program GL_EXT_stencil_two_side GL_ATI_separate_stencil "
        "GL_EXT_depth_bounds_test GL_EXT_texture_edge_clamp GL_EXT_texture_filter_anisotropic";
    return glGetString(name);
}

static void dp_glGetIntegerv(GLenum pname, GLint *params)
{
    if (!params) return;
    if (pname == 0x84E2) { *params = 8; return; } /* GL_MAX_TEXTURE_UNITS_ARB */
    if (pname == 0x8871) { *params = 8; return; } /* GL_MAX_TEXTURE_COORDS_ARB */
    if (pname == 0x8872) { *params = 8; return; } /* GL_MAX_TEXTURE_IMAGE_UNITS_ARB */
    glGetIntegerv(pname, params);
}

extern void *sgl2_getprocaddress(const char *name);

void *sgl_direct_get_proc_address(const char *name)
{
    if (!name) return NULL;
    if (strcmp(name, "glGetString") == 0) return (void *)dp_glGetString;
    if (strcmp(name, "glGetIntegerv") == 0) return (void *)dp_glGetIntegerv;
    if (strcmp(name, "glMatrixMode") == 0) return (void *)dp_glMatrixMode;
    if (strcmp(name, "glLoadIdentity") == 0) return (void *)dp_glLoadIdentity;
    if (strcmp(name, "glLoadMatrixf") == 0) return (void *)dp_glLoadMatrixf;
    if (strcmp(name, "glPushMatrix") == 0) return (void *)dp_glPushMatrix;
    if (strcmp(name, "glPopMatrix") == 0) return (void *)dp_glPopMatrix;
    if (strcmp(name, "glOrtho") == 0) return (void *)dp_glOrtho;
    if (strcmp(name, "glBegin") == 0) return (void *)dp_glBegin;
    if (strcmp(name, "glEnd") == 0) return (void *)dp_glEnd;
    if (strcmp(name, "glVertex2f") == 0) return (void *)dp_glVertex2f;
    if (strcmp(name, "glVertex3f") == 0) return (void *)dp_glVertex3f;
    if (strcmp(name, "glVertex3fv") == 0) return (void *)dp_glVertex3fv;
    if (strcmp(name, "glTexCoord2f") == 0) return (void *)dp_glTexCoord2f;
    if (strcmp(name, "glTexCoord2fv") == 0) return (void *)dp_glTexCoord2fv;
    if (strcmp(name, "glColor3f") == 0) return (void *)dp_glColor3f;
    if (strcmp(name, "glColor3fv") == 0) return (void *)dp_glColor3fv;
    if (strcmp(name, "glColor4f") == 0) return (void *)dp_glColor4f;
    if (strcmp(name, "glColor4fv") == 0) return (void *)dp_glColor4fv;
    if (strcmp(name, "glColor4ubv") == 0) return (void *)dp_glColor4ubv;
    if (strcmp(name, "glClearDepth") == 0) return (void *)dp_glClearDepth;
    if (strcmp(name, "glDepthRange") == 0) return (void *)dp_glDepthRange;
    if (strcmp(name, "glAlphaFunc") == 0) return (void *)dp_glAlphaFunc;
    if (strcmp(name, "glEnable") == 0) return (void *)dp_glEnable;
    if (strcmp(name, "glDisable") == 0) return (void *)dp_glDisable;
    if (strcmp(name, "glActiveTexture") == 0 || strcmp(name, "glActiveTextureARB") == 0)
        return (void *)dp_glActiveTexture;
    if (strcmp(name, "glClientActiveTexture") == 0 || strcmp(name, "glClientActiveTextureARB") == 0)
        return (void *)dp_glClientActiveTexture;
    if (strcmp(name, "glBindTexture") == 0) return (void *)dp_glBindTexture;
    if (strcmp(name, "glTexImage2D") == 0) return (void *)dp_glTexImage2D;
    if (strcmp(name, "glTexParameteri") == 0) return (void *)dp_glTexParameteri;
    if (strcmp(name, "glTexParameterf") == 0) return (void *)dp_glTexParameterf;
    if (strcmp(name, "glEnableClientState") == 0) return (void *)dp_glEnableClientState;
    if (strcmp(name, "glDisableClientState") == 0) return (void *)dp_glDisableClientState;
    if (strcmp(name, "glVertexPointer") == 0) return (void *)dp_glVertexPointer;
    if (strcmp(name, "glNormalPointer") == 0) return (void *)dp_glNormalPointer;
    if (strcmp(name, "glColorPointer") == 0) return (void *)dp_glColorPointer;
    if (strcmp(name, "glTexCoordPointer") == 0) return (void *)dp_glTexCoordPointer;
    if (strcmp(name, "glTexEnvi") == 0) return (void *)dp_glTexEnvi;
    if (strcmp(name, "glTexEnvfv") == 0) return (void *)dp_glTexEnvfv;
    if (strcmp(name, "glTexGenf") == 0) return (void *)dp_glTexGenf;
    if (strcmp(name, "glTexGenfv") == 0) return (void *)dp_glTexGenfv;
    if (strcmp(name, "glGenProgramsARB") == 0) return (void *)dp_glGenProgramsARB;
    if (strcmp(name, "glDeleteProgramsARB") == 0) return (void *)dp_glDeleteProgramsARB;
    if (strcmp(name, "glBindProgramARB") == 0) return (void *)dp_glBindProgramARB;
    if (strcmp(name, "glProgramStringARB") == 0) return (void *)dp_glProgramStringARB;
    if (strcmp(name, "glProgramEnvParameter4fvARB") == 0) return (void *)dp_glProgramEnvParameter4fvARB;
    if (strcmp(name, "glProgramLocalParameter4fvARB") == 0) return (void *)dp_glProgramLocalParameter4fvARB;
    if (strcmp(name, "glDrawElements") == 0) return (void *)dp_glDrawElements;
    if (strcmp(name, "glDrawBuffer") == 0 || strcmp(name, "glReadBuffer") == 0 ||
        strcmp(name, "glShadeModel") == 0 || strcmp(name, "glPushAttrib") == 0 ||
        strcmp(name, "glArrayElement") == 0) return (void *)dp_noop_1i;
    if (strcmp(name, "glPopAttrib") == 0) return (void *)dp_noop_v;
    if (strcmp(name, "glPolygonMode") == 0) return (void *)dp_noop_2i;
    if (strcmp(name, "glRasterPos2f") == 0) return (void *)dp_noop_2f;
    if (strcmp(name, "glDrawPixels") == 0) return (void *)dp_noop_drawpixels;
    if (strcmp(name, "glPrioritizeTextures") == 0) return (void *)dp_noop_prioritize;
    if (strcmp(name, "glGetTexImage") == 0) return (void *)dp_noop_gettex;
    if (strcmp(name, "glGetCompressedTexImageARB") == 0) return (void *)dp_noop_getctex;
    if (strcmp(name, "glTexImage3D") == 0) return (void *)dp_noop_tex3d;
    if (strcmp(name, "glColorTableEXT") == 0) return (void *)dp_noop_colortable;
    if (strcmp(name, "glGenBuffersARB") == 0) return sgl2_getprocaddress("glGenBuffers");
    if (strcmp(name, "glBindBufferARB") == 0) return sgl2_getprocaddress("glBindBuffer");
    if (strcmp(name, "glBufferDataARB") == 0) return sgl2_getprocaddress("glBufferData");
    if (strcmp(name, "glBufferSubDataARB") == 0) return sgl2_getprocaddress("glBufferSubData");
    if (strcmp(name, "glDeleteBuffersARB") == 0) return sgl2_getprocaddress("glDeleteBuffers");
    if (strcmp(name, "glCompressedTexImage2DARB") == 0) return sgl2_getprocaddress("glCompressedTexImage2D");
    if (strcmp(name, "glEnableVertexAttribArrayARB") == 0) return sgl2_getprocaddress("glEnableVertexAttribArray");
    if (strcmp(name, "glDisableVertexAttribArrayARB") == 0) return sgl2_getprocaddress("glDisableVertexAttribArray");
    if (strcmp(name, "glVertexAttribPointerARB") == 0) return sgl2_getprocaddress("glVertexAttribPointer");
    void *p = sgl2_getprocaddress(name);
    return p ? p : (void *)dp_noop_v;
}

#ifdef SGL_DIRECT_PROVIDER_OWNS_DOS_GL
static sgl_native_arb2_program *dp_stock_program;
static sgl_native_depth_program *dp_depth_program;
static sgl_native_shadow_program *dp_shadow_program;

const void *bm_stock_vertex_bytes(unsigned int vbo, size_t offset, size_t bytes)
{
    return sgl_native_shadow_buffer_bytes(vbo, offset, bytes);
}

extern uint64_t bm_stock_packet_eligible __attribute__((weak));
extern uint64_t bm_stock_packet_prepared __attribute__((weak));
extern uint64_t bm_stock_packet_accepted __attribute__((weak));
extern uint64_t bm_direct_shadow_attempts __attribute__((weak));
extern uint64_t bm_direct_shadow_accepts __attribute__((weak));

int bm_prepare_stock_arb2(unsigned int vertex, unsigned int fragment,
    const unsigned int desktop_names[7], sgl_native_arb2_program **program,
    unsigned int native_names[7], float mvp[16])
{
    (void)vertex; (void)fragment;
    if (!desktop_names || !native_names || !mvp || !program) return 0;
    if (!dp_stock_program) dp_stock_program = sgl_native_arb2_create();
    if (!dp_stock_program) return 0;
    memcpy(native_names, desktop_names, 7 * sizeof(unsigned int));
    bm_native_mvp(dp.proj[dp.proj_top], dp.mv[dp.mv_top], mvp);
    static int arb2_n = 0;
    if (++arb2_n == 500) {
        printf("[dp-diag] arb2(elig=%llu prep=%llu acc=%llu) shdw(att=%llu acc=%llu)\n",
            &bm_stock_packet_eligible ? (unsigned long long)bm_stock_packet_eligible : 0ULL,
            &bm_stock_packet_prepared ? (unsigned long long)bm_stock_packet_prepared : 0ULL,
            &bm_stock_packet_accepted ? (unsigned long long)bm_stock_packet_accepted : 0ULL,
            &bm_direct_shadow_attempts ? (unsigned long long)bm_direct_shadow_attempts : 0ULL,
            &bm_direct_shadow_accepts ? (unsigned long long)bm_direct_shadow_accepts : 0ULL);
    }
    *program = dp_stock_program;
    return 1;
}

int bm_prepare_depth_fill(sgl_native_depth_program **program, float mvp[16])
{
    if (!mvp || !program) return 0;
    if (!dp_depth_program) dp_depth_program = sgl_native_depth_create();
    if (!dp_depth_program) return 0;
    bm_native_mvp(dp.proj[dp.proj_top], dp.mv[dp.mv_top], mvp);
    *program = dp_depth_program;
    return 1;
}

int bm_submit_native_shadow(const void *client_vertices, unsigned int vertex_buffer, size_t offset,
    int vertex_count, const int *indices, int index_count)
{
    float mvp[16];
    if (vertex_count <= 0 || (size_t)vertex_count > SIZE_MAX / (4 * sizeof(float))) return 0;
    if (!dp_shadow_program) dp_shadow_program = sgl_native_shadow_create();
    if (!dp_shadow_program) return 0;
    bm_native_mvp(dp.proj[dp.proj_top], dp.mv[dp.mv_top], mvp);
    const float *vertices = (const float *)client_vertices;
    if (vertex_buffer)
        vertices = (const float *)sgl_native_shadow_buffer_bytes(vertex_buffer, offset, (size_t)vertex_count * 4 * sizeof(float));
    if (!vertices || ((uintptr_t)vertices % _Alignof(float)) != 0) return 0;
    return sgl_native_shadow_draw(dp_shadow_program, vertices, vertex_count, indices, index_count, mvp);
}

void dos_gl_bind_framebuffer(sgl_framebuffer *surface)
{
    if (dp_stock_program) { sgl_native_arb2_destroy(dp_stock_program); dp_stock_program = NULL; }
    if (dp_depth_program) { sgl_native_depth_destroy(dp_depth_program); dp_depth_program = NULL; }
    if (dp_shadow_program) { sgl_native_shadow_destroy(dp_shadow_program); dp_shadow_program = NULL; }
    sgl_direct_provider_init(surface);
}
void *dos_gl_get_proc_address(const char *name) { return sgl_direct_get_proc_address(name); }
extern uint64_t bm_stock_packet_eligible __attribute__((weak));
extern uint64_t bm_stock_packet_prepared __attribute__((weak));
extern uint64_t bm_stock_packet_accepted __attribute__((weak));
extern uint64_t bm_direct_shadow_attempts __attribute__((weak));
extern uint64_t bm_direct_shadow_accepts __attribute__((weak));

void dos_gl_flush(void) { glFlush(); }
void *gl4es_GetProcAddress(const char *name) { return sgl_direct_get_proc_address(name); }
#ifdef glFlush
#undef glFlush
extern void sgl2_glFlush(void);
void glFlush(void) { sgl2_glFlush(); }
#endif
#endif
