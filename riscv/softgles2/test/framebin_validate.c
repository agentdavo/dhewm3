/* FrameBin equivalence gate.
 *
 * FrameBin records programmable draws and clears into per-tile bins and replays
 * them, per tile, in submission order. That ordering is chosen specifically so
 * the result is PIXEL-IDENTICAL to immediate mode, so any difference is a bug
 * rather than a tradeoff. This renders the same scene BOTH WAYS IN ONE PROCESS
 * and compares the colour buffers byte for byte.
 *
 * Why in-process, when riscv/tools/bench/framebin_ab.sh already exists: that script
 * compares per-frame [fbhash] digests between two whole-engine QEMU runs, and
 * that comparison cannot work. Frame content there is a function of WALL CLOCK,
 * not frame index -- com_fixedTic fixes how many usercmds run per frame but
 * latchedTicNumber is still com_ticNumber, which advances with real time. Proved
 * by control experiment: the SAME binary run twice diverges from frame 6 (13 of
 * 19 common frames differed), so the script's "FAIL" carries no information
 * about FrameBin at all. Handover 20 §3.3's "6 identical, frame 6 differs" is
 * that same baseline noise.
 *
 * Here there is no clock and no engine: one process, one scene, two modes,
 * exact comparison. A difference is unambiguously FrameBin.
 *
 * The scene deliberately exercises what binning can reorder or drop:
 *   - many overlapping draws, so per-tile replay order matters
 *   - draws that straddle tile boundaries (binning splits them)
 *   - a mid-scene clear (recorded into bins, must not wipe earlier tiles)
 *   - depth testing (per-tile depth must match global depth)
 *   - blending, which is order-DEPENDENT: any reorder shows up immediately
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#  include "dos/boot/runtime.h"
#  define ENTRY int kmain(void)
#else
#  include <stdio.h>
#  include <stdlib.h>
#  define ENTRY int main(void)
#endif
#include <stdint.h>
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"

extern int sgl_framebin_enabled;   /* src/sg_framebin.c: 0 = immediate, 1 = deferred */

/* Deliberately not a multiple of the bin/tile size, so draws straddle tiles.
 * Derived from the tile shape (no longer the lane count, which tiles are no
 * longer tied to) so there are 6+ tile columns, 5+ rows (>= SGL_MT_MIN_ACTIVE_TILES
 * tiles, else the MT scheduler correctly declines to tile) and ragged edges.
 * FBV_W/FBV_H override it, so builds with different SGL_MT_TILE_W/H can render
 * the same frame and compare [framebin-digest] for tile invariance. */
#ifndef FBV_W
#define FBV_W (SGL_MT_TILE_W * 6 + 5)
#endif
#ifndef FBV_H
#define FBV_H (SGL_MT_TILE_H * 5 + 3)
#endif
#define W FBV_W
#define H FBV_H

static const char *VS =
    "attribute vec2 aPos;\n"
    "attribute vec4 aCol;\n"
    "varying vec4 vCol;\n"
    "varying vec4 vUV;\n"
    "uniform vec2 uOfs;\n"
    "void main(){ vCol = aCol; vUV=vec4(aPos,0.0,1.0); gl_Position = vec4(aPos + uOfs, 0.0, 1.0); }\n";

static const char *FS =
    "precision mediump float;\n"
    "varying vec4 vCol;\n"
    "varying vec4 vUV;\n"
    "void main(){ gl_FragColor = vCol+vUV*0.001; }\n";

static GLuint make_prog(void)
{
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint p  = glCreateProgram();
    glShaderSource(vs, 1, &VS, 0); glCompileShader(vs);
    glShaderSource(fs, 1, &FS, 0); glCompileShader(fs);
    glAttachShader(p, vs); glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "aPos");
    glBindAttribLocation(p, 1, "aCol");
    glLinkProgram(p);
    glUseProgram(p);
    return p;
}

/* One quad as two triangles, positions in clip space. */
static void quad(float x0, float y0, float x1, float y1,
                 const float col[4], GLuint prog, float ox, float oy)
{
    float pos[12] = { x0,y0,  x1,y0,  x1,y1,   x0,y0,  x1,y1,  x0,y1 };
    float cols[24];
    int i;
    for (i = 0; i < 6; ++i) {
        cols[i*4+0] = col[0]; cols[i*4+1] = col[1];
        cols[i*4+2] = col[2]; cols[i*4+3] = col[3];
    }
    glUniform2f(glGetUniformLocation(prog, "uOfs"), ox, oy);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, pos);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, cols);
    glEnableVertexAttribArray(1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

/* The scene. Identical calls in both modes -- no time, no randomness. */
static void draw_scene(GLuint prog)
{
    int i;
    glViewport(0, 0, W, H);
    glClearColor(0.10f, 0.12f, 0.15f, 1.0f);
    glClearDepthf(1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /* Opaque overlapping quads, depth-tested. */
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDisable(GL_BLEND);
    for (i = 0; i < 12; ++i) {
        float t = (float)i / 12.0f;
        float c[4] = { t, 1.0f - t, 0.25f + 0.5f * t, 1.0f };
        float s = 0.85f - 0.05f * (float)i;
        quad(-s, -s, s, s, c, prog, -0.30f + 0.05f * (float)i, 0.20f - 0.03f * (float)i);
    }

    /* Mid-scene clear: recorded into the bins, must not erase earlier tiles
     * out of order. This is the case a naive binner gets wrong. */
    glEnable(GL_SCISSOR_TEST);
    glScissor(W / 4, H / 4, W / 2, H / 2);
    glClearColor(0.02f, 0.30f, 0.05f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    /* Order-DEPENDENT blended pass: any replay reorder changes these pixels. */
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    for (i = 0; i < 10; ++i) {
        float t = (float)i / 10.0f;
        float c[4] = { 0.9f - 0.6f * t, 0.2f + 0.7f * t, t, 0.35f };
        float s = 0.30f + 0.06f * (float)i;
        quad(-s, -s, s, s, c, prog, 0.35f - 0.07f * (float)i, -0.25f + 0.05f * (float)i);
    }
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);

    /* Thin slivers that land in only one or two tiles each. */
    for (i = 0; i < 8; ++i) {
        float x = -0.9f + 0.22f * (float)i;
        float c[4] = { 1.0f, 0.85f, 0.1f + 0.1f * (float)i, 1.0f };
        quad(x, -0.95f, x + 0.03f, 0.95f, c, prog, 0.0f, 0.0f);
    }
    glFinish();
}

static const char *TEX_VS =
    "attribute vec2 aPos;\n"
    "attribute vec2 aUV;\n"
    "varying vec2 vUV;\n"
    "void main(){ vUV = aUV; gl_Position = vec4(aPos, 0.0, 1.0); }\n";

static const char *TEX_FS =
    "precision mediump float;\n"
    "varying vec2 vUV;\n"
    "uniform sampler2D uTex;\n"
    "void main(){ gl_FragColor = texture2D(uTex, vUV); }\n";

static GLuint make_tex_prog(void)
{
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint p  = glCreateProgram();
    glShaderSource(vs, 1, &TEX_VS, 0); glCompileShader(vs);
    glShaderSource(fs, 1, &TEX_FS, 0); glCompileShader(fs);
    glAttachShader(p, vs); glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "aPos");
    glBindAttribLocation(p, 1, "aUV");
    glLinkProgram(p);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "uTex"), 0);
    return p;
}

static void tex_quad(float x0, float y0, float x1, float y1, GLuint tex_prog, GLuint tex)
{
    float pos[12] = { x0,y0,  x1,y0,  x1,y1,   x0,y0,  x1,y1,  x0,y1 };
    float uv[12]  = { 0.f,0.f, 1.f,0.f, 1.f,1.f,  0.f,0.f, 1.f,1.f, 0.f,1.f };
    glUseProgram(tex_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, pos);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, uv);
    glEnableVertexAttribArray(1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

/* Mid-frame glCopyTexSubImage2D sub-rect validation: exercises tile-scoped
 * flushing, non-overlapping tiles remaining queued, blended draws over both
 * flushed and unflushed tiles (double-replay detector), Y-flip accuracy,
 * depth copy, empty rect, texture-overwrite hazard, and full-screen copy. */
static void draw_copytex_scene(GLuint prog, GLuint tex_prog,
                               GLuint color_tex, GLuint depth_tex,
                               GLuint full_tex, int w, int h)
{
    const float bg[4]   = { 0.80f, 0.25f, 0.15f, 0.50f };
    const float top[4]  = { 0.10f, 0.70f, 0.90f, 1.00f };
    const float bot[4]  = { 0.95f, 0.85f, 0.10f, 1.00f };
    const float over[4] = { 0.15f, 0.85f, 0.30f, 0.40f };

    glViewport(0, 0, w, h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
    glClearDepthf(1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glUseProgram(prog);
    /* Asymmetric top vs bottom geometry so any GL-Y flip bug fails immediately. */
    quad(-0.95f,  0.05f,  0.95f,  0.95f, top, prog, 0.0f, 0.0f);
    quad(-0.95f, -0.95f,  0.95f, -0.05f, bot, prog, 0.0f, 0.0f);

    /* Full-screen blended pass BEFORE sub-rect copy: any double-replay in the
     * flushed tiles blends this layer twice and immediately diverges. */
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    quad(-1.0f, -1.0f, 1.0f, 1.0f, bg, prog, 0.0f, 0.0f);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);

    /* Scissored mid-scene clear straddling the sub-rect boundary. */
    glEnable(GL_SCISSOR_TEST);
    glScissor(w / 6, h / 5, w / 3, h / 3);
    glClearColor(0.45f, 0.12f, 0.60f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    /* 1. Sub-rect color copy (unaligned to tile boundaries, off-center in Y). */
    int cw = w / 4, ch = h / 4;
    if (cw > 64) cw = 64;
    if (ch > 32) ch = 32;
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, color_tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w / 5 + 3, h / 6 + 2, cw, ch);

    /* 2. Empty rect edge case (must be a no-op). */
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 0, 0);

    /* 3. Disjoint sub-rect depth copy into a separate texture. */
    glBindTexture(GL_TEXTURE_2D, depth_tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (w * 3) / 5, (h * 2) / 3, cw, ch);

    /* 4. Draws AFTER partial flushes: sample color_tex across both flushed and
     * still-queued tiles, then blend across the whole screen. */
    glDisable(GL_DEPTH_TEST);
    tex_quad(-0.85f, -0.20f, 0.15f, 0.85f, tex_prog, color_tex);
    tex_quad( 0.25f, -0.85f, 0.90f, -0.25f, tex_prog, depth_tex);

    glUseProgram(prog);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    quad(-1.0f, -1.0f, 1.0f, 1.0f, over, prog, 0.0f, 0.0f);
    glDisable(GL_BLEND);

    /* 5. Second copy overwriting color_tex while draw #4 (sampling color_tex)
     * may still be queued in non-overlapping tiles: tests overwrite barrier. */
    glBindTexture(GL_TEXTURE_2D, color_tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w / 2, h / 2, cw, ch);
    tex_quad(-0.20f, -0.90f, 0.45f, -0.15f, tex_prog, color_tex);

    /* 6. Full-screen copy followed by one more quad sampling it. */
    glBindTexture(GL_TEXTURE_2D, full_tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
    tex_quad(0.45f, 0.35f, 0.95f, 0.90f, tex_prog, full_tex);

    glUseProgram(prog);
    glFinish();
}

/* Exercise cached facing with distinct front/back stencil effects. Enough
 * references and tiles are submitted to force the tiled replay admission gate. */
static void draw_facing_scene(GLuint prog, int cull, int ccw, int w, int h)
{
    const float col[4]={.3f,.6f,.9f,1.f};
    glViewport(0,0,w,h);
    glDisable(GL_SCISSOR_TEST); glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST);
    glClearStencil(100); glClearColor(0,0,0,1);
    glStencilMask(255);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
    glFrontFace(ccw?GL_CCW:GL_CW);
    if (cull) { glEnable(GL_CULL_FACE); glCullFace(cull==1?GL_BACK:cull==2?GL_FRONT:GL_FRONT_AND_BACK); }
    else glDisable(GL_CULL_FACE);
    glEnable(GL_STENCIL_TEST); glStencilFunc(GL_ALWAYS,0,255);
    glStencilOpSeparate(GL_FRONT,GL_KEEP,GL_KEEP,GL_INCR_WRAP);
    glStencilOpSeparate(GL_BACK,GL_KEEP,GL_KEEP,GL_DECR_WRAP);
    for (int i=0;i<48;++i) {
        /* Unequal winding counts prevent front/back swaps from cancelling. */
        float left=i%3?-.98f:.98f, right=-left;
        quad(left,-.98f,right,.98f,col,prog,0,0);
    }
    glFinish();
    glDisable(GL_STENCIL_TEST); glDisable(GL_CULL_FACE); glFrontFace(GL_CCW);
}

/* Exercise per-tile stencil summary early reject and all-pass:
 *  - Doom 3 shadow pattern: clear 128, INCR left half, light with GEQUAL 128
 *  - Zero-based pattern: clear 0, INCR top half, EQUAL 0 and NOTEQUAL 0 passes
 *  - Scissored partial clear + partial write-mask fallback */
static void draw_shadow_stencil_scene(GLuint prog, int w, int h)
{
    const float red[4]   = { .45f, .10f, .05f, 1.f };
    const float green[4] = { .05f, .40f, .10f, 1.f };
    const float blue[4]  = { .10f, .15f, .50f, 1.f };
    glViewport(0, 0, w, h);
    glDisable(GL_SCISSOR_TEST); glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE);
    glClearColor(.05f, .05f, .05f, 1.f);
    glClearStencil(128);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilMask(255);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    /* Pass 1: Doom 3 shadow volumes (clear 128, INCR left half -> 129, GEQUAL 128). */
    glEnable(GL_STENCIL_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glStencilFunc(GL_ALWAYS, 1, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    quad(-1.f, -1.f, 0.03f, 1.f, red, prog, 0, 0);   /* fully shadows left tiles, straddles mid */

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
    glStencilFunc(GL_GEQUAL, 128, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    for (int i = 0; i < 6; ++i)
        quad(-0.98f, -0.98f, 0.98f, 0.98f, red, prog, 0, 0);

    /* Pass 2: zero-based stencil (clear 0, INCR top half, EQUAL 0 then NOTEQUAL 0). */
    glClearStencil(0);
    glClear(GL_STENCIL_BUFFER_BIT);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glStencilFunc(GL_ALWAYS, 1, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    quad(-1.f, 0.05f, 1.f, 1.f, green, prog, 0, 0);

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 0, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    quad(-0.95f, -0.95f, 0.95f, 0.95f, green, prog, 0, 0);

    /* Pass 3: scissored partial clear + partial write-mask -> must stay conservative. */
    glEnable(GL_SCISSOR_TEST);
    glScissor(w / 5, h / 5, w / 3, h / 3);
    glStencilMask(0x0F);
    glClearStencil(0x05);
    glClear(GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glStencilMask(255);

    glStencilFunc(GL_NOTEQUAL, 0, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    quad(-0.95f, -0.95f, 0.95f, 0.95f, blue, prog, 0, 0);

    glFinish();
    glDisable(GL_BLEND); glDisable(GL_STENCIL_TEST);
}

static const char *ZVS =
    "attribute vec3 aPos;\n"
    "attribute vec4 aCol;\n"
    "varying vec4 vCol;\n"
    "void main(){ vCol = aCol; gl_Position = vec4(aPos, 1.0); }\n";

static const char *ZFS =
    "precision mediump float;\n"
    "varying vec4 vCol;\n"
    "void main(){ gl_FragColor = vCol; }\n";

static GLuint make_z_prog(void)
{
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint p  = glCreateProgram();
    glShaderSource(vs, 1, &ZVS, 0); glCompileShader(vs);
    glShaderSource(fs, 1, &ZFS, 0); glCompileShader(fs);
    glAttachShader(p, vs); glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "aPos");
    glBindAttribLocation(p, 1, "aCol");
    glLinkProgram(p);
    return p;
}

/* Quad with NDC depth z0 on left edge and z1 on right edge (window z = 0.5*ndc + 0.5). */
static void quad_z(float x0, float y0, float x1, float y1,
                   float z0, float z1, const float col[4])
{
    float pos[18] = {
        x0,y0,z0,  x1,y0,z1,  x1,y1,z1,
        x0,y0,z0,  x1,y1,z1,  x0,y1,z0
    };
    float cols[24];
    for (int i = 0; i < 6; ++i) {
        cols[i*4+0] = col[0]; cols[i*4+1] = col[1];
        cols[i*4+2] = col[2]; cols[i*4+3] = col[3];
    }
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, pos);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, cols);
    glEnableVertexAttribArray(1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

/* Exercise all 4 per-tile depth [zmin, zmax] fast paths:
 *  1. Depth prepass reject (LESS/LEQUAL occluded tiles)
 *  2. Shadow volumes Z-fail front skip / behind z_always_fail / mixed + Z-pass
 *  3. GL_EQUAL lighting reject and exact match (flat + sloped)
 *  4. GL_EXT_depth_bounds_test reject, all-pass, mixed, and scissored depth clear */
static void draw_ztile_scene(GLuint zprog, int w, int h)
{
    const float c_base[4]  = { .15f, .15f, .15f, 1.f };
    const float c_red[4]   = { .35f, .05f, .05f, 1.f };
    const float c_green[4] = { .05f, .35f, .05f, 1.f };
    const float c_blue[4]  = { .05f, .08f, .38f, 1.f };
    const float c_yel[4]   = { .25f, .25f, .04f, 1.f };

    glUseProgram(zprog);
    glViewport(0, 0, w, h);
    glDisable(GL_SCISSOR_TEST); glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST); glDisable(GL_BLEND);
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(255);
    glClearColor(.04f, .05f, .06f, 1.f);
    glClearDepthf(1.0f);
    glClearStencil(128);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    /* 1. Depth prepass: left half flat win_z=0.2 (ndc=-0.6), right half sloped win_z in [0.4, 0.7] (ndc -0.2..+0.4). */
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    quad_z(-1.f, -1.f,  0.03f, 1.f, -0.6f, -0.6f, c_base);
    quad_z(-0.03f, -1.f, 1.f,  1.f, -0.2f,  0.4f, c_base);

    /* Depth-only occluded passes (cmask=0, LESS): tests depth-prepass O(1) reject. */
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthFunc(GL_LESS);
    quad_z(-1.f, -1.f, 1.f, 1.f,  0.0f,  0.0f, c_base); /* win_z=0.5: rejected on left, partial on right */
    quad_z(-1.f, -1.f, 1.f, 1.f,  0.8f,  0.8f, c_base); /* win_z=0.9: rejected everywhere */

    /* 2. Shadow volume Z-fail (cmask=0, depth_write=0, LESS, zfail=INCR_WRAP, zpass=KEEP). */
    glDepthMask(GL_FALSE);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 128, 255);
    glStencilOp(GL_KEEP, GL_INCR_WRAP, GL_KEEP);
    quad_z(-1.f, -1.f, 1.f, 1.f, -0.8f, -0.8f, c_red);  /* win_z=0.1: all-in-front -> O(1) skip */
    quad_z(-1.f, -1.f, 1.f, 1.f,  0.7f,  0.7f, c_red);  /* win_z=0.85: all-behind -> z_always_fail */
    quad_z(-1.f, -1.f, 1.f, 1.f, -0.7f,  0.3f, c_red);  /* win_z in [0.15,0.65]: mixed across tiles */

    /* Z-pass shadow volume (LEQUAL, zfail=KEEP, zpass=DECR_WRAP). */
    glDepthFunc(GL_LEQUAL);
    glStencilOp(GL_KEEP, GL_KEEP, GL_DECR_WRAP);
    quad_z(-1.f, -1.f, 1.f, 1.f,  0.75f, 0.75f, c_red); /* win_z=0.875: all-behind -> O(1) skip */
    quad_z(-1.f, -1.f, 1.f, 1.f, -0.85f,-0.85f, c_red); /* win_z=0.075: all-in-front -> z_always_pass */

    /* 3. GL_EQUAL lighting passes (additive blend, depth_write=0, stencil GEQUAL 128). */
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
    glDepthFunc(GL_EQUAL);
    glStencilFunc(GL_GEQUAL, 128, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    quad_z(-1.f, -1.f,  1.f, 1.f, -0.6f, -0.6f, c_red);   /* matches left half (win_z=0.2), rejects right */
    quad_z(-1.f, -1.f,  1.f, 1.f,  0.8f,  0.8f, c_red);   /* win_z=0.9: rejects all tiles */
    quad_z(-0.03f,-1.f, 1.f, 1.f, -0.2f,  0.4f, c_green); /* matches sloped right half */

    /* 4. GL_EXT_depth_bounds_test: reject, all-pass, mixed, and scissored depth clear. */
    glDisable(GL_STENCIL_TEST);
    glDepthFunc(GL_ALWAYS);
    glEnable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDepthBoundsEXT(0.80f, 0.95f);
    quad_z(-1.f, -1.f, 1.f, 1.f, 0.0f, 0.0f, c_blue);  /* outside [0.2, 0.5] -> O(1) reject */
    glDepthBoundsEXT(0.05f, 0.30f);
    quad_z(-1.f, -1.f, 1.f, 1.f, 0.0f, 0.0f, c_blue);  /* all-pass left, reject right, mixed mid */
    glDepthBoundsEXT(0.05f, 0.95f);
    quad_z(-1.f, -1.f, 1.f, 1.f, 0.0f, 0.0f, c_yel);   /* all-pass everywhere */

    /* Scissored partial depth clear -> must invalidate touched tiles and lazy-rescan. */
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(w / 5, h / 5, w / 3, h / 3);
    glDepthMask(GL_TRUE);
    glClearDepthf(0.88f);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glDepthMask(GL_FALSE);

    glEnable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDepthBoundsEXT(0.85f, 0.92f);
    quad_z(-1.f, -1.f, 1.f, 1.f, 0.0f, 0.0f, c_green); /* hits only the scissored clear region */

    glFinish();
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDisable(GL_BLEND); glDisable(GL_STENCIL_TEST); glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
}

/* Stress sub-tile Hi-Stencil (16-px spans) and Hi-Z (16x4 blocks) inside MIXED
 * 64x16 tiles where whole-tile stile/ztile cannot reject (every tile has a thin
 * lit/far sliver while ~75-85% of each tile is shadowed or occluded). */
static void draw_subhi_mixed_scene(GLuint zprog, int w, int h, int light_passes)
{
    const float c_base[4]  = { .12f, .12f, .14f, 1.f };
    const float c_lit[4]   = { .04f, .07f, .03f, 1.f };
    const float c_lit2[4]  = { .03f, .02f, .06f, 1.f };
    const float c_vol[4]   = { .20f, .10f, .10f, 1.f };

    glUseProgram(zprog);
    glViewport(0, 0, w, h);
    glDisable(GL_SCISSOR_TEST); glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST); glDisable(GL_BLEND);
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(255);
    glClearColor(.03f, .04f, .05f, 1.f);
    glClearDepthf(1.0f);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    /* Depth prepass: lay down a near wall (win_z=0.2, ndc=-0.6) over 75% of
     * each 64x16 tile, leaving 16-px strips at far z=0.9 (ndc=0.8) so every
     * 64x16 tile has mixed [0.2, 0.9] depth. */
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    quad_z(-1.f, -1.f, 1.f, 1.f, 0.8f, 0.8f, c_base);
    int tiles_x = (w + 63) / 64;
    for (int tx = 0; tx < tiles_x; ++tx) {
        float x0 = -1.f + 2.f * (float)(tx * 64) / (float)w;
        float x1 = -1.f + 2.f * (float)(tx * 64 + 48) / (float)w;
        if (x1 > 1.f) x1 = 1.f;
        quad_z(x0, -1.f, x1, 1.f, -0.6f, -0.6f, c_base);
    }

    /* Shadow volumes (mask=0): shadow 52 of every 64 pixels in every tile
     * (stencil 0 -> 1) so every tile is mixed lit/shadowed and coarse stile
     * returns 2, while sub-tile Hi-Stencil skips 75%+ of spans in O(1). */
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_FALSE);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 1, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    glDepthFunc(GL_ALWAYS);
    for (int tx = 0; tx < tiles_x; ++tx) {
        float x0 = -1.f + 2.f * (float)(tx * 64 + 12) / (float)w;
        float x1 = -1.f + 2.f * (float)(tx * 64 + 64) / (float)w;
        if (x1 > 1.f) x1 = 1.f;
        quad_z(x0, -1.f, x1, 1.f, 0.0f, 0.0f, c_vol);
    }

    /* Mask=0 Z-fail shadow volume quads at win_z=0.5 (ndc=0.0): behind the
     * near 48-px blocks (z=0.2) and in front of the far 16-px blocks (z=0.9),
     * plus occluded depth-only quads (LESS, zfail=KEEP) at win_z=0.5. */
    glDepthFunc(GL_LESS);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    for (int i = 0; i < light_passes; ++i)
        quad_z(-1.f, -1.f, 1.f, 1.f, 0.0f, 0.0f, c_vol);

    /* Interaction passes (additive blend, stencil EQUAL 0, depth LEQUAL):
     * 81% of pixels in every tile are shadowed, plus 75% occluded at z=0.5. */
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
    glStencilFunc(GL_EQUAL, 0, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glDepthFunc(GL_LEQUAL);
    for (int i = 0; i < light_passes; ++i)
        quad_z(-1.f, -1.f, 1.f, 1.f, -0.6f, -0.6f, c_lit);

    /* Scissored partial stencil & depth clear mid-pass to verify invalidation. */
    glEnable(GL_SCISSOR_TEST);
    glScissor(w / 4, h / 4, w / 2, h / 2);
    glDepthMask(GL_TRUE);
    glClearDepthf(0.5f);
    glClearStencil(0);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glDepthMask(GL_FALSE);

    /* Post-clear lighting with NOTEQUAL 0 and depth bounds. */
    glEnable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDepthBoundsEXT(0.40f, 0.60f);
    glStencilFunc(GL_EQUAL, 0, 255);
    quad_z(-1.f, -1.f, 1.f, 1.f, -0.2f, -0.2f, c_lit2);

    glFinish();
    glDisable(GL_DEPTH_BOUNDS_TEST_EXT);
    glDisable(GL_BLEND); glDisable(GL_STENCIL_TEST); glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
}

ENTRY
{
    sgl_framebuffer *fb;
    GLuint prog;
    uint32_t *imm;
    size_t n = (size_t)W * (size_t)H, i;
    int diffs = 0, first = -1;

#ifdef FBV_ASYNC_ITEMS
    /* Stress the overlapped (async) partial flushes: kick one every few
     * triangles so batches are constantly in flight while recording. */
    { extern int sgl_framebin_async, sgl_framebin_async_items;
      sgl_framebin_async = 1; sgl_framebin_async_items = FBV_ASYNC_ITEMS;
      printf("[framebin] async partial flushes every %d triangles\n", FBV_ASYNC_ITEMS); }
#endif
    fb = sgl_fb_create(W, H);
    if (!fb) { printf("[framebin] fb alloc failed\n"); return 1; }
    sglMakeCurrent(fb);
    prog = make_prog();

    /* ---- pass 1: immediate ---- */
    sgl_framebin_enabled = 0;
    draw_scene(prog);

    imm = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!imm) { printf("[framebin] copy alloc failed\n"); return 1; }
    for (i = 0; i < n; ++i) imm[i] = fb->color[i];

    /* ---- pass 2: deferred (FrameBin) ---- */
    sgl_framebin_enabled = 1;
    extern volatile unsigned long sgl_dbg_mt_engaged;
    unsigned long scene_engaged=sgl_dbg_mt_engaged;
    draw_scene(prog);
#if defined(SGL_BAREMETAL)
    if(scene_engaged==sgl_dbg_mt_engaged) {
        puts("[framebin] FAIL scene did not exercise tiled replay");return 1;
    }
#else
    (void)scene_engaged;
#endif

    for (i = 0; i < n; ++i) {
        if (fb->color[i] != imm[i]) {
            if (first < 0) first = (int)i;
            ++diffs;
        }
    }

    {
        /* Digest of the binned frame, tagged with the tile shape, so builds with
         * different SGL_MT_TILE_W/H can be compared for tile invariance. */
        uint32_t h = 2166136261u;
        for (i = 0; i < n; ++i) { h ^= fb->color[i]; h *= 16777619u; }
        printf("[framebin-digest] tile=%dx%d lanes=%d fnv1a=%08x\n",
               (int)SGL_MT_TILE_W, (int)SGL_MT_TILE_H, (int)SGL_SIMT_LANES, (unsigned)h);
    }
    if (diffs == 0) {
        printf("[framebin] %dx%d  30 draws + mid-scene scissored clear + blend"
               "  immediate vs deferred: PASS (bit-exact)\n", W, H);
    } else {
        printf("[framebin] %dx%d  MISMATCH: %d of %zu pixels differ, first at "
               "(%d,%d) imm=%08x bin=%08x\n", W, H, diffs, n,
               first % W, first / W,
               (unsigned)imm[first], (unsigned)fb->color[first]);
    }

    {
        extern int sgl_framebin_state_reuse;
        float *depth=(float *)malloc(n*sizeof(float));
        unsigned char *stencil=(unsigned char *)malloc(n);
        if(!depth||!stencil){puts("[framebin] FAIL state allocation");return 1;}
        for(i=0;i<n;++i){depth[i]=fb->depth[i];stencil[i]=fb->stencil[i];}
        sgl_framebin_state_reuse=1;draw_scene(prog);sgl_framebin_state_reuse=0;
        int bad=0;
        for(i=0;i<n;++i)if(imm[i]!=fb->color[i]||depth[i]!=fb->depth[i]||stencil[i]!=fb->stencil[i])++bad;
        printf("[framebin-state] %s differences=%d\n",bad?"FAIL":"PASS",bad);
        diffs+=bad;free(depth);free(stencil);
    }

    /* Self-check: the comparison must be able to FAIL. Corrupt one pixel of the
     * saved copy and re-run the compare -- if that still reports equal, the
     * gate is measuring nothing (handover 20 §9: confirm a check can fail). */
    imm[n / 2] ^= 0x00ff00ffu;
    {
        int d2 = 0;
        for (i = 0; i < n; ++i) if (fb->color[i] != imm[i]) ++d2;
        printf("[framebin] self-check (1 pixel deliberately corrupted): "
               "%s (%d diff%s)\n",
               d2 == diffs + 1 ? "comparator DETECTS it, OK" : "BROKEN COMPARATOR",
               d2, d2 == 1 ? "" : "s");
    }

    /* Validate tile-scoped glCopyTexSubImage2D partial flushes against immediate mode. */
    {
        GLuint tex_prog = make_tex_prog();
        GLuint ctex = 0, dtex = 0, ftex = 0;
        int cw = W / 4, ch = H / 4;
        if (cw > 64) cw = 64;
        if (ch > 32) ch = 32;
        glGenTextures(1, &ctex);
        glBindTexture(GL_TEXTURE_2D, ctex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, cw, ch, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        glGenTextures(1, &dtex);
        glBindTexture(GL_TEXTURE_2D, dtex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, cw, ch, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_BYTE, NULL);

        glGenTextures(1, &ftex);
        glBindTexture(GL_TEXTURE_2D, ftex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        uint32_t *imm_col = (uint32_t *)malloc(n * sizeof(uint32_t));
        float *imm_depth = (float *)malloc(n * sizeof(float));
        unsigned char *imm_st = (unsigned char *)malloc(n);
        if (!imm_col || !imm_depth || !imm_st) { puts("[framebin] FAIL copytex alloc"); return 1; }

        sgl_framebin_enabled = 0;
        draw_copytex_scene(prog, tex_prog, ctex, dtex, ftex, W, H);
        for (i = 0; i < n; ++i) {
            imm_col[i] = fb->color[i];
            imm_depth[i] = fb->depth[i];
            imm_st[i] = fb->stencil[i];
        }

        extern volatile unsigned long sgl_dbg_fb_rect_flushes, sgl_dbg_fb_rect_tiles;
        unsigned long rf0 = sgl_dbg_fb_rect_flushes;
        unsigned long rt0 = sgl_dbg_fb_rect_tiles;
        sgl_framebin_enabled = 1;
        draw_copytex_scene(prog, tex_prog, ctex, dtex, ftex, W, H);

        int cbad = 0;
        for (i = 0; i < n; ++i)
            if (imm_col[i] != fb->color[i] || imm_depth[i] != fb->depth[i] ||
                imm_st[i] != fb->stencil[i]) ++cbad;
        unsigned long rf = sgl_dbg_fb_rect_flushes - rf0;
        unsigned long rt = sgl_dbg_fb_rect_tiles - rt0;
#if defined(SGL_BAREMETAL)
        int total_tiles = ((W + SGL_MT_TILE_W - 1) / SGL_MT_TILE_W) *
                          ((H + SGL_MT_TILE_H - 1) / SGL_MT_TILE_H);
        if (rf < 2 || rt >= (unsigned long)(total_tiles * 2)) {
            printf("[framebin-copytex] FAIL rect flush did not scope tiles (flushes=%lu tiles=%lu total_screen=%d)\n",
                   rf, rt, total_tiles);
            ++cbad;
        }
#endif
        printf("[framebin-copytex] %s differences=%d rect_flushes=%lu rect_tiles=%lu\n",
               cbad ? "FAIL" : "PASS", cbad, rf, rt);
        diffs += cbad;
        free(imm_col); free(imm_depth); free(imm_st);
        glDeleteTextures(1, &ctex);
        glDeleteTextures(1, &dtex);
        glDeleteTextures(1, &ftex);
        glUseProgram(prog);
    }

    /* Check the facing cache with identical partitions, then compare against
     * immediate replay as well to catch coverage or two-sided stencil drift. */
    free(imm); sgl_fb_destroy(fb);
    int fw=W, fh=H;   /* tile-derived: must hold >= SGL_MT_MIN_ACTIVE_TILES tiles */
    fb=sgl_fb_create(fw,fh); n=(size_t)fw*fh;
    if (!fb) { puts("[framebin] FAIL facing framebuffer"); return 1; }
    sglMakeCurrent(fb);
    imm=(uint32_t *)malloc(n*sizeof(uint32_t));
    unsigned char *saved_stencil=(unsigned char *)malloc(n);
    if (!saved_stencil||!imm) { puts("[framebin] FAIL facing allocation"); return 1; }
    extern int sgl_framebin_facing_cache, sgl_framebin_setup_cache;
    extern int sgl_framebin_worker_cache,sgl_fragment_cross_triangles,sgl_fragment_fill_rows;
    extern int sgl_framebin_state_reuse;
    for (int cull=0;cull<4;++cull) for (int ccw=0;ccw<2;++ccw) {
        sgl_framebin_enabled=1; sgl_framebin_facing_cache=0; sgl_framebin_setup_cache=0;
        sgl_framebin_worker_cache=sgl_fragment_cross_triangles=sgl_fragment_fill_rows=0;
        sgl_framebin_state_reuse=0;
        draw_facing_scene(prog,cull,ccw,fw,fh);
        for (i=0;i<n;++i) { imm[i]=fb->color[i]; saved_stencil[i]=fb->stencil[i]; }
        extern volatile unsigned long sgl_dbg_mt_engaged;
        unsigned long engaged=sgl_dbg_mt_engaged;
        sgl_framebin_facing_cache=1; sgl_framebin_setup_cache=1;
        draw_facing_scene(prog,cull,ccw,fw,fh);
        int bad=0;
        for (i=0;i<n;++i) if (imm[i]!=fb->color[i] || saved_stencil[i]!=fb->stencil[i]) ++bad;
#if defined(SGL_BAREMETAL)
        if (cull!=3 && sgl_dbg_mt_engaged==engaged) ++bad;
#else
        (void)engaged;
#endif
        sgl_framebin_enabled=0; draw_facing_scene(prog,cull,ccw,fw,fh);
        for (i=0;i<n;++i) if (imm[i]!=fb->color[i] || saved_stencil[i]!=fb->stencil[i]) ++bad;
        printf("[framebin-facing] cull=%d ccw=%d %s differences=%d\n",cull,ccw,bad?"FAIL":"PASS",bad);
        diffs+=bad;
        for(int variant=0;variant<6;++variant) {
            sgl_framebin_enabled=1;sgl_framebin_setup_cache=variant==3||variant==4?2:0;
            sgl_framebin_worker_cache=variant==0||variant==2;
            sgl_fragment_cross_triangles=sgl_fragment_fill_rows=variant==1||variant==2||variant==4;
            sgl_framebin_state_reuse=variant==5;
            draw_facing_scene(prog,cull,ccw,fw,fh);
            int err=0;
            for(i=0;i<n;++i)if(imm[i]!=fb->color[i]||saved_stencil[i]!=fb->stencil[i])++err;
            printf("[framebin-reuse] cull=%d ccw=%d variant=%d %s differences=%d\n",cull,ccw,variant,err?"FAIL":"PASS",err);
            diffs+=err;
        }
    }
    sgl_framebin_worker_cache=sgl_fragment_cross_triangles=sgl_fragment_fill_rows=0;
    sgl_framebin_state_reuse=0;
    {
        extern int sgl_stencil_tiles_enabled;
        sgl_framebin_enabled = 0; sgl_stencil_tiles_enabled = 0;
        draw_shadow_stencil_scene(prog, fw, fh);
        for (i = 0; i < n; ++i) { imm[i] = fb->color[i]; saved_stencil[i] = fb->stencil[i]; }
        int sbad = 0;
        for (int def = 0; def < 2; ++def) {
            sgl_framebin_enabled = def; sgl_stencil_tiles_enabled = 1;
            draw_shadow_stencil_scene(prog, fw, fh);
            for (i = 0; i < n; ++i)
                if (imm[i] != fb->color[i] || saved_stencil[i] != fb->stencil[i]) ++sbad;
        }
        printf("[framebin-stile] %s differences=%d\n", sbad ? "FAIL" : "PASS", sbad);
        diffs += sbad;
    }
    {
        extern int sgl_depth_tiles_enabled, sgl_depth_plane_linear;
        GLuint zprog = make_z_prog();
        float *saved_depth = (float *)malloc(n * sizeof(float));
        if (!saved_depth) { puts("[framebin] FAIL ztile depth alloc"); return 1; }
        sgl_framebin_enabled = 0; sgl_depth_tiles_enabled = 0; sgl_depth_plane_linear = 0;
        draw_ztile_scene(zprog, fw, fh);
        for (i = 0; i < n; ++i) {
            imm[i] = fb->color[i];
            saved_depth[i] = fb->depth[i];
            saved_stencil[i] = fb->stencil[i];
        }
        int zbad = 0;
        sgl_depth_plane_linear = 1;
        for (int def = 0; def < 2; ++def) {
            sgl_framebin_enabled = def; sgl_depth_tiles_enabled = 1;
            draw_ztile_scene(zprog, fw, fh);
            for (i = 0; i < n; ++i)
                if (imm[i] != fb->color[i] || saved_depth[i] != fb->depth[i] ||
                    saved_stencil[i] != fb->stencil[i]) ++zbad;
        }
        printf("[framebin-ztile] %s differences=%d\n", zbad ? "FAIL" : "PASS", zbad);
        diffs += zbad;
        {
            extern int sgl_subhi_enabled;
            int saved_subhi = sgl_subhi_enabled;
            sgl_framebin_enabled = 0; sgl_subhi_enabled = 0;
            draw_subhi_mixed_scene(zprog, fw, fh, 6);
            for (i = 0; i < n; ++i) {
                imm[i] = fb->color[i];
                saved_depth[i] = fb->depth[i];
                saved_stencil[i] = fb->stencil[i];
            }
            int shbad = 0;
            for (int mode = 0; mode < 2; ++mode) {
                sgl_framebin_enabled = 1; sgl_subhi_enabled = mode;
                draw_subhi_mixed_scene(zprog, fw, fh, 6);
                for (i = 0; i < n; ++i)
                    if (imm[i] != fb->color[i] || saved_depth[i] != fb->depth[i] ||
                        saved_stencil[i] != fb->stencil[i]) ++shbad;
            }
            printf("[framebin-subhi] %s differences=%d\n", shbad ? "FAIL" : "PASS", shbad);
            diffs += shbad;
#if defined(SGL_BAREMETAL) && !defined(SGL_VALIDATE_ONLY)
            sgl_framebin_enabled = 1;
            uint64_t t_off = 0, t_on = 0;
            for (int r = 0; r < 3; ++r) {
                for (int turn = 0; turn < 2; ++turn) {
                    int on = turn ^ (r & 1);
                    sgl_subhi_enabled = on;
                    uint64_t t0 = timer_ticks();
                    sg_frame_reset();
                    draw_subhi_mixed_scene(zprog, fw, fh, 16);
                    uint64_t dt = timer_ticks() - t0;
                    if (on) t_on += dt; else t_off += dt;
                }
            }
            printf("[framebin-subhi-perf] off=%llu on=%llu\n",
                   (unsigned long long)t_off, (unsigned long long)t_on);
#endif
            sgl_subhi_enabled = saved_subhi;
        }
        free(saved_depth);
        glUseProgram(prog);
    }
    {
        extern int sgl_affine_interp, sgl_interp_anchored, sgl_blend_alpha_swar;
        int saved_aff = sgl_affine_interp, saved_anc = sgl_interp_anchored;
        int saved_swar = sgl_blend_alpha_swar;
        sgl_framebin_enabled = 1;
        /* Legacy perspective + float blend baseline (must match persp_fnv1a=d28d439d bit-exact). */
        sgl_affine_interp = 0; sgl_interp_anchored = 0; sgl_blend_alpha_swar = 0;
        draw_scene(prog);
        uint32_t h0 = 2166136261u;
        for (i = 0; i < n; ++i) { imm[i] = fb->color[i]; h0 ^= imm[i]; h0 *= 16777619u; }
        /* Anchored perspective + constant-varying detection vs legacy perspective. */
        sgl_interp_anchored = 1; draw_scene(prog);
        int amaxd = 0, aover1 = 0, andiff = 0;
        for (i = 0; i < n; ++i) {
            if (imm[i] == fb->color[i]) continue;
            ++andiff;
            for (int c = 0; c < 4; ++c) {
                int a = (int)((imm[i] >> (c * 8)) & 0xFFu);
                int b = (int)((fb->color[i] >> (c * 8)) & 0xFFu);
                int d = a > b ? a - b : b - a;
                if (d > amaxd) amaxd = d;
                if (d > 1) ++aover1;
            }
        }
        printf("[framebin-anchored] %s persp_fnv1a=%08x ndiff=%d maxdiff=%d over1=%d\n",
               aover1 ? "FAIL" : "PASS", (unsigned)h0, andiff, amaxd, aover1);
        diffs += aover1;
        /* Affine vs legacy perspective. */
        sgl_affine_interp = 1; draw_scene(prog);
        int maxd = 0, over1 = 0, ndiff = 0;
        for (i = 0; i < n; ++i) {
            if (imm[i] == fb->color[i]) continue;
            ++ndiff;
            for (int c = 0; c < 4; ++c) {
                int a = (int)((imm[i] >> (c * 8)) & 0xFFu);
                int b = (int)((fb->color[i] >> (c * 8)) & 0xFFu);
                int d = a > b ? a - b : b - a;
                if (d > maxd) maxd = d;
                if (d > 1) ++over1;
            }
        }
        printf("[framebin-affine] %s persp_fnv1a=%08x ndiff=%d maxdiff=%d over1=%d\n",
               over1 ? "FAIL" : "PASS", (unsigned)h0, ndiff, maxd, over1);
        diffs += over1;
        sgl_blend_alpha_swar = saved_swar;

        /* Perspective triangle with unequal vertex W (non-affine): verify
         * anchored immediate == deferred (0 diffs) and <= 1 LSB vs legacy. */
        static const char *PVS =
            "attribute vec4 aPos;\n"
            "attribute vec4 aCol;\n"
            "varying vec4 vCol;\n"
            "varying vec4 vUV;\n"
            "void main(){ vCol = aCol; vUV = vec4(aPos.xy * 0.5 + 0.5, 0.25, 1.0); gl_Position = aPos; }\n";
        static const char *PFS =
            "precision mediump float;\n"
            "varying vec4 vCol;\n"
            "varying vec4 vUV;\n"
            "void main(){ gl_FragColor = vec4(vCol.rgb * (0.4 + 0.6 * vUV.x), vCol.a); }\n";
        GLuint pvs = glCreateShader(GL_VERTEX_SHADER), pfs = glCreateShader(GL_FRAGMENT_SHADER);
        GLuint pprog = glCreateProgram();
        glShaderSource(pvs, 1, &PVS, 0); glCompileShader(pvs);
        glShaderSource(pfs, 1, &PFS, 0); glCompileShader(pfs);
        glAttachShader(pprog, pvs); glAttachShader(pprog, pfs);
        glBindAttribLocation(pprog, 0, "aPos");
        glBindAttribLocation(pprog, 1, "aCol");
        glLinkProgram(pprog);
        glUseProgram(pprog);
        /* Two perspective triangles: first has constant vCol, second has varying vCol. */
        float ppos[24] = {
            -0.9f, -0.9f, 0.0f, 1.0f,   1.8f, -1.8f, 0.2f, 2.0f,   2.2f,  2.2f, 0.5f, 2.5f,
            -0.9f, -0.9f, 0.0f, 1.0f,   2.2f,  2.2f, 0.5f, 2.5f,  -1.3f,  1.3f, 0.3f, 1.5f
        };
        float pcol[24] = {
            0.8f, 0.5f, 0.3f, 1.0f,  0.8f, 0.5f, 0.3f, 1.0f,  0.8f, 0.5f, 0.3f, 1.0f,
            0.2f, 0.9f, 0.4f, 1.0f,  0.9f, 0.2f, 0.7f, 1.0f,  0.3f, 0.4f, 0.95f, 1.0f
        };
        glViewport(0, 0, fw, fh);
        glDisable(GL_SCISSOR_TEST); glDisable(GL_BLEND); glDisable(GL_STENCIL_TEST);
        glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, ppos); glEnableVertexAttribArray(0);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, pcol); glEnableVertexAttribArray(1);
        /* Legacy reference */
        sgl_interp_anchored = 0; sgl_framebin_enabled = 1;
        glClearColor(0.05f, 0.05f, 0.05f, 1.0f); glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6); glFinish();
        for (i = 0; i < n; ++i) imm[i] = fb->color[i];
        /* Anchored immediate */
        sgl_interp_anchored = 1; sgl_framebin_enabled = 0;
        glClear(GL_COLOR_BUFFER_BIT); glDrawArrays(GL_TRIANGLES, 0, 6); glFinish();
        uint32_t *anc_imm = (uint32_t *)malloc(n * sizeof(uint32_t));
        int pmaxd = 0, pover1 = 0, pimm_diff = 0;
        if (!anc_imm) { puts("[framebin] FAIL persp alloc"); return 1; }
        for (i = 0; i < n; ++i) {
            anc_imm[i] = fb->color[i];
            for (int c = 0; c < 4; ++c) {
                int a = (int)((imm[i] >> (c * 8)) & 0xFFu);
                int b = (int)((anc_imm[i] >> (c * 8)) & 0xFFu);
                int d = a > b ? a - b : b - a;
                if (d > pmaxd) pmaxd = d;
                if (d > 1) ++pover1;
            }
        }
        /* Anchored deferred must match anchored immediate bit-exact. */
        sgl_framebin_enabled = 1;
        glClear(GL_COLOR_BUFFER_BIT); glDrawArrays(GL_TRIANGLES, 0, 6); glFinish();
        for (i = 0; i < n; ++i) if (anc_imm[i] != fb->color[i]) ++pimm_diff;
        printf("[framebin-persp-w] %s imm_vs_def=%d maxdiff_vs_legacy=%d over1=%d\n",
               (pover1 || pimm_diff) ? "FAIL" : "PASS", pimm_diff, pmaxd, pover1);
        diffs += pover1 + pimm_diff;
        free(anc_imm);
        glUseProgram(prog);
        sgl_affine_interp = saved_aff; sgl_interp_anchored = saved_anc;
    }
#if defined(SGL_BAREMETAL) && !defined(SGL_VALIDATE_ONLY)
    /* A/B check of 9 KB hart-local tile buffer: bit-exactness + same-process timing. */
    {
        extern int sgl_tilebuf_enabled;
        int saved_tb = sgl_tilebuf_enabled;
        sgl_framebin_enabled = 1; sgl_framebin_setup_cache = 0;
        sgl_tilebuf_enabled = 0; draw_scene(prog);
        for (i = 0; i < n; ++i) imm[i] = fb->color[i];
        sgl_tilebuf_enabled = 1; draw_scene(prog);
        int tbbad = 0;
        for (i = 0; i < n; ++i) if (imm[i] != fb->color[i]) ++tbbad;
        uint64_t t_off = 0, t_on = 0;
        for (int r = 0; r < 3; ++r) {
            for (int turn = 0; turn < 2; ++turn) {
                int on = turn ^ (r & 1);
                sgl_tilebuf_enabled = on;
                uint64_t t0 = timer_ticks();
                for (int f = 0; f < 4; ++f) { sg_frame_reset(); draw_scene(prog); }
                uint64_t dt = timer_ticks() - t0;
                if (on) t_on += dt; else t_off += dt;
            }
        }
        printf("[framebin-tilebuf] %s differences=%d off=%llu on=%llu\n",
               tbbad ? "FAIL" : "PASS", tbbad,
               (unsigned long long)t_off, (unsigned long long)t_on);
        diffs += tbbad;
        /* Item 5: validate RVV vectorized binning + 4-worker parallel binning/scatter
         * bit-exactness and measure pure fb_bin speedup on a 4,096-triangle mesh. */
        {
            extern int sgl_framebin_vec_bin, sgl_framebin_par_bin_sim;
            int saved_vb = sgl_framebin_vec_bin, saved_ps = sgl_framebin_par_bin_sim;
            int saved_pe = sgl_prof_enabled;
            const int ntris = 4096;
            float *mpos = (float *)malloc((size_t)ntris * 6u * sizeof(float));
            float *mcol = (float *)malloc((size_t)ntris * 12u * sizeof(float));
            if (mpos && mcol) {
                for (int t = 0; t < ntris; ++t) {
                    int gx = t & 63, gy = (t >> 6) & 63;
                    float x0 = -1.15f + 2.30f * (float)gx / 64.f;
                    float y0 = -1.15f + 2.30f * (float)gy / 64.f;
                    float dx = 0.045f, dy = 0.055f;
                    int flip = (t & 1); /* ~50% back-facing for cull_face test */
                    int deg  = ((t & 31) == 0); /* occasional zero-area degenerate */
                    mpos[t*6+0] = x0;      mpos[t*6+1] = y0;
                    mpos[t*6+2] = flip ? x0 : (x0 + dx);
                    mpos[t*6+3] = flip ? (y0 + dy) : y0;
                    mpos[t*6+4] = deg ? x0 : (flip ? (x0 + dx) : x0);
                    mpos[t*6+5] = deg ? y0 : (flip ? y0 : (y0 + dy));
                    float r = (float)(gx) / 63.f, g = (float)(gy) / 63.f;
                    for (int v = 0; v < 3; ++v) {
                        mcol[t*12+v*4+0] = r; mcol[t*12+v*4+1] = g;
                        mcol[t*12+v*4+2] = 0.4f; mcol[t*12+v*4+3] = 0.5f;
                    }
                }
                glUseProgram(prog);
                glViewport(0, 0, fw, fh);
                glDisable(GL_SCISSOR_TEST); glDisable(GL_DEPTH_TEST); glDisable(GL_STENCIL_TEST);
                glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
                glEnable(GL_CULL_FACE); glCullFace(GL_BACK); glFrontFace(GL_CCW);
                glUniform2f(glGetUniformLocation(prog, "uOfs"), 0.f, 0.f);
                glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, mpos); glEnableVertexAttribArray(0);
                glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, mcol); glEnableVertexAttribArray(1);

                sgl_framebin_enabled = 1;
                sgl_framebin_vec_bin = 0; sgl_framebin_par_bin_sim = 0;
                sg_frame_reset();
                glClearColor(0.05f, 0.05f, 0.08f, 1.f); glClear(GL_COLOR_BUFFER_BIT);
                glDrawArrays(GL_TRIANGLES, 0, ntris * 3); glFinish();
                for (i = 0; i < n; ++i) imm[i] = fb->color[i];

                int bbad = 0;
                /* 1. RVV vectorized single-hart binning vs scalar. */
                sgl_framebin_vec_bin = 1; sgl_framebin_par_bin_sim = 0;
                sg_frame_reset();
                glClear(GL_COLOR_BUFFER_BIT);
                glDrawArrays(GL_TRIANGLES, 0, ntris * 3); glFinish();
                for (i = 0; i < n; ++i) if (imm[i] != fb->color[i]) ++bbad;

                /* 2. RVV vectorized 4-worker parallel binning + deterministic scatter vs scalar. */
                sgl_framebin_vec_bin = 1; sgl_framebin_par_bin_sim = 4;
                sg_frame_reset();
                glClear(GL_COLOR_BUFFER_BIT);
                glDrawArrays(GL_TRIANGLES, 0, ntris * 3); glFinish();
                for (i = 0; i < n; ++i) if (imm[i] != fb->color[i]) ++bbad;

                /* Also verify 4-worker parallel bin on draw_scene (with mid-scene clear). */
                glDisable(GL_CULL_FACE); glDisable(GL_BLEND);
                sgl_framebin_vec_bin = 0; sgl_framebin_par_bin_sim = 0;
                sg_frame_reset(); draw_scene(prog);
                for (i = 0; i < n; ++i) imm[i] = fb->color[i];
                sgl_framebin_vec_bin = 1; sgl_framebin_par_bin_sim = 4;
                sg_frame_reset(); draw_scene(prog);
                for (i = 0; i < n; ++i) if (imm[i] != fb->color[i]) ++bbad;

                /* Benchmark pure fb_bin ticks: scalar vs RVV vec_bin on 4,096 tris. */
                sgl_framebin_par_bin_sim = 0;
                glEnable(GL_CULL_FACE); glCullFace(GL_BACK); glFrontFace(GL_CCW);
                glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); glDisable(GL_STENCIL_TEST);
                glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                glUniform2f(glGetUniformLocation(prog, "uOfs"), 0.f, 0.f);
                glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, mpos); glEnableVertexAttribArray(0);
                glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, mcol); glEnableVertexAttribArray(1);
                sgl_prof_enabled = 1;
                uint64_t b_off = 0, b_on = 0;
                for (int r = 0; r < 5; ++r) {
                    for (int turn = 0; turn < 2; ++turn) {
                        int on = turn ^ (r & 1);
                        sgl_framebin_vec_bin = on;
                        sgl_prof_mt_bin = 0;
                        sg_frame_reset();
                        glDrawArrays(GL_TRIANGLES, 0, ntris * 3);
                        glFinish();
                        if (on) b_on += sgl_prof_mt_bin; else b_off += sgl_prof_mt_bin;
                    }
                }
                glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                glDisable(GL_CULL_FACE);
                printf("[framebin-vecbin] %s differences=%d bin_off=%llu bin_on=%llu\n",
                       bbad ? "FAIL" : "PASS", bbad,
                       (unsigned long long)b_off, (unsigned long long)b_on);
                diffs += bbad;
                free(mpos); free(mcol);
            }
            sgl_prof_enabled = saved_pe;
            sgl_framebin_vec_bin = saved_vb;
            sgl_framebin_par_bin_sim = saved_ps;
        }
        /* Also benchmark Doom 3 768x432 multi-pass overdraw (3.0 MB fb, strided TLB). */
        {
            sgl_framebuffer *fb_hd = sgl_fb_create(768, 432);
            if (fb_hd) {
                sglMakeCurrent(fb_hd);
                uint64_t hd_off = 0, hd_on = 0;
                for (int r = 0; r < 2; ++r) {
                    for (int turn = 0; turn < 2; ++turn) {
                        int on = turn ^ (r & 1);
                        sgl_tilebuf_enabled = on;
                        uint64_t t0 = timer_ticks();
                        sg_frame_reset();
                        draw_shadow_stencil_scene(prog, 768, 432);
                        uint64_t dt = timer_ticks() - t0;
                        if (on) hd_on += dt; else hd_off += dt;
                    }
                }
                printf("[framebin-tilebuf-hd] 768x432 off=%llu on=%llu\n",
                       (unsigned long long)hd_off, (unsigned long long)hd_on);
                sglMakeCurrent(fb);
                sgl_fb_destroy(fb_hd);
            }
        }
        sgl_tilebuf_enabled = saved_tb;
    }
    /* Include recording, serial cache preparation, and tile replay in timing. */
    sgl_framebin_enabled=1;
    for (int round=0;round<5;++round) for (int turn=0;turn<2;++turn) {
        int cached=turn^(round&1); sgl_framebin_setup_cache=cached;
        uint64_t start=timer_ticks();
        for (int frame=0;frame<8;++frame) { sg_frame_reset(); draw_scene(prog); }
        printf("[framebin-perf] cached=%d round=%d ticks=%llu\n",cached,round,
               (unsigned long long)(timer_ticks()-start));
    }
#endif
    free(saved_stencil); free(imm);
    printf("[framebin] %s\n", diffs ? "FAIL" : "ALL PASS");
    sgl_fb_destroy(fb);
    return diffs ? 1 : 0;
}
