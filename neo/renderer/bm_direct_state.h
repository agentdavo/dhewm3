#ifndef BM_DIRECT_STATE_H
#define BM_DIRECT_STATE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(BAREMETAL)
#include "sgl_direct.h"
#endif

/* Renderer-owned fixed-function matrix stack (Priority 1 & 3).
 * Replaces qglMatrixMode / qglLoadMatrixf / qglLoadIdentity / qglPushMatrix /
 * qglPopMatrix / qglOrtho and computes P * MV directly via RVV sgl_native_mvp.h. */
struct bmMatrixStack_t {
    static const int MAX_DEPTH = 16;

    float mv[MAX_DEPTH][16];
    float proj[MAX_DEPTH][16];
    float tex[MAX_DEPTH][16];
    int mvTop;
    int projTop;
    int texTop;
    int mode; /* 0 = MODELVIEW, 1 = PROJECTION, 2 = TEXTURE */

    void Reset() {
        mvTop = projTop = texTop = 0;
        mode = 0;
        LoadIdentityMat(mv[0]);
        LoadIdentityMat(proj[0]);
        LoadIdentityMat(tex[0]);
    }

    static void LoadIdentityMat(float m[16]) {
        memset(m, 0, 16 * sizeof(float));
        m[0] = m[5] = m[10] = m[15] = 1.0f;
    }

    float *Current() {
        if (mode == 1) return proj[projTop];
        if (mode == 2) return tex[texTop];
        return mv[mvTop];
    }

    const float *ModelView() const { return mv[mvTop]; }
    const float *Projection() const { return proj[projTop]; }
    const float *Texture() const { return tex[texTop]; }

    void LoadIdentity() { LoadIdentityMat(Current()); }

    void LoadMatrix(const float m[16]) {
        memcpy(Current(), m, 16 * sizeof(float));
    }

    void Push() {
        if (mode == 1) {
            if (projTop + 1 < MAX_DEPTH) {
                memcpy(proj[projTop + 1], proj[projTop], 16 * sizeof(float));
                ++projTop;
            }
        } else if (mode == 2) {
            if (texTop + 1 < MAX_DEPTH) {
                memcpy(tex[texTop + 1], tex[texTop], 16 * sizeof(float));
                ++texTop;
            }
        } else {
            if (mvTop + 1 < MAX_DEPTH) {
                memcpy(mv[mvTop + 1], mv[mvTop], 16 * sizeof(float));
                ++mvTop;
            }
        }
    }

    void Pop() {
        if (mode == 1) { if (projTop > 0) --projTop; }
        else if (mode == 2) { if (texTop > 0) --texTop; }
        else { if (mvTop > 0) --mvTop; }
    }

    void Ortho(float left, float right, float bottom, float top, float zNear, float zFar) {
        float o[16];
        memset(o, 0, sizeof(o));
        o[0]  =  2.0f / (right - left);
        o[5]  =  2.0f / (top - bottom);
        o[10] = -2.0f / (zFar - zNear);
        o[12] = -(right + left) / (right - left);
        o[13] = -(top + bottom) / (top - bottom);
        o[14] = -(zFar + zNear) / (zFar - zNear);
        o[15] =  1.0f;
        float res[16];
#if defined(BAREMETAL)
        bm_native_mvp(Current(), o, res);
#else
        for (int c = 0; c < 16; c += 4)
            for (int r = 0; r < 4; ++r)
                res[c + r] = Current()[r] * o[c] + Current()[4 + r] * o[c + 1] +
                             Current()[8 + r] * o[c + 2] + Current()[12 + r] * o[c + 3];
#endif
        memcpy(Current(), res, sizeof(res));
    }

    void ComputeMVP(float out[16]) const {
#if defined(BAREMETAL)
        bm_native_mvp(proj[projTop], mv[mvTop], out);
#else
        const float *p = proj[projTop];
        const float *v = mv[mvTop];
        for (int c = 0; c < 16; c += 4)
            for (int r = 0; r < 4; ++r)
                out[c + r] = p[r] * v[c] + p[4 + r] * v[c + 1] +
                             p[8 + r] * v[c + 2] + p[12 + r] * v[c + 3];
#endif
    }
};

/* Lightweight immediate-mode 2D/HUD/post-process batcher (Priority 5).
 * Replaces qglBegin/qglEnd/qglVertex/qglTexCoord/qglColor pairs with a
 * direct SoftGLES2 indexed triangle submission via sgl_direct_draw_indexed. */
struct bmImmVertex_t {
    float x, y, z;
    float s, t;
    float r, g, b, a;
};

struct bmDirectImmBatch_t {
    static const int MAX_VERTS = 1024;
    static const int MAX_INDICES = 3072;

    bmImmVertex_t verts[MAX_VERTS];
    int indices[MAX_INDICES];
    int numVerts;
    int numIndices;
    int primMode; /* 0=TRIANGLES, 1=QUADS, 2=TRIANGLE_STRIP, 3=TRIANGLE_FAN */
    float curS, curT;
    float curR, curG, curB, curA;

    void Begin(int mode) {
        numVerts = 0;
        numIndices = 0;
        primMode = mode;
    }

    void TexCoord2f(float s, float t) { curS = s; curT = t; }
    void Color4f(float r, float g, float b, float a) { curR = r; curG = g; curB = b; curA = a; }

    void Vertex3f(float x, float y, float z) {
        if (numVerts >= MAX_VERTS) return;
        verts[numVerts] = {x, y, z, curS, curT, curR, curG, curB, curA};
        ++numVerts;
    }

    void Vertex2f(float x, float y) { Vertex3f(x, y, 0.0f); }

    int Triangulate() {
        numIndices = 0;
        if (primMode == 0) { /* TRIANGLES */
            int n = (numVerts / 3) * 3;
            for (int i = 0; i < n && numIndices < MAX_INDICES; ++i) indices[numIndices++] = i;
        } else if (primMode == 1) { /* QUADS */
            for (int i = 0; i + 3 < numVerts && numIndices + 6 <= MAX_INDICES; i += 4) {
                indices[numIndices++] = i;
                indices[numIndices++] = i + 1;
                indices[numIndices++] = i + 2;
                indices[numIndices++] = i;
                indices[numIndices++] = i + 2;
                indices[numIndices++] = i + 3;
            }
        } else if (primMode == 2) { /* TRIANGLE_STRIP */
            for (int i = 0; i + 2 < numVerts && numIndices + 3 <= MAX_INDICES; ++i) {
                if (i & 1) {
                    indices[numIndices++] = i + 1;
                    indices[numIndices++] = i;
                    indices[numIndices++] = i + 2;
                } else {
                    indices[numIndices++] = i;
                    indices[numIndices++] = i + 1;
                    indices[numIndices++] = i + 2;
                }
            }
        } else if (primMode == 3) { /* TRIANGLE_FAN */
            for (int i = 1; i + 1 < numVerts && numIndices + 3 <= MAX_INDICES; ++i) {
                indices[numIndices++] = 0;
                indices[numIndices++] = i;
                indices[numIndices++] = i + 1;
            }
        }
        return numIndices;
    }

#if defined(BAREMETAL)
    int Flush(GLuint program, GLuint tex0) {
        if (Triangulate() < 3) return 0;
        sgl_direct_attrib attribs[3];
        memset(attribs, 0, sizeof(attribs));
        attribs[0] = {&verts[0].x, (GLsizei)sizeof(bmImmVertex_t), GL_FLOAT, 3, 0, 1};
        attribs[1] = {&verts[0].s, (GLsizei)sizeof(bmImmVertex_t), GL_FLOAT, 2, 0, 1};
        attribs[2] = {&verts[0].r, (GLsizei)sizeof(bmImmVertex_t), GL_FLOAT, 4, 0, 1};
        sgl_direct_draw_packet pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.program = program;
        pkt.mode = GL_TRIANGLES;
        pkt.attribs = attribs;
        pkt.attrib_count = 3;
        pkt.textures = tex0 ? &tex0 : NULL;
        pkt.texture_count = tex0 ? 1 : 0;
        pkt.indices = indices;
        pkt.index_count = numIndices;
        pkt.vertex_count = numVerts;
        return sgl_direct_draw_indexed(&pkt);
    }
#endif
};

#endif
