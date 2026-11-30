/* Integration test for C3 near-plane clipping through the real GLES2
 * programmable pipeline (sg_draw.c draw_prog).
 *
 * Renders a triangle that straddles the near plane (one vertex behind it) and
 * checks the pipeline result equals directly rendering the SAME triangle's
 * pre-clipped polygon (sgl_clip_near_tri applied by hand, all vertices in
 * front). If draw_prog's detection / re-run-VS / rebuild / re-project wiring is
 * correct the two framebuffers are byte-identical — which also exercises varying
 * interpolation end to end (per-vertex colours interpolated at the cuts).
 * Also checks reduced/offset viewport placement against explicit pixel bounds.
 *
 * Dual-mode: bare-metal QEMU (kmain) today; host once the GLCORE host build is
 * un-broken (timer_ticks + tex2d diag counters). */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#  include "dos/boot/runtime.h"
#  define ENTRY int kmain(void)
#else
#  include <stdio.h>
#  define ENTRY int main(void)
#endif
#include <stdint.h>
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"
#include "glsl.h"

static GLuint make_prog(void)
{
    static const char *vs =
        "#version 100\n"
        "attribute vec4 a_pos;\n"
        "attribute vec4 a_col;\n"
        "varying vec4 v_col;\n"
        "void main(){ gl_Position = a_pos; v_col = a_col; }\n";
    static const char *fs =
        "#version 100\n"
        "precision mediump float;\n"
        "varying vec4 v_col;\n"
        "void main(){ gl_FragColor = v_col; }\n";

    GLuint p = glCreateProgram();
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(v, 1, &vs, 0); glCompileShader(v); glAttachShader(p, v);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(f, 1, &fs, 0); glCompileShader(f); glAttachShader(p, f);
    glBindAttribLocation(p, SGL_ATTRIB_POSITION, "a_pos");
    glBindAttribLocation(p, SGL_ATTRIB_COLOR,    "a_col");
    glLinkProgram(p);
    glUseProgram(p);
    return p;
}

/* draw `nverts` vertices ({x,y,z,w, r,g,b,a} interleaved) as GL_TRIANGLES. */
static void draw_verts(const float *data, int nverts)
{
    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(sizeof(float) * 8 * nverts), data, GL_STATIC_DRAW);
    glVertexAttribPointer(SGL_ATTRIB_POSITION, 4, GL_FLOAT, GL_FALSE, 8 * 4, (void *)0);
    glVertexAttribPointer(SGL_ATTRIB_COLOR,    4, GL_FLOAT, GL_FALSE, 8 * 4, (void *)(4 * 4));
    glEnableVertexAttribArray(SGL_ATTRIB_POSITION);
    glEnableVertexAttribArray(SGL_ATTRIB_COLOR);
    glDrawArrays(GL_TRIANGLES, 0, nverts);
}

/* Near + side clipping produces seven vertices (five triangles). The former
 * three-triangle output allocation silently omitted visible pieces. */
static int guard_band_capacity(sgl_framebuffer *fb)
{
    const float pos[3][4]={{-11,11,-3,1},{10,1,0,1},{-10,-7,1,1}};
    float white[4]={1,1,1,1};
    const float *vary[3]={white,white,white};
    float polygon[SGL_CLIP_MAXV][4], colors[SGL_CLIP_MAXV*4];
    int n=sgl_clip_frustum_tri(pos,vary,4,polygon,colors,4.f);
    float tri[24], ref[3*(SGL_CLIP_MAXV-2)*8];
    for(int i=0;i<3;++i) for(int c=0;c<4;++c) {
        tri[i*8+c]=pos[i][c]; tri[i*8+4+c]=1.f;
    }
    int rv=0;
    for(int j=1;j+1<n;++j) {
        int fan[3]={0,j,j+1};
        for(int k=0;k<3;++k,++rv) for(int c=0;c<4;++c) {
            ref[rv*8+c]=polygon[fan[k]][c]; ref[rv*8+4+c]=1.f;
        }
    }
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glFinish();
    uint32_t empty=sgl_fnv1a_rgb(fb);
    draw_verts(tri,3); glFinish();
    uint32_t actual=sgl_fnv1a_rgb(fb);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    draw_verts(ref,rv); glFinish();
    uint32_t expected=sgl_fnv1a_rgb(fb);
    printf("[nearclip-capacity] %s vertices=%d actual=%08x expected=%08x\n",
           n==7&&actual==expected&&expected!=empty?"PASS":"FAIL",n,actual,expected);
    return n==7 && actual==expected && expected!=empty;
}

/* Reduced and offset GL viewports must agree with bottom-left GL scissors.
 * Full-size tests alone cannot catch a missing viewport Y-origin conversion. */
static int viewport_origin(sgl_framebuffer *fb)
{
    static const float quad[6 * 8] = {
        -1,-1,0,1, 1,1,1,1,  1,-1,0,1, 1,1,1,1,  1,1,0,1, 1,1,1,1,
        -1,-1,0,1, 1,1,1,1,  1,1,0,1, 1,1,1,1, -1,1,0,1, 1,1,1,1
    };
    static const int rects[][4] = {{0,0,32,24},{5,7,51,33},{7,80,41,40},{0,0,128,128}};
    int failures = 0;
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    for (int scissor = 0; scissor < 2; ++scissor)
    for (int r = 0; r < 4; ++r) {
        const int *v = rects[r];
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0,0,0,1);
        glClear(GL_COLOR_BUFFER_BIT);
        glViewport(v[0],v[1],v[2],v[3]);
        glScissor(v[0],v[1],v[2],v[3]);
        if (scissor) glEnable(GL_SCISSOR_TEST);
        draw_verts(quad,6);
        glFinish();
        for (int y = 0; y < fb->h; ++y) for (int x = 0; x < fb->w; ++x) {
            int inside = x >= v[0] && x < v[0]+v[2] &&
                         y >= fb->h-v[1]-v[3] && y < fb->h-v[1];
            uint32_t rgb = fb->color[y*fb->w+x] & 0xffffffu;
            if (rgb != (inside ? 0xffffffu : 0u)) ++failures;
        }
    }
    glDisable(GL_SCISSOR_TEST);
    glViewport(0,0,fb->w,fb->h);
    printf("[viewport-origin] %s cases=8 failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures == 0;
}

/* Reused indices and cache collisions must match uncached clipping. Change the
 * source arrays between draws to catch a cache that escapes its draw lifetime. */
static int clip_cache_identity(sgl_framebuffer *fb)
{
    extern int sgl_clip_cache_enabled;
    static float vertices[258][8];
    const unsigned short indices[] = {0,1,2, 0,2,1, 256,1,257, 0,1,2};
    int failures=0;
    uint32_t previous=0;
    GLuint buffer;
    glGenBuffers(1,&buffer);
    glBindBuffer(GL_ARRAY_BUFFER,buffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,0);
    for(int phase=0;phase<4;++phase) {
        const int used[]={0,1,2,256,257};
        for(int i=0;i<5;++i) {
            float *v=vertices[used[i]];
            v[0]=(i%3-1)*.7f + phase*.03f;
            v[1]=(i%2 ? -.7f : .6f);
            v[2]=i==1 ? -2.f : .1f;
            v[3]=1.f;
            v[4]=.2f*(i+1);v[5]=.1f*phase;v[6]=.5f;v[7]=1.f;
        }
        glBufferData(GL_ARRAY_BUFFER,sizeof(vertices),vertices,GL_DYNAMIC_DRAW);
        glVertexAttribPointer(SGL_ATTRIB_POSITION,4,GL_FLOAT,GL_FALSE,32,(void *)0);
        glVertexAttribPointer(SGL_ATTRIB_COLOR,4,GL_FLOAT,GL_FALSE,32,(void *)16);
        uint32_t hashes[2];
        for(int cache=0;cache<2;++cache) {
            sgl_clip_cache_enabled=cache;
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
            glFinish();
            uint32_t empty=sgl_fnv1a(fb);
            glDrawElements(GL_TRIANGLES,12,GL_UNSIGNED_SHORT,indices);
            glFinish();
            hashes[cache]=sgl_fnv1a(fb);
            if(hashes[cache]==empty) ++failures;
        }
        if(hashes[0]!=hashes[1]) ++failures;
        if(phase && hashes[1]==previous) ++failures;
        previous=hashes[1];
    }
    sgl_clip_cache_enabled=1;
    glDeleteBuffers(1,&buffer);
    printf("[clip-cache] %s cases=4 failures=%d\n",failures?"FAIL":"PASS",failures);
    return failures==0;
}

/* Many straddling and grazing triangles in one draw, so the multi-hart clip
 * (sgl_clip_mt, >= sgl_clip_mt_min_tris) runs. Parallel and serial clip must
 * render byte-identically: same per-triangle results, same output order. */
static int clip_mt_identity(sgl_framebuffer *fb)
{
    extern int sgl_clip_mt, sgl_clip_mt_min_tris;
    enum { NT = 600 };
    static float data[NT * 3 * 8];
    unsigned r = 12345u;
    for (int i = 0; i < NT * 3; ++i) {
        float *v = &data[i * 8];
        r = r * 1103515245u + 12345u; v[0] = (float)((r >> 8) % 4000) / 1000.f - 2.f;
        r = r * 1103515245u + 12345u; v[1] = (float)((r >> 8) % 4000) / 1000.f - 2.f;
        r = r * 1103515245u + 12345u; v[2] = (float)((r >> 8) % 3000) / 1000.f - 1.5f;
        v[3] = 1.f;                                        /* z+w < 0 => behind near */
        r = r * 1103515245u + 12345u; v[4] = (float)((r >> 8) % 256) / 255.f;
        v[5] = (float)(i % 7) / 6.f; v[6] = (float)(i % 5) / 4.f; v[7] = 1.f;
    }
    int saved = sgl_clip_mt, saved_min = sgl_clip_mt_min_tris;
    sgl_clip_mt_min_tris = 1;
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    sgl_clip_mt = 0; draw_verts(data, NT * 3); glFinish();
    uint32_t serial = sgl_fnv1a_rgb(fb);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    sgl_clip_mt = 1; draw_verts(data, NT * 3); glFinish();
    uint32_t mt = sgl_fnv1a_rgb(fb);
    sgl_clip_mt = saved; sgl_clip_mt_min_tris = saved_min;
    int ok = serial == mt;
    printf("[clip-mt] %s triangles=%d serial=%08x multi-hart=%08x\n",
           ok ? "PASS" : "FAIL", NT, serial, mt);
    return ok;
}

/* Depth-only (color_mask == 0, nvary skipped to 0) near-clipped prepass
 * followed by a GL_EQUAL color pass must match a direct color+depth render
 * bit-identically (validating VS/clip/FrameBin with nvary==0 & vary==NULL). */
static int depth_only_clip_identity(sgl_framebuffer *fb)
{
    static const float tri[3 * 8] = {
        0.0f,  0.5f,  0.5f, 1.0f,   1.f, 0.f, 0.f, 1.f,
       -0.5f, -0.5f,  0.5f, 1.0f,   0.f, 1.f, 0.f, 1.f,
        0.5f, -0.5f, -2.0f, 1.0f,   0.f, 0.f, 1.f, 1.f,
    };
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClearDepthf(1.f);

    /* Reference: single normal depth+color pass. */
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthFunc(GL_LESS);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    draw_verts(tri, 3);
    glFinish();
    uint32_t ref_rgb = sgl_fnv1a_rgb(fb);

    /* Candidate: depth-only prepass (color_mask==0 -> nvary=0, vb=NULL) + GL_EQUAL color pass. */
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthFunc(GL_LESS);
    draw_verts(tri, 3);
    glFinish();
    uint32_t after_z_rgb = sgl_fnv1a_rgb(fb);

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    draw_verts(tri, 3);
    glFinish();
    uint32_t two_pass_rgb = sgl_fnv1a_rgb(fb);

    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glDisable(GL_DEPTH_TEST);

    int ok = (two_pass_rgb == ref_rgb) && (after_z_rgb != ref_rgb);
    printf("[clip-depth-only] %s ref=%08x two_pass=%08x after_z=%08x\n",
           ok ? "PASS" : "FAIL", ref_rgb, two_pass_rgb, after_z_rgb);
    return ok;
}

/* Direct gate for sg_vertex_prog_batch_ex: depth-only (nvary_out=0, vb=NULL,
 * position-only SIMT path) and sparse vary_mask (skipping dead channels). */
typedef struct {
    const float *attrs;
    int count;
} vtx_batch_test_ctx;

static void vtx_batch_test_fetch(void *vctx, int loc, int vi, float *out, int outn, const float *def)
{
    const vtx_batch_test_ctx *c = (const vtx_batch_test_ctx *)vctx;
    if (loc < 0 || loc >= GLSL_MAX_ATTRIBS || vi < 0 || vi >= c->count) {
        for (int i = 0; i < outn; ++i) out[i] = def[i];
        return;
    }
    for (int i = 0; i < outn; ++i)
        out[i] = c->attrs[((size_t)loc * 4u + (size_t)i) * (size_t)c->count + (size_t)vi];
}

static void vtx_batch_test_fetch_batch(void *vctx, int loc, const int *idx, int vl,
                                       float *c0, float *c1, float *c2, float *c3,
                                       const float *def)
{
    const vtx_batch_test_ctx *c = (const vtx_batch_test_ctx *)vctx;
    float *cols[4] = { c0, c1, c2, c3 };
    for (int lane = 0; lane < vl; ++lane) {
        int vi = idx[lane];
        if (loc < 0 || loc >= GLSL_MAX_ATTRIBS || vi < 0 || vi >= c->count) {
            for (int ch = 0; ch < 4; ++ch) cols[ch][lane] = def[ch];
        } else {
            for (int ch = 0; ch < 4; ++ch)
                cols[ch][lane] = c->attrs[((size_t)loc * 4u + (size_t)ch) * (size_t)c->count + (size_t)vi];
        }
    }
}

static int batch_vary_compaction_identity(void)
{
    static const char *vs =
        "#version 100\n"
        "attribute vec4 _gl4es_Vertex; attribute vec4 _gl4es_Color; attribute vec3 _gl4es_Normal;\n"
        "uniform mat4 _gl4es_ModelViewProjectionMatrix; uniform vec4 _gl4es_Vertex_ProgramEnv_5;\n"
        "varying vec4 _gl4es_FrontColor; varying vec4 _gl4es_TexCoord_0; varying vec4 _gl4es_TexCoord_1;\n"
        "void main(){ gl_Position = _gl4es_ModelViewProjectionMatrix * _gl4es_Vertex;\n"
        "  _gl4es_FrontColor = _gl4es_Color;\n"
        "  _gl4es_TexCoord_0 = vec4(_gl4es_Normal, 1.0);\n"
        "  _gl4es_TexCoord_1 = _gl4es_Vertex_ProgramEnv_5 - _gl4es_Vertex; }\n";
    static const char *fs =
        "#version 100\nprecision highp float;\n"
        "varying vec4 _gl4es_FrontColor; varying vec4 _gl4es_TexCoord_0; varying vec4 _gl4es_TexCoord_1;\n"
        "uniform vec4 _gl4es_Fragment_ProgramEnv_21; uniform samplerCube _gl4es_SamplerCube_0;\n"
        "void main(){\n"
        "  vec4 R0 = textureCube(_gl4es_SamplerCube_0, _gl4es_TexCoord_0.xyz + _gl4es_TexCoord_1.xyz) * _gl4es_FrontColor;\n"
        "  gl_FragColor.x = pow(R0.x, _gl4es_Fragment_ProgramEnv_21.w);\n"
        "  gl_FragColor.y = pow(R0.y, _gl4es_Fragment_ProgramEnv_21.w);\n"
        "  gl_FragColor.z = pow(R0.z, _gl4es_Fragment_ProgramEnv_21.w);\n"
        "  gl_FragColor.w = R0.w; }\n";

    glsl_program *p = glsl_program_create();
    char err[128] = {0};
    if (!p || !glsl_attach_source(p, 0, vs, err, sizeof(err)) ||
        !glsl_attach_source(p, 1, fs, err, sizeof(err)) ||
        !glsl_link(p, err, sizeof(err))) {
        printf("[vtx-compact] FAIL build: %s\n", err);
        if (p) glsl_program_destroy(p);
        return 0;
    }
    static const float mvp[16] = {
        1.2f, 0.1f, -0.2f, 0.0f,  -0.1f, 0.9f, 0.3f, 0.0f,
        0.2f, -0.3f, 1.1f, 0.0f,   0.4f, -0.2f, 0.5f, 1.0f
    };
    static const float env5[4] = { 0.5f, -0.3f, 0.8f, 1.0f };
    int lm = glsl_uniform_location(p, "_gl4es_ModelViewProjectionMatrix");
    int le = glsl_uniform_location(p, "_gl4es_Vertex_ProgramEnv_5");
    if (lm >= 0) glsl_uniform(p, lm, mvp, 16);
    if (le >= 0) glsl_uniform(p, le, env5, 4);

    enum { N = 37 }; /* exercises both vlmax full-width batches and tail */
    int nvf = glsl_num_varying_floats(p);
    unsigned int mask = glsl_fs_vary_live_mask(p);
    if (!mask) mask = 0x077Fu; /* sparse 10/12 mask on host too */

    static float attr_buf[GLSL_MAX_ATTRIBS * 4 * N];
    static int idx[N];
    static sgl_pvert pv_full[N], pv_pos[N], pv_mask[N];
    static float vb_full[N * GLSL_MAX_VARYING_FLOATS];
    static float vb_mask[N * GLSL_MAX_VARYING_FLOATS];
    unsigned seed = 918273645u;
    for (int i = 0; i < N; ++i) idx[i] = i;
    for (int a = 0; a < GLSL_MAX_ATTRIBS * 4 * N; ++a) {
        seed = seed * 1103515245u + 12345u;
        attr_buf[a] = (float)((seed >> 8) % 2000) / 1000.f - 0.5f;
    }
    for (int i = 0; i < N * GLSL_MAX_VARYING_FLOATS; ++i) vb_mask[i] = -1234.5f;

    vtx_batch_test_ctx bctx = { attr_buf, N };
    sg_vertex_batch_desc d;
    d.gp = p;
    d.vstride = nvf;
    d.nvary_out = nvf;
    d.vary_mask = 0u;
    d.vp_x = 0; d.vp_y = 0; d.vp_w = 128; d.vp_h = 128;
    d.depth_near = 0.f; d.depth_far = 1.f;
    d.fetch = vtx_batch_test_fetch;
    d.fetch_batch = vtx_batch_test_fetch_batch;
    d.fetch_ctx = &bctx;
    d.known_sequential = 0;
    sg_vertex_prog_batch_ex(N, idx, pv_full, vb_full, &d);

    sg_vertex_batch_desc d0 = d;
    d0.vstride = 0; d0.nvary_out = 0; d0.vary_mask = 0u;
    sg_vertex_prog_batch_ex(N, idx, pv_pos, NULL, &d0);

    sg_vertex_batch_desc dm = d;
    dm.vary_mask = mask;
    sg_vertex_prog_batch_ex(N, idx, pv_mask, vb_mask, &dm);

    unsigned bitmiss = 0;
    for (int i = 0; i < N; ++i) {
        if (pv_pos[i].vary != NULL) bitmiss++;
        const float pf[4] = { pv_full[i].x, pv_full[i].y, pv_full[i].z, pv_full[i].invw };
        const float p0[4] = { pv_pos[i].x,  pv_pos[i].y,  pv_pos[i].z,  pv_pos[i].invw };
        const float pm[4] = { pv_mask[i].x, pv_mask[i].y, pv_mask[i].z, pv_mask[i].invw };
        for (int c = 0; c < 4; ++c) {
            union { float f; uint32_t u; } A, B, C;
            A.f = pf[c]; B.f = p0[c]; C.f = pm[c];
            if (((A.u & 0x7fffffffu) || (B.u & 0x7fffffffu)) && A.u != B.u) bitmiss++;
            if (((A.u & 0x7fffffffu) || (C.u & 0x7fffffffu)) && A.u != C.u) bitmiss++;
        }
        for (int k = 0; k < nvf; ++k) {
            if (mask & (1u << k)) {
                union { float f; uint32_t u; } A, C;
                A.f = pv_full[i].vary[k]; C.f = pv_mask[i].vary[k];
                if (((A.u & 0x7fffffffu) || (C.u & 0x7fffffffu)) && A.u != C.u) bitmiss++;
            } else if (vb_mask[i * nvf + k] != -1234.5f) {
                bitmiss++;
            }
        }
    }
    printf("[vtx-compact] %s nvf=%d mask=0x%08x bitmiss=%u\n",
           bitmiss == 0 ? "PASS" : "FAIL", nvf, mask, bitmiss);
    glsl_program_destroy(p);
    return bitmiss == 0;
}

ENTRY
{
    const int W = 128, H = 128;
    sgl_framebuffer *fb = sgl_fb_create(W, H);
    if (!fb) { printf("[nearclip-gl] fb alloc failed\n"); return 1; }
    sglMakeCurrent(fb);
    glViewport(0, 0, W, H);
#if !defined(SGL_BAREMETAL)
    /* Host builds provide only FrameBin stubs: exercise immediate drawing. */
    { extern int sgl_framebin_enabled; sgl_framebin_enabled = 0; }
#endif
#ifdef SGL_FORCE_FRAMEBIN
    { extern int sgl_framebin_enabled; sgl_framebin_enabled = 1; }   /* exercise the deferred path */
#endif
    make_prog();

    /* Straddling triangle: v2 is behind the near plane (z + w = -1 < 0). */
    float tri[3 * 8] = {
        0.0f,  0.5f,  0.5f, 1.0f,   1.f, 0.f, 0.f, 1.f,   /* v0 in   red   */
       -0.5f, -0.5f,  0.5f, 1.0f,   0.f, 1.f, 0.f, 1.f,   /* v1 in   green */
        0.5f, -0.5f, -2.0f, 1.0f,   0.f, 0.f, 1.f, 1.f,   /* v2 out  blue  */
    };

    /* (A) Pipeline render: draw_prog clips internally. */
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    draw_verts(tri, 3);
    glFinish();   /* drain deferred (FrameBin) draws before reading the framebuffer */
    uint32_t a_full = sgl_fnv1a(fb), a_rgb = sgl_fnv1a_rgb(fb);

    /* (B) Reference: clip by hand, then render the resulting polygon directly
     * (all vertices in front -> no pipeline clipping). */
    float in_pos[3][4], in_vary_buf[3][4];
    const float *in_vary[3];
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 4; ++c) in_pos[i][c]      = tri[i * 8 + c];
        for (int c = 0; c < 4; ++c) in_vary_buf[i][c] = tri[i * 8 + 4 + c];
        in_vary[i] = in_vary_buf[i];
    }
    float out_pos[4][4], out_vary[4 * 4];
    int n = sgl_clip_near_tri((const float (*)[4])in_pos, in_vary, 4,
                             out_pos, out_vary);

    float ref[6 * 8];   /* up to 2 triangles */
    int rv = 0;
    for (int j = 1; j + 1 < n; ++j) {
        const int fan[3] = { 0, j, j + 1 };
        for (int k = 0; k < 3; ++k) {
            int s = fan[k];
            for (int c = 0; c < 4; ++c) ref[rv * 8 + c]     = out_pos[s][c];
            for (int c = 0; c < 4; ++c) ref[rv * 8 + 4 + c] = out_vary[s * 4 + c];
            ++rv;
        }
    }
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (rv) draw_verts(ref, rv);
    glFinish();
    uint32_t b_full = sgl_fnv1a(fb), b_rgb = sgl_fnv1a_rgb(fb);

    printf("[nearclip-gl] clip out verts=%d ref tris=%d glGetError=0x%04X\n", n, rv / 3, glGetError());
    printf("[nearclip-gl] A(pipeline) full=0x%08X rgb=0x%08X\n", a_full, a_rgb);
    printf("[nearclip-gl] B(manual)   full=0x%08X rgb=0x%08X\n", b_full, b_rgb);
    sgl_dump_ascii(fb, 48, 24);

    int ok = (a_full == b_full) && (a_rgb == b_rgb) && (n == 4);
    ok &= guard_band_capacity(fb);
    ok &= viewport_origin(fb);
    ok &= clip_cache_identity(fb);
    ok &= clip_mt_identity(fb);
    ok &= depth_only_clip_identity(fb);
    ok &= batch_vary_compaction_identity();
    printf(ok ? "[nearclip-gl] PASS\n" : "[nearclip-gl] FAIL\n");
    sgl_fb_destroy(fb);
    return ok ? 0 : 1;
}
