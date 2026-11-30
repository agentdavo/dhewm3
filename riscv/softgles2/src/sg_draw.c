#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#  include <stdio.h>
#endif

#include <limits.h>
#include <float.h>
#include <stdalign.h>

#include "sg_core.h"
#include "sg_math.h"
#include "glsl.h"
#include "sgl_native_arb2.h"
#include "sgl_native_depth.h"
#include "sgl_native_shadow.h"
#include "sgl_direct.h"
#include "sgl_gl.h"   /* GL_SRC_ALPHA .. GL_FUNC_ADD for the no-op-layer test */

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define SG_DRAW_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define SG_DRAW_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#    define SG_DRAW_VLMAX_E8M2  ((size_t)(__riscv_v_fixed_vlen / 4))
#    define SG_DRAW_VLMAX_E64M2 ((size_t)(__riscv_v_fixed_vlen / 32))
#  else
#    define SG_DRAW_VLMAX_E32M2 (__riscv_vsetvlmax_e32m2())
#    define SG_DRAW_VLMAX_E8M2  (__riscv_vsetvlmax_e8m2())
#    define SG_DRAW_VLMAX_E64M2 (__riscv_vsetvlmax_e64m2())
#  endif
#else
#  define SG_DRAW_RVV 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#  define SG_DRAW_NO_SLP __attribute__((optimize("no-tree-vectorize")))
#else
#  define SG_DRAW_NO_SLP
#endif

#include "native_index_bounds.h"

int sgl_native_index_rvv = 1;

volatile unsigned long sgl_dbg_draw_glsl = 0;
volatile unsigned long sgl_dbg_draw_builtin = 0;
volatile unsigned long sgl_dbg_draw_fbo = 0;
volatile unsigned long sgl_dbg_draw_default = 0;
volatile unsigned long sgl_dbg_draw_scalar = 0;
volatile unsigned long sgl_dbg_draw_simt = 0;
volatile unsigned long sgl_dbg_draw_skipped_transparent = 0;
/* Per-draw diagnostic A/B; zero restores conservative batch-input setup. */
int sgl_batch_inputs_prune = 1;

/* A draw is a bit-exact no-op when it only ever produces the destination colour.
 * That happens for a fully-transparent layer (source alpha == 0 everywhere) under
 * standard alpha blending: out = src*0 + dst*(1-0) = dst, and out.a = 0 + dst.a*1.
 *
 * We can prove source alpha is 0 only when (a) the program's output alpha is 0
 * wherever the vertex-colour alpha is 0 (fs_alpha_zero_if_color_zero, set by the
 * classifier for the gl4es 2D modulate/overlay shader) and (b) every vertex's
 * colour alpha (vary[3]) is exactly 0. The blend equation must turn that into the
 * identity above, and the draw must have no depth/stencil side effects (skipping
 * it must not drop a write a later draw depends on). Generic GLES2 reasoning —
 * any non-matching draw simply isn't skipped. */
static __attribute__((noinline)) int draw_is_transparent_noop(
    const sg_draw_packet *draw, const glsl_program *gp,
    const sgl_pvert *pv, GLsizei count, int nvary)
{
    if (!glsl_fs_alpha_zero_if_color_zero(gp)) return 0;
    if (nvary < 4) return 0;
    if (draw->state.blend == SGL_BLEND_NONE) return 0;
    if (draw->state.depth_write || draw->state.stencil_test) return 0;
    const sgl_blend_state *b = &draw->state.blendf;
    /* RGB: src*srcAlpha + dst*(1-srcAlpha) -> dst when srcAlpha==0. */
    if (b->eq_rgb != GL_FUNC_ADD || b->src_rgb != GL_SRC_ALPHA ||
        b->dst_rgb != GL_ONE_MINUS_SRC_ALPHA) return 0;
    /* Alpha: src term is srcAlpha*coeff == 0; dst term must be dst.a (factor 1 at
     * srcAlpha==0): ONE, or ONE_MINUS_SRC_ALPHA (= 1-0). src_a factor is irrelevant
     * (its term is multiplied by srcAlpha==0). */
    if (b->eq_a != GL_FUNC_ADD ||
        (b->dst_a != GL_ONE && b->dst_a != GL_ONE_MINUS_SRC_ALPHA)) return 0;
    for (GLsizei i = 0; i < count; ++i)
        if (!pv[i].vary || pv[i].vary[3] != 0.f) return 0;
    return 1;
}

typedef struct {
    const uint8_t *base_ptr;
    size_t strd;
    uint8_t kind;   /* 0=slow fallback, 1=const, 2=aligned RVV gather */
} sg_fast_attr;

typedef struct {
    sgl_framebuffer *fb;
    GLint vp_x, vp_y;
    GLsizei vp_w, vp_h;
    int mvp_set;
    const float *mvp;
    int front_ccw;
    int cull_face;
    GLenum cull_mode;
    const attrib_t *attribs;
    uint16_t fast_attr_valid_mask;
    uint8_t known_sequential;
    sg_fast_attr fast_attr[SGL_MAX_VERTEX_ATTRIBS];
} sg_draw_context;

static inline void draw_context_init(sg_draw_context *dc)
{
    dc->fb = C.fb;
    dc->vp_x = C.vp_x;
    /* GL viewport coordinates start at the bottom; projected vertices and
     * framebuffer rows start at the top. Scissors already use this conversion.
     * Omitting it clips reduced viewports against a different part of the fb. */
    dc->vp_y = C.fb ? C.fb->h - C.vp_y - C.vp_h : C.vp_y;
    dc->vp_w = C.vp_w;
    dc->vp_h = C.vp_h;
    dc->mvp_set = C.mvp_set;
    dc->mvp = C.mvp;
    dc->front_ccw = C.front_ccw;
    dc->cull_face = C.cull_face;
    dc->cull_mode = C.cull_mode;
    dc->attribs = C.attribs;
    dc->fast_attr_valid_mask = 0u;
    dc->known_sequential = 0u;
}

#if defined(SGL_BAREMETAL)
extern char __heap_end[];
extern uint64_t ram_end(void);   /* true guest-RAM top from the DTB (riscv/dos/boot/runtime.c) */
/* Upper bound for a legitimate in-RAM pointer. dhewm3's malloc arena is extended
 * past __heap_end up to ram_end() (see dos_heap_limit in dos_syscalls.c), so the
 * Doom 3 vertex cache hands out client-array pointers ABOVE __heap_end. The fetch
 * backstop must use the real RAM top or it rejects them and returns the default
 * -- which zeroed heatHaze's normal-map UV (constant (0,0) -> refraction streaks).
 * ram_end() is already clamped below the DTB blob, so wild pointers past real RAM
 * are still rejected. Cached once after boot to avoid per-draw external calls. */
static inline uintptr_t sgl_ram_hi(void)
{
    static uintptr_t cached;
    uintptr_t hi = cached;
    if (!hi) {
        uintptr_t he = (uintptr_t)__heap_end;
        uint64_t  re = ram_end();
        hi = (re > (uint64_t)he) ? (uintptr_t)re : he;
        cached = hi;
    }
    return hi;
}
#endif

static size_t attrib_component_size(GLenum type)
{
    switch (type) {
    case GL_BYTE: case GL_UNSIGNED_BYTE: return 1;
    case GL_SHORT: case GL_UNSIGNED_SHORT: return 2;
    default: return 4;
    }
}

static const uint8_t *attrib_source(const attrib_t *a, int vi, size_t *component_size)
{
    if (a->size < 1 || a->size > 4 || vi < 0) return NULL;
    size_t comp = attrib_component_size(a->type);
    size_t need = (size_t)a->size * comp;
    size_t stride = a->stride ? (size_t)a->stride : need;
    size_t base = (size_t)(uintptr_t)a->ptr;
#if SIZE_MAX <= UINT32_MAX
    if ((size_t)vi > SIZE_MAX / stride) return NULL;
#endif
    size_t step = (size_t)vi * stride;
    if (step > SIZE_MAX - base) return NULL;
    size_t off = base + step;
    const uint8_t *p;
    if (a->buffer) {
        if (a->buffer >= MAX_BUFFERS) return NULL;
        const buf_obj *buffer = &g_buffers[a->buffer];
        if (!buffer->data || off > buffer->size || need > buffer->size - off)
            return NULL;
        p = buffer->data + off;
    } else {
        if (!a->ptr || off > UINTPTR_MAX - need) return NULL;
        p = (const uint8_t *)(uintptr_t)off;
    }
#if defined(SGL_BAREMETAL)
    uintptr_t pp = (uintptr_t)p, hi = sgl_ram_hi();
    if (pp < (uintptr_t)0x80000000UL || pp > hi || need > hi - pp) return NULL;
#endif
    *component_size = comp;
    return p;
}

static inline uint16_t sg_read_u16_le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t sg_read_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline float sg_read_f32_unaligned(const uint8_t *p)
{
    union { uint32_t u; float f; } u;
    u.u = sg_read_u32_le(p);
    return u.f;
}

static float attrib_decode(const uint8_t *p, GLenum type, int normalized)
{
    switch (type) {
    case GL_BYTE: {
        int8_t v = (int8_t)p[0];
        return normalized ? (2.f * v + 1.f) / 255.f : (float)v;
    }
    case GL_UNSIGNED_BYTE:
        return normalized ? *p / 255.f : (float)*p;
    case GL_SHORT: {
        int16_t v = (int16_t)sg_read_u16_le(p);
        return normalized ? (2.f * v + 1.f) / 65535.f : (float)v;
    }
    case GL_UNSIGNED_SHORT: {
        uint16_t v = sg_read_u16_le(p);
        return normalized ? v / 65535.f : (float)v;
    }
    case GL_FIXED: {
        int32_t v = (int32_t)sg_read_u32_le(p);
        return (float)v * (1.f / 65536.f);
    }
    default:
        return (((uintptr_t)p & 3u) == 0u) ? *(const float *)(const void *)p
                                           : sg_read_f32_unaligned(p);
    }
}

SG_DRAW_NO_SLP
static void fetch(const attrib_t *a, int vi, float *restrict out, int outn, const float *def)
{
    size_t comp;
    const uint8_t *p = a->enabled ? attrib_source(a, vi, &comp) : NULL;
    if (!p) {
        const float *fallback = !a->enabled && a->has_cur ? a->cur : def;
        for (int i = 0; i < outn; ++i) out[i] = fallback[i];
        return;
    }
    int n = a->size < outn ? a->size : outn;
    if (a->type == GL_FLOAT) {
        if (((uintptr_t)p & 3u) == 0u) {
            const float *fp = (const float *)(const void *)p;
            for (int i = 0; i < n; ++i) out[i] = fp[i];
        } else {
            for (int i = 0; i < n; ++i)
                out[i] = sg_read_f32_unaligned(p + (size_t)i * 4u);
        }
    } else {
        for (int i = 0; i < n; ++i)
            out[i] = attrib_decode(p + (size_t)i * comp, a->type, a->normalized);
    }
    /* Explicit scalar tail fill: GCC VLEN=256 auto-vectorized the 0..3 loop
     * into 4 vsetvli + vid + vmseq + vmerge + vse32 on every single vertex! */
    if (n < outn) {
        if (n <= 0 && outn > 0) out[0] = 0.f;
        if (n <= 1 && outn > 1) out[1] = 0.f;
        if (n <= 2 && outn > 2) out[2] = 0.f;
        if (n <= 3 && outn > 3) out[3] = 1.f;
    }
}

static void xform(const float m[16], const float in[4], float out[4])
{
    out[0] = m[0] * in[0] + m[4] * in[1] + m[8]  * in[2] + m[12] * in[3];
    out[1] = m[1] * in[0] + m[5] * in[1] + m[9]  * in[2] + m[13] * in[3];
    out[2] = m[2] * in[0] + m[6] * in[1] + m[10] * in[2] + m[14] * in[3];
    out[3] = m[3] * in[0] + m[7] * in[1] + m[11] * in[2] + m[15] * in[3];
}

static void run_builtin_vertex(const sg_draw_context *dc, int vi,
                               float clip[4], float vary[6])
{
    static const float pdef[4] = {0, 0, 0, 1};
    static const float cdef[4] = {1, 1, 1, 1};
    static const float tdef[4] = {0, 0, 0, 0};
    float pos[4];
    fetch(&dc->attribs[SGL_ATTRIB_POSITION], vi, pos, 4, pdef);
    fetch(&dc->attribs[SGL_ATTRIB_COLOR],    vi, vary, 4, cdef);
    fetch(&dc->attribs[SGL_ATTRIB_TEXCOORD], vi, vary + 4, 2, tdef);

    if (dc->mvp_set) xform(dc->mvp, pos, clip);
    else { clip[0] = pos[0]; clip[1] = pos[1]; clip[2] = pos[2]; clip[3] = pos[3]; }
}

static sgl_scrvert process_vertex(const sg_draw_context *dc, int vi)
{
    float clip[4], vary[6];
    run_builtin_vertex(dc, vi, clip, vary);
    float invw = (clip[3] != 0.f) ? 1.f / clip[3] : 1.f;
    float ndcx = clip[0] * invw, ndcy = clip[1] * invw, ndcz = clip[2] * invw;

    sgl_scrvert s;
    s.x = (float)dc->vp_x + (ndcx * 0.5f + 0.5f) * (float)dc->vp_w;
    s.y = (float)dc->vp_y + (1.f - (ndcy * 0.5f + 0.5f)) * (float)dc->vp_h;
    s.z = C.depth_near + (ndcz * 0.5f + 0.5f) * (C.depth_far - C.depth_near);   /* glDepthRangef */
    s.invw = invw;
    s.r = vary[0] * invw; s.g = vary[1] * invw; s.b = vary[2] * invw; s.a = vary[3] * invw;
    s.u = vary[4] * invw; s.v = vary[5] * invw;
    return s;
}

static void fill_drawstate(sgl_drawstate *st)
{
    sg_state_pack_from_context(st);
}

static const sgl_tex *current_tex(void)
{
    GLuint t = C.unit_tex[C.sampler_unit < MAX_TEXUNITS ? C.sampler_unit : 0];
    if (t && t < MAX_TEXTURES && g_textures[t].used && tex_has_storage(&g_textures[t]))
        return &g_textures[t].tex;
    return 0;
}

static const char *sgl_dbg_src_name(int indexed)
{
    return indexed ? "elements" : "arrays";
}

static void sgl_dbg_print_index_sample(const int *idx, GLsizei count)
{
    int n = count < 12 ? count : 12;
    printf("[sgldbg]   idx_first%d=", n);
    for (int i = 0; i < n; ++i) {
        printf("%s%d", i ? "," : "", idx[i]);
    }
    printf("\n");
}

static void sgl_dbg_print_attribs(const sg_draw_context *dc)
{
    for (int i = 0; i < SGL_MAX_VERTEX_ATTRIBS; ++i) {
        const attrib_t *a = &dc->attribs[i];
        if (!a->enabled && !a->ptr && !a->has_cur) continue;
        printf("[sgldbg]   attr%d en=%d buf=%u size=%d type=0x%x norm=%d stride=%d ptr=%p cur=(%.4g,%.4g,%.4g,%.4g) has_cur=%d\n",
               i, a->enabled, a->buffer, a->size, a->type, a->normalized,
               a->stride, a->ptr, a->cur[0], a->cur[1], a->cur[2], a->cur[3], a->has_cur);
    }
}

static void sgl_dbg_print_attr_bounds(const sg_draw_context *dc, const int *idx, GLsizei count, int loc)
{
    static const float def[4] = {0, 0, 0, 1};
    if (loc < 0 || loc >= SGL_MAX_VERTEX_ATTRIBS) return;
    const attrib_t *a = &dc->attribs[loc];
    if (!a->enabled && !a->ptr && !a->has_cur) return;

    int n = count < 32 ? count : 32;
    float mn[4] = {0, 0, 0, 0};
    float mx[4] = {0, 0, 0, 0};
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        float v[4];
        fetch(a, idx[i], v, 4, def);
        for (int c = 0; c < 4; ++c) {
            if (!(v[c] == v[c])) bad++;
            if (i == 0 || v[c] < mn[c]) mn[c] = v[c];
            if (i == 0 || v[c] > mx[c]) mx[c] = v[c];
        }
    }
    printf("[sgldbg]   attr%d first%d min=(%.5g,%.5g,%.5g,%.5g) max=(%.5g,%.5g,%.5g,%.5g) bad=%d\n",
           loc, n, mn[0], mn[1], mn[2], mn[3], mx[0], mx[1], mx[2], mx[3], bad);
}

static void sgl_dbg_print_draw_header(unsigned long draw_no, GLenum mode, GLsizei count,
                                      GLenum index_type, GLint first, int indexed)
{
    printf("[sgldbg] frame=%lu draw=%lu src=%s mode=0x%x count=%d index_type=0x%x first=%d program=%u fb=%u target=%s vp=%d,%d %dx%d\n",
           sgl_dbg_frame_no, draw_no, sgl_dbg_src_name(indexed), mode, count,
           index_type, first, C.cur_program, C.framebuffer,
           C.framebuffer ? "fbo" : "default", C.vp_x, C.vp_y, C.vp_w, C.vp_h);
    printf("[sgldbg]   state depth=%d func=0x%x write=%d stencil=%d blend=%d cull=%d mode=0x%x scissor=%d color_mask=0x%x dbounds=%d[%.5g,%.5g]\n",
           C.depth_test, C.depth_func, C.depth_write, C.stencil_test,
           C.blend_on, C.cull_face, C.cull_mode, C.scissor_on, C.color_mask,
           C.depth_bounds_on, C.depth_bounds_min, C.depth_bounds_max);
    printf("[sgldbg]   tex active=%u sampler=%d tex2d={%u,%u,%u,%u,%u,%u,%u,%u} cube={%u,%u,%u,%u,%u,%u,%u,%u}\n",
           C.active_unit, C.sampler_unit,
           C.unit_tex[0], C.unit_tex[1], C.unit_tex[2], C.unit_tex[3],
           C.unit_tex[4], C.unit_tex[5], C.unit_tex[6], C.unit_tex[7],
           C.unit_cube[0], C.unit_cube[1], C.unit_cube[2], C.unit_cube[3],
           C.unit_cube[4], C.unit_cube[5], C.unit_cube[6], C.unit_cube[7]);
}

static void sgl_dbg_print_projected(unsigned long draw_no, GLenum mode, const sgl_pvert *pv, GLsizei count)
{
    if (!pv || count <= 0) return;
    float minx = pv[0].x, maxx = pv[0].x;
    float miny = pv[0].y, maxy = pv[0].y;
    float minz = pv[0].z, maxz = pv[0].z;
    float miniw = pv[0].invw, maxiw = pv[0].invw;
    int bad = 0, behind = 0;
    for (GLsizei i = 0; i < count; ++i) {
        const sgl_pvert *p = &pv[i];
        if (!(p->x == p->x) || !(p->y == p->y) || !(p->z == p->z) || !(p->invw == p->invw)) bad++;
        if (p->invw <= 0.f) behind++;
        if (p->x < minx) minx = p->x; else if (p->x > maxx) maxx = p->x;
        if (p->y < miny) miny = p->y; else if (p->y > maxy) maxy = p->y;
        if (p->z < minz) minz = p->z; else if (p->z > maxz) maxz = p->z;
        if (p->invw < miniw) miniw = p->invw; else if (p->invw > maxiw) maxiw = p->invw;
    }
    printf("[sgldbg]   projected draw=%lu mode=0x%x out_count=%d bbox=(%.2f,%.2f)-(%.2f,%.2f) z=[%.5g,%.5g] invw=[%.5g,%.5g] behind=%d bad=%d\n",
           draw_no, mode, count, minx, miny, maxx, maxy, minz, maxz, miniw, maxiw, behind, bad);
    if (count >= 3) {
        printf("[sgldbg]   pv0=(%.2f,%.2f,%.5g,iw=%.5g) pv1=(%.2f,%.2f,%.5g,iw=%.5g) pv2=(%.2f,%.2f,%.5g,iw=%.5g)\n",
               pv[0].x, pv[0].y, pv[0].z, pv[0].invw,
               pv[1].x, pv[1].y, pv[1].z, pv[1].invw,
               pv[2].x, pv[2].y, pv[2].z, pv[2].invw);
    }
}

static void emit_triangle(const sg_draw_context *dc, sgl_scrvert a, sgl_scrvert b, sgl_scrvert c, const sgl_drawstate *st)
{
    float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    int front = dc->front_ccw ? (area < 0.f) : (area > 0.f);
    if (dc->cull_face) {
        int cull = (dc->cull_mode == GL_FRONT_AND_BACK) ? 1 : (dc->cull_mode == GL_BACK) ? !front : front;
        if (cull) return;
    }
    sgl_drawstate face_st = *st;
    face_st.stencil_frontface = front;
    sgl_raster_tri(dc->fb, a, b, c, &face_st);
}

static void sg_vertex_attr_fetch_cb(void *ctx, int loc, int vi, float *out, int outn, const float *def)
{
    const sg_draw_context *dc = (const sg_draw_context *)ctx;
    fetch(&dc->attribs[loc], vi, out, outn, def);
}

#if SG_DRAW_RVV
static inline void sg_fill_const4_m2(float *c0, float *c1, float *c2, float *c3,
                                     const float *fb, size_t l)
{
    __riscv_vse32_v_f32m2(c0, __riscv_vfmv_v_f_f32m2(fb[0], l), l);
    __riscv_vse32_v_f32m2(c1, __riscv_vfmv_v_f_f32m2(fb[1], l), l);
    __riscv_vse32_v_f32m2(c2, __riscv_vfmv_v_f_f32m2(fb[2], l), l);
    __riscv_vse32_v_f32m2(c3, __riscv_vfmv_v_f_f32m2(fb[3], l), l);
}

static inline void sg_unpack_u8x4_m2(vuint32m2_t pk, int normalized,
                                     float *c0, float *c1, float *c2, float *c3,
                                     size_t l)
{
    /* GL_UNSIGNED_BYTE size==4: 4-byte unpack.
     * vfdiv.vf(..., 255.f) matches scalar *p / 255.f bit-exact. */
    vfloat32m2_t f0 = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(pk, 0xffu, l), l);
    vfloat32m2_t f1 = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(pk, 8u, l), 0xffu, l), l);
    vfloat32m2_t f2 = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(pk, 16u, l), 0xffu, l), l);
    vfloat32m2_t f3 = __riscv_vfcvt_f_xu_v_f32m2(__riscv_vsrl_vx_u32m2(pk, 24u, l), l);
    if (normalized) {
        f0 = __riscv_vfdiv_vf_f32m2(f0, 255.f, l);
        f1 = __riscv_vfdiv_vf_f32m2(f1, 255.f, l);
        f2 = __riscv_vfdiv_vf_f32m2(f2, 255.f, l);
        f3 = __riscv_vfdiv_vf_f32m2(f3, 255.f, l);
    }
    __riscv_vse32_v_f32m2(c0, f0, l);
    __riscv_vse32_v_f32m2(c1, f1, l);
    __riscv_vse32_v_f32m2(c2, f2, l);
    __riscv_vse32_v_f32m2(c3, f3, l);
}

/* Sequential/contiguous vertex batch fetch (glDrawArrays): avoids vle32(idx) +
 * vmul(strd) + vluxei32 indexed gathers via unit-stride / strided loads. */
static inline void sg_gather_attr_seq_m2(
    const attrib_t *a, const uint8_t *base_ptr,
    size_t strd, int v0,
    float *c0, float *c1, float *c2, float *c3,
    size_t l)
{
    const uint8_t *p0 = base_ptr + (size_t)v0 * strd;
    float *cols[4] = { c0, c1, c2, c3 };
    if (a->type == GL_FLOAT) {
        int n = a->size;
        if (strd == 4u && n == 1) {
            __riscv_vse32_v_f32m2(c0, __riscv_vle32_v_f32m2((const float *)(const void *)p0, l), l);
        } else if (strd == 8u && n == 2) {
            vfloat32m2x2_t s = __riscv_vlseg2e32_v_f32m2x2((const float *)(const void *)p0, l);
            __riscv_vse32_v_f32m2(c0, __riscv_vget_v_f32m2x2_f32m2(s, 0), l);
            __riscv_vse32_v_f32m2(c1, __riscv_vget_v_f32m2x2_f32m2(s, 1), l);
        } else if (strd == 12u && n == 3) {
            vfloat32m2x3_t s = __riscv_vlseg3e32_v_f32m2x3((const float *)(const void *)p0, l);
            __riscv_vse32_v_f32m2(c0, __riscv_vget_v_f32m2x3_f32m2(s, 0), l);
            __riscv_vse32_v_f32m2(c1, __riscv_vget_v_f32m2x3_f32m2(s, 1), l);
            __riscv_vse32_v_f32m2(c2, __riscv_vget_v_f32m2x3_f32m2(s, 2), l);
        } else if (strd == 16u && n == 4) {
            vfloat32m2x4_t s = __riscv_vlseg4e32_v_f32m2x4((const float *)(const void *)p0, l);
            __riscv_vse32_v_f32m2(c0, __riscv_vget_v_f32m2x4_f32m2(s, 0), l);
            __riscv_vse32_v_f32m2(c1, __riscv_vget_v_f32m2x4_f32m2(s, 1), l);
            __riscv_vse32_v_f32m2(c2, __riscv_vget_v_f32m2x4_f32m2(s, 2), l);
            __riscv_vse32_v_f32m2(c3, __riscv_vget_v_f32m2x4_f32m2(s, 3), l);
        } else {
            ptrdiff_t sbytes = (ptrdiff_t)strd;
            for (int c = 0; c < n; ++c) {
                vfloat32m2_t v = __riscv_vlse32_v_f32m2(
                    (const float *)(const void *)(p0 + (size_t)c * 4u), sbytes, l);
                __riscv_vse32_v_f32m2(cols[c], v, l);
            }
        }
        if (n < 4) {
            vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, l);
            for (int c = n; c < 3; ++c)
                __riscv_vse32_v_f32m2(cols[c], z, l);
            __riscv_vse32_v_f32m2(cols[3], __riscv_vfmv_v_f_f32m2(1.f, l), l);
        }
    } else {
        vuint32m2_t pk = (strd == 4u)
            ? __riscv_vle32_v_u32m2((const uint32_t *)(const void *)p0, l)
            : __riscv_vlse32_v_u32m2((const uint32_t *)(const void *)p0, (ptrdiff_t)strd, l);
        sg_unpack_u8x4_m2(pk, a->normalized, c0, c1, c2, c3, l);
    }
}

static __attribute__((always_inline)) inline void sg_gather_attr_chunk_m2(
    const attrib_t *a, const uint8_t *base_ptr,
    size_t strd, const int *idx,
    float *c0, float *c1, float *c2, float *c3,
    size_t l)
{
    float *cols[4] = { c0, c1, c2, c3 };
    vuint32m2_t vidx = __riscv_vle32_v_u32m2((const uint32_t *)idx, l);
    vuint32m2_t off  = __riscv_vmul_vx_u32m2(vidx, (uint32_t)strd, l);
    if (a->type == GL_FLOAT) {
        int n = a->size;
        for (int c = 0; c < n; ++c) {
            vfloat32m2_t v = __riscv_vluxei32_v_f32m2(
                (const float *)(const void *)(base_ptr + (size_t)c * 4u), off, l);
            __riscv_vse32_v_f32m2(cols[c], v, l);
        }
        if (n < 4) {
            vfloat32m2_t z = __riscv_vfmv_v_f_f32m2(0.f, l);
            for (int c = n; c < 3; ++c)
                __riscv_vse32_v_f32m2(cols[c], z, l);
            __riscv_vse32_v_f32m2(cols[3], __riscv_vfmv_v_f_f32m2(1.f, l), l);
        }
    } else {
        vuint32m2_t pk = __riscv_vluxei32_v_u32m2((const uint32_t *)(const void *)base_ptr, off, l);
        sg_unpack_u8x4_m2(pk, a->normalized, c0, c1, c2, c3, l);
    }
}
#endif

/* Pre-validate vertex attributes used by `gp` ONCE per draw against [min_vi, max_vi]
 * so sg_vertex_attr_fetch_batch_cb and clip_space_for_vertex skip per-chunk buffer
 * lookups, RAM-bound checks, and scalar index min/max scans. */
static __attribute__((noinline)) void sg_prepare_fast_attrs(
    sg_draw_context *dc, const glsl_program *gp, int min_vi, int max_vi)
{
    uint16_t mask = 0u;
#if defined(SGL_BAREMETAL)
    uintptr_t ram_top = sgl_ram_hi();
#endif
    for (int u = 0; u < gp->vs_nused_locs; ++u) {
        int loc = gp->vs_used_locs[u];
        if (loc < 0 || loc >= SGL_MAX_VERTEX_ATTRIBS) continue;
        const attrib_t *a = &dc->attribs[loc];
        sg_fast_attr *fa = &dc->fast_attr[loc];
        mask |= (uint16_t)(1u << loc);
        if (!a->enabled) {
            fa->base_ptr = NULL;
            fa->strd = 0u;
            fa->kind = 1u;
            continue;
        }
        fa->base_ptr = NULL;
        fa->strd = 0u;
        fa->kind = 0u;
        if (min_vi < 0 || max_vi < min_vi || a->size < 1 || a->size > 4 ||
            !(a->type == GL_FLOAT || (a->type == GL_UNSIGNED_BYTE && a->size == 4)))
            continue;
        size_t comp = (a->type == GL_FLOAT) ? 4u : 1u;
        size_t need = (size_t)a->size * comp;
        size_t strd = a->stride ? (size_t)a->stride : need;
        size_t base_off = (size_t)(uintptr_t)a->ptr;
        const uint8_t *base_ptr = NULL;
        size_t max_avail = 0u;
        if (a->buffer) {
            if (a->buffer >= MAX_BUFFERS) continue;
            const buf_obj *buf = &g_buffers[a->buffer];
            if (!buf->data || base_off > buf->size) continue;
            base_ptr = buf->data + base_off;
            max_avail = buf->size - base_off;
        } else {
            if (!a->ptr) continue;
            base_ptr = (const uint8_t *)(uintptr_t)base_off;
            max_avail = UINTPTR_MAX - base_off;
        }
        if ((((uintptr_t)base_ptr & 3u) != 0u) || ((strd & 3u) != 0u)) continue;
        if (strd > UINT32_MAX || (size_t)max_vi > (UINT32_MAX - 16u) / strd) continue;
        size_t max_step = (size_t)max_vi * strd;
        if (max_step > max_avail || need > max_avail - max_step) continue;
#if defined(SGL_BAREMETAL)
        uintptr_t lo_addr = (uintptr_t)base_ptr + (size_t)min_vi * strd;
        uintptr_t hi_addr = (uintptr_t)base_ptr + max_step;
        if (lo_addr < (uintptr_t)0x80000000UL || hi_addr > ram_top || need > ram_top - hi_addr)
            continue;
#endif
        fa->base_ptr = base_ptr;
        fa->strd = strd;
        fa->kind = 2u;
    }
    dc->fast_attr_valid_mask = mask;
}

#if SG_DRAW_RVV
/* Cold fallback validator when a caller invokes fetch_batch without
 * sg_prepare_fast_attrs (e.g. unit tests). Kept out-of-line so the hot
 * pre-validated path in sg_vertex_attr_fetch_batch_cb has a tiny frame. */
static __attribute__((noinline)) int sg_validate_attr_batch_slow(
    const attrib_t *a, const int *idx, int vl,
    const uint8_t **base_out, size_t *strd_out)
{
    if (vl <= 0 || a->size < 1 || a->size > 4 ||
        !(a->type == GL_FLOAT || (a->type == GL_UNSIGNED_BYTE && a->size == 4)))
        return 0;
    size_t comp = (a->type == GL_FLOAT) ? 4u : 1u;
    size_t need = (size_t)a->size * comp;
    size_t strd = a->stride ? (size_t)a->stride : need;
    size_t base_off = (size_t)(uintptr_t)a->ptr;
    const uint8_t *base_ptr = NULL;
    size_t max_avail = 0u;
    if (a->buffer) {
        if (a->buffer >= MAX_BUFFERS) return 0;
        const buf_obj *buf = &g_buffers[a->buffer];
        if (!buf->data || base_off > buf->size) return 0;
        base_ptr = buf->data + base_off;
        max_avail = buf->size - base_off;
    } else {
        if (!a->ptr) return 0;
        base_ptr = (const uint8_t *)(uintptr_t)base_off;
        max_avail = UINTPTR_MAX - base_off;
    }
    if ((((uintptr_t)base_ptr & 3u) != 0u) || ((strd & 3u) != 0u)) return 0;
    int min_vi = idx[0], max_vi = idx[0];
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC novector
#endif
    for (int lane = 1; lane < vl; ++lane) {
        int vi = idx[lane];
        if (vi < min_vi) min_vi = vi;
        if (vi > max_vi) max_vi = vi;
    }
    if (min_vi < 0 || strd > UINT32_MAX || (size_t)max_vi > (UINT32_MAX - 16u) / strd)
        return 0;
    size_t max_step = (size_t)max_vi * strd;
    if (max_step > max_avail || need > max_avail - max_step) return 0;
#if defined(SGL_BAREMETAL)
    uintptr_t lo_addr = (uintptr_t)base_ptr + (size_t)min_vi * strd;
    uintptr_t hi_addr = (uintptr_t)base_ptr + max_step;
    uintptr_t ram_top = sgl_ram_hi();
    if (lo_addr < (uintptr_t)0x80000000UL || hi_addr > ram_top || need > ram_top - hi_addr)
        return 0;
#endif
    *base_out = base_ptr;
    *strd_out = strd;
    return 1;
}
#endif

static __attribute__((noinline)) void sg_vertex_attr_fetch_batch_scalar(
    const attrib_t *a, const int *idx, int vl,
    float *c0, float *c1, float *c2, float *c3, const float *def)
{
    for (int lane = 0; lane < vl; ++lane) {
        float tmp[4];
        fetch(a, idx[lane], tmp, 4, def);
        c0[lane] = tmp[0];
        c1[lane] = tmp[1];
        c2[lane] = tmp[2];
        c3[lane] = tmp[3];
    }
}

static void sg_vertex_attr_fetch_batch_cb(void *ctx, int loc, const int *idx, int vl,
                                          float *c0, float *c1, float *c2, float *c3,
                                          const float *def)
{
    const sg_draw_context *dc = (const sg_draw_context *)ctx;
    const attrib_t *a = &dc->attribs[loc];

    if (!a->enabled) {
        const float *fb = a->has_cur ? a->cur : def;
#if SG_DRAW_RVV
        const size_t vlmax = SG_DRAW_VLMAX_E32M2;
        if (vl <= (int)vlmax) {
            sg_fill_const4_m2(c0, c1, c2, c3, fb, vlmax);
            return;
        }
        for (int i = 0; i < vl; ) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(vl - i));
            sg_fill_const4_m2(c0 + i, c1 + i, c2 + i, c3 + i, fb, l);
            i += (int)l;
        }
#else
        for (int lane = 0; lane < vl; ++lane) {
            c0[lane] = fb[0]; c1[lane] = fb[1]; c2[lane] = fb[2]; c3[lane] = fb[3];
        }
#endif
        return;
    }

#if SG_DRAW_RVV
    if (vl > 0) {
        const uint8_t *base_ptr = NULL;
        size_t strd = 0u;
        int ok = 0;
        if (dc->fast_attr_valid_mask & (uint16_t)(1u << loc)) {
            const sg_fast_attr *fa = &dc->fast_attr[loc];
            if (fa->kind == 2u) {
                base_ptr = fa->base_ptr;
                strd = fa->strd;
                ok = 1;
            }
        } else {
            ok = sg_validate_attr_batch_slow(a, idx, vl, &base_ptr, &strd);
        }
        if (ok) {
            const size_t vlmax = SG_DRAW_VLMAX_E32M2;
            if (vl == (int)vlmax) {
                if (dc->known_sequential && idx[vl - 1] == idx[0] + vl - 1)
                    sg_gather_attr_seq_m2(a, base_ptr, strd, idx[0], c0, c1, c2, c3, vlmax);
                else
                    sg_gather_attr_chunk_m2(a, base_ptr, strd, idx, c0, c1, c2, c3, vlmax);
                return;
            }
            for (int i = 0; i < vl; ) {
                size_t l = __riscv_vsetvl_e32m2((size_t)(vl - i));
                sg_gather_attr_chunk_m2(a, base_ptr, strd, idx + i,
                                        c0 + i, c1 + i, c2 + i, c3 + i, l);
                i += (int)l;
            }
            return;
        }
    }
#endif

    sg_vertex_attr_fetch_batch_scalar(a, idx, vl, c0, c1, c2, c3, def);
}

static void emit_tri_prog(const sgl_pvert *a, const sgl_pvert *b, const sgl_pvert *c,
                         const sg_draw_context *dc, int nvary, const sgl_drawstate *st,
                         sgl_frag_simt_fn frag_simt, void *ctx)
{
    SG_NSZ_SCOPE(emit_tri);
    float area = (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
    int front = dc->front_ccw ? (area < 0.f) : (area > 0.f);
    if (dc->cull_face) {
        int cull = (dc->cull_mode == GL_FRONT_AND_BACK) ? 1 : (dc->cull_mode == GL_BACK) ? !front : front;
        if (cull) return;
    }
    sgl_drawstate face_st = *st;
    face_st.stencil_frontface = front;
    sgl_raster_tri_prog(dc->fb, a, b, c, nvary, &face_st, sg_frag_cb_scalar, frag_simt, ctx);
}

/* After a draw that wrote depth, mark hierarchical-Z dirty over the draw bbox.
 * Refresh is deferred and coalesced until the next whole-triangle cull (see
 * sgl_hiz_mark_dirty_rect) so a stream of depth-prepass / lit draws pays one
 * rescan instead of one per draw. Skipped for EQUAL-only light passes that do
 * not grow the occluder front (common Doom interaction after z-fill). */
static __attribute__((noinline)) void hiz_sync_after_draw(
    const sg_draw_packet *draw, const sgl_framebuffer *fb,
    const sgl_pvert *pv, GLsizei count)
{
    if (!(sgl_hiz_enabled && draw->state.depth_test && draw->state.depth_write &&
          fb && fb->depth))
        return;
    if (draw->state.depth_func == SGL_DEPTH_EQUAL)
        return;
    float minx = pv[0].x, maxx = pv[0].x, miny = pv[0].y, maxy = pv[0].y;
    for (GLsizei i = 1; i < count; ++i) {
        float x = pv[i].x, y = pv[i].y;
        if (x < minx) minx = x; else if (x > maxx) maxx = x;
        if (y < miny) miny = y; else if (y > maxy) maxy = y;
    }
    sgl_hiz_mark_dirty_rect(fb, (int)minx, (int)miny, (int)(maxx + 1.f), (int)(maxy + 1.f));
}

/* ---- C3: near-plane clipping ------------------------------------------------
 *
 * A vertex behind the near plane (clip z + w < 0) projects to a mirrored or
 * infinite screen position. The vertex stage has already discarded clip-space w
 * (pv keeps only invw), so for the rare triangles that straddle the near plane
 * we re-run the scalar VS to recover exact pre-divide clip-space, clip in
 * homogeneous space (sgl_clip_near_tri), then re-project. The whole draw is
 * rebuilt as GL_TRIANGLES so every dispatch route (immediate / MT / FrameBin)
 * inherits clipping from this single point. The common case (nothing behind the
 * near plane) costs one O(count) scan and is otherwise untouched. */

static void run_scalar_vertex(const sg_draw_context *dc, glsl_program *gp,
                              int vi, float clip_out[4], float *vary)
{
    static const float def[4] = {0, 0, 0, 1};
    alignas(64) float attribs[GLSL_MAX_ATTRIBS][4];
    unsigned fetched = 0u;
    for (int i = 0; i < gp->vs.nglob; ++i) {
        if (gp->vs.globals[i].qual != Q_ATTRIB) continue;
        int loc = gp->vs.globals[i].location;
        if (loc < 0 || loc >= GLSL_MAX_ATTRIBS || (fetched & (1u << loc))) continue;
        fetched |= (1u << loc);
        if (loc < SGL_MAX_VERTEX_ATTRIBS) fetch(&dc->attribs[loc], vi, attribs[loc], 4, def);
        else for (int c = 0; c < 4; ++c) attribs[loc][c] = def[c];
    }
    glsl_run_vertex(gp, (const float (*)[4])attribs, clip_out, vary);
}

static inline void fetch_pos4_fast(const sg_draw_context *dc, int vloc, int vi, float pos[4])
{
    static const float pdef[4] = {0, 0, 0, 1};
    const attrib_t *a = &dc->attribs[vloc];
    if ((dc->fast_attr_valid_mask & (uint16_t)(1u << vloc)) &&
        dc->fast_attr[vloc].kind == 2u && a->type == GL_FLOAT) {
        const float *fp = (const float *)(const void *)(dc->fast_attr[vloc].base_ptr + (size_t)vi * dc->fast_attr[vloc].strd);
        int n = a->size;
        pos[0] = fp[0];
        pos[1] = (n > 1) ? fp[1] : 0.f;
        pos[2] = (n > 2) ? fp[2] : 0.f;
        pos[3] = (n > 3) ? fp[3] : 1.f;
        return;
    }
    fetch(a, vi, pos, 4, pdef);
}

SG_DRAW_NO_SLP
static void clip_space_for_vertex(const sg_draw_context *dc, glsl_program *gp,
                                  int vi, int shadow_tmo, float clip_out[4])
{
    if (gp->vs_kernel) {
        int vloc = gp->kernel_binding[KB_Vertex];
        int mi = gp->kernel_binding[KB_ModelViewProjectionMatrix];
        if (vloc >= 0 && vloc < SGL_MAX_VERTEX_ATTRIBS &&
            mi >= 0 && mi < gp->nuni && gp->uni[mi].type == T_MAT4) {
            float pos[4];
            fetch_pos4_fast(dc, vloc, vi, pos);
            sgl_math_matvec_f(&gp->ustore[gp->uni[mi].offset], pos, clip_out, 4);
            return;
        }
        /* shadow.vp fast path: no MVP matrix, 0 varyings, TModelViewProjection + env4. */
        if (vloc >= 0 && vloc < SGL_MAX_VERTEX_ATTRIBS && mi < 0 && gp->nvaryfloats == 0) {
            int e4i = gp->kernel_binding[KB_Vertex_ProgramEnv_4];
            int tmo = shadow_tmo;
            if (e4i >= 0 && e4i < gp->nuni && tmo >= 0) {
                float pos[4], r0[4];
                fetch_pos4_fast(dc, vloc, vi, pos);
                const float *e4 = &gp->ustore[gp->uni[e4i].offset];
                for (int c = 0; c < 4; ++c) r0[c] = pos[c] - e4[c];
                float rw = r0[3];
                for (int c = 0; c < 4; ++c) {
                    float prod = rw * e4[c];
#if defined(__riscv)
                    __asm__("" : "+f"(prod));
#endif
                    r0[c] = prod + r0[c];
                }
                const float *mt = &gp->ustore[tmo];
                for (int row = 0; row < 4; ++row)
                    clip_out[row] = sgl_math_dot_f(r0, mt + row * 4, 4);
                return;
            }
        }
    }
    alignas(64) float varydump[SGL_MAX_VARY];
    run_scalar_vertex(dc, gp, vi, clip_out, varydump);
}

/* Project a clip-space vertex to a screen-space sgl_pvert. Matches
 * sg_vertex_postprocess_batch exactly (viewport + glDepthRangef + invw). */
static sgl_pvert project_clip(const float clip[4], const sg_draw_context *dc, const float *vary)
{
    float invw = (clip[3] != 0.f) ? 1.f / clip[3] : 1.f;
    float ndcx = clip[0] * invw, ndcy = clip[1] * invw, ndcz = clip[2] * invw;
    sgl_pvert p;
    p.x = (float)dc->vp_x + (ndcx * 0.5f + 0.5f) * (float)dc->vp_w;
    p.y = (float)dc->vp_y + (1.f - (ndcy * 0.5f + 0.5f)) * (float)dc->vp_h;
    p.z = C.depth_near + (ndcz * 0.5f + 0.5f) * (C.depth_far - C.depth_near);
    p.invw = invw;
    p.vary = vary;
    return p;
}

typedef struct {
    alignas(64) float clip[4];
    alignas(64) float vary[SGL_MAX_VARY];
} sg_primitive_vertex;

static void run_primitive_vertex(const sg_draw_context *dc, glsl_program *gp,
                                 int index, sg_primitive_vertex *v)
{
    if (gp) run_scalar_vertex(dc, gp, index, v->clip, v->vary);
    else run_builtin_vertex(dc, index, v->clip, v->vary);
}

static int finite_clip(const float v[4])
{
    for (int i = 0; i < 4; ++i)
        if (!(v[i] >= -FLT_MAX && v[i] <= FLT_MAX)) return 0;
    return 1;
}

static int point_in_frustum(const float v[4])
{
    if (!finite_clip(v) || !(v[3] > 0.f)) return 0;
    for (int i = 0; i < 3; ++i)
        if (v[i] < -v[3] || v[i] > v[3]) return 0;
    return 1;
}

/* Intersect the segment with the six homogeneous frustum planes. Varyings
 * remain raw until perspective interpolation in the rasterizer. */
static int clip_segment(const float a[4], const float b[4], double t[2])
{
    if (!finite_clip(a) || !finite_clip(b)) return 0;
    t[0] = 0.;
    t[1] = 1.;
    for (int plane = 0; plane < 6; ++plane) {
        int axis = plane / 2;
        double sign = plane % 2 ? -1. : 1.;
        double da = (double)a[3] + sign * a[axis];
        double db = (double)b[3] + sign * b[axis];
        if (da < 0.) {
            if (db < 0.) return 0;
            double enter = da / (da - db);
            if (enter > t[0]) t[0] = enter;
        } else if (db < 0.) {
            double leave = da / (da - db);
            if (leave < t[1]) t[1] = leave;
        }
    }
    return t[0] < t[1];
}

static int shade_builtin(void *ctx, const float *vary, float rgba[4])
{
    const sgl_drawstate *st = ctx;
    rgba[0] = vary[0]; rgba[1] = vary[1]; rgba[2] = vary[2]; rgba[3] = vary[3];
    if (st->tex) {
        float texel[4];
        sgl_sample(st->tex, vary[4], vary[5], texel);
        for (int i = 0; i < 4; ++i) rgba[i] *= texel[i];
    }
    return 1;
}

static void emit_line(const sg_draw_context *dc, const sg_primitive_vertex *a,
                      const sg_primitive_vertex *b, int nvary, const sgl_drawstate *st,
                      sgl_frag_fn frag, void *ctx)
{
    double t[2];
    if (!clip_segment(a->clip, b->clip, t)) return;
    sg_primitive_vertex clipped[2];
    const sg_primitive_vertex *ends[2] = { a, b };
    sgl_pvert projected[2];
    for (int i = 0; i < 2; ++i) {
        if (t[i] != (double)i) {
            for (int k = 0; k < 4; ++k)
                clipped[i].clip[k] = (float)((1. - t[i]) * a->clip[k] + t[i] * b->clip[k]);
            for (int k = 0; k < nvary; ++k)
                clipped[i].vary[k] = (float)((1. - t[i]) * a->vary[k] + t[i] * b->vary[k]);
            ends[i] = &clipped[i];
        }
        if (!(ends[i]->clip[3] > 0.f)) return;
        projected[i] = project_clip(ends[i]->clip, dc, ends[i]->vary);
    }
    sgl_raster_line(dc->fb, &projected[0], &projected[1], nvary, st, frag, ctx);
}

/* Scalar point and line draws share the triangle draw state and shader
 * interpreter. The caller drains queued triangles and clears first. */
static __attribute__((noinline)) void draw_points_lines(
    const sg_draw_context *dc, GLenum mode, GLsizei count,
    const int *idx, glsl_program *gp, int nvary,
    const sgl_drawstate *st, sgl_frag_fn frag, void *ctx)
{
    sg_primitive_vertex a, b;
    if (mode == GL_POINTS) {
        for (GLsizei i = 0; i < count; ++i) {
            run_primitive_vertex(dc, gp, idx[i], &a);
            if (point_in_frustum(a.clip)) {
                sgl_pvert point = project_clip(a.clip, dc, a.vary);
                sgl_raster_point(dc->fb, &point, st, frag, ctx);
            }
        }
    } else if (mode == GL_LINES) {
        for (GLsizei i = 0; i < count - 1; i += 2) {
            run_primitive_vertex(dc, gp, idx[i], &a);
            run_primitive_vertex(dc, gp, idx[i + 1], &b);
            emit_line(dc, &a, &b, nvary, st, frag, ctx);
        }
    } else {
        sg_primitive_vertex vertices[2];
        run_primitive_vertex(dc, gp, idx[0], &vertices[0]);
        for (GLsizei i = 1; i < count; ++i) {
            run_primitive_vertex(dc, gp, idx[i], &vertices[i & 1]);
            emit_line(dc, &vertices[(i - 1) & 1], &vertices[i & 1], nvary, st, frag, ctx);
        }
        if (mode == GL_LINE_LOOP) {
            run_primitive_vertex(dc, gp, idx[0], &b);
            emit_line(dc, &vertices[(count - 1) & 1], &b, nvary, st, frag, ctx);
        }
    }
}

typedef struct {
    int index;
    float clip[4];
} sg_clip_cache_entry;

/* Draw-local: uniforms and client arrays may change at the next GL call. */
int sgl_clip_cache_enabled = 1;
#define SG_CLIP_CACHE_SIZE 256

typedef struct {
    const sg_draw_context *dc;
    glsl_program *gp;
    const sgl_pvert *pv_in;
    const uint8_t *outcode;
    const int *idx;
    int nvary, vstride;
    unsigned int vary_mask;
    sgl_pvert *pv_out;     /* rebuilt GL_TRIANGLES stream */
    float *vb_out;         /* varying store for newly created (clipped) vertices */
    int out_verts;         /* cursor into pv_out */
    size_t vb_cursor;      /* cursor into vb_out (floats) */
    int cap_verts;         /* pv_out capacity (in vertices) */
    size_t vb_cap_floats;  /* vb_out capacity (in floats) */
    sg_clip_cache_entry *cache;
    int cache_ready;
    int shadow_tmo;
} sg_clip_ctx;

SG_DRAW_NO_SLP
static void sg_clip_position(sg_clip_ctx *cc, int corner, float out[4])
{
    int index = cc->idx[corner];
    sg_clip_cache_entry *entry = NULL;
    if (cc->cache) {
        if (!cc->cache_ready) {
            for (int i = 0; i < SG_CLIP_CACHE_SIZE; ++i) cc->cache[i].index = -1;
            cc->cache_ready = 1;
        }
        entry = &cc->cache[(unsigned)index & (SG_CLIP_CACHE_SIZE - 1)];
        if (entry->index == index) {
            out[0] = entry->clip[0]; out[1] = entry->clip[1];
            out[2] = entry->clip[2]; out[3] = entry->clip[3];
            return;
        }
    }
    clip_space_for_vertex(cc->dc, cc->gp, index, cc->shadow_tmo, out);
    if (entry) {
        entry->index = index;
        entry->clip[0] = out[0]; entry->clip[1] = out[1];
        entry->clip[2] = out[2]; entry->clip[3] = out[3];
    }
}

static void sg_clip_push(sg_clip_ctx *cc, const sgl_pvert *v)
{
    if (cc->out_verts < cc->cap_verts) cc->pv_out[cc->out_verts++] = *v;
}

/* Copy non-overlapping sgl_pvert runs using RVV e64m2 bursts for multi-tri runs. */
static inline void sg_pvert_copy(sgl_pvert *dst, const sgl_pvert *src, int n)
{
#if SG_DRAW_RVV
    SG_STATIC_ASSERT(sizeof(sgl_pvert) == 3u * sizeof(uint64_t));
    if (n >= 6) {
        const size_t nwords = (size_t)n * 3u;
        const size_t vlmax = SG_DRAW_VLMAX_E64M2;
        uint64_t *d = (uint64_t *)(void *)dst;
        const uint64_t *s = (const uint64_t *)(const void *)src;
        size_t i = 0;
        for (; nwords - i >= vlmax; i += vlmax)
            __riscv_vse64_v_u64m2(d + i, __riscv_vle64_v_u64m2(s + i, vlmax), vlmax);
        if (i < nwords) {
            size_t l = __riscv_vsetvl_e64m2(nwords - i);
            __riscv_vse64_v_u64m2(d + i, __riscv_vle64_v_u64m2(s + i, l), l);
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}

/* Clip ONE source triangle already classified as needing clipping (tri_cls == 2).
 * Returns the number of output vertices appended to cc->pv_out. */
static int sg_clip_tri_only(sg_clip_ctx *cc, int ia, int ib, int ic)
{
    const sgl_pvert *a = &cc->pv_in[ia], *b = &cc->pv_in[ib], *c = &cc->pv_in[ic];
    float cp[3][4];
    sg_clip_position(cc, ia, cp[0]);
    sg_clip_position(cc, ib, cp[1]);
    sg_clip_position(cc, ic, cp[2]);
    const float *iv[3] = { a->vary, b->vary, c->vary };
    float out_pos[SGL_CLIP_MAXV][4];
    const size_t tri_vb_need = (size_t)SGL_CLIP_MAXV * (size_t)cc->vstride;
    int can_direct = (cc->nvary > 0 && cc->vb_out != NULL &&
                      cc->nvary == cc->vstride &&
                      cc->vb_cap_floats >= tri_vb_need &&
                      cc->vb_cursor <= cc->vb_cap_floats - tri_vb_need);
    float *direct_vary = can_direct ? (cc->vb_out + cc->vb_cursor) : NULL;
    int clip_nvary = can_direct ? cc->nvary : 0;
    /* guard=4: clip only what projects beyond 4x the clip volume, so on-screen
     * geometry is untouched and grazing verts are bounded to ~4x the viewport. */
    int n = sgl_clip_frustum_tri_masked((const float (*)[4])cp, iv, clip_nvary,
                                        cc->vary_mask, out_pos, direct_vary, 4.0f);
    if (n < 3) return 0;   /* fully outside the near/guard volume */

    sgl_pvert proj[SGL_CLIP_MAXV];
    if (clip_nvary > 0) {
        for (int j = 0; j < n; ++j)
            proj[j] = project_clip(out_pos[j], cc->dc, direct_vary + (size_t)j * (size_t)cc->vstride);
        cc->vb_cursor += (size_t)n * (size_t)cc->vstride;
    } else {
        const float *vstore = (cc->nvary > 0) ? a->vary : NULL;
        for (int j = 0; j < n; ++j)
            proj[j] = project_clip(out_pos[j], cc->dc, vstore);
    }
    int start = cc->out_verts;
    for (int j = 1; j + 1 < n; ++j) {   /* triangle fan -> GL_TRIANGLES */
        sg_clip_push(cc, &proj[0]); sg_clip_push(cc, &proj[j]); sg_clip_push(cc, &proj[j + 1]);
    }
    return cc->out_verts - start;
}

#if SG_DRAW_RVV
static inline void sg_clip_classify_chunk_e8m2(vuint8m2_t oa, vuint8m2_t ob, vuint8m2_t oc,
                                               vuint8m2_t vzero, uint8_t *dst,
                                               int *n_accept, int *n_clip, size_t l)
{
    vuint8m2_t and3 = __riscv_vand_vv_u8m2(__riscv_vand_vv_u8m2(oa, ob, l), oc, l);
    vuint8m2_t or3  = __riscv_vor_vv_u8m2(__riscv_vor_vv_u8m2(oa, ob, l), oc, l);
    vbool4_t rej  = __riscv_vmsne_vx_u8m2_b4(__riscv_vand_vx_u8m2(and3, SGL_OC_REJECT_MASK, l), 0u, l);
    vbool4_t need = __riscv_vmandn_mm_b4(
        __riscv_vmsne_vx_u8m2_b4(__riscv_vand_vx_u8m2(or3, SGL_OC_CLIP_MASK, l), 0u, l), rej, l);
    vbool4_t acc  = __riscv_vmnor_mm_b4(rej, need, l);
    *n_clip   += (int)__riscv_vcpop_m_b4(need, l);
    *n_accept += (int)__riscv_vcpop_m_b4(acc, l);
    vuint8m2_t cls = __riscv_vmerge_vxm_u8m2(vzero, 1u, acc, l);
    cls = __riscv_vmerge_vxm_u8m2(cls, 2u, need, l);
    __riscv_vse8_v_u8m2(dst, cls, l);
}
#endif

/* Vectorized per-triangle clip classification from precomputed vertex outcodes:
 * tri_cls[t] = 0 (trivial reject), 1 (trivial accept), 2 (needs clipping). */
static void sg_clip_classify_tris(const uint8_t *outcode, GLenum mode, int ntri,
                                  uint8_t *tri_cls, int *n_accept_out, int *n_clip_out)
{
    int n_accept = 0, n_clip = 0;
#if SG_DRAW_RVV
    const size_t vlmax = SG_DRAW_VLMAX_E8M2;
    vuint8m2_t vzero = __riscv_vmv_v_x_u8m2(0u, vlmax);
    int t = 0;
    if (mode == GL_TRIANGLES) {
        for (; ntri - t >= (int)vlmax; t += (int)vlmax) {
            vuint8m2x3_t seg = __riscv_vlseg3e8_v_u8m2x3(outcode + (size_t)t * 3u, vlmax);
            sg_clip_classify_chunk_e8m2(__riscv_vget_v_u8m2x3_u8m2(seg, 0),
                                        __riscv_vget_v_u8m2x3_u8m2(seg, 1),
                                        __riscv_vget_v_u8m2x3_u8m2(seg, 2),
                                        vzero, tri_cls + t, &n_accept, &n_clip, vlmax);
        }
        if (t < ntri) {
            size_t l = __riscv_vsetvl_e8m2((size_t)(ntri - t));
            vuint8m2x3_t seg = __riscv_vlseg3e8_v_u8m2x3(outcode + (size_t)t * 3u, l);
            sg_clip_classify_chunk_e8m2(__riscv_vget_v_u8m2x3_u8m2(seg, 0),
                                        __riscv_vget_v_u8m2x3_u8m2(seg, 1),
                                        __riscv_vget_v_u8m2x3_u8m2(seg, 2),
                                        vzero, tri_cls + t, &n_accept, &n_clip, l);
        }
    } else if (mode == GL_TRIANGLE_STRIP) {
        for (; ntri - t >= (int)vlmax; t += (int)vlmax) {
            sg_clip_classify_chunk_e8m2(__riscv_vle8_v_u8m2(outcode + t, vlmax),
                                        __riscv_vle8_v_u8m2(outcode + t + 1, vlmax),
                                        __riscv_vle8_v_u8m2(outcode + t + 2, vlmax),
                                        vzero, tri_cls + t, &n_accept, &n_clip, vlmax);
        }
        if (t < ntri) {
            size_t l = __riscv_vsetvl_e8m2((size_t)(ntri - t));
            sg_clip_classify_chunk_e8m2(__riscv_vle8_v_u8m2(outcode + t, l),
                                        __riscv_vle8_v_u8m2(outcode + t + 1, l),
                                        __riscv_vle8_v_u8m2(outcode + t + 2, l),
                                        vzero, tri_cls + t, &n_accept, &n_clip, l);
        }
    } else {
        vuint8m2_t o0 = __riscv_vmv_v_x_u8m2(outcode[0], vlmax);
        for (; ntri - t >= (int)vlmax; t += (int)vlmax) {
            sg_clip_classify_chunk_e8m2(o0,
                                        __riscv_vle8_v_u8m2(outcode + t + 1, vlmax),
                                        __riscv_vle8_v_u8m2(outcode + t + 2, vlmax),
                                        vzero, tri_cls + t, &n_accept, &n_clip, vlmax);
        }
        if (t < ntri) {
            size_t l = __riscv_vsetvl_e8m2((size_t)(ntri - t));
            sg_clip_classify_chunk_e8m2(o0,
                                        __riscv_vle8_v_u8m2(outcode + t + 1, l),
                                        __riscv_vle8_v_u8m2(outcode + t + 2, l),
                                        vzero, tri_cls + t, &n_accept, &n_clip, l);
        }
    }
#else
    for (int t = 0; t < ntri; ++t) {
        int a, b, c;
        if (mode == GL_TRIANGLES) { a = 3 * t; b = 3 * t + 1; c = 3 * t + 2; }
        else if (mode == GL_TRIANGLE_STRIP) { a = t; b = t + 1; c = t + 2; }
        else { a = 0; b = t + 1; c = t + 2; }
        uint8_t oa = outcode[a], ob = outcode[b], oc = outcode[c];
        if ((oa & ob & oc) & SGL_OC_REJECT_MASK) {
            tri_cls[t] = 0u;
        } else if (((oa | ob | oc) & SGL_OC_CLIP_MASK) == 0u) {
            tri_cls[t] = 1u;
            ++n_accept;
        } else {
            tri_cls[t] = 2u;
            ++n_clip;
        }
    }
#endif
    *n_accept_out = n_accept;
    *n_clip_out = n_clip;
}

/* ---- near-plane clip across harts ------------------------------------------
 * Only triangles classified as tri_cls==2 actually re-run VS + frustum clip.
 * Gate MT on n_clip (not raw ntri) so draws with only a few straddling
 * triangles never pay a 7-hart wakeup, and partition the compact clip_tris[]
 * list evenly across harts for perfect load balance before merging in exact
 * original triangle order (bit-identical to serial). */
int sgl_clip_mt = 1;                   /* 0 = always serial (A/B: BAREMETAL_TILE_AB=6) */
int sgl_clip_mt_min_tris = 48;

typedef struct {
    const sg_draw_context *dc; glsl_program *gp; const sgl_pvert *pv;
    const int *idx;
    const int *clip_tris;
    int nvary, vstride; unsigned int vary_mask;
    GLenum mode; int n_clip; int per_tri; int shadow_tmo;
    sgl_pvert *pv_clip; float *vb2;
    uint8_t *clip_out_n;
} sg_clip_mt_ctx;

static int sg_clip_mt_range(int count, int worker, int nworkers, int *lo, int *hi)
{
    if (count <= 0 || nworkers <= 0 || worker < 0 || worker >= nworkers)
        return 0;
    int q = count / nworkers;
    int r = count % nworkers;
    int a = worker * q + (worker < r ? worker : r);
    int b = a + q + (worker < r ? 1 : 0);
    if (a >= b) return 0;
    *lo = a;
    *hi = b;
    return 1;
}

static inline void sg_clip_src_index(GLenum mode, int t, int *a, int *b, int *c)
{
    if (mode == GL_TRIANGLES) { *a = 3 * t; *b = 3 * t + 1; *c = 3 * t + 2; }
    else if (mode == GL_TRIANGLE_STRIP) {
        if (t & 1) { *a = t + 1; *b = t; *c = t + 2; } else { *a = t; *b = t + 1; *c = t + 2; }
    } else { *a = 0; *b = t + 1; *c = t + 2; }
}

static void sg_clip_mt_work(void *vctx, int worker, int nworkers)
{
    sg_clip_mt_ctx *m = (sg_clip_mt_ctx *)vctx;
    int lo, hi;
    if (worker >= SGL_MT_MAXHARTS) return;
    if (!sg_clip_mt_range(m->n_clip, worker, nworkers, &lo, &hi)) return;
    sg_clip_cache_entry cache[SG_CLIP_CACHE_SIZE];
    sg_clip_ctx cc = { m->dc, m->gp, m->pv, NULL, m->idx, m->nvary, m->vstride,
                       m->vary_mask, NULL, NULL, 0, 0u, m->per_tri,
                       (size_t)SGL_CLIP_MAXV * (size_t)m->vstride,
                       sgl_clip_cache_enabled ? cache : NULL, 0,
                       m->shadow_tmo };
    for (int k = lo; k < hi; ++k) {
        int a, b, c;
        sg_clip_src_index(m->mode, m->clip_tris[k], &a, &b, &c);
        cc.pv_out = m->pv_clip + (size_t)k * (size_t)m->per_tri;
        cc.vb_out = m->vb2 ? (m->vb2 + (size_t)k * (size_t)SGL_CLIP_MAXV * (size_t)m->vstride) : NULL;
        cc.out_verts = 0;
        cc.vb_cursor = 0u;
        m->clip_out_n[k] = (uint8_t)sg_clip_tri_only(&cc, a, b, c);
    }
}

/* Returns the merged vertex count in pv2, or -1 when MT was not taken. */
static __attribute__((noinline)) int sg_clip_mt_run(
    const sg_draw_context *dc, glsl_program *gp, const sgl_pvert *pv,
    const uint8_t *tri_cls, const int *idx, int nvary, int vstride,
    unsigned int vary_mask, GLenum mode, int ntri, int n_clip, int shadow_tmo,
    sgl_pvert *pv2, float *vb2)
{
    extern int sgl_mt_tile_ab, sgl_mt_tile_ab_phase;
    int on = sgl_clip_mt;
    if (sgl_mt_tile_ab == 6) on = !(sgl_mt_tile_ab_phase & 1);
    if (!on || n_clip < sgl_clip_mt_min_tris || sg_mt_sched_busy()) return -1;
    int nh = sg_mt_sched_nharts();
    if (nh < 2) return -1;

    const int per_tri = 3 * (SGL_CLIP_MAXV - 2);
    size_t mt_mark = sg_frame_mark();
    int *clip_tris = sg_frame_alloc_array((size_t)n_clip, sizeof(*clip_tris));
    sgl_pvert *pv_clip = sg_frame_alloc_array((size_t)n_clip * (size_t)per_tri, sizeof(*pv_clip));
    uint8_t *clip_out_n = sg_frame_alloc_array((size_t)n_clip, sizeof(*clip_out_n));
    if (!clip_tris || !pv_clip || !clip_out_n) {
        sg_frame_rewind(mt_mark);
        return -1;
    }
    int k = 0;
    for (int t = 0; t < ntri; ++t) {
        if (tri_cls[t] == 2u) clip_tris[k++] = t;
    }

    sg_clip_mt_ctx m = { dc, gp, pv, idx, clip_tris, nvary, vstride, vary_mask,
                         mode, n_clip, per_tri, shadow_tmo, pv_clip, vb2, clip_out_n };
    { SG_NSZ_SCOPE(clip_mt); sg_mt_sched_run(sg_clip_mt_work, &m); }

    int total = 0;
    k = 0;
    if (mode == GL_TRIANGLES) {
        for (int t = 0; t < ntri; ) {
            uint8_t cls = tri_cls[t];
            if (cls == 0u) { ++t; continue; }
            if (cls == 1u) {
                int run_start = t++;
                while (t < ntri && tri_cls[t] == 1u) ++t;
                int nv = (t - run_start) * 3;
                sg_pvert_copy(pv2 + total, pv + run_start * 3, nv);
                total += nv;
            } else {
                int nv = (int)clip_out_n[k];
                if (nv > 0) {
                    sg_pvert_copy(pv2 + total, pv_clip + (size_t)k * (size_t)per_tri, nv);
                    total += nv;
                }
                ++k;
                ++t;
            }
        }
    } else {
        for (int t = 0; t < ntri; ++t) {
            uint8_t cls = tri_cls[t];
            if (cls == 0u) continue;
            if (cls == 1u) {
                int a, b, c;
                sg_clip_src_index(mode, t, &a, &b, &c);
                pv2[total++] = pv[a];
                pv2[total++] = pv[b];
                pv2[total++] = pv[c];
            } else {
                int nv = (int)clip_out_n[k];
                if (nv > 0) {
                    sg_pvert_copy(pv2 + total, pv_clip + (size_t)k * (size_t)per_tri, nv);
                    total += nv;
                }
                ++k;
            }
        }
    }
    sg_frame_rewind(mt_mark);
    return total;
}

/* Out-of-line serial clip pass (keeps 5KB sg_clip_cache_entry[256] off
 * draw_prog_clip's stack for the zero-clip / MT fast paths). */
static __attribute__((noinline)) int sg_clip_serial_run(
    const sg_draw_context *dc, glsl_program *gp, const sgl_pvert *pv,
    const uint8_t *tri_cls, const int *idx, int nvary, int vstride,
    unsigned int vary_mask, GLenum mode, int ntri, int cap, size_t vb_cap_floats,
    int shadow_tmo, sgl_pvert *pv2, float *vb2)
{
    sg_clip_cache_entry cache[SG_CLIP_CACHE_SIZE];
    sg_clip_ctx cc = { dc, gp, pv, NULL, idx, nvary, vstride, vary_mask,
                       pv2, vb2, 0, 0u, cap, vb_cap_floats,
                       sgl_clip_cache_enabled ? cache : NULL, 0, shadow_tmo };
    if (mode == GL_TRIANGLES) {
        for (int t = 0; t < ntri; ) {
            uint8_t cls = tri_cls[t];
            if (cls == 0u) { ++t; continue; }
            if (cls == 1u) {
                int run_start = t++;
                while (t < ntri && tri_cls[t] == 1u) ++t;
                int nv = (t - run_start) * 3;
                if (cc.out_verts + nv <= cc.cap_verts) {
                    sg_pvert_copy(cc.pv_out + cc.out_verts, pv + run_start * 3, nv);
                    cc.out_verts += nv;
                }
            } else {
                sg_clip_tri_only(&cc, 3 * t, 3 * t + 1, 3 * t + 2);
                ++t;
            }
        }
    } else {
        for (int t = 0; t < ntri; ++t) {
            uint8_t cls = tri_cls[t];
            if (cls == 0u) continue;
            int a, b, c;
            sg_clip_src_index(mode, t, &a, &b, &c);
            if (cls == 1u) {
                sg_clip_push(&cc, &pv[a]);
                sg_clip_push(&cc, &pv[b]);
                sg_clip_push(&cc, &pv[c]);
            } else {
                sg_clip_tri_only(&cc, a, b, c);
            }
        }
    }
    return cc.out_verts;
}

/* Out-of-line clip path: vectorized vertex outcodes + vectorized triangle
 * classification before allocating pv2/vb2 or waking workers.
 * Returns clipped vertex count (>= 0), or -1 on OOM. */
static __attribute__((noinline)) int draw_prog_clip(
    const sg_draw_context *dc, glsl_program *gp,
    GLenum mode, GLsizei count, const int *idx,
    int nvary, int vstride, unsigned int vary_live,
    int fb_w, int fb_h, int offscreen_ok,
    sgl_pvert **pv_io)
{
    size_t triangles = mode == GL_TRIANGLES ? (size_t)count / 3 : (size_t)count - 2;
    const size_t verts_per_tri = 3 * (SGL_CLIP_MAXV - 2);
    if (triangles == 0u) return 0;
    if (triangles > (size_t)INT_MAX / verts_per_tri) {
        set_err(GL_OUT_OF_MEMORY);
        return -1;
    }
    const int ntri = (int)triangles;
    const sgl_pvert *pv_in = *pv_io;

    alignas(SG_RVV_ALIGN) uint8_t oc_stack[1024];
    alignas(SG_RVV_ALIGN) uint8_t cls_stack[512];
    size_t tmp_mark = sg_frame_mark();
    int used_arena_tmp = 0;
    uint8_t *outcode = oc_stack;
    uint8_t *tri_cls = cls_stack;
    if ((size_t)count > sizeof(oc_stack)) {
        outcode = sg_frame_alloc_array((size_t)count, sizeof(*outcode));
        used_arena_tmp = 1;
    }
    if ((size_t)ntri > sizeof(cls_stack)) {
        tri_cls = sg_frame_alloc_array((size_t)ntri, sizeof(*tri_cls));
        used_arena_tmp = 1;
    }
    if (!outcode || !tri_cls) {
        if (used_arena_tmp) sg_frame_rewind(tmp_mark);
        set_err(GL_OUT_OF_MEMORY);
        return -1;
    }

    sgl_clip_outcodes_pv(pv_in, (int)count, C.depth_near, C.depth_far,
                         fb_w, fb_h, offscreen_ok, outcode);
    int n_accept = 0, n_clip = 0;
    sg_clip_classify_tris(outcode, mode, ntri, tri_cls, &n_accept, &n_clip);

    /* Fast path 1: every triangle trivially rejected (zero alloc, zero copy). */
    if (n_accept == 0 && n_clip == 0) {
        if (used_arena_tmp) sg_frame_rewind(tmp_mark);
        return 0;
    }
    /* Fast path 2: every triangle trivially accepted in GL_TRIANGLES (zero copy!). */
    if (n_clip == 0 && n_accept == ntri && mode == GL_TRIANGLES) {
        if (used_arena_tmp) sg_frame_rewind(tmp_mark);
        return ntri * 3;
    }
    /* Fast path 3: zero triangles need clipping (only trivial accept/reject).
     * Exact pv2 sizing, ZERO vb2 allocation, ZERO clip cache, ZERO MT wakeup. */
    if (n_clip == 0) {
        size_t out_n = (size_t)n_accept * 3u;
        sgl_pvert *pv2 = sg_frame_alloc_array(out_n, sizeof(*pv2));
        if (!pv2) {
            set_err(GL_OUT_OF_MEMORY);
            return -1;
        }
        int total = 0;
        if (mode == GL_TRIANGLES) {
            for (int t = 0; t < ntri; ) {
                if (tri_cls[t] == 0u) { ++t; continue; }
                int run_start = t++;
                while (t < ntri && tri_cls[t] == 1u) ++t;
                int nv = (t - run_start) * 3;
                sg_pvert_copy(pv2 + total, pv_in + run_start * 3, nv);
                total += nv;
            }
        } else {
            for (int t = 0; t < ntri; ++t) {
                if (tri_cls[t] == 0u) continue;
                int a, b, c;
                sg_clip_src_index(mode, t, &a, &b, &c);
                pv2[total++] = pv_in[a];
                pv2[total++] = pv_in[b];
                pv2[total++] = pv_in[c];
            }
        }
        *pv_io = pv2;
        return total;
    }

    /* Path 4: n_clip > 0. Allocate tight pv2 & vb2 sized strictly for n_accept + n_clip. */
    size_t capacity = (size_t)n_accept * 3u + (size_t)n_clip * verts_per_tri;
    int cap = (int)capacity;
    size_t vb_verts = (size_t)n_clip * (size_t)SGL_CLIP_MAXV;
    size_t vb_cap_floats = vstride > 0 ? vb_verts * (size_t)vstride : 0u;
    sgl_pvert *pv2 = sg_frame_alloc_array(capacity, sizeof(*pv2));
    float *vb2 = (pv2 && vstride > 0)
        ? sg_frame_alloc_array(vb_verts, sizeof(*vb2) * (size_t)vstride) : NULL;
    if (!pv2 || (vstride > 0 && !vb2)) {
        set_err(GL_OUT_OF_MEMORY);
        return -1;
    }

    int shadow_tmo = gp->vs_shadow_tmo;
    int mt_out = sg_clip_mt_run(dc, gp, pv_in, tri_cls, idx, nvary, vstride, vary_live,
                                mode, ntri, n_clip, shadow_tmo, pv2, vb2);
    int out_verts = (mt_out >= 0) ? mt_out
        : sg_clip_serial_run(dc, gp, pv_in, tri_cls, idx, nvary, vstride, vary_live,
                             mode, ntri, cap, vb_cap_floats, shadow_tmo, pv2, vb2);
    *pv_io = pv2;
    return out_verts;
}

/* Cold diagnostic probe for heatHaze draws (bm_sglDbgDraws 1): kept out of
 * draw_prog() so its stack locals and printf calls never inflate hot-path spills. */
static __attribute__((noinline)) void sgl_dbg_probe_heathaze(
    const glsl_program *gp, unsigned long draw_no, GLsizei count, const int *idx)
{
    const char *hz_kname = glsl_kernel_name(gp);
    if (!hz_kname || (strcmp(hz_kname, "heathaze") && strcmp(hz_kname, "heathaze_mask")))
        return;
    int hz_loc = -1;
    if (C.cur_program && C.cur_program < MAX_PROGRAMS) {
        prog_obj *po = &g_programs[C.cur_program];
        for (int b = 0; b < po->nabind; ++b)
            if (!strcmp(po->abind[b].name, "_gl4es_MultiTexCoord0")) {
                int loc = po->abind[b].index;
                if (loc >= 0 && loc < SGL_MAX_VERTEX_ATTRIBS) hz_loc = loc;
                break;
            }
    }
    if (hz_loc < 0) return;
    const attrib_t *a = &C.attribs[hz_loc];
    static const float hz_tdef[4] = {0, 0, 0, 0};
    float uv0[2] = {0, 0}, uv1[2] = {0, 0};
    int i0 = idx ? idx[0] : 0;
    int i1 = (count > 1) ? (idx ? idx[1] : 1) : i0;
    fetch(a, i0, uv0, 2, hz_tdef);
    fetch(a, i1, uv1, 2, hz_tdef);
    int comp = (int)attrib_component_size(a->type);
    int strd = a->stride ? a->stride : a->size * comp;
    size_t need = (size_t)a->size * comp;
    uintptr_t base = (uintptr_t)a->ptr, addr0 = 0, addr1 = 0;
    char path = '?';
    if (!a->enabled) path = 'D';
    else if (a->buffer && a->buffer < MAX_BUFFERS && g_buffers[a->buffer].data) {
        uintptr_t off0 = base + (size_t)i0 * strd, off1 = base + (size_t)i1 * strd;
        addr0 = (uintptr_t)g_buffers[a->buffer].data + off0;
        addr1 = (uintptr_t)g_buffers[a->buffer].data + off1;
        path = (off0 + need > g_buffers[a->buffer].size) ? 'V' : 'v';
    } else if (!a->ptr) {
        path = 'N';
    } else {
        addr0 = base + (size_t)i0 * strd; addr1 = base + (size_t)i1 * strd;
        path = 'c';
#if defined(SGL_BAREMETAL)
        if (addr0 < (uintptr_t)0x80000000UL || addr0 + need > sgl_ram_hi()) path = 'B';
#endif
    }
    printf("[hz] draw=%lu %s loc=%d en=%d buf=%u | ptr=%p strd=%d type=0x%x size=%d norm=%d cur=%d"
           " | count=%d i0=%d i1=%d addr0=%p addr1=%p path=%c | v0=(%.5g,%.5g) v1=(%.5g,%.5g)\n",
           draw_no, hz_kname, hz_loc, a->enabled, (unsigned)a->buffer,
           a->ptr, strd, (unsigned)a->type, a->size, a->normalized, a->has_cur,
           (int)count, i0, i1, (void *)addr0, (void *)addr1, path,
           uv0[0], uv0[1], uv1[0], uv1[1]);
}

typedef struct {
    const attrib_t *attribs;
    const sgl_tex *const *samplers;
} sg_native_draw_input;

static __attribute__((noinline)) void draw_prog(
    GLenum mode, GLsizei count, const int *idx, glsl_program *gp,
    unsigned long draw_no, int min_vi, int max_vi, int known_sequential,
    const sg_native_draw_input *native)
{
    SG_NSZ_BEGIN(draw_prep);   /* context, sampler/attribute binding, arena allocs */
    sg_draw_context dc;
    draw_context_init(&dc);
    if (native) dc.attribs = native->attribs;
    dc.known_sequential = (uint8_t)(known_sequential != 0);
    int dbg_selected = sgl_diag_draw_selected(draw_no);
    int nvary_shader = glsl_num_varying_floats(gp);
    if (nvary_shader > SGL_MAX_VARY) nvary_shader = SGL_MAX_VARY;
    if (nvary_shader < 0) nvary_shader = 0;
    int has_discard = glsl_fs_has_discard(gp);
    int effective_cmask = (dc.fb && dc.fb->color) ? C.color_mask : 0;
    int depth_only = (mode >= GL_TRIANGLES) && (effective_cmask == 0) && !has_discard;
    int nvary = depth_only ? 0 : nvary_shader;
    int vstride = nvary;

    sg_frag_ctx fc;
    fc.gp = gp;
    fc.ustore = NULL;
    fc.batch_mip_count = 0;
    if (native && native->samplers) {
        memcpy(fc.samplers, native->samplers, sizeof(fc.samplers));
    } else {
        memset(fc.samplers, 0, sizeof(fc.samplers));
        unsigned cube_units = gp->cube_sampler_mask;
        unsigned used_units = gp->used_sampler_mask & ((1u << MAX_TEXUNITS) - 1u);
        while (used_units) {
            int u = sgl_ctz32(used_units);
            used_units &= used_units - 1u;
            GLuint t = (cube_units & (1u << u)) ? C.unit_cube[u] : C.unit_tex[u];
            if (t && t < MAX_TEXTURES && g_textures[t].used && tex_has_storage(&g_textures[t]))
                fc.samplers[u] = &g_textures[t].tex;
        }
    }

    if (!native && C.cur_program && C.cur_program < MAX_PROGRAMS) {
        prog_obj *po = &g_programs[C.cur_program];
        int cloc = po->color_attrib_loc;
        if (cloc >= 0 && !C.attribs[cloc].enabled && !C.attribs[cloc].has_cur) {
            C.attribs[cloc].cur[0] = C.attribs[cloc].cur[1] =
            C.attribs[cloc].cur[2] = C.attribs[cloc].cur[3] = 1.f;
            C.attribs[cloc].has_cur = 1;
        }
    }

    if (mode < GL_TRIANGLES) {
        sgl_drawstate st = {0};
        fill_drawstate(&st);
        st.has_discard = has_discard;
        SG_NSZ_END(draw_prep);
        sg_framebin_barrier();
        draw_points_lines(&dc, mode, count, idx, gp, nvary, &st, sg_frag_cb_scalar, &fc);
        return;
    }

    if (dbg_selected)
        sgl_dbg_probe_heathaze(gp, draw_no, count, idx);

    size_t draw_mark = sg_frame_mark();
    sgl_pvert *pv = sg_frame_alloc_array((size_t)count, sizeof(*pv));
    float *vb = (pv && vstride > 0)
        ? sg_frame_alloc_array((size_t)count, sizeof(*vb) * (size_t)vstride) : NULL;
    if (!pv || (vstride > 0 && !vb)) { sg_frame_rewind(draw_mark); set_err(GL_OUT_OF_MEMORY); return; }
    if (dbg_selected && sgl_dbg_draw_detail >= 2) {
        sgl_dbg_print_attr_bounds(&dc, idx, count, SGL_ATTRIB_POSITION);
        sgl_dbg_print_attr_bounds(&dc, idx, count, SGL_ATTRIB_COLOR);
        sgl_dbg_print_attr_bounds(&dc, idx, count, SGL_ATTRIB_TEXCOORD);
        for (int loc = 3; loc < SGL_MAX_VERTEX_ATTRIBS; ++loc) {
            if (dc.attribs[loc].enabled || dc.attribs[loc].ptr || dc.attribs[loc].has_cur)
                sgl_dbg_print_attr_bounds(&dc, idx, count, loc);
        }
    }
    int fs_simt_ok = glsl_fs_simt_ok(gp);
    unsigned int raw_live = depth_only ? 0u : glsl_fs_vary_live_mask(gp);
    unsigned int deriv_mask = 0u;
    if (!depth_only && sgl_batch_inputs_prune)
        deriv_mask = glsl_fs_sampler_derivative_mask(gp, fc.samplers);
    unsigned int vary_live = 0u;
#if SG_DRAW_RVV
    {
        extern int sgl_vary_liveness_enabled;
        if (nvary > 0 && sgl_vary_liveness_enabled && fs_simt_ok && raw_live &&
            !(has_discard && C.stencil_test && dc.fb && dc.fb->stencil)) {
            unsigned int all_v = (nvary >= 32) ? ~0u : ((1u << nvary) - 1u);
            unsigned int need = raw_live;
            if (sgl_batch_inputs_prune)
                need |= deriv_mask;
            if (glsl_fs_alpha_zero_if_color_zero(gp) && nvary >= 4)
                need |= (1u << 3);
            need &= all_v;
            if (need && need != all_v)
                vary_live = need;
        }
    }
#endif
    sg_prepare_fast_attrs(&dc, gp, min_vi, max_vi);
    SG_NSZ_END(draw_prep);
    uint64_t pf_t0 = sgl_prof_now();
    {
        sg_vertex_batch_desc vdesc;
        vdesc.gp = gp;
        vdesc.vstride = vstride;
        vdesc.nvary_out = nvary;
        vdesc.vary_mask = vary_live;
        vdesc.vp_x = dc.vp_x;
        vdesc.vp_y = dc.vp_y;
        vdesc.vp_w = dc.vp_w;
        vdesc.vp_h = dc.vp_h;
        vdesc.depth_near = C.depth_near;
        vdesc.depth_far = C.depth_far;
        vdesc.fetch = sg_vertex_attr_fetch_cb;
        vdesc.fetch_batch = sg_vertex_attr_fetch_batch_cb;
        vdesc.fetch_ctx = &dc;
        vdesc.known_sequential = known_sequential;
        sg_vertex_prog_batch_ex(count, idx, pv, vb, &vdesc);
    }
    if (sgl_prof_enabled) { sgl_prof_vertex += sgl_prof_now() - pf_t0; sgl_prof_draws++; sgl_prof_tris += (uint64_t)(count / 3); }
    uint64_t pf_clip = sgl_prof_now();
    SG_NSZ_BEGIN(draw_clip);
    /* C3: near-plane clip + whole-draw trivial accept/reject prescan. */
    if (count >= 3) {
        int fb_w = dc.fb ? dc.fb->w : 0;
        int fb_h = dc.fb ? dc.fb->h : 0;
        int offscreen_ok = (fb_w > 0 && fb_h > 0 && dc.vp_w > 0 && dc.vp_h > 0 &&
                            dc.vp_x >= 0 && dc.vp_y >= 0 &&
                            dc.vp_x + dc.vp_w <= fb_w && dc.vp_y + dc.vp_h <= fb_h);
        int prescan = sgl_clip_prescan_pv(pv, (int)count, C.depth_near, C.depth_far,
                                          fb_w, fb_h, offscreen_ok);
        if (prescan == 2) {
            sg_frame_rewind(draw_mark);
            if (sgl_prof_enabled) sgl_prof_clip += sgl_prof_now() - pf_clip;
            SG_NSZ_END(draw_clip);
            return;   /* entire draw behind near / camera / off-screen */
        }
        if (prescan == 1) {
            int out_verts = draw_prog_clip(&dc, gp, mode, count, idx,
                                           nvary, vstride, vary_live,
                                           fb_w, fb_h, offscreen_ok, &pv);
            if (out_verts < 0) {
                if (sgl_prof_enabled) sgl_prof_clip += sgl_prof_now() - pf_clip;
                SG_NSZ_END(draw_clip);
                return;
            }
            count = (GLsizei)out_verts;
            mode = GL_TRIANGLES;
            if (count < 3) {
                sg_frame_rewind(draw_mark);
                if (sgl_prof_enabled) sgl_prof_clip += sgl_prof_now() - pf_clip;
                SG_NSZ_END(draw_clip);
                return;   /* clipped away entirely */
            }
        }
    }

    if (sgl_prof_enabled) sgl_prof_clip += sgl_prof_now() - pf_clip;
    SG_NSZ_END(draw_clip);
    SG_NSZ_BEGIN(draw_state);  /* packet build: drawstate, shader queries, transparency test */
    if (dbg_selected) {
        sgl_dbg_print_projected(draw_no, mode, pv, count);
        printf("[sgldbg]   layout nvary=%d color_mask=0x%x discard=%d\n",
               nvary, C.color_mask, has_discard);
    }

#if !defined(SGL_BAREMETAL)
    if (getenv("SGL_TRACE") && count >= 3) {
        fprintf(stderr, "[sgl draw] mode=%u count=%d nvary=%d depth=%d blend=%d  v0=(%.2f,%.2f z=%.2f iw=%.3f) v1=(%.2f,%.2f) v2=(%.2f,%.2f)\n",
                mode, count, nvary, C.depth_test, C.blend_mode,
                pv[0].x, pv[0].y, pv[0].z, pv[0].invw, pv[1].x, pv[1].y, pv[2].x, pv[2].y);
        for (int i = 0; i < SGL_MAX_VERTEX_ATTRIBS; ++i)
            if (C.attribs[i].enabled || C.attribs[i].ptr)
                fprintf(stderr, "   [attr %d] en=%d buf=%u size=%d type=0x%x stride=%d ptr=%p\n",
                        i, C.attribs[i].enabled, C.attribs[i].buffer, C.attribs[i].size,
                        C.attribs[i].type, C.attribs[i].stride, C.attribs[i].ptr);
    }
#endif

    int fs_cost = glsl_fs_cost(gp);
#if !defined(SGL_BAREMETAL)
    (void)fs_cost;
#endif
    if (sgl_diag_enabled) {
        sgl_dbg_draw_glsl++;
        if (fs_simt_ok) sgl_dbg_draw_simt++;
        else sgl_dbg_draw_scalar++;
    }

    sg_draw_packet draw;
    draw.fb = dc.fb;
    fill_drawstate(&draw.state);
    if (depth_only) draw.state.color_mask = 0;
    draw.front_ccw = dc.front_ccw;
    draw.cull_face = dc.cull_face;
    draw.cull_mode = dc.cull_mode;
    draw.nvary = nvary;
    draw.fs_cost = fs_cost;
    draw.fs_simt_ok = fs_simt_ok;
    draw.state.has_discard = has_discard;
    draw.state.vary_live_mask = raw_live;
    if (depth_only) {
        draw.state.derivative_mask = 0u;
        draw.state.skip_derivatives = 1;
        draw.state.skip_fragcoord = 1;
    } else if (sgl_batch_inputs_prune) {
        draw.state.derivative_mask = deriv_mask;
        draw.state.skip_derivatives = deriv_mask == 0u;
        draw.state.skip_fragcoord = !glsl_fs_uses_fragcoord(gp);
    }
    if (glsl_link_dump) {
        int cls = (draw.state.blend == SGL_BLEND_NONE) ? 0
                : (draw.state.blendf.dst_rgb == GL_ONE &&
                   (draw.state.blendf.src_rgb == GL_ONE || draw.state.blendf.src_rgb == GL_SRC_ALPHA)) ? 1 : 2;
        glsl_dbg_record_draw_class(gp, cls);
    }
    draw.fs_scalar = sg_frag_cb_scalar;
    draw.fs_simt = fs_simt_ok ? sg_frag_cb_simt : 0;
    draw.frag_ctx = &fc;
    draw.state.batch_rows_safe = sg_frag_batch_rows_safe(&fc);

    /* Fully-transparent layer: writes only the destination colour -> skip entirely
     * (bit-exact). Covers every dispatch route (immediate / MT / FrameBin) from one
     * point. The GUI/menu cinematic stacks many such layers during fades. */
    if (draw_is_transparent_noop(&draw, gp, pv, count, nvary)) {
        sg_frame_rewind(draw_mark);
        sgl_dbg_draw_skipped_transparent++;   /* per-frame; reset in sgl_prof_frame_report */
        SG_NSZ_END(draw_state);
        return;   /* pv/vb reclaimed above */
    }

    if (sgl_framebin_enabled) {
        /* Defer: record this draw; the whole frame is binned + shaded across
         * harts at present. pv/vb are frame-arena owned (alive until flush). */
        /* HiZ and deferral are mutually exclusive. The pyramid is maintained by
         * hiz_sync_after_draw() below, which the deferred path never reaches, so
         * it would go stale against a depth buffer written later at flush time.
         * Stale-far entries are merely conservative, but glClear seeds the
         * pyramid immediately (sg_state.c) while the clear itself is only
         * replayed at flush -- that ordering can leave entries NEARER than the
         * real buffer, which culls geometry that should be drawn. Rather than
         * carry that risk, drop HiZ while deferring: it only ever fires on
         * LESS/LEQUAL draws, i.e. the depth-fill pass (everything else is
         * GL_EQUAL), and r_useDepthOnlyFill already makes that pass nearly free.
         * Revisit by replaying clears into the pyramid at flush. */
        if (sgl_hiz_enabled) sgl_hiz_enabled = 0;
        SG_NSZ_END(draw_state);
        int recorded;
        { SG_NSZ_SCOPE(draw_record); recorded = sg_framebin_record_draw(&draw, mode, count, pv, gp); }
        if (recorded) return;
        sg_framebin_flush();
    }

    uint64_t pf_td = sgl_prof_now();
    int pf_disp = sg_mt_prog_dispatch(&draw, mode, count, pv,
                                      dc.fb ? dc.fb->w : 0, dc.fb ? dc.fb->h : 0, 1);
    if (sgl_prof_enabled) sgl_prof_dispatch += sgl_prof_now() - pf_td;
    if (pf_disp) {
        hiz_sync_after_draw(&draw, dc.fb, pv, count);
        return;   /* pv/vb are frame-arena owned (reclaimed at present) */
    }
    uint64_t pf_tr = sgl_prof_now();

    if (mode == GL_TRIANGLES) {
        for (GLsizei i = 0; i + 2 < count; i += 3) emit_tri_prog(&pv[i], &pv[i+1], &pv[i+2], &dc, draw.nvary,
                                                                     &draw.state, draw.fs_simt, draw.frag_ctx);
    } else if (mode == GL_TRIANGLE_STRIP) {
        for (GLsizei i = 0; i + 2 < count; ++i) {
            if (i & 1) emit_tri_prog(&pv[i+1], &pv[i], &pv[i+2], &dc, draw.nvary,
                                     &draw.state, draw.fs_simt, draw.frag_ctx);
            else       emit_tri_prog(&pv[i], &pv[i+1], &pv[i+2], &dc, draw.nvary,
                                     &draw.state, draw.fs_simt, draw.frag_ctx);
        }
    } else if (mode == GL_TRIANGLE_FAN) {
        for (GLsizei i = 1; i + 1 < count; ++i) emit_tri_prog(&pv[0], &pv[i], &pv[i+1], &dc, draw.nvary,
                                                                 &draw.state, draw.fs_simt, draw.frag_ctx);
    }
    if (sgl_prof_enabled) sgl_prof_raster += sgl_prof_now() - pf_tr;
    hiz_sync_after_draw(&draw, dc.fb, pv, count);
    /* pv/vb are frame-arena owned (reclaimed at present), not freed per draw. */
}

static __attribute__((noinline)) void draw_builtin_fallback(
    GLenum mode, GLsizei count, const int *idx)
{
    sg_framebin_barrier();   /* Built-in draws are immediate. */
    if (sgl_diag_enabled) sgl_dbg_draw_builtin++;
    sgl_drawstate st = {0};
    sg_draw_context dc;
    draw_context_init(&dc);
    st.tex = current_tex();
    fill_drawstate(&st);

    if (mode < GL_TRIANGLES) {
        draw_points_lines(&dc, mode, count, idx, NULL, 6, &st, shade_builtin, &st);
        return;
    }
    if (mode == GL_TRIANGLES) {
        for (GLsizei i = 0; i + 2 < count; i += 3)
            emit_triangle(&dc, process_vertex(&dc, idx[i]), process_vertex(&dc, idx[i + 1]), process_vertex(&dc, idx[i + 2]), &st);
    } else if (mode == GL_TRIANGLE_STRIP) {
        for (GLsizei i = 0; i + 2 < count; ++i) {
            if (i & 1) emit_triangle(&dc, process_vertex(&dc, idx[i + 1]), process_vertex(&dc, idx[i]), process_vertex(&dc, idx[i + 2]), &st);
            else       emit_triangle(&dc, process_vertex(&dc, idx[i]), process_vertex(&dc, idx[i + 1]), process_vertex(&dc, idx[i + 2]), &st);
        }
    } else if (mode == GL_TRIANGLE_FAN) {
        for (GLsizei i = 1; i + 1 < count; ++i)
            emit_triangle(&dc, process_vertex(&dc, idx[0]), process_vertex(&dc, idx[i]), process_vertex(&dc, idx[i + 1]), &st);
    }
}

static void draw_indexed(GLenum mode, GLsizei count, const int *idx,
                         unsigned long draw_no, GLenum index_type, GLint first, int indexed,
                         int min_vi, int max_vi, int known_sequential)
{
    SG_NSZ_SCOPE(draw);
    GLsizei minimum = mode == GL_POINTS ? 1 : mode < GL_TRIANGLES ? 2 : 3;
    if (!C.fb || count < minimum) return;
    if (sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE) {
        set_err(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    if (sgl_diag_draw_selected(draw_no)) {
        sg_draw_context dc;
        draw_context_init(&dc);
        sgl_dbg_print_draw_header(draw_no, mode, count, index_type, first, indexed);
        sgl_dbg_print_index_sample(idx, count);
        if (sgl_dbg_draw_detail >= 1) sgl_dbg_print_attribs(&dc);
    }
    if (sgl_diag_enabled) {
        if (C.framebuffer) sgl_dbg_draw_fbo++; else sgl_dbg_draw_default++;
    }
    glsl_program *gp = cur_gp();
    if (gp) { draw_prog(mode, count, idx, gp, draw_no, min_vi, max_vi, known_sequential, NULL); return; }
    draw_builtin_fallback(mode, count, idx);
}

#include "sgl_stock_arb2_sources.h"

struct sgl_native_arb2_program {
    glsl_program *gp;
};

static const struct {
    const char *name;
    int slot, size;
    GLenum type;
} native_arb2_attributes[] = {
    { "_gl4es_Vertex",           0, 3, GL_FLOAT },
    { "_gl4es_VertexAttrib_8",   8, 2, GL_FLOAT },
    { "_gl4es_VertexAttrib_9",   9, 3, GL_FLOAT },
    { "_gl4es_VertexAttrib_10", 10, 3, GL_FLOAT },
    { "_gl4es_VertexAttrib_11", 11, 3, GL_FLOAT },
    { "_gl4es_Color",            3, 4, GL_UNSIGNED_BYTE },
};

static int native_arb2_uniform(const glsl_program *gp, const char *name,
                              int offset, int sampler)
{
    for (int i = 0; i < gp->nuni; ++i) {
        const glsl_uniform_slot *slot = &gp->uni[i];
        if (!strcmp(slot->name, name))
            return sampler >= 0 ? slot->is_sampler && slot->unit == sampler :
                                  !slot->is_sampler && slot->offset == offset;
    }
    return 0;
}

static int native_arb2_linked_layout(const glsl_program *gp)
{
    if (!gp->vs_kernel || !gp->fs_kernel || strcmp(gp->dbg_kernel_name, "interaction_gl4es") ||
        gp->nvary != 8 || gp->nvaryfloats != 32 || gp->nuni != 25 || gp->fs_has_discard ||
        gp->cube_sampler_mask != 1u || gp->used_sampler_mask != 0x7fu)
        return 0;
    for (int i = 0; i < 8; ++i)
        if (gp->vary[i].offset != i * 4 || gp->vary[i].comp != 4)
            return 0;
    for (size_t i = 0; i < sizeof(native_arb2_attributes) / sizeof(native_arb2_attributes[0]); ++i)
        if (glsl_attrib_location(gp, native_arb2_attributes[i].name) != native_arb2_attributes[i].slot)
            return 0;

    char name[64];
    if (!native_arb2_uniform(gp, "_gl4es_ModelViewProjectionMatrix", 0, -1) ||
        !native_arb2_uniform(gp, "_gl4es_Fragment_ProgramEnv_0", 72, -1) ||
        !native_arb2_uniform(gp, "_gl4es_Fragment_ProgramEnv_1", 76, -1) ||
        !native_arb2_uniform(gp, "_gl4es_Fragment_ProgramEnv_21", 80, -1) ||
        !native_arb2_uniform(gp, "_gl4es_SamplerCube_0", -1, 0))
        return 0;
    for (int i = 4; i <= 17; ++i) {
        snprintf(name, sizeof(name), "_gl4es_Vertex_ProgramEnv_%d", i);
        if (!native_arb2_uniform(gp, name, i * 4, -1))
            return 0;
    }
    for (int i = 1; i <= 6; ++i) {
        snprintf(name, sizeof(name), "_gl4es_Sampler2D_%d", i);
        if (!native_arb2_uniform(gp, name, -1, i))
            return 0;
    }
    return 1;
}

sgl_native_arb2_program *sgl_native_arb2_create(void)
{
    char err[192];
    glsl_program *gp = glsl_program_create();
    if (!gp) return NULL;
    for (size_t i = 0; i < sizeof(native_arb2_attributes) / sizeof(native_arb2_attributes[0]); ++i)
        glsl_bind_attrib(gp, native_arb2_attributes[i].slot, native_arb2_attributes[i].name);

    if (glsl_attach_source(gp, 0, interaction_vs, err, sizeof(err)) &&
        glsl_attach_source(gp, 1, interaction_fs, err, sizeof(err)) &&
        glsl_link(gp, err, sizeof(err)) && native_arb2_linked_layout(gp)) {
        sgl_native_arb2_program *p = malloc(sizeof(*p));
        if (p) {
            p->gp = gp;
            return p;
        }
    }
    glsl_program_destroy(gp);
    return NULL;
}

void sgl_native_arb2_destroy(sgl_native_arb2_program *program)
{
    if (!program) return;
    sg_framebin_barrier();
    glsl_program_destroy(program->gp);
    free(program);
}

static int native_arb2_geometry(const sgl_native_arb2_geometry *g, attrib_t *attribs,
                                int *min_index, int *max_index)
{
    if (!g->vertices || !g->indices || g->vertex_count <= 0 || !g->stride ||
        g->stride > INT_MAX || g->index_count < 3 || g->index_count % 3 ||
        (size_t)g->vertex_count > g->vertex_bytes / g->stride ||
        (size_t)g->index_count > g->index_bytes / sizeof(*g->indices) ||
        (uintptr_t)g->indices % _Alignof(int) || (uintptr_t)g->vertices % _Alignof(float) ||
        g->stride % _Alignof(float) || (uintptr_t)g->indices > UINTPTR_MAX - g->index_bytes ||
        (uintptr_t)g->vertices > UINTPTR_MAX - g->vertex_bytes)
        return 0;

    const size_t offsets[] = { g->xyz, g->st, g->tangent_s, g->tangent_t, g->normal, g->rgba8 };
    for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
        GLenum type = native_arb2_attributes[i].type;
        int size = native_arb2_attributes[i].size;
        size_t bytes = (size_t)size * attrib_component_size(type);
        if (offsets[i] > g->stride || bytes > g->stride - offsets[i] ||
            (type == GL_FLOAT && offsets[i] % _Alignof(float)))
            return 0;
        attribs[native_arb2_attributes[i].slot] = (attrib_t){
            .enabled = 1, .size = size, .type = type, .normalized = type == GL_UNSIGNED_BYTE,
            .stride = (int)g->stride, .ptr = (const uint8_t *)g->vertices + offsets[i],
        };
    }

    int lo = INT_MAX, hi = 0;
    for (int i = 0; i < g->index_count; ++i) {
        int index = g->indices[i];
        if (index < 0 || index >= g->vertex_count) return 0;
        if (index < lo) lo = index;
        if (index > hi) hi = index;
    }
    *min_index = lo;
    *max_index = hi;
    return 1;
}

int sgl_native_arb2_draw(sgl_native_arb2_program *program,
                         const sgl_native_arb2_packet *packet)
{
    if (!program || !packet || !C.fb || sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE)
        return 0;

    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    for (int u = 0; u < 7; ++u) {
        uint32_t id = packet->texture[u];
        if (!id || id >= MAX_TEXTURES) return 0;
        const tex_obj *obj = &g_textures[id];
        GLenum target = u == 0 ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
        if (!obj->used || obj->target != target || !tex_has_storage(obj) ||
            (u == 0 && obj->cube_mask != 0x3fu))
            return 0;
        samplers[u] = &obj->tex;
    }

    const sgl_native_arb2_geometry *g = &packet->geometry;
    attrib_t attribs[SGL_MAX_VERTEX_ATTRIBS] = {0};
    int min_index, max_index;
    if (!native_arb2_geometry(g, attribs, &min_index, &max_index))
        return 0;

    /* Framebin snapshots ustore and resolved samplers when the draw is queued.
     * The frontend consumes caller-owned vertices and indices before return. */
    glsl_program *gp = program->gp;
    const sgl_native_arb2_uniforms *u = &packet->uniforms;
    memcpy(gp->ustore, u->mvp, sizeof(u->mvp));
    memcpy(gp->ustore + 16, u->vertex_env, sizeof(u->vertex_env));
    memcpy(gp->ustore + 72, u->fragment_env0, sizeof(u->fragment_env0));
    memcpy(gp->ustore + 76, u->fragment_env1, sizeof(u->fragment_env1));
    memcpy(gp->ustore + 80, u->fragment_env21, sizeof(u->fragment_env21));

    sg_native_draw_input input = {attribs, samplers};
    SG_NSZ_SCOPE(draw);
    draw_prog(GL_TRIANGLES, g->index_count, g->indices, gp, sgl_diag_note_draw(),
              min_index, max_index, 0, &input);
    return 1;
}

struct sgl_native_depth_program {
    glsl_program *gp;
    int mvp_offset;
};

static const char native_depth_vs[] =
    "#version 100\n"
    "precision highp float;\n"
    "attribute highp vec4 _gl4es_Vertex;\n"
    "uniform highp mat4 _gl4es_ModelViewProjectionMatrix;\n"
    "void main() {\n"
    "    gl_Position = _gl4es_ModelViewProjectionMatrix * _gl4es_Vertex;\n"
    "}\n";

static const char native_depth_fs[] =
    "#version 100\n"
    "precision highp float;\n"
    "void main() {\n"
    "    gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);\n"
    "}\n";

static int native_depth_layout(const glsl_program *gp, int *mvp_offset)
{
    if (!gp->vs_kernel || gp->fs_has_discard || gp->used_sampler_mask || gp->nvaryfloats > 4)
        return 0;
    if (glsl_attrib_location(gp, "_gl4es_Vertex") != 0)
        return 0;
    for (int i = 0; i < gp->nuni; ++i) {
        const glsl_uniform_slot *slot = &gp->uni[i];
        if (!strcmp(slot->name, "_gl4es_ModelViewProjectionMatrix")) {
            if (slot->is_sampler || slot->type != T_MAT4)
                return 0;
            *mvp_offset = slot->offset;
            return *mvp_offset >= 0 &&
                (size_t)*mvp_offset <= (sizeof(gp->ustore) / sizeof(gp->ustore[0])) - 16u;
        }
    }
    return 0;
}

sgl_native_depth_program *sgl_native_depth_create(void)
{
    char err[192];
    glsl_program *gp = glsl_program_create();
    if (!gp) return NULL;
    glsl_bind_attrib(gp, 0, "_gl4es_Vertex");
    int mvp_offset = -1;
    if (glsl_attach_source(gp, 0, native_depth_vs, err, sizeof(err)) &&
        glsl_attach_source(gp, 1, native_depth_fs, err, sizeof(err)) &&
        glsl_link(gp, err, sizeof(err)) && native_depth_layout(gp, &mvp_offset)) {
        sgl_native_depth_program *program = malloc(sizeof(*program));
        if (program) {
            program->gp = gp;
            program->mvp_offset = mvp_offset;
            return program;
        }
    }
    glsl_program_destroy(gp);
    return NULL;
}

void sgl_native_depth_destroy(sgl_native_depth_program *program)
{
    if (!program) return;
    sg_framebin_barrier();
    glsl_program_destroy(program->gp);
    free(program);
}

int sgl_native_depth_draw(sgl_native_depth_program *program,
                          const sgl_native_depth_packet *packet)
{
    if (!program || !packet || !C.fb || C.fb != C.default_fb || C.framebuffer ||
        C.element_buffer || C.color_mask || !C.depth_test || !C.depth_write ||
        (C.depth_func != GL_LESS && C.depth_func != GL_LEQUAL) ||
        sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE)
        return 0;

    const sgl_native_depth_packet *g = packet;
    if (!g->vertices || !g->indices || g->vertex_count <= 0 || !g->stride ||
        g->stride > INT_MAX || g->index_count < 3 || g->index_count % 3 ||
        (size_t)g->vertex_count > g->vertex_bytes / g->stride ||
        (size_t)g->index_count > g->index_bytes / sizeof(*g->indices) ||
        (uintptr_t)g->indices % _Alignof(int) || (uintptr_t)g->vertices % _Alignof(float) ||
        g->stride % _Alignof(float) || g->xyz % _Alignof(float) ||
        g->xyz > g->stride || sizeof(float) * 3u > g->stride - g->xyz)
        return 0;

    int lo = INT_MAX, hi = 0;
    for (int i = 0; i < g->index_count; ++i) {
        int index = g->indices[i];
        if (index < 0 || index >= g->vertex_count) return 0;
        if (index < lo) lo = index;
        if (index > hi) hi = index;
    }

    attrib_t attribs[SGL_MAX_VERTEX_ATTRIBS] = {0};
    attribs[0] = (attrib_t){
        .enabled = 1, .size = 3, .type = GL_FLOAT, .normalized = 0,
        .stride = (int)g->stride, .ptr = (const uint8_t *)g->vertices + g->xyz,
    };
    memcpy(program->gp->ustore + program->mvp_offset, g->mvp, sizeof(g->mvp));
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    sg_native_draw_input input = {attribs, samplers};
    draw_prog(GL_TRIANGLES, g->index_count, g->indices, program->gp, sgl_diag_note_draw(),
              lo, hi, 0, &input);
    return 1;
}

/* Core ES primitive enums are contiguous from GL_POINTS to GL_TRIANGLE_FAN. */
static int validate_draw(GLenum mode, GLsizei count)
{
    if (mode > GL_TRIANGLE_FAN) { set_err(GL_INVALID_ENUM); return 0; }
    if (count < 0) { set_err(GL_INVALID_VALUE); return 0; }
    return 1;
}

void glDrawArrays(GLenum mode, GLint first, GLsizei count)
{
    GLTRACE("[drawarr] mode=0x%x first=%d count=%d\n", mode, first, count);
    if (!validate_draw(mode, count)) return;
    if (first < 0 || (count > 0 && first > INT_MAX - (count - 1))) {
        set_err(GL_INVALID_VALUE); return;
    }
    if (!count) return;
    alignas(SG_RVV_ALIGN) int idx_stack[64];
    int *idx = (count <= 64) ? idx_stack : sg_frame_alloc_array((size_t)count, sizeof(*idx));
    if (!idx) { set_err(GL_OUT_OF_MEMORY); return; }
#if SG_DRAW_RVV
    {
        const size_t vlmax = SG_DRAW_VLMAX_E32M2;
        vint32m2_t vid = __riscv_vreinterpret_v_u32m2_i32m2(__riscv_vid_v_u32m2(vlmax));
        GLsizei i = 0;
        for (; count - i >= (GLsizei)vlmax; i += (GLsizei)vlmax)
            __riscv_vse32_v_i32m2(idx + i, __riscv_vadd_vx_i32m2(vid, first + i, vlmax), vlmax);
        if (i < count) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
            __riscv_vse32_v_i32m2(idx + i, __riscv_vadd_vx_i32m2(vid, first + i, l), l);
        }
    }
#else
    for (GLsizei i = 0; i < count; ++i) idx[i] = first + i;
#endif
    draw_indexed(mode, count, idx, sgl_diag_note_draw(), 0, first, 0,
                 (int)first, (int)(first + count - 1), 1);
}

void glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices)
{
    GLTRACE("[drawelt] mode=0x%x count=%d\n", mode, count);
    if (!validate_draw(mode, count)) return;
    size_t elem = type == GL_UNSIGNED_BYTE ? 1 : type == GL_UNSIGNED_SHORT ? 2 : 0;
    if (!elem) { set_err(GL_INVALID_ENUM); return; }
    if (!count) return;
    if ((size_t)count > SIZE_MAX / elem) { set_err(GL_OUT_OF_MEMORY); return; }
    const uint8_t *base = indices;
    if (C.element_buffer) {
        const buf_obj *buffer = &g_buffers[C.element_buffer];
        /* A bound element buffer makes indices a byte offset, even without storage. */
        size_t off = (size_t)(uintptr_t)indices;
        if (!buffer->data || off > buffer->size ||
            (size_t)count * elem > buffer->size - off) {
            set_err(GL_INVALID_OPERATION); return;
        }
        base = buffer->data + off;
    } else if (!base) {
        set_err(GL_INVALID_OPERATION); return;
    }

    alignas(SG_RVV_ALIGN) int idx_stack[64];
    int *idx = (count <= 64) ? idx_stack : sg_frame_alloc_array((size_t)count, sizeof(*idx));
    if (!idx) { set_err(GL_OUT_OF_MEMORY); return; }
    int max_vi = 0;
    if (elem == 1) {
#if SG_DRAW_RVV
        const size_t vlmax = SG_DRAW_VLMAX_E32M2;
        vuint32m2_t vmax = __riscv_vmv_v_x_u32m2(0u, vlmax);
        GLsizei i = 0;
        for (; count - i >= (GLsizei)vlmax; i += (GLsizei)vlmax) {
            vuint8mf2_t b = __riscv_vle8_v_u8mf2(base + i, vlmax);
            vuint32m2_t w = __riscv_vzext_vf4_u32m2(b, vlmax);
            __riscv_vse32_v_u32m2((uint32_t *)(idx + i), w, vlmax);
            vmax = __riscv_vmaxu_vv_u32m2(vmax, w, vlmax);
        }
        if (i < count) {
            size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
            vuint8mf2_t b = __riscv_vle8_v_u8mf2(base + i, l);
            vuint32m2_t w = __riscv_vzext_vf4_u32m2(b, l);
            __riscv_vse32_v_u32m2((uint32_t *)(idx + i), w, l);
            vmax = __riscv_vmaxu_vv_u32m2_tu(vmax, vmax, w, l);
        }
        vuint32m1_t r0 = __riscv_vmv_v_x_u32m1(0u, 1);
        max_vi = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredmaxu_vs_u32m2_u32m1(vmax, r0, vlmax));
#else
        for (GLsizei i = 0; i < count; ++i) {
            int v = base[i];
            idx[i] = v;
            if (v > max_vi) max_vi = v;
        }
#endif
    } else {
#if SG_DRAW_RVV
        if (((uintptr_t)base & 1u) == 0u) {
            const uint16_t *src = (const uint16_t *)base;
            const size_t vlmax = SG_DRAW_VLMAX_E32M2;
            vuint32m2_t vmax = __riscv_vmv_v_x_u32m2(0u, vlmax);
            GLsizei i = 0;
            for (; count - i >= (GLsizei)vlmax; i += (GLsizei)vlmax) {
                vuint16m1_t u = __riscv_vle16_v_u16m1(src + i, vlmax);
                vuint32m2_t w = __riscv_vzext_vf2_u32m2(u, vlmax);
                __riscv_vse32_v_u32m2((uint32_t *)(idx + i), w, vlmax);
                vmax = __riscv_vmaxu_vv_u32m2(vmax, w, vlmax);
            }
            if (i < count) {
                size_t l = __riscv_vsetvl_e32m2((size_t)(count - i));
                vuint16m1_t u = __riscv_vle16_v_u16m1(src + i, l);
                vuint32m2_t w = __riscv_vzext_vf2_u32m2(u, l);
                __riscv_vse32_v_u32m2((uint32_t *)(idx + i), w, l);
                vmax = __riscv_vmaxu_vv_u32m2_tu(vmax, vmax, w, l);
            }
            vuint32m1_t r0 = __riscv_vmv_v_x_u32m1(0u, 1);
            max_vi = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredmaxu_vs_u32m2_u32m1(vmax, r0, vlmax));
        } else
#endif
        for (GLsizei i = 0; i < count; ++i) {
            int v = (int)sg_read_u16_le(base + (size_t)i * 2u);
            idx[i] = v;
            if (v > max_vi) max_vi = v;
        }
    }
    draw_indexed(mode, count, idx, sgl_diag_note_draw(), type, 0, 1, 0, max_vi, 0);
}

void glFlush(void) { sg_framebin_flush(); }   /* drain deferred frame (no-op if immediate) */
void glFinish(void) { glFlush(); }

struct sgl_native_shadow_program {
    glsl_program *linked;
    int matrix_location;
};

sgl_native_shadow_program *sgl_native_shadow_create(void)
{
    /* Keep the MVP shader ABI recognized by the ordinary depth/solid VS kernel. */
    const char *vs =
        "attribute highp vec4 _gl4es_Vertex;\n"
        "uniform highp mat4 _gl4es_ModelViewProjectionMatrix;\n"
        "void main() { gl_Position = _gl4es_ModelViewProjectionMatrix * _gl4es_Vertex; }\n";
    const char *fs = "void main() { gl_FragColor = vec4(0.0); }\n";
    glsl_program *gp = glsl_program_create();
    if (!gp) return NULL;
    glsl_bind_attrib(gp, 0, "_gl4es_Vertex");
    char error[128];
    if (glsl_attach_source(gp, 0, vs, error, sizeof(error)) &&
        glsl_attach_source(gp, 1, fs, error, sizeof(error)) &&
        glsl_link(gp, error, sizeof(error)) &&
        glsl_attrib_location(gp, "_gl4es_Vertex") == 0) {
        const int location = glsl_uniform_location(gp, "_gl4es_ModelViewProjectionMatrix");
        if (location >= 0) {
            sgl_native_shadow_program *program = malloc(sizeof(*program));
            if (program) {
                *program = (sgl_native_shadow_program){gp, location};
                return program;
            }
        }
    }
    glsl_program_destroy(gp);
    return NULL;
}

void sgl_native_shadow_destroy(sgl_native_shadow_program *program)
{
    if (!program) return;
    sg_framebin_barrier();
    glsl_program_destroy(program->linked);
    free(program);
}

const void *sgl_native_shadow_buffer_bytes(GLuint name, size_t offset, size_t bytes)
{
    if (!name || name >= MAX_BUFFERS || !bytes) return NULL;
    const buf_obj *buffer = &g_buffers[name];
    if (!buffer->used || !buffer->data || offset > buffer->size || bytes > buffer->size - offset)
        return NULL;
    return buffer->data + offset;
}

static int native_draw_max_index(const int *indices, GLsizei index_count, GLsizei vertex_count)
{
    return native_index_scan(indices, (size_t)index_count, vertex_count, sgl_native_index_rvv);
}

static int native_position_draw(sgl_native_shadow_program *program, const float *positions,
    GLsizei vertex_count, GLsizei stride, int position_size, const int *indices, GLsizei index_count,
    const float mvp[16])
{
    if (!program || !positions || !indices || !mvp || vertex_count < 1 ||
        stride < position_size * (int)sizeof(float) || index_count < 3 || index_count % 3)
        return 0;
    const int max_vi = native_draw_max_index(indices, index_count, vertex_count);
    if (max_vi < 0) return 0;

    const attrib_t attributes[SGL_MAX_VERTEX_ATTRIBS] = {
        [0] = {.enabled = 1, .size = position_size, .type = GL_FLOAT,
               .stride = stride, .ptr = positions},
    };
    const sg_native_draw_input input = {attributes, NULL};
    glsl_uniform(program->linked, program->matrix_location, mvp, 16);
    SG_NSZ_SCOPE(draw);
    draw_prog(GL_TRIANGLES, index_count, indices, program->linked, sgl_diag_note_draw(),
              0, max_vi, 0, &input);
    return 1;
}

int sgl_native_shadow_draw(sgl_native_shadow_program *program, const float *xyzw,
    GLsizei vertex_count, const int *indices, GLsizei index_count, const float mvp[16])
{
    if (!C.fb || !C.fb->stencil || !C.stencil_test || C.color_mask || C.depth_write ||
        sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE)
        return 0;
    return native_position_draw(program, xyzw, vertex_count, 4 * sizeof(float), 4,
                                indices, index_count, mvp);
}

int sgl_direct_draw_indexed(const sgl_direct_draw_packet *packet)
{
    if (!packet || !C.fb || !packet->program || packet->program >= MAX_PROGRAMS ||
        !g_programs[packet->program].used || !g_programs[packet->program].gp ||
        !packet->attribs || packet->attrib_count < 1 ||
        packet->attrib_count > SGL_MAX_VERTEX_ATTRIBS ||
        packet->texture_count < 0 || packet->texture_count > MAX_TEXUNITS ||
        !packet->indices || packet->index_count < 3 || packet->vertex_count < 1 ||
        sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE)
        return 0;
    const int max_vi = native_draw_max_index(packet->indices, packet->index_count,
                                             packet->vertex_count);
    if (max_vi < 0) return 0;

    attrib_t attribs[SGL_MAX_VERTEX_ATTRIBS];
    memset(attribs, 0, sizeof(attribs));
    for (int i = 0; i < SGL_MAX_VERTEX_ATTRIBS; ++i) {
        memcpy(attribs[i].cur, C.attribs[i].cur, sizeof(attribs[i].cur));
        attribs[i].has_cur = C.attribs[i].has_cur;
    }
    for (int i = 0; i < packet->attrib_count; ++i) {
        const sgl_direct_attrib *src = &packet->attribs[i];
        if (!src->enabled) continue;
        if (!src->ptr || src->size < 1 || src->size > 4 || src->stride < 0) return 0;
        attribs[i].enabled = 1;
        attribs[i].size = src->size;
        attribs[i].type = src->type;
        attribs[i].normalized = src->normalized;
        attribs[i].stride = src->stride;
        attribs[i].ptr = src->ptr;
    }

    const sgl_tex *samplers[MAX_TEXUNITS];
    memset(samplers, 0, sizeof(samplers));
    if (packet->textures && packet->texture_count > 0) {
        for (int u = 0; u < packet->texture_count; ++u) {
            GLuint tid = packet->textures[u];
            if (tid && tid < MAX_TEXTURES && g_textures[tid].used)
                samplers[u] = &g_textures[tid].tex;
        }
    }

    const sg_native_draw_input input = {attribs, packet->textures ? samplers : NULL};
    SG_NSZ_SCOPE(draw);
    draw_prog(packet->mode, packet->index_count, packet->indices,
              g_programs[packet->program].gp, sgl_diag_note_draw(),
              0, max_vi, 0, &input);
    return 1;
}
