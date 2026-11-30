#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#  include <stdio.h>
#endif
#if !defined(SGL_BAREMETAL) && defined(_WIN32)
#  include <malloc.h>
#endif
#include <limits.h>
#include "sg_core.h"

void *sgl_alloc_aligned_bytes(size_t n, size_t align, void **owner)
{
    if (owner) *owner = NULL;
    if (!align || (align & (align - 1u)) || n > SIZE_MAX - (align - 1u)) return NULL;
    uintptr_t mask = (uintptr_t)align - 1u;
    unsigned char *raw = (unsigned char *)malloc(n + align - 1u);
    if (!raw) return NULL;
    uintptr_t p = ((uintptr_t)raw + mask) & ~mask;
    if (owner) *owner = raw;
    return (void *)p;
}

/* ---- Per-frame bump arena (consolidated from sg_frame.c) ---- */
#ifndef SG_FRAME_RESERVE_BYTES
#  define SG_FRAME_RESERVE_BYTES (128u * 1024u * 1024u)
#endif

static unsigned char *g_pool;
static size_t g_cap;
static size_t g_cursor;
static size_t g_high;
static size_t g_overflow;

int sg_frame_init(void)
{
    const size_t cap = (size_t)SG_FRAME_RESERVE_BYTES & ~(size_t)(SG_RVV_ALIGN - 1);
    if (g_pool) return 1;
    if (!cap) return 0;
#if defined(SGL_BAREMETAL)
    /* The dOS allocator exposes malloc/free. Keep the owner for the
     * lifetime of this single-context renderer. */
    static void *owner;
    g_pool = sgl_alloc_aligned_bytes(cap, SG_RVV_ALIGN, &owner);
#elif defined(_WIN32)
    g_pool = _aligned_malloc(cap, SG_RVV_ALIGN);
#else
    g_pool = aligned_alloc(SG_RVV_ALIGN, cap);
#endif
    if (!g_pool) return 0;
    g_cap = cap;
    return 1;
}

void *sg_frame_alloc(size_t n)
{
    const size_t mask = SG_RVV_ALIGN - 1;
    if (!n) n = 1;
    if (n > SIZE_MAX - mask) {
        g_overflow = SIZE_MAX;
        return NULL;
    }
    n = (n + mask) & ~mask;
    if (n > g_cap - g_cursor) {
        size_t unmet = n - (g_cap - g_cursor);
        if (unmet > g_overflow) g_overflow = unmet;
        return NULL;
    }
    void *p = g_pool + g_cursor;
    g_cursor += n;
    if (g_cursor > g_high) g_high = g_cursor;
    return p;
}

void *sg_frame_alloc_array(size_t count, size_t elem)
{
    if (elem && count > SIZE_MAX / elem) return NULL;
    return sg_frame_alloc(count * elem);
}

size_t sg_frame_mark(void) { return g_cursor; }

void sg_frame_rewind(size_t mark)
{
    if (mark <= g_cursor) g_cursor = mark;
}

void sg_frame_reset(void) { g_cursor = 0; }
size_t sg_frame_highwater(void) { return g_high; }
size_t sg_frame_overflow(void) { return g_overflow; }


#if !defined(SG_FRAME_ARENA_ONLY)
#include "glsl.h"

gl_ctx C;

void set_err(GLenum e) { if (C.error == GL_NO_ERROR) C.error = e; }

static int valid_blend_factor(GLenum f)
{
    switch (f) {
    case GL_ZERO: case GL_ONE:
    case GL_SRC_COLOR: case GL_ONE_MINUS_SRC_COLOR:
    case GL_SRC_ALPHA: case GL_ONE_MINUS_SRC_ALPHA:
    case GL_DST_ALPHA: case GL_ONE_MINUS_DST_ALPHA:
    case GL_DST_COLOR: case GL_ONE_MINUS_DST_COLOR:
    case GL_SRC_ALPHA_SATURATE:
    case GL_CONSTANT_COLOR: case GL_ONE_MINUS_CONSTANT_COLOR:
    case GL_CONSTANT_ALPHA: case GL_ONE_MINUS_CONSTANT_ALPHA:
        return 1;
    default:
        return 0;
    }
}

static int valid_blend_equation(GLenum mode)
{
    return mode == GL_FUNC_ADD || mode == GL_FUNC_SUBTRACT || mode == GL_FUNC_REVERSE_SUBTRACT;
}

static void update_blend_mode(void)
{
    /* NONE = disabled, or an identity blend (src*1 + dst*0, ADD) on BOTH RGB and
     * alpha == a plain overwrite. Everything else uses the GENERIC rasteriser
     * path, which honors the real per-channel factors + equations. */
    int identity = (C.blend_src_rgb == GL_ONE && C.blend_dst_rgb == GL_ZERO &&
                    C.blend_src_alpha == GL_ONE && C.blend_dst_alpha == GL_ZERO &&
                    C.blend_eq_rgb == GL_FUNC_ADD && C.blend_eq_alpha == GL_FUNC_ADD);
    C.blend_mode = (!C.blend_on || identity) ? SGL_BLEND_NONE : SGL_BLEND_GENERIC;
    C.drawstate_dirty = 1;
}

static int valid_stencil_func(GLenum func)
{
    switch (func) {
    case GL_NEVER: case GL_LESS: case GL_EQUAL: case GL_LEQUAL:
    case GL_GREATER: case GL_NOTEQUAL: case GL_GEQUAL: case GL_ALWAYS:
        return 1;
    default:
        return 0;
    }
}

static int valid_stencil_op(GLenum op)
{
    switch (op) {
    case GL_KEEP: case GL_REPLACE: case GL_INCR: case GL_DECR:
    case GL_INCR_WRAP: case GL_DECR_WRAP: case GL_INVERT:
        return 1;
    default:
        return 0;
    }
}

static void set_stencil_func(sgl_stencil_face *sf, GLenum func, GLint ref, GLuint mask)
{
    sf->func = (int)func;
    sf->ref = (uint8_t)(ref & 0xFF);
    sf->read_mask = (uint8_t)(mask & 0xFF);
}

static void set_stencil_op(sgl_stencil_face *sf, GLenum fail, GLenum zfail, GLenum zpass)
{
    sf->sfail = (int)fail;
    sf->zfail = (int)zfail;
    sf->zpass = (int)zpass;
}

/* Mixed-provider preflight. Packet intake validates native texture target and
 * storage. Existing state setters and queued clears remain the state owner.
 * Nothing calls this unless the default-off stock packet path is enabled. */
int sgl_doom_stock_raster_ready(const GLuint native[7], const GLint vp[4],
    const GLint sc[4], unsigned int enabled, GLenum depth_func, GLboolean depth_write,
    GLfloat depth_near, GLfloat depth_far, GLenum cull, GLenum front)
{
    const unsigned int live = (C.depth_test ? 1u : 0u) | (C.cull_face ? 2u : 0u) |
        (C.stencil_test ? 4u : 0u) | (C.blend_on ? 8u : 0u);
    if (!C.fb || C.fb != C.default_fb || C.framebuffer || C.element_buffer ||
        live != enabled || C.unit_cube[0] != native[0] ||
        C.vp_x != vp[0] || C.vp_y != vp[1] || C.vp_w != vp[2] || C.vp_h != vp[3] ||
        C.vp_w <= 0 || C.vp_h <= 0 || C.depth_func != (int)depth_func ||
        C.depth_write != (depth_write != 0) || C.depth_near != depth_near ||
        C.depth_far != depth_far || C.front_ccw != (front == GL_CCW) ||
        (C.cull_face && C.cull_mode != cull))
        return 0;
    for (int unit = 1; unit < 7; ++unit)
        if (C.unit_tex[unit] != native[unit])
            return 0;
    return !C.scissor_on || (C.scissor_x == sc[0] && C.scissor_y == sc[1] &&
                            C.scissor_w == sc[2] && C.scissor_h == sc[3]);
}

void sglMakeCurrent(sgl_framebuffer *fb)
{
    C.default_fb = fb;
    C.fb = fb;
    C.framebuffer = 0;
    C.renderbuffer = 0;
    C.vp_x = 0; C.vp_y = 0; C.vp_w = fb ? fb->w : 0; C.vp_h = fb ? fb->h : 0;
    C.line_width = 1.f;
    C.depth_near = 0.f; C.depth_far = 1.f;
    C.clear_depth = 1.f;
    C.clear_stencil = 0;
    C.front_ccw = 1; C.cull_mode = GL_BACK;
    C.stencil_test = 0;
    C.depth_func = SGL_DEPTH_LESS;
    C.depth_write = 1;
    C.stencil_front.func = C.stencil_back.func = SGL_DEPTH_ALWAYS;
    C.stencil_front.ref = C.stencil_back.ref = 0;
    C.stencil_front.read_mask = C.stencil_back.read_mask = 0xFFu;
    C.stencil_front.write_mask = C.stencil_back.write_mask = 0xFFu;
    C.stencil_front.sfail = C.stencil_back.sfail = SGL_STENCIL_KEEP;
    C.stencil_front.zfail = C.stencil_back.zfail = SGL_STENCIL_KEEP;
    C.stencil_front.zpass = C.stencil_back.zpass = SGL_STENCIL_KEEP;
    C.color_mask = 0xF;
    C.scissor_on = 0;
    C.scissor_x = 0; C.scissor_y = 0; C.scissor_w = fb ? fb->w : 0; C.scissor_h = fb ? fb->h : 0;
    C.depth_bounds_on = 0; C.depth_bounds_min = 0.f; C.depth_bounds_max = 1.f;
    C.poly_off_factor = 0.f; C.poly_off_units = 0.f; C.poly_off_on = 0;
    C.blend_on = 0;
    C.blend_mode = SGL_BLEND_NONE;
    C.blend_src_rgb = C.blend_src_alpha = GL_ONE;
    C.blend_dst_rgb = C.blend_dst_alpha = GL_ZERO;
    C.blend_eq_rgb = C.blend_eq_alpha = GL_FUNC_ADD;
    C.blend_color[0] = C.blend_color[1] = C.blend_color[2] = C.blend_color[3] = 0.f;
    C.sampler_unit = 0;
    C.pack_alignment = 4;
    C.unpack_alignment = 4;
    C.drawstate_dirty = 1;
    C.error = fb && !sg_frame_init() ? GL_OUT_OF_MEMORY : GL_NO_ERROR;
}

static GLfloat clamp01(GLfloat v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }

void glViewport(GLint x, GLint y, GLsizei w, GLsizei h)
{
    if (w < 0 || h < 0) { set_err(GL_INVALID_VALUE); return; }
    C.vp_x = x; C.vp_y = y; C.vp_w = w; C.vp_h = h;
}
void glLineWidth(GLfloat width)
{
    if (!(width > 0.f)) { set_err(GL_INVALID_VALUE); return; }
    C.line_width = width;
}
void glClearColor(GLclampf r, GLclampf g, GLclampf b, GLclampf a)
{
    C.clear_r = clamp01(r); C.clear_g = clamp01(g);
    C.clear_b = clamp01(b); C.clear_a = clamp01(a);
}
void glClearDepthf(GLclampf d) { C.clear_depth = clamp01(d); }
void glClearStencil(GLint s) { C.clear_stencil = s & 0xFF; }

void glDepthFunc(GLenum func)
{
    switch (func) {
    case GL_NEVER: case GL_LESS: case GL_EQUAL: case GL_LEQUAL:
    case GL_GREATER: case GL_NOTEQUAL: case GL_GEQUAL: case GL_ALWAYS:
        C.depth_func = (int)func; C.drawstate_dirty = 1; break;
    default: set_err(GL_INVALID_ENUM); break;
    }
}
void glDepthMask(GLboolean flag) { C.depth_write = flag ? 1 : 0; C.drawstate_dirty = 1; }
void glDepthRangef(GLclampf n, GLclampf f) { C.depth_near = clamp01(n); C.depth_far = clamp01(f); }
void glColorMask(GLboolean r, GLboolean g, GLboolean b, GLboolean a)
{
    C.color_mask = (r ? 1 : 0) | (g ? 2 : 0) | (b ? 4 : 0) | (a ? 8 : 0);
    C.drawstate_dirty = 1;
}
void glScissor(GLint x, GLint y, GLsizei w, GLsizei h)
{
    if (w < 0 || h < 0) { set_err(GL_INVALID_VALUE); return; }
    C.scissor_x = x; C.scissor_y = y; C.scissor_w = w; C.scissor_h = h;
    C.drawstate_dirty = 1;
}
void glPolygonOffset(GLfloat factor, GLfloat units) { C.poly_off_factor = factor; C.poly_off_units = units; C.drawstate_dirty = 1; }
/* GL_EXT_depth_bounds_test: cull a fragment when the EXISTING (destination) depth
 * at its pixel is outside [zmin,zmax]. Doom 3 sets this per light to its depth
 * range so geometry outside the light volume's Z extent isn't shaded/filled. */
void glDepthBoundsEXT(GLclampf zmin, GLclampf zmax)
{
    if (zmin < 0.f) zmin = 0.f; else if (zmin > 1.f) zmin = 1.f;
    if (zmax < 0.f) zmax = 0.f; else if (zmax > 1.f) zmax = 1.f;
    C.depth_bounds_min = zmin; C.depth_bounds_max = zmax;
    C.drawstate_dirty = 1;
}
void glCullFace(GLenum mode)
{
    if (mode != GL_FRONT && mode != GL_BACK && mode != GL_FRONT_AND_BACK) {
        set_err(GL_INVALID_ENUM); return;
    }
    C.cull_mode = mode;
}
void glFrontFace(GLenum mode)
{
    if (mode != GL_CW && mode != GL_CCW) { set_err(GL_INVALID_ENUM); return; }
    C.front_ccw = (mode == GL_CCW);
}

void glEnable(GLenum cap)
{
    if (cap == GL_DEPTH_TEST) { C.depth_test = 1; C.drawstate_dirty = 1; }
    else if (cap == GL_CULL_FACE) C.cull_face = 1;
    else if (cap == GL_STENCIL_TEST) { C.stencil_test = 1; C.drawstate_dirty = 1; }
    else if (cap == GL_BLEND) { C.blend_on = 1; update_blend_mode(); }
    else if (cap == GL_SCISSOR_TEST) { C.scissor_on = 1; C.drawstate_dirty = 1; }
    else if (cap == GL_POLYGON_OFFSET_FILL) { C.poly_off_on = 1; C.drawstate_dirty = 1; }
    else if (cap == GL_DEPTH_BOUNDS_TEST_EXT) { C.depth_bounds_on = 1; C.drawstate_dirty = 1; }
    else set_err(GL_INVALID_ENUM);
}
void glDisable(GLenum cap)
{
    if (cap == GL_DEPTH_TEST) { C.depth_test = 0; C.drawstate_dirty = 1; }
    else if (cap == GL_CULL_FACE) C.cull_face = 0;
    else if (cap == GL_STENCIL_TEST) { C.stencil_test = 0; C.drawstate_dirty = 1; }
    else if (cap == GL_BLEND) { C.blend_on = 0; update_blend_mode(); }
    else if (cap == GL_SCISSOR_TEST) { C.scissor_on = 0; C.drawstate_dirty = 1; }
    else if (cap == GL_POLYGON_OFFSET_FILL) { C.poly_off_on = 0; C.drawstate_dirty = 1; }
    else if (cap == GL_DEPTH_BOUNDS_TEST_EXT) { C.depth_bounds_on = 0; C.drawstate_dirty = 1; }
    else set_err(GL_INVALID_ENUM);
}

GLboolean glIsEnabled(GLenum cap)
{
    if (cap == GL_DEPTH_TEST) return C.depth_test ? GL_TRUE : GL_FALSE;
    if (cap == GL_CULL_FACE) return C.cull_face ? GL_TRUE : GL_FALSE;
    if (cap == GL_STENCIL_TEST) return C.stencil_test ? GL_TRUE : GL_FALSE;
    if (cap == GL_BLEND) return C.blend_on ? GL_TRUE : GL_FALSE;
    if (cap == GL_SCISSOR_TEST) return C.scissor_on ? GL_TRUE : GL_FALSE;
    if (cap == GL_POLYGON_OFFSET_FILL) return C.poly_off_on ? GL_TRUE : GL_FALSE;
    if (cap == GL_DEPTH_BOUNDS_TEST_EXT) return C.depth_bounds_on ? GL_TRUE : GL_FALSE;
    set_err(GL_INVALID_ENUM);
    return GL_FALSE;
}

void glBlendFunc(GLenum sfactor, GLenum dfactor)
{
    glBlendFuncSeparate(sfactor, dfactor, sfactor, dfactor);
}

void glBlendFuncSeparate(GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha)
{
    if (!valid_blend_factor(srcRGB) || !valid_blend_factor(dstRGB) ||
        !valid_blend_factor(srcAlpha) || !valid_blend_factor(dstAlpha)) {
        set_err(GL_INVALID_ENUM);
        return;
    }
    C.blend_src_rgb = srcRGB;
    C.blend_dst_rgb = dstRGB;
    C.blend_src_alpha = srcAlpha;
    C.blend_dst_alpha = dstAlpha;
    update_blend_mode();
}

void glBlendEquation(GLenum mode)
{
    glBlendEquationSeparate(mode, mode);
}

void glBlendEquationSeparate(GLenum modeRGB, GLenum modeAlpha)
{
    if (!valid_blend_equation(modeRGB) || !valid_blend_equation(modeAlpha)) {
        set_err(GL_INVALID_ENUM);
        return;
    }
    C.blend_eq_rgb = modeRGB;
    C.blend_eq_alpha = modeAlpha;
    update_blend_mode();
}

void glBlendColor(GLclampf red, GLclampf green, GLclampf blue, GLclampf alpha)
{
    C.blend_color[0] = red < 0.f ? 0.f : (red > 1.f ? 1.f : red);
    C.blend_color[1] = green < 0.f ? 0.f : (green > 1.f ? 1.f : green);
    C.blend_color[2] = blue < 0.f ? 0.f : (blue > 1.f ? 1.f : blue);
    C.blend_color[3] = alpha < 0.f ? 0.f : (alpha > 1.f ? 1.f : alpha);
    C.drawstate_dirty = 1;
}

void glStencilFunc(GLenum func, GLint ref, GLuint mask)
{
    glStencilFuncSeparate(GL_FRONT_AND_BACK, func, ref, mask);
}

void glStencilFuncSeparate(GLenum face, GLenum func, GLint ref, GLuint mask)
{
    if (!valid_stencil_func(func)) { set_err(GL_INVALID_ENUM); return; }
    if (face == GL_FRONT || face == GL_FRONT_AND_BACK) { set_stencil_func(&C.stencil_front, func, ref, mask); C.drawstate_dirty = 1; }
    if (face == GL_BACK || face == GL_FRONT_AND_BACK) { set_stencil_func(&C.stencil_back, func, ref, mask); C.drawstate_dirty = 1; }
    if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK) set_err(GL_INVALID_ENUM);
}

void glStencilMask(GLuint mask)
{
    glStencilMaskSeparate(GL_FRONT_AND_BACK, mask);
}

void glStencilMaskSeparate(GLenum face, GLuint mask)
{
    uint8_t m = (uint8_t)(mask & 0xFF);
    if (face == GL_FRONT || face == GL_FRONT_AND_BACK) { C.stencil_front.write_mask = m; C.drawstate_dirty = 1; }
    if (face == GL_BACK || face == GL_FRONT_AND_BACK) { C.stencil_back.write_mask = m; C.drawstate_dirty = 1; }
    if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK) set_err(GL_INVALID_ENUM);
}

void glStencilOp(GLenum fail, GLenum zfail, GLenum zpass)
{
    glStencilOpSeparate(GL_FRONT_AND_BACK, fail, zfail, zpass);
}

void glStencilOpSeparate(GLenum face, GLenum fail, GLenum zfail, GLenum zpass)
{
    if (!valid_stencil_op(fail) || !valid_stencil_op(zfail) || !valid_stencil_op(zpass)) {
        set_err(GL_INVALID_ENUM);
        return;
    }
    if (face == GL_FRONT || face == GL_FRONT_AND_BACK) { set_stencil_op(&C.stencil_front, fail, zfail, zpass); C.drawstate_dirty = 1; }
    if (face == GL_BACK || face == GL_FRONT_AND_BACK) { set_stencil_op(&C.stencil_back, fail, zfail, zpass); C.drawstate_dirty = 1; }
    if (face != GL_FRONT && face != GL_BACK && face != GL_FRONT_AND_BACK) set_err(GL_INVALID_ENUM);
}

GLenum glGetError(void) { GLenum e = C.error; C.error = GL_NO_ERROR; return e; }

const GLubyte *glGetString(GLenum name)
{
    switch (name) {
    case GL_VENDOR:   return (const GLubyte *)"dhewm3-riscv";
    case GL_RENDERER: return (const GLubyte *)"softgles2 (RVV software rasteriser)";
    case GL_VERSION:  return (const GLubyte *)"OpenGL ES 2.0 (softgles2 v0)";
    case GL_SHADING_LANGUAGE_VERSION: return (const GLubyte *)"OpenGL ES GLSL ES 1.00 (built-in)";
    /* gl4es probes these extensions before using their enums or entry points. */
    case GL_EXTENSIONS: return (const GLubyte *)
        "GL_EXT_texture_compression_s3tc GL_OES_texture_compression_S3TC GL_EXT_depth_bounds_test "
#if SGL_TEXTURE_FULL_NPOT
        "GL_OES_texture_npot "
#endif
        "GL_OES_rgb8_rgba8 GL_OES_depth24 GL_OES_packed_depth_stencil GL_OES_depth_texture ";
    default: set_err(GL_INVALID_ENUM); return NULL;
    }
}

void glGetIntegerv(GLenum pname, GLint *data)
{
    if (!data) return;
    switch (pname) {
    case GL_LINE_WIDTH:
        *data = (double)C.line_width >= (double)INT_MAX - .5 ?
            INT_MAX : (GLint)(C.line_width + .5);
        break;
    case GL_ALIASED_POINT_SIZE_RANGE: case GL_ALIASED_LINE_WIDTH_RANGE:
        data[0] = data[1] = 1;
        break;
    case GL_MAX_TEXTURE_SIZE:                 *data = 4096; break;
    case GL_NUM_COMPRESSED_TEXTURE_FORMATS:   *data = 4; break;
    case GL_COMPRESSED_TEXTURE_FORMATS:
        data[0] = GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
        data[1] = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
        data[2] = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT;
        data[3] = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
        break;
    case 0x851C:                             *data = 4096; break;
    case GL_MAX_RENDERBUFFER_SIZE:           *data = SGL_MAX_RENDERBUFFER_SIZE; break;
    case GL_MAX_VERTEX_ATTRIBS:               *data = SGL_MAX_VERTEX_ATTRIBS; break;
    case GL_MAX_VARYING_VECTORS:              *data = GLSL_MAX_VARYING_FLOATS / 4; break;
    case 0x8872: case 0x8B4D: case 0x84E2:    *data = MAX_TEXUNITS; break;
    case GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS:          *data = 0; break;
    case GL_MAX_VERTEX_UNIFORM_VECTORS:
    case GL_MAX_FRAGMENT_UNIFORM_VECTORS:     *data = GLSL_MAX_UNIFORM_VECTORS; break;
    case 0x8B49: *data = GLSL_MAX_UNIFORM_VECTORS * 4; break;
    case 0x0D3A: data[0] = 4096; data[1] = 4096; break;   /* GL_MAX_VIEWPORT_DIMS: 2 ints */
    case GL_ACTIVE_TEXTURE:                   *data = GL_TEXTURE0 + (GLint)C.active_unit; break;
    case GL_TEXTURE_BINDING_2D:               *data = (GLint)C.unit_tex[C.active_unit]; break;
    case GL_TEXTURE_BINDING_CUBE_MAP:         *data = (GLint)C.unit_cube[C.active_unit]; break;
    case GL_BLEND_SRC: case GL_BLEND_SRC_RGB: *data = (GLint)C.blend_src_rgb; break;
    case GL_BLEND_DST: case GL_BLEND_DST_RGB: *data = (GLint)C.blend_dst_rgb; break;
    case GL_BLEND_SRC_ALPHA:                  *data = (GLint)C.blend_src_alpha; break;
    case GL_BLEND_DST_ALPHA:                  *data = (GLint)C.blend_dst_alpha; break;
    case GL_BLEND_EQUATION:                   *data = (GLint)C.blend_eq_rgb; break;
    case GL_BLEND_EQUATION_ALPHA:             *data = (GLint)C.blend_eq_alpha; break;
    case GL_RED_BITS: case GL_GREEN_BITS: case GL_BLUE_BITS: case GL_ALPHA_BITS: *data = C.fb && C.fb->color ? 8 : 0; break;
    case GL_DEPTH_BITS:                       *data = C.fb && C.fb->depth ? 24 : 0; break;
    case GL_STENCIL_BITS:                     *data = C.fb && C.fb->stencil ? 8 : 0; break;
    case GL_STENCIL_CLEAR_VALUE:              *data = C.clear_stencil; break;
    case GL_STENCIL_FUNC:                     *data = C.stencil_front.func; break;
    case GL_STENCIL_REF:                      *data = C.stencil_front.ref; break;
    case GL_STENCIL_VALUE_MASK:               *data = C.stencil_front.read_mask; break;
    case GL_STENCIL_WRITEMASK:                *data = C.stencil_front.write_mask; break;
    case GL_STENCIL_FAIL:                     *data = C.stencil_front.sfail; break;
    case GL_STENCIL_PASS_DEPTH_FAIL:          *data = C.stencil_front.zfail; break;
    case GL_STENCIL_PASS_DEPTH_PASS:          *data = C.stencil_front.zpass; break;
    case GL_STENCIL_BACK_FUNC:                *data = C.stencil_back.func; break;
    case GL_STENCIL_BACK_REF:                 *data = C.stencil_back.ref; break;
    case GL_STENCIL_BACK_VALUE_MASK:          *data = C.stencil_back.read_mask; break;
    case GL_STENCIL_BACK_WRITEMASK:           *data = C.stencil_back.write_mask; break;
    case GL_STENCIL_BACK_FAIL:                *data = C.stencil_back.sfail; break;
    case GL_STENCIL_BACK_PASS_DEPTH_FAIL:     *data = C.stencil_back.zfail; break;
    case GL_STENCIL_BACK_PASS_DEPTH_PASS:     *data = C.stencil_back.zpass; break;
    case GL_ARRAY_BUFFER_BINDING:             *data = (GLint)C.array_buffer; break;
    case GL_ELEMENT_ARRAY_BUFFER_BINDING:     *data = (GLint)C.element_buffer; break;
    case GL_FRAMEBUFFER_BINDING:              *data = (GLint)C.framebuffer; break;
    case GL_RENDERBUFFER_BINDING:             *data = (GLint)C.renderbuffer; break;
    case GL_PACK_ALIGNMENT:                   *data = C.pack_alignment; break;
    case GL_UNPACK_ALIGNMENT:                 *data = C.unpack_alignment; break;
    case GL_IMPLEMENTATION_COLOR_READ_TYPE:   *data = GL_UNSIGNED_BYTE; break;
    case GL_IMPLEMENTATION_COLOR_READ_FORMAT: *data = GL_RGBA; break;
    default: *data = 0; break;
    }
}

void glGetFloatv(GLenum pname, GLfloat *data)
{
    GLint v = 0;
    if (!data) return;
    if (pname == GL_BLEND_COLOR) {
        data[0] = C.blend_color[0];
        data[1] = C.blend_color[1];
        data[2] = C.blend_color[2];
        data[3] = C.blend_color[3];
        return;
    }
    /* Multi-value float queries: the single-int glGetIntegerv funnel below would fill
     * only data[0]. Answer them fully so third_party/gl4es/Doom3 read valid ranges. */
    switch (pname) {
    case GL_LINE_WIDTH: *data = C.line_width; return;
    case GL_ALIASED_POINT_SIZE_RANGE: case 0x0B12: /* GL_SMOOTH_POINT_SIZE_RANGE */
    case GL_ALIASED_LINE_WIDTH_RANGE: case 0x0B22: /* GL_SMOOTH_LINE_WIDTH_RANGE */
        data[0] = data[1] = 1.f;
        return;
    case 0x0D3A:              data[0] = 4096.0f; data[1] = 4096.0f; return;   /* GL_MAX_VIEWPORT_DIMS */
    default: break;
    }
    glGetIntegerv(pname, &v);
    *data = (GLfloat)v;
}

void glGetBooleanv(GLenum pname, GLboolean *data)
{
    GLint v = 0;
    if (!data) return;
    if (pname == GL_ALIASED_POINT_SIZE_RANGE || pname == GL_ALIASED_LINE_WIDTH_RANGE) {
        data[0] = data[1] = GL_TRUE;
        return;
    }
    if (pname == GL_LINE_WIDTH) {
        *data = C.line_width != 0.f ? GL_TRUE : GL_FALSE;
        return;
    }
    glGetIntegerv(pname, &v);
    *data = v ? GL_TRUE : GL_FALSE;
}

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  if defined(__riscv_v_fixed_vlen)
#    define SG_CLEAR_VLMAX_E32M8 ((size_t)(__riscv_v_fixed_vlen / 4))
#    define SG_CLEAR_VLMAX_E8M8  ((size_t)(__riscv_v_fixed_vlen))
#  else
#    define SG_CLEAR_VLMAX_E32M8 (__riscv_vsetvlmax_e32m8())
#    define SG_CLEAR_VLMAX_E8M8  (__riscv_vsetvlmax_e8m8())
#  endif
static __attribute__((noinline)) void sg_clear_u32_tail(
    uint32_t *base, size_t stride, size_t rem, int rows, uint32_t val, uint32_t keep)
{
    size_t vl = __riscv_vsetvl_e32m8(rem);
    vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, vl);
    if (keep == 0u) {
        for (int row = 0; row < rows; ++row, base += stride)
            __riscv_vse32_v_u32m8(base, cv, vl);
    } else {
        for (int row = 0; row < rows; ++row, base += stride) {
            vuint32m8_t v = __riscv_vor_vv_u32m8(cv,
                __riscv_vand_vx_u32m8(__riscv_vle32_v_u32m8(base, vl), keep, vl), vl);
            __riscv_vse32_v_u32m8(base, v, vl);
        }
    }
}

static __attribute__((noinline)) void sg_clear_u32(
    uint32_t *base, size_t stride, size_t span, int rows, uint32_t val, uint32_t keep)
{
    size_t rem = span % SG_CLEAR_VLMAX_E32M8;
    size_t full = span - rem;
    if (full > 0) {
        uint32_t *p = base;
        if (keep == 0u) {
            vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, __riscv_vsetvlmax_e32m8());
            for (int row = 0; row < rows; ++row, p += stride) {
                for (size_t x = 0; x < full; x += SG_CLEAR_VLMAX_E32M8)
                    __riscv_vse32_v_u32m8(p + x, cv, __riscv_vsetvlmax_e32m8());
            }
        } else {
            vuint32m8_t cv = __riscv_vmv_v_x_u32m8(val, __riscv_vsetvlmax_e32m8());
            for (int row = 0; row < rows; ++row, p += stride) {
                for (size_t x = 0; x < full; x += SG_CLEAR_VLMAX_E32M8) {
                    vuint32m8_t v = __riscv_vor_vv_u32m8(cv,
                        __riscv_vand_vx_u32m8(__riscv_vle32_v_u32m8(p + x, __riscv_vsetvlmax_e32m8()),
                                              keep, __riscv_vsetvlmax_e32m8()),
                        __riscv_vsetvlmax_e32m8());
                    __riscv_vse32_v_u32m8(p + x, v, __riscv_vsetvlmax_e32m8());
                }
            }
        }
    }
    if (rem > 0) sg_clear_u32_tail(base + full, stride, rem, rows, val, keep);
}

static __attribute__((noinline)) void sg_clear_u8_tail(
    uint8_t *base, size_t stride, size_t rem, int rows, uint8_t val, uint8_t keep)
{
    size_t vl = __riscv_vsetvl_e8m8(rem);
    vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, vl);
    if (keep == 0u) {
        for (int row = 0; row < rows; ++row, base += stride)
            __riscv_vse8_v_u8m8(base, sv, vl);
    } else {
        for (int row = 0; row < rows; ++row, base += stride) {
            vuint8m8_t v = __riscv_vor_vv_u8m8(sv,
                __riscv_vand_vx_u8m8(__riscv_vle8_v_u8m8(base, vl), keep, vl), vl);
            __riscv_vse8_v_u8m8(base, v, vl);
        }
    }
}

static __attribute__((noinline)) void sg_clear_u8(
    uint8_t *base, size_t stride, size_t span, int rows, uint8_t val, uint8_t keep)
{
    size_t rem = span % SG_CLEAR_VLMAX_E8M8;
    size_t full = span - rem;
    if (full > 0) {
        uint8_t *p = base;
        if (keep == 0u) {
            vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, __riscv_vsetvlmax_e8m8());
            for (int row = 0; row < rows; ++row, p += stride) {
                for (size_t x = 0; x < full; x += SG_CLEAR_VLMAX_E8M8)
                    __riscv_vse8_v_u8m8(p + x, sv, __riscv_vsetvlmax_e8m8());
            }
        } else {
            vuint8m8_t sv = __riscv_vmv_v_x_u8m8(val, __riscv_vsetvlmax_e8m8());
            for (int row = 0; row < rows; ++row, p += stride) {
                for (size_t x = 0; x < full; x += SG_CLEAR_VLMAX_E8M8) {
                    vuint8m8_t v = __riscv_vor_vv_u8m8(sv,
                        __riscv_vand_vx_u8m8(__riscv_vle8_v_u8m8(p + x, __riscv_vsetvlmax_e8m8()),
                                             keep, __riscv_vsetvlmax_e8m8()),
                        __riscv_vsetvlmax_e8m8());
                    __riscv_vse8_v_u8m8(p + x, v, __riscv_vsetvlmax_e8m8());
                }
            }
        }
    }
    if (rem > 0) sg_clear_u8_tail(base + full, stride, rem, rows, val, keep);
}

#endif

void sg_clear_rect(sgl_framebuffer *fb, const sg_clear_state *s,
                   int x0, int y0, int x1, int y1)
{
    if (!fb) return;
    if (x0 < s->x0) x0 = s->x0;
    if (y0 < s->y0) y0 = s->y0;
    if (x1 > s->x1) x1 = s->x1;
    if (y1 > s->y1) y1 = s->y1;
    if (x0 >= x1 || y0 >= y1) return;
    size_t span = (size_t)(x1 - x0), stride = (size_t)fb->w;
    size_t base = (size_t)y0 * stride + (size_t)x0;
    int rows = y1 - y0;
    if (x0 == 0 && x1 == fb->w) { span *= (size_t)rows; rows = 1; }
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    if ((s->mask & GL_COLOR_BUFFER_BIT) && fb->color) {
        sg_clear_u32(fb->color + base, stride, span, rows,
                          s->color & s->color_write, ~s->color_write);
    }
    if ((s->mask & GL_DEPTH_BUFFER_BIT) && fb->depth) {
        uint32_t dbits;
        memcpy(&dbits, &s->depth, sizeof(dbits));
        sg_clear_u32((uint32_t *)(void *)(fb->depth + base), stride, span, rows,
                          dbits, 0u);
    }
    if ((s->mask & GL_STENCIL_BUFFER_BIT) && fb->stencil) {
        sg_clear_u8(fb->stencil + base, stride, span, rows,
                         (uint8_t)(s->stencil & s->stencil_write),
                         (uint8_t)(~s->stencil_write));
    }
#else
    for (int row = 0; row < rows; ++row, base += stride) {
        for (size_t x = 0; x < span; ++x) {
            size_t i = base + x;
            if ((s->mask & GL_COLOR_BUFFER_BIT) && fb->color)
                fb->color[i] = (fb->color[i] & ~s->color_write) | (s->color & s->color_write);
            if ((s->mask & GL_DEPTH_BUFFER_BIT) && fb->depth)
                fb->depth[i] = s->depth;
            if ((s->mask & GL_STENCIL_BUFFER_BIT) && fb->stencil)
                fb->stencil[i] = (fb->stencil[i] & ~s->stencil_write) | (s->stencil & s->stencil_write);
        }
    }
#endif
    if ((s->mask & GL_DEPTH_BUFFER_BIT) && fb->depth && fb->depth_tiles) {
        int tx0 = x0 >> SGL_ZTILE_W_SHIFT, tx1 = (x1 - 1) >> SGL_ZTILE_W_SHIFT;
        int ty0 = y0 >> SGL_ZTILE_H_SHIFT, ty1 = (y1 - 1) >> SGL_ZTILE_H_SHIFT;
        float d = s->depth;
        for (int ty = ty0; ty <= ty1; ++ty) {
            int py0 = ty << SGL_ZTILE_H_SHIFT;
            int py1 = py0 + SGL_ZTILE_H; if (py1 > fb->h) py1 = fb->h;
            int full_y = (y0 <= py0 && y1 >= py1);
            float *trow = fb->depth_tiles + (size_t)ty * (size_t)fb->depth_tiles_w * 2u;
            for (int tx = tx0; tx <= tx1; ++tx) {
                int px0 = tx << SGL_ZTILE_W_SHIFT;
                int px1 = px0 + SGL_ZTILE_W; if (px1 > fb->w) px1 = fb->w;
                float *entry = trow + (size_t)tx * 2u;
                if (full_y && x0 <= px0 && x1 >= px1) {
                    entry[0] = d; entry[1] = d;
                } else if (entry[0] != SGL_ZTILE_UNTRACKED_LO || entry[1] != SGL_ZTILE_UNTRACKED_HI) {
                    entry[0] = SGL_ZTILE_DIRTY_LO; entry[1] = SGL_ZTILE_DIRTY_HI;
                }
            }
        }
    }
    if ((s->mask & GL_STENCIL_BUFFER_BIT) && fb->stencil && fb->stencil_tiles) {
        int tx0 = x0 >> SGL_STILE_W_SHIFT, tx1 = (x1 - 1) >> SGL_STILE_W_SHIFT;
        int ty0 = y0 >> SGL_STILE_H_SHIFT, ty1 = (y1 - 1) >> SGL_STILE_H_SHIFT;
        uint16_t uniform = SGL_STILE_PACK(s->stencil, s->stencil);
        for (int ty = ty0; ty <= ty1; ++ty) {
            int py0 = ty << SGL_STILE_H_SHIFT;
            int py1 = py0 + SGL_STILE_H; if (py1 > fb->h) py1 = fb->h;
            int full_y = (y0 <= py0 && y1 >= py1);
            uint16_t *trow = fb->stencil_tiles + ty * fb->stencil_tiles_w;
            for (int tx = tx0; tx <= tx1; ++tx) {
                int px0 = tx << SGL_STILE_W_SHIFT;
                int px1 = px0 + SGL_STILE_W; if (px1 > fb->w) px1 = fb->w;
                if (s->stencil_write == 255 && full_y && x0 <= px0 && x1 >= px1)
                    trow[tx] = uniform;
                else if (trow[tx] != SGL_STILE_UNKNOWN)
                    trow[tx] = SGL_STILE_DIRTY;
            }
        }
    }
}
void glClear(GLbitfield mask)
{
    if (mask & ~(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) {
        set_err(GL_INVALID_VALUE);
        return;
    }
    if (!C.fb) return;
    if (C.framebuffer && sg_framebuffer_status() != GL_FRAMEBUFFER_COMPLETE) {
        set_err(GL_INVALID_FRAMEBUFFER_OPERATION);
        return;
    }
    uint32_t R = (uint32_t)(C.clear_r * 255.f + 0.5f);
    uint32_t G = (uint32_t)(C.clear_g * 255.f + 0.5f);
    uint32_t B = (uint32_t)(C.clear_b * 255.f + 0.5f);
    uint32_t A = (uint32_t)(C.clear_a * 255.f + 0.5f);   /* C5: honor glClearColor alpha */
    uint32_t c = R | (G << 8) | (B << 16) | (A << 24);
    sg_clear_state clear={0};
    clear.x1=C.fb->w; clear.y1=C.fb->h;
    if(C.scissor_on) {
        int64_t x0=C.scissor_x,x1=x0+C.scissor_w;
        int64_t y1=(int64_t)C.fb->h-C.scissor_y,y0=y1-C.scissor_h;
        clear.x0=(int)(x0<0?0:x0>C.fb->w?C.fb->w:x0);
        clear.x1=(int)(x1<0?0:x1>C.fb->w?C.fb->w:x1);
        clear.y0=(int)(y0<0?0:y0>C.fb->h?C.fb->h:y0);
        clear.y1=(int)(y1<0?0:y1>C.fb->h?C.fb->h:y1);
    }
    clear.color=c; clear.depth=C.clear_depth; clear.stencil=(uint8_t)C.clear_stencil;
    for(int channel=0;channel<4;++channel)
        if(C.color_mask&(1<<channel))clear.color_write|=255u<<(channel*8);
    clear.stencil_write=C.stencil_front.write_mask;
    clear.mask=mask;
    if (!clear.color_write || !C.fb->color) clear.mask &= ~GL_COLOR_BUFFER_BIT;
    if (!C.depth_write || !C.fb->depth) clear.mask &= ~GL_DEPTH_BUFFER_BIT;
    if (!clear.stencil_write || !C.fb->stencil) clear.mask &= ~GL_STENCIL_BUFFER_BIT;
    if(!clear.mask||clear.x0>=clear.x1||clear.y0>=clear.y1)return;
    if(sgl_framebin_enabled) {
        if (sg_framebin_record_clear(C.fb, &clear)) return;
        sg_framebin_flush();
    }
    sg_clear_rect(C.fb,&clear,0,0,C.fb->w,C.fb->h);
    if((clear.mask&GL_DEPTH_BUFFER_BIT)&&C.fb->depth) {
        if(clear.x0==0&&clear.y0==0&&clear.x1==C.fb->w&&clear.y1==C.fb->h)
            sgl_hiz_clear(C.fb,clear.depth);
        else sgl_hiz_refresh_rect(C.fb,clear.x0,clear.y0,clear.x1-1,clear.y1-1);
    }
}

void glEnableVertexAttribArray(GLuint i)  { GLTRACE("[ena] %u\n", i); if (i < SGL_MAX_VERTEX_ATTRIBS) C.attribs[i].enabled = 1; else set_err(GL_INVALID_VALUE); }
void glDisableVertexAttribArray(GLuint i) { GLTRACE("[dis] %u\n", i); if (i < SGL_MAX_VERTEX_ATTRIBS) C.attribs[i].enabled = 0; else set_err(GL_INVALID_VALUE); }

static void set_attrib_cur(GLuint i, float x, float y, float z, float w)
{
    if (i >= SGL_MAX_VERTEX_ATTRIBS) { set_err(GL_INVALID_VALUE); return; }
    C.attribs[i].cur[0]=x; C.attribs[i].cur[1]=y; C.attribs[i].cur[2]=z; C.attribs[i].cur[3]=w;
    C.attribs[i].has_cur = 1;
}
void glVertexAttrib1f(GLuint i, GLfloat x)                                  { set_attrib_cur(i,x,0.f,0.f,1.f); }
void glVertexAttrib2f(GLuint i, GLfloat x, GLfloat y)                       { set_attrib_cur(i,x,y,0.f,1.f); }
void glVertexAttrib3f(GLuint i, GLfloat x, GLfloat y, GLfloat z)            { set_attrib_cur(i,x,y,z,1.f); }
void glVertexAttrib4f(GLuint i, GLfloat x, GLfloat y, GLfloat z, GLfloat w) { set_attrib_cur(i,x,y,z,w); }
void glVertexAttrib1fv(GLuint i, const GLfloat *v) { set_attrib_cur(i,v[0],0.f,0.f,1.f); }
void glVertexAttrib2fv(GLuint i, const GLfloat *v) { set_attrib_cur(i,v[0],v[1],0.f,1.f); }
void glVertexAttrib3fv(GLuint i, const GLfloat *v) { set_attrib_cur(i,v[0],v[1],v[2],1.f); }
void glVertexAttrib4fv(GLuint i, const GLfloat *v) { set_attrib_cur(i,v[0],v[1],v[2],v[3]); }

void glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *ptr)
{
    GLTRACE("[vap] idx=%u size=%d type=0x%x stride=%d ptr=%p buf=%u\n", index, size, type, stride, ptr, C.array_buffer);
    if (index >= SGL_MAX_VERTEX_ATTRIBS) { set_err(GL_INVALID_VALUE); return; }
    if (size < 1 || size > 4 || stride < 0) { set_err(GL_INVALID_VALUE); return; }
    if (type != GL_BYTE && type != GL_UNSIGNED_BYTE && type != GL_SHORT &&
        type != GL_UNSIGNED_SHORT && type != GL_FLOAT && type != GL_FIXED) {
        set_err(GL_INVALID_ENUM); return;
    }
    attrib_t *a = &C.attribs[index];
    a->size = size; a->type = type; a->normalized = normalized; a->stride = stride; a->ptr = ptr; a->buffer = C.array_buffer;
}

void sg_state_inputs_from_context(sg_state_inputs *out)
{
    if (!out) return;
    out->depth_test = C.depth_test;
    out->blend_mode = C.blend_mode;
    out->depth_func = C.depth_func;
    out->depth_write = C.depth_write;
    out->color_mask = C.color_mask;
    out->stencil_test = C.stencil_test;
    out->stencil_front = C.stencil_front;
    out->stencil_back = C.stencil_back;
    out->scissor_on = C.scissor_on;
    out->scissor_x = C.scissor_x;
    out->scissor_y = C.scissor_y;
    out->scissor_w = C.scissor_w;
    out->scissor_h = C.scissor_h;
    out->depth_bounds_on = C.depth_bounds_on;
    out->depth_bounds_min = C.depth_bounds_min;
    out->depth_bounds_max = C.depth_bounds_max;
    out->fb = C.fb;
    out->blendf.src_rgb = (uint16_t)C.blend_src_rgb;
    out->blendf.dst_rgb = (uint16_t)C.blend_dst_rgb;
    out->blendf.src_a   = (uint16_t)C.blend_src_alpha;
    out->blendf.dst_a   = (uint16_t)C.blend_dst_alpha;
    out->blendf.eq_rgb  = (uint16_t)C.blend_eq_rgb;
    out->blendf.eq_a    = (uint16_t)C.blend_eq_alpha;
    out->blendf._pad    = 0;
    out->blendf.color[0] = C.blend_color[0];
    out->blendf.color[1] = C.blend_color[1];
    out->blendf.color[2] = C.blend_color[2];
    out->blendf.color[3] = C.blend_color[3];
    out->poly_off_factor = C.poly_off_factor;
    out->poly_off_units  = C.poly_off_units;
    out->poly_off_on     = C.poly_off_on;
}

void sg_state_pack_drawstate(sgl_drawstate *out, const sg_state_inputs *in)
{
    if (!out || !in) return;

    int has_depth = in->fb && in->fb->depth;
    out->depth_test = in->depth_test && has_depth;
    out->blend = in->blend_mode;
    out->blendf = in->blendf;
    out->poly_off_factor = in->poly_off_factor;
    out->poly_off_units  = in->poly_off_units;
    out->poly_off_on     = in->poly_off_on;
    out->depth_func = in->depth_func;
    out->depth_write = in->depth_write && has_depth;
    out->color_mask = in->fb && in->fb->color ? in->color_mask : 0;
    out->stencil_test = in->stencil_test && in->fb && in->fb->stencil;
    out->stencil_front = in->stencil_front;
    out->stencil_back = in->stencil_back;
    out->stencil_frontface = 1;
    out->depth_bounds_on  = in->depth_bounds_on && has_depth;
    out->depth_bounds_min = in->depth_bounds_min;
    out->depth_bounds_max = in->depth_bounds_max;
    out->clip_x0 = 0;
    out->clip_y0 = 0;
    out->clip_x1 = 0;
    out->clip_y1 = 0;
    out->batch_rows_safe = 0; /* programmable dispatch opts in after sampler inspection */

    if (in->scissor_on && in->fb) {
        int x0 = in->scissor_x;
        int y0 = in->scissor_y;
        int x1 = in->scissor_x + (int)in->scissor_w - 1;
        int y1 = in->scissor_y + (int)in->scissor_h - 1;
        int fy0 = in->fb->h - 1 - y1;
        int fy1 = in->fb->h - 1 - y0;
        if (x0 < 0) x0 = 0;
        if (fy0 < 0) fy0 = 0;
        if (x1 > in->fb->w - 1) x1 = in->fb->w - 1;
        if (fy1 > in->fb->h - 1) fy1 = in->fb->h - 1;
        out->scissor_on = 1;
        out->sx0 = x0;
        out->sy0 = fy0;
        out->sx1 = x1;
        out->sy1 = fy1;
    } else {
        out->scissor_on = 0;
        out->sx0 = 0;
        out->sy0 = 0;
        out->sx1 = in->fb ? in->fb->w - 1 : 0;
        out->sy1 = in->fb ? in->fb->h - 1 : 0;
    }
}

static sgl_drawstate g_ds_cache;
static const sgl_framebuffer *g_ds_fb;
static int g_ds_fb_w, g_ds_fb_h;
static unsigned g_ds_fb_caps;
static int g_ds_valid;

void sg_state_pack_from_context(sgl_drawstate *out)
{
    const sgl_framebuffer *fb = C.fb;
    int fw = fb ? fb->w : 0;
    int fh = fb ? fb->h : 0;
    unsigned caps = fb ? ((fb->color ? 1u : 0u) | (fb->depth ? 2u : 0u) | (fb->stencil ? 4u : 0u)) : 0u;
    if (!g_ds_valid || C.drawstate_dirty || g_ds_fb != fb ||
        g_ds_fb_w != fw || g_ds_fb_h != fh || g_ds_fb_caps != caps) {
        sgl_drawstate *d = &g_ds_cache;
        int has_depth = (caps & 2u) != 0u;
        d->tex = NULL;
        d->depth_test = C.depth_test && has_depth;
        d->blend = C.blend_mode;
        d->depth_func = C.depth_func;
        d->depth_write = C.depth_write && has_depth;
        d->color_mask = (caps & 1u) ? C.color_mask : 0;
        d->stencil_test = C.stencil_test && ((caps & 4u) != 0u);
        d->stencil_front = C.stencil_front;
        d->stencil_back = C.stencil_back;
        d->stencil_frontface = 1;
        d->clip_x0 = 0; d->clip_y0 = 0; d->clip_x1 = 0; d->clip_y1 = 0;
        d->has_discard = 0;
        d->blendf.src_rgb = (uint16_t)C.blend_src_rgb;
        d->blendf.dst_rgb = (uint16_t)C.blend_dst_rgb;
        d->blendf.src_a   = (uint16_t)C.blend_src_alpha;
        d->blendf.dst_a   = (uint16_t)C.blend_dst_alpha;
        d->blendf.eq_rgb  = (uint16_t)C.blend_eq_rgb;
        d->blendf.eq_a    = (uint16_t)C.blend_eq_alpha;
        d->blendf._pad    = 0;
        d->blendf.color[0] = C.blend_color[0];
        d->blendf.color[1] = C.blend_color[1];
        d->blendf.color[2] = C.blend_color[2];
        d->blendf.color[3] = C.blend_color[3];
        d->poly_off_factor = C.poly_off_factor;
        d->poly_off_units  = C.poly_off_units;
        d->poly_off_on     = C.poly_off_on;
        d->depth_bounds_on  = C.depth_bounds_on && has_depth;
        d->depth_bounds_min = C.depth_bounds_min;
        d->depth_bounds_max = C.depth_bounds_max;
        d->vary_live_mask = 0u;
        d->derivative_mask = 0u;
        d->skip_derivatives = 0;
        d->skip_fragcoord = 0;
        d->batch_rows_safe = 0;
        if (C.scissor_on && fb) {
            int x0 = C.scissor_x;
            int y0 = C.scissor_y;
            int x1 = C.scissor_x + (int)C.scissor_w - 1;
            int y1 = C.scissor_y + (int)C.scissor_h - 1;
            int fy0 = fh - 1 - y1;
            int fy1 = fh - 1 - y0;
            if (x0 < 0) x0 = 0;
            if (fy0 < 0) fy0 = 0;
            if (x1 > fw - 1) x1 = fw - 1;
            if (fy1 > fh - 1) fy1 = fh - 1;
            d->scissor_on = 1;
            d->sx0 = x0; d->sy0 = fy0; d->sx1 = x1; d->sy1 = fy1;
        } else {
            d->scissor_on = 0;
            d->sx0 = 0; d->sy0 = 0;
            d->sx1 = fb ? fw - 1 : 0;
            d->sy1 = fb ? fh - 1 : 0;
        }
        g_ds_fb = fb;
        g_ds_fb_w = fw;
        g_ds_fb_h = fh;
        g_ds_fb_caps = caps;
        g_ds_valid = 1;
        C.drawstate_dirty = 0;
    }
    *out = g_ds_cache;
}

/* ---- Buffer objects (consolidated from sg_buffer.c) ---- */
buf_obj g_buffers[MAX_BUFFERS];

enum { BUFFER_RESERVED = 1, BUFFER_CREATED };

/* The mixed ARB2 provider borrows the same buffer storage as ordinary GLES
 * vertex fetch. No binding, ownership or lifetime changes occur here. */
const void *sgl_doom_stock_native_vertex_bytes(GLuint name, size_t offset, size_t bytes)
{
    if (!name || name >= MAX_BUFFERS || !bytes)
        return NULL;
    const buf_obj *buffer = &g_buffers[name];
    if (!buffer->used || !buffer->data || offset > buffer->size || bytes > buffer->size - offset)
        return NULL;
    return buffer->data + offset;
}

static GLuint *buffer_binding(GLenum target)
{
    if (target == GL_ARRAY_BUFFER) return &C.array_buffer;
    if (target == GL_ELEMENT_ARRAY_BUFFER) return &C.element_buffer;
    set_err(GL_INVALID_ENUM);
    return NULL;
}

static buf_obj *bound_buffer(GLenum target)
{
    const GLuint *binding = buffer_binding(target);
    if (!binding) return NULL;
    if (!*binding) {
        set_err(GL_INVALID_OPERATION);
        return NULL;
    }
    return &g_buffers[*binding];
}

void glGenBuffers(GLsizei n, GLuint *buffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    for (GLsizei k = 0; k < n; ++k) {
        buffers[k] = 0;
        for (GLuint i = 1; i < MAX_BUFFERS; ++i) {
            if (g_buffers[i].used) continue;
            g_buffers[i].used = BUFFER_RESERVED;
            buffers[k] = i;
            break;
        }
        if (!buffers[k]) set_err(GL_OUT_OF_MEMORY);
    }
}

void glDeleteBuffers(GLsizei n, const GLuint *buffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    for (GLsizei k = 0; k < n; ++k) {
        GLuint b = buffers[k];
        if (!b || b >= MAX_BUFFERS || !g_buffers[b].used) continue;
        if (C.array_buffer == b) C.array_buffer = 0;
        if (C.element_buffer == b) C.element_buffer = 0;
        for (int i = 0; i < SGL_MAX_VERTEX_ATTRIBS; ++i) {
            if (C.attribs[i].buffer != b) continue;
            C.attribs[i].buffer = 0;
            C.attribs[i].ptr = NULL;   /* The former buffer offset is not a client pointer. */
        }
        free(g_buffers[b].data);
        g_buffers[b] = (buf_obj){0};
    }
}

GLboolean glIsBuffer(GLuint buffer)
{
    return buffer && buffer < MAX_BUFFERS && g_buffers[buffer].used == BUFFER_CREATED;
}

void glBindBuffer(GLenum target, GLuint buffer)
{
    GLTRACE("[bindbuf] target=0x%x buf=%u\n", target, buffer);
    GLuint *binding = buffer_binding(target);
    if (!binding) return;
    if (buffer >= MAX_BUFFERS) { set_err(GL_OUT_OF_MEMORY); return; }
    if (buffer && g_buffers[buffer].used != BUFFER_CREATED) {
        g_buffers[buffer].used = BUFFER_CREATED;
        g_buffers[buffer].usage = GL_STATIC_DRAW;
    }
    *binding = buffer;
}

void glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage)
{
    GLTRACE("[bufdata] target=0x%x size=%ld arraybuf=%u\n", target, (long)size, C.array_buffer);
    buf_obj *buffer = bound_buffer(target);
    if (!buffer) return;
    if (size < 0) { set_err(GL_INVALID_VALUE); return; }
    if (usage != GL_STATIC_DRAW && usage != GL_DYNAMIC_DRAW && usage != GL_STREAM_DRAW) {
        set_err(GL_INVALID_ENUM); return;
    }
    if ((size_t)size != buffer->size) {
        uint8_t *storage = size ? malloc((size_t)size) : NULL;
        if (size && !storage) { set_err(GL_OUT_OF_MEMORY); return; }
        free(buffer->data);
        buffer->data = storage;
        buffer->size = (size_t)size;
    }
    buffer->usage = usage;
    if (size && data) memcpy(buffer->data, data, (size_t)size);
}

void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void *data)
{
    buf_obj *buffer = bound_buffer(target);
    if (!buffer) return;
    if (offset < 0 || size < 0 || (size_t)offset > buffer->size ||
        (size_t)size > buffer->size - (size_t)offset) {
        set_err(GL_INVALID_VALUE); return;
    }
    if (size && data) memcpy(buffer->data + (size_t)offset, data, (size_t)size);
}

void glGetBufferParameteriv(GLenum target, GLenum pname, GLint *params)
{
    if (!params) return;
    const buf_obj *buffer = bound_buffer(target);
    if (!buffer) return;
    if (pname == GL_BUFFER_SIZE) *params = (GLint)buffer->size;
    else if (pname == GL_BUFFER_USAGE) *params = (GLint)buffer->usage;
    else set_err(GL_INVALID_ENUM);
}

/* ---- Shader & program objects (consolidated from sg_shader.c) ---- */
_Static_assert(GLSL_MAX_ATTRIBS == SGL_MAX_VERTEX_ATTRIBS, "attribute storage and API cap must match");

static shader_obj g_shaders[MAX_SHADERS];
prog_obj   g_programs[MAX_PROGRAMS];

volatile unsigned long sgl_dbg_shader_link_glsl = 0;
volatile unsigned long sgl_dbg_shader_link_builtin = 0;
volatile unsigned long sgl_dbg_shader_link_fail = 0;

static void set_log(char *dst, size_t dstsz, const char *src)
{
    if (!dstsz) return;
    size_t i = 0;
    if (src) for (; i + 1 < dstsz && src[i]; ++i) dst[i] = src[i];
    dst[i] = 0;
}

static void copy_info(const char *src, GLsizei bufSize, GLsizei *length, GLchar *dst)
{
    GLsizei n = 0;
    if (dst && bufSize > 0) {
        for (; n + 1 < bufSize && src && src[n]; ++n) dst[n] = src[n];
        dst[n] = 0;
    } else if (src) {
        while (src[n]) ++n;
    }
    if (length) *length = n;
}

static glsl_program *gp_of(GLuint p) { return (p && p < MAX_PROGRAMS && g_programs[p].used) ? g_programs[p].gp : 0; }
glsl_program *cur_gp(void)    { return gp_of(C.cur_program); }

GLuint glCreateShader(GLenum type)
{
    if (type != GL_VERTEX_SHADER && type != GL_FRAGMENT_SHADER) { set_err(GL_INVALID_ENUM); return 0; }
    for (GLuint i = 1; i < MAX_SHADERS; ++i)
        if (!g_shaders[i].used) {
            g_shaders[i] = (shader_obj){ .used = 1, .stage = type == GL_FRAGMENT_SHADER };
            return i;
        }
    set_err(GL_INVALID_OPERATION); return 0;
}

static void release_shader(shader_obj *sh)
{
    if (sh->attachments || !sh->delete_pending) return;
    if (sh->compiled_src != sh->src) free(sh->compiled_src);
    free(sh->src);
    *sh = (shader_obj){0};
}

void glDeleteShader(GLuint s)
{
    if (!s || s >= MAX_SHADERS || !g_shaders[s].used) return;
    shader_obj *sh = &g_shaders[s];
    sh->delete_pending = 1;
    release_shader(sh);
}

GLboolean glIsShader(GLuint s)
{
    return (s && s < MAX_SHADERS && g_shaders[s].used) ? GL_TRUE : GL_FALSE;
}

void glShaderSource(GLuint s, GLsizei count, const GLchar *const *str, const GLint *len)
{
    if (!s || s >= MAX_SHADERS || !g_shaders[s].used) return;
    if (count < 0) { set_err(GL_INVALID_VALUE); return; }
    size_t total = 0;
    for (GLsizei i = 0; i < count; ++i) if (str[i]) {
        size_t length = len && len[i] >= 0 ? (size_t)len[i] : strlen(str[i]);
        if (length >= SIZE_MAX - total) { set_err(GL_OUT_OF_MEMORY); return; }
        total += length;
    }
    char *src = malloc(total + 1);
    if (!src) { set_err(GL_OUT_OF_MEMORY); return; }
    size_t off = 0;
    for (GLsizei i = 0; i < count; ++i) if (str[i]) {
        size_t length = len && len[i] >= 0 ? (size_t)len[i] : strlen(str[i]);
        memcpy(src + off, str[i], length);
        off += length;
    }
    src[off] = 0;
    shader_obj *sh = &g_shaders[s];
    if (sh->src != sh->compiled_src) free(sh->src);
    sh->src = src;
}

void glCompileShader(GLuint s)
{
    if (!s || s >= MAX_SHADERS || !g_shaders[s].used) return;
    shader_obj *sh = &g_shaders[s];
    char err[256]; err[0] = 0;
    int compiled = sh->src && glsl_try_compile(sh->stage, sh->src, err, sizeof err);
    if (sh->compiled_src != sh->src) free(sh->compiled_src);
    sh->compiled_src = compiled ? sh->src : NULL;
    set_log(sh->log, sizeof(sh->log), compiled ? "" : (err[0] ? err : "compile failed"));
    if (!compiled) {
        static const char vermsg[] = "only GLSL ES 1.00";
        int probe = 1;
        for (int i = 0; vermsg[i]; ++i) if (err[i] != vermsg[i]) { probe = 0; break; }
        if (!probe) {
            printf("softgles2: %s shader COMPILE FAILED: %s\n",
                   g_shaders[s].stage ? "fragment" : "vertex", err[0] ? err : "(no message)");
            if (g_shaders[s].src)
                printf("---- shader source ----\n%s\n-----------------------\n", g_shaders[s].src);
        }
    }
}

void glGetShaderiv(GLuint s, GLenum pname, GLint *params)
{
    if (!params) return;
    if (pname == GL_COMPILE_STATUS)
        *params = s && s < MAX_SHADERS && g_shaders[s].compiled_src;
    else if (pname == GL_DELETE_STATUS) *params = s && s < MAX_SHADERS && g_shaders[s].delete_pending;
    else if (pname == GL_SHADER_TYPE) *params = (s && s < MAX_SHADERS && g_shaders[s].used) ? (g_shaders[s].stage ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER) : 0;
    else if (pname == GL_INFO_LOG_LENGTH) *params = (s < MAX_SHADERS && g_shaders[s].log[0]) ? (GLint)strlen(g_shaders[s].log) + 1 : 0;
    else if (pname == GL_SHADER_SOURCE_LENGTH) *params = (s < MAX_SHADERS && g_shaders[s].src) ? (GLint)strlen(g_shaders[s].src) + 1 : 0;
    else *params = 0;
}

void glGetShaderInfoLog(GLuint s, GLsizei bufSize, GLsizei *length, GLchar *infoLog)
{
    const char *log = (s && s < MAX_SHADERS && g_shaders[s].used) ? g_shaders[s].log : "";
    copy_info(log, bufSize, length, infoLog);
}

void glGetShaderSource(GLuint s, GLsizei bufSize, GLsizei *length, GLchar *source)
{
    const char *src = (s && s < MAX_SHADERS && g_shaders[s].used && g_shaders[s].src) ? g_shaders[s].src : "";
    copy_info(src, bufSize, length, source);
}

void glGetShaderPrecisionFormat(GLenum shaderType, GLenum precisionType, GLint *range, GLint *precision)
{
    if (shaderType != GL_VERTEX_SHADER && shaderType != GL_FRAGMENT_SHADER) { set_err(GL_INVALID_ENUM); return; }
    enum { LOW_FLOAT = 0x8DF0, LOW_INT = 0x8DF3, HIGH_INT = 0x8DF5 };
    if (precisionType < LOW_FLOAT || precisionType > HIGH_INT) { set_err(GL_INVALID_ENUM); return; }
    int integer = precisionType >= LOW_INT;
    if (range) range[0] = range[1] = integer ? 23 : 127;
    if (precision) *precision = integer ? 0 : 23;
}

void glReleaseShaderCompiler(void) { }

void glShaderBinary(GLsizei n, const GLuint *shaders, GLenum binaryFormat, const void *binary, GLsizei length)
{
    (void)n; (void)shaders; (void)binaryFormat; (void)binary; (void)length;
    set_err(GL_INVALID_OPERATION);
}

GLuint glCreateProgram(void)
{
    for (GLuint i = 1; i < MAX_PROGRAMS; ++i)
        if (!g_programs[i].used) { g_programs[i].used = 1; g_programs[i].vs = 0; g_programs[i].fs = 0; g_programs[i].gp = 0; g_programs[i].color_attrib_loc = -1; g_programs[i].log[0] = 0; return i; }
    set_err(GL_INVALID_OPERATION); return 0;
}

void glDeleteProgram(GLuint p)
{
    if (!p || p >= MAX_PROGRAMS || !g_programs[p].used) return;
    if (C.cur_program == p) C.cur_program = 0;
    if (g_programs[p].gp) {
        sg_framebin_barrier();
        glsl_program_destroy(g_programs[p].gp);
    }
    if (g_programs[p].vs) glDetachShader(p, g_programs[p].vs);
    if (g_programs[p].fs) glDetachShader(p, g_programs[p].fs);
    memset(&g_programs[p], 0, sizeof(g_programs[p]));
}

GLboolean glIsProgram(GLuint p)
{
    return (p && p < MAX_PROGRAMS && g_programs[p].used) ? GL_TRUE : GL_FALSE;
}

void glAttachShader(GLuint p, GLuint s)
{
    if (!p || p >= MAX_PROGRAMS || !g_programs[p].used || !s || s >= MAX_SHADERS || !g_shaders[s].used) return;
    shader_obj *sh = &g_shaders[s];
    GLuint *slot = sh->stage ? &g_programs[p].fs : &g_programs[p].vs;
    if (*slot) { set_err(GL_INVALID_OPERATION); return; }
    *slot = s;
    ++sh->attachments;
}

void glDetachShader(GLuint p, GLuint s)
{
    if (!p || p >= MAX_PROGRAMS || !g_programs[p].used) return;
    if (!s) return;
    if (g_programs[p].vs == s) g_programs[p].vs = 0;
    else if (g_programs[p].fs == s) g_programs[p].fs = 0;
    else return;
    shader_obj *sh = &g_shaders[s];
    --sh->attachments;
    release_shader(sh);
}

void glLinkProgram(GLuint p)
{
    if (!p || p >= MAX_PROGRAMS || !g_programs[p].used) return;
    prog_obj *po = &g_programs[p];
    po->log[0] = 0;
    po->validated = 0;
    po->color_attrib_loc = -1;
    for (int b = 0; b < po->nabind; ++b) {
        if (po->abind[b].name[0] == '_' && !strcmp(po->abind[b].name, "_gl4es_Color")) {
            int loc = po->abind[b].index;
            if (loc >= 0 && loc < SGL_MAX_VERTEX_ATTRIBS)
                po->color_attrib_loc = loc;
            break;
        }
    }
    if (po->gp) {
        sg_framebin_barrier();
        glsl_program_destroy(po->gp);
        po->gp = 0;
    }
    GLuint vs = po->vs, fs = po->fs;
    if (vs && fs && g_shaders[vs].compiled_src && g_shaders[fs].compiled_src) {
        glsl_program *gp = glsl_program_create();
        char err[128]; err[0] = 0;
        int ok = gp && glsl_attach_source(gp, 0, g_shaders[vs].compiled_src, err, sizeof err)
                    && glsl_attach_source(gp, 1, g_shaders[fs].compiled_src, err, sizeof err);
        if (ok) {
            for (int i = 0; i < po->nabind; ++i) glsl_bind_attrib(gp, po->abind[i].index, po->abind[i].name);
            ok = glsl_link(gp, err, sizeof err);
        }
        if (ok) {
            po->gp = gp;
            if (sgl_diag_enabled) sgl_dbg_shader_link_glsl++;
        } else {
            if (sgl_diag_enabled) sgl_dbg_shader_link_fail++;
            set_log(po->log, sizeof(po->log), err[0] ? err : "link failed");
            if (gp) glsl_program_destroy(gp);
        }
#if !defined(SGL_BAREMETAL)
        if (getenv("SGL_TRACE")) {
            fprintf(stderr, "[sgl link] prog=%u -> %s (err='%s')\n", p, ok ? "GLSL" : "FALLBACK", err);
            if (!ok) fprintf(stderr, "==VS==\n%s\n==FS==\n%s\n", g_shaders[vs].compiled_src, g_shaders[fs].compiled_src);
        }
#endif
    } else {
        set_log(po->log, sizeof(po->log), "link requires a compiled vertex and fragment shader");
        if (sgl_diag_enabled) sgl_dbg_shader_link_fail++;
    }
}

void glValidateProgram(GLuint p)
{
    if (!p || p >= MAX_PROGRAMS || !g_programs[p].used) { set_err(GL_INVALID_VALUE); return; }
    g_programs[p].validated = g_programs[p].gp != NULL;
}

void glGetProgramiv(GLuint p, GLenum pname, GLint *params)
{
    if (!params) return;
    glsl_program *gp = gp_of(p);
    switch (pname) {
    case GL_LINK_STATUS:      *params = gp ? GL_TRUE : GL_FALSE; break;
    case GL_VALIDATE_STATUS:  *params = p < MAX_PROGRAMS && g_programs[p].validated; break;
    case GL_DELETE_STATUS:    *params = GL_FALSE; break;
    case GL_INFO_LOG_LENGTH:  *params = (p < MAX_PROGRAMS && g_programs[p].log[0]) ? (GLint)strlen(g_programs[p].log) + 1 : 0; break;
    case GL_ATTACHED_SHADERS: *params = (p && p < MAX_PROGRAMS && g_programs[p].used ? (g_programs[p].vs ? 1 : 0) + (g_programs[p].fs ? 1 : 0) : 0); break;
    case GL_ACTIVE_ATTRIBUTES: *params = gp ? glsl_num_attribs(gp) : 0; break;
    case GL_ACTIVE_UNIFORMS:   *params = gp ? glsl_num_uniforms(gp) : 0; break;
    case GL_ACTIVE_ATTRIBUTE_MAX_LENGTH: *params = gp ? glsl_attrib_max_name(gp) : 0; break;
    case GL_ACTIVE_UNIFORM_MAX_LENGTH: *params = gp ? glsl_uniform_max_name(gp) : 0; break;
    default: *params = 0; break;
    }
}

void glGetProgramInfoLog(GLuint p, GLsizei bufSize, GLsizei *length, GLchar *infoLog)
{
    const char *log = (p && p < MAX_PROGRAMS && g_programs[p].used) ? g_programs[p].log : "";
    copy_info(log, bufSize, length, infoLog);
}

void glGetAttachedShaders(GLuint p, GLsizei maxCount, GLsizei *count, GLuint *shaders)
{
    GLsizei n = 0;
    if (p && p < MAX_PROGRAMS && g_programs[p].used) {
        if (g_programs[p].vs) { if (shaders && n < maxCount) shaders[n] = g_programs[p].vs; ++n; }
        if (g_programs[p].fs) { if (shaders && n < maxCount) shaders[n] = g_programs[p].fs; ++n; }
    }
    if (count) *count = n < maxCount ? n : maxCount;
}

void glGetActiveAttrib(GLuint program, GLuint index, GLsizei bufSize, GLsizei *length,
                       GLint *size, GLenum *type, GLchar *name)
{
    glsl_program *gp = gp_of(program);
    int sz = 1, ty = 0, loc = 0;
    if (gp && glsl_get_attrib(gp, (int)index, name, bufSize, &sz, &ty, &loc)) {
        int n = 0;
        if (name && bufSize > 0) while (name[n]) ++n;
        if (length) *length = n;
        if (size) *size = sz;
        if (type) *type = (GLenum)ty;
    } else {
        if (length) *length = 0;
        if (name && bufSize) name[0] = 0;
    }
}

void glGetActiveUniform(GLuint program, GLuint index, GLsizei bufSize, GLsizei *length,
                        GLint *size, GLenum *type, GLchar *name)
{
    glsl_program *gp = gp_of(program);
    int sz = 1, ty = 0;
    if (gp && glsl_get_uniform(gp, (int)index, name, bufSize, &sz, &ty)) {
        int n = 0;
        if (name && bufSize > 0) while (name[n]) ++n;
        if (length) *length = n;
        if (size) *size = sz;
        if (type) *type = (GLenum)ty;
    } else {
        if (length) *length = 0;
        if (name && bufSize) name[0] = 0;
    }
}

void glUseProgram(GLuint p) { GLTRACE("[useprog] %u (gp=%d)\n", p, gp_of(p)?1:0); C.cur_program = p; }

void glBindAttribLocation(GLuint program, GLuint index, const GLchar *name)
{
    if (!program || program >= MAX_PROGRAMS || !g_programs[program].used ||
        index >= SGL_MAX_VERTEX_ATTRIBS) {
        set_err(GL_INVALID_VALUE);
        return;
    }
    if (!name || !strncmp(name, "gl_", 3)) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    prog_obj *po = &g_programs[program];
    glsl_record_attrib_binding(po->abind, &po->nabind, (int)index, name);
}

GLint glGetAttribLocation(GLuint program, const GLchar *name)
{
    glsl_program *gp = gp_of(program);
    if (gp) return glsl_attrib_location(gp, name);
    if (!strcmp(name, "position") || !strcmp(name, "a_position") || !strcmp(name, "aPosition")) return SGL_ATTRIB_POSITION;
    if (!strcmp(name, "color")    || !strcmp(name, "a_color")    || !strcmp(name, "aColor"))    return SGL_ATTRIB_COLOR;
    if (!strcmp(name, "texcoord") || !strcmp(name, "a_texcoord") || !strcmp(name, "aTexCoord")) return SGL_ATTRIB_TEXCOORD;
    return -1;
}

GLint glGetUniformLocation(GLuint program, const GLchar *name)
{
    glsl_program *gp = gp_of(program);
    if (gp) return glsl_uniform_location(gp, name);
    if (!strcmp(name, "mvp") || !strcmp(name, "u_mvp") || !strcmp(name, "uMVP") || !strcmp(name, "matrix")) return 0;
    if (!strcmp(name, "tex0") || !strcmp(name, "sampler") || !strcmp(name, "u_tex") || !strcmp(name, "texture")) return 1;
    return -1;
}

void glUniform1i(GLint location, GLint v0)
{
    glsl_program *gp = cur_gp();
    if (gp) {
        if (glsl_sampler_units_change(gp, location, &v0, 1)) {
            sg_framebin_barrier();
            glsl_uniform_sampler(gp, location, v0);
        }
        glsl_uniform_ints(gp, location, &v0, 1);
        return;
    }
    if (location == 1) C.sampler_unit = v0;
}

void glUniform1f(GLint location, GLfloat v0) { glUniform1fv(location, 1, &v0); }
void glUniform2f(GLint location, GLfloat v0, GLfloat v1)
{ GLfloat v[2] = { v0, v1 }; glUniform2fv(location, 1, v); }
void glUniform3f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2)
{ GLfloat v[3] = { v0, v1, v2 }; glUniform3fv(location, 1, v); }

static int uniform_components(GLsizei count, int width)
{
    return count > GLSL_USTORE_FLOATS / width ? GLSL_USTORE_FLOATS : count * width;
}

void glUniform1iv(GLint location, GLsizei count, const GLint *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        if (glsl_sampler_units_change(gp, location, value, count)) {
            sg_framebin_barrier();
            glsl_uniform_samplers(gp, location, value, count);
        }
        glsl_uniform_ints(gp, location, value, uniform_components(count, 1));
        return;
    }
    if (location == 1) C.sampler_unit = value[0];
}

void glUniform1fv(GLint location, GLsizei count, const GLfloat *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform(gp, location, value, uniform_components(count, 1));
        return;
    }
    (void)location;
}

void glUniform2iv(GLint location, GLsizei count, const GLint *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform_ints(gp, location, value, uniform_components(count, 2));
        return;
    }
    (void)location;
}

void glUniform2fv(GLint location, GLsizei count, const GLfloat *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform(gp, location, value, uniform_components(count, 2));
        return;
    }
    (void)location;
}

void glUniform3iv(GLint location, GLsizei count, const GLint *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform_ints(gp, location, value, uniform_components(count, 3));
        return;
    }
    (void)location;
}

void glUniform3fv(GLint location, GLsizei count, const GLfloat *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform(gp, location, value, uniform_components(count, 3));
        return;
    }
    (void)location;
}

void glUniform4f(GLint location, GLfloat a, GLfloat b, GLfloat c, GLfloat d)
{
    glsl_program *gp = cur_gp();
    if (gp) { float v[4] = { a, b, c, d }; glsl_uniform(gp, location, v, 4); return; }
    (void)location; (void)a; (void)b; (void)c; (void)d;
}

void glUniform2i(GLint location, GLint v0, GLint v1)
{ GLint v[2] = { v0, v1 }; glUniform2iv(location, 1, v); }
void glUniform3i(GLint location, GLint v0, GLint v1, GLint v2)
{ GLint v[3] = { v0, v1, v2 }; glUniform3iv(location, 1, v); }
void glUniform4i(GLint location, GLint v0, GLint v1, GLint v2, GLint v3)
{ GLint v[4] = { v0, v1, v2, v3 }; glUniform4iv(location, 1, v); }

void glUniform4iv(GLint location, GLsizei count, const GLint *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform_ints(gp, location, value, uniform_components(count, 4));
        return;
    }
    (void)location;
}

void glUniform4fv(GLint location, GLsizei count, const GLfloat *value)
{
    if (!value || count <= 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform(gp, location, value, uniform_components(count, 4));
        return;
    }
    (void)location;
}

void glUniformMatrix4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    if (count < 0) { set_err(GL_INVALID_VALUE); return; }
    if (transpose != GL_FALSE) { set_err(GL_INVALID_VALUE); return; }
    if (!value || count == 0) return;
    glsl_program *gp = cur_gp();
    if (gp) {
        glsl_uniform(gp, location, value, uniform_components(count, 16));
        return;
    }
    if (location != 0) return;
    memcpy(C.mvp, value, sizeof(C.mvp));
    C.mvp_set = 1;
}

static void uniform_matrix_small(GLint location, GLsizei count, GLboolean transpose,
                                 const GLfloat *value, int dim)
{
    if (!value || count < 0) { if (count < 0) set_err(GL_INVALID_VALUE); return; }
    if (transpose != GL_FALSE) { set_err(GL_INVALID_VALUE); return; }
    glsl_program *gp = cur_gp();
    if (!gp || location < 0 || count == 0) return;
    glsl_uniform(gp, location, value, uniform_components(count, dim * dim));
}

void glUniformMatrix2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{ uniform_matrix_small(location, count, transpose, value, 2); }
void glUniformMatrix3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{ uniform_matrix_small(location, count, transpose, value, 3); }

/* ---- sg_frag (folded from sg_frag.c) ---- */
int sgl_fragment_mip_rows = 1;
int sgl_fragment_sample_groups = (SGL_SIMT_LANES > 16);
unsigned long sgl_batch_admit[9];
unsigned long sgl_batch_sampler_seen[GLSL_MAX_SAMPLERS];

/* FragCoord storage lives in glsl_simt.c so GLSLCORE-only test payloads link. */

void sg_frag_ctx_init(sg_frag_ctx *ctx, glsl_program *gp, const sgl_tex *const *samplers)
{
    if (!ctx) return;
    ctx->gp = gp;
    ctx->ustore = 0;   /* immediate-mode: read gp->ustore live (FrameBin sets a snapshot) */
    ctx->batch_mip_count=0;
    for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) {
        ctx->samplers[i] = (samplers && i < GLSL_MAX_SAMPLERS) ? samplers[i] : 0;
    }
}

int sg_frag_cb_scalar(void *ctx, const float *vary, float rgba[4])
{
    sg_frag_ctx *fc = (sg_frag_ctx *)ctx;
    SG_NSZ_SCOPE(fs_scalar);
    return glsl_run_fragment_u(fc->gp, vary, fc->samplers, fc->ustore, rgba);
}

static int sampler_batch_independent(const sgl_tex *t)
{
    if(!t||t->is_depth||!t->min_filter)return 1;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    extern int sgl_rvv_mag_downgrade_enabled,sgl_mip_enabled;
    /* Both analytic and endpoint-estimate sampler branches reduce to the same
     * bilinear fetch under these conditions. No per-batch derivative is needed. */
    return t->min_filter==1&&!sgl_rvv_mag_downgrade_enabled&&t->max_aniso<=1.f&&
           !(sgl_mip_enabled&&t->mip_filter&&t->nmip>1);
#else
    return 0;
#endif
}

int sg_frag_batch_rows_safe(sg_frag_ctx *ctx)
{
#define BATCH_ADMIT(V,R) do { if(sgl_prof_enabled)++sgl_batch_admit[R];return (V); } while(0)
    ctx->batch_mip_count = 0;
    for (int i = 0; i < GLSL_MAX_SAMPLERS; ++i) {
        const sgl_tex *t = ctx->samplers[i];
        if (!t) continue;
        if (sgl_sampler_mixed_filter(t)) BATCH_ADMIT(0, 2);
        if (t->is_cube) {
            for (int face = 0; face < 6; ++face)
                if (t->cube_faces[face] && sgl_sampler_mixed_filter(t->cube_faces[face]))
                    BATCH_ADMIT(0, 2);
        }
    }
    if(sgl_fragment_sample_groups && glsl_fs_supports_sample_groups(ctx->gp)) {
        BATCH_ADMIT(3,8); /* sampling remains within the original source batches */
    }
    /* Include every bound sampler and cube face conservatively. */
    int independent=1;
    for(int i=0;i<GLSL_MAX_SAMPLERS;++i) {
        const sgl_tex *t=ctx->samplers[i];
        if(!t)continue;
        if(!sampler_batch_independent(t))independent=0;
        if(t->is_cube)for(int f=0;f<6;++f)
            if(!sampler_batch_independent(t->cube_faces[f]))independent=0;
    }
    if(independent)BATCH_ADMIT(1,0);
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    extern int sgl_lod_deriv_enabled,sgl_rvv_mag_downgrade_enabled;
    if(!sgl_fragment_mip_rows||!sgl_lod_deriv_enabled||sgl_rvv_mag_downgrade_enabled)BATCH_ADMIT(0,2);
    int units[7],varying[7];
    int count=glsl_fs_batch_sampler_layout(ctx->gp,units,varying);
    if(!count)BATCH_ADMIT(0,3);
    for(int i=0;i<count;++i) {
        if(units[i]<0||units[i]>=GLSL_MAX_SAMPLERS)continue; /* kernel returns white */
        const sgl_tex *t=ctx->samplers[units[i]];
        if(sgl_prof_enabled&&!sgl_prof_quiet&&t&&!sgl_batch_sampler_seen[units[i]]++)
            printf("[rprof-pool-sampler] unit=%d varying=%d cube=%d linear=%d mips=%d mipfilter=%d aniso=%d\n",
                units[i],varying[i],t->is_cube,t->min_filter,t->nmip,t->mip_filter,(int)t->max_aniso);
        if(t&&t->is_cube)for(int f=0;f<6;++f)
            if(!sampler_batch_independent(t->cube_faces[f]))BATCH_ADMIT(0,4);
        if(sampler_batch_independent(t))continue;
        if(varying[i]<0)BATCH_ADMIT(0,5);
        if(t&&t->max_aniso>1.f)BATCH_ADMIT(0,6);
        if(!t||t->is_cube||t->min_filter!=1||ctx->batch_mip_count==3)BATCH_ADMIT(0,7);
        int k=ctx->batch_mip_count++;
        ctx->batch_mip_tex[k]=t;ctx->batch_mip_vary[k]=varying[i];
    }
    BATCH_ADMIT(ctx->batch_mip_count?2:1,ctx->batch_mip_count?1:0);
#else
    BATCH_ADMIT(0,2);
#endif
#undef BATCH_ADMIT
}

int sg_frag_cb_simt(void *ctx, const float *varys, int vl, float *out)
{
    (void)vl;
    sg_frag_ctx *fc = (sg_frag_ctx *)ctx;
    return glsl_run_fragment_simt_u(fc->gp, varys, 0, vl, fc->samplers, fc->ustore, out);
}

/* ---- Framebuffer & FBO management (consolidated from sg_fb.c) ---- */
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define SG_FB_RVV 1
#else
#  define SG_FB_RVV 0
#endif
#define SGL_FB_ALIGN 128u

sgl_framebuffer *sgl_fb_create_ex(int w, int h, unsigned flags)
{
    sgl_framebuffer *fb = (sgl_framebuffer *)malloc(sizeof(*fb));
    if (!fb) return 0;
    memset(fb, 0, sizeof(*fb));
    fb->w = w;
    fb->h = h;
    size_t n = (size_t)w * (size_t)h;
    if (flags & SGL_FB_COLOR) {
        fb->color = (uint32_t *)sgl_alloc_aligned_bytes(n * sizeof(uint32_t), SGL_FB_ALIGN, &fb->color_alloc);
        /* Zero it: Doom 3 does not color-clear the 3D view every frame and softgles2
         * swaps front/back at present, so any pixel a surface never writes (e.g. the
         * sky opening the skybox stage fails to rasterise) would otherwise show raw
         * heap/stale junk as high-frequency noise. Zeroing makes such regions black. */
        if (fb->color) memset(fb->color, 0, n * sizeof(uint32_t));
    }
    if (flags & SGL_FB_DEPTH) {
        fb->depth = (float *)sgl_alloc_aligned_bytes(n * sizeof(float), SGL_FB_ALIGN, &fb->depth_alloc);
        int ztw = (w + SGL_ZTILE_W - 1) >> SGL_ZTILE_W_SHIFT;
        int zth = (h + SGL_ZTILE_H - 1) >> SGL_ZTILE_H_SHIFT;
        if (ztw < 1) ztw = 1;
        if (zth < 1) zth = 1;
        fb->depth_tiles = (float *)malloc((size_t)ztw * (size_t)zth * 2u * sizeof(float));
        if (fb->depth_tiles) {
            fb->depth_tiles_w = ztw;
            fb->depth_tiles_h = zth;
            for (int i = 0; i < ztw * zth; ++i) {
                fb->depth_tiles[i * 2 + 0] = SGL_ZTILE_UNTRACKED_LO;
                fb->depth_tiles[i * 2 + 1] = SGL_ZTILE_UNTRACKED_HI;
            }
        }
    }
    if (flags & SGL_FB_STENCIL) {
        fb->stencil = (uint8_t *)sgl_alloc_aligned_bytes(n * sizeof(uint8_t), SGL_FB_ALIGN, &fb->stencil_alloc);
        int stw = (w + SGL_STILE_W - 1) >> SGL_STILE_W_SHIFT;
        int sth = (h + SGL_STILE_H - 1) >> SGL_STILE_H_SHIFT;
        if (stw < 1) stw = 1;
        if (sth < 1) sth = 1;
        fb->stencil_tiles = (uint16_t *)malloc((size_t)stw * (size_t)sth * sizeof(uint16_t));
        if (fb->stencil_tiles) {
            fb->stencil_tiles_w = stw;
            fb->stencil_tiles_h = sth;
            for (int i = 0; i < stw * sth; ++i)
                fb->stencil_tiles[i] = SGL_STILE_UNKNOWN;
        }
    }
    if (((flags & SGL_FB_COLOR) && !fb->color) ||
        ((flags & SGL_FB_DEPTH) && !fb->depth) ||
        ((flags & SGL_FB_STENCIL) && !fb->stencil)) {
        sgl_fb_destroy(fb);
        return 0;
    }
    return fb;
}

sgl_framebuffer *sgl_fb_create(int w, int h)
{
    return sgl_fb_create_ex(w, h, SGL_FB_DEFAULT);
}

void sgl_fb_destroy(sgl_framebuffer *fb)
{
    if (!fb) return;
    if (!fb->color_external)
        free(fb->color_alloc ? fb->color_alloc : fb->color);
    free(fb->depth_alloc ? fb->depth_alloc : fb->depth);
    free(fb->stencil_alloc ? fb->stencil_alloc : fb->stencil);
    free(fb->stencil_tiles);
    free(fb->depth_tiles);
    free(fb);
}

void sgl_fb_swap_storage(sgl_framebuffer *a, sgl_framebuffer *b)
{
    if (!a || !b || a->w != b->w || a->h != b->h) return;
    uint32_t *color = a->color; a->color = b->color; b->color = color;
    float *depth = a->depth; a->depth = b->depth; b->depth = depth;
    uint8_t *stencil = a->stencil; a->stencil = b->stencil; b->stencil = stencil;
    void *owner = a->color_alloc; a->color_alloc = b->color_alloc; b->color_alloc = owner;
    owner = a->depth_alloc; a->depth_alloc = b->depth_alloc; b->depth_alloc = owner;
    owner = a->stencil_alloc; a->stencil_alloc = b->stencil_alloc; b->stencil_alloc = owner;
    uint8_t ext = a->color_external; a->color_external = b->color_external; b->color_external = ext;
    uint32_t cc = a->clear_color; a->clear_color = b->clear_color; b->clear_color = cc;
    float cd = a->clear_depth; a->clear_depth = b->clear_depth; b->clear_depth = cd;
    uint8_t cs = a->clear_stencil; a->clear_stencil = b->clear_stencil; b->clear_stencil = cs;
    uint8_t cv = a->clear_valid; a->clear_valid = b->clear_valid; b->clear_valid = cv;
    uint16_t *st = a->stencil_tiles; a->stencil_tiles = b->stencil_tiles; b->stencil_tiles = st;
    int stw = a->stencil_tiles_w; a->stencil_tiles_w = b->stencil_tiles_w; b->stencil_tiles_w = stw;
    int sth = a->stencil_tiles_h; a->stencil_tiles_h = b->stencil_tiles_h; b->stencil_tiles_h = sth;
    float *zt = a->depth_tiles; a->depth_tiles = b->depth_tiles; b->depth_tiles = zt;
    int ztw = a->depth_tiles_w; a->depth_tiles_w = b->depth_tiles_w; b->depth_tiles_w = ztw;
    int zth = a->depth_tiles_h; a->depth_tiles_h = b->depth_tiles_h; b->depth_tiles_h = zth;
}

void sgl_fb_bind_external_color(sgl_framebuffer *fb, uint32_t *color)
{
    if (!fb) return;
    if (!fb->color_external)
        free(fb->color_alloc ? fb->color_alloc : fb->color);
    fb->color = color;
    fb->color_alloc = 0;
    fb->color_external = color ? 1u : 0u;
    fb->clear_valid = 0;
}

static void sgl_copy_u32_no_overlap(uint32_t *restrict dst, const uint32_t *restrict src, size_t n)
{
#if SG_FB_RVV
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        __riscv_vse32_v_u32m4(dst + i, __riscv_vle32_v_u32m4(src + i, vl), vl);
        i += vl;
    }
#else
    memcpy(dst, src, n * sizeof(*dst));
#endif
}

static void sgl_copy_u32(uint32_t *dst, const uint32_t *src, size_t n)
{
    if (dst == src || !n) return;
    uintptr_t a = (uintptr_t)dst, b = (uintptr_t)src;
    size_t bytes = n * sizeof(*dst);
    uintptr_t distance = a > b ? a - b : b - a;
    if (distance < bytes || ((a | b) % alignof(uint32_t)))
        memmove(dst, src, bytes);
    else
        sgl_copy_u32_no_overlap(dst, src, n);
}

void sgl_present_copy(sgl_framebuffer *dst, const sgl_framebuffer *src)
{
    if (!dst || !src || !dst->color || !src->color || dst->w != src->w || dst->h != src->h) return;
    sgl_copy_u32(dst->color, src->color, (size_t)dst->w * (size_t)dst->h);
    dst->clear_color = src->clear_color;
    dst->clear_depth = src->clear_depth;
    dst->clear_stencil = src->clear_stencil;
    dst->clear_valid = src->clear_valid;
}

static void sgl_blit_rgba32_rect(sgl_framebuffer *dst, const uint8_t *src, int pitch,
                                 int src_w, int src_h, int rx, int ry, int rw, int rh)
{
    if (!dst || !dst->color || !src || pitch <= 0 || rw <= 0 || rh <= 0) return;
    for (int y = 0; y < rh; ++y) {
        int sy = ry + y;
        if (sy < 0 || sy >= src_h || sy >= dst->h) continue;
        int x0 = rx;
        int x1 = rx + rw;
        if (x0 < 0) x0 = 0;
        if (x1 > src_w) x1 = src_w;
        if (x1 > dst->w) x1 = dst->w;
        if (x1 <= x0) continue;
        const uint32_t *srow = (const uint32_t *)(src + (size_t)sy * (size_t)pitch);
        sgl_copy_u32(&dst->color[(size_t)sy * (size_t)dst->w + (size_t)x0], &srow[x0], (size_t)(x1 - x0));
    }
}

void sgl_blit_rgba32(sgl_framebuffer *dst, const void *pixels, int pitch,
                     int w, int h, const int *rects, int numrects)
{
    const uint8_t *src = (const uint8_t *)pixels;
    if (!dst || !dst->color || !src || pitch <= 0 || w <= 0 || h <= 0) return;
    if (rects && numrects > 0) {
        for (int r = 0; r < numrects; ++r) {
            sgl_blit_rgba32_rect(dst, src, pitch, w, h,
                                 rects[r * 4 + 0], rects[r * 4 + 1],
                                 rects[r * 4 + 2], rects[r * 4 + 3]);
        }
    } else {
        sgl_blit_rgba32_rect(dst, src, pitch, w, h, 0, 0, w, h);
    }
    dst->clear_valid = 0;
}

static int sgl_fb_can_swap_storage(const sgl_framebuffer *a, const sgl_framebuffer *b)
{
    return a && b &&
           a->w == b->w && a->h == b->h &&
           !!a->color == !!b->color &&
           !!a->depth == !!b->depth &&
           !!a->stencil == !!b->stencil &&
           (!a->color || (a->color_alloc && b->color_alloc)) &&
           (!a->depth || (a->depth_alloc && b->depth_alloc)) &&
           (!a->stencil || (a->stencil_alloc && b->stencil_alloc));
}

int sgl_present(sgl_framebuffer *front, sgl_framebuffer *back, int mode)
{
    /* Frame boundary: drain any deferred (FrameBin) commands to the framebuffer
     * BEFORE reclaiming the arena, then reset this frame's transient draw
     * scratch (pv/vb/idx). Present only touches framebuffers, never the arena. */
    sg_framebin_flush();
    sg_frame_reset();
    if (!front || !back || front->w != back->w || front->h != back->h)
        return 0;
    if (mode == SGL_PRESENT_AUTO) {
        mode = sgl_fb_can_swap_storage(front, back) ? SGL_PRESENT_SWAP : SGL_PRESENT_COPY_RGBA32;
    }
    if (mode == SGL_PRESENT_SWAP) {
        if (!sgl_fb_can_swap_storage(front, back))
            return 0;
        sgl_fb_swap_storage(front, back);
        return 1;
    }
    if (mode == SGL_PRESENT_COPY_RGBA32) {
        if (!front->color || !back->color)
            return 0;
        sgl_present_copy(front, back);
        return 1;
    }
    return 0;
}

uint32_t sgl_pixel(const sgl_framebuffer *fb, int x, int y)
{
    if (x < 0 || y < 0 || x >= fb->w || y >= fb->h) return 0;
    return fb->color[y * fb->w + x];
}

uint32_t sgl_fnv1a(const sgl_framebuffer *fb)
{
    const unsigned char *p = (const unsigned char *)fb->color;
    size_t n = (size_t)fb->w * fb->h * sizeof(uint32_t);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 16777619u; }
    return h;
}

/* FNV-1a over RGB only — alpha byte masked out. Lets the golden gate prove an
 * alpha-channel change (e.g. storing real framebuffer alpha) left RGB intact. */
uint32_t sgl_fnv1a_rgb(const sgl_framebuffer *fb)
{
    const uint32_t *p = fb->color;
    size_t n = (size_t)fb->w * fb->h;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        uint32_t w = p[i];
        h ^= (unsigned char)(w);        h *= 16777619u;
        h ^= (unsigned char)(w >> 8);   h *= 16777619u;
        h ^= (unsigned char)(w >> 16);  h *= 16777619u;
    }
    return h;
}


void sgl_dump_ascii(const sgl_framebuffer *fb, int cols, int rows)
{
    static const char ramp[] = " .:-=+*#%@";
    const int levels = (int)sizeof(ramp) - 2;

    for (int cy = 0; cy < rows; ++cy) {
        for (int cx = 0; cx < cols; ++cx) {
            int x0 = (int)((long)cx * fb->w / cols);
            int x1 = (int)((long)(cx + 1) * fb->w / cols);
            int y0 = (int)((long)cy * fb->h / rows);
            int y1 = (int)((long)(cy + 1) * fb->h / rows);
            if (x1 <= x0) x1 = x0 + 1;
            if (y1 <= y0) y1 = y0 + 1;

            unsigned long sum = 0, cnt = 0;
            for (int y = y0; y < y1 && y < fb->h; ++y)
                for (int x = x0; x < x1 && x < fb->w; ++x) {
                    uint32_t c = fb->color[y * fb->w + x];
                    unsigned r = c & 0xFF, g = (c >> 8) & 0xFF, b = (c >> 16) & 0xFF;
                    sum += (r * 30 + g * 59 + b * 11) / 100;
                    ++cnt;
                }
            unsigned luma = cnt ? (unsigned)(sum / cnt) : 0;
            int idx = (int)((luma * levels) / 255);
            if (idx > levels) idx = levels;
            putchar(ramp[idx]);
        }
        putchar('\n');
    }
}

/* Box-downsample an s*s block average from a render-res RGBA8 buffer (src,
 * sw*sh, little-endian 0xAABBGGRR) into an output-res buffer (dst, dw*dh).
 * dw*s must equal the covered width; edge blocks are clamped to src bounds. */
void sgl_downsample_rgba_box(const uint32_t *src, int sw, int sh,
                                uint32_t *dst, int dw, int dh, int s)
{
#if SG_FB_RVV
    /* Four 8-bit samples fit in each 16-bit half of these packed sums.
     * Average R/B and G/A together, preserving scalar round-to-nearest. */
    if (s == 2 && sw == dw * 2 && sh == dh * 2) {
        const uint32_t mask = 0x00ff00ffu;
        for (int y = 0; y < dh; ++y) {
            const uint32_t *top = src + (size_t)(y * 2) * sw;
            const uint32_t *bottom = top + sw;
            for (int x = 0; x < dw;) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(dw - x));
                vuint32m4x2_t t = __riscv_vlseg2e32_v_u32m4x2(top + x * 2, vl);
                vuint32m4x2_t b = __riscv_vlseg2e32_v_u32m4x2(bottom + x * 2, vl);
                vuint32m4_t p0 = __riscv_vget_v_u32m4x2_u32m4(t, 0);
                vuint32m4_t p1 = __riscv_vget_v_u32m4x2_u32m4(t, 1);
                vuint32m4_t p2 = __riscv_vget_v_u32m4x2_u32m4(b, 0);
                vuint32m4_t p3 = __riscv_vget_v_u32m4x2_u32m4(b, 1);
                vuint32m4_t result = __riscv_vmv_v_x_u32m4(0, vl);
                for (int shift = 0; shift <= 8; shift += 8) {
#define CH(P) __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4((P), shift, vl), mask, vl)
                    vuint32m4_t sum = __riscv_vadd_vv_u32m4(
                        __riscv_vadd_vv_u32m4(CH(p0), CH(p1), vl),
                        __riscv_vadd_vv_u32m4(CH(p2), CH(p3), vl), vl);
#undef CH
                    sum = __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(
                        __riscv_vadd_vx_u32m4(sum, 0x00020002u, vl), 2, vl), mask, vl);
                    result = __riscv_vor_vv_u32m4(result,
                        __riscv_vsll_vx_u32m4(sum, shift, vl), vl);
                }
                __riscv_vse32_v_u32m4(dst + (size_t)y * dw + x, result, vl);
                x += (int)vl;
            }
        }
        return;
    }
#endif
    const uint32_t inv = (uint32_t)(s * s);
    int oy;
    for (oy = 0; oy < dh; ++oy) {
        int by0 = oy * s;
        int ox;
        for (ox = 0; ox < dw; ++ox) {
            int bx0 = ox * s;
            uint32_t r = 0, g = 0, b = 0, a = 0;
            int jy;
            for (jy = 0; jy < s; ++jy) {
                int sy = by0 + jy;
                const uint32_t *row;
                int jx;
                if (sy >= sh) sy = sh - 1;
                row = src + (size_t)sy * sw;
                for (jx = 0; jx < s; ++jx) {
                    int sx = bx0 + jx;
                    uint32_t px;
                    if (sx >= sw) sx = sw - 1;
                    px = row[sx];
                    r += (px      ) & 0xffu;
                    g += (px >>  8) & 0xffu;
                    b += (px >> 16) & 0xffu;
                    a += (px >> 24) & 0xffu;
                }
            }
            r = (r + inv / 2) / inv;
            g = (g + inv / 2) / inv;
            b = (b + inv / 2) / inv;
            a = (a + inv / 2) / inv;
            dst[(size_t)oy * dw + ox] =
                r | (g << 8) | (b << 16) | (a << 24);
        }
    }
}


/* ---- FBO & renderbuffer objects (consolidated from sg_framebuffer.c) ---- */
#define MAX_FRAMEBUFFERS 64
#define MAX_RENDERBUFFERS 64

enum { RB_RESERVED = 1, RB_CREATED, RB_RETIRED };
enum { FB_RESERVED = 1, FB_CREATED };

typedef struct {
    int used;
    unsigned attachment_refs;
    GLenum internalformat;
    GLsizei w, h;
    uint32_t *color;
    float *depth;
    uint8_t *stencil;
    void *color_alloc, *depth_alloc, *stencil_alloc;
} rb_obj;

typedef struct {
    int used;
    GLuint color_tex, depth_tex, color_rb, depth_rb, stencil_rb;
    GLenum color_target, depth_target, status;
    sgl_framebuffer view;
} fb_obj;

static fb_obj g_framebuffers[MAX_FRAMEBUFFERS];
static rb_obj g_renderbuffers[MAX_RENDERBUFFERS];

static void free_renderbuffer_storage(rb_obj *rb)
{
    free(rb->color_alloc);
    free(rb->depth_alloc);
    free(rb->stencil_alloc);
}

static rb_obj *rb_by_id(GLuint id)
{
    if (!id || id >= MAX_RENDERBUFFERS) return NULL;
    rb_obj *rb = &g_renderbuffers[id];
    return rb->used == RB_CREATED || rb->used == RB_RETIRED ? rb : NULL;
}

static void release_retired_renderbuffer(rb_obj *rb)
{
    if (rb->used == RB_RETIRED && !rb->attachment_refs) {
        free_renderbuffer_storage(rb);
        *rb = (rb_obj){0};
    }
}

/* The fixed slot stays reserved while an unbound FBO owns its storage. */
static void set_renderbuffer_attachment(GLuint *attachment, GLuint id)
{
    if (*attachment == id) return;
    if (id) ++g_renderbuffers[id].attachment_refs;
    if (*attachment) {
        rb_obj *previous = &g_renderbuffers[*attachment];
        --previous->attachment_refs;
        release_retired_renderbuffer(previous);
    }
    *attachment = id;
}

static void set_texture_attachment(GLuint *attachment, GLenum *target, GLuint id, GLenum textarget)
{
    if (*attachment != id) {
        sg_texture_fbo_attach(id);
        sg_texture_fbo_detach(*attachment);
        *attachment = id;
    }
    *target = id ? textarget : 0;
}

static fb_obj *fb_by_id(GLuint id)
{
    return id && id < MAX_FRAMEBUFFERS && g_framebuffers[id].used == FB_CREATED
        ? &g_framebuffers[id] : NULL;
}

/* Call only after draining FrameBin. Recorded commands hold &fb->view. */
static GLenum build_fbo_view(const fb_obj *fb, sgl_framebuffer *view)
{
    const sgl_tex *tex = tex_for_target(fb->color_tex, fb->color_target);
    const sgl_tex *depth_tex = tex_for_target(fb->depth_tex, fb->depth_target);
    const rb_obj *color = rb_by_id(fb->color_rb);
    const rb_obj *depth = rb_by_id(fb->depth_rb);
    const rb_obj *stencil = rb_by_id(fb->stencil_rb);

    if (fb->color_tex) {
        GLenum format = g_textures[fb->color_tex].image_format[cube_face_index(fb->color_target) + 1][0];
        if (!tex || !tex->texels || !tex->w || !tex->h || (format != GL_RGB && format != GL_RGBA))
            return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    }
    if (fb->depth_tex && (!depth_tex || !depth_tex->texels || !depth_tex->w || !depth_tex->h ||
                          depth_tex->is_depth != SGL_TEX_DEPTH_FLOAT))
        return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    if ((fb->color_rb && (!color || !color->color || !color->w || !color->h)) ||
        (fb->depth_rb && (!depth || !depth->depth || !depth->w || !depth->h)) ||
        (fb->stencil_rb && (!stencil || !stencil->stencil || !stencil->w || !stencil->h)))
        return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    if (!tex && !color && !depth_tex && !depth && !stencil)
        return GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;

    int w = tex ? tex->w : color ? color->w : depth_tex ? depth_tex->w : depth ? depth->w : stencil->w;
    int h = tex ? tex->h : color ? color->h : depth_tex ? depth_tex->h : depth ? depth->h : stencil->h;
    if ((depth_tex && (depth_tex->w != w || depth_tex->h != h)) ||
        (depth && (depth->w != w || depth->h != h)) ||
        (stencil && (stencil->w != w || stencil->h != h)))
        return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS;
    view->w = w;
    view->h = h;
    view->color = tex ? tex->texels : color ? color->color : NULL;
    view->depth = depth_tex ? sgl_texture_depth(depth_tex) : depth ? depth->depth : NULL;
    view->stencil = stencil ? stencil->stencil : NULL;
    return GL_FRAMEBUFFER_COMPLETE;
}

static void refresh_fbo_view(fb_obj *fb)
{
    /* The view's address stays stable when its backing depth image changes. */
    sgl_hiz_refresh_rect(NULL, 0, 0, 0, 0);
    memset(&fb->view, 0, sizeof(fb->view));
    fb->status = build_fbo_view(fb, &fb->view);
    C.drawstate_dirty = 1;
}

GLenum sg_framebuffer_status(void)
{
    return C.framebuffer ? g_framebuffers[C.framebuffer].status : GL_FRAMEBUFFER_COMPLETE;
}

void sg_framebuffer_texture_changed(GLuint texture, int deleted)
{
    fb_obj *fb = fb_by_id(C.framebuffer);
    if (!fb || (fb->color_tex != texture && fb->depth_tex != texture)) return;
    if (deleted) {
        if (fb->color_tex == texture) set_texture_attachment(&fb->color_tex, &fb->color_target, 0, 0);
        if (fb->depth_tex == texture) set_texture_attachment(&fb->depth_tex, &fb->depth_target, 0, 0);
    }
    refresh_fbo_view(fb);
}

void glGenFramebuffers(GLsizei n, GLuint *framebuffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    if (!framebuffers) return;
    for (GLsizei k = 0; k < n; ++k) {
        framebuffers[k] = 0;
        for (GLuint i = 1; i < MAX_FRAMEBUFFERS; ++i)
            if (!g_framebuffers[i].used) {
                memset(&g_framebuffers[i], 0, sizeof(g_framebuffers[i]));
                g_framebuffers[i].used = FB_RESERVED;
                framebuffers[k] = i;
                break;
            }
        if (!framebuffers[k]) set_err(GL_OUT_OF_MEMORY);
    }
}

void glDeleteFramebuffers(GLsizei n, const GLuint *framebuffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    if (!framebuffers) return;
    sg_framebin_flush();   /* pending deferred draws may target these */
    for (GLsizei k = 0; k < n; ++k) {
        GLuint id = framebuffers[k];
        if (id && id < MAX_FRAMEBUFFERS && g_framebuffers[id].used) {
            if (C.framebuffer == id) { C.framebuffer = 0; C.fb = C.default_fb; }
            fb_obj *fb = &g_framebuffers[id];
            set_texture_attachment(&fb->color_tex, &fb->color_target, 0, 0);
            set_texture_attachment(&fb->depth_tex, &fb->depth_target, 0, 0);
            set_renderbuffer_attachment(&fb->color_rb, 0);
            set_renderbuffer_attachment(&fb->depth_rb, 0);
            set_renderbuffer_attachment(&fb->stencil_rb, 0);
            *fb = (fb_obj){0};
        }
    }
}

GLboolean glIsFramebuffer(GLuint framebuffer)
{
    return fb_by_id(framebuffer) ? GL_TRUE : GL_FALSE;
}

void glBindFramebuffer(GLenum target, GLuint framebuffer)
{
    if (target != GL_FRAMEBUFFER) { set_err(GL_INVALID_ENUM); return; }
    if (framebuffer && (framebuffer >= MAX_FRAMEBUFFERS || !g_framebuffers[framebuffer].used)) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    sg_framebin_flush();
    C.framebuffer = framebuffer;
    if (!framebuffer) {
        C.fb = C.default_fb;
    } else {
        fb_obj *fb = &g_framebuffers[framebuffer];
        fb->used = FB_CREATED;
        refresh_fbo_view(fb);
        C.fb = &fb->view;
    }
}

GLenum glCheckFramebufferStatus(GLenum target)
{
    if (target != GL_FRAMEBUFFER) { set_err(GL_INVALID_ENUM); return 0; }
    return sg_framebuffer_status();
}

void glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget,
                            GLuint texture, GLint level)
{
    if (target != GL_FRAMEBUFFER || (attachment != GL_COLOR_ATTACHMENT0 && attachment != GL_DEPTH_ATTACHMENT)) {
        set_err(GL_INVALID_ENUM);
        return;
    }
    fb_obj *fb = fb_by_id(C.framebuffer);
    if (!fb) { set_err(GL_INVALID_OPERATION); return; }
    if (texture) {
        if (level != 0) { set_err(GL_INVALID_VALUE); return; }
        if (textarget != GL_TEXTURE_2D && cube_face_index(textarget) < 0) {
            set_err(GL_INVALID_ENUM);
            return;
        }
        GLenum expected_target = textarget == GL_TEXTURE_2D ? GL_TEXTURE_2D : GL_TEXTURE_CUBE_MAP;
        if (!glIsTexture(texture) || !tex_for_target(texture, textarget) ||
            g_textures[texture].target != expected_target) {
            set_err(GL_INVALID_OPERATION);
            return;
        }
    }
    sg_framebin_flush();
    if (attachment == GL_COLOR_ATTACHMENT0) {
        set_texture_attachment(&fb->color_tex, &fb->color_target, texture, textarget);
        set_renderbuffer_attachment(&fb->color_rb, 0);
    } else {
        set_texture_attachment(&fb->depth_tex, &fb->depth_target, texture, textarget);
        set_renderbuffer_attachment(&fb->depth_rb, 0);
    }
    refresh_fbo_view(fb);
}

void glFramebufferRenderbuffer(GLenum target, GLenum attachment,
                               GLenum renderbuffertarget, GLuint renderbuffer)
{
    if (target != GL_FRAMEBUFFER || (renderbuffer && renderbuffertarget != GL_RENDERBUFFER) ||
        (attachment != GL_COLOR_ATTACHMENT0 && attachment != GL_DEPTH_ATTACHMENT &&
         attachment != GL_STENCIL_ATTACHMENT)) {
        set_err(GL_INVALID_ENUM);
        return;
    }
    fb_obj *fb = fb_by_id(C.framebuffer);
    if (!fb || (renderbuffer && !glIsRenderbuffer(renderbuffer))) {
        set_err(GL_INVALID_OPERATION);
        return;
    }
    sg_framebin_flush();
    if (attachment == GL_COLOR_ATTACHMENT0) {
        set_renderbuffer_attachment(&fb->color_rb, renderbuffer);
        set_texture_attachment(&fb->color_tex, &fb->color_target, 0, 0);
    } else if (attachment == GL_DEPTH_ATTACHMENT) {
        set_renderbuffer_attachment(&fb->depth_rb, renderbuffer);
        set_texture_attachment(&fb->depth_tex, &fb->depth_target, 0, 0);
    } else {
        set_renderbuffer_attachment(&fb->stencil_rb, renderbuffer);
    }
    refresh_fbo_view(fb);
}

void glGetFramebufferAttachmentParameteriv(GLenum target, GLenum attachment,
                                           GLenum pname, GLint *params)
{
    if (!params) return;
    if (target != GL_FRAMEBUFFER) { set_err(GL_INVALID_ENUM); return; }
    const fb_obj *fb = fb_by_id(C.framebuffer);
    if (!fb) { set_err(GL_INVALID_OPERATION); return; }

    GLuint name;
    GLenum type = GL_RENDERBUFFER;
    GLenum textarget = 0;
    switch (attachment) {
    case GL_COLOR_ATTACHMENT0:
        name = fb->color_tex ? fb->color_tex : fb->color_rb;
        if (fb->color_tex) textarget = fb->color_target;
        break;
    case GL_DEPTH_ATTACHMENT:
        name = fb->depth_tex ? fb->depth_tex : fb->depth_rb;
        if (fb->depth_tex) textarget = fb->depth_target;
        break;
    case GL_STENCIL_ATTACHMENT: name = fb->stencil_rb; break;
    default: set_err(GL_INVALID_ENUM); return;
    }
    if (textarget) type = GL_TEXTURE;

    if (pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE)
        *params = name ? (GLint)type : GL_NONE;
    else if (pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME && name)
        *params = (GLint)name;
    else if (type == GL_TEXTURE && pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL)
        *params = 0;
    else if (type == GL_TEXTURE && pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE)
        *params = cube_face_index(textarget) < 0 ? 0 : (GLint)textarget;
    else
        set_err(GL_INVALID_ENUM);
}

void glGenRenderbuffers(GLsizei n, GLuint *renderbuffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    if (!renderbuffers) return;
    for (GLsizei k = 0; k < n; ++k) {
        renderbuffers[k] = 0;
        for (GLuint i = 1; i < MAX_RENDERBUFFERS; ++i)
            if (!g_renderbuffers[i].used) {
                memset(&g_renderbuffers[i], 0, sizeof(g_renderbuffers[i]));
                g_renderbuffers[i].used = RB_RESERVED;
                renderbuffers[k] = i;
                break;
            }
        if (!renderbuffers[k]) set_err(GL_OUT_OF_MEMORY);
    }
}

void glDeleteRenderbuffers(GLsizei n, const GLuint *renderbuffers)
{
    if (n < 0) { set_err(GL_INVALID_VALUE); return; }
    if (!renderbuffers) return;
    fb_obj *fb = fb_by_id(C.framebuffer);
    int refresh = 0;
    for (GLsizei k = 0; k < n; ++k) {
        GLuint id = renderbuffers[k];
        if (!id || id >= MAX_RENDERBUFFERS) continue;
        rb_obj *rb = &g_renderbuffers[id];
        if (rb->used != RB_CREATED && rb->used != RB_RESERVED) continue;
        if (C.renderbuffer == id) C.renderbuffer = 0;
        rb->used = RB_RETIRED;
        if (fb && (fb->color_rb == id || fb->depth_rb == id || fb->stencil_rb == id)) {
            if (!refresh) sg_framebin_flush();
            refresh = 1;
            if (fb->color_rb == id) set_renderbuffer_attachment(&fb->color_rb, 0);
            if (fb->depth_rb == id) set_renderbuffer_attachment(&fb->depth_rb, 0);
            if (fb->stencil_rb == id) set_renderbuffer_attachment(&fb->stencil_rb, 0);
        }
        release_retired_renderbuffer(rb);
    }
    if (refresh) refresh_fbo_view(fb);
}

GLboolean glIsRenderbuffer(GLuint renderbuffer)
{
    return renderbuffer && renderbuffer < MAX_RENDERBUFFERS &&
           g_renderbuffers[renderbuffer].used == RB_CREATED ? GL_TRUE : GL_FALSE;
}

void glBindRenderbuffer(GLenum target, GLuint renderbuffer)
{
    if (target != GL_RENDERBUFFER) { set_err(GL_INVALID_ENUM); return; }
    if (renderbuffer) {
        if (renderbuffer >= MAX_RENDERBUFFERS ||
            (g_renderbuffers[renderbuffer].used != RB_CREATED &&
             g_renderbuffers[renderbuffer].used != RB_RESERVED)) {
            set_err(GL_INVALID_OPERATION);
            return;
        }
        if (g_renderbuffers[renderbuffer].used == RB_RESERVED) {
            g_renderbuffers[renderbuffer].used = RB_CREATED;
            g_renderbuffers[renderbuffer].internalformat = GL_RGBA4;
        }
    }
    C.renderbuffer = renderbuffer;
}

void glRenderbufferStorage(GLenum target, GLenum internalformat, GLsizei width, GLsizei height)
{
    if (target != GL_RENDERBUFFER) { set_err(GL_INVALID_ENUM); return; }
    GLuint id = C.renderbuffer;
    rb_obj *rb = rb_by_id(id);
    if (!rb) { set_err(GL_INVALID_OPERATION); return; }
    if (width < 0 || height < 0 || width > SGL_MAX_RENDERBUFFER_SIZE ||
        height > SGL_MAX_RENDERBUFFER_SIZE) {
        set_err(GL_INVALID_VALUE);
        return;
    }

    unsigned storage;
    switch (internalformat) {
    case GL_RGB565: case GL_RGBA4: case GL_RGB5_A1:
    case GL_RGB8: case GL_RGBA8:
        storage = SGL_FB_COLOR;
        break;
    case GL_DEPTH_COMPONENT16: case GL_DEPTH_COMPONENT24:
        storage = SGL_FB_DEPTH;
        break;
    case GL_STENCIL_INDEX8:
        storage = SGL_FB_STENCIL;
        break;
    case GL_DEPTH24_STENCIL8:
        storage = SGL_FB_DEPTH | SGL_FB_STENCIL;
        break;
    default: set_err(GL_INVALID_ENUM); return;
    }

    rb_obj next = { .used = rb->used, .attachment_refs = rb->attachment_refs,
                    .internalformat = internalformat, .w = width, .h = height };
    size_t n = (size_t)width * (size_t)height;
    if (n) {
        if (storage & SGL_FB_COLOR)
            next.color = sgl_alloc_aligned_bytes(n * sizeof(*next.color), 128u, &next.color_alloc);
        if (storage & SGL_FB_DEPTH)
            next.depth = sgl_alloc_aligned_bytes(n * sizeof(*next.depth), 128u, &next.depth_alloc);
        if (storage & SGL_FB_STENCIL)
            next.stencil = sgl_alloc_aligned_bytes(n, 128u, &next.stencil_alloc);
        if (((storage & SGL_FB_COLOR) && !next.color) ||
            ((storage & SGL_FB_DEPTH) && !next.depth) ||
            ((storage & SGL_FB_STENCIL) && !next.stencil)) {
            free_renderbuffer_storage(&next);
            set_err(GL_OUT_OF_MEMORY);
            return;
        }
        if (next.color) memset(next.color, 0, n * sizeof(*next.color));
        if (next.depth) for (size_t i = 0; i < n; ++i) next.depth[i] = 1.f;
        if (next.stencil) memset(next.stencil, 0, n);
    }

    fb_obj *fb = fb_by_id(C.framebuffer);
    int refresh = fb && (fb->color_rb == id || fb->depth_rb == id || fb->stencil_rb == id);
    if (refresh) sg_framebin_flush();
    free_renderbuffer_storage(rb);
    *rb = next;
    if (refresh) refresh_fbo_view(fb);
}

void glGetRenderbufferParameteriv(GLenum target, GLenum pname, GLint *params)
{
    if (!params) return;
    if (target != GL_RENDERBUFFER) { set_err(GL_INVALID_ENUM); return; }
    rb_obj *rb = rb_by_id(C.renderbuffer);
    if (!rb) { set_err(GL_INVALID_OPERATION); return; }
    if (pname == GL_RENDERBUFFER_WIDTH) *params = rb->w;
    else if (pname == GL_RENDERBUFFER_HEIGHT) *params = rb->h;
    else if (pname == GL_RENDERBUFFER_INTERNAL_FORMAT) *params = (GLint)rb->internalformat;
    else if (pname == GL_RENDERBUFFER_RED_SIZE) *params = rb->color ? 8 : 0;
    else if (pname == GL_RENDERBUFFER_GREEN_SIZE) *params = rb->color ? 8 : 0;
    else if (pname == GL_RENDERBUFFER_BLUE_SIZE) *params = rb->color ? 8 : 0;
    else if (pname == GL_RENDERBUFFER_ALPHA_SIZE) *params = rb->color ? 8 : 0;
    else if (pname == GL_RENDERBUFFER_DEPTH_SIZE) *params = rb->depth ? 24 : 0;
    else if (pname == GL_RENDERBUFFER_STENCIL_SIZE) *params = rb->stencil ? 8 : 0;
    else set_err(GL_INVALID_ENUM);
}

#endif /* !SG_FRAME_ARENA_ONLY */
