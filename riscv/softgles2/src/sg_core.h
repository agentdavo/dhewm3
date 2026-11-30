/* Core internal data contracts for softgles2 execution units.
 *
 * These are internal details shared by raster/state/vertex/fragment pipelines and
 * are intentionally kept in one small header so worker handoff contracts stay
 * explicit.
 */
#ifndef SOFTGLES2_SG_CORE_H
#define SOFTGLES2_SG_CORE_H

#include "sgl.h"
#include "sgl_gl.h"
#include <stddef.h>
#include <stdint.h>

/* ---- Alignment macros (consolidated from sg_align.h) ---- */
/* Shared internal alignment macros. */

#define SG_RVV_ALIGN 64

#if defined(__cplusplus)
#  define SG_STATIC_ASSERT(cond) static_assert(cond, #cond)
#else
#  include <stdalign.h>
#  define SG_STATIC_ASSERT(cond) _Static_assert(cond, #cond)
#endif

/* 4096x4096 (Doom 3's largest) needs 13 levels; 16 covers up to 32768. */
#define SGL_MAX_MIP 16

enum { SGL_WRAP_INHERIT, SGL_WRAP_CLAMP, SGL_WRAP_REPEAT, SGL_WRAP_MIRROR };
enum { SGL_TEX_DEPTH_BITS = 1, SGL_TEX_DEPTH_FLOAT };
SG_STATIC_ASSERT(sizeof(float) == sizeof(uint32_t));

/* Values 0 and 1 are the low-level sampler's legacy shared wrap flag.
 * An explicit pair carries independent GLES wrap modes through mip views. */
#define SGL_WRAP_EXPLICIT 16
static inline int sgl_wrap_axis(int wrap, int shift)
{
    return wrap & SGL_WRAP_EXPLICIT
        ? SGL_WRAP_CLAMP + ((wrap >> shift) & 3)
        : wrap ? SGL_WRAP_REPEAT : SGL_WRAP_CLAMP;
}

struct sgl_mip_level { int w, h; uint32_t *texels; };

/* Texture object as seen by the rasteriser.
 *
 * w/h/texels ALWAYS describe level 0 and mip[0] aliases them, so every existing
 * user of those three fields keeps working untouched. Levels 1..nmip-1 are the
 * reduced images, used only by the LOD path in sg_math.h. */
typedef struct sgl_tex {
    int       w, h;
    uint32_t *texels;       /* RGBA8 words or opaque storage for native depth floats. */
    int       min_filter;   /* 0 = nearest, 1 = linear */
    int       wrap;         /* legacy shared flag or explicit GLES axis pair */
    int       is_cube;      /* 1 = textureCube samples the cube_faces array   */
    int       is_depth;     /* 0 = color, BITS = legacy depth words, FLOAT = native top-down depth. */
    const struct sgl_tex *cube_faces[6];
    /* Mip pyramid. Before this existed the sampler read full-resolution texels
     * for every fragment however minified the surface was, so each bilinear
     * gather straddled distant texels and missed cache -- and glTexImage2D
     * silently DISCARDED every level > 0 the application uploaded.
     *
     * Held BEHIND A POINTER, not inline. An inline [16] array added 256 bytes to
     * sgl_tex, and the sampler builds a by-value level view per texture fetch --
     * measured at +15.5% guest instructions, i.e. the pyramid cost more than the
     * cache locality it bought. Keep this struct small. */
    struct sgl_mip_level *mips;   /* NULL, or nmip entries; [0] aliases w/h/texels */
    int       nmip;         /* valid levels, >= 1 once level 0 exists */
    int       mip_filter;   /* 0 = level 0 only, 1 = nearest level, 2 = linear between levels */
    /* GL_TEXTURE_MAX_ANISOTROPY_EXT. 1 = isotropic (the common case, byte-identical
     * to the pre-aniso sampler). Doom 3 requests up to 8 (Ultra). glGenTextures
     * memsets sgl_tex to 0, so the sampler treats any value < 1 as 1 -- a
     * zero-initialised texture behaves exactly as before this field existed. */
    float     max_aniso;
    int       opaque_alpha; /* RGB storage: alpha is 1; occupies former tail padding on RV64. */
    uint8_t   wrap_s, wrap_t;
    uint8_t   mag_filter;   /* 0 = inherit min, 1 = nearest, 2 = linear */
    uint8_t   microtile;    /* 1 = level 0 is 4x4 micro-tiled RGBA8, 0 = linear */
    uint16_t  mip_microtile_mask; /* bit l set = mip level l is 4x4 micro-tiled */
    uint8_t   is_norm_cube; /* 1 = unit-vector normalization cubemap (tail padding) */
    uint8_t   left_edge_zero_rgb; /* bit0: col x==0 RGB==0; bit1: RGBA==0 (tail padding) */
} sgl_tex;

/* 4x4 micro-tile layout eligibility and scalar texel index (16 texels = 64B cache line). */
static inline int sgl_tex_microtile_eligible(int w, int h, int is_depth)
{
    return !is_depth && w >= 4 && h >= 4 &&
           (w & (w - 1)) == 0 && (h & (h - 1)) == 0;
}

static inline size_t sgl_tex_microtile_index(int w, int x, int y)
{
    return (size_t)((((y >> 2) * (w >> 2) + (x >> 2)) << 4) |
                    ((y & 3) << 2) | (x & 3));
}

/* Detect unit-vector normalization cubemaps (e.g. Doom 3 _normalCubeMap) at
 * upload time: all 6 faces present, identical POT w==h in [8,128], RGBA8 color,
 * and every texel RGB within +-3/255 of normalize(face_dir)*0.5 + 0.5. */
static inline uint8_t sgl_tex_detect_norm_cube(const sgl_tex *cube)
{
    if (!cube || !cube->is_cube) return 0;
    const sgl_tex *f0 = cube->cube_faces[0];
    if (!f0 || !f0->texels || f0->is_depth) return 0;
    int w = f0->w;
    if (w < 8 || w > 128 || f0->h != w || (w & (w - 1)) != 0) return 0;
    for (int f = 1; f < 6; ++f) {
        const sgl_tex *cf = cube->cube_faces[f];
        if (!cf || !cf->texels || cf->is_depth || cf->w != w || cf->h != w) return 0;
    }
    float inv_w = 1.f / (float)w;
    for (int f = 0; f < 6; ++f) {
        const sgl_tex *cf = cube->cube_faces[f];
        for (int y = 0; y < w; ++y) {
            float tc = (((float)y + 0.5f) * inv_w) * 2.f - 1.f;
            for (int x = 0; x < w; ++x) {
                float sc = (((float)x + 0.5f) * inv_w) * 2.f - 1.f;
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
                int er = (int)(vx * inv * 127.5f + 128.f);
                int eg = (int)(vy * inv * 127.5f + 128.f);
                int eb = (int)(vz * inv * 127.5f + 128.f);
                size_t idx = cf->microtile ? sgl_tex_microtile_index(w, x, y)
                                           : (size_t)y * (size_t)w + (size_t)x;
                uint32_t px = cf->texels[idx];
                int dr = (int)(px & 0xFFu) - er;
                int dg = (int)((px >> 8) & 0xFFu) - eg;
                int db = (int)((px >> 16) & 0xFFu) - eb;
                if (dr < -3 || dr > 3 || dg < -3 || dg > 3 || db < -3 || db > 3)
                    return 0;
            }
        }
    }
    return 1;
}

/* Detect whether column x==0 of level 0 is zero for all rows under CLAMP_TO_EDGE
 * with no upper mip levels (bit 0 = RGB==0, bit 1 = RGBA==0). Used to skip
 * dependent specular LUT + specmap fetches when N.H <= 0 (Doom 3 _specularTable). */
static inline uint8_t sgl_tex_detect_left_edge_zero(const sgl_tex *tx)
{
    if (!tx || !tx->texels || tx->is_depth || tx->is_cube || tx->w < 1 || tx->h < 1 || tx->nmip > 1)
        return 0;
    if (sgl_wrap_axis(tx->wrap, 0) != SGL_WRAP_CLAMP)
        return 0;
    uint32_t or_all = 0;
    for (int y = 0; y < tx->h; ++y) {
        size_t idx = tx->microtile ? sgl_tex_microtile_index(tx->w, 0, y)
                                   : (size_t)y * (size_t)tx->w;
        or_all |= tx->texels[idx];
        if ((or_all & 0x00FFFFFFu) != 0) return 0;
    }
    return (or_all == 0) ? 3u : 1u;
}

/* Native depth images share this float storage with the framebuffer. The
 * texels member is only an ownership reference for these images. */
static inline float *sgl_texture_depth(const sgl_tex *t)
{
    return (float *)(void *)t->texels;
}

static inline int sgl_sampler_mixed_filter(const sgl_tex *s)
{
    return s->mag_filter && (int)(s->mag_filter - 1) != s->min_filter;
}

/* Analytic screen-space UV derivatives for one lane-batch, in NORMALISED
 * texcoord units (the sampler scales by tex->w/h to texels). Passed by pointer:
 * NULL means "no derivative info" and the RVV sampler falls back to its prior
 * per-batch two-lane estimate, so callers that cannot supply derivatives keep
 * their exact previous behaviour. */
typedef struct sgl_uv_deriv {
    float dudx, dvdx, dudy, dvdy;
} sgl_uv_deriv;

/* Analytic screen-space derivative of ONE perspective-correct varying at a pixel.
 *
 * The rasteriser interpolates a varying as  val = (Σ w_i p_i) / (Σ w_i iw_i),
 * where w_i = e_i*invArea are the barycentric weights, iw_i = vertex 1/w, and
 * p_i = vertex_value * iw_i (the premultiplied plane coeff vpa/vpb/vpc). The
 * edge functions e_i are linear in screen (x,y) with de_i/dx = Ax[i],
 * de_i/dy = Ay[i]. Differentiating the quotient analytically (no cross-lane
 * sampling) gives both partials from the plane data alone:
 *
 *   d(val)/dx = ( dnum/dx - val * ddenom/dx ) / denom
 *   dnum/dx  = invArea * Σ Ax_i p_i ,  ddenom/dx = invArea * Σ Ax_i iw_i   (y analog)
 *
 * `e[3]` are the edge values at the pixel whose derivative is wanted (any
 * interior pixel of the batch). This is exact for the perspective-correct
 * interpolation, matching the rasteriser's own u,v at that pixel. */
static inline void sgl_vary_screen_deriv(const float e[3], const float Ax[3],
        const float Ay[3], float invArea, const float iw[3], const float p[3],
        float *ddx, float *ddy)
{
    float w0 = e[0] * invArea, w1 = e[1] * invArea, w2 = e[2] * invArea;
    float denom = w0 * iw[0] + w1 * iw[1] + w2 * iw[2];
    float s = (denom != 0.f) ? 1.f / denom : 0.f;
    float val = (w0 * p[0] + w1 * p[1] + w2 * p[2]) * s;
    float ddenomdx = invArea * (Ax[0] * iw[0] + Ax[1] * iw[1] + Ax[2] * iw[2]);
    float ddenomdy = invArea * (Ay[0] * iw[0] + Ay[1] * iw[1] + Ay[2] * iw[2]);
    float dnumdx   = invArea * (Ax[0] * p[0]  + Ax[1] * p[1]  + Ax[2] * p[2]);
    float dnumdy   = invArea * (Ay[0] * p[0]  + Ay[1] * p[1]  + Ay[2] * p[2]);
    *ddx = (dnumdx - val * ddenomdx) * s;
    *ddy = (dnumdy - val * ddenomdy) * s;
}

/* Screen-space vertex: post-projection position + per-vertex varyings.
 * Colour and texcoords are stored pre-multiplied by invw for perspective
 * correct interpolation (divide by interpolated invw in the fragment loop). */
typedef struct {
    float x, y, z, invw;
    float r, g, b, a;       /* colour * invw  */
    float u, v;             /* texcoord * invw */
} sgl_scrvert;

/* Blend classification. NONE = opaque overwrite (fast path). ALPHA/ADD are kept
 * as enum values for callers/tests but the rasteriser routes every enabled blend
 * through the GENERIC path (full glBlendFunc/glBlendEquation matrix). */
enum { SGL_BLEND_NONE = 0, SGL_BLEND_ALPHA = 1, SGL_BLEND_ADD = 2, SGL_BLEND_GENERIC = 3 };

/* Per-draw blend descriptor: the real GLES2 separate RGB/alpha factors +
 * equations + glBlendColor constant. Carried in the draw snapshot so MT/FrameBin
 * workers blend each recorded draw with its own state. GL enums fit in uint16. */
typedef struct {
    uint16_t src_rgb, dst_rgb;   /* glBlendFuncSeparate factors */
    uint16_t src_a,   dst_a;
    uint16_t eq_rgb,  eq_a;      /* glBlendEquationSeparate equations */
    uint16_t _pad;
    float    color[4];            /* glBlendColor */
} sgl_blend_state;

enum {
    SGL_STENCIL_KEEP      = 0x1E00,
    SGL_STENCIL_REPLACE   = 0x1E01,
    SGL_STENCIL_INCR      = 0x1E02,
    SGL_STENCIL_DECR      = 0x1E03,
    SGL_STENCIL_INVERT    = 0x150A,
    SGL_STENCIL_INCR_WRAP = 0x8507,
    SGL_STENCIL_DECR_WRAP = 0x8508
};

typedef struct {
    int func;
    uint8_t ref;
    uint8_t read_mask;
    uint8_t write_mask;
    int sfail;
    int zfail;
    int zpass;
} sgl_stencil_face;

/* Immutable hot-path draw snapshot.
 *
 * Global GL state lives in gl_ctx, but raster/MT workers consume this compact
 * snapshot. Keep it trivially copyable, hot fields grouped, and 64-byte aligned
 * so arrays of submitted draw records have predictable cache/RVV boundaries.
 */
typedef struct {
    alignas(SG_RVV_ALIGN) const sgl_tex *tex; /* NULL = untextured (colour only) */
    int depth_test;         /* 0/1 */
    int blend;              /* SGL_BLEND_* */
    int depth_func;         /* SGL_DEPTH_* comparison (default LESS) */
    int depth_write;        /* 0/1 write depth on pass (glDepthMask) */
    int color_mask;         /* bit0=R bit1=G bit2=B bit3=A (0xF = all) */
    int scissor_on;         /* 0/1 enable scissor rect test */
    int sx0, sy0, sx1, sy1; /* scissor rect in framebuffer pixels (inclusive) */
    int stencil_test;       /* 0/1 */
    sgl_stencil_face stencil_front;
    sgl_stencil_face stencil_back;
    int stencil_frontface;  /* 1 = front-facing primitive, 0 = back-facing */
    /* Parallel raster clip: restrict this triangle to framebuffer rect
     * [clip_x0, clip_x1) x [clip_y0, clip_y1). clip_x1/clip_y1 == 0 is the
     * sentinel for "no clip", so the serial path leaves these zeroed. Used by
     * dOS hart tile workers so disjoint tiles never write the same pixels. */
    int clip_x0, clip_y0, clip_x1, clip_y1;
    int has_discard;        /* FS uses discard: shade before depth-write, AND kill into coverage */
    sgl_blend_state blendf; /* real glBlendFunc/Equation/Color (used when blend != NONE) */
    float poly_off_factor;  /* glPolygonOffset factor (depth-slope scale) */
    float poly_off_units;   /* glPolygonOffset units  (resolvable-difference scale) */
    int   poly_off_on;      /* GL_POLYGON_OFFSET_FILL enabled */
    int   depth_bounds_on;  /* GL_EXT_depth_bounds_test: cull where dst depth outside [min,max] */
    float depth_bounds_min, depth_bounds_max;
    /* Live-varying mask: bit k set = the fragment shader reads varying float k,
     * so the perspective interpolation can skip the rest. 0 = unknown,
     * interpolate everything (the safe default and what the VM always gets).
     * Carried BY VALUE, not as a pointer, because this struct is snapshotted
     * into FrameBin draw records and must stay trivially copyable. */
    unsigned int vary_live_mask;
    unsigned int derivative_mask; /* zero = conservative all-varying setup */
    int skip_derivatives;          /* classified shader does not consume them */
    int skip_fragcoord;            /* no gl_FragCoord read in the shader */
    int batch_rows_safe;   /* 1: independent; 2: match mip keys; 3: preserve source sampling groups */
} sgl_drawstate;

SG_STATIC_ASSERT(alignof(sgl_drawstate) == SG_RVV_ALIGN);
SG_STATIC_ASSERT(sizeof(sgl_drawstate) % SG_RVV_ALIGN == 0);

/* Tolerance for EQUAL/NOTEQUAL depth compares. The lit-world renderer fills
 * depth in one pass then re-draws the same geometry with GL_EQUAL for each light.
 * Perspective interpolation can differ by a few ULPs between passes (and gl_FragDepth-free
 * fixed-function still re-runs the edge walk), so a strict == drops most lit
 * fragments. A small relative epsilon keeps the lighting passes landing. */
#define SGL_DEPTH_EPS 1e-5f

static inline int sgl_depth_pass(int func, float z, float zb)
{
    switch (func) {
    case SGL_DEPTH_NEVER:    return 0;
    case SGL_DEPTH_LESS:     return z <  zb;
    case SGL_DEPTH_EQUAL: {
        float d = z - zb; if (d < 0.f) d = -d;
        return d <= SGL_DEPTH_EPS;
    }
    case SGL_DEPTH_LEQUAL:   return z <= zb;
    case SGL_DEPTH_GREATER:  return z >  zb;
    case SGL_DEPTH_NOTEQUAL: {
        float d = z - zb; if (d < 0.f) d = -d;
        return d >  SGL_DEPTH_EPS;
    }
    case SGL_DEPTH_GEQUAL:   return z >= zb;
    case SGL_DEPTH_ALWAYS:   return 1;
    default:                 return z <  zb;
    }
}

static inline int sgl_stencil_pass(const sgl_stencil_face *sf, uint8_t value)
{
    /* OpenGL compares (reference & mask) FUNC (stored stencil & mask). */
    unsigned lhs = (unsigned)sf->ref & sf->read_mask;
    unsigned rhs = (unsigned)value & sf->read_mask;
    switch (sf->func) {
    case SGL_DEPTH_NEVER:    return 0;
    case SGL_DEPTH_LESS:     return lhs <  rhs;
    case SGL_DEPTH_EQUAL:    return lhs == rhs;
    case SGL_DEPTH_LEQUAL:   return lhs <= rhs;
    case SGL_DEPTH_GREATER:  return lhs >  rhs;
    case SGL_DEPTH_NOTEQUAL: return lhs != rhs;
    case SGL_DEPTH_GEQUAL:   return lhs >= rhs;
    case SGL_DEPTH_ALWAYS:   return 1;
    default:                 return 1;
    }
}

static inline uint8_t sgl_stencil_apply_op(const sgl_stencil_face *sf, int op, uint8_t cur)
{
    unsigned v = cur;
    switch (op) {
    case SGL_STENCIL_KEEP:      return cur;
    case SGL_STENCIL_REPLACE:   v = sf->ref; break;
    case SGL_STENCIL_INCR:      v = (v == 255u) ? 255u : v + 1u; break;
    case SGL_STENCIL_DECR:      v = (v == 0u) ? 0u : v - 1u; break;
    case SGL_STENCIL_INCR_WRAP: v = (v + 1u) & 255u; break;
    case SGL_STENCIL_DECR_WRAP: v = (v - 1u) & 255u; break;
    case SGL_STENCIL_INVERT:    v = (~v) & 255u; break;
    default:                    return cur;
    }
    return (uint8_t)((cur & ~sf->write_mask) | (v & sf->write_mask));
}

/* Raster entry points are declared in the sg_raster section below. */

/* SoA batch width for the RVV fragment/vertex VM. MUST equal GLSL_SIMT_MAXLANE.
 * Set for VLEN=1024 with LMUL=m2 (64× f32). At runtime vsetvl returns the actual
 * hardware lane count (e.g. 8 at VLEN=256/m2); the SoA stride remains this value
 * so code is VLEN-agnostic. Lower to 16 for VLEN <= 256 to reduce stack. */
#ifndef SGL_SIMT_LANES
#define SGL_SIMT_LANES 64
#endif
/* Max varying floats we thread through programmable fragment programs. */
#define SGL_MAX_VARY 32

typedef struct {
    float        x, y, z, invw;
    const float *vary;          /* nvary floats (raw, not premultiplied) */
} sgl_pvert;

/* Returns 0 to discard the fragment, else writes rgba and returns 1. */
typedef int (*sgl_frag_fn)(void *ctx, const float *vary_interp, float rgba[4]);

/* Batched fragment hook. varys/out are SoA with a fixed SGL_SIMT_LANES-float
 * stride per component: varys[varyfloat*SGL_SIMT_LANES + lane], out RGBA in
 * out[channel*SGL_SIMT_LANES + lane] for channel 0..3. vl = active lanes
 * (<= SGL_SIMT_LANES). The callback shades ALL vl lanes (coverage/depth masking
 * is the rasteriser's job, applied at store time). */
typedef int (*sgl_frag_simt_fn)(void *ctx, const float *varys, int vl, float *out);

/* Trailing-zero count for non-zero 32-bit bitmasks. Emits ctzw under RISC-V
 * Zbb (and native instruction on x86/ARM hosts), and uses an inline De Bruijn
 * lookup on RV64GCV without Zbb to avoid __ctzdi2 libgcc calls in hot loops. */
static inline int sgl_ctz32(unsigned x)
{
#if defined(__riscv) && !defined(__riscv_zbb)
    static const unsigned char lut[32] = {
         0,  1, 28,  2, 29, 14, 24,  3, 30, 22, 20, 15, 25, 17,  4,  8,
        31, 27, 13, 23, 21, 19, 16,  7, 26, 12, 18,  6, 11,  5, 10,  9
    };
    return (int)lut[((uint32_t)(x & (0u - x)) * 0x077CB531u) >> 27];
#else
    return __builtin_ctz(x);
#endif
}

/* ---- Vertex stage helpers (consolidated from sg_vertex.h) ---- */
struct glsl_program;

int sg_vertex_simt_chunk_lanes_for(const struct glsl_program *gp,
                                   int attr_slots, int used_vary);
int sg_vertex_simt_pressure_score(const struct glsl_program *gp,
                                  int attr_slots, int used_vary);

typedef void (*sg_vertex_fetch_fn)(void *ctx, int loc, int vi, float *out, int outn, const float *def);
typedef void (*sg_vertex_fetch_batch_fn)(void *ctx, int loc, const int *idx, int vl,
                                         float *c0, float *c1, float *c2, float *c3,
                                         const float *def);

typedef struct {
    int quarter_attr_slots;  /* > this attr-slot count -> quarter width */
    int quarter_vary_slots;  /* > this varying-float count -> quarter width */
    int quarter_lanes;       /* lanes to use for quarter width path */
    int half_attr_slots;     /* > this attr-slot count -> half width */
    int half_vary_slots;     /* > this varying-float count -> half width */
    int half_lanes;          /* lanes to use for half width path */
    int full_lanes;          /* lanes for full-width default path */
} sg_vertex_simt_lmul_policy;

sg_vertex_simt_lmul_policy sg_vertex_simt_lmul_policy_default(void);
sg_vertex_simt_lmul_policy sg_vertex_simt_lmul_policy_get(void);
void sg_vertex_simt_lmul_policy_set(const sg_vertex_simt_lmul_policy *policy);

typedef struct {
    struct glsl_program *gp;
    int vstride;            /* floats per vertex in vb (0 when nvary_out == 0) */
    int nvary_out;          /* varying floats needed downstream (0 = position-only) */
    unsigned int vary_mask; /* live varying bitmask (0 = all [0..nvary_out)) */
    int vp_x, vp_y, vp_w, vp_h;
    float depth_near, depth_far;
    sg_vertex_fetch_fn fetch;
    sg_vertex_fetch_batch_fn fetch_batch;
    void *fetch_ctx;
    int known_sequential;   /* 1 if idx[i] == i for all i in [0..count) */
} sg_vertex_batch_desc;

void sg_vertex_prog_batch_ex(int count, const int *idx,
                             sgl_pvert *pv, float *vb,
                             const sg_vertex_batch_desc *desc);

void sg_vertex_prog_cached(int count, const int *idx, struct glsl_program *gp,
                           int vstride, sgl_pvert *pv, float *vb,
                           int mvp_set, const float *mvp,
                           int vp_x, int vp_y, int vp_w, int vp_h,
                           float depth_near, float depth_far,
                           sg_vertex_fetch_fn fetch, void *fetch_ctx);

void sg_vertex_prog_cached_batch(int count, const int *idx, struct glsl_program *gp,
                                 int vstride, sgl_pvert *pv, float *vb,
                                 int mvp_set, const float *mvp,
                                 int vp_x, int vp_y, int vp_w, int vp_h,
                                 float depth_near, float depth_far,
                                 sg_vertex_fetch_fn fetch,
                                 sg_vertex_fetch_batch_fn fetch_batch,
                                 void *fetch_ctx);

int sg_vs_mt_range(int count, int worker, int nworkers, int *lo, int *hi);

/* ---- Homogeneous clip-space clipping (consolidated from sg_clip.h) ---- */
int sgl_clip_near_tri(const float in_pos[3][4], const float *const in_vary[3],
                      int nvary, float out_pos[4][4], float *out_vary);
int sgl_clip_near_tri_masked(const float in_pos[3][4], const float *const in_vary[3],
                             int nvary, unsigned int vary_mask,
                             float out_pos[4][4], float *out_vary);

#define SGL_CLIP_MAXV 8
int sgl_clip_frustum_tri(const float in_pos[3][4], const float *const in_vary[3],
                         int nvary, float out_pos[SGL_CLIP_MAXV][4], float *out_vary,
                         float guard);
int sgl_clip_frustum_tri_masked(const float in_pos[3][4], const float *const in_vary[3],
                                int nvary, unsigned int vary_mask,
                                float out_pos[SGL_CLIP_MAXV][4], float *out_vary,
                                float guard);

#define SGL_CLIP_GUARD_PX 8192.0f

#define SGL_OC_WNEG        0x01u  /* invw < 0.f (clip w < 0 strictly)           */
#define SGL_OC_NEAR        0x02u  /* invw > 0.f && behind near plane            */
#define SGL_OC_GRAZE       0x04u  /* |x|,|y| > guard px, invw == 0, or any NaN  */
#define SGL_OC_OFF_L       0x08u  /* invw > 0.f && x < 0                        */
#define SGL_OC_OFF_R       0x10u  /* invw > 0.f && x >= fb_w                    */
#define SGL_OC_OFF_T       0x20u  /* invw > 0.f && y < 0                        */
#define SGL_OC_OFF_B       0x40u  /* invw > 0.f && y >= fb_h                    */
#define SGL_OC_CLIP_MASK   (SGL_OC_WNEG | SGL_OC_NEAR | SGL_OC_GRAZE)
#define SGL_OC_REJECT_MASK (SGL_OC_WNEG | SGL_OC_NEAR | SGL_OC_OFF_L | \
                            SGL_OC_OFF_R | SGL_OC_OFF_T | SGL_OC_OFF_B)

int sgl_clip_any_need_clip(const sgl_pvert *pv, int count, float depth_near,
                           float depth_far);
int sgl_clip_prescan_pv(const sgl_pvert *pv, int count, float depth_near,
                        float depth_far, int fb_w, int fb_h, int offscreen_ok);
void sgl_clip_outcodes_pv(const sgl_pvert *pv, int count, float depth_near,
                          float depth_far, int fb_w, int fb_h, int offscreen_ok,
                          uint8_t *outcode);

static inline int sgl_clip_vert_behind_near(const float clip[4])
{
    return (clip[2] + clip[3]) < 0.f;
}


/* ---- Shared GLSL constants & forward types ---- */
#define GLSL_MAX_VARYING_FLOATS SGL_MAX_VARY
#define GLSL_MAX_ATTRIBS         16
#define GLSL_MAX_SAMPLERS        8
#define GLSL_MAX_UNIFORM_VECTORS 128          /* reported per-stage cap (vec4)   */
#define GLSL_USTORE_FLOATS       1024         /* combined VS+FS uniform store     */
typedef struct glsl_program glsl_program;
typedef struct { char name[40]; int index; } glsl_attrib_binding;
const float *glsl_ustore(const glsl_program *p);
int glsl_num_uniforms(const glsl_program *p);
int glsl_get_uniform(const glsl_program *p, int index, char *name, int namelen,
                     int *size, int *gltype);

/* ---- RVV/SIMT SoA layouts (consolidated from sg_layout.h) ---- */
/* RVV/SIMT data-layout contracts.
 *
 * The hot paths operate on lane-contiguous SoA buffers:
 *   value[component * SGL_SIMT_LANES + lane]
 *
 * Keep alignment explicit at the layout boundary instead of relying on compiler
 * defaults or ad-hoc attributes in individual kernels.
 */


typedef struct {
    alignas(SG_RVV_ALIGN) float c[4][SGL_SIMT_LANES];
} sg_vec4_soa;

/* Fragment shade buffer: 4 RGBA rows + a 5th per-lane discard/kill row (1=discard),
 * for SIMT alpha-test. Row 4 is written only by shaders with discard and read only
 * when the drawstate's has_discard is set. */
typedef struct {
    alignas(SG_RVV_ALIGN) float c[5][SGL_SIMT_LANES];
} sg_fragout_soa;

typedef struct {
    alignas(SG_RVV_ALIGN) float c[SGL_MAX_VARY][SGL_SIMT_LANES];
} sg_vary_soa;

typedef struct {
    union {
        alignas(SG_RVV_ALIGN) float c[4][SGL_SIMT_LANES];
        float mat[16]; /* Uniform matrices must fit even with eight lanes. */
    };
    int n;
    int is_mat;
    int _pad[14];
} sg_simt_reg_soa;

SG_STATIC_ASSERT(alignof(sg_vec4_soa) == SG_RVV_ALIGN);
SG_STATIC_ASSERT(alignof(sg_fragout_soa) == SG_RVV_ALIGN);
SG_STATIC_ASSERT(alignof(sg_vary_soa) == SG_RVV_ALIGN);
SG_STATIC_ASSERT(alignof(sg_simt_reg_soa) == SG_RVV_ALIGN);
SG_STATIC_ASSERT(sizeof(sg_vec4_soa) % SG_RVV_ALIGN == 0);
SG_STATIC_ASSERT(sizeof(sg_vary_soa) % SG_RVV_ALIGN == 0);
SG_STATIC_ASSERT(sizeof(sg_simt_reg_soa) % SG_RVV_ALIGN == 0);

/* ---- Hand-written RVV sampler kernels (consolidated from sg_asm.h) ---- */
/* Hand-written RVV kernels for softgles2 (src/sg_asm_*.S).
 *
 * Each routine is a bit-exact replacement for an intrinsic C path, which stays
 * in the tree as the reference: tests compare the two, and a run-time switch
 * selects between them so they can be timed in one process. All routines are
 * vector-length agnostic (one vsetvli with the caller's vl) and take SoA rows
 * `row_bytes` apart (SGL_SIMT_LANES * 4 in the renderer). */


#ifdef __cplusplus
extern "C" {
#endif

#define SGL_ASM_WRAP      1L   /* repeat (else clamp-to-edge) */
#define SGL_ASM_COHERENT  2L   /* allow the coherent-row unit-stride gather */

/* == sgl_rvv_sample2d_bilinear_m2() for an RGBA8 level (w x h, texels):
 * reads u/v rows from uv / uv+row_bytes, writes r,g,b,a rows to rgba. */
void sgl_asm_bilinear_rows_m2(const uint32_t *texels, long w, long h,
                              const float *uv, float *rgba, size_t vl,
                              long flags, long row_bytes, float inv255);

/* 1 = route eligible samples through the asm routines (default), 0 = C only. */
extern int sgl_sampler_asm_enabled;

#ifdef __cplusplus
}
#endif

/* ---- Framebuffer, frame arena & FBOs (consolidated from sg_fb.h) ---- */
/* Framebuffer allocation and verification helpers.
 *
 * Owns sgl_fb_create/destroy, checksum, and the ASCII-art console dump.
 * Declarations duplicated from sgl.h; this header is the internal module
 * contract so sg_fb.c can be compiled standalone.
 */


sgl_framebuffer *sgl_fb_create(int w, int h);
sgl_framebuffer *sgl_fb_create_ex(int w, int h, unsigned flags);
void             sgl_fb_destroy(sgl_framebuffer *fb);
void             sgl_fb_swap_storage(sgl_framebuffer *a, sgl_framebuffer *b);
void             sgl_fb_bind_external_color(sgl_framebuffer *fb, uint32_t *color);
void             sgl_present_copy(sgl_framebuffer *dst, const sgl_framebuffer *src);
int              sgl_present(sgl_framebuffer *front, sgl_framebuffer *back, int mode);
void             sgl_blit_rgba32(sgl_framebuffer *dst, const void *pixels, int pitch,
                                  int w, int h, const int *rects, int numrects);
void            *sgl_alloc_aligned_bytes(size_t n, size_t align, void **owner);
uint32_t         sgl_pixel(const sgl_framebuffer *fb, int x, int y);
uint32_t         sgl_fnv1a(const sgl_framebuffer *fb);
uint32_t         sgl_fnv1a_rgb(const sgl_framebuffer *fb);   /* RGB only (alpha byte masked) */
void             sgl_dump_ascii(const sgl_framebuffer *fb, int cols, int rows);

/* Nonoverlapping RGBA8 buffers; positive dimensions and scale. Edge samples clamp.
 * The 2x exact-size resolve uses RVV; other scales/shapes use the scalar path. */
void sgl_downsample_rgba_box(const uint32_t *src, int sw, int sh,
                             uint32_t *dst, int dw, int dh, int scale);

/* ---- sg_frame (folded) ---- */

/* Context-lifetime reserve with one producer. Initialize it before submitting
 * draws. Slices are 64-byte aligned and return NULL on overflow or exhaustion.
 * Rewind a mark only after consumers of allocations above it have finished.
 * Reset at presentation once FrameBin has drained and joined all workers. */
int    sg_frame_init(void);
void  *sg_frame_alloc(size_t n);
void  *sg_frame_alloc_array(size_t count, size_t elem);
size_t sg_frame_mark(void);
void   sg_frame_rewind(size_t mark);
void   sg_frame_reset(void);
size_t sg_frame_highwater(void);   /* highest cursor over the renderer lifetime */
size_t sg_frame_overflow(void);    /* greatest shortfall on an allocation */

/* ---- sg_framebuffer (folded) ---- */

#define SGL_MAX_RENDERBUFFER_SIZE 4096

/* Status of the current framebuffer. The view is rebuilt at mutation time. */
GLenum sg_framebuffer_status(void);

/* Notify the bound framebuffer after base texture storage changes or direct
 * updates to depth pixels. The caller drains deferred work before mutation. */
void sg_framebuffer_texture_changed(GLuint texture, int deleted);

/* ---- Texture object management (consolidated from sg_texture.h) ---- */
/* Texture object management.
 *
 * Owns the g_textures[] array, the DXT software decoder, and all texel upload
 * / readback entry points.  Exposes helpers the FBO and draw modules need.
 */


/* Doom 3 keeps roughly 2,100 image objects resident in Mars City alone.  The
 * old 256-entry table made glGenTextures silently return name 0 after 255,
 * leaving most interaction-light sampler units unbound and the world black.
 * The descriptors contain pointers, not texel storage, so 4096 is inexpensive
 * relative to the uploaded image data and still keeps constant-time lookup. */
#define MAX_TEXTURES 4096

/* Build with 1 to advertise the full NPOT texture profile. */
#ifndef SGL_TEXTURE_FULL_NPOT
#define SGL_TEXTURE_FULL_NPOT 0
#endif

typedef struct {
    sgl_tex tex;
    sgl_tex cube[6];
    uint8_t cube_mask;
    /* 0 = uncompressed, 1..4 = S3TC enum offset. Keep format metadata out of
     * the hot sampler view, which is copied for mip selection. */
    uint8_t compressed_format[7][SGL_MAX_MIP];
    uint16_t image_format[7][SGL_MAX_MIP];  /* GL internal format per image, 0 if undefined. */
    GLenum target;
    int used;
    unsigned attachment_refs;
    int delete_pending;
} tex_obj;

extern tex_obj g_textures[MAX_TEXTURES];
extern int sgl_tex_microtile;       /* 1 = 4x4 micro-tiled PO2 RGBA8 storage (default 1); 0 = linear */
extern int sgl_tex_morton_enabled;  /* runtime toggle alias (both must be non-zero to enable 4x4 tiling) */

/* Shared helpers (needed by sg_framebuffer and sg_draw). */
int  cube_face_index(GLenum target);
sgl_tex *tex_for_target(GLuint id, GLenum target);
int  tex_has_storage(const tex_obj *o);
void sg_texture_fbo_attach(GLuint id);
void sg_texture_fbo_detach(GLuint id);

/* ---- GL context state, buffers & shaders (consolidated from sg_state.h) ---- */
/* Pipeline state: GL context struct, state setters, shared debug helpers.
 *
 * Defines the single gl_ctx "C" that every softgles2 module reads/writes
 * directly.  State-setter GL entry points live here; draw/program/texture
 * modules include this header to reach the context.
 */


#if !defined(SGL_BAREMETAL)
#  include <stdio.h>
#  include <stdlib.h>
#  define GLTRACE(...) do { if (getenv("SGL_TRACE")) fprintf(stderr, __VA_ARGS__); } while (0)
#else
#  define GLTRACE(...) ((void)0)
#endif

/* Implementation limits (used by the gl_ctx struct and static arrays). */
#define MAX_TEXUNITS 8

/* Per-vertex attribute slot (bound to C.attribs[slot]). */
typedef struct {
    int      enabled, size;
    GLenum   type;
    int      normalized, stride;
    const void *ptr;
    GLuint   buffer;
    float    cur[4];
    int      has_cur;
} attrib_t;

/* The entire GL context — a single instance allocated as "C". */
typedef struct {
    sgl_framebuffer *default_fb;
    sgl_framebuffer *fb;
    GLuint  framebuffer, renderbuffer;
    GLint   vp_x, vp_y; GLsizei vp_w, vp_h;
    GLfloat line_width;
    float   depth_near, depth_far;   /* glDepthRangef; default [0,1] (window-Z = near + z01*(far-near)) */
    float   clear_r, clear_g, clear_b, clear_a, clear_depth;
    GLint   clear_stencil;
    int     depth_test, cull_face, front_ccw;
    int     stencil_test;
    int     depth_func;
    int     depth_write;
    sgl_stencil_face stencil_front, stencil_back;
    int     color_mask;
    int     scissor_on;
    GLint   scissor_x, scissor_y; GLsizei scissor_w, scissor_h;
    int     depth_bounds_on;            /* GL_EXT_depth_bounds_test */
    float   depth_bounds_min, depth_bounds_max;  /* window-Z range; cull where dst depth outside */
    float   poly_off_factor, poly_off_units; int poly_off_on;
    GLenum  cull_mode;
    int     blend_on;
    int     blend_mode;
    GLenum  blend_src_rgb, blend_dst_rgb, blend_src_alpha, blend_dst_alpha;
    GLenum  blend_eq_rgb, blend_eq_alpha;
    float   blend_color[4];
    GLuint  array_buffer, element_buffer;
    attrib_t attribs[SGL_MAX_VERTEX_ATTRIBS];
    GLuint  active_unit;
    GLuint  unit_tex[MAX_TEXUNITS];    /* GL_TEXTURE_2D binding per unit       */
    GLuint  unit_cube[MAX_TEXUNITS];   /* GL_TEXTURE_CUBE_MAP binding per unit  */
    GLint   pack_alignment, unpack_alignment;
    GLuint  cur_program;
    float   mvp[16];
    int     mvp_set;
    GLint   sampler_unit;
    GLenum  error;
    uint8_t drawstate_dirty;
} gl_ctx;

/* The single context instance (defined in sg_state.c). */
extern gl_ctx C;

/* ---- shared internal helpers ---- */
void set_err(GLenum e);

/* ---- sg_state_inputs + pack function (existing contract) ---- */
typedef struct {
    int depth_test;
    int blend_mode;
    int depth_func;
    int depth_write;
    int color_mask;
    int stencil_test;
    sgl_stencil_face stencil_front;
    sgl_stencil_face stencil_back;
    int scissor_on;
    GLint scissor_x, scissor_y;
    GLsizei scissor_w, scissor_h;
    int depth_bounds_on;
    float depth_bounds_min, depth_bounds_max;
    sgl_framebuffer *fb;
    sgl_blend_state blendf;
    float poly_off_factor, poly_off_units;
    int   poly_off_on;
} sg_state_inputs;

void sg_state_pack_drawstate(sgl_drawstate *out, const sg_state_inputs *in);
void sg_state_inputs_from_context(sg_state_inputs *out);
void sg_state_pack_from_context(sgl_drawstate *out);

/* ---- Buffer objects (consolidated from sg_buffer.h) ---- */
#define MAX_BUFFERS 256
typedef struct { uint8_t *data; size_t size; GLenum usage; int used; } buf_obj;
extern buf_obj g_buffers[MAX_BUFFERS];

/* ---- Shader / program objects (consolidated from sg_shader.h) ---- */
#define MAX_SHADERS  1024
#define MAX_PROGRAMS 1024

typedef struct {
    int used, stage, attachments, delete_pending;
    char *src, *compiled_src;
    char log[128];
} shader_obj;

typedef struct {
    int used; GLuint vs, fs; glsl_program *gp;
    int validated;
    int color_attrib_loc;
    char log[128];
    glsl_attrib_binding abind[GLSL_MAX_ATTRIBS]; int nabind;
} prog_obj;

extern prog_obj g_programs[MAX_PROGRAMS];

extern volatile unsigned long sgl_dbg_shader_link_glsl;
extern volatile unsigned long sgl_dbg_shader_link_builtin;
extern volatile unsigned long sgl_dbg_shader_link_fail;

glsl_program *cur_gp(void);

/* ---- Fragment execution stage & TLS state (consolidated from sg_frag.h) ---- */
/* Fragment execution stage helpers for programmable draws. */


#if defined(_MSC_VER)
#define SG_FRAG_TLS __declspec(thread)
#else
#define SG_FRAG_TLS __thread
#endif

/* One original shader batch, retained intact inside a larger lighting call.
 * Only the six analytic components consumed by the interaction are stored. */
typedef struct {
    uint16_t lanes, deriv_valid;
    float dx[6],dy[6]; /* varying components 8,9,20,21,24,25 */
} sgl_sample_group;
extern SG_FRAG_TLS const sgl_sample_group *sgl_simt_sample_groups;
extern SG_FRAG_TLS int sgl_simt_sample_group_count;
extern int sgl_fragment_sample_groups;
extern int sgl_fragment_fetch_groups,sgl_fragment_fetch_lanes;
extern int sgl_fragment_fetch_weights;
extern int sgl_fragment_cube_active;
extern int sgl_fragment_direct_inputs;
extern int sgl_fragment_late_vectors;
extern int sgl_fragment_sampler_reuse;
int glsl_fs_supports_sample_groups(const glsl_program *p);
int glsl_run_fragment_sample_groups(glsl_program *p,const float *varys,int vl,
    const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],const float *ustore,float *out);

typedef struct {
    glsl_program *gp;
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS];
    /* Uniform snapshot for deferred (FrameBin) shading: NULL -> read gp->ustore
     * live (immediate-mode); otherwise a per-draw snapshot so a worker hart
     * shades a recorded command with that command's uniforms. */
    const float *ustore;
    int batch_mip_count;
    const sgl_tex *batch_mip_tex[3];
    int batch_mip_vary[3];
} sg_frag_ctx;

void sg_frag_ctx_init(sg_frag_ctx *ctx, glsl_program *gp, const sgl_tex *const *samplers);
int sg_frag_cb_scalar(void *ctx, const float *vary, float rgba[4]);
int sg_frag_cb_simt(void *ctx, const float *varys, int vl, float *out);
int sg_frag_batch_rows_safe(sg_frag_ctx *ctx);
/* Exact effective isotropic sampling parameters (level and trilinear weight). */
void sg_frag_batch_mip_key(const sg_frag_ctx *ctx,const float *dx,const float *dy,
                          uint32_t key[6]);
unsigned int glsl_fs_draw_derivative_mask(const glsl_program *p,
        const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
        const float *ustore, int cmask);

/* Per-lane gl_FragCoord (pixel centre) for the active SIMT batch. Raster fills
 * these before calling the fragment hook; kernels/VM read them for heatHaze etc. */
extern SG_FRAG_TLS float sgl_simt_frag_x[SGL_SIMT_LANES];
extern SG_FRAG_TLS float sgl_simt_frag_y[SGL_SIMT_LANES];
extern SG_FRAG_TLS float sgl_scalar_frag_x, sgl_scalar_frag_y;
extern SG_FRAG_TLS float sgl_scalar_point_x, sgl_scalar_point_y;
void sgl_simt_set_fragcoord_run(int x0, int y, int vl);
/* xs[i] is offset within the current horizontal run; pixel x = x0 + xs[i]. */
void sgl_simt_set_fragcoord_packed(int x0, const uint32_t *xs, int y, int vl);
void sgl_scalar_set_fragcoord(int x, int y);

/* Per-batch analytic screen-space derivative of every interpolated varying, in
 * normalised texcoord units (d(vary)/dx, d(vary)/dy). The rasteriser fills these
 * once per lane-batch (evaluated at the batch's first pixel) right before the
 * fragment hook, exactly like gl_FragCoord above; the interaction kernels read
 * the pair belonging to a sampler's texcoord varyings to drive mip-LOD + aniso.
 * sgl_simt_deriv_valid == 0 => not computed this batch (mip/aniso path disabled)
 * -> kernels pass NULL and the sampler keeps its prior behaviour. */
/* These are indexed by varying component, not by vector lane. All batch state
 * is thread-local: independent tiles execute fragment shaders concurrently. */
extern SG_FRAG_TLS float sgl_simt_vary_ddx[SGL_MAX_VARY];
extern SG_FRAG_TLS float sgl_simt_vary_ddy[SGL_MAX_VARY];
extern SG_FRAG_TLS int sgl_simt_deriv_valid;
/* 0 when the active draw neither writes framebuffer alpha nor reads src alpha
 * (e.g. glColorMask(1,1,1,0) + additive blend): lets compiled kernels skip
 * alpha channels and early-out on N.L <= 0. Defaults to 1 (full RGBA). */
extern SG_FRAG_TLS int sgl_simt_alpha_needed;
/* Non-zero when the rasteriser can consume packed quantized u8 colour directly
 * in out[0] (return code 3, undithered, no discard/diag):
 *   1 = packed RGB  (0x00BBGGRR: add_u8_mode==1 or opaque without alpha write)
 *   2 = packed RGBA (0xAABBGGRR: add_u8_mode==2 or opaque with alpha write)
 * Skips redundant [0,1] clamps, float->u8 quantize, and 2-3 output row stores/loads. */
extern SG_FRAG_TLS int sgl_simt_want_u8_rgb;
extern SG_FRAG_TLS int sgl_simt_discard_only;
/* Master gate for computing per-batch analytic derivatives (mip-LOD + aniso).
 * Tracks sgl_mip_enabled at boot; when off the rasteriser skips derivative work
 * entirely so the mip-OFF path costs exactly what it did before. */
extern int   sgl_lod_deriv_enabled;

/* ---- Per-stage profiler, pareto, diagnostics & nsprof (consolidated from sg_prof.h) ---- */
#define SGL_PROF_MAXHARTS 8

extern int sgl_prof_enabled;
extern int sgl_prof_quiet;
extern uint64_t sgl_prof_vertex;
extern uint64_t sgl_prof_clip;
extern uint64_t sgl_prof_dispatch;
extern uint64_t sgl_prof_raster;
extern uint64_t sgl_prof_present;
extern uint64_t sgl_prof_present_copy;
extern uint64_t sgl_prof_present_xfer;
extern uint64_t sgl_prof_present_flush;
extern uint64_t sgl_prof_draws;
extern uint64_t sgl_prof_tris;
extern uint64_t sgl_prof_frags;

extern uint64_t sgl_prof_mt_bin;
extern uint64_t sgl_prof_mt_release;
extern uint64_t sgl_prof_mt_mainbusy;
extern uint64_t sgl_prof_mt_wait;
extern uint64_t sgl_prof_hart_busy[SGL_PROF_MAXHARTS];
extern uint64_t sgl_prof_hart_tiles[SGL_PROF_MAXHARTS];
extern uint64_t sgl_prof_shade;
extern uint64_t sgl_prof_frag_lanes;
extern uint64_t sgl_prof_vs_index;
extern uint64_t sgl_prof_vs_simt;
extern uint64_t sgl_prof_vs_gather;
extern uint64_t sgl_prof_vs_scalar;
extern uint64_t sgl_prof_vs_cache;

extern uint64_t sgl_prof_last_present;
extern uint64_t sgl_prof_last_total;

void     sgl_prof_enable(int on);
uint64_t sgl_prof_now(void);
void     sgl_prof_frame_report(void);

/* ---- sg_pareto (folded) ---- */
#ifndef SGL_PARETO
#define SGL_PARETO 0
#endif
void sgl_pareto_report(void);
#if SGL_PARETO && defined(__riscv)
extern int sgl_pareto_enabled;
uint64_t *sgl_pareto_select(unsigned mask);
static inline uint64_t sgl_pareto_clock(void) {
    uint64_t t; __asm__ volatile("rdtime %0" : "=r"(t) :: "memory"); return t;
}
#define PARETO_BEGIN() uint64_t *pt = sgl_pareto_enabled ? sgl_pareto_select(cmask) : 0; \
    uint64_t ptime = pt ? sgl_pareto_clock() : 0; unsigned pstage = 0
#define PARETO_STAGE(next) do { if(pt) { uint64_t now=sgl_pareto_clock(); \
    pt[pstage]+=now-ptime; ptime=now; pstage=(next); } } while(0)
#define PARETO_END() PARETO_STAGE(0)
#else
#define PARETO_BEGIN() ((void)0)
#define PARETO_STAGE(next) ((void)0)
#define PARETO_END() ((void)0)
#endif

/* ---- sg_diag (folded) ---- */
extern int sgl_diag_enabled;
extern volatile unsigned long sgl_dbg_tile_refs;
extern volatile unsigned long sgl_dbg_frame_no;
extern volatile unsigned long sgl_dbg_draw_no;
extern volatile unsigned long sgl_dbg_draw_glsl, sgl_dbg_draw_builtin;
extern volatile unsigned long sgl_dbg_draw_simt, sgl_dbg_draw_scalar;
extern volatile unsigned long sgl_dbg_draw_fbo, sgl_dbg_draw_default;
extern int sgl_dbg_draw_filter_enabled;
extern int sgl_dbg_draw_frame_first;
extern int sgl_dbg_draw_frame_last;
extern int sgl_dbg_draw_first;
extern int sgl_dbg_draw_last;
extern int sgl_dbg_draw_detail;

int sgl_diag_present_report(const sgl_framebuffer *fb, int capture_armed);
void sgl_diag_draw_filter_set(int enabled, int frame_first, int frame_last,
                              int draw_first, int draw_last, int detail);
unsigned long sgl_diag_note_draw(void);
int sgl_diag_draw_selected(unsigned long draw_no);

#define SGL_DIAG_INC(x) do { if (sgl_diag_enabled) (x)++; } while (0)
#define SGL_DIAG_ADD(x, n) do { if (sgl_diag_enabled) (x) += (n); } while (0)

/* ---- sg_nsprof (folded) ---- */
#ifndef SGL_NSPROF
#define SGL_NSPROF 0
#endif

#define SG_NSPROF_ZONES(X) \
    X(draw,          "draw_indexed: one glDraw* call end to end (inclusive of everything below)") \
    X(draw_prep,     "draw_prog before VS: context, sampler/attribute binding, arena allocs") \
    X(draw_clip,     "draw_prog near-plane scan + clip (unclipped draws only)") \
    X(draw_state,    "draw_prog packet build: drawstate, shader queries, transparency test") \
    X(draw_record,   "sg_framebin_record_draw: copy one draw into the frame bin") \
    X(clip_mt,       "near-plane clip of one draw split across harts") \
    X(vertex,        "sg_vertex_prog_cached: vertex fetch + VS for one draw") \
    X(vs_mt,         "sg_vertex_prog_simt_mt: one draw's vertex transform split across harts") \
    X(vs_vm,        "glsl_run_vertex_vm: VS IR interpreter batch (no specialised VS kernel)") \
    X(mt_dispatch,   "sg_mt_prog_dispatch: bin + multi-hart tile raster of one draw") \
    X(framebin_flush,"sg_framebin_flush: deferred whole-frame bin + parallel raster") \
    X(fb_bin,        "framebin flush: serial main-hart prep (tile ranges, count, scatter, setup cache)") \
    X(fb_par,        "framebin flush: sg_mt_sched_run wall time (all harts working + join)") \
    X(fb_serial,     "framebin flush below the tiled-replay gate: one-hart in-order replay") \
    X(fb_wait,       "framebin: main hart joining an in-flight async partial flush") \
    X(fb_tile,      "framebin: one tile replayed on some hart (sum / (harts*fb_par) = utilisation)") \
    X(emit_tri,      "emit_tri_prog: single-hart triangle path (clip/setup/raster)") \
    X(tri_raster,    "sgl_raster_tri_prog/_prepared: one triangle's raster + shading") \
    X(fs_batch,      "glsl_run_fragment_simt_u: one SIMT fragment batch, any path") \
    X(fs_kernel,     "specialised FS kernel (sg_kernels.c) or sample-group batch") \
    X(fs_vm,         "glsl_run_fragment_vm_u: FS IR interpreter batch (slow path)") \
    X(fs_scalar,     "sg_frag_cb_scalar: one fragment through the scalar FS (slowest path)") \
    X(ir_scalar_fb,  "simt_builtin_scalar_fallback: per-lane scalar builtin inside the VM") \
    X(clear,         "sgl_clear: colour/depth/stencil clear") \
    X(tex_upload,    "glTexImage2D/glTexSubImage2D/glCompressedTexImage2D (convert + store)") \
    X(mip_generate,  "mip_generate: box-filter mip chain build") \
    X(present,       "dos_present: downsample/gamma + virtio-gpu transfer/flush") \
    X(ab_frame_base, "tile A/B: present-to-present frame time, base tile SGL_MT_TILE_W x H") \
    X(ab_frame_alt,  "tile A/B: present-to-present frame time, alternate tile SGL_MT_TILE_AB_W x H")

enum {
#define SG_NSPROF_ENUM(name, desc) SGZ_##name,
    SG_NSPROF_ZONES(SG_NSPROF_ENUM)
#undef SG_NSPROF_ENUM
    SGZ_COUNT
};

#if SGL_NSPROF

#ifdef __cplusplus
extern "C" {
#endif

extern volatile int sg_nsprof_on;     /* 0 until the first frame calibrates */
extern int sg_nsprof_use_cycle;       /* 1: rdcycle, 0: rdtime            */

void sg_nsprof_add(int zone, uint64_t delta);
void sg_nsprof_frame(void);
void sg_nsprof_set_interval(int frames);

#ifdef __cplusplus
}
#endif

#if defined(__riscv) && defined(SGL_BAREMETAL)
static inline uint64_t sg_nsprof_stamp(void)
{
    uint64_t v;
    if (sg_nsprof_use_cycle) __asm__ __volatile__("rdcycle %0" : "=r"(v));
    else                     __asm__ __volatile__("rdtime %0"  : "=r"(v));
    return v;
}
#else
#include <time.h>
static inline uint64_t sg_nsprof_stamp(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#endif

typedef struct { uint64_t t0; int zone; } sg_nsz_scope_t;

static inline void sg_nsz_scope_end(sg_nsz_scope_t *s)
{
    if (s->t0) sg_nsprof_add(s->zone, sg_nsprof_stamp() - s->t0);
}

#define SG_NSZ_T0_() (sg_nsprof_on ? sg_nsprof_stamp() : 0)
#define SG_NSZ_SCOPE(name) \
    sg_nsz_scope_t sg_nsz_scope_##name __attribute__((cleanup(sg_nsz_scope_end))) = \
        { SG_NSZ_T0_(), SGZ_##name }
#define SG_NSZ_BEGIN(name) uint64_t sg_nsz_t0_##name = SG_NSZ_T0_()
#define SG_NSZ_END(name) \
    do { if (sg_nsz_t0_##name) sg_nsprof_add(SGZ_##name, sg_nsprof_stamp() - sg_nsz_t0_##name); } while (0)
#define SG_NSPROF_FRAME() sg_nsprof_frame()

#else  /* !SGL_NSPROF */

#define SG_NSZ_SCOPE(name)  ((void)0)
#define SG_NSZ_BEGIN(name)  ((void)0)
#define SG_NSZ_END(name)    ((void)0)
#define SG_NSPROF_FRAME()   ((void)0)

#endif /* SGL_NSPROF */

/* ---- Rasteriser execution contracts (consolidated from sg_raster.h) ---- */
typedef struct {
    float denom_dx, denom_dy;
    float num_dx[SGL_MAX_VARY], num_dy[SGL_MAX_VARY];
} sgl_deriv_planes;

static inline void sgl_deriv_planes_init(sgl_deriv_planes *planes,
        const float Ax[3], const float Ay[3], float invArea, const float iw[3],
        const float *pa, const float *pb, const float *pc, unsigned mask)
{
    planes->denom_dx = invArea * (Ax[0]*iw[0] + Ax[1]*iw[1] + Ax[2]*iw[2]);
    planes->denom_dy = invArea * (Ay[0]*iw[0] + Ay[1]*iw[1] + Ay[2]*iw[2]);
    while (mask) {
        int k = sgl_ctz32(mask); mask &= mask-1u;
        planes->num_dx[k] = invArea * (Ax[0]*pa[k] + Ax[1]*pb[k] + Ax[2]*pc[k]);
        planes->num_dy[k] = invArea * (Ay[0]*pa[k] + Ay[1]*pb[k] + Ay[2]*pc[k]);
    }
}

static inline void sgl_deriv_planes_eval(const sgl_deriv_planes *planes,
        const float e[3], float invArea, const float iw[3],
        const float *pa, const float *pb, const float *pc, unsigned mask,
        float *ddx, float *ddy)
{
    float w0=e[0]*invArea, w1=e[1]*invArea, w2=e[2]*invArea;
    float denom=w0*iw[0] + w1*iw[1] + w2*iw[2];
    float s=denom!=0.f ? 1.f/denom : 0.f;
    if (planes->denom_dx == 0.f && planes->denom_dy == 0.f) {
        while (mask) {
            int k=sgl_ctz32(mask); mask &= mask-1u;
            ddx[k]=planes->num_dx[k]*s;
            ddy[k]=planes->num_dy[k]*s;
        }
        return;
    }
    while (mask) {
        int k=sgl_ctz32(mask); mask &= mask-1u;
        float val=(w0*pa[k] + w1*pb[k] + w2*pc[k])*s;
        ddx[k]=(planes->num_dx[k] - val*planes->denom_dx)*s;
        ddy[k]=(planes->num_dy[k] - val*planes->denom_dy)*s;
    }
}

typedef struct {
    sgl_pvert a,b,c;
    float inv_area, ax[3], ay[3];
    int minx,miny,maxx,maxy;
    float vp[3][SGL_MAX_VARY];
    sgl_deriv_planes planes;
    int vary_ready,planes_ready;
} sgl_tri_setup;
int sgl_tri_setup_init(sgl_tri_setup *s,const sgl_pvert *a,const sgl_pvert *b,
                       const sgl_pvert *c,int nvary,const sgl_drawstate *st);
void sgl_raster_tri_prepared(sgl_framebuffer *fb,const sgl_tri_setup *setup,
    int nvary,const sgl_drawstate *st,sgl_frag_fn frag,sgl_frag_simt_fn frag_simt,void *ctx);
void sgl_raster_rows_begin(sgl_framebuffer *fb,int nvary,const sgl_drawstate *st,
    sgl_frag_simt_fn shader,void *ctx,int x,int y,int w,int h);
void sgl_raster_rows_end(void);

void sgl_raster_tri(sgl_framebuffer *fb,
                    sgl_scrvert a, sgl_scrvert b, sgl_scrvert c,
                    const sgl_drawstate *st);
void sgl_raster_tri_prog(sgl_framebuffer *fb,
                         const sgl_pvert *a, const sgl_pvert *b, const sgl_pvert *c,
                         int nvary, const sgl_drawstate *st,
                         sgl_frag_fn frag, sgl_frag_simt_fn frag_simt, void *ctx);
void sgl_raster_point(sgl_framebuffer *fb, const sgl_pvert *v,
                      const sgl_drawstate *st, sgl_frag_fn frag, void *ctx);
void sgl_raster_line(sgl_framebuffer *fb, const sgl_pvert *a, const sgl_pvert *b,
                     int nvary, const sgl_drawstate *st, sgl_frag_fn frag, void *ctx);

extern int  sgl_hiz_enabled;
void sgl_hiz_clear(const sgl_framebuffer *fb, float depth);
void sgl_hiz_refresh(const sgl_framebuffer *fb);
void sgl_hiz_refresh_rect(const sgl_framebuffer *fb, int rx0, int ry0, int rx1, int ry1);
void sgl_hiz_mark_dirty_rect(const sgl_framebuffer *fb, int rx0, int ry0, int rx1, int ry1);

extern int sgl_stencil_tiles_enabled;
int  sgl_stile_check_tile(sgl_framebuffer *fb, int tx, int ty, const sgl_stencil_face *sf);
void sgl_stile_dirty_all(sgl_framebuffer *fb);

extern int sgl_depth_tiles_enabled;
extern int sgl_depth_plane_stable;
extern int sgl_depth_plane_linear;
int  sgl_ztile_get_tile(sgl_framebuffer *fb, int tx, int ty, float *out_zmin, float *out_zmax);
void sgl_ztile_dirty_all(sgl_framebuffer *fb);

extern int sgl_subhi_enabled;
void sgl_subhi_tile_begin(const sgl_framebuffer *fb, int cx0, int cy0, int cx1, int cy1);
void sgl_subhi_tile_end(void);
void sgl_subhi_on_clear(const sgl_framebuffer *fb, unsigned mask,
                        int x0, int y0, int x1, int y1,
                        float depth, uint8_t stencil, uint8_t stencil_write);

extern int sgl_tilebuf_enabled;
void sgl_tilebuf_begin(sgl_framebuffer *fb, int worker, int cx0, int cy0, int cx1, int cy1);
int  sgl_tilebuf_active(const sgl_framebuffer *fb);
void sgl_tilebuf_prepare(const sgl_drawstate *st);
void sgl_tilebuf_clear(unsigned mask, int x0, int y0, int x1, int y1,
                       uint32_t color, uint32_t color_write,
                       float depth, uint8_t stencil, uint8_t stencil_write);
void sgl_tilebuf_end(void);

static inline int sgl_ztile_classify_tri(int depth_func,
                                         float tri_zmin, float tri_zmax,
                                         float tile_zmin, float tile_zmax,
                                         int stable_plane)
{
    if (depth_func == SGL_DEPTH_NEVER)  return 0;
    if (depth_func == SGL_DEPTH_ALWAYS) return 1;
    float dz = tri_zmax - tri_zmin;
    float pad = (stable_plane && dz == 0.f) ? 0.f : (dz * 1e-4f + 1e-6f);
    float zlo = tri_zmin - pad;
    float zhi = tri_zmax + pad;
    switch (depth_func) {
    case SGL_DEPTH_LESS:
        if (zlo >= tile_zmax) return 0;
        if (zhi <  tile_zmin) return 1;
        return 2;
    case SGL_DEPTH_LEQUAL:
        if (zlo >  tile_zmax) return 0;
        if (zhi <= tile_zmin) return 1;
        return 2;
    case SGL_DEPTH_EQUAL: {
        float eps = SGL_DEPTH_EPS + 1e-6f;
        if (zhi < tile_zmin - eps || zlo > tile_zmax + eps) return 0;
        return 2;
    }
    case SGL_DEPTH_GREATER:
        if (zhi <= tile_zmin) return 0;
        if (zlo >  tile_zmax) return 1;
        return 2;
    case SGL_DEPTH_GEQUAL:
        if (zhi <  tile_zmin) return 0;
        if (zlo >= tile_zmax) return 1;
        return 2;
    default:
        return 2;
    }
}

void sgl_sample(const sgl_tex *t, float u, float v, float out[4]);

/* ---- Multi-hart tile scheduler & binning (consolidated from sg_mt.h) ---- */
#define SGL_MT_MAXHARTS   8      /* main hart + up to 7 worker harts */
#define SGL_MT_MIN_VERTS  192    /* ~64 tris: below this, dispatch cost wins */
#define SGL_MT_MIN_COVER_PX 16384 /* 64x64 px floor for low-vertex fullscreen blits */
#define SG_MT_GRAB        4      /* tiles claimed per atomic fetch_add */

#ifndef SGL_MT_TILE_W
#define SGL_MT_TILE_W     (SGL_SIMT_LANES > 64 ? SGL_SIMT_LANES : 64)
#endif
#ifndef SGL_MT_TILE_H
#define SGL_MT_TILE_H     (SGL_SIMT_LANES > 64 ? SGL_SIMT_LANES / 4 : 16)
#endif
#ifndef SGL_MT_TILE_AB_W
#define SGL_MT_TILE_AB_W  SGL_SIMT_LANES
#endif
#ifndef SGL_MT_TILE_AB_H
#define SGL_MT_TILE_AB_H  (SGL_SIMT_LANES / 4 > 0 ? SGL_SIMT_LANES / 4 : 1)
#endif

#define SGL_MT_MIN_ACTIVE_TILES 24
#define SGL_MT_MIN_BIN_REFS     512
#define SGL_MT_MIN_REF_SPAN_X10 10
#define SGL_MT_MIN_WORK_SCORE   180000L
#define SGL_MT_TILE_SPLIT_PRIMS 4096

enum {
    MTR_SMALL = 0,
    MTR_NOPRIM,
    MTR_NOREFS,
    MTR_ACTIVE,
    MTR_BINREFS,
    MTR_SPAN,
    MTR_SCORE,
    MTR_N
};

extern volatile unsigned long sgl_dbg_mt_engaged;
extern volatile unsigned long sgl_dbg_mt_cover_admit;
extern volatile unsigned long sgl_dbg_mt_reject[MTR_N];
extern volatile unsigned long sgl_dbg_mt_reject_prims[MTR_N];
extern int sgl_mt_tile_ab;
extern int sgl_mt_tile_ab_phase;

typedef struct {
    const sgl_framebuffer *fb;
    sgl_drawstate   state;
    int             nvary;
    int             fs_cost;
    int             fs_simt_ok;
    int             front_ccw;
    int             cull_face;
    GLenum          cull_mode;
    sgl_frag_fn     fs_scalar;
    sgl_frag_simt_fn fs_simt;
    void           *frag_ctx;
} sg_draw_packet;

typedef struct {
    int w;
    int h;
} sg_mt_tile_layout;

typedef struct {
    int split_prim_threshold;
    int split_area_div;
    int min_active_tiles;
} sg_mt_layout_policy;

typedef struct {
    int tx0, ty0;
    int tx1, ty1;
} sg_tile_range;

typedef struct {
    int a, b, c;
} sg_prim_desc;

typedef struct {
    const sg_draw_packet *draw;
    const sgl_pvert      *pv;
    const sg_prim_desc   *prims;
    int                   prim_count;
    const int            *tile_offsets;
    const int            *tile_refs;
    const int            *active_tiles;
    int                   active_count;
    int                   tiles_x;
    int                   tiles_y;
    int                   fbh;
    int                   fbw;
    sg_mt_tile_layout     layout;
} sg_prog_job;

typedef struct {
    const sg_prog_job *job;
    volatile int       tile_next;
} sg_mt_sched_ctx;

typedef void (*sg_mt_work_fn)(void *ctx, int worker, int nworkers);

int sg_mt_prog_dispatch(const sg_draw_packet *draw, GLenum mode, GLsizei count,
                        sgl_pvert *pv, int fbw, int fbh, int enabled);

void sg_mt_sched_run(sg_mt_work_fn fn, void *ctx);
int  sg_mt_sched_kick(sg_mt_work_fn fn, void *ctx);
void sg_mt_sched_wait(void);
int  sg_mt_sched_busy(void);
int  sg_mt_sched_nharts(void);
int  sg_mt_sched_should_mt(int nprim, int bin_refs, int active_count,
                           int fs_cost, int fs_simt_ok, const sgl_drawstate *st,
                           int tile_area);
void sg_mt_sched_tiles(void *vctx, int worker, int nworkers);

sg_mt_tile_layout   sg_mt_base_layout(void);
sg_mt_layout_policy sg_mt_layout_policy_default(void);
sg_mt_tile_layout   sg_mt_layout_choose(int nprim, int fbw, int fbh,
                                        const sg_mt_layout_policy *policy);
int                 sg_mt_validate_job(const sg_prog_job *job, int total_tiles, int bin_refs);

int sg_mt_prim_build(GLenum mode, GLsizei count, sg_prim_desc *prims);
sg_tile_range sg_mt_prim_tiles(const sgl_pvert *pv, const sg_prim_desc *p,
                               const sgl_drawstate *st, int fbw, int fbh,
                               int tiles_x, int tiles_y,
                               const sg_mt_tile_layout *layout,
                               int cull_face, int cull_mode, int front_ccw,
                               int *front_out);
int sg_mt_tiles_build(const sgl_pvert *pv, const sg_prim_desc *prims, int nprim,
                      const sgl_drawstate *st, int fbw, int fbh,
                      int tiles_x, int tiles_y,
                      const sg_mt_tile_layout *layout,
                      int cull_face, int cull_mode, int front_ccw,
                      int **offsets_out, int **refs_out);

/* ---- FrameBin & clear helpers (consolidated from sg_framebin.h) ---- */
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#include <riscv_vector.h>
#endif

typedef struct {
    int x0,y0,x1,y1;
    GLbitfield mask;
    uint32_t color, color_write;
    float depth;
    unsigned char stencil, stencil_write;
} sg_clear_state;

void sg_clear_rect(sgl_framebuffer *fb, const sg_clear_state *s,
                   int x0, int y0, int x1, int y1);

extern int sgl_framebin_enabled;
int  sg_framebin_record_draw(const sg_draw_packet *draw, GLenum mode, GLsizei count,
                             const sgl_pvert *pv, glsl_program *gp);
int  sg_framebin_record_clear(sgl_framebuffer *fb, const sg_clear_state *clear);
void sg_framebin_flush(void);
void sg_framebin_flush_rect(int x, int y, int w, int h);
int  sg_framebin_has_tex(const sgl_tex *tex);
void sg_framebin_barrier(void);
void sg_framebin_wait(void);

#endif /* SOFTGLES2_SG_CORE_H */
