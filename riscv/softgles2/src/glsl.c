/*
 * softgles2 — GLSL ES 1.00 interpreter (subset). See glsl.h for scope.
 * Scalar tree-walking evaluator (correctness reference + host/bare-metal path).
 */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdlib.h>
#  include <string.h>
#  include <stdint.h>
#  include <stdio.h>
#endif

#include "sg_core.h"
#include "sg_math.h"
#include "glsl.h"
/* GLSL ES 1.00 Appendix A.7 resource packing (consolidated from glsl_pack.h). */
enum {
    GLSL_PACK_MAT4, GLSL_PACK_MAT2, GLSL_PACK_VEC4, GLSL_PACK_MAT3,
    GLSL_PACK_VEC3, GLSL_PACK_VEC2, GLSL_PACK_SCALAR
};

typedef struct { int rank, width, height; } glsl_pack_shape;

static int glsl_pack_find_run(const unsigned char *used, int rows, int height,
                             unsigned mask, int descending)
{
    int length = 0;
    for (int i = 0; i < rows; ++i) {
        int row = descending ? rows - 1 - i : i;
        length = (used[row] & mask) ? 0 : length + 1;
        if (length == height) return descending ? row : row + 1 - height;
    }
    return -1;
}

/* Sorts shapes in place. Dimensions must be positive, with width <= 4.
 * Empty lists fit. For scalar arrays, prefer the shortest free column span
 * that fits and use its lowest rows. */
static int glsl_pack_fits(glsl_pack_shape *shapes, int count, int rows)
{
    unsigned char used[GLSL_MAX_UNIFORM_VECTORS] = {0};
    if (rows < 0 || rows > GLSL_MAX_UNIFORM_VECTORS || count < 0) return 0;

    for (int i = 1; i < count; ++i) {
        glsl_pack_shape shape = shapes[i];
        int j = i;
        while (j > 0 && (shapes[j - 1].rank > shape.rank ||
                         (shapes[j - 1].rank == shape.rank &&
                          shapes[j - 1].height < shape.height))) {
            shapes[j] = shapes[j - 1];
            --j;
        }
        shapes[j] = shape;
    }

    for (int i = 0; i < count; ++i) {
        const glsl_pack_shape *shape = &shapes[i];
        if (shape->width < 1 || shape->width > 4 ||
            shape->height < 1 || shape->height > rows) return 0;

        int slot = -1;
        unsigned mask = (1u << shape->width) - 1u;
        if (shape->width == 1) {
            int best = rows + 1;
            for (int col = 0; col < 4; ++col) {
                unsigned bit = 1u << col;
                int row = 0;
                while (row < rows) {
                    if (used[row] & bit) {
                        ++row;
                        continue;
                    }
                    int start = row;
                    while (row < rows && !(used[row] & bit)) ++row;
                    int length = row - start;
                    if (length >= shape->height && length < best) {
                        best = length;
                        slot = start;
                        mask = bit;
                    }
                }
            }
        } else {
            slot = glsl_pack_find_run(used, rows, shape->height, mask, 0);
            if (slot < 0 && shape->width == 2) {
                mask <<= 2;
                slot = glsl_pack_find_run(used, rows, shape->height, mask, 1);
            }
        }
        if (slot < 0) return 0;
        for (int row = slot; row < slot + shape->height; ++row)
            used[row] |= (unsigned char)mask;
    }
    return 1;
}
#include <float.h>
#include <limits.h>

/* The parser/evaluator use compact one-line guarded statements deliberately. */
#pragma GCC diagnostic ignored "-Wmisleading-indentation"

/* no libm in the lean profile: use deterministic polynomial kernels from sg_math. */
static inline float g_sqrt(float x) { return sgl_math_sqrt_f(x); }
static inline float g_abs(float x)  { return sgl_math_abs_f(x); }
static inline float g_floor(float x){ return sgl_math_floor_f(x); }
static inline float g_ceil(float x) { return sgl_math_ceil_f(x); }
/* log2 for the GLSL builtin: the sg_math kernel (sgl_math_log2_f) that backs
 * pow() is a coarse placeholder (~30%% mid-mantissa error, exact only at powers
 * of two), unfit to expose as log2(). Use the exact identity
 *   log2(m) = (2/ln2)*artanh((m-1)/(m+1))   on the mantissa m in [1,2), + exp
 * (max abs err vs libm ~2.3e-6). simt_log2_m2() in glsl_simt.c uses the
 * identical formula so scalar and RVV lanes agree; pow() is left unchanged. */
static inline float g_log2(float x) {
    union { float f; unsigned u; } v; v.f = x;
    float e = (float)((int)((v.u >> 23) & 0xFF) - 127);
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u; float m = v.f;
    float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
    float s = 0.11111111f;                 /* 1/9 */
    s = 0.14285715f + t2 * s;              /* 1/7 */
    s = 0.2f + t2 * s;                     /* 1/5 */
    s = 0.33333334f + t2 * s;              /* 1/3 */
    s = 1.0f + t2 * s;
    return e + (t * s) * 2.8853900817779268f;   /* 2/ln2 */
}
static inline float g_exp2(float x) { return sgl_math_exp2_f(x); }
static inline float g_pow(float x, float y){ return sgl_math_pow_f(x, y); }
/* Transcendentals for the tree-walk + IR scalar paths (no libm in the lean
 * profile). exp2 reuses the deterministic sg_math kernel (sgl_math_exp2_f, ~8e-4
 * rel), matched on the RVV SIMT path by sgl_rvv_exp2_m2. log2 uses the accurate
 * artanh series in g_log2 above, matched by simt_log2_m2. sin/cos use the SAME
 * minimax range-reduced polynomial as sgl_rvv_sincos_f_m1. In every case the
 * scalar and vector lanes share constants/op-order so they agree closely. */
#define G_LOG2E  1.4426950408889634f   /* 1/ln2   */
#define G_LN2    0.6931471805599453f   /* ln2     */
#define G_DEG2R  0.017453292519943295f /* PI/180  */
#define G_R2DEG  57.29577951308232f    /* 180/PI  */
#define G_PI_2         1.5707963267948966f
#define G_TWO_OVER_PI  0.63661977236758134f
#define G_SC_S1 (-0.16666667f)
#define G_SC_S2  0.0083333310f
#define G_SC_S3 (-0.00019840874f)
#define G_SC_C1 (-0.5f)
#define G_SC_C2  0.041666418f
#define G_SC_C3 (-0.0013888397f)
static inline float g_exp(float x)  { return sgl_math_exp2_f(x * G_LOG2E); }
static inline float g_log(float x)  { return g_log2(x) * G_LN2; }
static inline float g_radians(float x){ return x * G_DEG2R; }
static inline float g_degrees(float x){ return x * G_R2DEG; }
static inline void g_sincos(float a, float *so, float *co)
{
    float t  = a * G_TWO_OVER_PI;
    int   ki = (int)(t + (t >= 0.f ? 0.5f : -0.5f));   /* round to nearest quadrant */
    float kf = (float)ki;
    float r  = a - kf * G_PI_2;                        /* r in [-pi/4, pi/4] */
    float r2 = r * r;
    float cosv = 1.f + r2 * (G_SC_C1 + r2 * (G_SC_C2 + r2 * G_SC_C3));
    float sinv = r + r * r2 * (G_SC_S1 + r2 * (G_SC_S2 + r2 * G_SC_S3));
    int kq = ki & 3, b0 = kq & 1, b2 = kq & 2;
    int swap = b0 != 0, sinneg = b2 != 0, cosneg = (((b0 << 1) ^ b2) != 0);
    float s_sel = swap ? cosv : sinv;
    float c_sel = swap ? sinv : cosv;
    *so = sinneg ? -s_sel : s_sel;
    *co = cosneg ? -c_sel : c_sel;
}
static inline float g_sin(float x){ float s,c; g_sincos(x,&s,&c); return s; }
static inline float g_cos(float x){ float s,c; g_sincos(x,&s,&c); return c; }
static inline float g_tan(float x){ float s,c; g_sincos(x,&s,&c); return c!=0.f ? s/c : 0.f; }
static inline float g_dot(const float *a, const float *b, int n) { return sgl_math_dot_f(a, b, n); }
static inline void g_matvec(const float *a, const float *b, float *out, int n)
{ sgl_math_matvec_f(a, b, out, n); }

/* non-static: the gl4es-interaction kernel (sg_kernels.c) calls this per-lane for
 * the cubemap light lookup, so its result is bit-identical to the VM's scalar path. */
void sample_cube_tex(const sgl_tex *t, float dx, float dy, float dz, float out[4])
{
    float ax = g_abs(dx), ay = g_abs(dy), az = g_abs(dz), sc, tc, ma;
    int face;
    if (ax >= ay && ax >= az) {
        if (dx >= 0.f) { face = 0; ma = ax; sc = -dz; tc = -dy; }
        else           { face = 1; ma = ax; sc =  dz; tc = -dy; }
    } else if (ay >= az) {
        if (dy >= 0.f) { face = 2; ma = ay; sc =  dx; tc =  dz; }
        else           { face = 3; ma = ay; sc =  dx; tc = -dz; }
    } else {
        if (dz >= 0.f) { face = 4; ma = az; sc =  dx; tc = -dy; }
        else           { face = 5; ma = az; sc = -dx; tc = -dy; }
    }
    if (ma == 0.f) ma = 1.f;
    const sgl_tex *src = (t && t->is_cube && t->cube_faces[face]) ? t->cube_faces[face] : t;
    if (src && src->texels) sgl_sample(src, sc / ma * 0.5f + 0.5f, tc / ma * 0.5f + 0.5f, out);
}

/* types/enums (T_*, Q_*, N_*, S_*, IR_*, BI_*, TK_*), node/stmt/glvar/func_def/shader,
 * ir_inst/ir_prog/glsl_program, arena, gval, token/toklist — all in glsl_internal.h */
static int type_comp(int t)
{
    switch (t) { case T_FLOAT: case T_INT: case T_BOOL: return 1;
                 case T_VEC2: case T_IVEC2: case T_BVEC2: return 2;
                 case T_VEC3: case T_IVEC3: case T_BVEC3: return 3;
                 case T_VEC4: case T_IVEC4: case T_BVEC4: return 4;
                 case T_MAT2: return 4; case T_MAT3: return 9; case T_MAT4: return 16;
                 default: return 1; }
}

static int type_scalar(int t)
{
    if (t == T_INT || (t >= T_IVEC2 && t <= T_IVEC4)) return T_INT;
    if (t == T_BOOL || (t >= T_BVEC2 && t <= T_BVEC4)) return T_BOOL;
    return T_FLOAT;
}

static int glsl_type_width(glsl_type type)
{
    int width = type.record ? type.record->width : type.type == T_VOID ? 0 : type_comp(type.type);
    int count = type.array_size ? type.array_size : 1;
    return count < 0 || width < 0 || (width && count > INT_MAX / width) ? -1 : width * count;
}

static int glsl_type_flags(glsl_type type)
{
    int flags = type.record ? type.record->flags : 0;
    if (type.array_size) flags |= GLSL_CONTAINS_ARRAY;
    if (type.type == T_SAMPLER2D || type.type == T_SAMPLERCUBE) flags |= GLSL_CONTAINS_SAMPLER;
    return flags;
}

static int type_matrix_dim(int t)
{
    switch (t) {
    case T_MAT2: return 2;
    case T_MAT3: return 3;
    case T_MAT4: return 4;
    default: return 0;
    }
}

/* arena allocator (types in glsl_internal.h) */
static void *arena_alloc(arena *a, size_t size){
    size_t alignment = alignof(max_align_t);
    if (size > SGL_ARENA_BLOCK_SIZE) return NULL;
    size = (size + alignment - 1) & ~(alignment - 1);
    if (!a->head || a->head->used + size > SGL_ARENA_BLOCK_SIZE) {
        arena_block *b = (arena_block*)malloc(sizeof(arena_block));
        if (!b) return 0;
        b->used = 0; b->next = a->head; a->head = b;
    }
    void *ptr = a->head->data + a->head->used;
    a->head->used += size;
    memset(ptr, 0, size);
    return ptr;
}
static void arena_free(arena *a){
    arena_block *b = a->head;
    while (b) { arena_block *nx = b->next; free(b); b = nx; }
    a->head = 0;
}

/* ---- GLSL ES 1.00 lexer, preprocessor & parser (consolidated from glsl_parse.c) ---- */
static glvar *find_global(shader *sh, const char *name);
static int glsl_eval_constant(node *expr, float *out);
static int glsl_temp_storage_fits(shader *sh);

/* ---------------- lexer & preprocessor (consolidated from glsl_lex.c) ---------------- */
enum { TK_EOF, TK_ID, TK_NUM, TK_OP };
#define MAX_TOK 4096
typedef struct { int kind; char text[40]; float num; } token;
typedef struct { token t[MAX_TOK]; int n, pos; } toklist;
enum { PP_EOL = TK_OP + 1, PP_MACROS = 64, PP_PARAMS = 16, PP_NESTING = 32 };

typedef struct {
    token value;
    uint64_t hidden;
    uint32_t line, file;
    int joined, too_long;
} pp_token;

typedef struct {
    char name[40];
    char param[PP_PARAMS][40];
    int nparam;                    /* -1 for an object-like macro */
    pp_token *body;
    int nbody, defined;
} pp_macro;

typedef struct {
    int parent_active, taken, has_else;
} pp_cond;

typedef struct {
    const char *source, *last_end, *error;
    uint32_t line, file;
    pp_token pending[MAX_TOK], directive[MAX_TOK + 1], replacement[MAX_TOK];
    int npending, nmacro, depth, active, allow_version;
    pp_macro macros[PP_MACROS];
    pp_cond cond[PP_NESTING];
} preprocessor;

static int is_digit(char c) { return c >= '0' && c <= '9'; }
static int is_id_start(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
static int is_id_char(char c) { return is_id_start(c) || is_digit(c); }
static int is_newline(char c) { return c == '\n' || c == '\r'; }
static int tok_is(const pp_token *t, int kind, const char *text)
{
    return t->value.kind == kind && strcmp(t->value.text, text) == 0;
}

static pp_token scan(preprocessor *p)
{
    const char *s = p->source;
    int newline = 0;
    for (;;) {
        if (*s == ' ' || *s == '\t' || *s == '\v' || *s == '\f') {
            ++s;
        } else if (s[0] == '/' && s[1] == '/') {
            while (*s && !is_newline(*s)) ++s;
        } else if (s[0] == '/' && s[1] == '*') {
            s += 2;
            while (*s && !(s[0] == '*' && s[1] == '/')) {
                if (is_newline(*s)) {
                    ++p->line;
                    newline = 1;
                    if (is_newline(s[1]) && s[1] != s[0]) ++s;
                }
                ++s;
            }
            if (!*s) {
                p->error = "unterminated comment";
                break;
            }
            s += 2;
            if (newline) break;
        } else {
            break;
        }
    }

    pp_token t = { .line = p->line, .file = p->file, .joined = s == p->last_end };
    const char *start = s;
    if (newline || is_newline(*s)) {
        t.value.kind = PP_EOL;
        if (!newline) {
            ++p->line;
            if (is_newline(s[1]) && s[1] != s[0]) ++s;
            ++s;
        }
    } else if (!*s) {
        t.value.kind = TK_EOF;
    } else if (is_id_start(*s)) {
        t.value.kind = TK_ID;
        do { ++s; } while (is_id_char(*s));
    } else if (is_digit(*s) || (*s == '.' && is_digit(s[1]))) {
        t.value.kind = TK_NUM;
        do { ++s; } while (is_id_char(*s) || *s == '.' ||
            ((*s == '+' || *s == '-') && (s[-1] == 'e' || s[-1] == 'E') &&
             !(start[0] == '0' && (start[1] == 'x' || start[1] == 'X'))));
    } else {
        static const char *const pairs[] = {
            "==", "!=", "<=", ">=", "&&", "||", "^^", "<<", ">>",
            "+=", "-=", "*=", "/=", "++", "--"
        };
        t.value.kind = TK_OP;
        ++s;
        for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i)
            if (*start == pairs[i][0] && *s == pairs[i][1]) { ++s; break; }
    }
    if (t.value.kind != PP_EOL) {
        size_t length = (size_t)(s - start);
        if (length >= sizeof(t.value.text)) {
            t.too_long = 1;
            length = sizeof(t.value.text) - 1;
        }
        memcpy(t.value.text, start, length);
        t.value.text[length] = '\0';
    }
    p->last_end = s;
    p->source = s;
    return t;
}

static int int_literal(const char *s, uint32_t *value)
{
    uint32_t n = 0, base = s[0] == '0' ? 8u : 10u;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
        s += 2;
    }
    if (!*s) return 0;
    for (; *s; ++s) {
        unsigned digit = is_digit(*s) ? (unsigned)(*s - '0') :
                         *s >= 'a' && *s <= 'f' ? (unsigned)(*s - 'a') + 10 :
                         *s >= 'A' && *s <= 'F' ? (unsigned)(*s - 'A') + 10 : 16;
        if (digit >= base || n > (UINT32_MAX - digit) / base) return 0;
        n = n * base + digit;
    }
    *value = n;
    return 1;
}

static int number(token *t)
{
    uint32_t integer;
    const char *s = t->text;
    if (int_literal(s, &integer)) {
        t->num = (float)integer;
        return 1;
    }
    float n = 0.f, fraction = 0.f;
    int dot = 0, digits = 0;
    float divisor = 1.f;
    for (; is_digit(*s) || (*s == '.' && !dot); ++s) {
        if (*s == '.') { dot = 1; continue; }
        ++digits;
        if (dot) {
            divisor *= 10.f;
            fraction += (float)(*s - '0') / divisor;
        } else {
            n = n * 10.f + (float)(*s - '0');
        }
    }
    int exponent = 0, negative = 0;
    if (*s == 'e' || *s == 'E') {
        if (*++s == '-' || *s == '+') negative = *s++ == '-';
        if (!is_digit(*s)) return 0;
        while (is_digit(*s)) {
            if (exponent < 64) exponent = exponent * 10 + (*s - '0');
            ++s;
        }
    } else if (!dot) {
        return 0;
    }
    if (!digits || *s) return 0;
    n += fraction;
    if (n != 0.f)
        for (int i = 0; i < exponent; ++i) n = negative ? n / 10.f : n * 10.f;
    t->num = n;
    return 1;
}

static void make_int(pp_token *t, uint32_t value)
{
    char digits[10];
    int n = 0;
    do {
        digits[n++] = (char)('0' + value % 10);
        value /= 10;
    } while (value);
    t->value.kind = TK_NUM;
    for (int i = 0; i < n; ++i) t->value.text[i] = digits[n - i - 1];
    t->value.text[n] = '\0';
}

static int macro_index(const preprocessor *p, const char *name)
{
    for (int i = 0; i < p->nmacro; ++i)
        if (!strcmp(name, p->macros[i].name)) return i;
    return -1;
}

static int builtin_macro(const char *name)
{
    if (!strcmp(name, "GL_ES") || !strcmp(name, "GL_FRAGMENT_PRECISION_HIGH")) return 1;
    if (!strcmp(name, "__VERSION__")) return 100;
    if (!strcmp(name, "__LINE__")) return -1;
    if (!strcmp(name, "__FILE__")) return -2;
    return 0;
}

static int is_defined(const preprocessor *p, const char *name)
{
    int id = macro_index(p, name);
    return builtin_macro(name) != 0 || (id >= 0 && p->macros[id].defined);
}

static const char *expand_range(preprocessor *p, pp_token *tokens, int *count, int start,
                                int *limit, int condition, int depth, int *expansions)
{
    if (depth == PP_NESTING) return "macro expansion nesting exceeds limit";
    for (int i = start; i < *limit; ) {
        pp_token at = tokens[i];
        if (at.value.kind != TK_ID) { ++i; continue; }
        if (condition && !strcmp(at.value.text, "defined")) {
            int end = i + 1;
            int parens = end < *limit && tok_is(&tokens[end], TK_OP, "(");
            end += parens;
            if (end >= *limit || tokens[end].value.kind != TK_ID) return "expected identifier after defined";
            int value = is_defined(p, tokens[end++].value.text);
            if (parens && (end >= *limit || !tok_is(&tokens[end++], TK_OP, ")"))) return "expected ) after defined";
            make_int(&tokens[i], (uint32_t)value);
            memmove(tokens + i + 1, tokens + end, (size_t)(*count - end) * sizeof(*tokens));
            *count -= end - i - 1;
            *limit -= end - i - 1;
            ++i;
            continue;
        }
        int builtin = builtin_macro(at.value.text);
        if (builtin) {
            make_int(&tokens[i++], builtin > 0 ? (uint32_t)builtin : builtin == -1 ? at.line : at.file);
            continue;
        }
        int id = macro_index(p, at.value.text);
        if (id < 0 || !p->macros[id].defined || (at.hidden & (UINT64_C(1) << id))) {
            ++i;
            continue;
        }
        const pp_macro *m = &p->macros[id];
        int end = i + 1, nargs = 0;
        struct { int start, end; } args[PP_PARAMS];
        if (m->nparam >= 0) {
            if (end >= *limit || !tok_is(&tokens[end], TK_OP, "(")) { ++i; continue; }
            int arg_start = ++end, parens = 0;
            for (; end < *limit; ++end) {
                if (tok_is(&tokens[end], TK_OP, "(")) { ++parens; continue; }
                if (parens) {
                    if (tok_is(&tokens[end], TK_OP, ")")) --parens;
                    continue;
                }
                int close = tok_is(&tokens[end], TK_OP, ")");
                if (!close && !tok_is(&tokens[end], TK_OP, ",")) continue;
                if (!close || end != arg_start || nargs || m->nparam) {
                    if (nargs == PP_PARAMS) return "too many macro arguments";
                    args[nargs].start = arg_start;
                    args[nargs++].end = end;
                }
                arg_start = end + 1;
                if (close) break;
            }
            if (end == *limit || nargs != m->nparam) return "incorrect macro argument count";
            ++end;
        }
        if (++*expansions > 4 * MAX_TOK) return "macro expansion exceeds limit";
        for (int a = 0; a < nargs; ++a) {
            int arg_end = args[a].end;
            int used = 0;
            for (int j = 0; j < m->nbody; ++j)
                if (tok_is(&m->body[j], TK_ID, m->param[a])) { used = 1; break; }
            if (!used || arg_end == args[a].start) continue;
            const char *error = expand_range(p, tokens, count, args[a].start,
                                              &arg_end, condition, depth + 1, expansions);
            if (error) return error;
            int change = arg_end - args[a].end;
            args[a].end = arg_end;
            for (int j = a + 1; j < nargs; ++j) {
                args[j].start += change;
                args[j].end += change;
            }
            end += change;
            *limit += change;
        }
        uint64_t hidden = at.hidden | (UINT64_C(1) << id);
        int n = 0;
        for (int j = 0; j < m->nbody; ++j) {
            pp_token substitute = m->body[j];
            int param = 0;
            for (; param < nargs; ++param)
                if (tok_is(&substitute, TK_ID, m->param[param])) break;
            if (param < nargs) {
                for (int k = args[param].start; k < args[param].end; ++k) {
                    if (n == MAX_TOK) return "macro expansion exceeds token limit";
                    pp_token argument = tokens[k];
                    argument.hidden |= hidden;
                    p->replacement[n++] = argument;
                }
            } else {
                if (n == MAX_TOK) return "macro expansion exceeds token limit";
                substitute.hidden = hidden;
                substitute.line = at.line;
                substitute.file = at.file;
                p->replacement[n++] = substitute;
            }
        }
        if (n > MAX_TOK - (*count - (end - i))) return "macro expansion exceeds token limit";
        memmove(tokens + i + n, tokens + end, (size_t)(*count - end) * sizeof(*tokens));
        memcpy(tokens + i, p->replacement, (size_t)n * sizeof(*tokens));
        *count += n - (end - i);
        *limit += n - (end - i);
    }
    return NULL;
}

static const char *expand(preprocessor *p, pp_token *tokens, int *count, int condition)
{
    int limit = *count, expansions = 0;
    return expand_range(p, tokens, count, 0, &limit, condition, 0, &expansions);
}

typedef struct {
    pp_token *tokens;
    int count, pos, depth, failed;
} pp_expr;

static uint32_t expr_value(pp_expr *e, int min_prec, int evaluate);

static uint32_t expr_primary(pp_expr *e, int evaluate)
{
    if (e->pos == e->count || e->depth == PP_NESTING) {
        e->failed = 1;
        return 0;
    }
    const pp_token *t = &e->tokens[e->pos++];
    uint32_t n = 0;
    if (t->value.kind == TK_NUM && int_literal(t->value.text, &n)) return n;
    if (t->value.kind == TK_ID && !evaluate) return 0;
    if (t->value.kind == TK_OP && strlen(t->value.text) == 1) {
        char op = t->value.text[0];
        ++e->depth;
        if (op == '(') {
            n = expr_value(e, 1, evaluate);
            if (e->pos == e->count || !tok_is(&e->tokens[e->pos++], TK_OP, ")")) e->failed = 1;
        } else if (op == '+' || op == '-' || op == '!' || op == '~') {
            n = expr_primary(e, evaluate);
            if (op == '-') n = 0u - n;
            if (op == '!') n = !n;
            if (op == '~') n = ~n;
        } else {
            e->failed = 1;
        }
        --e->depth;
        return n;
    }
    e->failed = 1;
    return 0;
}

static int64_t signed_value(uint32_t n)
{
    return n <= INT32_MAX ? n : (int64_t)n - INT64_C(4294967296);
}

static uint32_t expr_value(pp_expr *e, int min_prec, int evaluate)
{
    static const struct { const char *name; int prec; } operators[] = {
        { "||", 1 }, { "^^", 2 }, { "&&", 3 }, { "|", 4 }, { "^", 5 }, { "&", 6 },
        { "==", 7 }, { "!=", 7 }, { "<", 8 }, { "<=", 8 }, { ">", 8 }, { ">=", 8 },
        { "<<", 9 }, { ">>", 9 }, { "+", 10 }, { "-", 10 }, { "*", 11 }, { "/", 11 }, { "%", 11 }
    };
    uint32_t left = expr_primary(e, evaluate);
    while (!e->failed && e->pos < e->count && e->tokens[e->pos].value.kind == TK_OP) {
        const char *op = e->tokens[e->pos].value.text;
        size_t i = 0;
        for (; i < sizeof(operators) / sizeof(operators[0]); ++i)
            if (!strcmp(operators[i].name, op)) break;
        if (i == sizeof(operators) / sizeof(operators[0]) || operators[i].prec < min_prec) break;
        ++e->pos;
        uint32_t right = expr_value(e, operators[i].prec + 1,
            evaluate && (i != 0 || !left) && (i != 2 || left));
        if (!evaluate) continue;
        switch (i) {
        case 0: left = left || right; break;
        case 1: left = !!left != !!right; break;
        case 2: left = left && right; break;
        case 3: left |= right; break;
        case 4: left ^= right; break;
        case 5: left &= right; break;
        case 6: left = left == right; break;
        case 7: left = left != right; break;
        case 8: left = signed_value(left) < signed_value(right); break;
        case 9: left = signed_value(left) <= signed_value(right); break;
        case 10: left = signed_value(left) > signed_value(right); break;
        case 11: left = signed_value(left) >= signed_value(right); break;
        case 12:
            if (right >= 32) e->failed = 1;
            else left <<= right;
            break;
        case 13:
            if (right >= 32) e->failed = 1;
            else if (right && left > INT32_MAX) left = (left >> right) | (UINT32_MAX << (32 - right));
            else left >>= right;
            break;
        case 14: left += right; break;
        case 15: left -= right; break;
        case 16: left *= right; break;
        case 17:
        case 18:
            if (!right) e->failed = 1;
            else left = (uint32_t)(i == 17 ? signed_value(left) / signed_value(right) :
                                            signed_value(left) % signed_value(right));
            break;
        }
    }
    return left;
}

static const char *condition_value(preprocessor *p, pp_token *tokens, int n, int *result)
{
    const char *error = expand(p, tokens, &n, 1);
    if (error) return error;
    pp_expr expr = { .tokens = tokens, .count = n };
    *result = expr_value(&expr, 1, 1) != 0;
    return expr.failed || expr.pos != n ? "invalid preprocessor expression" : NULL;
}

static const char *define_macro(preprocessor *p, pp_token *t, int n)
{
    if (!n || t[0].value.kind != TK_ID || builtin_macro(t[0].value.text))
        return "invalid macro name";
    int id = macro_index(p, t[0].value.text);
    if (id < 0) {
        if (p->nmacro == PP_MACROS) return "shader exceeds macro limit";
        id = p->nmacro++;
        strcpy(p->macros[id].name, t[0].value.text);
    }
    char params[PP_PARAMS][40];
    int i = 1, nparam = -1;
    if (i < n && t[i].joined && tok_is(&t[i], TK_OP, "(")) {
        nparam = 0;
        ++i;
        if (i < n && !tok_is(&t[i], TK_OP, ")")) {
            do {
                if (i >= n || nparam == PP_PARAMS || t[i].value.kind != TK_ID)
                    return "invalid macro parameter";
                for (int j = 0; j < nparam; ++j)
                    if (!strcmp(params[j], t[i].value.text)) return "duplicate macro parameter";
                strcpy(params[nparam++], t[i++].value.text);
            } while (i < n && tok_is(&t[i], TK_OP, ",") && ++i);
        }
        if (i >= n || !tok_is(&t[i++], TK_OP, ")")) return "expected ) after macro parameters";
    }
    pp_macro *m = &p->macros[id];
    if (m->defined) {
        if (m->nparam != nparam || m->nbody != n - i) return "macro redefinition";
        for (int j = 0; j < nparam; ++j)
            if (strcmp(m->param[j], params[j])) return "macro redefinition";
        for (int j = 0; j < m->nbody; ++j)
            if (!tok_is(&m->body[j], t[i + j].value.kind, t[i + j].value.text))
                return "macro redefinition";
        return NULL;
    }
    if (i < n) {
        m->body = malloc((size_t)(n - i) * sizeof(*m->body));
        if (!m->body) return "out of memory";
        memcpy(m->body, t + i, (size_t)(n - i) * sizeof(*m->body));
    }
    for (int j = 0; j < nparam; ++j) strcpy(m->param[j], params[j]);
    m->nparam = nparam;
    m->nbody = n - i;
    m->defined = 1;
    return NULL;
}

static const char *handle_directive(preprocessor *p, pp_token *t, int n)
{
    if (!n) { p->allow_version = 0; return NULL; }
    int extension = tok_is(t, TK_ID, "extension");
    if (!tok_is(t, TK_ID, "error") && !tok_is(t, TK_ID, "pragma"))
        for (int i = 0; i < n; ++i)
            if (t[i].too_long && !(extension && i == 1))
                return "directive token exceeds length limit";
    if (tok_is(t, TK_ID, "version")) {
        if (!p->allow_version || n != 2 || !tok_is(t + 1, TK_NUM, "100"))
            return "only GLSL ES 1.00 (#version 100) is supported";
        p->allow_version = 0;
        return NULL;
    }
    p->allow_version = 0;
    int if_kind = tok_is(t, TK_ID, "if") ? 1 : tok_is(t, TK_ID, "ifdef") ? 2 :
                  tok_is(t, TK_ID, "ifndef") ? 3 : 0;
    if (if_kind) {
        if (p->depth == PP_NESTING) return "preprocessor conditional nesting exceeds limit";
        int taken = 0;
        if (p->active) {
            if (if_kind == 1) {
                const char *error = condition_value(p, t + 1, n - 1, &taken);
                if (error) return error;
            } else {
                if (n != 2 || t[1].value.kind != TK_ID) return "expected macro name after conditional";
                taken = is_defined(p, t[1].value.text) == (if_kind == 2);
            }
        }
        p->cond[p->depth++] = (pp_cond){ .parent_active = p->active, .taken = taken };
        p->active = taken;
        return NULL;
    }
    int elif = tok_is(t, TK_ID, "elif");
    int otherwise = tok_is(t, TK_ID, "else");
    int endif = tok_is(t, TK_ID, "endif");
    if (elif || otherwise || endif) {
        if (!p->depth || (!elif && n != 1)) return "invalid preprocessor conditional";
        pp_cond *branch = &p->cond[p->depth - 1];
        if (endif) {
            --p->depth;
            p->active = branch->parent_active;
            return NULL;
        }
        if (branch->has_else) return "conditional after #else";
        branch->has_else = otherwise;
        p->active = 0;
        if (branch->parent_active && !branch->taken) {
            int taken = 1;
            const char *error = elif ? condition_value(p, t + 1, n - 1, &taken) : NULL;
            if (error) return error;
            p->active = branch->taken = taken;
        }
        return NULL;
    }
    if (!p->active) return NULL;
    if (tok_is(t, TK_ID, "define")) return define_macro(p, t + 1, n - 1);
    if (tok_is(t, TK_ID, "undef")) {
        if (n != 2 || t[1].value.kind != TK_ID || builtin_macro(t[1].value.text))
            return "invalid macro name after #undef";
        int id = macro_index(p, t[1].value.text);
        if (id >= 0) {
            free(p->macros[id].body);
            p->macros[id].body = NULL;
            p->macros[id].defined = 0;
        }
        return NULL;
    }
    if (tok_is(t, TK_ID, "line")) {
        int args = n - 1;
        const char *error = expand(p, t + 1, &args, 0);
        if (error) return error;
        if (args < 1 || args > 2 || !int_literal(t[1].value.text, &p->line) ||
            (args == 2 && !int_literal(t[2].value.text, &p->file)))
            return "invalid #line directive";
        return NULL;
    }
    if (tok_is(t, TK_ID, "error")) return "active #error directive";
    if (tok_is(t, TK_ID, "pragma")) return NULL;
    if (extension) {
        if (n != 4 || t[1].value.kind != TK_ID || !tok_is(t + 2, TK_OP, ":"))
            return "invalid #extension directive";
        if (tok_is(t + 3, TK_ID, "require")) return "required shader extension is unsupported";
        if (tok_is(t + 3, TK_ID, "warn") || tok_is(t + 3, TK_ID, "disable") ||
            (tok_is(t + 3, TK_ID, "enable") && !tok_is(t + 1, TK_ID, "all"))) return NULL;
        return "invalid #extension behavior";
    }
    return "unknown GLSL preprocessor directive";
}

static const char *flush_pending(preprocessor *p, toklist *tl)
{
    int n = p->npending;
    const char *error = expand(p, p->pending, &n, 0);
    if (error) return error;
    if (n >= MAX_TOK - tl->n) return "shader exceeds token limit";
    for (int i = 0; i < n; ++i) {
        if (p->pending[i].too_long) return "shader token exceeds length limit";
        token t = p->pending[i].value;
        if (t.kind == TK_NUM && !number(&t)) return "invalid numeric token";
        tl->t[tl->n++] = t;
    }
    p->npending = 0;
    return NULL;
}

static const char *lex(const char *source, toklist *tl)
{
    preprocessor *p = malloc(sizeof(*p));
    if (!p) return "out of memory";
    p->source = source;
    p->last_end = NULL;
    p->error = NULL;
    p->line = 1;
    p->file = 0;
    p->npending = p->nmacro = p->depth = 0;
    p->active = p->allow_version = 1;
    memset(p->macros, 0, sizeof(p->macros));
    tl->n = tl->pos = 0;
    int line_start = 1;
    while (!p->error) {
        pp_token t = scan(p);
        if (p->error || t.value.kind == TK_EOF) break;
        if (t.value.kind == PP_EOL) { line_start = 1; continue; }
        if (line_start && tok_is(&t, TK_OP, "#")) {
            p->error = flush_pending(p, tl);
            if (p->error) break;
            int n = 0;
            while (!p->error) {
                t = scan(p);
                if (t.value.kind == TK_EOF || t.value.kind == PP_EOL) break;
                if (n == MAX_TOK - 1) { p->error = "directive exceeds token limit"; break; }
                p->directive[n++] = t;
            }
            if (!p->error) p->error = handle_directive(p, p->directive, n);
            continue;
        }
        line_start = 0;
        p->allow_version = 0;
        if (p->active) {
            if (p->npending == MAX_TOK - 1) { p->error = "shader exceeds token limit"; break; }
            p->pending[p->npending++] = t;
        }
    }
    if (!p->error) p->error = p->depth ? "unterminated preprocessor conditional" : flush_pending(p, tl);
    const char *error = p->error;
    for (int i = 0; i < p->nmacro; ++i) free(p->macros[i].body);
    free(p);
    tl->t[tl->n] = (token){ .kind = TK_EOF };
    return error;
}

/* ---------------- parser ---------------- */
typedef struct {
    const char *name;
    int alias, type, is_constant, readonly, array_size, scope_depth;
    const glsl_struct *record;
    float *constant_data;
    float value;
} local_symbol;

typedef struct loop_control {
    struct loop_control *outer;
    int breaks, continues;
} loop_control;

typedef struct {
    toklist *tl;
    shader *sh;
    char *err;
    int errlen, failed, fragment, default_float_precision;
    int function, defer_vertex_varying_reads;
    local_symbol symbols[GLSL_MAX_LOCALS];
    int nsymbols, scope_depth, expansion_count, expr_depth, returns;
    loop_control *loop;
    node dummy;
} parser;

static token *pk(parser *p){ return &p->tl->t[p->tl->pos]; }
static token *adv(parser *p){ token *t=&p->tl->t[p->tl->pos]; if(t->kind!=TK_EOF)p->tl->pos++; return t; }
static int  is_op(parser *p, const char *o){ token *t=pk(p); return t->kind==TK_OP && !strcmp(t->text,o); }
static int  is_kw(parser *p, const char *o){ token *t=pk(p); return t->kind==TK_ID && !strcmp(t->text,o); }
static int  eat_op(parser *p, const char *o){ if(is_op(p,o)){adv(p);return 1;} return 0; }

static void perr(parser *p, const char *m)
{
    if (!p->failed && p->err && p->errlen>0) {
        int i=0; const char *s=m; while(*s&&i<p->errlen-1)p->err[i++]=*s++; p->err[i]=0;
    }
    p->failed = 1;
}

static int kw_type(const char *s, int *t)
{
    if(!strcmp(s,"void")){*t=T_VOID;return 1;}
    if(!strcmp(s,"float")){*t=T_FLOAT;return 1;}
    if(!strcmp(s,"vec2")){*t=T_VEC2;return 1;}
    if(!strcmp(s,"vec3")){*t=T_VEC3;return 1;}
    if(!strcmp(s,"vec4")){*t=T_VEC4;return 1;}
    if(!strcmp(s,"mat2")){*t=T_MAT2;return 1;}
    if(!strcmp(s,"mat3")){*t=T_MAT3;return 1;}
    if(!strcmp(s,"mat4")){*t=T_MAT4;return 1;}
    if(!strcmp(s,"sampler2D")){*t=T_SAMPLER2D;return 1;}
    if(!strcmp(s,"samplerCube")){*t=T_SAMPLERCUBE;return 1;}
    if(!strcmp(s,"int")){*t=T_INT;return 1;}
    if(!strcmp(s,"bool")){*t=T_BOOL;return 1;}
    if(!strcmp(s,"ivec2")){*t=T_IVEC2;return 1;}
    if(!strcmp(s,"ivec3")){*t=T_IVEC3;return 1;}
    if(!strcmp(s,"ivec4")){*t=T_IVEC4;return 1;}
    if(!strcmp(s,"bvec2")){*t=T_BVEC2;return 1;}
    if(!strcmp(s,"bvec3")){*t=T_BVEC3;return 1;}
    if(!strcmp(s,"bvec4")){*t=T_BVEC4;return 1;}
    return 0;
}

static int is_precision_qual_name(const char *s)
{
    return !strcmp(s,"lowp") || !strcmp(s,"mediump") || !strcmp(s,"highp");
}

static void parse_precision(parser *p)
{
    adv(p);
    if (pk(p)->kind != TK_ID || !is_precision_qual_name(pk(p)->text)) {
        perr(p, "expected lowp, mediump or highp");
        return;
    }
    adv(p);
    int type;
    if (pk(p)->kind != TK_ID || !kw_type(pk(p)->text, &type) ||
        (type != T_FLOAT && type != T_INT && type != T_SAMPLER2D && type != T_SAMPLERCUBE)) {
        perr(p, "invalid default precision type");
        return;
    }
    adv(p);
    if (!eat_op(p, ";")) perr(p, "expected ; after precision declaration");
    if (type == T_FLOAT) p->default_float_precision = 1;
}

static void check_float_precision(parser *p, int type, int explicit_precision)
{
    if (!explicit_precision && !p->default_float_precision &&
        (type == T_FLOAT || type == T_VEC2 || type == T_VEC3 ||
         type == T_VEC4 || type_matrix_dim(type)))
        perr(p, "fragment floating-point declarations require a precision qualifier");
}

static int is_builtin_fn(const char *s)
{
    static const char *b[] = { "texture2D","texture2DProj","textureCube","dot","length","distance",
        "normalize","cross","mix","clamp","min","max","abs","floor","ceil","fract","sign","sqrt",
        "inversesqrt","mod","step","smoothstep","reflect","pow",
        "sin","cos","tan","exp","log","exp2","log2","radians","degrees",
        "lessThan","lessThanEqual","greaterThan","greaterThanEqual","equal","notEqual","any","all","not",0 };
    for (int i=0;b[i];i++) if(!strcmp(s,b[i])) return 1;
    return 0;
}

static int same_type(glsl_type a, glsl_type b)
{
    return a.type == b.type && a.array_size == b.array_size && a.record == b.record;
}

static int aggregate_type(glsl_type t) { return t.record || t.array_size; }

static int vector_type(int scalar, int count)
{
    if (count < 2 || count > 4) return scalar;
    return (scalar == T_BOOL ? T_BVEC2 : scalar == T_INT ? T_IVEC2 : T_VEC2) + count - 2;
}

static int aggregate_width_valid(parser *p, glsl_type type)
{
    int n = glsl_type_width(type);
    if (n > 0 && n <= GLSL_LOCAL_AGGREGATE_FLOATS) return 1;
    perr(p, "aggregate exceeds scalar execution storage limit");
    return 0;
}

static const glsl_uniform_path *uniform_path(const node *n)
{
    if (n->k == N_UNIFORM_SELECT) return &n->selection->path;
    if (n->k == N_UNIFORM_AGGREGATE) return &n->aggregate->path;
    return NULL;
}

static int calls_are_defined(const shader *sh, const node *n)
{
    if (!n) return 1;
    if (n->k == N_CALL || n->k == N_STRUCT_CONSTRUCT) {
        int type;
        if (n->k == N_CALL) {
            if (n->function ? sh->funcs[n->function - 1].body_pos < 0 :
                !kw_type(n->name, &type) && !is_builtin_fn(n->name)) return 0;
        }
        for (int i = 0; i < n->nargs; ++i)
            if (!calls_are_defined(sh, n->args[i])) return 0;
    }
    const glsl_uniform_path *path = uniform_path(n);
    for (int i = 0; path && i < path->nindex; ++i)
        if (!calls_are_defined(sh, path->indices[i])) return 0;
    return calls_are_defined(sh, n->a) && calls_are_defined(sh, n->b) && calls_are_defined(sh, n->c);
}

static unsigned called_functions(const node *n)
{
    if (!n) return 0;
    unsigned calls = n->function ? 1u << (n->function - 1) : 0;
    for (int i = 0; i < n->nargs; ++i) calls |= called_functions(n->args[i]);
    const glsl_uniform_path *path = uniform_path(n);
    for (int i = 0; path && i < path->nindex; ++i)
        calls |= called_functions(path->indices[i]);
    return calls | called_functions(n->a) | called_functions(n->b) | called_functions(n->c);
}

static int is_constant_expression(const node *n)
{
    if (!n) return 0;
    switch (n->k) {
    case N_NUM: return 1;
    case N_VAR: return n->constant_data != NULL;
    case N_SWZ: case N_FIELD: case N_NEG: case N_NOT:
        return is_constant_expression(n->a);
    case N_INDEX:
        return !n->b && is_constant_expression(n->a);
    case N_BIN: case N_CMP: case N_COMMA:
        return is_constant_expression(n->a) && is_constant_expression(n->b);
    case N_TERN:
        return is_constant_expression(n->a) && is_constant_expression(n->b) && is_constant_expression(n->c);
    case N_CALL: case N_STRUCT_CONSTRUCT:
        if (n->function || !strncmp(n->name, "texture", 7)) return 0;
        for (int i = 0; i < n->nargs; ++i)
            if (!is_constant_expression(n->args[i])) return 0;
        return 1;
    default: return 0;
    }
}

static node *new_node(parser *p, int k){
    node *n = arena_alloc(&p->sh->ast_arena, sizeof(node));
    if (!n) {
        perr(p, "out of memory");
        return &p->dummy;
    }
    n->k = k;
    return n;
}

static const local_symbol *find_local(const parser *p, const char *name)
{
    for (int i = p->nsymbols - 1; i >= 0; --i)
        if (!strcmp(p->symbols[i].name, name)) return &p->symbols[i];
    return NULL;
}

static void assign_name(char dest[40], const char *name, const local_symbol *symbol)
{
    if (symbol && symbol->alias >= 0)
        snprintf(dest, 40, "$%d", symbol->alias);
    else
        strcpy(dest, name);
}

static node *constant_node(parser *p, float value, int type)
{
    node *n = new_node(p, N_NUM);
    n->num = value;
    n->op = type;
    n->value_type.type = type;
    return n;
}

static int builtin_limit(const char *name, int *value)
{
    static const struct { const char *name; int value; } limits[] = {
        { "gl_MaxVertexAttribs", GLSL_MAX_ATTRIBS },
        { "gl_MaxVertexUniformVectors", GLSL_MAX_UNIFORM_VECTORS },
        { "gl_MaxVaryingVectors", GLSL_MAX_VARYING_FLOATS / 4 },
        { "gl_MaxVertexTextureImageUnits", 0 },
        { "gl_MaxCombinedTextureImageUnits", GLSL_MAX_SAMPLERS },
        { "gl_MaxTextureImageUnits", GLSL_MAX_SAMPLERS },
        { "gl_MaxFragmentUniformVectors", GLSL_MAX_UNIFORM_VECTORS },
        { "gl_MaxDrawBuffers", 1 }
    };
    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); ++i) {
        if (strcmp(name, limits[i].name)) continue;
        *value = limits[i].value;
        return 1;
    }
    return 0;
}

static int const_value(node *n, float *value, int *type)
{
    if (!n || n->value_type.array_size || (n->value_type.type != T_INT &&
        n->value_type.type != T_FLOAT && n->value_type.type != T_BOOL)) return 0;
    *type = n->value_type.type;
    if (n->k == N_NUM) {
        *value = n->num;
        return 1;
    }
    return is_constant_expression(n) && glsl_eval_constant(n, value);
}

static float *cache_constant(parser *p, node *expression)
{
    int width = glsl_type_width(expression->value_type);
    float *values = width > 0 ? arena_alloc(&p->sh->ast_arena, (size_t)width * sizeof(*values)) : NULL;
    if (!values || !glsl_eval_constant(expression, values)) {
        perr(p, "constant expression exceeds evaluation limits");
        return NULL;
    }
    return values;
}

static node *parse_expr(parser *p);
static node *parse_assignment(parser *p);

static int parse_index_expression(parser *p, int dynamic_allowed, int *element, node **dynamic)
{
    float value;
    int type;
    node *expr = parse_expr(p);
    if (p->failed) return 0;
    *dynamic = NULL;
    if (const_value(expr, &value, &type)) {
        if (type != T_INT || !(value >= 0.f && value < 2147483648.f)) {
            perr(p, "expected nonnegative integer array index");
            return 0;
        }
        *element = (int)value;
    } else if (dynamic_allowed && expr->value_type.type == T_INT && !aggregate_type(expr->value_type)) {
        *dynamic = expr;
        *element = -1;
    } else {
        perr(p, "expected constant integer array index");
        return 0;
    }
    if (!eat_op(p, "]")) { perr(p, "expected ]"); return 0; }
    return 1;
}

static int parse_array_size(parser *p)
{
    if (!eat_op(p, "[")) return 0;
    node *size = parse_assignment(p);
    float value;
    int type;
    if (!const_value(size, &value, &type) || type != T_INT || !(value > 0.f && value < 2147483648.f)) {
        perr(p, "array size must be a positive constant integer");
        return 0;
    }
    if (!eat_op(p, "]")) perr(p, "expected ] after array size");
    return (int)value;
}

static glsl_struct *find_struct(const parser *p, const char *name)
{
    for (glsl_struct *s = p->sh->structs; s; s = s->next)
        if (s->declared_at <= p->tl->pos && *name && !strcmp(name, s->name)) return s;
    return NULL;
}

static glvar *visible_global(const parser *p, const char *name)
{
    glvar *var = find_global(p->sh, name);
    return var && var->declared_at <= p->tl->pos ? var : NULL;
}

static int global_function_name(const parser *p, const char *name)
{
    for (int i = 0; i < p->sh->nfuncs; ++i)
        if (p->sh->funcs[i].declared_at <= p->tl->pos && !strcmp(name, p->sh->funcs[i].name)) return 1;
    return 0;
}

static glsl_struct_field *find_field(const glsl_struct *s, const char *name)
{
    for (glsl_struct_field *f = s->fields; f; f = f->next)
        if (!strcmp(name, f->name)) return f;
    return NULL;
}

static glsl_struct *visible_struct(const parser *p, const char *name)
{
    glsl_struct *record = find_struct(p, name);
    const local_symbol *local = find_local(p, name);
    if (record && local && local->scope_depth >= record->scope_depth) return NULL;
    return record;
}

static int parse_named_type(parser *p, int *type, glsl_struct **record)
{
    *record = NULL;
    if (pk(p)->kind != TK_ID) return 0;
    if (kw_type(pk(p)->text, type)) { adv(p); return 1; }
    *record = visible_struct(p, pk(p)->text);
    if (!*record) return 0;
    *type = T_STRUCT;
    adv(p);
    return 1;
}

static glsl_struct *parse_struct(parser *p)
{
    const char *name = pk(p)->kind == TK_ID ? adv(p)->text : "";
    const glsl_struct *existing = find_struct(p, name);
    if (existing && existing->scope_depth == p->scope_depth) {
        perr(p, "duplicate struct declaration");
        return NULL;
    }
    const local_symbol *local = find_local(p, name);
    if (*name && ((local && local->scope_depth == p->scope_depth) ||
        (!p->scope_depth && (visible_global(p, name) || global_function_name(p, name))))) {
        perr(p, "struct name conflicts with an existing declaration");
        return NULL;
    }
    if (!eat_op(p, "{")) { perr(p, "expected { after struct"); return NULL; }
    glsl_struct *record = arena_alloc(&p->sh->ast_arena, sizeof(*record));
    if (!record) { perr(p, "out of memory"); return NULL; }
    strcpy(record->name, name);
    record->depth = 1;
    record->scope_depth = p->scope_depth;
    glsl_struct_field **tail = &record->fields;
    while (!is_op(p, "}") && !p->failed) {
        int precision = pk(p)->kind == TK_ID && is_precision_qual_name(pk(p)->text);
        if (precision) adv(p);
        int type;
        glsl_struct *child;
        if (!parse_named_type(p, &type, &child) || type == T_VOID) {
            perr(p, "expected a struct field type");
            return NULL;
        }
        if (child && child->depth >= record->depth) record->depth = child->depth + 1;
        if (record->depth > GLSL_MAX_STRUCT_DEPTH) { perr(p, "struct nesting exceeds limit"); return NULL; }
        check_float_precision(p, type, precision);
        if (p->failed) return NULL;
        do {
            const token *field = pk(p);
            if (field->kind != TK_ID) { perr(p, "expected struct field name"); return NULL; }
            adv(p);
            if (find_field(record, field->text)) { perr(p, "duplicate struct field"); return NULL; }
            int count = parse_array_size(p);
            if (p->failed) return NULL;
            glsl_struct_field *member = arena_alloc(&p->sh->ast_arena, sizeof(*member));
            if (!member) { perr(p, "out of memory"); return NULL; }
            strcpy(member->name, field->text);
            member->type = type;
            member->array_size = count;
            member->record = child;
            glsl_type field_type = { type, count, child };
            member->offset = record->width;
            int width = glsl_type_width(field_type);
            record->width = width < 0 || record->width < 0 || width > INT_MAX - record->width ?
                -1 : record->width + width;
            record->flags |= glsl_type_flags(field_type);
            *tail = member;
            tail = &member->next;
        } while (eat_op(p, ","));
        if (!eat_op(p, ";")) { perr(p, "expected ; after struct field"); return NULL; }
    }
    if (!eat_op(p, "}") || !record->fields) { perr(p, "expected nonempty struct definition"); return NULL; }
    record->declared_at = p->tl->pos;
    record->next = p->sh->structs;
    p->sh->structs = record;
    return record;
}

static glsl_uniform_member *intern_uniform_member(parser *p, const char *path, int type, int count)
{
    glsl_uniform_member *member = p->sh->members;
    while (member && strcmp(member->name, path)) member = member->next;
    if (member) return member;
    member = arena_alloc(&p->sh->ast_arena, sizeof(*member));
    if (!member) { perr(p, "out of memory"); return NULL; }
    strcpy(member->name, path);
    member->type = type;
    member->array_size = count;
    member->slot = -1;
    member->next = p->sh->members;
    p->sh->members = member;
    return member;
}

static int append_member_index(parser *p, char *path, size_t *used, int index)
{
    size_t room = GLSL_UNIFORM_NAME_BYTES - *used;
    int n = snprintf(path + *used, room, "[%d]", index);
    if (n < 0 || (size_t)n >= room) {
        perr(p, "uniform member name exceeds limit");
        return 0;
    }
    *used += (size_t)n;
    return 1;
}

static int append_member_field(parser *p, char *path, size_t *used, const char *name)
{
    size_t n = strlen(name);
    if (n + 2 > GLSL_UNIFORM_NAME_BYTES - *used) {
        perr(p, "uniform member name exceeds limit");
        return 0;
    }
    path[(*used)++] = '.';
    memcpy(path + *used, name, n + 1);
    *used += n;
    return 1;
}

static void collect_uniform_leaves(parser *p, glsl_uniform_leaf **head,
                                   char *path, size_t used, glsl_type type, int offset)
{
    if (!type.record) {
        glsl_uniform_leaf *leaf = arena_alloc(&p->sh->ast_arena, sizeof(*leaf));
        if (!leaf) { perr(p, "out of memory"); return; }
        leaf->member = intern_uniform_member(p, path, type.type, type.array_size);
        leaf->offset = offset;
        leaf->next = *head;
        *head = leaf;
        return;
    }
    if (type.array_size) {
        int count = type.array_size;
        type.array_size = 0;
        for (int i = 0; i < count && !p->failed; ++i) {
            size_t next = used;
            if (append_member_index(p, path, &next, i))
                collect_uniform_leaves(p, head, path, next, type, offset + i * type.record->width);
            path[used] = '\0';
        }
        return;
    }
    for (const glsl_struct_field *field = type.record->fields; field && !p->failed; field = field->next) {
        size_t next = used;
        if (append_member_field(p, path, &next, field->name))
            collect_uniform_leaves(p, head, path, next,
                (glsl_type){ field->type, field->array_size, field->record }, offset + field->offset);
        path[used] = '\0';
    }
}

static size_t qualify_uniform_path(parser *p, const char *pattern, const glsl_uniform_path *path,
                                   int ordinal, char name[GLSL_UNIFORM_NAME_BYTES])
{
    int coords[GLSL_MAX_STRUCT_DEPTH];
    for (int i = path->nindex - 1; i >= 0; --i) {
        coords[i] = ordinal % path->bound[i];
        ordinal /= path->bound[i];
    }
    size_t used = 0;
    int selector = 0;
    for (const char *ch = pattern; *ch; ++ch) {
        if (*ch == '@') {
            if (!append_member_index(p, name, &used, coords[selector++])) return 0;
        } else {
            if (used + 1 >= GLSL_UNIFORM_NAME_BYTES) {
                perr(p, "uniform member name exceeds limit");
                return 0;
            }
            name[used++] = *ch;
        }
    }
    name[used] = '\0';
    return used;
}

static node *parse_uniform_member(parser *p, const glvar *var)
{
    if (var->qual != Q_UNIFORM) {
        perr(p, "only uniform struct values are supported");
        return &p->dummy;
    }
    char path[GLSL_UNIFORM_NAME_BYTES];
    strcpy(path, var->name);
    size_t used = strlen(path);
    const glsl_struct *record = var->record;
    int count = var->arr;
    int type = T_STRUCT;
    glsl_uniform_path selection_path = {0};
    int combinations = 1;
    while (record && !p->failed) {
        if (count && eat_op(p, "[")) {
            int element;
            node *dynamic;
            if (!parse_index_expression(p, !p->fragment, &element, &dynamic)) break;
            if (dynamic) {
                if (count > (4 * GLSL_MAX_UNIFORM_VECTORS) / combinations) {
                    perr(p, "dynamic struct uniform selection exceeds budget");
                    break;
                }
                if (used + 1 >= sizeof(path)) { perr(p, "uniform member name exceeds limit"); break; }
                selection_path.indices[selection_path.nindex] = dynamic;
                selection_path.bound[selection_path.nindex++] = count;
                combinations *= count;
                path[used++] = '@';
                path[used] = '\0';
            } else {
                if (element >= count) { perr(p, "uniform struct array index out of range"); break; }
                if (!append_member_index(p, path, &used, element)) break;
            }
            count = 0;
        }
        if (!eat_op(p, ".")) {
            glsl_type whole = { T_STRUCT, count, record };
            if (!aggregate_width_valid(p, whole)) break;
            if (selection_path.nindex && (glsl_type_flags(whole) & GLSL_CONTAINS_SAMPLER)) {
                perr(p, "sampler indices must be constant");
                break;
            }
            if (combinations > GLSL_LOCAL_AGGREGATE_FLOATS / glsl_type_width(whole)) {
                perr(p, "dynamic uniform struct selection exceeds budget");
                break;
            }
            glsl_uniform_aggregate *aggregate = arena_alloc(&p->sh->ast_arena, sizeof(*aggregate) +
                (size_t)combinations * sizeof(aggregate->leaves[0]));
            if (!aggregate) { perr(p, "out of memory"); break; }
            aggregate->path = selection_path;
            for (int i = 0; i < combinations && !p->failed; ++i) {
                char qualified[GLSL_UNIFORM_NAME_BYTES];
                size_t length = qualify_uniform_path(p, path, &selection_path, i, qualified);
                glsl_uniform_leaf *leaves = NULL;
                if (length) collect_uniform_leaves(p, &leaves, qualified, length, whole, 0);
                aggregate->leaves[i] = leaves;
            }
            node *n = new_node(p, N_UNIFORM_AGGREGATE);
            n->aggregate = aggregate;
            n->value_type = whole;
            n->readonly = 1;
            p->sh->aggregate_layout = 1;
            return n;
        }
        if (count || pk(p)->kind != TK_ID) {
            perr(p, "expected a uniform member name");
            break;
        }
        const glsl_struct_field *field = find_field(record, adv(p)->text);
        if (!field) { perr(p, "uniform struct has no such member"); break; }
        if (!append_member_field(p, path, &used, field->name)) break;
        record = field->record;
        count = field->array_size;
        type = field->type;
    }
    if (p->failed) return &p->dummy;
    if (!selection_path.nindex) {
        node *n = new_node(p, N_UNIFORM_MEMBER);
        n->member = intern_uniform_member(p, path, type, count);
        n->value_type = (glsl_type){ type, count, NULL };
        n->readonly = 1;
        return n;
    }
    if (type == T_SAMPLER2D || type == T_SAMPLERCUBE) {
        perr(p, "sampler indices must be constant");
        return &p->dummy;
    }
    glsl_uniform_select *selection = arena_alloc(&p->sh->ast_arena, sizeof(*selection) +
        (size_t)combinations * sizeof(selection->members[0]));
    if (!selection) { perr(p, "out of memory"); return &p->dummy; }
    selection->path = selection_path;
    for (int i = 0; i < combinations && !p->failed; ++i) {
        char qualified[GLSL_UNIFORM_NAME_BYTES];
        if (qualify_uniform_path(p, path, &selection_path, i, qualified))
            selection->members[i] = intern_uniform_member(p, qualified, type, count);
    }
    node *n = new_node(p, N_UNIFORM_SELECT);
    n->selection = selection;
    n->value_type = (glsl_type){ type, count, NULL };
    n->readonly = 1;
    return n;
}

static int swizzle(const char *s, int out[4])
{
    static const char sets[][5] = { "xyzw", "rgba", "stpq" };
    int count = (int)strlen(s);
    if (count < 1 || count > 4) return -1;
    for (size_t group = 0; group < sizeof(sets) / sizeof(sets[0]); ++group) {
        int i = 0;
        for (; i < count; ++i) {
            int component = 0;
            while (component < 4 && sets[group][component] != s[i]) ++component;
            if (component == 4) break;
            out[i] = component;
        }
        if (i == count) return count;
    }
    return -1;
}

static int writable_lvalue(parser *p, const node *n, int read)
{
    if (!n || n->readonly) return 0;
    if (n->k == N_VAR) {
        glvar *global = find_global(p->sh, n->name);
        if (global) global->use |= GLSL_WRITE | (read ? GLSL_READ : 0);
        return 1;
    }
    if (n->k == N_SWZ) {
        int mask = 0;
        for (int i = 0; i < n->swzn; ++i) {
            int bit = 1 << n->swz[i];
            if (mask & bit) return 0;
            mask |= bit;
        }
    }
    return (n->k == N_FIELD || n->k == N_INDEX || n->k == N_SWZ) &&
        writable_lvalue(p, n->a, read);
}

static int arithmetic_type(glsl_type type)
{
    if (type.type == T_VOID || aggregate_type(type) || glsl_type_flags(type)) return 0;
    int base = type_scalar(type.type);
    return base == T_INT || base == T_FLOAT;
}

static node *update_node(parser *p, node *target, int op, int postfix)
{
    node *update = new_node(p, N_UPDATE);
    update->a = target;
    update->op = op;
    update->num = (float)postfix;
    update->value_type = target->value_type;
    if (!arithmetic_type(target->value_type) || !writable_lvalue(p, target, 1))
        perr(p, "increment or decrement requires a writable numeric value");
    return update;
}

static int valid_numeric_constructor(const node *n, int type)
{
    if (type == T_VOID || type == T_SAMPLER2D || type == T_SAMPLERCUBE || !n->nargs) return 0;
    int capacity = type_comp(type);
    int used = 0;
    for (int i = 0; i < n->nargs; ++i) {
        glsl_type arg = n->args[i]->value_type;
        if (arg.type == T_VOID || glsl_type_flags(arg) || aggregate_type(arg) || used >= capacity)
            return 0;
        if (n->nargs == 1 && (type_comp(arg.type) == 1 || capacity == 1 ||
            (type_matrix_dim(type) && type_matrix_dim(arg.type)))) return 1;
        if (type_matrix_dim(type) && type_matrix_dim(arg.type)) return 0;
        used += type_comp(arg.type);
    }
    return used >= capacity;
}

static int builtin_arity_matches(const char *name, int count)
{
    if (!strncmp(name, "texture", 7)) return count == 2 || count == 3;
    static const char *const two[] = { "dot", "distance", "cross", "min", "max", "mod", "step",
        "reflect", "pow", "lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual", "equal", "notEqual" };
    for (size_t i = 0; i < sizeof(two) / sizeof(two[0]); ++i)
        if (!strcmp(name, two[i])) return count == 2;
    if (!strcmp(name, "mix") || !strcmp(name, "clamp") || !strcmp(name, "smoothstep"))
        return count == 3;
    return count == 1;
}

static void finish_call(parser *p, node *n)
{
    int type;
    if (kw_type(n->name, &type)) {
        n->value_type.type = type;
        if (!valid_numeric_constructor(n, type)) perr(p, "invalid numeric constructor arguments");
        return;
    }
    const glsl_struct *record = visible_struct(p, n->name);
    if (record) {
        glsl_type result = { T_STRUCT, 0, record };
        if (record->flags) { perr(p, "struct constructor cannot contain arrays or samplers"); return; }
        if (!aggregate_width_valid(p, result)) return;
        const glsl_struct_field *field = record->fields;
        for (int i = 0; i < n->nargs; ++i) {
            if (!field || !same_type(n->args[i]->value_type,
                    (glsl_type){ field->type, field->array_size, field->record })) {
                perr(p, "struct constructor argument type mismatch");
                return;
            }
            field = field->next;
        }
        if (field) { perr(p, "missing struct constructor argument"); return; }
        n->k = N_STRUCT_CONSTRUCT;
        n->value_type = result;
        p->sh->aggregate_layout = 1;
        return;
    }
    if (find_local(p, n->name) || visible_global(p, n->name)) {
        perr(p, "variable name is not callable");
        return;
    }
    for (int f = 0; f < p->sh->nfuncs; ++f) {
        const func_def *fn = &p->sh->funcs[f];
        if (fn->declared_at > p->tl->pos || strcmp(fn->name, n->name) || fn->nparam != n->nargs) continue;
        int i = 0;
        for (; i < n->nargs; ++i)
            if (!same_type(fn->params[i].type, n->args[i]->value_type)) break;
        if (i != n->nargs) continue;
        for (i = 0; i < n->nargs; ++i) {
            int mode = fn->params[i].mode;
            if (mode != GLSL_PARAM_IN && !writable_lvalue(p, n->args[i], mode == GLSL_PARAM_INOUT))
                perr(p, "out and inout arguments require writable lvalues");
        }
        n->value_type = fn->result;
        n->function = f + 1;
        return;
    }
    if (is_builtin_fn(n->name)) {
        const char *name = n->name;
        if (!builtin_arity_matches(name, n->nargs)) { perr(p, "invalid built-in argument count"); return; }
        for (int i = 0; i < n->nargs; ++i)
            if (aggregate_type(n->args[i]->value_type)) perr(p, "invalid built-in argument");
        if (!strncmp(name, "texture", 7)) type = T_VEC4;
        else if (!strcmp(name, "length") || !strcmp(name, "distance") || !strcmp(name, "dot"))
            type = T_FLOAT;
        else if (!strcmp(name, "any") || !strcmp(name, "all")) type = T_BOOL;
        else if (!strcmp(name, "cross")) type = T_VEC3;
        else if (n->nargs) {
            int arg = !strcmp(name, "step") && n->nargs > 1 ? 1 :
                !strcmp(name, "smoothstep") && n->nargs > 2 ? 2 : 0;
            type = n->args[arg]->value_type.type;
            if (!strncmp(name, "lessThan", 8) || !strncmp(name, "greaterThan", 11) ||
                !strcmp(name, "equal") || !strcmp(name, "notEqual"))
                type = vector_type(T_BOOL, type_comp(type));
        } else type = T_VOID;
        n->value_type.type = type;
        return;
    }
    perr(p, "no matching shader function");
}

static node *parse_primary(parser *p)
{
    token *t = pk(p);
    if (t->kind == TK_NUM) {
        adv(p);
        int type = T_INT;
        if (!(t->text[0] == '0' && (t->text[1] == 'x' || t->text[1] == 'X')))
            for (const char *c = t->text; *c; ++c)
                if (*c == '.' || *c == 'e' || *c == 'E') { type = T_FLOAT; break; }
        return constant_node(p, t->num, type);
    }
    if (eat_op(p,"(")) { node *n=parse_expr(p); if(!eat_op(p,")")) perr(p,"expected )"); return n; }
    if (t->kind==TK_ID) {
        char nm[40]; int i=0; while(t->text[i]&&i<39){nm[i]=t->text[i];i++;} nm[i]=0; adv(p);
        if (is_op(p,"(")) {
            adv(p);
            node *n = new_node(p, N_CALL);
            strcpy(n->name, nm);
            int capacity = (int)(sizeof(n->inline_args) / sizeof(n->inline_args[0]));
            const glsl_struct *record = visible_struct(p, nm);
            int type;
            if (record) {
                if (!aggregate_width_valid(p, (glsl_type){T_STRUCT, 0, record})) return &p->dummy;
                capacity = 0;
                for (const glsl_struct_field *field = record->fields; field; field = field->next) ++capacity;
            } else if (kw_type(nm, &type) && type_matrix_dim(type)) {
                capacity = type_comp(type);
            }
            n->args = capacity <= (int)(sizeof(n->inline_args) / sizeof(n->inline_args[0])) ? n->inline_args :
                arena_alloc(&p->sh->ast_arena, (size_t)capacity * sizeof(n->args[0]));
            if (!n->args) { perr(p, "out of memory"); return &p->dummy; }
            if (!is_op(p,")")) {
                do {
                    if (n->nargs == capacity) { perr(p, "too many call arguments"); break; }
                    n->args[n->nargs++] = parse_assignment(p);
                } while (!p->failed && eat_op(p,","));
            }
            if (!eat_op(p,")")) perr(p,"expected ) in call");
            if (!p->failed) finish_call(p, n);
            return n;
        }
        if (!strcmp(nm, "true") || !strcmp(nm, "false"))
            return constant_node(p, !strcmp(nm, "true"), T_BOOL);
        int limit;
        if (!strncmp(nm, "gl_Max", 6) && builtin_limit(nm, &limit))
            return constant_node(p, (float)limit, T_INT);
        const local_symbol *local = find_local(p, nm);
        if (visible_struct(p, nm)) {
            perr(p, "structure type name used as a value");
            return &p->dummy;
        }
        if (local && local->is_constant) return constant_node(p, local->value, local->type);
        glvar *global = local ? NULL : visible_global(p, nm);
        if (!local) {
            if (global && global->has_constant)
                return constant_node(p, global->constant, global->type);
            if (global && !(p->defer_vertex_varying_reads && global->qual == Q_VARYING))
                global->use |= GLSL_READ;
            if (global && global->record && global->qual == Q_UNIFORM) return parse_uniform_member(p, global);
            else if (p->fragment && !strcmp(nm, "gl_FragCoord"))
                p->sh->frag_builtins |= GLSL_USE_FRAGCOORD;
            else if (p->fragment && !strcmp(nm, "gl_PointCoord"))
                p->sh->frag_builtins |= GLSL_USE_POINTCOORD;
            else if (p->fragment && !strcmp(nm, "gl_FrontFacing"))
                p->sh->frag_builtins |= GLSL_USE_FRONTFACING;
        }
        node *n = new_node(p, N_VAR);
        assign_name(n->name, nm, local);
        if (local) {
            n->value_type = (glsl_type){ local->type, local->array_size, local->record };
            n->readonly = local->readonly;
            n->constant_data = local->constant_data;
        } else if (global) {
            n->value_type = (glsl_type){ global->type, global->arr, global->record };
            n->readonly = global->qual == Q_CONST || global->qual == Q_UNIFORM ||
                global->qual == Q_ATTRIB || (p->fragment && global->qual == Q_VARYING);
            n->constant_data = global->constant_data;
        } else if (!strcmp(nm, "gl_Position") || !strcmp(nm, "gl_FragColor") || !strcmp(nm, "gl_FragCoord")) {
            n->value_type.type = T_VEC4;
            n->readonly = !strcmp(nm, "gl_FragCoord");
        } else if (!strcmp(nm, "gl_PointCoord")) {
            n->value_type.type = T_VEC2;
            n->readonly = 1;
        } else if (!strcmp(nm, "gl_PointSize")) n->value_type.type = T_FLOAT;
        else if (!strcmp(nm, "gl_FrontFacing")) {
            n->value_type.type = T_BOOL;
            n->readonly = 1;
        } else {
            perr(p, "undefined shader identifier");
        }
        return n;
    }
    perr(p,"unexpected token in expression"); adv(p);
    return new_node(p, N_NUM);
}

static node *parse_postfix(parser *p)
{
    node *n=parse_primary(p);
    while (!p->failed) {
        if (is_op(p,"[")) {
            adv(p);
            const glsl_uniform_member *member = n->k == N_UNIFORM_MEMBER ? n->member :
                n->k == N_UNIFORM_SELECT ? n->selection->members[0] : NULL;
            const glvar *global = n->k == N_VAR ? find_global(p->sh, n->name) : NULL;
            int uniform_array = member ? member->array_size : global && global->qual == Q_UNIFORM ? global->arr : 0;
            int type = member ? member->type : global ? global->type : T_VOID;
            glsl_type base = n->value_type;
            int matrix = type_matrix_dim(base.type);
            int bound = base.array_size ? base.array_size : matrix ? matrix : type_comp(base.type);
            if (!base.array_size && (base.record || bound <= 1 || glsl_type_flags(base))) {
                perr(p, "index requires an array, vector or matrix");
                break;
            }
            int ix;
            node *dynamic;
            int dynamic_allowed = uniform_array ? !p->fragment && type != T_SAMPLER2D && type != T_SAMPLERCUBE :
                (base.array_size || bound > 1) && !(global && global->qual == Q_VARYING && base.array_size);
            int ok = parse_index_expression(p, dynamic_allowed, &ix, &dynamic);
            if (!ok) break;
            if (!dynamic && base.type != T_VOID && ix >= bound) {
                perr(p, "index out of range");
                break;
            }
            node *q=new_node(p, N_INDEX); q->a=n; q->op=ix; q->b=dynamic;
            q->value_type = base.array_size ? (glsl_type){base.type, 0, base.record} :
                (glsl_type){matrix ? vector_type(T_FLOAT, matrix) : type_scalar(base.type), 0, NULL};
            q->readonly = n->readonly;
            n=q; continue;
        }
        if (is_op(p,".")) {
            adv(p); token *t=pk(p);
            if (t->kind!=TK_ID) { perr(p,"expected swizzle"); break; }
            if (n->value_type.record) {
                const glsl_struct_field *field = n->value_type.array_size ? NULL :
                    find_field(n->value_type.record, t->text);
                if (!field) { perr(p, "struct has no such member"); break; }
                adv(p);
                node *s = new_node(p, N_FIELD);
                s->a = n;
                s->op = field->offset;
                s->value_type = (glsl_type){ field->type, field->array_size, field->record };
                s->readonly = n->readonly;
                n = s;
                continue;
            }
            if (n->value_type.array_size) { perr(p, "array needs an element index"); break; }
            int sw[4]; int sn=swizzle(t->text,sw);
            if (sn<0) { perr(p,"bad swizzle"); break; }
            int width = type_comp(n->value_type.type);
            if (width <= 1 || type_matrix_dim(n->value_type.type)) {
                perr(p, "swizzle requires a vector");
                break;
            }
            for (int i = 0; i < sn; ++i)
                if (n->value_type.type != T_VOID && sw[i] >= width)
                    perr(p, "swizzle component outside vector width");
            adv(p);
            node *s=new_node(p, N_SWZ); s->a=n; s->swzn=sn; for(int i=0;i<sn;i++)s->swz[i]=sw[i];
            s->value_type.type = vector_type(type_scalar(n->value_type.type), sn);
            s->readonly = n->readonly;
            n=s; continue;
        }
        break;
    }
    if (!p->failed && (is_op(p, "++") || is_op(p, "--")))
        n = update_node(p, n, adv(p)->text[0], 1);
    return n;
}

static node *parse_unary(parser *p)
{
    if (is_op(p, "++") || is_op(p, "--")) {
        int op = adv(p)->text[0];
        return update_node(p, parse_unary(p), op, 0);
    }
    int op = eat_op(p, "-") ? N_NEG : eat_op(p, "!") ? N_NOT : eat_op(p, "+") ? N_NUM : -1;
    if (op >= 0) {
        node *a = parse_unary(p);
        if ((op == N_NOT && !same_type(a->value_type, (glsl_type){T_BOOL, 0, NULL})) ||
            (op != N_NOT && !arithmetic_type(a->value_type)))
            perr(p, "invalid unary operator operand");
        if (op == N_NUM) { a->readonly = 1; return a; }
        node *n = new_node(p, op);
        n->a = a;
        n->value_type = op == N_NOT ? (glsl_type){T_BOOL, 0, NULL} : a->value_type;
        return n;
    }
    return parse_postfix(p);
}

static node *binary_node(parser *p, int kind, int op, node *a, node *b)
{
    node *n = new_node(p, kind);
    n->op = op;
    n->a = a;
    n->b = b;
    glsl_type left = a->value_type, right = b->value_type;
    int matching = same_type(left, right);
    if (kind == N_CMP) {
        if (op == 'E' || op == 'N') {
            if (!matching || glsl_type_flags(left) || left.type == T_VOID)
                perr(p, "equality requires matching types without arrays or samplers");
        } else if (op == 'A' || op == 'X' || op == 'O') {
            if (!matching || !same_type(left, (glsl_type){T_BOOL, 0, NULL}))
                perr(p, "logical operator requires scalar boolean operands");
        } else if (!matching || left.array_size || (left.type != T_FLOAT && left.type != T_INT)) {
            perr(p, "relational operator requires matching scalar numeric operands");
        }
        n->value_type.type = T_BOOL;
        return n;
    }
    int lmat = type_matrix_dim(left.type), rmat = type_matrix_dim(right.type);
    int lwidth = type_comp(left.type), rwidth = type_comp(right.type);
    if (!arithmetic_type(left) || !arithmetic_type(right) || type_scalar(left.type) != type_scalar(right.type)) {
        perr(p, "arithmetic requires compatible numeric operands");
    } else if (op == '*' && lmat && rwidth == lmat) {
        n->value_type = right;
    } else if (op == '*' && rmat && lwidth == rmat) {
        n->value_type = left;
    } else if (matching || rwidth == 1) {
        n->value_type = left;
    } else if (lwidth == 1) {
        n->value_type = right;
    } else {
        perr(p, "arithmetic requires compatible vector or matrix dimensions");
    }
    return n;
}

static node *parse_mul(parser *p)
{
    node *n=parse_unary(p);
    while (is_op(p,"*")||is_op(p,"/")) { int o=pk(p)->text[0]; adv(p); node *r=parse_unary(p);
        n=binary_node(p, N_BIN, o, n, r); }
    return n;
}
static node *parse_add(parser *p)
{
    node *n=parse_mul(p);
    while (is_op(p,"+")||is_op(p,"-")) { int o=pk(p)->text[0]; adv(p); node *r=parse_mul(p);
        n=binary_node(p, N_BIN, o, n, r); }
    return n;
}
static node *parse_rel(parser *p)
{
    node *n=parse_add(p);
    for (;;) {
        int o=0;
        if(is_op(p,"<"))o='<'; else if(is_op(p,">"))o='>'; else if(is_op(p,"<="))o='L';
        else if(is_op(p,">="))o='G';
        if(!o) break; adv(p); node *r=parse_add(p);
        n=binary_node(p, N_CMP, o, n, r);
    }
    return n;
}
static node *parse_equality(parser *p)
{
    node *n = parse_rel(p);
    while (!p->failed && (is_op(p, "==") || is_op(p, "!="))) {
        int op = adv(p)->text[0] == '=' ? 'E' : 'N';
        n = binary_node(p, N_CMP, op, n, parse_rel(p));
    }
    return n;
}

static node *parse_logand(parser *p)
{
    node *n = parse_equality(p);
    while (!p->failed && eat_op(p, "&&"))
        n = binary_node(p, N_CMP, 'A', n, parse_equality(p));
    return n;
}

static node *parse_logxor(parser *p)
{
    node *n = parse_logand(p);
    while (!p->failed && eat_op(p, "^^"))
        n = binary_node(p, N_CMP, 'X', n, parse_logand(p));
    return n;
}

static node *parse_logor(parser *p)
{
    node *n = parse_logxor(p);
    while (!p->failed && eat_op(p, "||"))
        n = binary_node(p, N_CMP, 'O', n, parse_logxor(p));
    return n;
}

static int assignment_op(parser *p)
{
    if (eat_op(p, "=")) return '=';
    if (eat_op(p, "+=")) return '+';
    if (eat_op(p, "-=")) return '-';
    if (eat_op(p, "*=")) return '*';
    if (eat_op(p, "/=")) return '/';
    return 0;
}

static node *parse_assignment(parser *p)
{
    if (p->expr_depth == 64) {
        perr(p, "expression nesting exceeds limit");
        return &p->dummy;
    }
    ++p->expr_depth;
    node *n = parse_logor(p);
    if (!p->failed && eat_op(p, "?")) {
        node *select = new_node(p, N_TERN);
        select->a = n;
        select->b = parse_expr(p);
        if (!eat_op(p, ":")) perr(p, "expected : in conditional expression");
        select->c = parse_assignment(p);
        if (!same_type(n->value_type, (glsl_type){T_BOOL, 0, NULL}) ||
            !same_type(select->b->value_type, select->c->value_type) || glsl_type_flags(select->b->value_type))
            perr(p, "invalid conditional expression");
        select->value_type = select->b->value_type;
        n = select;
    }
    int op = p->failed ? 0 : assignment_op(p);
    if (op) {
        node *assignment = new_node(p, N_ASSIGNMENT);
        assignment->a = n;
        assignment->b = parse_assignment(p);
        assignment->op = op == '=' ? 0 : op;
        assignment->value_type = n->value_type;
        glsl_type right_type = assignment->b->value_type;
        if (assignment->op) {
            node *binary = binary_node(p, N_BIN, op, n, assignment->b);
            right_type = binary->value_type;
        }
        if (!writable_lvalue(p, n, assignment->op != 0) || glsl_type_flags(n->value_type) ||
            !same_type(n->value_type, right_type))
            perr(p, "invalid assignment expression");
        n = assignment;
    }
    --p->expr_depth;
    return n;
}

static node *parse_expr(parser *p)
{
    node *n = parse_assignment(p);
    while (!p->failed && eat_op(p, ",")) {
        node *sequence = new_node(p, N_COMMA);
        sequence->a = n;
        sequence->b = parse_assignment(p);
        sequence->value_type = sequence->b->value_type;
        n = sequence;
    }
    return n;
}

static void mark_varying_reads(shader *sh, const node *n, int read)
{
    if (!n) return;
    if (n->k == N_VAR && read) {
        glvar *var = find_global(sh, n->name);
        if (var && var->qual == Q_VARYING) var->use |= GLSL_READ;
    }
    if (n->k == N_ASSIGNMENT) {
        mark_varying_reads(sh, n->a, n->op != 0);
        mark_varying_reads(sh, n->b, 1);
        return;
    }
    if (n->k == N_CALL && n->function) {
        const func_def *fn = &sh->funcs[n->function - 1];
        for (int i = 0; i < n->nargs; ++i)
            mark_varying_reads(sh, n->args[i], fn->params[i].mode != GLSL_PARAM_OUT);
        return;
    }
    int through_lvalue = n->k == N_INDEX || n->k == N_SWZ || n->k == N_FIELD;
    mark_varying_reads(sh, n->a, through_lvalue ? read : 1);
    mark_varying_reads(sh, n->b, 1);
    mark_varying_reads(sh, n->c, 1);
    for (int i = 0; i < n->nargs; ++i) mark_varying_reads(sh, n->args[i], 1);
    const glsl_uniform_path *path = uniform_path(n);
    for (int i = 0; path && i < path->nindex; ++i) mark_varying_reads(sh, path->indices[i], 1);
}

static int append_stmt(parser *p, stmt s)
{
    if (p->sh->nbody == GLSL_MAX_STATEMENTS) {
        perr(p, "shader exceeds statement limit");
        return 0;
    }
    int index = p->sh->nbody++;
    p->sh->body[index] = s;
    return index;
}

static void patch_jumps(shader *sh, int head, int target)
{
    while (head >= 0) {
        int next = sh->body[head].idx;
        sh->body[head].idx = target;
        head = next;
    }
}

static void parse_statement(parser *p);

static void parse_body(parser *p)
{
    while (!is_op(p, "}") && pk(p)->kind != TK_EOF && !p->failed)
        parse_statement(p);
    if (!eat_op(p, "}")) perr(p, "expected }");
}

static void parse_scoped(parser *p, int block)
{
    if (p->scope_depth == 32) { perr(p, "statement nesting exceeds limit"); return; }
    int saved = p->nsymbols;
    int precision = p->default_float_precision;
    glsl_struct *records = p->sh->structs;
    ++p->scope_depth;
    if (block) parse_body(p);
    else parse_statement(p);
    --p->scope_depth;
    p->nsymbols = saved;
    p->default_float_precision = precision;
    p->sh->structs = records;
}

static int loop_constant(parser *p, int type, float *value)
{
    int expr_type;
    node *expr = parse_expr(p);
    if (p->failed) return 0;
    if (!const_value(expr, value, &expr_type) || expr_type != type ||
        !(*value >= -FLT_MAX && *value <= FLT_MAX) ||
        (type == T_INT && !(*value >= -16777216.f && *value <= 16777216.f))) {
        perr(p, "loop header requires representable constant expressions of the index type");
        return 0;
    }
    return 1;
}

static int get_relation(parser *p)
{
    if (eat_op(p, "<")) return '<';
    if (eat_op(p, ">")) return '>';
    if (eat_op(p, "<=")) return 'L';
    if (eat_op(p, ">=")) return 'G';
    if (eat_op(p, "==")) return 'E';
    if (eat_op(p, "!=")) return 'N';
    perr(p, "expected loop relational operator");
    return 0;
}

static int loop_test(int relation, float index, float bound)
{
    switch (relation) {
    case '<': return index < bound;
    case '>': return index > bound;
    case 'L': return index <= bound;
    case 'G': return index >= bound;
    case 'E': return index == bound;
    case 'N': return index != bound;
    default: return 0;
    }
}

static void parse_for(parser *p)
{
    if (!eat_op(p, "(")) { perr(p, "expected ( after for"); return; }
    int explicit_precision = pk(p)->kind == TK_ID && is_precision_qual_name(pk(p)->text);
    if (explicit_precision) adv(p);
    int type;
    if (pk(p)->kind != TK_ID || !kw_type(pk(p)->text, &type) ||
        (type != T_INT && type != T_FLOAT)) { perr(p, "expected int or float loop index"); return; }
    check_float_precision(p, type, explicit_precision);
    adv(p);
    const token *index = pk(p);
    if (index->kind != TK_ID) { perr(p, "expected loop index name"); return; }
    adv(p);
    float value, bound, step;
    if (!eat_op(p, "=")) { perr(p, "expected loop index initializer"); return; }
    if (!loop_constant(p, type, &value)) return;
    if (p->nsymbols == GLSL_MAX_LOCALS) { perr(p, "too many local variables"); return; }
    int slot = p->nsymbols++;
    p->symbols[slot] = (local_symbol){ .name = index->text, .alias = -1, .type = type };
    if (!eat_op(p, ";") || !is_kw(p, index->text)) {
        perr(p, "expected loop index in condition");
        return;
    }
    adv(p);
    int relation = get_relation(p);
    if (!relation || !loop_constant(p, type, &bound)) return;
    if (!eat_op(p, ";")) { perr(p, "expected ; after loop condition"); return; }

    int prefix = 0;
    if (eat_op(p, "++")) prefix = 1;
    else if (eat_op(p, "--")) prefix = -1;
    if (!is_kw(p, index->text)) { perr(p, "expected loop index in increment"); return; }
    adv(p);
    if (prefix) step = (float)prefix;
    else if (eat_op(p, "++")) step = 1.f;
    else if (eat_op(p, "--")) step = -1.f;
    else {
        int subtract = eat_op(p, "-=");
        if (!subtract && !eat_op(p, "+=")) { perr(p, "unsupported loop increment"); return; }
        if (!loop_constant(p, type, &step)) return;
        if (subtract) step = -step;
    }
    if (!eat_op(p, ")")) { perr(p, "expected ) after loop increment"); return; }
    if (step == 0.f && loop_test(relation, value, bound)) {
        perr(p, "loop increment does not advance index");
        return;
    }

    p->symbols[slot].is_constant = 1;
    int body_pos = p->tl->pos;
    loop_control control = { .outer = p->loop, .breaks = -1 };
    p->loop = &control;
    do {
        if (++p->expansion_count > GLSL_MAX_STATEMENTS) {
            perr(p, "loop expansion exceeds limit");
            break;
        }
        int live = loop_test(relation, value, bound);
        int start = p->sh->nbody;
        int returns = p->returns;
        p->tl->pos = body_pos;
        p->symbols[slot].value = value;
        control.continues = -1;
        parse_scoped(p, 0);
        if (p->failed) break;
        if (!live) {
            /* Parse zero-trip loops for diagnostics, then discard their code. */
            for (int i = start; i < p->sh->nbody; ++i)
                if (!calls_are_defined(p->sh, p->sh->body[i].expr))
                    perr(p, "undefined shader function");
            p->sh->nbody = start;
            p->returns = returns;
            control.breaks = -1;
            break;
        }
        patch_jumps(p->sh, control.continues, p->sh->nbody);
        float next = value + step;
        if (next == value || !(next >= -FLT_MAX && next <= FLT_MAX) ||
            (type == T_INT && !(next >= -16777216.f && next <= 16777216.f))) {
            perr(p, "loop index no longer advances in the supported range");
            break;
        }
        value = next;
    } while (loop_test(relation, value, bound));
    if (!p->failed) patch_jumps(p->sh, control.breaks, p->sh->nbody);
    p->loop = control.outer;
    p->nsymbols = slot;
}

static void parse_statement(parser *p)
{
    if (eat_op(p, "{")) { parse_scoped(p, 1); return; }
    if (eat_op(p, ";")) return;
    if (is_kw(p, "precision")) { parse_precision(p); return; }
    if (is_kw(p, "for")) { adv(p); parse_for(p); return; }
    if (is_kw(p, "while") || is_kw(p, "do")) {
        perr(p, "only constant-bound for loops are supported");
        return;
    }
    if (is_kw(p, "break") || is_kw(p, "continue")) {
        if (!p->loop) { perr(p, "loop control outside for loop"); return; }
        int *head = is_kw(p, "break") ? &p->loop->breaks : &p->loop->continues;
        adv(p);
        if (!eat_op(p, ";")) { perr(p, "expected ; after loop control"); return; }
        *head = append_stmt(p, (stmt){ .k = S_JUMP, .idx = *head });
        return;
    }
    if (is_kw(p, "if")) {
        adv(p);
        if (!eat_op(p, "(")) { perr(p, "expected ( after if"); return; }
        node *cond = parse_expr(p);
        if (!same_type(cond->value_type, (glsl_type){T_BOOL, 0, NULL})) {
            perr(p, "expected a boolean if condition");
            return;
        }
        if (!eat_op(p, ")")) { perr(p, "expected ) after if condition"); return; }
        int before = p->sh->nbody;
        int branch = append_stmt(p, (stmt){ .k = S_BRANCH, .expr = cond });
        if (p->failed) return;
        parse_scoped(p, 0);
        if (p->failed) return;
        if (is_kw(p, "else")) {
            adv(p);
            int end = append_stmt(p, (stmt){ .k = S_JUMP });
            if (p->failed) return;
            p->sh->body[branch].idx = p->sh->nbody;
            parse_scoped(p, 0);
            p->sh->body[end].idx = p->sh->nbody;
        } else if (p->sh->nbody == before + 2 &&
                   p->sh->body[before + 1].k == S_DISCARD &&
                   !p->sh->body[before + 1].expr) {
            /* Keep the usual alpha-test form on the existing SIMD path. */
            p->sh->body[branch].k = S_DISCARD;
            --p->sh->nbody;
        } else {
            p->sh->body[branch].idx = p->sh->nbody;
        }
        return;
    }
    if (is_kw(p, "discard")) {
        adv(p);
        if (!p->fragment) { perr(p, "discard is only valid in fragment shaders"); return; }
        if (!eat_op(p, ";")) { perr(p, "expected ; after discard"); return; }
        append_stmt(p, (stmt){ .k = S_DISCARD });
        return;
    }
    if (is_kw(p, "return")) {
        adv(p);
        if (p->function) {
            glsl_type type = p->sh->funcs[p->function - 1].result;
            node *value = is_op(p, ";") ? NULL : parse_expr(p);
            if ((value && !same_type(type, value->value_type)) || (!value && type.type != T_VOID)) {
                perr(p, "function return type mismatch");
                return;
            }
            if (!eat_op(p, ";")) { perr(p, "expected ; after return"); return; }
            append_stmt(p, (stmt){ .k = S_RETURN, .expr = value, .value_type = type });
            return;
        }
        if (!eat_op(p, ";")) { perr(p, "expected ; after void return"); return; }
        p->returns = append_stmt(p, (stmt){ .k = S_JUMP, .idx = p->returns });
        return;
    }

    int decl_save = p->tl->pos;
    int is_const = is_kw(p, "const");
    if (is_const) adv(p);
    int explicit_precision = pk(p)->kind == TK_ID && is_precision_qual_name(pk(p)->text);
    if (explicit_precision) adv(p);
    int type, declared;
    glsl_struct *record = NULL;
    if (is_kw(p, "struct")) {
        adv(p);
        record = parse_struct(p);
        if (!record) return;
        if (!is_const && eat_op(p, ";")) return;
        type = T_STRUCT;
        declared = 1;
    } else declared = parse_named_type(p, &type, &record);
    if (declared && !is_op(p, "(")) {
        if (type == T_VOID) { perr(p, "void is not a variable type"); return; }
        check_float_precision(p, type, explicit_precision);
        if (p->failed) return;
        do {
            token *name = pk(p);
            if (name->kind != TK_ID) { perr(p, "expected name"); return; }
            const local_symbol *previous = find_local(p, name->text);
            const glsl_struct *other = find_struct(p, name->text);
            if ((previous && previous->scope_depth == p->scope_depth) ||
                (other && other->scope_depth == p->scope_depth)) {
                perr(p, "duplicate local variable declaration");
                return;
            }
            local_symbol symbol = { .name = name->text, .type = type, .record = record,
                .scope_depth = p->scope_depth,
                .readonly = is_const,
                .alias = p->function || p->scope_depth > 1 || find_global(p->sh, name->text) || previous ?
                    p->tl->pos : -1 };
            adv(p);
            stmt s = { .k = S_DECL, .type = type };
            symbol.array_size = parse_array_size(p);
            s.value_type = (glsl_type){ type, symbol.array_size, record };
            if (eat_op(p, "=")) s.expr = parse_assignment(p);
            if (p->failed) return;
            if (is_const && (!is_constant_expression(s.expr) ||
                !same_type(s.value_type, s.expr->value_type))) {
                perr(p, "expected constant initializer of the declared type");
                return;
            }
            if (s.expr && !same_type(s.value_type, s.expr->value_type)) {
                perr(p, "initializer type differs from declared type");
                return;
            }
            if (glsl_type_flags(s.value_type) & GLSL_CONTAINS_SAMPLER) {
                perr(p, "local variable cannot contain a sampler");
                return;
            }
            if (aggregate_type(s.value_type)) {
                if (!aggregate_width_valid(p, s.value_type)) return;
                if ((s.expr || is_const) && (glsl_type_flags(s.value_type) || !s.expr ||
                    !same_type(s.value_type, s.expr->value_type))) {
                    perr(p, "invalid aggregate initializer");
                    return;
                }
                p->sh->aggregate_layout = 1;
            }
            if (is_const && (type == T_INT || type == T_FLOAT || type == T_BOOL)) {
                int expr_type;
                if (!const_value(s.expr, &symbol.value, &expr_type) || expr_type != type) {
                    perr(p, "expected constant initializer of the declared type");
                    return;
                }
                symbol.is_constant = 1;
            } else if (is_const) {
                symbol.constant_data = cache_constant(p, s.expr);
                if (p->failed) return;
            }
            if (p->nsymbols == GLSL_MAX_LOCALS) { perr(p, "too many local variables"); return; }
            p->symbols[p->nsymbols++] = symbol;
            if (!symbol.is_constant) {
                assign_name(s.name, name->text, &symbol);
                append_stmt(p, s);
                if (p->failed) return;
            }
        } while (eat_op(p, ","));
        if (!eat_op(p, ";")) perr(p, "expected ; after declaration");
        return;
    }
    p->tl->pos = decl_save;
    p->defer_vertex_varying_reads = !p->fragment;
    node *expression = parse_expr(p);
    p->defer_vertex_varying_reads = 0;
    if (p->failed) return;
    if (!eat_op(p, ";")) { perr(p, "expected ; after expression"); return; }
    if (!p->fragment) mark_varying_reads(p->sh, expression, 1);
    if (expression->k != N_ASSIGNMENT) {
        append_stmt(p, (stmt){ .k = S_EXPR, .expr = expression });
        p->sh->aggregate_layout = 1;
        return;
    }
    node *lhs = expression->a;
    node *rhs = expression->b;
    int comp = expression->op;

    /* Preserve the compact IR representation for simple numeric destinations. */
    stmt s = { .k = S_ASSIGN, .idx = -1, .expr = rhs };
    node *base = lhs;
    if (base->k == N_SWZ) {
        s.swzn = base->swzn;
        for (int i = 0; i < base->swzn; ++i) s.swz[i] = base->swz[i];
        base = base->a;
    }
    if (base->k == N_INDEX && !base->b) {
        s.idx = base->op;
        glsl_type type = base->a->value_type;
        const glvar *indexed = base->a->k == N_VAR ? find_global(p->sh, base->a->name) : NULL;
        if (!type.record && (!type.array_size || (indexed && indexed->qual == Q_VARYING))) base = base->a;
    }
    if (base->k == N_VAR && !aggregate_type(lhs->value_type)) {
        strcpy(s.name, base->name);
        if (comp) s.expr = binary_node(p, N_BIN, comp, lhs, rhs);
    } else {
        s.k = S_STORE;
        s.idx = comp;
        s.lvalue = lhs;
        p->sh->aggregate_layout = 1;
    }
    append_stmt(p, s);
}

static void skip_function_body(parser *p)
{
    int depth = 1;
    while (depth && pk(p)->kind != TK_EOF) {
        if (is_op(p, "{")) ++depth;
        else if (is_op(p, "}")) --depth;
        adv(p);
    }
    if (depth) perr(p, "expected } after function");
}

static void parse_parameters(parser *p, func_def *fn)
{
    if (eat_op(p, ")")) return;
    if (is_kw(p, "void") && !strcmp(p->tl->t[p->tl->pos + 1].text, ")")) {
        adv(p);
        adv(p);
        return;
    }
    do {
        if (fn->nparam == GLSL_MAX_PARAMS) { perr(p, "too many function parameters"); return; }
        glsl_parameter *param = &fn->params[fn->nparam++];
        param->readonly = is_kw(p, "const");
        if (param->readonly) adv(p);
        if (is_kw(p, "out") || is_kw(p, "inout")) {
            param->mode = is_kw(p, "out") ? GLSL_PARAM_OUT : GLSL_PARAM_INOUT;
            adv(p);
        } else if (is_kw(p, "in")) adv(p);
        if (param->readonly && param->mode != GLSL_PARAM_IN) {
            perr(p, "const requires an input parameter");
            return;
        }
        int precision = pk(p)->kind == TK_ID && is_precision_qual_name(pk(p)->text);
        if (precision) adv(p);
        glsl_struct *record;
        param->name_pos = p->tl->pos;
        if (!parse_named_type(p, &param->type.type, &record) || param->type.type == T_VOID) {
            perr(p, "expected parameter type");
            return;
        }
        param->type.record = record;
        check_float_precision(p, param->type.type, precision);
        if (pk(p)->kind == TK_ID) {
            param->name_pos = p->tl->pos;
            strcpy(param->name, adv(p)->text);
        }
        param->type.array_size = parse_array_size(p);
        if (aggregate_type(param->type) && !aggregate_width_valid(p, param->type)) return;
        if (param->mode != GLSL_PARAM_IN && (glsl_type_flags(param->type) & GLSL_CONTAINS_SAMPLER)) {
            perr(p, "opaque parameters must be inputs");
            return;
        }
        for (int i = 0; i + 1 < fn->nparam; ++i)
            if (param->name[0] && !strcmp(param->name, fn->params[i].name))
                perr(p, "duplicate parameter name");
    } while (!p->failed && eat_op(p, ","));
    if (!p->failed && !eat_op(p, ")")) perr(p, "expected ) after parameters");
}

static void register_function(parser *p, const func_def *fn)
{
    shader *sh = p->sh;
    for (int i = 0; i < sh->nfuncs; ++i) {
        func_def *existing = &sh->funcs[i];
        if (strcmp(existing->name, fn->name) || existing->nparam != fn->nparam) continue;
        int j = 0;
        for (; j < fn->nparam; ++j)
            if (!same_type(existing->params[j].type, fn->params[j].type)) break;
        if (j != fn->nparam) continue;
        if (!same_type(existing->result, fn->result)) {
            perr(p, "function return type differs from prior declaration");
            return;
        }
        for (j = 0; j < fn->nparam; ++j)
            if (existing->params[j].mode != fn->params[j].mode)
                perr(p, "function parameter mode differs from prior declaration");
        if (fn->body_pos >= 0) {
            if (existing->body_pos >= 0) perr(p, "duplicate function definition");
            else {
                int declared_at = existing->declared_at;
                *existing = *fn;
                existing->declared_at = declared_at;
            }
        }
        return;
    }
    if (sh->nfuncs == GLSL_MAX_FUNCTIONS) { perr(p, "too many shader functions"); return; }
    sh->funcs[sh->nfuncs++] = *fn;
}

typedef struct { unsigned calls; int slots, floats; } frame_usage;

static frame_usage measure_frame(const shader *sh, const func_def *fn, int first, int end)
{
    frame_usage usage = {0};
    if (fn) {
        usage.slots = fn->nparam;
        for (int i = 0; i < fn->nparam; ++i)
            if (aggregate_type(fn->params[i].type)) usage.floats += glsl_type_width(fn->params[i].type);
    }
    for (int i = first; i < end; ++i) {
        const stmt *s = &sh->body[i];
        usage.calls |= called_functions(s->expr) | called_functions(s->lvalue);
        if (s->k != S_DECL) continue;
        int earlier = first;
        for (; earlier < i; ++earlier)
            if (sh->body[earlier].k == S_DECL && !strcmp(s->name, sh->body[earlier].name)) break;
        if (earlier != i) continue;
        ++usage.slots;
        if (aggregate_type(s->value_type)) usage.floats += glsl_type_width(s->value_type);
    }
    return usage;
}

static frame_usage aggregate_call_chain(parser *p, const frame_usage *frames, int frame, unsigned pending)
{
    unsigned bit = 1u << frame;
    if (pending & bit) {
        perr(p, "recursive shader function call");
        return (frame_usage){0};
    }
    frame_usage own = frames[frame], peak = {0};
    for (int i = 0; i < p->sh->nfuncs && !p->failed; ++i) {
        if ((own.calls & (1u << i)) == 0) continue;
        frame_usage nested = aggregate_call_chain(p, frames, i, pending | bit);
        if (nested.slots > peak.slots) peak.slots = nested.slots;
        if (nested.floats > peak.floats) peak.floats = nested.floats;
    }
    own.slots += peak.slots;
    own.floats += peak.floats;
    return own;
}

static void check_scalar_storage(parser *p)
{
    shader *sh = p->sh;
    frame_usage frames[GLSL_MAX_FUNCTIONS + 1];
    for (int i = 0; i < sh->nfuncs; ++i)
        frames[i] = measure_frame(sh, &sh->funcs[i], sh->funcs[i].first, sh->funcs[i].end);
    frames[sh->nfuncs] = measure_frame(sh, NULL, 0, sh->main_end);
    for (int i = 0; i <= sh->nfuncs && !p->failed; ++i) {
        frame_usage max = aggregate_call_chain(p, frames, i, 0);
        if (max.slots > GLSL_MAX_LOCALS || max.floats > GLSL_LOCAL_AGGREGATE_FLOATS)
            perr(p, "shader exceeds scalar local storage limit");
    }
    if (!p->failed && !glsl_temp_storage_fits(sh))
        perr(p, "shader exceeds scalar temporary storage limit");
}

static int parse_shader(shader *sh, int stage, const char *src, char *err, int errlen)
{
    parser p = { .sh = sh, .err = err, .errlen = errlen,
                 .fragment = stage != 0, .default_float_precision = stage == 0,
                 .returns = -1 };
    sh->ast_arena.head=0;
    sh->globals = NULL;
    sh->global_capacity = 0;
    sh->nglob=0; sh->nbody=0; sh->nfuncs=0; sh->has_main=0;
    sh->frag_builtins = sh->private_vary_floats = 0;
    sh->aggregate_layout = 0;
    sh->structs = NULL;
    sh->members = NULL;
    if (!src) { perr(&p, "missing shader source"); return 0; }
    toklist *tl = (toklist*)malloc(sizeof(toklist));
    if (!tl) { perr(&p, "out of memory"); return 0; }
    p.tl = tl;
    const char *lex_error = lex(src, tl);
    if (lex_error) {
        perr(&p, lex_error);
        free(tl);
        return 0;
    }
    int nattr=0;
    int main_body_pos=-1;
    int main_float_precision=0;

    while (pk(&p)->kind!=TK_EOF && !p.failed) {
        token *t=pk(&p);
        if (is_kw(&p, "precision")) { parse_precision(&p); continue; }
        if (t->kind==TK_ID && !strcmp(t->text,"invariant")) { adv(&p); continue; }
        int qual=Q_NONE;
        if (t->kind==TK_ID) {
            if(!strcmp(t->text,"attribute")){qual=Q_ATTRIB;adv(&p);}
            else if(!strcmp(t->text,"uniform")){qual=Q_UNIFORM;adv(&p);}
            else if(!strcmp(t->text,"varying")){qual=Q_VARYING;adv(&p);}
            else if(!strcmp(t->text,"const")){qual=Q_CONST;adv(&p);}
        }
        if (qual == Q_ATTRIB && p.fragment) {
            perr(&p, "attribute is only valid in vertex shaders");
            break;
        }
        int explicit_precision = pk(&p)->kind == TK_ID && is_precision_qual_name(pk(&p)->text);
        if (explicit_precision) adv(&p);
        int ty;
        glsl_struct *record;
        if (is_kw(&p, "struct")) {
            adv(&p);
            record = parse_struct(&p);
            if (!record) break;
            if (qual == Q_NONE && eat_op(&p, ";")) continue;
            ty = T_STRUCT;
        } else if (!parse_named_type(&p, &ty, &record)) {
            perr(&p, "expected type");
            break;
        }
        if (qual == Q_VARYING &&
            !(ty == T_FLOAT || ty == T_VEC2 || ty == T_VEC3 || ty == T_VEC4 || type_matrix_dim(ty))) {
            perr(&p, "varyings require a floating-point vector, matrix or scalar type");
            break;
        }
        check_float_precision(&p, ty, explicit_precision);
        if (p.failed) break;
        token *nm=pk(&p);
        if (nm->kind!=TK_ID) { perr(&p,"expected name"); break; }
        char name[40]; int i=0; for(;nm->text[i]&&i<39;i++)name[i]=nm->text[i]; name[i]=0; adv(&p);

        if (eat_op(&p, "(")) {
            if (qual != Q_NONE || find_struct(&p, name) || visible_global(&p, name)) {
                perr(&p, "invalid function declaration");
                break;
            }
            func_def fn = { .result = { ty, 0, record }, .body_pos = -1,
                .precision = p.default_float_precision };
            strcpy(fn.name, name);
            parse_parameters(&p, &fn);
            if (p.failed) break;
            fn.declared_at = p.tl->pos;
            if (glsl_type_flags(fn.result)) {
                perr(&p, "function return type cannot contain an array or sampler");
                break;
            }
            if (record && !aggregate_width_valid(&p, fn.result)) break;
            if (eat_op(&p, "{")) {
                fn.body_pos = p.tl->pos;
                skip_function_body(&p);
            } else if (!eat_op(&p, ";")) {
                perr(&p, "expected function body or prototype");
                break;
            }
            if (!strcmp(name, "main")) {
                if (ty != T_VOID || fn.nparam || (sh->has_main && fn.body_pos >= 0)) {
                    perr(&p, "invalid main declaration");
                    break;
                }
                if (fn.body_pos >= 0) {
                    sh->has_main = 1;
                    main_body_pos = fn.body_pos;
                    main_float_precision = fn.precision;
                }
            } else {
                /* Preserve translation of built-in compatibility declarations.
                 * Struct and array parameters cannot match a built-in signature. */
                int overload = !is_builtin_fn(name) || !builtin_arity_matches(name, fn.nparam);
                for (int j = 0; j < fn.nparam; ++j)
                    if (aggregate_type(fn.params[j].type)) overload = 1;
                if (overload) register_function(&p, &fn);
            }
            continue;
        }
        if (record && qual != Q_NONE && qual != Q_CONST && qual != Q_UNIFORM) {
            perr(&p, "invalid storage qualifier for struct variable");
            break;
        }
        if (ty == T_VOID) { perr(&p, "void is not a variable type"); break; }
        for (;;) {
            int arr = parse_array_size(&p);
            node *initializer = eat_op(&p, "=") ? parse_assignment(&p) : NULL;
            if (p.failed) break;
            glsl_type type = { ty, arr, record };
            if (qual == Q_CONST && (!is_constant_expression(initializer) ||
                !same_type(type, initializer->value_type))) {
                perr(&p, "expected constant initializer of the declared type");
                break;
            }
            if (qual == Q_CONST || qual == Q_NONE) {
                if (glsl_type_flags(type) & GLSL_CONTAINS_SAMPLER) {
                    perr(&p, "global sampler requires uniform storage");
                    break;
                }
                if (aggregate_type(type) && (!aggregate_width_valid(&p, type) ||
                    (initializer && (glsl_type_flags(type) || !same_type(type, initializer->value_type))))) {
                    perr(&p, "invalid global aggregate initializer");
                    break;
                }
            }
            if (sh->nglob == sh->global_capacity) {
                int capacity = sh->global_capacity ? 2 * sh->global_capacity : 32;
                glvar *grown = realloc(sh->globals, (size_t)capacity * sizeof(*grown));
                if (!grown) { perr(&p, "out of memory"); break; }
                sh->globals = grown;
                sh->global_capacity = capacity;
            }
            if (find_global(sh, name) || find_struct(&p, name) || global_function_name(&p, name) ||
                (!strcmp(name, "main") && sh->has_main)) {
                perr(&p, "duplicate global declaration");
                break;
            }
            glvar *g = &sh->globals[sh->nglob++];
            *g = (glvar){ .type = ty, .qual = qual, .location = -1, .uoffset = -1, .arr = arr,
                          .record = record, .initializer = initializer, .declared_at = p.tl->pos };
            strcpy(g->name, name);
            if (qual == Q_ATTRIB) g->location = nattr++;
            if (qual == Q_CONST && (ty == T_INT || ty == T_FLOAT || ty == T_BOOL)) {
                int expr_type;
                if (!const_value(initializer, &g->constant, &expr_type) || ty != expr_type) {
                    perr(&p, "expected constant initializer of the declared type");
                    break;
                }
                g->has_constant = 1;
            } else if (qual == Q_CONST) {
                g->constant_data = cache_constant(&p, initializer);
                if (p.failed) break;
            } else if (initializer && (qual == Q_ATTRIB || qual == Q_VARYING || qual == Q_UNIFORM)) {
                perr(&p, "shader interface variables cannot have initializers");
                break;
            }
            if (!eat_op(&p, ",")) break;
            if (pk(&p)->kind != TK_ID) { perr(&p, "expected global variable name"); break; }
            strcpy(name, adv(&p)->text);
        }
        if (!p.failed && !eat_op(&p, ";")) perr(&p, "expected ; after global declaration");
    }

    const int after_declarations = p.tl->pos;
    for (int i = 0; i < sh->nglob && !p.failed; ++i) {
        const glvar *var = &sh->globals[i];
        if (var->qual != Q_NONE && (var->qual != Q_CONST || var->has_constant)) continue;
        glsl_type type = { var->type, var->arr, var->record };
        if (!aggregate_type(type) && !var->initializer && !sh->nfuncs) continue;
        stmt s = { .k = S_DECL, .type = var->type, .expr = var->initializer, .value_type = type };
        strcpy(s.name, var->name);
        append_stmt(&p, s);
        if (aggregate_type(type)) sh->aggregate_layout = 1;
    }
    if (!p.failed && sh->has_main && main_body_pos >= 0) {
        p.tl->pos = main_body_pos;
        p.default_float_precision = main_float_precision;
        parse_scoped(&p, 1);
        if (!p.failed) patch_jumps(sh, p.returns, sh->nbody);
    }
    sh->main_end = sh->nbody;
    for (int i = 0; i < sh->nfuncs && !p.failed; ++i) {
        func_def *fn = &sh->funcs[i];
        if (fn->body_pos < 0) continue;
        p.tl->pos = fn->body_pos;
        p.default_float_precision = fn->precision;
        p.function = i + 1;
        for (int j = 0; j < fn->nparam; ++j) {
            glsl_parameter *param = &fn->params[j];
            local_symbol symbol = { .name = param->name, .alias = param->name_pos,
                .type = param->type.type, .array_size = param->type.array_size,
                .record = param->type.record, .readonly = param->readonly };
            if (param->name[0]) p.symbols[p.nsymbols++] = symbol;
            assign_name(param->runtime_name, symbol.name, &symbol);
        }
        fn->first = sh->nbody;
        parse_scoped(&p, 1);
        fn->end = sh->nbody;
        p.nsymbols = 0;
    }
    p.tl->pos = after_declarations;
    for (int i = 0; i < sh->nbody && !p.failed; ++i)
        if (!calls_are_defined(sh, sh->body[i].expr) || !calls_are_defined(sh, sh->body[i].lvalue))
            perr(&p, "undefined shader function");
    if (!p.failed) check_scalar_storage(&p);
    free(tl);
    if (p.failed) { sh->has_main = 0; return 0; }
    if (!sh->has_main) { if(err&&errlen>0){const char*m="missing main()";int k=0;while(m[k]&&k<errlen-1){err[k]=m[k];k++;}err[k]=0;} return 0; }
    return 1;
}


/* ---------------- evaluation ---------------- */
typedef struct {
    glsl_program *prog;
    /* Uniform source: normally &prog->ustore[0], but the deferred (FrameBin)
     * raster path points this at a per-draw snapshot so a worker hart shades
     * each recorded command with that command's uniforms, not whatever the
     * shared prog->ustore currently holds. Fragment stage only — the vertex
     * stage runs at record time and bakes live uniforms into pv/vb. */
    const float *ustore;
    shader *sh;
    int stage;
    const float (*attribs)[4];
    const float *varying_in;
    const sgl_tex *const *samplers;
    float *clip;
    float *varying_out;
    float *private_vary;
    float *fragcolor;
    int discarded;
    float point_size;
    float *local_data, *temp_data;
    int local_next, temp_next, call_depth;
    struct { char name[40]; gval val; } locals[GLSL_MAX_LOCALS]; int nlocals;
} env;

#define GLSL_PRIVATE_VARY_FLOATS (4 * GLSL_MAX_UNIFORM_VECTORS)

/* Flat float offset of a varying access. Varyings are declared in the VS; the FS
 * may match by name, OR — gl4es convention — the VS declares an array
 * `vec4 X[N]` while the FS reads unrolled scalars `X_0..X_{N-1}`. So both an
 * explicit element index (VS `X[i]`) and a `_<N>` name suffix (FS `X_N`) map onto
 * the same packed slots. index<0 + no suffix => element 0. */
static size_t varying_array_alias(const char *name, int *element)
{
    size_t length = strlen(name), first_digit = length;
    while (first_digit && name[first_digit - 1] >= '0' && name[first_digit - 1] <= '9') --first_digit;
    if (first_digit < 2 || first_digit == length || name[first_digit - 1] != '_') return 0;
    int elem = 0;
    for (size_t i = first_digit; i < length; ++i) {
        int digit = name[i] - '0';
        if (elem > (INT_MAX - digit) / 10) return 0;
        elem = 10 * elem + digit;
    }
    *element = elem;
    return first_digit - 1;
}

static int vary_slot(glsl_program *p, const char *name, int index, int *comp)
{
    for (int i=0;i<p->nvary;i++) if(!strcmp(p->vary[i].name,name)){
        int e = index >= 0 ? index : 0;
        if (e >= p->vary[i].arr) return -1;
        if (comp) *comp = p->vary[i].comp;
        return p->vary[i].offset + e * p->vary[i].comp;
    }
    /* FS scalar suffix  base_N  -> VS array  base[N] */
    int elem;
    size_t base_len = varying_array_alias(name, &elem);
    if (!base_len) return -1;
    for (int i = 0; i < p->nvary; ++i) {
        if (elem >= p->vary[i].arr || strlen(p->vary[i].name) != base_len ||
            strncmp(p->vary[i].name, name, base_len)) continue;
        if (comp) *comp = p->vary[i].comp;
        return p->vary[i].offset + elem * p->vary[i].comp;
    }
    return -1;
}

static const float *varying_value(const env *e, const glvar *var, int element)
{
    int count = var->arr ? var->arr : 1;
    if (element < 0 || element >= count) return NULL;
    if (e->stage == 0 && var->uoffset >= 0)
        return e->private_vary + var->uoffset + element * type_comp(var->type);
    int offset = vary_slot(e->prog, var->name, element, NULL);
    if (offset < 0) return NULL;
    return (e->stage == 0 ? e->varying_out : e->varying_in) + offset;
}
static glvar *find_global(shader *sh, const char *name)
{
    for (int i=0;i<sh->nglob;i++) if(!strcmp(sh->globals[i].name,name)) return &sh->globals[i];
    return 0;
}
static int find_uniform(glsl_program *p, const char *name)
{
    for (int i=0;i<p->nuni;i++) if(!strcmp(p->uni[i].name,name)) return i;
    return -1;
}

static gval eval(env *e, node *n);

static int dynamic_index(env *e, node *expression, float upper)
{
    gval value = eval(e, expression);
    if (value.n != 1 || value.scalar != T_INT || !(value.v[0] >= 0.f && value.v[0] < upper))
        return -1;
    return (int)value.v[0];
}

static int uniform_ordinal(env *e, const glsl_uniform_path *path)
{
    int ordinal = 0;
    for (int i = 0; i < path->nindex; ++i) {
        int index = dynamic_index(e, path->indices[i], (float)path->bound[i]);
        if (index < 0) return -1;
        ordinal = ordinal * path->bound[i] + index;
    }
    return ordinal;
}

static const glsl_uniform_member *select_uniform_member(env *e, const node *n)
{
    if (n->k == N_UNIFORM_MEMBER) return n->member;
    int ordinal = uniform_ordinal(e, &n->selection->path);
    return ordinal >= 0 ? n->selection->members[ordinal] : NULL;
}

static gval gconst(float x){ return (gval){ .v = {x}, .n = 1 }; }

static float scalar_value(float x, int type)
{
    if (type == T_BOOL) return x != 0.f;
    if (type == T_INT)
        return x >= -2147483648.f && x < 2147483648.f ? (float)(int32_t)x : 0.f;
    return x;
}

static gval uniform_value(const env *e, int slot, int element)
{
    gval value = { .n = 1 };
    if (slot < 0) return value;
    const glsl_uniform_slot *u = &e->prog->uni[slot];
    if (element < 0 || element >= u->array_size) return value;
    if (u->is_sampler) {
        value.v[0] = (float)(element ? e->prog->sampler_array_units[u->offset + element - 1] : u->unit);
    } else {
        value.n = type_comp(u->type);
        value.matrix = type_matrix_dim(u->type);
        value.scalar = type_scalar(u->type);
        const float *src = e->ustore + u->offset + element * value.n;
        for (int i = 0; i < value.n; ++i) value.v[i] = src[i];
    }
    return value;
}

static int local_slot(env *e, const char *name, int create)
{
    for (int i = 0; i < e->nlocals; ++i)
        if (!strcmp(e->locals[i].name, name)) return i;
    if (!create || e->nlocals == GLSL_MAX_LOCALS) return -1;
    int slot = e->nlocals++;
    strcpy(e->locals[slot].name, name);
    e->locals[slot].val = (gval){0};
    return slot;
}

static gval eval_var(env *e, const char *name)
{
    gval g; memset(&g,0,sizeof(g)); g.n=1;
    int slot = local_slot(e, name, 0);
    if (slot >= 0) return e->locals[slot].val;
    if (!strcmp(name, "gl_FragCoord"))
        return (gval){ .v = { sgl_scalar_frag_x, sgl_scalar_frag_y, 0.f, 1.f }, .n = 4 };
    if (!strcmp(name, "gl_PointCoord"))
        return (gval){ .v = { sgl_scalar_point_x, sgl_scalar_point_y }, .n = 2 };
    if (!strcmp(name, "gl_PointSize")) return gconst(e->point_size);
    if (!strcmp(name, "gl_Position") || !strcmp(name, "gl_FragColor")) {
        const float *src = e->stage == 0 && !strcmp(name, "gl_Position") ? e->clip :
                           e->stage == 1 && !strcmp(name, "gl_FragColor") ? e->fragcolor : NULL;
        g.n = 4;
        if (src) memcpy(g.v, src, 4 * sizeof(float));
        return g;
    }
    glvar *gv=find_global(e->sh,name);
    if (gv) {
        int nc=type_comp(gv->type);
        if (gv->qual == Q_ATTRIB && e->stage == 0) {
            g.n = nc;
            g.matrix = type_matrix_dim(gv->type);
            if (gv->location >= 0) {
                int width = g.matrix ? g.matrix : nc;
                int columns = g.matrix ? g.matrix : 1;
                for (int i = 0; i < columns; ++i)
                    memcpy(g.v + i * width, e->attribs[gv->location + i], (size_t)width * sizeof(float));
            }
            return g;
        }
        if (gv->qual==Q_VARYING) {
            g.n = nc;
            g.matrix = type_matrix_dim(gv->type);
            const float *src = varying_value(e, gv, 0);
            if (src) memcpy(g.v, src, (size_t)nc * sizeof(float));
            return g;
        }
        if (gv->qual==Q_UNIFORM) return uniform_value(e, find_uniform(e->prog, name), 0);
    }
    return g;
}

typedef struct {
    float *data;
    int count, swizzle[4], swizzled;
} value_ref;

static gval read_value(glsl_type type, float *data)
{
    if (type.record || type.array_size) return (gval){ .packed = data, .scalar = T_STRUCT };
    gval v = { .n = type_comp(type.type), .matrix = type_matrix_dim(type.type),
               .scalar = type_scalar(type.type) };
    if (data) memcpy(v.v, data, (size_t)v.n * sizeof(float));
    return v;
}

static const float *value_components(const gval *value, glsl_type type)
{
    return type.record || type.array_size ? value->packed : value->v;
}

static void copy_components(float *dst, const gval *value, glsl_type type)
{
    int width = glsl_type_width(type);
    if (!dst || width <= 0) return;
    const float *src = value_components(value, type);
    size_t bytes = (size_t)width * sizeof(float);
    if (src) memmove(dst, src, bytes);
    else memset(dst, 0, bytes);
}

static float *aggregate_space(env *e, glsl_type type, int persistent)
{
    int *cursor = persistent ? &e->local_next : &e->temp_next;
    int limit = persistent ? GLSL_LOCAL_AGGREGATE_FLOATS : GLSL_TEMP_AGGREGATE_FLOATS;
    float *buf = persistent ? e->local_data : e->temp_data;
    int width = glsl_type_width(type);
    if (!buf || width <= 0 || width > limit - *cursor) {
        e->discarded = 1;
        return NULL;
    }
    float *ptr = buf + *cursor;
    *cursor += width;
    return ptr;
}

static gval snapshot_value(env *e, gval value, glsl_type type, int start)
{
    /* A child expression already owns scratch when its evaluation advanced the
     * cursor. Only a borrowed local value needs a copy before another operand. */
    if ((!type.record && !type.array_size) || e->temp_next != start) return value;
    float *dst = aggregate_space(e, type, 0);
    copy_components(dst, &value, type);
    return read_value(type, dst);
}

static gval uniform_elements(env *e, int slot, glsl_type type)
{
    float *dst = aggregate_space(e, type, 0);
    if (dst) {
        int width = type_comp(type.type);
        glsl_type element = { type.type, 0, NULL };
        for (int i = 0; i < type.array_size; ++i) {
            gval value = uniform_value(e, slot, i);
            copy_components(dst + width * i, &value, element);
        }
    }
    return read_value(type, dst);
}

static value_ref shader_lvalue(env *e, const node *n)
{
    int count = glsl_type_width(n->value_type);
    if (count <= 0) return (value_ref){0};
    if (n->k == N_VAR) {
        if (!strcmp(n->name, "gl_Position") && !e->stage)
            return (value_ref){ .data = e->clip, .count = 4 };
        if (!strcmp(n->name, "gl_FragColor") && e->stage)
            return (value_ref){ .data = e->fragcolor, .count = 4 };
        if (!strcmp(n->name, "gl_PointSize") && !e->stage)
            return (value_ref){ .data = &e->point_size, .count = 1 };
        const glvar *var = find_global(e->sh, n->name);
        if (var && var->qual == Q_VARYING && !e->stage) {
            int offset = var->uoffset >= 0 ? var->uoffset : vary_slot(e->prog, var->name, 0, NULL);
            float *base = var->uoffset >= 0 ? e->private_vary : e->varying_out;
            return (value_ref){ .data = base && offset >= 0 ? base + offset : NULL, .count = count };
        }
        int slot = local_slot(e, n->name, 0);
        if (slot >= 0) {
            gval *value = &e->locals[slot].val;
            return (value_ref){ .data = n->value_type.record || n->value_type.array_size ?
                value->packed : value->v, .count = count };
        }
        return (value_ref){0};
    }
    value_ref ref = shader_lvalue(e, n->a);
    if (n->k == N_FIELD) {
        if (n->op < 0 || n->op > ref.count || count > ref.count - n->op) return (value_ref){0};
        if (ref.data) ref.data += n->op;
    } else if (n->k == N_INDEX) {
        int index = n->b ? dynamic_index(e, n->b, (float)(ref.count / count)) : n->op;
        if (index < 0 || index >= ref.count / count) return (value_ref){0};
        if (ref.swizzled) {
            if (ref.data) ref.data += ref.swizzle[index];
            ref.swizzled = 0;
        } else if (ref.data) ref.data += index * count;
    } else if (n->k == N_SWZ) {
        int components[4];
        for (int i = 0; i < n->swzn; ++i)
            components[i] = ref.swizzled ? ref.swizzle[n->swz[i]] : n->swz[i];
        for (int i = 0; i < n->swzn; ++i) ref.swizzle[i] = components[i];
        ref.swizzled = 1;
    }
    ref.count = count;
    return ref;
}

static gval read_ref(value_ref ref, glsl_type type)
{
    gval v = read_value(type, ref.swizzled ? NULL : ref.data);
    if (ref.swizzled && ref.data)
        for (int i = 0; i < ref.count; ++i) v.v[i] = ref.data[ref.swizzle[i]];
    return v;
}

static void write_ref(value_ref ref, const gval *value, glsl_type type)
{
    if (!ref.data) return;
    if (ref.swizzled) {
        for (int i = 0; i < ref.count; ++i) ref.data[ref.swizzle[i]] = value->v[i];
    } else copy_components(ref.data, value, type);
}

static gval exec_body(env *e, int first, int end);

static gval execute_call(env *e, const node *n)
{
    const func_def *fn = &e->sh->funcs[n->function - 1];
    if (e->call_depth == GLSL_MAX_FUNCTIONS) { e->discarded = 1; return gconst(0.f); }
    int saved_temp = e->temp_next;
    gval result = read_value(fn->result, NULL);
    value_ref refs[GLSL_MAX_PARAMS] = {0};
    gval values[GLSL_MAX_PARAMS];
    for (int i = 0; i < fn->nparam && !e->discarded; ++i) {
        const glsl_parameter *param = &fn->params[i];
        int arg_start = e->temp_next;
        if (param->mode != GLSL_PARAM_IN) refs[i] = shader_lvalue(e, n->args[i]);
        if (param->mode == GLSL_PARAM_OUT) values[i] = read_value(param->type, NULL);
        else {
            gval arg = param->mode == GLSL_PARAM_IN ? eval(e, n->args[i]) : read_ref(refs[i], param->type);
            values[i] = snapshot_value(e, arg, param->type, arg_start);
        }
    }
    int saved_locals = e->nlocals, saved_storage = e->local_next;
    for (int i = 0; i < fn->nparam && !e->discarded; ++i) {
        const glsl_parameter *param = &fn->params[i];
        int slot = local_slot(e, param->runtime_name, 1);
        if (slot < 0) { e->discarded = 1; break; }
        if (param->type.record || param->type.array_size) {
            float *dst = aggregate_space(e, param->type, 1);
            copy_components(dst, &values[i], param->type);
            e->locals[slot].val = read_value(param->type, dst);
        } else e->locals[slot].val = values[i];
    }
    e->temp_next = saved_temp;
    float *return_storage = !e->discarded && fn->result.record ? aggregate_space(e, fn->result, 0) : NULL;
    int after_result = e->temp_next;
    ++e->call_depth;
    if (!e->discarded) result = exec_body(e, fn->first, fn->end);
    --e->call_depth;
    if (!e->discarded) {
        if (return_storage) {
            if (result.scalar != T_STRUCT) result = read_value(fn->result, NULL);
            copy_components(return_storage, &result, fn->result);
            result = read_value(fn->result, return_storage);
        }
        for (int i = 0; i < fn->nparam; ++i) {
            const glsl_parameter *param = &fn->params[i];
            if (param->mode != GLSL_PARAM_IN)
                write_ref(refs[i], &e->locals[saved_locals + i].val, param->type);
        }
    }
    e->nlocals = saved_locals;
    e->local_next = saved_storage;
    e->temp_next = return_storage ? after_result : saved_temp;
    return result;
}

static gval eval_binary(int op, gval a, gval b)
{
        gval g = {0};
        if (op == '*' && a.matrix && b.matrix == a.matrix) {
            g.n = a.n;
            g.matrix = a.matrix;
            for (int j = 0; j < a.matrix; ++j)
                g_matvec(a.v, b.v + j * a.matrix, g.v + j * a.matrix, a.matrix);
            return g;
        }
        if (op == '*' && a.matrix && !b.matrix && b.n == a.matrix) {
            g.n = a.matrix;
            g_matvec(a.v, b.v, g.v, a.matrix);
            return g;
        }
        if (op == '*' && b.matrix && !a.matrix && a.n == b.matrix) {
            g.n = b.matrix;
            for (int j = 0; j < b.matrix; ++j) g.v[j] = g_dot(a.v, b.v + j * b.matrix, b.matrix);
            return g;
        }
        int n1=a.n, n2=b.n, rn = n1>n2?n1:n2; if(n1==16||n2==16)rn=(n1>n2?n1:n2);
        g.n = rn;
        g.matrix = a.matrix ? a.matrix : b.matrix;
        g.scalar = a.scalar == T_INT && b.scalar == T_INT ? T_INT : T_FLOAT;
        for (int i=0;i<rn;i++) {
            float x = (n1==1)?a.v[0]:a.v[i];
            float y = (n2==1)?b.v[0]:b.v[i];
            switch(op){case '+':g.v[i]=x+y;break;case '-':g.v[i]=x-y;break;
                          case '*':g.v[i]=x*y;break;case '/':g.v[i]=y!=0.f?scalar_value(x/y,g.scalar):0.f;break;}
        }
        return g;
    }

static gval eval_constructor(env *e, const node *n, int type)
{
    gval result = read_value((glsl_type){ .type = type }, NULL);
    int component = 0;
    for (int i = 0; i < n->nargs; ++i) {
        gval part = eval(e, n->args[i]);
        if (n->nargs == 1 && result.matrix && part.matrix) {
            for (int col = 0; col < result.matrix; ++col)
                for (int row = 0; row < result.matrix; ++row)
                    result.v[col * result.matrix + row] = col < part.matrix && row < part.matrix ?
                        part.v[col * part.matrix + row] : (float)(col == row);
            break;
        }
        if (n->nargs == 1 && part.n == 1) {
            int step = result.matrix ? result.matrix + 1 : 1;
            float value = scalar_value(part.v[0], result.scalar);
            for (int j = 0; j < result.n; j += step) result.v[j] = value;
            break;
        }
        for (int j = 0; j < part.n && component < result.n; ++j)
            result.v[component++] = scalar_value(part.v[j], result.scalar);
    }
    return result;
}

static gval eval_node(env *e, node *n)
{
    gval g; memset(&g,0,sizeof(g)); g.n=1;
    if (!n) return g;
    switch (n->k) {
    case N_NUM: g.n=1; g.v[0]=n->num; g.scalar=n->op; return g;
    case N_VAR: {
        if (n->constant_data) return read_value(n->value_type, n->constant_data);
        if (!e->sh) { e->discarded = 1; return g; }
        if (n->value_type.array_size) {
            const glvar *var = find_global(e->sh, n->name);
            if (var && var->qual == Q_UNIFORM)
                return uniform_elements(e, find_uniform(e->prog, var->name), n->value_type);
            if (var && var->qual == Q_VARYING) {
                float *dst = aggregate_space(e, n->value_type, 0);
                int width = type_comp(var->type);
                for (int i = 0; dst && i < var->arr; ++i) {
                    const float *src = varying_value(e, var, i);
                    if (src) memcpy(dst + i * width, src, (size_t)width * sizeof(float));
                    else memset(dst + i * width, 0, (size_t)width * sizeof(float));
                }
                return read_value(n->value_type, dst);
            }
        }
        return eval_var(e, n->name);
    }
    case N_UNIFORM_MEMBER:
    case N_UNIFORM_SELECT: {
        const glsl_uniform_member *member = select_uniform_member(e, n);
        if (n->value_type.array_size)
            return uniform_elements(e, member ? member->slot : -1, n->value_type);
        return uniform_value(e, member ? member->slot : -1, 0);
    }
    case N_UNIFORM_AGGREGATE: {
        int ordinal = uniform_ordinal(e, &n->aggregate->path);
        if (ordinal < 0) return read_value(n->value_type, NULL);
        float *dst = aggregate_space(e, n->value_type, 0);
        for (const glsl_uniform_leaf *leaf = n->aggregate->leaves[ordinal]; dst && leaf; leaf = leaf->next) {
            const glsl_uniform_member *member = leaf->member;
            glsl_type type = { member->type, 0, NULL };
            int count = member->array_size ? member->array_size : 1;
            int width = type_comp(type.type);
            for (int i = 0; i < count; ++i) {
                gval part = uniform_value(e, member->slot, i);
                copy_components(dst + leaf->offset + i * width, &part, type);
            }
        }
        return read_value(n->value_type, dst);
    }
    case N_STRUCT_CONSTRUCT: {
        float *dst = aggregate_space(e, n->value_type, 0);
        int field_start = e->temp_next;
        const glsl_struct_field *field = n->value_type.record->fields;
        for (int i = 0; dst && !e->discarded && i < n->nargs; ++i, field = field->next) {
            gval value = eval(e, n->args[i]);
            copy_components(dst + field->offset, &value, n->args[i]->value_type);
            e->temp_next = field_start;
        }
        return read_value(n->value_type, dst);
    }
    case N_FIELD: {
        gval base = eval(e, n->a);
        return read_value(n->value_type, base.packed ? base.packed + n->op : NULL);
    }
    case N_ASSIGNMENT: {
        int start = e->temp_next;
        glsl_type type = n->value_type;
        value_ref ref = shader_lvalue(e, n->a);
        gval left = n->op ? read_ref(ref, type) : (gval){0};
        gval value = eval(e, n->b);
        if (n->op) value = eval_binary(n->op, left, value);
        value = snapshot_value(e, value, type, start);
        if (!e->discarded) write_ref(ref, &value, type);
        return value;
    }
    case N_COMMA: {
        int start = e->temp_next;
        (void)eval(e, n->a);
        e->temp_next = start;
        return eval(e, n->b);
    }
    case N_UPDATE: {
        glsl_type type = n->value_type;
        value_ref ref = shader_lvalue(e, n->a);
        gval before = read_ref(ref, type);
        gval one = { .v = {1.f}, .n = 1, .scalar = before.scalar };
        gval after = eval_binary(n->op, before, one);
        if (!e->discarded) write_ref(ref, &after, type);
        return n->num != 0.f ? before : after;
    }
    case N_INDEX: {
        int ix = n->b ? dynamic_index(e, n->b, 2147483648.f) : n->op;
        gval value;
        if (n->a->k == N_UNIFORM_MEMBER || n->a->k == N_UNIFORM_SELECT) {
            const glsl_uniform_member *member = select_uniform_member(e, n->a);
            if (!member) return g;
            if (member->array_size) return uniform_value(e, member->slot, ix);
            value = uniform_value(e, member->slot, 0);
        } else {
            if (e->sh && n->a->k == N_VAR && !n->a->constant_data) {
                glvar *gv = find_global(e->sh, n->a->name);
                if (gv && gv->qual == Q_UNIFORM && gv->arr)
                    return uniform_value(e, find_uniform(e->prog, gv->name), ix);
                if (gv && gv->qual == Q_VARYING && gv->arr) {
                    g.n = type_comp(gv->type);
                    g.matrix = type_matrix_dim(gv->type);
                    const float *src = varying_value(e, gv, ix);
                    if (src) memcpy(g.v, src, (size_t)g.n * sizeof(float));
                    return g;
                }
            }
            value = eval(e, n->a);
        }
        if (n->a->value_type.array_size) {
            int width = glsl_type_width(n->value_type);
            float *data = value.packed && ix >= 0 && ix < n->a->value_type.array_size ?
                value.packed + ix * width : NULL;
            return read_value(n->value_type, data);
        }
        if (value.matrix) {
            g.n = value.matrix;
            if (ix >= 0 && ix < value.matrix)
                for (int i = 0; i < value.matrix; ++i) g.v[i] = value.v[ix * value.matrix + i];
            return g;
        }
        g.n = 1;
        g.scalar = value.scalar;
        if (ix >= 0 && ix < value.n) g.v[0] = value.v[ix];
        return g;
    }
    case N_SWZ: { gval a=eval(e,n->a); g.n=n->swzn; g.scalar=a.scalar; for(int i=0;i<n->swzn;i++)g.v[i]=a.v[n->swz[i]]; return g; }
    case N_NEG: { gval a=eval(e,n->a); g.n=a.n; g.matrix=a.matrix; g.scalar=a.scalar; for(int i=0;i<a.n;i++)g.v[i]=-a.v[i]; return g; }
    case N_NOT: { gval a=eval(e,n->a); g.n=1; g.v[0]=(a.v[0]==0.f)?1.f:0.f; g.scalar=T_BOOL; return g; }
    case N_TERN: { gval c=eval(e,n->a); return eval(e, c.v[0]!=0.f ? n->b : n->c); }
    case N_CMP: {
        int start = e->temp_next;
        gval a=eval(e,n->a);
        if (n->a->value_type.record) {
            glsl_type type = n->a->value_type;
            a = snapshot_value(e, a, type, start);
            gval b = eval(e, n->b);
            int width = glsl_type_width(type);
            int equal = a.packed && b.packed;
            for (int i = 0; equal && i < width; ++i) equal = a.packed[i] == b.packed[i];
            g.v[0] = (float)(n->op == 'E' ? equal : !equal);
            g.scalar = T_BOOL;
            return g;
        }
        if (n->op == 'A' && a.v[0] == 0.f) return (gval){ .n = 1, .scalar = T_BOOL };
        if (n->op == 'O' && a.v[0] != 0.f) return (gval){ .v = {1.f}, .n = 1, .scalar = T_BOOL };
        gval b=eval(e,n->b); float x=a.v[0],y=b.v[0],r=0;
        if (n->op == 'E' || n->op == 'N') {
            int equal = a.n == b.n && a.matrix == b.matrix;
            for (int i = 0; equal && i < a.n; ++i) equal = a.v[i] == b.v[i];
            g.v[0] = (float)(n->op == 'E' ? equal : !equal);
            g.scalar = T_BOOL;
            return g;
        }
        switch(n->op){case '<':r=x<y;break;case '>':r=x>y;break;case 'L':r=x<=y;break;
                      case 'G':r=x>=y;break;case 'E':r=x==y;break;case 'N':r=x!=y;break;
                      case 'O':r=(x!=0.f||y!=0.f);break;case 'A':r=(x!=0.f&&y!=0.f);break;
                      case 'X':r=(x!=0.f)!=(y!=0.f);break;}
        g.n=1; g.v[0]=r?1.f:0.f; g.scalar=T_BOOL; return g;
    }
    case N_BIN: {
        gval left = eval(e, n->a);
        return eval_binary(n->op, left, eval(e, n->b));
    }
    case N_CALL: {
        if (n->function) return execute_call(e, n);
        const char *f=n->name;
        int tt;
        if (kw_type(f, &tt) && tt != T_VOID && tt != T_SAMPLER2D && tt != T_SAMPLERCUBE)
            return eval_constructor(e, n, tt);
        gval a[8]; for(int i=0;i<n->nargs;i++) a[i]=eval(e,n->args[i]);
        if (n->nargs == 1 && (!strcmp(f,"any") || !strcmp(f,"all") || !strcmp(f,"not"))) {
            g.scalar = T_BOOL;
            if (!strcmp(f, "not")) {
                g.n = a[0].n;
                for (int i = 0; i < g.n; ++i) g.v[i] = a[0].v[i] == 0.f;
            } else {
                int all = !strcmp(f,"all"), result = all;
                for (int i = 0; i < a[0].n; ++i)
                    result = all ? result && a[0].v[i] != 0.f : result || a[0].v[i] != 0.f;
                g.v[0] = (float)result;
            }
            return g;
        }
        if (n->nargs == 2) {
            static const char *const names[] = {
                "lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual", "equal", "notEqual"
            };
            for (unsigned op = 0; op < sizeof(names) / sizeof(names[0]); ++op)
                if (!strcmp(f, names[op])) {
                    g.scalar = T_BOOL;
                    g.n = a[0].n < a[1].n ? a[0].n : a[1].n;
                    for (int i = 0; i < g.n; ++i) {
                        float x = a[0].v[i], y = a[1].v[i];
                        switch (op) {
                        case 0: g.v[i] = x < y; break;
                        case 1: g.v[i] = x <= y; break;
                        case 2: g.v[i] = x > y; break;
                        case 3: g.v[i] = x >= y; break;
                        case 4: g.v[i] = x == y; break;
                        case 5: g.v[i] = x != y; break;
                        }
                    }
                    return g;
                }
        }
        if (!strcmp(f,"texture2D")) {
            int unit=(int)a[0].v[0]; const sgl_tex *t = (e->samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)? e->samplers[unit] : 0;
            float out[4]={0,0,0,1}; if(t) sgl_sample(t, a[1].v[0], a[1].v[1], out);
            g.n=4; for(int i=0;i<4;i++)g.v[i]=out[i]; return g;
        }
        if (!strcmp(f,"dot")) { int m=a[0].n<a[1].n?a[0].n:a[1].n; return gconst(g_dot(a[0].v,a[1].v,m)); }
        if (!strcmp(f,"length")) { return gconst(g_sqrt(g_dot(a[0].v,a[0].v,a[0].n))); }
        if (!strcmp(f,"distance")) { float dd[16]; int m=a[0].n; for(int i=0;i<m;i++)dd[i]=a[0].v[i]-a[1].v[i]; return gconst(g_sqrt(g_dot(dd,dd,m))); }
        if (!strcmp(f,"normalize")) { float s=g_dot(a[0].v,a[0].v,a[0].n); float inv=s>0?1.f/g_sqrt(s):0.f; g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]*inv; return g; }
        if (!strcmp(f,"cross")) { g.n=3; g.v[0]=a[0].v[1]*a[1].v[2]-a[0].v[2]*a[1].v[1]; g.v[1]=a[0].v[2]*a[1].v[0]-a[0].v[0]*a[1].v[2]; g.v[2]=a[0].v[0]*a[1].v[1]-a[0].v[1]*a[1].v[0]; return g; }
        if (!strcmp(f,"mix")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float t=(a[2].n==1)?a[2].v[0]:a[2].v[i]; g.v[i]=a[0].v[i]*(1.f-t)+a[1].v[i]*t;} return g; }
        if (!strcmp(f,"clamp")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float lo=(a[1].n==1)?a[1].v[0]:a[1].v[i],hi=(a[2].n==1)?a[2].v[0]:a[2].v[i],x=a[0].v[i]; g.v[i]=x<lo?lo:(x>hi?hi:x);} return g; }
        if (!strcmp(f,"min")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]<y?a[0].v[i]:y;} return g; }
        if (!strcmp(f,"max")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]>y?a[0].v[i]:y;} return g; }
        if (!strcmp(f,"abs")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_abs(a[0].v[i]); return g; }
        if (!strcmp(f,"floor")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_floor(a[0].v[i]); return g; }
        if (!strcmp(f,"ceil")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_ceil(a[0].v[i]); return g; }
        if (!strcmp(f,"fract")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]-g_floor(a[0].v[i]); return g; }
        if (!strcmp(f,"sign")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=(a[0].v[i]>0)-(a[0].v[i]<0); return g; }
        if (!strcmp(f,"sqrt")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_sqrt(a[0].v[i]); return g; }
        if (!strcmp(f,"inversesqrt")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]>0?1.f/g_sqrt(a[0].v[i]):0.f; return g; }
        if (!strcmp(f,"mod")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]-y*g_floor(a[0].v[i]/y);} return g; }
        if (!strcmp(f,"step")) { int m=a[1].n; g.n=m; for(int i=0;i<m;i++){float ed=(a[0].n==1)?a[0].v[0]:a[0].v[i]; g.v[i]=a[1].v[i]<ed?0.f:1.f;} return g; }
        if (!strcmp(f,"smoothstep")) { int m=a[2].n; g.n=m; for(int i=0;i<m;i++){float e0=(a[0].n==1)?a[0].v[0]:a[0].v[i],e1=(a[1].n==1)?a[1].v[0]:a[1].v[i],x=a[2].v[i]; float t=(x-e0)/(e1-e0); t=t<0?0:(t>1?1:t); g.v[i]=t*t*(3.f-2.f*t);} return g; }
        if (!strcmp(f,"reflect")) { int m=a[0].n; float d=g_dot(a[1].v,a[0].v,m); float td=d+d; g.n=m; for(int i=0;i<m;i++)g.v[i]=__builtin_fmaf(-td,a[1].v[i],a[0].v[i]); return g; }
        if (!strcmp(f,"pow")) { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=g_pow(a[0].v[i],y);} return g; }
        if (!strcmp(f,"sin")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_sin(a[0].v[i]); return g; }
        if (!strcmp(f,"cos")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_cos(a[0].v[i]); return g; }
        if (!strcmp(f,"tan")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_tan(a[0].v[i]); return g; }
        if (!strcmp(f,"exp")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_exp(a[0].v[i]); return g; }
        if (!strcmp(f,"log")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_log(a[0].v[i]); return g; }
        if (!strcmp(f,"exp2")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_exp2(a[0].v[i]); return g; }
        if (!strcmp(f,"log2")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_log2(a[0].v[i]); return g; }
        if (!strcmp(f,"radians")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_radians(a[0].v[i]); return g; }
        if (!strcmp(f,"degrees")) { g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_degrees(a[0].v[i]); return g; }
        if (!strcmp(f,"texture2DProj")) {
            int unit=(int)a[0].v[0]; const sgl_tex *t=(e->samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)?e->samplers[unit]:0;
            float q=(a[1].n>=4)?a[1].v[3]:a[1].v[2]; if(q==0.f)q=1.f;
            float out[4]={0,0,0,1}; if(t) sgl_sample(t, a[1].v[0]/q, a[1].v[1]/q, out);
            g.n=4; for(int i=0;i<4;i++)g.v[i]=out[i]; return g;
        }
        if (!strcmp(f,"textureCube")) {   /* crude cube->2D so the 2D rasteriser can serve it */
            int unit=(int)a[0].v[0]; const sgl_tex *t=(e->samplers&&unit>=0&&unit<GLSL_MAX_SAMPLERS)?e->samplers[unit]:0;
            float out[4]={0,0,0,1}; if(t) sample_cube_tex(t, a[1].v[0], a[1].v[1], a[1].v[2], out);
            g.n=4; for(int i=0;i<4;i++)g.v[i]=out[i]; return g;
        }
        /* user-defined function (e.g. ftransform) — builtins above take precedence */

        return g;   /* unknown -> zeros */
    }
    }
    return g;
}

static gval eval(env *e, node *n)
{
    if (!n) return gconst(0.f);
    if (e->discarded) return read_value(n->value_type, NULL);
    if (!e->temp_data) return eval_node(e, n);

    int start = e->temp_next;
    gval value = eval_node(e, n);
    if (e->temp_next == start) return value;

    /* Scalars own their components. Aggregates derived from a temporary can
     * retain just their result range, even when selecting an interior field. */
    e->temp_next = start;
    glsl_type type = n->value_type;
    if (e->discarded) return read_value(type, NULL);
    if ((!type.record && !type.array_size) || !value.packed) return value;
    float *dst = aggregate_space(e, type, 0);
    if (dst != value.packed) copy_components(dst, &value, type);
    return read_value(type, dst);
}

static int glsl_eval_constant(node *expr, float *out)
{
    if (!expr || !out || glsl_type_width(expr->value_type) <= 0) return 0;
    alignas(64) float temporaries[GLSL_TEMP_AGGREGATE_FLOATS];
    env e = { .temp_data = temporaries };
    gval value = eval(&e, expr);
    if (e.discarded || !value_components(&value, expr->value_type)) return 0;
    copy_components(out, &value, expr->value_type);
    return 1;
}

typedef struct {
    shader *sh;
    int function_peak[GLSL_MAX_FUNCTIONS];
} temp_usage;

static int scratch_max(int a, int b)
{
    return a > b ? a : b;
}

static int scratch_width(glsl_type type)
{
    return type.record || type.array_size ? glsl_type_width(type) : 0;
}

static int expression_scratch(temp_usage *usage, const node *n);

static int lvalue_scratch(temp_usage *usage, const node *n)
{
    int peak = 0;
    for (; n && n->k != N_VAR; n = n->a)
        if (n->k == N_INDEX) peak = scratch_max(peak, expression_scratch(usage, n->b));
    return peak;
}

static int body_scratch(temp_usage *usage, int first, int end)
{
    int peak = 0;
    for (int i = first; i < end; ++i) {
        const stmt *s = &usage->sh->body[i];
        peak = scratch_max(peak, lvalue_scratch(usage, s->lvalue));
        peak = scratch_max(peak, expression_scratch(usage, s->expr));
    }
    return peak;
}

static int function_scratch(temp_usage *usage, int index)
{
    int *cached = &usage->function_peak[index];
    if (*cached < 0) {
        const func_def *fn = &usage->sh->funcs[index];
        /* The parser rejects recursive call graphs before measuring scratch. */
        *cached = GLSL_TEMP_AGGREGATE_FLOATS + 1;
        *cached = body_scratch(usage, fn->first, fn->end);
    }
    return *cached;
}

static int call_scratch(temp_usage *usage, const node *n)
{
    const func_def *fn = &usage->sh->funcs[n->function - 1];
    int live = 0, peak = 0;
    for (int i = 0; i < fn->nparam; ++i) {
        const glsl_parameter *p = &fn->params[i];
        int argument = p->mode == GLSL_PARAM_IN ? expression_scratch(usage, n->args[i]) :
            lvalue_scratch(usage, n->args[i]);
        peak = scratch_max(peak, live + argument);
        if (p->mode != GLSL_PARAM_OUT) live += scratch_width(p->type);
        peak = scratch_max(peak, live);
    }
    /* Copy-in scratch is released before reserving the return value. */
    return scratch_max(peak, scratch_width(fn->result) + function_scratch(usage, n->function - 1));
}

static int uses_interface_array(temp_usage *usage, const node *n)
{
    if (n->k != N_VAR || !n->value_type.array_size || n->constant_data) return 0;
    const glvar *var = find_global(usage->sh, n->name);
    return var && (var->qual == Q_UNIFORM || var->qual == Q_VARYING);
}

static int uniform_path_scratch(temp_usage *usage, const node *n)
{
    const glsl_uniform_path *path = n->k == N_UNIFORM_SELECT ? &n->selection->path :
        n->k == N_UNIFORM_AGGREGATE ? &n->aggregate->path : NULL;
    int peak = 0;
    for (int i = 0; path && i < path->nindex; ++i)
        peak = scratch_max(peak, expression_scratch(usage, path->indices[i]));
    return peak;
}

static int expression_scratch(temp_usage *usage, const node *n)
{
    if (!n) return 0;
    int width = scratch_width(n->value_type);
    int peak = 0;
    switch (n->k) {
    case N_VAR:
        return uses_interface_array(usage, n) ? width : 0;
    case N_UNIFORM_MEMBER: case N_UNIFORM_SELECT: case N_UNIFORM_AGGREGATE:
        return scratch_max(width, uniform_path_scratch(usage, n));
    case N_ASSIGNMENT: case N_UPDATE:
        peak = lvalue_scratch(usage, n->a);
        return scratch_max(width, scratch_max(peak, expression_scratch(usage, n->b)));
    case N_INDEX:
        peak = expression_scratch(usage, n->b);
        /* Indexed interface accesses materialize only the requested element. */
        if (uses_interface_array(usage, n->a)) return peak;
        if (n->a->k == N_UNIFORM_MEMBER || n->a->k == N_UNIFORM_SELECT)
            return scratch_max(peak, uniform_path_scratch(usage, n->a));
        return scratch_max(peak, expression_scratch(usage, n->a));
    case N_CMP:
        peak = expression_scratch(usage, n->a);
        if (n->a->k == N_NUM && ((n->op == 'A' && n->a->num == 0.f) ||
                               (n->op == 'O' && n->a->num != 0.f))) return peak;
        width = scratch_width(n->a->value_type);
        return scratch_max(peak, width + expression_scratch(usage, n->b));
    case N_TERN:
        if (n->a->k == N_NUM) return expression_scratch(usage, n->a->num != 0.f ? n->b : n->c);
        break;
    case N_CALL:
        if (n->function) return call_scratch(usage, n);
        break;
    }
    for (int i = 0; i < n->nargs; ++i)
        peak = scratch_max(peak, expression_scratch(usage, n->args[i]));
    if (n->k == N_STRUCT_CONSTRUCT) return width + peak;
    peak = scratch_max(peak, expression_scratch(usage, n->a));
    peak = scratch_max(peak, expression_scratch(usage, n->b));
    return scratch_max(peak, expression_scratch(usage, n->c));
}

static int glsl_temp_storage_fits(shader *sh)
{
    if (!sh->aggregate_layout && !sh->nfuncs) return 1;
    temp_usage usage = { .sh = sh };
    for (int i = 0; i < sh->nfuncs; ++i) usage.function_peak[i] = -1;
    if (body_scratch(&usage, 0, sh->main_end) > GLSL_TEMP_AGGREGATE_FLOATS) return 0;
    for (int i = 0; i < sh->nfuncs; ++i)
        if (scratch_width(sh->funcs[i].result) + function_scratch(&usage, i) > GLSL_TEMP_AGGREGATE_FLOATS)
            return 0;
    return 1;
}

static void write_lvalue(env *e, const char *name, int index, int *swz, int swzn, gval val)
{
    float *dst = NULL;
    int dstn = 0, matrix = 0;
    if (!strcmp(name, "gl_PointSize")) { e->point_size = val.v[0]; return; }
    if (!strcmp(name,"gl_Position")) { if (e->stage != 0) return; dst=e->clip; dstn=4; }
    else if (!strcmp(name,"gl_FragColor")) { if (e->stage != 1) return; dst=e->fragcolor; dstn=4; }
    else {
        glvar *gv=find_global(e->sh,name);
        if (gv && gv->qual == Q_VARYING && e->stage == 0) {
            int element = gv->arr && index >= 0 ? index : 0;
            if (gv->arr && element >= gv->arr) return;
            dstn = type_comp(gv->type);
            if (gv->uoffset >= 0) {
                dst = e->private_vary + gv->uoffset + element * dstn;
            } else {
                int offset = vary_slot(e->prog, name, element, NULL);
                if (offset < 0) return;
                dst = e->varying_out + offset;
            }
            matrix = type_matrix_dim(gv->type);
            if (gv->arr) index = -1;
        } else {
            int li = local_slot(e, name, 1);
            if (li < 0) return;
            gval *local = &e->locals[li].val;
            if (index < 0 && !swzn) {
                local->n = val.n;
                local->matrix = val.matrix;
                local->scalar = val.scalar;
            }
            if (!local->n && swzn) local->n = 4;
            dst = local->v;
            dstn = local->n;
            matrix = local->matrix;
        }
    }
    if (!dst) return;
    if (index >= 0) {
        int width = matrix ? matrix : 1;
        if (index >= dstn / width) return;
        dst += index * width;
        dstn = width;
    }
    if (swzn) {
        for (int i = 0; i < swzn; ++i)
            if (swz[i] < dstn && (val.n == 1 || i < val.n))
                dst[swz[i]] = val.v[val.n == 1 ? 0 : i];
    } else {
        for (int i = 0; i < val.n && i < dstn; ++i) dst[i] = val.v[i];
    }
}

static gval exec_body(env *e, int first, int end)
{
    int temporary_base = e->temp_next;
    for (int i = first; i < end && !e->discarded; ) {
        e->temp_next = temporary_base;
        stmt *s = &e->sh->body[i++];
        if (s->k == S_JUMP || (s->k == S_BRANCH && eval(e, s->expr).v[0] == 0.f)) {
            i = s->idx;
            continue;
        }
        if (s->k == S_DISCARD) {
            if (!s->expr || eval(e, s->expr).v[0] != 0.f) e->discarded = 1;
            continue;
        }
        if (s->k == S_DECL) {
            int li = local_slot(e, s->name, 1);
            if (li < 0) { e->discarded = 1; break; }
            if (s->value_type.record || s->value_type.array_size) {
                gval v = eval(e, s->expr);
                gval *local = &e->locals[li].val;
                float *dst = local->scalar == T_STRUCT ? local->packed : NULL;
                if (!dst) dst = aggregate_space(e, s->value_type, 1);
                if (s->expr) copy_components(dst, &v, s->value_type);
                else if (dst) memset(dst, 0, (size_t)glsl_type_width(s->value_type) * sizeof(float));
                *local = read_value(s->value_type, dst);
            } else {
                gval v = { .n = type_comp(s->type), .matrix = type_matrix_dim(s->type),
                           .scalar = type_scalar(s->type) };
                if (s->expr) v = eval(e, s->expr);
                v.scalar = type_scalar(s->type);
                e->locals[li].val = v;
            }
        } else if (s->k == S_ASSIGN) {
            gval value = eval(e, s->expr);
            write_lvalue(e, s->name, s->idx, s->swz, s->swzn, value);
        } else if (s->k == S_STORE) {
            glsl_type type = s->lvalue->value_type;
            value_ref dst = shader_lvalue(e, s->lvalue);
            gval left = s->idx ? read_ref(dst, type) : (gval){0};
            gval value = eval(e, s->expr);
            if (s->idx) value = eval_binary(s->idx, left, value);
            write_ref(dst, &value, type);
        } else if (s->k == S_EXPR) {
            (void)eval(e, s->expr);
        } else if (s->k == S_RETURN) {
            return eval(e, s->expr);
        }
    }
    return gconst(0.f);
}

static void execute_with_aggregate_storage(env *e)
{
    alignas(64) float locals[GLSL_LOCAL_AGGREGATE_FLOATS];
    alignas(64) float temporaries[GLSL_TEMP_AGGREGATE_FLOATS];
    e->local_data = locals;
    e->temp_data = temporaries;
    (void)exec_body(e, 0, e->sh->main_end);
}

static void run_shader(env *e)
{
    e->local_next = e->temp_next = e->call_depth = 0;
    e->local_data = e->temp_data = NULL;
    e->point_size = 1.f;
    if (e->sh->aggregate_layout || e->sh->nfuncs)
        execute_with_aggregate_storage(e);
    else
        (void)exec_body(e, 0, e->sh->main_end);
}

/* ================= flat bytecode IR ================= */
/* builtin compute in glsl.c; compiler + executor moved to glsl_ir.c */
gval ir_do_builtin(int id, const gval *a, int nargs, const sgl_tex *const *samplers)
{
    gval g; memset(&g,0,sizeof g); g.n=1; (void)nargs;
    switch (id) {
    case BI_TEXTURE2D: { int u=(int)a[0].v[0]; const sgl_tex *t=(u>=0&&u<GLSL_MAX_SAMPLERS)?samplers[u]:0;
        float o[4]={0,0,0,1}; if(t) sgl_sample(t,a[1].v[0],a[1].v[1],o); g.n=4; for(int i=0;i<4;i++)g.v[i]=o[i]; return g; }
    case BI_DOT: { int m=a[0].n<a[1].n?a[0].n:a[1].n; return gconst(g_dot(a[0].v,a[1].v,m)); }
    case BI_LENGTH: { return gconst(g_sqrt(g_dot(a[0].v,a[0].v,a[0].n))); }
    case BI_DISTANCE: { float dd[16]; int m=a[0].n; for(int i=0;i<m;i++)dd[i]=a[0].v[i]-a[1].v[i]; return gconst(g_sqrt(g_dot(dd,dd,m))); }
    case BI_NORMALIZE: { float s=g_dot(a[0].v,a[0].v,a[0].n); float iv=s>0?1.f/g_sqrt(s):0.f; g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]*iv; return g; }
    case BI_CROSS: g.n=3; g.v[0]=a[0].v[1]*a[1].v[2]-a[0].v[2]*a[1].v[1]; g.v[1]=a[0].v[2]*a[1].v[0]-a[0].v[0]*a[1].v[2]; g.v[2]=a[0].v[0]*a[1].v[1]-a[0].v[1]*a[1].v[0]; return g;
    case BI_MIX: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float t=(a[2].n==1)?a[2].v[0]:a[2].v[i]; g.v[i]=a[0].v[i]*(1.f-t)+a[1].v[i]*t;} return g; }
    case BI_CLAMP: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float lo=(a[1].n==1)?a[1].v[0]:a[1].v[i],hi=(a[2].n==1)?a[2].v[0]:a[2].v[i],x=a[0].v[i]; g.v[i]=x<lo?lo:(x>hi?hi:x);} return g; }
    case BI_MIN: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]<y?a[0].v[i]:y;} return g; }
    case BI_MAX: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]>y?a[0].v[i]:y;} return g; }
    case BI_ABS: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_abs(a[0].v[i]); return g;
    case BI_FLOOR: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_floor(a[0].v[i]); return g;
    case BI_CEIL: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_ceil(a[0].v[i]); return g;
    case BI_FRACT: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]-g_floor(a[0].v[i]); return g;
    case BI_SIGN: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=(a[0].v[i]>0)-(a[0].v[i]<0); return g;
    case BI_SQRT: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_sqrt(a[0].v[i]); return g;
    case BI_INVERSESQRT: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=a[0].v[i]>0?1.f/g_sqrt(a[0].v[i]):0.f; return g;
    case BI_MOD: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=a[0].v[i]-y*g_floor(a[0].v[i]/y);} return g; }
    case BI_STEP: { int m=a[1].n; g.n=m; for(int i=0;i<m;i++){float ed=(a[0].n==1)?a[0].v[0]:a[0].v[i]; g.v[i]=a[1].v[i]<ed?0.f:1.f;} return g; }
    case BI_SMOOTHSTEP: { int m=a[2].n; g.n=m; for(int i=0;i<m;i++){float e0=(a[0].n==1)?a[0].v[0]:a[0].v[i],e1=(a[1].n==1)?a[1].v[0]:a[1].v[i],x=a[2].v[i]; float t=(x-e0)/(e1-e0); t=t<0?0:(t>1?1:t); g.v[i]=t*t*(3.f-2.f*t);} return g; }
    case BI_REFLECT: { int m=a[0].n; float d=g_dot(a[1].v,a[0].v,m); float td=d+d; g.n=m; for(int i=0;i<m;i++)g.v[i]=__builtin_fmaf(-td,a[1].v[i],a[0].v[i]); return g; }
    case BI_POW: { int m=a[0].n; g.n=m; for(int i=0;i<m;i++){float y=(a[1].n==1)?a[1].v[0]:a[1].v[i]; g.v[i]=g_pow(a[0].v[i],y);} return g; }
    case BI_SIN: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_sin(a[0].v[i]); return g;
    case BI_COS: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_cos(a[0].v[i]); return g;
    case BI_TAN: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_tan(a[0].v[i]); return g;
    case BI_EXP: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_exp(a[0].v[i]); return g;
    case BI_LOG: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_log(a[0].v[i]); return g;
    case BI_EXP2: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_exp2(a[0].v[i]); return g;
    case BI_LOG2: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_log2(a[0].v[i]); return g;
    case BI_RADIANS: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_radians(a[0].v[i]); return g;
    case BI_DEGREES: g.n=a[0].n; for(int i=0;i<a[0].n;i++)g.v[i]=g_degrees(a[0].v[i]); return g;
    case BI_TEXTURE2DPROJ: { int u=(int)a[0].v[0]; const sgl_tex *t=(u>=0&&u<GLSL_MAX_SAMPLERS)?samplers[u]:0; float q=(a[1].n>=4)?a[1].v[3]:a[1].v[2]; if(q==0.f)q=1.f; float o[4]={0,0,0,1}; if(t) sgl_sample(t,a[1].v[0]/q,a[1].v[1]/q,o); g.n=4; for(int i=0;i<4;i++)g.v[i]=o[i]; return g; }
    case BI_TEXTURECUBE: { int u=(int)a[0].v[0]; const sgl_tex *t=(u>=0&&u<GLSL_MAX_SAMPLERS)?samplers[u]:0; float o[4]={0,0,0,1}; if(t) sample_cube_tex(t,a[1].v[0],a[1].v[1],a[1].v[2],o); g.n=4; for(int i=0;i<4;i++)g.v[i]=o[i]; return g; }
    }
    return g;
}

/* ---- executor (compiler in glsl_ir.c) ---- */
int ir_run_fragment_u(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], const float *ustore, float rgba[4])
{
    if (!ustore) ustore = p->ustore;
    ir_prog *ir=&p->fs_ir;
    gval reg[IR_MAXREG];
    for (int i=0;i<ir->nlocal;i++){ reg[i].n=1; reg[i].v[0]=0; }   /* locals start zeroed */
    rgba[0]=rgba[1]=rgba[2]=rgba[3]=0; rgba[3]=1;
    int discarded=0;
    for (int ip=0; ip<ir->ninst; ++ip) {
        ir_inst *o=&ir->inst[ip];
        switch (o->op) {
        case IR_LOADK: { gval *d=&reg[o->dst]; d->n=1; d->v[0]=o->k; break; }
        case IR_LOADZ: { gval *d=&reg[o->dst]; d->n=o->i0; for(int i=0;i<o->i0&&i<16;i++)d->v[i]=0; break; }
        case IR_LOADFC: { /* gl_FragCoord for scalar path */
            gval *d=&reg[o->dst]; d->n=4;
            d->v[0]=sgl_scalar_frag_x; d->v[1]=sgl_scalar_frag_y; d->v[2]=0.f; d->v[3]=1.f; break; }
        case IR_LOADV: { gval *d=&reg[o->dst]; d->n=o->i1; for(int i=0;i<o->i1;i++)d->v[i]=varying[o->i0+i]; break; }
        case IR_LOADU: { gval *d=&reg[o->dst]; int ui=o->i0; d->n=o->i1; for(int i=0;i<o->i1;i++)d->v[i]=ustore[p->uni[ui].offset+i]; break; }
        case IR_LOADS: { gval *d=&reg[o->dst]; d->n=1; d->v[0]=(float)p->uni[o->i0].unit; break; }
        case IR_SWZ: { gval *s=&reg[o->a]; gval *d=&reg[o->dst]; gval t; t.n=o->swzn; for(int i=0;i<o->swzn;i++)t.v[i]=s->v[o->swz[i]]; *d=t; break; }
        case IR_NEG: { gval *s=&reg[o->a]; gval *d=&reg[o->dst]; d->n=s->n; for(int i=0;i<s->n;i++)d->v[i]=-s->v[i]; break; }
        case IR_NOT: { gval *s=&reg[o->a]; gval *d=&reg[o->dst]; d->n=1; d->v[0]=(s->v[0]==0.f)?1.f:0.f; break; }
        case IR_INDEX: { gval *s=&reg[o->a]; gval *d=&reg[o->dst]; int ix=o->i0;
            if (s->n==16){ d->n=4; for(int i=0;i<4;i++)d->v[i]=(ix>=0&&ix<4)?s->v[ix*4+i]:0.f; } else { d->n=1; d->v[0]=(ix>=0&&ix<s->n)?s->v[ix]:0.f; } break; }
        case IR_CMP: { gval *a=&reg[o->a],*b=&reg[o->b]; gval *d=&reg[o->dst]; float x=a->v[0],y=b->v[0],r=0;
            switch(o->i0){case '<':r=x<y;break;case '>':r=x>y;break;case 'L':r=x<=y;break;case 'G':r=x>=y;break;case 'E':r=x==y;break;case 'N':r=x!=y;break;case 'O':r=(x!=0.f||y!=0.f);break;case 'A':r=(x!=0.f&&y!=0.f);break;}
            d->n=1; d->v[0]=r?1.f:0.f; break; }
        case IR_TERN: { gval *cnd=&reg[o->a]; *(&reg[o->dst]) = (cnd->v[0]!=0.f)? reg[o->b] : reg[o->c]; break; }
        case IR_BIN: { gval *a=&reg[o->a],*b=&reg[o->b]; gval *d=&reg[o->dst]; int op=o->i0;
            if (op=='*' && a->n==16 && b->n==4){ gval t; t.n=4; g_matvec(a->v, b->v, t.v, 4); *d=t; break; }
            int n1=a->n,n2=b->n,rn=n1>n2?n1:n2; gval t; t.n=rn;
            for(int i=0;i<rn;i++){ float x=(n1==1)?a->v[0]:a->v[i]; float y=(n2==1)?b->v[0]:b->v[i];
                switch(op){case '+':t.v[i]=x+y;break;case '-':t.v[i]=x-y;break;case '*':t.v[i]=x*y;break;case '/':t.v[i]=y!=0.f?x/y:0.f;break;} }
            *d=t; break; }
        case IR_CONSTRUCT: { gval *d=&reg[o->dst]; int want=o->i0; float flat[16]; int fn=0;
            for(int i=0;i<o->nargs;i++){ gval *s=&reg[o->args[i]]; for(int j=0;j<s->n&&fn<16;j++)flat[fn++]=s->v[j]; }
            d->n=want; if(fn==1){for(int i=0;i<want;i++)d->v[i]=flat[0];} else {for(int i=0;i<want;i++)d->v[i]=(i<fn)?flat[i]:0.f;} break; }
        case IR_BUILTIN: { gval ar[8]; for(int i=0;i<o->nargs;i++)ar[i]=reg[o->args[i]]; reg[o->dst]=ir_do_builtin(o->i0,ar,o->nargs,samplers); break; }
        case IR_STOREL: { gval *d=&reg[o->dst]; gval *v=&reg[o->a];
            if (o->swzn){ for(int i=0;i<o->swzn;i++) d->v[(int)o->swz[i]]=(v->n==1)?v->v[0]:v->v[i]; if(d->n<4)d->n=4; }
            else { d->n=v->n; for(int i=0;i<v->n;i++)d->v[i]=v->v[i]; if(o->i0==-2 && o->i1>d->n)d->n=o->i1; } break; }
        case IR_STOREF: { gval *v=&reg[o->a];
            if (o->swzn){ for(int i=0;i<o->swzn;i++) rgba[(int)o->swz[i]]=(v->n==1)?v->v[0]:v->v[i]; }
            else { for(int i=0;i<v->n&&i<4;i++) rgba[i]=v->v[i]; } break; }
        case IR_DISCARD: if(o->a<0 || reg[o->a].v[0]!=0.f){ discarded=1; goto done; } break;
        }
    }
done:
    return discarded ? 0 : 1;
}

int ir_run_fragment(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float rgba[4])
{
    return ir_run_fragment_u(p, varying, samplers, p->ustore, rgba);
}

/* SIMT executor (A3) moved to glsl_simt.c */

/* ---------------- public API ---------------- */
glsl_program *glsl_program_create(void){ glsl_program *p=(glsl_program*)malloc(sizeof(glsl_program)); if(p) memset(p,0,sizeof(*p)); return p; }
static void glsl_dbg_unregister(glsl_program *p);   /* fwd: drop from the workload registry */
void glsl_program_destroy(glsl_program *p)
{
    if (!p) return;
    glsl_dbg_unregister(p);
    arena_free(&p->vs.ast_arena);
    arena_free(&p->fs.ast_arena);
    free(p->vs.globals);
    free(p->fs.globals);
    free(p->uni);
    ir_free(&p->fs_ir);
    ir_free(&p->vs_ir);
    free(p);
}
static int glsl_src_contains(const char *s, const char *needle)
{ int n=0; while(needle[n])++n; for(;*s;++s) if(!strncmp(s,needle,(size_t)n))return 1; return 0; }

int glsl_attach_source(glsl_program *p, int stage, const char *src, char *err, int errlen)
{
    shader *sh = stage==0 ? &p->vs : &p->fs;
    if (glsl_link_dump && stage == 1 && src) {   /* dump the exact gl4es-generated FS GLSL */
        printf("[fssrc] >>>>>>>>>>\n%s\n[fssrc] <<<<<<<<<<\n", src);
    }
    if (glsl_link_dump && stage == 0 && src && glsl_src_contains(src, "_gl4es_Vertex_ProgramEnv_17"))
        printf("[vssrc-interaction] >>>>>>>>>>\n%s\n[vssrc-interaction] <<<<<<<<<<\n", src);
    arena_free(&sh->ast_arena);   /* reclaim a prior parse's AST before re-parsing this stage */
    free(sh->globals);
    return parse_shader(sh, stage, src, err, errlen);
}

int glsl_try_compile(int stage, const char *src, char *err, int errlen)
{
    shader *sh = (shader *)malloc(sizeof(shader));
    if (!sh) return 0;
    int ok = parse_shader(sh, stage, src, err, errlen);
    arena_free(&sh->ast_arena);                     /* was leaking the whole probe AST */
    free(sh->globals);
    free(sh);
    return ok;
}

void glsl_record_attrib_binding(glsl_attrib_binding bindings[GLSL_MAX_ATTRIBS],
                                int *count, int index, const char *name)
{
    if (index < 0 || index >= GLSL_MAX_ATTRIBS || !name) return;
    size_t len = strlen(name);
    if (len >= sizeof(bindings[0].name)) return;

    for (int i = 0; i < *count; ++i) {
        if (!strcmp(bindings[i].name, name)) {
            bindings[i].index = index;
            return;
        }
    }
    if (*count == GLSL_MAX_ATTRIBS) return;
    glsl_attrib_binding *binding = &bindings[(*count)++];
    memcpy(binding->name, name, len + 1);
    binding->index = index;
}

void glsl_bind_attrib(glsl_program *p, int index, const char *name)
{
    glsl_record_attrib_binding(p->abind, &p->nabind, index, name);
}

int glsl_link_dump = 0;   /* when set, print each linked FS's fingerprint at link */

static uint32_t glsl_ir_signature(const ir_prog *ir)
{
    uint32_t h = 2166136261u;
#define HSIG(V) do { uint32_t _v=(uint32_t)(V); for(int _b=0;_b<4;++_b){h^=(_v>>(8*_b))&255u;h*=16777619u;} } while(0)
    HSIG(ir->ninst); HSIG(ir->nreg); HSIG(ir->nlocal);
    for (int i=0;i<ir->ninst;++i) {
        const ir_inst *o=&ir->inst[i];
        HSIG(o->op); HSIG(o->dst); HSIG(o->a); HSIG(o->b); HSIG(o->c);
        HSIG(o->nargs); for(int j=0;j<8;++j) HSIG(o->args[j]);
        HSIG(o->i0); HSIG(o->i1); HSIG(o->swzn);
        for(int j=0;j<4;++j) HSIG(o->swz[j]);
        union { float f; uint32_t u; } k={o->k}; HSIG(k.u);
    }
#undef HSIG
    return h;
}

/* Shader-workload registry (active with glsl_link_dump): track linked programs so
 * the per-frame report (glsl_dbg_workload_report) can rank them by REAL fragment
 * cost — the archetype-specialisation work-list. */
#define GLSL_DBG_MAXPROG 128
static glsl_program *g_dbg_progs[GLSL_DBG_MAXPROG];
static int g_dbg_nprogs;
static int g_dbg_prog_seq;

static void glsl_dbg_register(glsl_program *p)
{
    for (int i = 0; i < g_dbg_nprogs; ++i) if (g_dbg_progs[i] == p) return;
    if (g_dbg_nprogs < GLSL_DBG_MAXPROG) g_dbg_progs[g_dbg_nprogs++] = p;
}

static void glsl_dbg_unregister(glsl_program *p)
{
    for (int i = 0; i < g_dbg_nprogs; ++i)
        if (g_dbg_progs[i] == p) { g_dbg_progs[i] = g_dbg_progs[--g_dbg_nprogs]; return; }
}

/* Record one draw's blend class against its program (glsl_link_dump only):
 * cls 0=opaque (blend off), 1=additive, 2=alpha/other. Resolves whether a hot
 * shader is opaque surface shading or additive light overdraw. */
void glsl_dbg_record_draw_class(glsl_program *p, int cls)
{
    if (!glsl_link_dump || !p) return;
    if (cls == 0) p->dbg_draws_opaque++;
    else if (cls == 1) p->dbg_draws_add++;
    else p->dbg_draws_alpha++;
}

/* Registry totals for callers that render this themselves (the on-screen stats
 * overlay) rather than parsing the [fswork] serial dump. Counts only programs
 * that actually shaded a fragment -- "linked but never used" is noise on a HUD.
 * nkernel is how many of those ran a specialised kernel rather than the VM,
 * which is the single number that says whether shader specialisation is
 * covering the real workload. */
void glsl_dbg_workload_totals(int *nprogs, int *nkernel,
                              unsigned long *frags_kernel, unsigned long *frags_vm)
{
    int np = 0, nk = 0;
    unsigned long fk = 0, fv = 0;
    for (int i = 0; i < g_dbg_nprogs; ++i) {
        glsl_program *p = g_dbg_progs[i];
        if (!p) continue;
        unsigned long f = p->dbg_frags_kernel + p->dbg_frags_vm;
        if (!f) continue;
        ++np;
        if (p->dbg_kernel_name) ++nk;
        fk += p->dbg_frags_kernel;
        fv += p->dbg_frags_vm;
    }
    if (nprogs) *nprogs = np;
    if (nkernel) *nkernel = nk;
    if (frags_kernel) *frags_kernel = fk;
    if (frags_vm) *frags_vm = fv;
}

void glsl_dbg_workload_report(void)
{
    if (!g_dbg_nprogs) return;
    unsigned long total = 0;
    for (int i = 0; i < g_dbg_nprogs; ++i)
        if (g_dbg_progs[i]) total += g_dbg_progs[i]->dbg_frags_kernel + g_dbg_progs[i]->dbg_frags_vm;
    if (!total) return;
    printf("[fswork] === shader workload (cumulative frags=%lu) ===\n", total);
    /* non-destructive selection-rank by total frags desc; N is tiny (<=128). */
    char done[GLSL_DBG_MAXPROG];
    for (int i = 0; i < g_dbg_nprogs; ++i) done[i] = 0;
    for (int rank = 0; rank < g_dbg_nprogs; ++rank) {
        int best = -1; unsigned long bestf = 0;
        for (int i = 0; i < g_dbg_nprogs; ++i) {
            if (done[i] || !g_dbg_progs[i]) continue;
            unsigned long f = g_dbg_progs[i]->dbg_frags_kernel + g_dbg_progs[i]->dbg_frags_vm;
            if (best < 0 || f > bestf) { bestf = f; best = i; }
        }
        if (best < 0) break;
        done[best] = 1;
        glsl_program *p = g_dbg_progs[best];
        unsigned long f = p->dbg_frags_kernel + p->dbg_frags_vm;
        if (f == 0) continue;   /* linked but never shaded a fragment this run */
        printf("[fswork]  id=%d %3lu%% frags=%lu (kernel=%lu vm=%lu) path=%s ninst=%d nvaryf=%d nuni=%d draws[op=%lu add=%lu alpha=%lu]\n",
               p->dbg_id, f * 100 / total, f, p->dbg_frags_kernel, p->dbg_frags_vm,
               p->dbg_kernel_name ? p->dbg_kernel_name : "VM",
               p->fs_ir.ninst, p->nvaryfloats, p->nuni,
               p->dbg_draws_opaque, p->dbg_draws_add, p->dbg_draws_alpha);
    }
}

static int link_error(char *err, int errlen, const char *message)
{
    if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", message);
    return 0;
}

static __attribute__((noinline)) int assign_attrib_locations(glsl_program *p, char *err, int errlen)
{
    unsigned occupied = 0;
    for (int i = 0; i < p->vs.nglob; ++i) {
        glvar *g = &p->vs.globals[i];
        if (g->qual != Q_ATTRIB) continue;
        g->location = -1;
        int matrix = type_matrix_dim(g->type);
        if (g->arr || (!matrix && (g->type < T_FLOAT || g->type > T_VEC4)))
            return link_error(err, errlen, "unsupported vertex attribute type");
        if (!(g->use & GLSL_READ)) continue;
        int columns = matrix ? matrix : 1;
        for (int b = 0; b < p->nabind; ++b) {
            if (strcmp(g->name, p->abind[b].name)) continue;
            int location = p->abind[b].index;
            if (location > GLSL_MAX_ATTRIBS - columns)
                return link_error(err, errlen, "attribute binding exceeds the last location");
            unsigned mask = ((1u << columns) - 1u) << location;
            if (occupied & mask) return link_error(err, errlen, "active attribute bindings overlap");
            g->location = location;
            occupied |= mask;
            break;
        }
    }

    for (int columns = 4; columns >= 1; --columns)
        for (int i = 0; i < p->vs.nglob; ++i) {
            glvar *g = &p->vs.globals[i];
            if (g->qual != Q_ATTRIB || g->location >= 0 || !(g->use & GLSL_READ)) continue;
            int matrix = type_matrix_dim(g->type);
            if ((matrix ? matrix : 1) != columns) continue;
            unsigned mask = (1u << columns) - 1u;
            int location = 0;
            while (location <= GLSL_MAX_ATTRIBS - columns && (occupied & (mask << location)))
                ++location;
            if (location > GLSL_MAX_ATTRIBS - columns)
                return link_error(err, errlen, "too many contiguous vertex attribute locations");
            g->location = location;
            occupied |= mask << location;
        }
    return 1;
}

static glsl_pack_shape pack_shape(int type, int count)
{
    switch (type_matrix_dim(type)) {
    case 4: return (glsl_pack_shape){ GLSL_PACK_MAT4, 4, 4 * count };
    case 3: return (glsl_pack_shape){ GLSL_PACK_MAT3, 3, 3 * count };
    case 2: return (glsl_pack_shape){ GLSL_PACK_MAT2, 4, 2 * count };
    }
    switch (type_comp(type)) {
    case 4: return (glsl_pack_shape){ GLSL_PACK_VEC4, 4, count };
    case 3: return (glsl_pack_shape){ GLSL_PACK_VEC3, 3, count };
    case 2: return (glsl_pack_shape){ GLSL_PACK_VEC2, 2, count };
    default: return (glsl_pack_shape){ GLSL_PACK_SCALAR, 1, count };
    }
}

static glvar *find_vertex_varying(shader *vs, const glvar *fragment, int *alias)
{
    *alias = 0;
    glvar *vertex = find_global(vs, fragment->name);
    if (vertex && vertex->qual == Q_VARYING) return vertex;
    /* The gl4es ARB translator can use an array on one side of the boundary
     * and individual suffixed declarations on the other. */
    int element;
    size_t length = varying_array_alias(fragment->name, &element);
    if (!length || fragment->arr) return NULL;
    for (int i = 0; i < vs->nglob; ++i) {
        glvar *candidate = &vs->globals[i];
        if (candidate->qual != Q_VARYING || candidate->arr <= element ||
            strlen(candidate->name) != length || strncmp(candidate->name, fragment->name, length))
            continue;
        *alias = 1;
        return candidate;
    }
    return NULL;
}

static __attribute__((noinline)) int link_varyings(glsl_program *p, char *err, int errlen)
{
    p->nvary = p->nvaryfloats = p->vs.private_vary_floats = 0;
    for (int i = 0; i < p->vs.nglob; ++i)
        if (p->vs.globals[i].qual == Q_VARYING) {
            p->vs.globals[i].use &= ~GLSL_INTERPOLATE;
            p->vs.globals[i].uoffset = -1;
        }
    for (int i = 0; i < p->fs.nglob; ++i) {
        glvar *input = &p->fs.globals[i];
        if (input->qual != Q_VARYING) continue;
        int alias;
        glvar *output = find_vertex_varying(&p->vs, input, &alias);
        if (output && (output->type != input->type || (!alias && output->arr != input->arr)))
            return link_error(err, errlen, "varying declarations disagree between stages");
        if (!(input->use & GLSL_READ)) continue;
        if (!output) return link_error(err, errlen, "fragment varying is missing from the vertex shader");
        if (output->use & (GLSL_READ | GLSL_WRITE)) output->use |= GLSL_INTERPOLATE;
    }

    glsl_pack_shape shapes[GLSL_MAX_VARYING_FLOATS + 3];
    int nshape = 0;
    for (int i = 0; i < p->vs.nglob; ++i) {
        glvar *var = &p->vs.globals[i];
        if (var->qual != Q_VARYING) continue;
        int comp = type_comp(var->type), count = var->arr ? var->arr : 1;
        if (var->use & GLSL_INTERPOLATE) {
            if (count > (GLSL_MAX_VARYING_FLOATS - p->nvaryfloats) / comp)
                return link_error(err, errlen, "varying storage exceeded");
            shapes[nshape++] = pack_shape(var->type, count);
            int v = p->nvary++;
            strcpy(p->vary[v].name, var->name);
            p->vary[v].comp = comp;
            p->vary[v].arr = count;
            p->vary[v].offset = p->nvaryfloats;
            p->nvaryfloats += comp * count;
        } else if (var->use & GLSL_READ) {
            if (count > (GLSL_PRIVATE_VARY_FLOATS - p->vs.private_vary_floats) / comp)
                return link_error(err, errlen, "vertex-only varying storage exceeded");
            var->uoffset = p->vs.private_vary_floats;
            p->vs.private_vary_floats += comp * count;
        }
    }
    if (p->fs.frag_builtins & GLSL_USE_FRAGCOORD) shapes[nshape++] = pack_shape(T_VEC4, 1);
    if (p->fs.frag_builtins & GLSL_USE_POINTCOORD) shapes[nshape++] = pack_shape(T_VEC2, 1);
    if (p->fs.frag_builtins & GLSL_USE_FRONTFACING) shapes[nshape++] = pack_shape(T_BOOL, 1);
    if (!glsl_pack_fits(shapes, nshape, GLSL_MAX_VARYING_FLOATS / 4))
        return link_error(err, errlen, "varyings do not fit the vec4 register budget");
    return 1;
}

typedef struct {
    int components, shape_count;
    glsl_pack_shape shapes[4 * GLSL_MAX_UNIFORM_VECTORS];
} uniform_stage_budget;

typedef struct {
    int floats, sampler_count, sampler_elements;
    uniform_stage_budget stages[2];
} uniform_link_state;

static int struct_declarations_match(const glsl_struct *a, const glsl_struct *b)
{
    if (!a || !b) return a == b;
    if (strcmp(a->name, b->name)) return 0;
    const glsl_struct_field *fa = a->fields, *fb = b->fields;
    for (; fa && fb; fa = fa->next, fb = fb->next) {
        if (strcmp(fa->name, fb->name) || fa->type != fb->type ||
            fa->array_size != fb->array_size || !struct_declarations_match(fa->record, fb->record))
            return 0;
    }
    return !fa && !fb;
}

static int fixed_gl4es_sampler(const char *name)
{
    /* Preserve units encoded in gl4es ARB-translator uniforms. */
    static const char tex2d[] = "_gl4es_Sampler2D_", cube[] = "_gl4es_SamplerCube_";
    const char *suffix;
    if (!strncmp(name, tex2d, sizeof(tex2d) - 1))
        suffix = name + sizeof(tex2d) - 1;
    else if (!strncmp(name, cube, sizeof(cube) - 1))
        suffix = name + sizeof(cube) - 1;
    else
        return -1;
    if (*suffix < '0' || *suffix > '9') return -1;
    int unit = 0;
    while (*suffix >= '0' && *suffix <= '9' && unit < GLSL_MAX_SAMPLERS)
        unit = unit * 10 + (*suffix++ - '0');
    return !*suffix && unit < GLSL_MAX_SAMPLERS ? unit : -1;
}

static int add_linked_uniform(glsl_program *p, uniform_link_state *state, int stage,
                              const char *name, int type, int array_size, int *slot,
                              char *err, int errlen)
{
    int sampler = type == T_SAMPLER2D || type == T_SAMPLERCUBE;
    int count = array_size ? array_size : 1;
    int storage = 0;
    if (!sampler) {
        uniform_stage_budget *budget = &state->stages[stage];
        int comp = type_comp(type);
        if (count > (4 * GLSL_MAX_UNIFORM_VECTORS - budget->components) / comp)
            return link_error(err, errlen, "shader uniform component budget exceeded");
        storage = comp * count;
        budget->components += storage;
        budget->shapes[budget->shape_count++] = pack_shape(type, count);
    } else if (!stage) {
        return link_error(err, errlen, "vertex texture samplers are unsupported");
    }

    *slot = find_uniform(p, name);
    if (*slot >= 0) return 1;
    if (sampler && count > GLSL_MAX_SAMPLERS - state->sampler_count)
        return link_error(err, errlen, "combined sampler budget exceeded");
    if (storage > GLSL_USTORE_FLOATS - state->floats)
        return link_error(err, errlen, "uniform storage exceeded");
    if (p->nuni == p->uniform_capacity) {
        int capacity = p->uniform_capacity ? 2 * p->uniform_capacity : 16;
        glsl_uniform_slot *grown = realloc(p->uni, (size_t)capacity * sizeof(*grown));
        if (!grown) return link_error(err, errlen, "out of memory for uniforms");
        p->uni = grown;
        p->uniform_capacity = capacity;
    }
    *slot = p->nuni++;
    glsl_uniform_slot *u = &p->uni[*slot];
    *u = (glsl_uniform_slot){ .type = type, .array_size = count,
        .declared_array = array_size != 0, .is_sampler = sampler, .fixed_unit = -1 };
    strcpy(u->name, name);
    if (sampler) {
        u->offset = count > 1 ? state->sampler_elements : -1;
        state->sampler_count += count;
        state->sampler_elements += count - 1;
        u->fixed_unit = fixed_gl4es_sampler(name);
        if (u->fixed_unit >= 0) u->unit = u->fixed_unit;
    } else {
        u->offset = state->floats;
        state->floats += storage;
    }
    return 1;
}

static __attribute__((noinline)) int link_uniforms(glsl_program *p, char *err, int errlen)
{
    uniform_link_state state = {0};
    shader *stages[] = {&p->vs, &p->fs};
    p->nuni = 0;
    for (int s = 0; s < 2; ++s) {
        shader *sh = stages[s];
        for (int i = 0; i < sh->nglob; ++i) {
            const glvar *g = &sh->globals[i];
            if (g->qual != Q_UNIFORM) continue;
            const glvar *other = s ? find_global(&p->vs, g->name) : NULL;
            if (other && other->qual == Q_UNIFORM &&
                (other->type != g->type || other->arr != g->arr ||
                 !struct_declarations_match(other->record, g->record)))
                return link_error(err, errlen, "uniform declarations disagree");
            if (g->record || !(g->use & GLSL_READ)) continue;
            int slot;
            if (!add_linked_uniform(p, &state, s, g->name, g->type, g->arr, &slot, err, errlen))
                return 0;
        }
        for (glsl_uniform_member *m = sh->members; m; m = m->next)
            if (!add_linked_uniform(p, &state, s, m->name, m->type, m->array_size,
                                   &m->slot, err, errlen))
                return 0;
        uniform_stage_budget *b = &state.stages[s];
        if (!glsl_pack_fits(b->shapes, b->shape_count, GLSL_MAX_UNIFORM_VECTORS))
            return link_error(err, errlen, "uniforms do not fit the vec4 register budget");
    }
    memset(p->ustore, 0, sizeof(p->ustore));
    memset(p->sampler_array_units, 0, sizeof(p->sampler_array_units));
    return 1;
}

static void glsl_refresh_sampler_masks(glsl_program *p)
{
    unsigned cm = 0u, um = 0u;
    for (int i = 0; i < p->nuni; ++i) {
        const glsl_uniform_slot *u = &p->uni[i];
        if (!u->is_sampler) continue;
        for (int j = 0; j < u->array_size; ++j) {
            int unit = j ? p->sampler_array_units[u->offset + j - 1] : u->unit;
            if (unit >= 0 && unit < 32) {
                um |= 1u << unit;
                if (u->type == T_SAMPLERCUBE) cm |= 1u << unit;
            }
        }
    }
    p->cube_sampler_mask = cm;
    p->used_sampler_mask = um;
}

static __attribute__((noinline)) void glsl_cache_link_metadata(glsl_program *p)
{
    glsl_refresh_sampler_masks(p);

    /* Cache VS attribute layout & compaction map once at link time. */
    unsigned loc_seen = 0u;
    int nused = 0, max_loc = -1;
    for (int i = 0; i < p->vs.nglob; ++i) {
        if (p->vs.globals[i].qual != Q_ATTRIB) continue;
        int loc = p->vs.globals[i].location;
        if (loc < 0 || loc >= GLSL_MAX_ATTRIBS) continue;
        if (loc_seen & (1u << loc)) continue;
        loc_seen |= (1u << loc);
        p->vs_used_locs[nused++] = loc;
        if (loc > max_loc) max_loc = loc;
    }
    int compact = (nused > 0 && (max_loc + 1) != nused);
    int attr_slots = compact ? nused : (max_loc >= 0 ? (max_loc + 1) : 1);
    if (attr_slots > GLSL_MAX_ATTRIBS) attr_slots = GLSL_MAX_ATTRIBS;
    if (attr_slots < 1) attr_slots = 1;
    p->vs_nused_locs = nused;
    p->vs_compact_attr = compact;
    p->vs_attr_slots = attr_slots;
    for (int i = 0; i < GLSL_MAX_ATTRIBS; ++i) p->vs_loc_to_attr[i] = -1;
    if (compact) {
        for (int u = 0; u < nused; ++u) {
            int loc = p->vs_used_locs[u];
            if (loc >= 0 && loc < GLSL_MAX_ATTRIBS && u < attr_slots)
                p->vs_loc_to_attr[loc] = u;
        }
    }

    /* Cache VS pressure score (matches sg_vertex_simt_pressure_score). */
    int vscore = 0;
    if (p->vs_kernel || (p->vs_ir.ok && p->vs_ir.simt_ok)) {
        const ir_prog *ir = &p->vs_ir;
        int used_vary = p->nvaryfloats;
        if (used_vary < 0) used_vary = 0;
        if (used_vary > SGL_MAX_VARY) used_vary = SGL_MAX_VARY;
        vscore = attr_slots * 3 + used_vary * 2 + ir->nlocal + ir->nreg + ir->ninst / 2;
        for (int i = 0; i < ir->ninst; ++i) {
            const ir_inst *o = &ir->inst[i];
            if (o->op == IR_LOADU && o->i1 > 4) vscore += 8;
            if (o->op == IR_BIN && o->i0 == '*') vscore += 5;
            if (o->op == IR_BUILTIN) {
                switch (o->i0) {
                case BI_NORMALIZE:
                case BI_DISTANCE:
                case BI_LENGTH:
                case BI_REFLECT:
                case BI_SMOOTHSTEP:
                    vscore += 6; break;
                case BI_TEXTURE2D:
                case BI_TEXTURE2DPROJ:
                case BI_TEXTURECUBE:
                    vscore += 12; break;
                default:
                    vscore += 2; break;
                }
            }
        }
    }
    p->vs_pressure_score = vscore;

    /* Cache shadow.vp TModelViewProjectionMatrix uniform offset. */
    p->vs_shadow_tmo = -1;
    if (p->vs_kernel) {
        int vloc = p->kernel_binding[KB_Vertex];
        int mi = p->kernel_binding[KB_ModelViewProjectionMatrix];
        if (vloc >= 0 && vloc < GLSL_MAX_ATTRIBS && mi < 0 && p->nvaryfloats == 0) {
            for (int i = 0; i < p->nuni; ++i) {
                if (!p->uni[i].is_sampler && p->uni[i].type == T_MAT4 &&
                    !strcmp(p->uni[i].name, "_gl4es_TModelViewProjectionMatrix")) {
                    p->vs_shadow_tmo = p->uni[i].offset;
                    break;
                }
            }
        }
    }

    /* Cache FS fragcoord usage & draw-time cost estimate. */
    if (!p->fs_ir.simt_ok) {
        p->fs_uses_fragcoord = 1;
    } else {
        int fc = 0;
        for (int i = 0; i < p->fs_ir.ninst; ++i)
            if (p->fs_ir.inst[i].op == IR_LOADFC) { fc = 1; break; }
        p->fs_uses_fragcoord = fc;
    }
    if (!p->fs_ir.ok) {
        p->fs_cost_cached = 96;
    } else {
        int cost = p->fs_ir.ninst;
        for (int i = 0; i < p->fs_ir.ninst; ++i) {
            const ir_inst *o = &p->fs_ir.inst[i];
            if (o->op == IR_BUILTIN) {
                switch (o->i0) {
                case BI_TEXTURE2D:
                case BI_TEXTURE2DPROJ:
                case BI_TEXTURECUBE:
                    cost += 32; break;
                case BI_NORMALIZE:
                case BI_REFLECT:
                case BI_POW:
                    cost += 12; break;
                case BI_LENGTH:
                case BI_DISTANCE:
                case BI_SMOOTHSTEP:
                    cost += 8; break;
                default:
                    cost += 3; break;
                }
            }
        }
        p->fs_cost_cached = cost > 1 ? cost : 1;
    }
}

static __attribute__((noinline)) void glsl_link_dump_program(glsl_program *p)
{
    p->dbg_id = ++g_dbg_prog_seq;
    glsl_dbg_register(p);
    const ir_prog *ir = &p->fs_ir;
    int t2=0,tp=0,tc=0,nm=0,pw=0,dt=0,ot=0;
    for (int i=0;i<ir->ninst;i++){ const ir_inst *o=&ir->inst[i]; if(o->op==IR_BUILTIN){ switch(o->i0){
        case BI_TEXTURE2D:t2++;break; case BI_TEXTURE2DPROJ:tp++;break; case BI_TEXTURECUBE:tc++;break;
        case BI_NORMALIZE:nm++;break; case BI_POW:pw++;break; case BI_DOT:dt++;break; default:ot++; } } }
    printf("[fsdump] id=%d path=%s ok=%d simt=%d ninst=%d nvaryf=%d nuni=%d vs(ninst=%d sig=%08x) | tex2d=%d proj=%d cube=%d norm=%d pow=%d dot=%d oth=%d\n",
           p->dbg_id, p->dbg_kernel_name ? p->dbg_kernel_name : "VM",
           ir->ok, ir->simt_ok, ir->ninst, p->nvaryfloats, p->nuni,
           p->vs_ir.ninst, glsl_ir_signature(&p->vs_ir), t2,tp,tc,nm,pw,dt,ot);
    for (int i=0;i<p->nvary;i++) printf("[fsdump]   vary[%d] %s comp=%d off=%d\n", i, p->vary[i].name, p->vary[i].comp, p->vary[i].offset);
    for (int i=0;i<p->nuni;i++)  printf("[fsdump]   uni  %s %s=%d\n", p->uni[i].name, p->uni[i].is_sampler?"unit":"off", p->uni[i].is_sampler?p->uni[i].unit:p->uni[i].offset);
}

int glsl_link(glsl_program *p, char *err, int errlen)
{
    p->linked = 0;
    if (!p->vs.has_main || !p->fs.has_main)
        return link_error(err, errlen, "missing vertex or fragment main()");
    if (!assign_attrib_locations(p, err, errlen)) return 0;
    if (!link_varyings(p, err, errlen)) return 0;
    if (!link_uniforms(p, err, errlen)) return 0;
    p->fs_kernel = 0;
    p->linked = 1;
    ir_compile_fs(p);     /* best-effort FS bytecode IR (else tree-walk) */
    ir_compile_vs(p);     /* best-effort VS bytecode IR (else scalar) */
    glsl_fs_classify(p);
    glsl_cache_link_metadata(p);
    if (glsl_link_dump) glsl_link_dump_program(p);
    return p->linked;
}

int glsl_attrib_location(const glsl_program *p, const char *name)
{
    for (int i=0;i<p->vs.nglob;i++) if(p->vs.globals[i].qual==Q_ATTRIB && !strcmp(p->vs.globals[i].name,name)) return p->vs.globals[i].location;
    return -1;
}
/* Core setters treat locations as opaque, while the compiler and specialized
 * kernels keep using the linked uniform table index for element zero. */
#define UNIFORM_LOCATION_SHIFT 16u
#define UNIFORM_LOCATION_MASK  0xffffu
int glsl_uniform_location(glsl_program *p, const char *name)
{
    if (!name) return -1;
    int exact = find_uniform(p, name);
    if (exact >= 0) return exact;
    char base[GLSL_UNIFORM_NAME_BYTES];
    size_t end = strlen(name);
    if (!end || name[end - 1] != ']') return -1;
    size_t length = end - 1;
    while (length && name[length] != '[') --length;
    if (!length || length >= sizeof(base)) return -1;
    memcpy(base, name, length);
    base[length] = '\0';
    int slot = find_uniform(p, base);
    if (slot < 0 || !p->uni[slot].declared_array) return -1;
    const char *n = name + length + 1;
    unsigned element = 0;
    if (*n < '0' || *n > '9') return -1;
    do {
        element = element * 10 + (unsigned)(*n++ - '0');
        if (element >= (unsigned)p->uni[slot].array_size) return -1;
    } while (*n >= '0' && *n <= '9');
    return n[0] == ']' && !n[1] ? (int)((element << UNIFORM_LOCATION_SHIFT) | (unsigned)slot) : -1;
}

static glsl_uniform_slot *uniform_location_slot(const glsl_program *p, int location, int *element)
{
    if (location < 0) return NULL;
    int slot = (int)((unsigned)location & UNIFORM_LOCATION_MASK);
    *element = (int)((unsigned)location >> UNIFORM_LOCATION_SHIFT);
    return slot < p->nuni && *element < p->uni[slot].array_size ? &p->uni[slot] : NULL;
}
int glsl_num_varying_floats(const glsl_program *p){ return p->nvaryfloats; }
const float *glsl_ustore(const glsl_program *p){ return p->ustore; }
int glsl_fs_has_ir(const glsl_program *p){ return p->fs_ir.ok; }  /* A2: FS ran via bytecode IR? */

/* GLES2 type enum from our internal type. */
static int gltype_of(int t)
{
    switch (t) {
    case T_FLOAT:     return 0x1406; /* GL_FLOAT       */
    case T_INT:       return 0x1404; /* GL_INT         */
    case T_BOOL:      return 0x8B56; /* GL_BOOL        */
    case T_VEC2:      return 0x8B50; /* GL_FLOAT_VEC2  */
    case T_VEC3:      return 0x8B51; /* GL_FLOAT_VEC3  */
    case T_VEC4:      return 0x8B52; /* GL_FLOAT_VEC4  */
    case T_IVEC2:     return 0x8B53;
    case T_IVEC3:     return 0x8B54;
    case T_IVEC4:     return 0x8B55;
    case T_BVEC2:     return 0x8B57;
    case T_BVEC3:     return 0x8B58;
    case T_BVEC4:     return 0x8B59;
    case T_MAT2:      return 0x8B5A; /* GL_FLOAT_MAT2  */
    case T_MAT3:      return 0x8B5B; /* GL_FLOAT_MAT3  */
    case T_MAT4:      return 0x8B5C; /* GL_FLOAT_MAT4  */
    case T_SAMPLER2D: return 0x8B5E; /* GL_SAMPLER_2D  */
    case T_SAMPLERCUBE: return 0x8B60; /* GL_SAMPLER_CUBE */
    default:          return 0x1406;
    }
}
static void copy_name(char *dst, int dlen, const char *src)
{
    int k = 0; if (dlen <= 0) return;
    for (; src[k] && k < dlen - 1; ++k) dst[k] = src[k];
    dst[k] = 0;
}

int glsl_num_attribs(const glsl_program *p)
{
    int n = 0;
    for (int i = 0; i < p->vs.nglob; ++i)
        if (p->vs.globals[i].qual == Q_ATTRIB && p->vs.globals[i].location >= 0) ++n;
    return n;
}
int glsl_attrib_max_name(const glsl_program *p)
{
    int maximum = 0;
    for (int i = 0; i < p->vs.nglob; ++i) {
        const glvar *g = &p->vs.globals[i];
        if (g->qual != Q_ATTRIB || g->location < 0) continue;
        int n = (int)strlen(g->name) + 1;
        if (n > maximum) maximum = n;
    }
    return maximum;
}
int glsl_get_attrib(const glsl_program *p, int index, char *name, int namelen,
                    int *size, int *gltype, int *location)
{
    int n = 0;
    for (int i = 0; i < p->vs.nglob; ++i)
    if (p->vs.globals[i].qual == Q_ATTRIB && p->vs.globals[i].location >= 0) {
        if (n == index) {
            const glvar *g = &p->vs.globals[i];
            if (name) copy_name(name, namelen, g->name);
            if (size) *size = 1;
            if (gltype) *gltype = gltype_of(g->type);
            if (location) *location = g->location;
            return 1;
        }
        ++n;
    }
    return 0;
}
int glsl_num_uniforms(const glsl_program *p){ return p->nuni; }
int glsl_uniform_max_name(const glsl_program *p)
{
    int maximum = 0;
    for (int i = 0; i < p->nuni; ++i) {
        int n = (int)strlen(p->uni[i].name) + 1 + (p->uni[i].declared_array ? 3 : 0);
        if (n > maximum) maximum = n;
    }
    return maximum;
}
/* Bitmask of texture units bound to samplerCube uniforms — lets the draw path
 * resolve a samplerCube to the unit's CUBE binding (vs a sampler2D to the 2D
 * binding) now that softgles2 tracks the two bind points separately. */
unsigned glsl_cube_sampler_unit_mask(const glsl_program *p)
{
    return p ? p->cube_sampler_mask : 0u;
}
int glsl_get_uniform(const glsl_program *p, int index, char *name, int namelen,
                     int *size, int *gltype)
{
    if (index < 0 || index >= p->nuni) return 0;
    if (name && namelen > 0) {
        if (p->uni[index].declared_array)
            snprintf(name, (size_t)namelen, "%s[0]", p->uni[index].name);
        else
            copy_name(name, namelen, p->uni[index].name);
    }
    if (size) *size = p->uni[index].array_size;
    if (gltype) *gltype = gltype_of(p->uni[index].type);
    return 1;
}

static float *uniform_write_span(glsl_program *p, int loc, int *count, int *scalar)
{
    int element;
    const glsl_uniform_slot *u = uniform_location_slot(p, loc, &element);
    if (!u || u->is_sampler || *count <= 0) return NULL;
    int comp = type_comp(u->type);
    int room = (u->array_size - element) * comp;
    if (*count > room) *count = room;
    *scalar = type_scalar(u->type);
    return p->ustore + u->offset + element * comp;
}

void glsl_uniform(glsl_program *p, int loc, const float *data, int nfloats)
{
    int scalar;
    float *dest = uniform_write_span(p, loc, &nfloats, &scalar);
    if (!dest) return;
    memmove(dest, data, (size_t)nfloats * sizeof(float));
    if (scalar == T_BOOL)
        for (int i = 0; i < nfloats; ++i) dest[i] = dest[i] != 0.f;
}

void glsl_uniform_ints(glsl_program *p, int loc, const int *data, int nints)
{
    int scalar;
    float *dest = uniform_write_span(p, loc, &nints, &scalar);
    if (dest)
        for (int i = 0; i < nints; ++i) dest[i] = scalar == T_BOOL ? data[i] != 0 : (float)data[i];
}
void glsl_uniform_sampler(glsl_program *p, int loc, int unit)
{
    glsl_uniform_samplers(p, loc, &unit, 1);
}

int glsl_sampler_units_change(const glsl_program *p, int loc, const int *units, int count)
{
    int element;
    const glsl_uniform_slot *u = uniform_location_slot(p, loc, &element);
    if (!u || !u->is_sampler) return 0;
    for (int i = 0; i < count && element < u->array_size; ++i, ++element) {
        if (!element && u->fixed_unit >= 0) continue;
        int current = element ? p->sampler_array_units[u->offset + element - 1] : u->unit;
        if (current != units[i]) return 1;
    }
    return 0;
}

void glsl_uniform_samplers(glsl_program *p, int loc, const int *units, int count)
{
    int element;
    glsl_uniform_slot *u = uniform_location_slot(p, loc, &element);
    if (!u || !u->is_sampler || count <= 0) return;

    /* gl4es can replay a zero-initialized cache. Preserve its encoded unit. */
    for (int i = 0; i < count && element < u->array_size; ++i, ++element) {
        if (element) p->sampler_array_units[u->offset + element - 1] = units[i];
        else if (u->fixed_unit < 0) u->unit = units[i];
    }
    glsl_refresh_sampler_masks(p);
}

void glsl_run_vertex(glsl_program *p, const float attribs[GLSL_MAX_ATTRIBS][4], float clip[4], float *varying_out)
{
    env e; memset(&e,0,sizeof(e));
    e.prog=p; e.ustore=p->ustore; e.sh=&p->vs; e.stage=0; e.attribs=attribs; e.clip=clip; e.varying_out=varying_out;
    float private_vary[GLSL_PRIVATE_VARY_FLOATS];
    e.private_vary = private_vary;
    if (p->vs.private_vary_floats)
        memset(private_vary, 0, (size_t)p->vs.private_vary_floats * sizeof(float));
    clip[0]=0;clip[1]=0;clip[2]=0;clip[3]=1;
    for (int i=0;i<p->nvaryfloats;i++) varying_out[i]=0;
    run_shader(&e);
}

/* Tree-walk fragment evaluation — the correctness ORACLE (and the fallback when
 * the bytecode IR can't compile a shader). */
int glsl_run_fragment_ref_u(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], const float *ustore, float rgba[4])
{
    /* A1 (perf): do NOT memset the whole env per pixel — env.locals[64] is ~6.9 KB,
     * so the old `memset(&e,0,sizeof e)` zeroed ~7 KB PER FRAGMENT (~1-2 GB/frame).
     * locals[] is only ever read up to nlocals (eval_var/write_lvalue), and each
     * local is fully initialised when created, so zeroing nlocals+discarded is
     * sufficient. The fragment path never reads attribs/clip/varying_out (those
     * are stage-0 only), so they can stay uninitialised. */
    env e;
    e.prog=p; e.ustore=ustore?ustore:p->ustore; e.sh=&p->fs; e.stage=1; e.varying_in=varying; e.samplers=samplers; e.fragcolor=rgba;
    e.nlocals=0; e.discarded=0;
    rgba[0]=0;rgba[1]=0;rgba[2]=0;rgba[3]=1;
    run_shader(&e);
    return e.discarded ? 0 : 1;
}

int glsl_run_fragment_ref(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float rgba[4])
{
    return glsl_run_fragment_ref_u(p, varying, samplers, p->ustore, rgba);
}

/* ustore: per-call uniform source (NULL -> p->ustore). The deferred FrameBin
 * raster passes a per-draw snapshot so worker harts shade each recorded command
 * with its own uniforms. */
int glsl_run_fragment_u(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], const float *ustore, float rgba[4])
{
    /* A2: run the flat bytecode IR when the FS compiled to one; else fall back to
     * the tree-walk oracle (so correctness is never at risk). */
    if (p->fs_ir.ok)
        return ir_run_fragment_u(p, varying, samplers, ustore?ustore:p->ustore, rgba);
    return glsl_run_fragment_ref_u(p, varying, samplers, ustore, rgba);
}

int glsl_run_fragment(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float rgba[4])
{
    return glsl_run_fragment_u(p, varying, samplers, p->ustore, rgba);
}

/* ---- Bytecode IR compiler (consolidated from glsl_ir.c) ---- */
/* ---- compiler — IR_MAXREG/IR_MAXINST in glsl_internal.h ---- */
typedef struct {
    glsl_program *p; shader *sh;
    int  stage;
    char lname[IR_MAXREG][40]; int nlocal;
    int  ntemp_base, ntemp;
    ir_inst inst[IR_MAXINST]; int ninst;
    int  fail;
} ircomp;

static int ir_local_slot(ircomp *c, const char *name, int create)
{
    for (int i=0;i<c->nlocal;i++) if(!strcmp(c->lname[i],name)) return i;
    if (!create) return -1;
    if (c->nlocal>=IR_MAXREG) { c->fail=1; return 0; }
    int s=c->nlocal++; int k=0; for(;name[k]&&k<39;k++)c->lname[s][k]=name[k]; c->lname[s][k]=0; return s;
}
static int ir_tmp(ircomp *c){ int r=c->ntemp_base + c->ntemp++; if(r>=IR_MAXREG){c->fail=1; r=0;} return r; }
static ir_inst *ir_emit(ircomp *c){ if(c->ninst>=IR_MAXINST){c->fail=1; return &c->inst[0];} ir_inst *o=&c->inst[c->ninst++]; memset(o,0,sizeof*o); o->dst=o->a=o->b=o->c=-1; return o; }

static int ir_expr(ircomp *c, node *n);

static int builtin_id(const char *f)
{
    static const char *nm[BI_COUNT] = { "texture2D","dot","length","distance","normalize",
        "cross","mix","clamp","min","max","abs","floor","ceil","fract","sign","sqrt",
        "inversesqrt","mod","step","smoothstep","reflect","pow","texture2DProj","textureCube",
        /* index-parallel with the BI_* enum in glsl_internal.h */
        "sin","cos","tan","exp","log","exp2","log2","radians","degrees" };
    for (int i=0;i<BI_COUNT;i++) if(!strcmp(f,nm[i])) return i;
    return -1;
}

static int ir_load_var(ircomp *c, const char *name)
{
    int ls = ir_local_slot(c, name, 0);
    if (ls>=0) return ls;
    int r = ir_tmp(c); ir_inst *o;
    if (!strcmp(name,"gl_FragCoord")) {
        o=ir_emit(c); o->op=IR_LOADFC; o->dst=r; o->i0=4; return r;
    }
    if (!strcmp(name, "gl_PointCoord") || !strcmp(name, "gl_PointSize")) {
        c->fail = 1;
        return r;
    }
    if (!strcmp(name,"gl_FragColor")||!strcmp(name,"gl_Position")) {
        c->fail = 1;
        return r;
    }
    glvar *gv=find_global(c->sh,name);
    if (gv && gv->type >= T_IVEC2 && gv->type <= T_BVEC4) { c->fail = 1; return r; }
    if (gv && gv->qual==Q_ATTRIB && c->stage==0) {
        if (type_matrix_dim(gv->type) || gv->location < 0) { c->fail = 1; return r; }
        o=ir_emit(c); o->op=IR_LOADA; o->dst=r; o->i0=gv->location; o->i1=type_comp(gv->type); return r; }
    if (gv && (gv->type == T_MAT2 || gv->type == T_MAT3)) { c->fail = 1; return r; }
    if (gv && gv->qual==Q_VARYING) { int comp; int off=vary_slot(c->p,name,-1,&comp); if(off<0){o=ir_emit(c);o->op=IR_LOADZ;o->dst=r;o->i0=1;return r;}
        o=ir_emit(c); o->op=IR_LOADV; o->dst=r; o->i0=off; o->i1=comp; return r; }
    if (gv && gv->qual==Q_UNIFORM) { int ui=find_uniform(c->p,name); if(ui<0){o=ir_emit(c);o->op=IR_LOADZ;o->dst=r;o->i0=1;return r;}
        if (c->p->uni[ui].is_sampler){ o=ir_emit(c); o->op=IR_LOADS; o->dst=r; o->i0=ui; return r; }
        o=ir_emit(c); o->op=IR_LOADU; o->dst=r; o->i0=ui; o->i1=type_comp(gv->type); return r; }
    o=ir_emit(c); o->op=IR_LOADZ; o->dst=r; o->i0=1; return r;
}

static int ir_expr(ircomp *c, node *n)
{
    if (c->fail || !n) { int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_LOADZ; o->dst=r; o->i0=1; return r; }
    switch (n->k) {
    case N_NUM: { int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_LOADK; o->dst=r; o->k=n->num; return r; }
    case N_VAR: return ir_load_var(c, n->name);
    case N_UNIFORM_MEMBER:
    case N_UNIFORM_SELECT: c->fail = 1; return 0;
    case N_INDEX: {
        if (n->b) { c->fail = 1; return 0; }
        if (n->a->k==N_VAR) { glvar *gv=find_global(c->sh,n->a->name);
            if (gv && gv->qual == Q_UNIFORM && gv->arr) { c->fail = 1; return 0; }
            if (gv && gv->qual==Q_VARYING && gv->arr) { int comp; int off=vary_slot(c->p,n->a->name,n->op,&comp);
                int r=ir_tmp(c); ir_inst *o=ir_emit(c); if(off<0){o->op=IR_LOADZ;o->dst=r;o->i0=1;}else{o->op=IR_LOADV;o->dst=r;o->i0=off;o->i1=comp;} return r; } }
        int s=ir_expr(c,n->a); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_INDEX; o->dst=r; o->a=s; o->i0=n->op; return r; }
    case N_SWZ: { int s=ir_expr(c,n->a); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_SWZ; o->dst=r; o->a=s; o->swzn=n->swzn; for(int i=0;i<n->swzn;i++)o->swz[i]=(signed char)n->swz[i]; return r; }
    case N_NEG: { int s=ir_expr(c,n->a); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_NEG; o->dst=r; o->a=s; return r; }
    case N_NOT: { int s=ir_expr(c,n->a); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_NOT; o->dst=r; o->a=s; return r; }
    case N_TERN: { int rc=ir_expr(c,n->a); int rb=ir_expr(c,n->b); int rd=ir_expr(c,n->c);
        int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_TERN; o->dst=r; o->a=rc; o->b=rb; o->c=rd; return r; }
    case N_CMP: {
        if (n->op == 'X') { c->fail = 1; return 0; }
        int ra=ir_expr(c,n->a); int rb=ir_expr(c,n->b); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_CMP; o->dst=r; o->a=ra; o->b=rb; o->i0=n->op; return r;
    }
    case N_BIN: { int ra=ir_expr(c,n->a); int rb=ir_expr(c,n->b); int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_BIN; o->dst=r; o->a=ra; o->b=rb; o->i0=n->op; return r; }
    case N_CALL: {
        /* The AST also serves wide structure and matrix constructors. */
        if ((size_t)n->nargs > sizeof(c->inst[0].args) / sizeof(c->inst[0].args[0])) {
            c->fail = 1;
            return 0;
        }
        int tt; if (kw_type(n->name,&tt) && (tt==T_VEC2||tt==T_VEC3||tt==T_VEC4||tt==T_FLOAT)) {
            short argr[8]; for(int i=0;i<n->nargs;i++) argr[i]=(short)ir_expr(c,n->args[i]);
            int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_CONSTRUCT; o->dst=r; o->i0=type_comp(tt); o->nargs=n->nargs;
            for(int i=0;i<n->nargs;i++) o->args[i]=argr[i]; return r; }
        int bid=builtin_id(n->name);
        if (bid<0) { c->fail=1; int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_LOADZ; o->dst=r; o->i0=1; return r; }
        short argr[8]; for(int i=0;i<n->nargs;i++) argr[i]=(short)ir_expr(c,n->args[i]);
        int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_BUILTIN; o->dst=r; o->i0=bid; o->nargs=n->nargs;
        for(int i=0;i<n->nargs;i++) o->args[i]=argr[i]; return r; }
    }
    c->fail=1; { int r=ir_tmp(c); ir_inst *o=ir_emit(c); o->op=IR_LOADZ; o->dst=r; o->i0=1; return r; }
}

static void ir_stmt(ircomp *c, stmt *s)
{
    c->ntemp = 0;
    if (s->k==S_NOP) return;
    if (s->k == S_JUMP || s->k == S_BRANCH) { c->fail = 1; return; }
    if (c->stage == 0 && s->k == S_ASSIGN && !strcmp(s->name, "gl_PointSize")) return;
    if (s->k==S_DISCARD) { int a = s->expr ? ir_expr(c,s->expr) : -1;
        ir_inst *o=ir_emit(c); o->op=IR_DISCARD; o->a=a; return; }
    if (s->k==S_DECL) {
        if (s->type == T_MAT2 || s->type == T_MAT3 ||
            (s->type >= T_IVEC2 && s->type <= T_BVEC4)) { c->fail = 1; return; }
        int slot=ir_local_slot(c,s->name,1);
        if (s->expr){ int r=ir_expr(c,s->expr); ir_inst *o=ir_emit(c); o->op=IR_STOREL; o->dst=slot; o->a=r; o->swzn=0; o->i0=-1; o->i1=type_comp(s->type); }
        else { ir_inst *o=ir_emit(c); o->op=IR_LOADZ; o->dst=slot; o->i0=type_comp(s->type); }
        return;
    }
    if (c->stage == 0) {
        const glvar *out = find_global(c->sh, s->name);
        if (out && out->qual == Q_VARYING && !(out->use & GLSL_INTERPOLATE)) {
            if (out->use & GLSL_READ) c->fail = 1;
            return;
        }
    }
    int r=ir_expr(c,s->expr);
    if (c->stage==0) {
        if (!strcmp(s->name,"gl_Position")) { if(s->idx>=0){c->fail=1;return;} ir_inst *o=ir_emit(c); o->op=IR_STORECLIP; o->a=r; o->swzn=(signed char)s->swzn; for(int i=0;i<s->swzn;i++)o->swz[i]=(signed char)s->swz[i]; return; }
        if (!strcmp(s->name,"gl_FragColor")||!strcmp(s->name,"gl_FragCoord")||!strcmp(s->name,"gl_PointSize")) { c->fail=1; return; }
        { glvar *gv=find_global(c->sh,s->name);
          if (gv && gv->qual==Q_VARYING) { if(s->idx>=0&&(!gv->arr||s->swzn)){c->fail=1;return;} int comp; int off=vary_slot(c->p,s->name,s->idx,&comp); if(off<0){c->fail=1;return;}
              ir_inst *o=ir_emit(c); o->op=IR_STOREV; o->a=r; o->i0=off; o->i1=comp; o->swzn=(signed char)s->swzn; for(int i=0;i<s->swzn;i++)o->swz[i]=(signed char)s->swz[i]; return; } }
        if (s->idx>=0) { c->fail=1; return; }
        int slot=ir_local_slot(c,s->name,1);
        ir_inst *o=ir_emit(c); o->op=IR_STOREL; o->dst=slot; o->a=r; o->swzn=(signed char)s->swzn; for(int i=0;i<s->swzn;i++)o->swz[i]=(signed char)s->swz[i]; o->i0=-1; o->i1=0; return;
    }
    if (!strcmp(s->name,"gl_FragColor")) { if(s->idx>=0){c->fail=1;return;} ir_inst *o=ir_emit(c); o->op=IR_STOREF; o->a=r; o->swzn=(signed char)s->swzn; for(int i=0;i<s->swzn;i++)o->swz[i]=(signed char)s->swz[i]; return; }
    if (!strcmp(s->name,"gl_Position")||!strcmp(s->name,"gl_FragCoord")) { c->fail=1; return; }
    glvar *gv=find_global(c->sh,s->name);
    if (gv && gv->qual==Q_VARYING) { c->fail=1; return; }
    if (s->idx>=0) { c->fail=1; return; }
    int slot=ir_local_slot(c,s->name,1);
    ir_inst *o=ir_emit(c); o->op=IR_STOREL; o->dst=slot; o->a=r; o->swzn=(signed char)s->swzn; for(int i=0;i<s->swzn;i++)o->swz[i]=(signed char)s->swz[i]; o->i0=-1; o->i1=0;
}

void ir_free(ir_prog *ir){ if(ir->inst){ free(ir->inst); ir->inst=0; } ir->ok=0; ir->ninst=0; }

void ir_set_simt_ok(ir_prog *ir)
{
    ir->simt_ok = 1;
    for (int i=0;i<ir->ninst && ir->simt_ok;i++){ ir_inst *o=&ir->inst[i];
        if (o->op==IR_INDEX) { ir->simt_ok=0; break; }   /* IR_DISCARD and IR_CMP 'A'/'O' now SIMT-vectorised */
        if (o->op==IR_LOADV && o->i1>4) { ir->simt_ok=0; break; }
        if (o->op==IR_LOADU && o->i1>4) {
            if (o->i1!=16 && o->i1!=9) { ir->simt_ok=0; break; }
            int dr=o->dst, bad=0;
            for (int j=i+1;j<ir->ninst;j++){ ir_inst *u=&ir->inst[j];
                int usesa=(u->a==dr), usesb=(u->b==dr), usesc=(u->c==dr), usesarg=0;
                for(int k=0;k<u->nargs;k++) if(u->args[k]==dr) usesarg=1;
                if (usesa||usesb||usesc||usesarg) {
                    if (!(u->op==IR_BIN && u->i0=='*' && u->a==dr && !usesb && !usesc && !usesarg)) { bad=1; break; }
                }
                if (u->dst==dr) break;
            }
            if (bad) { ir->simt_ok=0; break; }
        }
        if (o->op==IR_LOADZ && o->i0>4) { ir->simt_ok=0; break; }
        if (o->op==IR_CONSTRUCT && o->i0>4) { ir->simt_ok=0; break; }
    }
}

void ir_compile_fs(glsl_program *p)
{
    ir_free(&p->fs_ir);
    p->fs_has_discard = 0;
    for (int i = 0; i < p->fs.nbody; ++i)
        if (p->fs.body[i].k == S_DISCARD) { p->fs_has_discard = 1; break; }
    if (!p->fs.has_main) return;
    if (p->fs.nfuncs > 0 || p->fs.aggregate_layout) return;
    ircomp *c = (ircomp*)malloc(sizeof(ircomp));
    if (!c) return;
    c->p=p; c->sh=&p->fs; c->stage=1; c->nlocal=0; c->ninst=0; c->fail=0; c->ntemp=0;
    c->ntemp_base=0;
    for (int i=0;i<p->fs.nbody;i++){ stmt *s=&p->fs.body[i]; if(s->k==S_DECL) ir_local_slot(c,s->name,1); }
    for (int i=0;i<p->fs.nbody;i++){ stmt *s=&p->fs.body[i]; if(s->k==S_ASSIGN){
        if(strcmp(s->name,"gl_FragColor")&&strcmp(s->name,"gl_Position")&&strcmp(s->name,"gl_FragCoord")){
            glvar *gv=find_global(&p->fs,s->name); if(!gv) ir_local_slot(c,s->name,1); } } }
    c->ntemp_base=c->nlocal;
    for (int i=0;i<p->fs.nbody && !c->fail;i++) ir_stmt(c,&p->fs.body[i]);
    int nreg = c->ntemp_base + 32; if (nreg>IR_MAXREG) nreg=IR_MAXREG;
    if (c->fail || c->ninst==0 || c->ntemp_base>=IR_MAXREG) { free(c); return; }
    p->fs_ir.inst = (ir_inst*)malloc(sizeof(ir_inst)*c->ninst);
    if (!p->fs_ir.inst){ free(c); return; }
    memcpy(p->fs_ir.inst, c->inst, sizeof(ir_inst)*c->ninst);
    p->fs_ir.ninst=c->ninst; p->fs_ir.nlocal=c->nlocal; p->fs_ir.nreg=nreg; p->fs_ir.ok=1;
    ir_set_simt_ok(&p->fs_ir);
    free(c);
}

void ir_compile_vs(glsl_program *p)
{
    ir_free(&p->vs_ir);
    if (!p->vs.has_main) return;
    if (p->vs.nfuncs > 0 || p->vs.aggregate_layout) return;
    ircomp *c = (ircomp*)malloc(sizeof(ircomp));
    if (!c) return;
    c->p=p; c->sh=&p->vs; c->stage=0; c->nlocal=0; c->ninst=0; c->fail=0; c->ntemp=0; c->ntemp_base=0;
    for (int i=0;i<p->vs.nbody;i++){ stmt *s=&p->vs.body[i]; if(s->k==S_DECL) ir_local_slot(c,s->name,1); }
    for (int i=0;i<p->vs.nbody;i++){ stmt *s=&p->vs.body[i]; if(s->k==S_ASSIGN){
        if(strncmp(s->name,"gl_",3)){ glvar *gv=find_global(&p->vs,s->name); if(!gv) ir_local_slot(c,s->name,1); } } }
    c->ntemp_base=c->nlocal;
    for (int i=0;i<p->vs.nbody && !c->fail;i++) ir_stmt(c,&p->vs.body[i]);
    int nreg = c->ntemp_base + 32; if (nreg>IR_MAXREG) nreg=IR_MAXREG;
    if (c->fail || c->ninst==0 || c->ntemp_base>=IR_MAXREG) { free(c); return; }
    p->vs_ir.inst = (ir_inst*)malloc(sizeof(ir_inst)*c->ninst);
    if (!p->vs_ir.inst){ free(c); return; }
    memcpy(p->vs_ir.inst, c->inst, sizeof(ir_inst)*c->ninst);
    p->vs_ir.ninst=c->ninst; p->vs_ir.nlocal=c->nlocal; p->vs_ir.nreg=nreg; p->vs_ir.ok=1;
    ir_set_simt_ok(&p->vs_ir);
    free(c);
}
