/*
 * softgles2 — GLSL ES 1.00 interpreter (subset).
 *
 * Compiles a vertex + fragment shader pair into ASTs and evaluates them:
 *   - vertex stage: reads vertex attributes, writes gl_Position + varyings;
 *   - fragment stage: reads interpolated varyings, samples textures, writes
 *     gl_FragColor (or discards).
 *
 * Object and function macros and conditional directives are resolved before
 * parsing. The language subset includes scalar, vector, and matrix arithmetic,
 * uniform structs, uniform and varying arrays, common built-ins, and forward
 * branches. Non-sampler vertex uniforms support runtime array indices. Fragment
 * uniform and varying array indices are resolved at compile time. Constant-bound
 * loops consume the same bounded statement store as other statements.
 *
 * Shader compilation allocates parser and AST storage. Execution uses a
 * scalar AST fallback, bytecode, or an RVV kernel without allocating.
 */
#ifndef SOFTGLES2_GLSL_H
#define SOFTGLES2_GLSL_H

#include "sg_core.h"   /* single source of truth for sgl_tex / draw state / SIMD params */


/* GLSL_MAX_UNIFORM_VECTORS (128) and GLSL_USTORE_FLOATS (1024) are defined in
 * sg_core.h so FrameBin and other core modules share the exact limits without
 * pulling in the full GLSL AST/IR header. */


/* Record a binding for the next link, replacing an existing entry by name. */
void glsl_record_attrib_binding(glsl_attrib_binding bindings[GLSL_MAX_ATTRIBS],
                                int *count, int index, const char *name);

glsl_program *glsl_program_create(void);
void          glsl_program_destroy(glsl_program *p);

/* stage: 0 = vertex, 1 = fragment. Returns 1 on success, 0 on parse error
 * (message written to err). */
int  glsl_attach_source(glsl_program *p, int stage, const char *src, char *err, int errlen);

/* Standalone compile check for a single shader (glCompileShader): lexes+parses
 * and gates on #version (only GLSL ES 1.00 / "#version 100" / none). Returns 1
 * if it would compile, 0 otherwise. Lets gl4es's GLSL-dialect probes fail
 * honestly so it emits #version 100 shaders our interpreter accepts. */
int  glsl_try_compile(int stage, const char *src, char *err, int errlen);
int  glsl_link(glsl_program *p, char *err, int errlen);

void glsl_bind_attrib(glsl_program *p, int index, const char *name);  /* before link */
int  glsl_attrib_location(const glsl_program *p, const char *name);  /* -1 if none */
int  glsl_uniform_location(glsl_program *p, const char *name);       /* -1 if none */
int  glsl_num_varying_floats(const glsl_program *p);
/* Pointer to the program's combined VS+FS uniform store (GLSL_USTORE_FLOATS
 * floats). Used to snapshot uniforms for deferred (FrameBin) shading. */
const float *glsl_ustore(const glsl_program *p);
int  glsl_fs_has_ir(const glsl_program *p);   /* A2: 1 if the FS runs via the bytecode IR */

/* Active attribute / uniform introspection (for glGetProgramiv/glGetActive*).
 * gltype is the GLES2 type enum (GL_FLOAT, GL_FLOAT_VEC2..4, GL_FLOAT_MAT4,
 * GL_SAMPLER_2D). Return 1 on success, 0 if index out of range. */
int  glsl_num_attribs(const glsl_program *p);
int  glsl_attrib_max_name(const glsl_program *p);
int  glsl_get_attrib(const glsl_program *p, int index, char *name, int namelen,
                     int *size, int *gltype, int *location);
int  glsl_num_uniforms(const glsl_program *p);
int  glsl_uniform_max_name(const glsl_program *p);
unsigned glsl_cube_sampler_unit_mask(const glsl_program *p);  /* units bound to samplerCube */
int  glsl_get_uniform(const glsl_program *p, int index, char *name, int namelen,
                      int *size, int *gltype);

void glsl_uniform(glsl_program *p, int loc, const float *data, int nfloats);
void glsl_uniform_sampler(glsl_program *p, int loc, int unit);
void glsl_uniform_samplers(glsl_program *p, int loc, const int *units, int count);
int  glsl_sampler_units_change(const glsl_program *p, int loc, const int *units, int count);
void glsl_uniform_ints(glsl_program *p, int loc, const int *data, int count);

/* Vertex stage. attribs[location] holds the (up to vec4) attribute value.
 * Writes clip[4] (gl_Position) and the flat varying float array. */
void glsl_run_vertex(glsl_program *p,
                     const float attribs[GLSL_MAX_ATTRIBS][4],
                     float clip[4], float *varying_out);

/* Fragment stage. varying[] is the interpolated flat varying array; samplers[]
 * are the textures bound to each unit. Writes rgba[4]; returns 0 if discarded. */
int  glsl_run_fragment(glsl_program *p, const float *varying,
                       const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                       float rgba[4]);

/* As glsl_run_fragment, but reads uniforms from `ustore` (NULL -> p->ustore).
 * The deferred FrameBin raster passes a per-draw uniform snapshot so worker
 * harts shade each recorded command with its own uniforms. */
int  glsl_run_fragment_u(glsl_program *p, const float *varying,
                         const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                         const float *ustore, float rgba[4]);

/* Tree-walk fragment evaluation: the correctness oracle and the fallback when the
 * A2 bytecode IR can't compile a shader. glsl_run_fragment() uses the IR when
 * available and this otherwise; tests compare the two. */
int  glsl_run_fragment_ref(glsl_program *p, const float *varying,
                           const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                           float rgba[4]);

/* A3: SIMT-on-RVV fragment executor — shades up to GLSL_SIMT_MAXLANE pixels per
 * IR op. Inputs/outputs are SoA with a fixed GLSL_SIMT_MAXLANE-float stride per
 * component: varys[(varyfloat)*GLSL_SIMT_MAXLANE + lane], out[(channel)*GLSL_SIMT
 * _MAXLANE + lane] for channel 0..3. vl = active lane count (<= GLSL_SIMT_MAXLANE).
 * Only valid when glsl_fs_simt_ok(); otherwise use the scalar path per pixel. */
#define GLSL_SIMT_MAXLANE SGL_SIMT_LANES   /* single source of truth: sg_core.h */
extern int glsl_link_dump;
int  glsl_run_fragment_simt(glsl_program *p, const float *varys, int nvaryf, int vl,
                            const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float *out);
/* As glsl_run_fragment_simt, but reads uniforms from `ustore` (NULL -> p->ustore). */
int  glsl_run_fragment_simt_u(glsl_program *p, const float *varys, int nvaryf, int vl,
                              const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                              const float *ustore, float *out);
int  glsl_fs_simt_ok(const glsl_program *p);  /* FS has IR AND is SIMT-vectorisable */
int  glsl_fs_has_discard(const glsl_program *p);  /* FS uses discard -> SIMT emits a per-lane kill mask */
/* Bit k = the bound fs_kernel reads varying float k; 0 = interpolate all. */
unsigned int glsl_fs_vary_live_mask(const glsl_program *p);
unsigned int glsl_fs_derivative_mask(const glsl_program *p);
/* Refine the shader mask for this draw's bound textures. NULL keeps the full mask. */
unsigned int glsl_fs_sampler_derivative_mask(const glsl_program *p,
                            const sgl_tex *const samplers[GLSL_MAX_SAMPLERS]);
int glsl_fs_batch_sampler_layout(const glsl_program *p,int units[7],int varying[7]);
int glsl_fs_uses_fragcoord(const glsl_program *p);
int  glsl_fs_alpha_zero_if_color_zero(const glsl_program *p);  /* out.a==0 wherever vary[3] (Color.a)==0 */
void glsl_dbg_record_draw_class(glsl_program *p, int cls);     /* 0=opaque 1=additive 2=alpha (glsl_link_dump) */
int  glsl_fs_has_kernel(const glsl_program *p);  /* 1 if a specialised kernel is bound */
const char *glsl_kernel_name(const glsl_program *p);  /* bound kernel label ("heathaze", ...) or "VM"/0 */
int  glsl_fs_cost(const glsl_program *p);     /* cheap draw-time fragment cost estimate */

/* SIMT vertex transform — process up to GLSL_SIMT_MAXLANE vertices per IR op
 * (lanes = vertices). attrs are SoA: 4 floats per attribute location,
 * attrs[(loc*4 + comp)*GLSL_SIMT_MAXLANE + lane]. Writes clip (gl_Position, 4 SoA
 * rows) and vary_out (glsl_num_varying_floats SoA rows), each stride
 * GLSL_SIMT_MAXLANE. vl = active vertex count (<= GLSL_SIMT_MAXLANE). The
 * gl_Position = MVP*pos transform uses the batched mat4*vec4 (16 vfmacc.vf)
 * kernel. Only valid when glsl_vs_simt_ok(); else use glsl_run_vertex per vertex.
 * Bit-exact (modulo signed zero) vs the scalar glsl_run_vertex. */
int  glsl_run_vertex_simt(glsl_program *p, const float *attrs, int vl,
                          float *clip, float *vary_out);
/* Variant for packed/compacted attribute streams: `loc_map[loc]` maps shader
 * attribute location -> attrs row. A negative/absent/out-of-range entry maps to
 * zero.
 * Callers that already use full location-indexed SoA rows may pass `loc_map=0`.
 */
int  glsl_run_vertex_simt_mapped(glsl_program *p, const float *attrs,
                                 const int *loc_map, int vl,
                                 float *clip, float *vary_out);
int  glsl_vs_simt_ok(const glsl_program *p);  /* VS has IR AND is SIMT-vectorisable */

/* ============================================================================
 * Internal GLSL compiler/IR/kernel contracts (consolidated from glsl_internal.h)
 * ============================================================================ */

/* Stable IDs for metadata used by the RVV shader kernels. */
enum sgl_kernel_binding {
    KB_ModelViewProjectionMatrix,
    KB_Vertex,
    KB_Color,
    KB_MultiTexCoord0,
    KB_TextureMatrix_0,
    KB_diffuseColor,
    KB_specularColor,
    KB_TexSampler_0,
    KB_SamplerCube_0,
    KB_Sampler2D_0,
    KB_Sampler2D_1,
    KB_Sampler2D_2,
    KB_Fragment_ProgramEnv_0,
    KB_Fragment_ProgramEnv_1,
    KB_Fragment_ProgramEnv_21,
    KB_TexSampler_1,
    KB_Sampler2D_3,
    KB_Sampler2D_4,
    KB_Sampler2D_5,
    KB_Sampler2D_6,
    KB_AlphaRef,
    KB_TextureEnvColor_1,
    KB_VertexAttrib_8,
    KB_VertexAttrib_9,
    KB_VertexAttrib_10,
    KB_VertexAttrib_11,
    KB_MultiTexCoord1,
    KB_MultiTexCoord2,
    KB_MultiTexCoord3,
    KB_Vertex_ProgramEnv_4,
    KB_Vertex_ProgramEnv_5,
    KB_Vertex_ProgramEnv_6,
    KB_Vertex_ProgramEnv_7,
    KB_Vertex_ProgramEnv_8,
    KB_Vertex_ProgramEnv_9,
    KB_Vertex_ProgramEnv_10,
    KB_Vertex_ProgramEnv_11,
    KB_Vertex_ProgramEnv_12,
    KB_Vertex_ProgramEnv_13,
    KB_Vertex_ProgramEnv_14,
    KB_Vertex_ProgramEnv_15,
    KB_Vertex_ProgramEnv_16,
    KB_Vertex_ProgramEnv_17,
    SGL_KERNEL_BINDING_COUNT
};

/* ---------------- types ---------------- */
enum { T_VOID, T_FLOAT, T_VEC2, T_VEC3, T_VEC4, T_MAT4, T_SAMPLER2D, T_INT, T_BOOL, T_SAMPLERCUBE,
       T_MAT2, T_MAT3, T_IVEC2, T_IVEC3, T_IVEC4, T_BVEC2, T_BVEC3, T_BVEC4, T_STRUCT };
enum { Q_NONE, Q_ATTRIB, Q_UNIFORM, Q_VARYING, Q_CONST };
enum { GLSL_READ = 1, GLSL_WRITE = 2, GLSL_INTERPOLATE = 4 };
enum { GLSL_USE_FRAGCOORD = 1, GLSL_USE_POINTCOORD = 2, GLSL_USE_FRONTFACING = 4 };

typedef struct glsl_struct glsl_struct;
typedef struct {
    int type, array_size;
    const glsl_struct *record;
} glsl_type;

enum { GLSL_CONTAINS_ARRAY = 1, GLSL_CONTAINS_SAMPLER = 2 };

/* ---------------- AST ---------------- */
enum { N_NUM, N_VAR, N_SWZ, N_NEG, N_NOT, N_BIN, N_CMP, N_CALL, N_TERN, N_INDEX,
       N_UNIFORM_MEMBER, N_UNIFORM_SELECT, N_FIELD, N_STRUCT_CONSTRUCT,
       N_UNIFORM_AGGREGATE, N_ASSIGNMENT, N_COMMA, N_UPDATE };

#define GLSL_UNIFORM_NAME_BYTES 256
typedef struct glsl_uniform_member {
    struct glsl_uniform_member *next;
    int type, array_size, slot;
    char name[GLSL_UNIFORM_NAME_BYTES];
} glsl_uniform_member;

typedef struct glsl_uniform_leaf {
    struct glsl_uniform_leaf *next;
    const glsl_uniform_member *member;
    int offset;
} glsl_uniform_leaf;

typedef struct node node;
enum { GLSL_MAX_STRUCT_DEPTH = 16 };
typedef struct {
    int nindex;
    int bound[GLSL_MAX_STRUCT_DEPTH];
    node *indices[GLSL_MAX_STRUCT_DEPTH];
} glsl_uniform_path;

typedef struct {
    glsl_uniform_path path;
    const glsl_uniform_member *members[];
} glsl_uniform_select;

typedef struct {
    glsl_uniform_path path;
    const glsl_uniform_leaf *leaves[];
} glsl_uniform_aggregate;

struct node {
    int   k;
    float num;
    char  name[40];
    int   op, readonly, function;
    glsl_type value_type;
    node *a, *b, *c;
    int   swz[4], swzn;
    node **args;
    node *inline_args[8];
    int nargs;
    union {
        float *constant_data;
        const glsl_uniform_member *member;
        const glsl_uniform_select *selection;
        const glsl_uniform_aggregate *aggregate;
    };
};

/* ---------------- arena allocator ---------------- */
#define SGL_ARENA_BLOCK_SIZE 16384
typedef struct arena_block {
    struct arena_block *next;
    size_t used;
    alignas(max_align_t) unsigned char data[SGL_ARENA_BLOCK_SIZE];
} arena_block;
typedef struct { arena_block *head; } arena;

enum { S_DECL, S_ASSIGN, S_DISCARD, S_NOP, S_BRANCH, S_JUMP, S_STORE, S_EXPR, S_RETURN };
#define GLSL_MAX_STATEMENTS 256
#define GLSL_MAX_LOCALS 64
#define GLSL_MAX_FUNCTIONS 8
#define GLSL_MAX_PARAMS 8
#define GLSL_LOCAL_AGGREGATE_FLOATS (4 * GLSL_MAX_UNIFORM_VECTORS)
#define GLSL_TEMP_AGGREGATE_FLOATS (8 * GLSL_MAX_UNIFORM_VECTORS)
typedef struct {
    int   k;
    int   type;
    char  name[40];
    int   idx;
    int   swz[4], swzn;
    node *expr, *lvalue;
    glsl_type value_type;
} stmt;

typedef struct glsl_struct_field {
    char name[40];
    int type, array_size, offset;
    glsl_struct *record;
    struct glsl_struct_field *next;
} glsl_struct_field;

struct glsl_struct {
    char name[40];
    int depth, width, flags, scope_depth, declared_at;
    glsl_struct_field *fields;
    glsl_struct *next;
};

typedef struct {
    char name[40];
    int type, qual, location, uoffset, arr;
    int has_constant, use, declared_at;
    float constant;
    glsl_struct *record;
    node *initializer;
    float *constant_data;
} glvar;
enum { GLSL_PARAM_IN, GLSL_PARAM_OUT, GLSL_PARAM_INOUT };
typedef struct {
    char name[40], runtime_name[40];
    int name_pos, mode, readonly;
    glsl_type type;
} glsl_parameter;

typedef struct {
    char name[40];
    glsl_parameter params[GLSL_MAX_PARAMS];
    glsl_type result;
    int nparam, body_pos, first, end, precision, declared_at;
} func_def;

typedef struct {
    glvar *globals; int nglob, global_capacity;
    stmt  body[GLSL_MAX_STATEMENTS]; int nbody;
    func_def funcs[GLSL_MAX_FUNCTIONS]; int nfuncs;
    int has_main, main_end, frag_builtins, private_vary_floats, aggregate_layout;
    glsl_struct *structs;
    glsl_uniform_member *members;
    arena ast_arena;
} shader;

/* ---------------- flat bytecode IR (A2) ---------------- */
enum { IR_LOADK, IR_LOADV, IR_LOADU, IR_LOADS, IR_LOADZ, IR_LOADFC, IR_MOV,
       IR_SWZ, IR_NEG, IR_NOT, IR_INDEX, IR_BIN, IR_CMP, IR_TERN,
       IR_CONSTRUCT, IR_BUILTIN, IR_STOREL, IR_STOREF, IR_DISCARD,
       IR_LOADA, IR_STORECLIP, IR_STOREV };
/* IR_LOADFC: gl_FragCoord.xyzw (pixel centre). SIMT fills x/y from the raster
 * lane map (sgl_simt_frag_x/y); z=0, w=1. */
#define IR_MAXREG  96
#define IR_MAXINST 1024
typedef struct {
    short op, dst;
    short a, b, c;
    short args[8]; short nargs;
    int   i0, i1;
    signed char swz[4], swzn;
    float k;
} ir_inst;
typedef struct {
    int ok, ninst, nreg, nlocal;
    int simt_ok;
    ir_inst *inst;
} ir_prog;

typedef struct {
    char name[GLSL_UNIFORM_NAME_BYTES];
    int type, offset, is_sampler, unit, array_size, declared_array, fixed_unit;
} glsl_uniform_slot;

/* Optional register-resident specialised fragment kernel (Carmack lever): when
 * set at link time by glsl_fs_classify(), the SIMT executor calls it instead of
 * walking the per-op VM. Same SoA contract as glsl_run_fragment_simt_u. */
typedef int (*glsl_fs_kernel_fn)(struct glsl_program *p, const float *varys, int vl,
                                 const sgl_tex *const samplers[GLSL_MAX_SAMPLERS],
                                 const float *ustore, float *out);
typedef int (*glsl_vs_kernel_fn)(struct glsl_program *p, const float *attrs,
                                 const int *attr_map, int vl, float *clip, float *vary);

struct glsl_program {
    shader vs, fs;
    struct { char name[40]; int comp, offset, arr; } vary[GLSL_MAX_VARYING_FLOATS]; int nvary, nvaryfloats;
    glsl_uniform_slot *uni; int nuni, uniform_capacity;
    int sampler_array_units[GLSL_MAX_SAMPLERS];
    glsl_attrib_binding abind[GLSL_MAX_ATTRIBS]; int nabind;
    float ustore[GLSL_USTORE_FLOATS];
    int   linked;
    ir_prog fs_ir;
    ir_prog vs_ir;
    glsl_fs_kernel_fn fs_kernel;   /* 0 = use the VM */
    glsl_vs_kernel_fn vs_kernel;   /* 0 = use the vertex VM */
    unsigned int vary_live_mask;
    int   fs_has_discard;          /* FS uses discard -> SIMT must emit a per-lane kill mask */
    /* Immutable after successful link; values/sampler units are read live. */
    int kernel_binding[SGL_KERNEL_BINDING_COUNT];
    int   fs_alpha_zero_if_color_zero;
    unsigned long dbg_frags_kernel, dbg_frags_vm;
    const char   *dbg_kernel_name;
    int           dbg_id;
    unsigned long dbg_draws_opaque, dbg_draws_add, dbg_draws_alpha;
    /* Link-time cached frontend/GLSL metadata (eliminates per-draw IR/attrib/uniform scans). */
    unsigned int  cube_sampler_mask;
    unsigned int  used_sampler_mask;
    int           vs_used_locs[GLSL_MAX_ATTRIBS];
    int           vs_loc_to_attr[GLSL_MAX_ATTRIBS];
    int           vs_nused_locs;
    int           vs_compact_attr;
    int           vs_attr_slots;
    int           vs_pressure_score;
    int           vs_shadow_tmo;
    int           fs_uses_fragcoord;
    int           fs_cost_cached;
};

void glsl_fs_classify(struct glsl_program *p);   /* set fs_kernel if FS matches an archetype */

/* ---------------- scalar value ---------------- */
typedef struct {
    union { float v[16]; float *packed; };
    int n, matrix, scalar;
} gval;

/* ---------------- builtin IDs ---------------- */
enum { BI_TEXTURE2D, BI_DOT, BI_LENGTH, BI_DISTANCE, BI_NORMALIZE, BI_CROSS, BI_MIX,
       BI_CLAMP, BI_MIN, BI_MAX, BI_ABS, BI_FLOOR, BI_CEIL, BI_FRACT, BI_SIGN, BI_SQRT,
       BI_INVERSESQRT, BI_MOD, BI_STEP, BI_SMOOTHSTEP, BI_REFLECT, BI_POW,
       BI_TEXTURE2DPROJ, BI_TEXTURECUBE,
       /* transcendentals: gl4es emits sin/cos/exp2/log2 for Doom's ARB
        * SIN/COS/SCS/EX2/LG2; exp/log/tan/radians/degrees round out the set.
        * enum and glsl.c nm[] MUST stay index-parallel. */
       BI_SIN, BI_COS, BI_TAN, BI_EXP, BI_LOG, BI_EXP2, BI_LOG2, BI_RADIANS, BI_DEGREES,
       BI_COUNT };

/* ---- cross-file function declarations ---- */
gval  ir_do_builtin(int id, const gval *a, int nargs, const sgl_tex *const *samplers);
void  sample_cube_tex(const sgl_tex *t, float dx, float dy, float dz, float out[4]);
int   ir_run_fragment(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], float rgba[4]);
int   ir_run_fragment_u(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], const float *ustore, float rgba[4]);
int   glsl_run_fragment_ref_u(glsl_program *p, const float *varying, const sgl_tex *const samplers[GLSL_MAX_SAMPLERS], const float *ustore, float rgba[4]);
void  ir_free(ir_prog *ir);
void  ir_set_simt_ok(ir_prog *ir);
void  ir_compile_fs(glsl_program *p);
void  ir_compile_vs(glsl_program *p);

#endif /* SOFTGLES2_GLSL_H */
