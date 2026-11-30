/* Standalone host and dOS unit test for the GLSL ES interpreter. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "glsl.h"

static const char *VS =
    "#version 100\n"
    "attribute vec4 position;\n"
    "attribute vec4 color;\n"
    "attribute vec2 texcoord;\n"
    "uniform mat4 mvp;\n"
    "varying vec4 v_color;\n"
    "varying vec2 v_uv;\n"
    "void main(){\n"
    "  gl_Position = mvp * position;\n"
    "  v_color = color;\n"
    "  v_uv = texcoord;\n"
    "}\n";

static const char *FS =
    "precision mediump float;\n"
    "uniform sampler2D tex0;\n"
    "varying vec4 v_color;\n"
    "varying vec2 v_uv;\n"
    "void main(){\n"
    "  vec4 t = texture2D(tex0, v_uv);\n"
    "  gl_FragColor = v_color * t;\n"
    "}\n";

static int fails = 0;
static void chk(const char *what, float got, float want)
{
    float d = got - want; if (d < 0) d = -d;
    int ok = d < 1e-4f;
#if defined(SGL_BAREMETAL)
    uint32_t got_bits, want_bits;
    memcpy(&got_bits, &got, sizeof(got_bits));
    memcpy(&want_bits, &want, sizeof(want_bits));
    printf("  %s got=0x%08x want=0x%08x  %s\n", what,
           (unsigned)got_bits, (unsigned)want_bits, ok ? "ok" : "FAIL");
#else
    printf("  %-22s got=%.4f want=%.4f  %s\n", what, got, want, ok ? "ok" : "FAIL");
#endif
    if (!ok) fails++;
}

static void check_shader_dialect(void)
{
    static const struct { const char *source; int expected; } cases[] = {
        { "// #version 300 es\nprecision mediump float; void main(){ gl_FragColor=vec4(1.0); }", 1 },
        { "#version 300 es\nprecision mediump float; void main(){ gl_FragColor=vec4(1.0); }", 0 },
        { "#version 100\nvoid main(){ vec4 x=vec4(1.0); gl_FragColor=x; }", 0 },
        { "#version 100\nvoid main(){ mediump vec4 x=vec4(1.0); gl_FragColor=x; }", 1 },
        { "precision mediump float; out vec4 color; void main(){ color=vec4(1.0); }", 0 },
        { "precision mediump float; uniform sampler2D t; "
          "void main(){ gl_FragColor=texture(t, vec2(0.0)); }", 0 },
        { "precision mediump float; vec4 texture(vec2 p){ return vec4(p,0.0,1.0); } "
          "void main(){ gl_FragColor=texture(vec2(0.0)); }", 1 },
        { "#version 100\n#if 0\nprecision mediump float;\n#endif\n"
          "void main(){ float x=1.0; gl_FragColor=vec4(x); }", 0 },
        { "#version 100\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n"
          "#else\n#error wrong precision branch\n#endif\n"
          "void main(){ float x=1.0; gl_FragColor=vec4(x); }", 1 },
        { "#if 0\n#if 1\n#error inactive nested branch\n#endif\n"
          "#elif defined(GL_ES) && (__VERSION__ == 100) && (1 || UNKNOWN)\n"
          "precision mediump float;\n#else\n#error wrong expression\n#endif\n"
          "void main(){ gl_FragColor=vec4(1.0); }", 1 },
        { "#define IGNORE(x) 1\n#define TWO(x,y) ((x)+(y))\n"
          "#if IGNORE(TWO(1)) != 1\n#error unexpected result\n#endif\n"
          "precision mediump float;\nvoid main(){ gl_FragColor=vec4(1.0); }", 1 },
        { "#define INDEX 3\n#undef INDEX\n"
          "#ifndef INDEX\nprecision mediump float;\n#endif\n"
          "#line 74 8\n#if (__LINE__ != 74 || __FILE__ != 8)\n#error wrong line\n#endif\n"
          "void main(){ gl_FragColor=vec4(1.0); }", 1 },
        { "#if 1\nprecision mediump float;\nvoid main(){ gl_FragColor=vec4(1.0); }", 0 },
        { "#extension GL_EXT_shader_non_constant_global_initializers : enable\n"
          "precision mediump float;\nvoid main(){ gl_FragColor=vec4(1.0); }", 1 },
        { "precision mediump float; uniform int limit;"
          "void main(){ for(int i=0;i<limit;i++) gl_FragColor=vec4(1.0); }", 0 },
        { "precision mediump float;"
          "void main(){ for(int i=0;i<2;i++) i=4; gl_FragColor=vec4(1.0); }", 0 },
        { "precision mediump float;"
          "void main(){ for(int i=0;i<2;i+=0) gl_FragColor=vec4(1.0); }", 0 },
        { "precision mediump float;"
          "void main(){ for(int i=0;i>2;i++) undefined_call(); gl_FragColor=vec4(1.0); }", 0 },
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        char err[128] = {0};
        if (glsl_try_compile(1, cases[i].source, err, sizeof err) != cases[i].expected) {
            printf("shader dialect case %u failed: %s\n", (unsigned)i, err);
            ++fails;
        }
    }
}

static void check_loop_and_uniform_arrays(void)
{
    const char *vs = "void main(){ gl_Position=vec4(0.0,0.0,0.0,1.0); }";
    const char *fs =
        "#version 100\n"
        "#define ADD_ONE(x) ((x) + 1)\n"
        "#define ADVANCE ADD_ONE\n"
        "#define OUT(v) vec4((v), 0.0, 0.0, 1.0)\n"
        "precision mediump float;\n"
        "const int CAP=ADVANCE(ADD_ONE(2));\n"
        "uniform float values[CAP], untouched;\n"
        "void main(){\n"
        "  float sum=0.0;\n"
        "  int i=6;\n"
        "  for(int i=0;i<CAP;i++) {\n"
        "    if(i==1) continue;\n"
        "    if(i==3) break;\n"
        "    float term=values[i];\n"
        "    for(float j=1.0;j>=0.0;j-=1.0) sum+=term*j;\n"
        "  }\n"
        "  for(int j=1;j<0;j++) sum=42.0;\n"
        "  if(i!=6) sum=43.0; else sum+=untouched;\n"
        "  vec4 result=OUT(0.0);\n"
        "  for(int k=int(0.0);k<gl_MaxDrawBuffers;k++) result[k]=sum;\n"
        "  gl_FragColor=result;\n"
        "}\n";

    char err[128] = {0};
    glsl_program *p = glsl_program_create();
    if (!p || !glsl_attach_source(p, 0, vs, err, sizeof(err)) ||
        !glsl_attach_source(p, 1, fs, err, sizeof(err)) || !glsl_link(p, err, sizeof(err))) {
        printf("loop shader failed: %s\n", err);
        ++fails;
        glsl_program_destroy(p);
        return;
    }
    int first = glsl_uniform_location(p, "values");
    int third = glsl_uniform_location(p, "values[2]");
    int other = glsl_uniform_location(p, "untouched");
    char name[40] = {0};
    int size = 0, type = 0;
    if (first < 0 || third < 0 || other < 0 ||
        first != glsl_uniform_location(p, "values[0]") ||
        glsl_uniform_location(p, "values[4]") != -1 ||
        glsl_uniform_location(p, "untouched[0]") != -1 ||
        !glsl_get_uniform(p, 0, name, sizeof(name), &size, &type) ||
        strcmp(name, "values[0]") || size != 4 || type != 0x1406) {
        puts("uniform array locations or reflection failed");
        ++fails;
    }
    const float values[] = {2.f, 4.f, 6.f, 8.f};
    const float replacement[] = {4.f, 8.f, 42.f};
    const float untouched = 1.f;
    glsl_uniform(p, first, values, 4);
    glsl_uniform(p, other, &untouched, 1);
    glsl_uniform(p, third, replacement, 3);
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    float varyings[GLSL_MAX_VARYING_FLOATS] = {0};
    float rgba[4];
    glsl_run_fragment(p, varyings, samplers, rgba);
    chk("loop and uniform array", rgba[0], 7.f);
    glsl_program_destroy(p);
}

static void check_scalar_uniform_budget(void)
{
    const char *vs = "void main(){ gl_Position=vec4(0.0,0.0,0.0,1.0); }";
    char fs[4096];
    size_t n = (size_t)snprintf(fs, sizeof(fs),
        "precision mediump float;\nuniform mat4 unused[200];\n"
        "uniform samplerCube hidden[10];\nuniform float u0");
    for (int i = 1; i < 128; ++i)
        n += (size_t)snprintf(fs + n, sizeof(fs) - n, ",u%d", i);
    n += (size_t)snprintf(fs + n, sizeof(fs) - n, ";\nvoid main(){ gl_FragColor=vec4(u0");
    for (int i = 1; i < 128; ++i)
        n += (size_t)snprintf(fs + n, sizeof(fs) - n, "+u%d", i);
    snprintf(fs + n, sizeof(fs) - n, "); }");
    char err[128] = {0};
    glsl_program *p = glsl_program_create();
    if (!p || !glsl_attach_source(p, 0, vs, err, sizeof(err)) ||
        !glsl_attach_source(p, 1, fs, err, sizeof(err)) || !glsl_link(p, err, sizeof(err)) ||
        glsl_num_uniforms(p) != 128 || glsl_uniform_location(p, "u127") < 0 ||
        glsl_uniform_location(p, "unused") >= 0 || glsl_uniform_location(p, "hidden") >= 0) {
        printf("scalar uniform budget failed: %s\n", err);
        ++fails;
    }
    glsl_program_destroy(p);
}

static glsl_program *packing_fixture(const char *case_name, const char *vs, const char *fs,
                                     int should_link)
{
    char err[128] = {0};
    glsl_program *p = glsl_program_create();
    int compiled = p && glsl_attach_source(p, 0, vs, err, sizeof(err)) &&
        glsl_attach_source(p, 1, fs, err, sizeof(err));
    int linked = compiled && glsl_link(p, err, sizeof(err));
    if (!compiled || linked != should_link) {
        printf("%s packing fixture failed: %s\n", case_name, err);
        ++fails;
    }
    if (linked && should_link) return p;
    glsl_program_destroy(p);
    return NULL;
}

static void check_register_packing(void)
{
    const char *vs =
        "#define PARAMS varying vec4 a; varying mat3 b; varying vec2 c[3]; "
        "varying vec2 d[2], e; varying float f[3], g[2], h;\n"
        "PARAMS\n"
        "varying vec4 dead[9];\n"
        "void main(){ "
        "a=vec4(0.0); b=mat3(0.0); c[2]=vec2(0.0); d[1]=vec2(0.0); "
        "e=vec2(0.0); f[2]=0.0; g[1]=0.0; h=0.0; dead[0]=vec4(0.0); "
        "gl_Position=vec4(1.0); }";
    const char *fs =
        "precision mediump float;\n"
        "varying vec4 a; varying mat3 b; varying vec2 c[3]; varying vec2 d[2], e;"
        "varying float f[3], g[2], h; varying vec4 extra_not_referenced[9];\n"
        "void main(){"
        "gl_FragColor=a+vec4(b[0],0.0)+vec4(c[2],d[1])+vec4(e,f[2]+g[1],h);}";
    glsl_program *p = packing_fixture("Appendix A example", vs, fs, 1);
    if (p && glsl_num_varying_floats(p) != 31) {
        puts("active varying footprint mismatch");
        ++fails;
    }
    glsl_program_destroy(p);

    const char *bad_vs =
        "varying vec2 a[5],b[5],c[5]; void main(){a[4]=vec2(0.0);b[4]=a[4];"
        "c[4]=b[4];gl_Position=vec4(1.0);}";
    const char *bad_fs =
        "precision mediump float; varying vec2 a[5],b[5],c[5];"
        "void main(){gl_FragColor=vec4(a[4]+b[4]+c[4],0.0,1.0);}";
    packing_fixture("fragmented varying rectangles", bad_vs, bad_fs, 0);
    packing_fixture("oversized uniform rectangle", "void main(){gl_Position=vec4(1.0);}",
        "precision mediump float; uniform float u[129];"
        "void main(){gl_FragColor=vec4(u[128]);}", 0);
    packing_fixture("built-in varying budget",
        "varying vec4 a[8];void main(){a[7]=vec4(0.0);gl_Position=vec4(1.0);}",
        "precision mediump float;varying vec4 a[8];"
        "void main(){gl_FragColor=a[7]+gl_FragCoord;}", 0);
    packing_fixture("missing fragment input", "void main(){gl_Position=vec4(1.0);}",
        "precision mediump float;varying vec4 missing;void main(){gl_FragColor=missing;}", 0);
}

static void check_aggregate_uniforms(void)
{
    const char *vs = "void main(){gl_Position=vec4(1.0);}";
    const char *fs =
        "precision mediump float;"
        "struct Material { ivec3 scale; bvec2 flag; };"
        "struct Light { Material mat[2]; float intensity[4]; mat4 unused[200]; };"
        "uniform Light light[3];"
        "void main(){"
        "ivec3 dims=light[2].mat[1].scale/ivec3(2,3,2);"
        "bvec2 flags=not(light[2].mat[1].flag);"
        "float x=all(equal(flags,bvec2(true,false)))?float(dims.x):99.0;"
        "gl_FragColor=vec4(x,float(dims.y),light[2].intensity[2],1.0);"
        "}";
    glsl_program *p = packing_fixture("nested uniform struct", vs, fs, 1);
    if (!p) return;
    int scale_slot = glsl_uniform_location(p, "light[2].mat[1].scale");
    int flag_slot = glsl_uniform_location(p, "light[2].mat[1].flag");
    int intensity_slot = glsl_uniform_location(p, "light[2].intensity[2]");
    int inactive_slot = glsl_uniform_location(p, "light[0].mat[1].scale");
    if (scale_slot < 0 || flag_slot < 0 || intensity_slot < 0 || inactive_slot >= 0 ||
        glsl_num_uniforms(p) != 3) {
        puts("private, indexed or inactive uniform structure reflection failed");
        ++fails;
    }
    const int scale[] = {7, -7, 5}, flags[] = {0, 5};
    const float intensity = 0.25f;
    glsl_uniform_ints(p, scale_slot, scale, 3);
    glsl_uniform_ints(p, flag_slot, flags, 2);
    glsl_uniform(p, intensity_slot, &intensity, 1);
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    float rgba[4];
    glsl_run_fragment(p, NULL, samplers, rgba);
    chk("ivec division and bvec predicates", rgba[0], 3.f);
    chk("negative signed division", rgba[1], -2.f);
    chk("struct array uniform value", rgba[2], intensity);
    glsl_program_destroy(p);

    packing_fixture("mismatched struct uniform",
        "struct Shared{vec2 value;};uniform Shared u;void main(){gl_Position=vec4(u.value,0.0,1.0);}",
        "precision mediump float;struct Shared{vec3 value;};uniform Shared u;"
        "void main(){gl_FragColor=vec4(u.value,1.0);}", 0);
    packing_fixture("oversized active struct field",
        vs, "precision mediump float;struct Data{float field[129];};uniform Data u;"
        "void main(){gl_FragColor=vec4(u.field[128]);}", 0);

    p = packing_fixture("loop-indexed fragment struct", vs,
        "precision mediump float;struct Data{float field[2];};uniform Data u[2];"
        "void main(){float x=0.0;for(int i=0;i<2;i++)x+=u[i].field[i];gl_FragColor=vec4(x);}", 1);
    if (p) {
        const float a = 0.375f, b = 0.5f;
        glsl_uniform(p, glsl_uniform_location(p, "u[0].field[0]"), &a, 1);
        glsl_uniform(p, glsl_uniform_location(p, "u[1].field[1]"), &b, 1);
        glsl_run_fragment(p, NULL, samplers, rgba);
        chk("fragment loop struct indices", rgba[0], 0.875f);
        glsl_program_destroy(p);
    }
}

static void check_dynamic_vertex_uniform_indices(void)
{
    const char *vs =
        "struct Entry{float field[3];};struct Group{Entry entry[2];};"
        "struct Tint{float shade;};uniform Tint tint[2];"
        "uniform Group group[2];uniform float y[3];uniform int a,b,c;"
        "void main(){Tint t=tint[a];gl_Position=vec4(group[a].entry[b].field[c],y[b],t.shade,1.0);}";
    const char *fs = "precision mediump float;void main(){gl_FragColor=vec4(1.0);}";
    glsl_program *p = packing_fixture("dynamic vertex indices", vs, fs, 1);
    if (!p) return;
    const int a = 1, b = 0, c = 2;
    const float x = 0.25f, y = 0.5f, z = 0.75f;
    glsl_uniform_ints(p, glsl_uniform_location(p, "a"), &a, 1);
    glsl_uniform_ints(p, glsl_uniform_location(p, "b"), &b, 1);
    glsl_uniform_ints(p, glsl_uniform_location(p, "c"), &c, 1);
    glsl_uniform(p, glsl_uniform_location(p, "group[1].entry[0].field[2]"), &x, 1);
    glsl_uniform(p, glsl_uniform_location(p, "y[0]"), &y, 1);
    glsl_uniform(p, glsl_uniform_location(p, "tint[1].shade"), &z, 1);
    const float attributes[GLSL_MAX_ATTRIBS][4] = {{0}};
    float position[4];
    glsl_run_vertex(p, attributes, position, NULL);
    chk("vertex runtime struct indices", position[0], x);
    chk("vertex runtime uniform index", position[1], y);
    chk("vertex runtime whole uniform struct", position[2], z);
    glsl_program_destroy(p);
}

static void check_local_aggregates(void)
{
    const char *vs = "void main(){gl_Position=vec4(1.0);}";
    const char *fs =
        "precision mediump float;"
        "struct Pair{vec2 xy;bool ok;};struct Box{Pair pairs[2];};"
        "uniform Pair settings;"
        "const Pair seed=Pair(vec2(0.25,0.5),true);"
        "int picks=0;int pick(){picks+=1;return 0;}"
        "float readPair(Pair p){p.xy.x=0.0;return p.xy.y;}"
        "void transfer(in Pair a[2],inout Box b,out Pair c){"
        "b.pairs[0]=a[1];c=b.pairs[0];a[1].xy=vec2(0.0);"
        "}"
        "void main(){"
        "struct Inner{Pair p;mat2 t;};"
        "const Inner init=Inner(seed,mat2(1.0));Inner x=init;x.t[1][0]=0.75;"
        "Pair a=seed,b=settings,c; c=(a=b);"
        "Pair items[2];items[0]=x.p;items[1]=c;Box box;"
        "transfer(items,box,items[pick()]);"
        "gl_FragColor=vec4(readPair(settings),x.t[1][0],float(picks)*0.25,"
        "items[0]==b&&items[1]==b&&box.pairs[0]==b&&a==c?1.0:0.0);"
        "}";
    glsl_program *p = packing_fixture("local aggregates and function frames", vs, fs, 1);
    if (p) {
        const float xy[] = { 0.375f, 0.625f };
        const int ok = 1;
        glsl_uniform(p, glsl_uniform_location(p, "settings.xy"), xy, 2);
        glsl_uniform_ints(p, glsl_uniform_location(p, "settings.ok"), &ok, 1);
        const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
        float rgba[4] = {0};
        glsl_run_fragment(p, NULL, samplers, rgba);
        chk("whole uniform argument", rgba[0], 0.625f);
        chk("nested matrix local lvalue", rgba[1], 0.75f);
        chk("copy-out index evaluates once", rgba[2], 0.25f);
        chk("array and structure copy-in/out", rgba[3], 1.f);
        glsl_program_destroy(p);
    }
    static const char *const invalid[] = {
        "struct A{float x;};struct B{float x;};void main(){A a;B b;a=b;}",
        "struct A{float x;};struct B{float x;};void main(){A a;B b;bool e=a==b;}",
        "struct A{float x;};void main(){A a=A(1);}",
        "struct A{float x;};void main(){A a=A(1.0,2.0);}",
        "struct A{float x;};uniform A u;void main(){const A a=u;}",
        "struct A{float x[2];};void main(){A a;A b;a=b;}",
        "struct A{float x[2];};struct B{A a;};void main(){B a;B b;bool e=a==b;}",
        "struct A{float x[2];};void main(){float x[2];A a=A(x);}",
        "struct A{sampler2D s;};uniform A a,b;void main(){bool e=a==b;}",
        "void c(out float a[2]){a[0]=1.0;}void main(){float a[3];c(a);}",
        "struct A{float x;};void c(out A a){a.x=1.0;}void main(){c(A(0.0));}",
        "struct A{float x;};uniform A a;void c(inout A a){a.x=1.0;}void main(){c(a);}",
        "struct A{float x;};A f(A a){return f(a);}void main(){A a=f(A(0.0));}",
        "void main(){vec4 a[100];vec4 b[100];a[0]=b[0];}"
    };
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        char source[160];
        char err[128] = {0};
        snprintf(source, sizeof(source), "precision mediump float;%s", invalid[i]);
        if (glsl_try_compile(1, source, err, sizeof(err))) {
            printf("invalid aggregate shader %d compiled\n", (int)i);
            ++fails;
        }
    }
}

static void check_small_matrix_uniforms(void)
{
    const char *vs = "void main(){ gl_Position=vec4(0.0,0.0,0.0,1.0); }";
    const char *fs =
        "precision mediump float;\n"
        "uniform mat2 m[2];\n"
        "uniform mat3 n;\n"
        "void main(){\n"
        "  mat2 composed=m[1]*mat2(2.0);\n"
        "  vec2 a=composed*vec2(0.25,0.125);\n"
        "  vec3 b=vec3(1.0,0.0,0.0)*n;\n"
        "  gl_FragColor=vec4(a.x,b.z,m[0][1].y*0.25,1.0);\n"
        "}\n";
    char err[128] = {0};
    glsl_program *p = glsl_program_create();
    if (!p || !glsl_attach_source(p, 0, vs, err, sizeof(err)) ||
        !glsl_attach_source(p, 1, fs, err, sizeof(err)) || !glsl_link(p, err, sizeof(err))) {
        printf("matrix uniform shader failed: %s\n", err);
        ++fails;
        glsl_program_destroy(p);
        return;
    }
    const float m[] = { 3.f,0.f,0.f,2.f,  1.f,2.f,1.f,1.f };
    const float n[] = { 1.f,0.f,0.f,  0.f,1.f,0.f,  0.25f,0.f,1.f };
    glsl_uniform(p, glsl_uniform_location(p, "m[0]"), m, 8);
    glsl_uniform(p, glsl_uniform_location(p, "n"), n, 9);
    char uniform_name[40] = {0};
    int size, type;
    if (!glsl_get_uniform(p, 0, uniform_name, sizeof(uniform_name), &size, &type) ||
        strcmp(uniform_name, "m[0]") || size != 2 || type != 0x8B5A ||
        !glsl_get_uniform(p, 1, uniform_name, sizeof(uniform_name), &size, &type) ||
        strcmp(uniform_name, "n") || size != 1 || type != 0x8B5B) {
        puts("matrix uniform reflection failed");
        ++fails;
    }
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    float varyings[GLSL_MAX_VARYING_FLOATS] = {0}, rgba[4];
    glsl_run_fragment(p, varyings, samplers, rgba);
    chk("mat2 array product", rgba[0], 0.75f);
    chk("vector mat3 product", rgba[1], 0.25f);
    chk("matrix column", rgba[2], 0.5f);
    glsl_program_destroy(p);
}

static void check_aggregate_language_edges(void)
{
    static const struct {
        const char *name;
        const char *source;
        float expected[4];
    } valid[] = {
        {
            "wide structure and matrix constructors",
            "precision mediump float;"
            "struct Wide{float a,b,c,d,e,f,g,h,i,j,k,l;};"
            "Wide make(){return Wide(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,0.625);}"
            "void main(){"
            "mat3 a=mat3(0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.75);"
            "mat4 b=mat4(0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,"
            "0.0,0.375,0.0,0.0, 0.0,0.0,0.0,0.875);"
            "gl_FragColor=vec4(make().l,a[2][2],b[3][3],b[2][1]);}",
            {0.625f, 0.75f, 0.875f, 0.375f}
        },
        {
            "constant aggregate projection and type shadowing",
            "precision mediump float;"
            "struct Span{int extent;};const Span limit=Span(3);"
            "struct Bank{vec4 value[limit.extent];};"
            "void main(){Bank bank;bank.value[limit.extent-1]=vec4(0.25);float inner=0.0;"
            "{struct Span{ivec2 bounds;};const Span local=Span(ivec2(2,1));"
            "float samples[local.bounds.x];samples[local.bounds.y]=0.625;inner=samples[1];}"
            "Span after=Span(4);gl_FragColor=vec4(bank.value[2].x,inner,float(after.extent)*0.125,1.0);}",
            {0.25f, 0.625f, 0.5f, 1.0f}
        },
        {
            "aggregate expressions and parameter evaluation",
            "precision mediump float;"
            "struct Item{float value;bool flag;};struct Store{Item item[2];};"
            "int order=0;float branch=0.0;"
            "int choose(int n){order=4*order+n;return n-1;}"
            "Item record(Item p,float tag){branch+=tag;return p;}"
            "void exchange(inout Item lhs,out Item rhs){rhs=lhs;lhs.value+=0.25;}"
            "void main(){Store s;s.item[0]=Item(0.125,true);s.item[1]=Item(0.625,false);"
            "exchange(s.item[choose(1)],s.item[choose(2)]);"
            "Item result=order==6?record(s.item[0],0.125):record(s.item[1],0.625);"
            "int callOrder=order;order=0;"
            "float value=(s.item[(choose(1),1)].value+=float(choose(2))*0.125);"
            "gl_FragColor=vec4(result.value,value,float(callOrder)*0.125,"
            "order==6&&s.item[1]==Item(0.25,true)?branch:0.0);}",
            {0.375f, 0.25f, 0.75f, 0.125f}
        },
        {
            "anonymous structure and nested array copy-back",
            "precision mediump float;"
            "struct{vec2 tint;bool enabled;} a,b;"
            "struct Bank{float sampleValue[2];};"
            "void update(inout float values[2]){values[0]+=0.25;values[1]*=0.5;}"
            "void main(){a.tint=vec2(0.25,0.75);a.enabled=true;b=(a);"
            "Bank bank;bank.sampleValue[0]=0.125;bank.sampleValue[1]=1.5;"
            "update((bank.sampleValue));"
            "gl_FragColor=vec4(b.tint.x,bank.sampleValue[0],bank.sampleValue[1],"
            "a==b&&b.enabled?1.0:0.0);}",
            {0.25f, 0.375f, 0.75f, 1.0f}
        },
        {
            "successive whole structure temporaries",
            "precision mediump float;"
            "struct Wide{mat4 a,b,c,d,e,f,g,h;float value;};"
            "Wide make(){Wide w;w.a=mat4(0.0);w.b=w.a;w.c=w.a;w.d=w.a;"
            "w.e=w.a;w.f=w.a;w.g=w.a;w.h=w.a;w.value=0.0625;return w;}"
            "void main(){gl_FragColor=vec4("
            "make().value+make().value+make().value+make().value+"
            "make().value+make().value+make().value+make().value+"
            "make().value+make().value+make().value+make().value);}",
            {0.75f, 0.75f, 0.75f, 0.75f}
        },
        {
            "aggregate overload of a built-in function",
            "precision mediump float;"
            "struct Record{vec2 direction;float span;};"
            "float length(Record r){return r.span;}"
            "void main(){Record r=Record(vec2(0.75,0.0),0.25);"
            "gl_FragColor=vec4(length(r),length(r.direction),"
            "length(Record(vec2(0.0),0.5)),1.0);}",
            {0.25f, 0.75f, 0.5f, 1.0f}
        }
    };
    const char *vs = "void main(){gl_Position=vec4(1.0);}";
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); ++i) {
        glsl_program *p = packing_fixture(valid[i].name, vs, valid[i].source, 1);
        if (p) {
            float rgba[4] = {0};
            glsl_run_fragment(p, NULL, samplers, rgba);
            for (int channel = 0; channel < 4; ++channel) {
                char name[96];
                snprintf(name, sizeof(name), "%s channel %d", valid[i].name, channel);
                chk(name, rgba[channel], valid[i].expected[channel]);
            }
            glsl_program_destroy(p);
        }
    }

    static const struct { const char *name, *source; } invalid[] = {
        {"duplicate members", "struct S{float v;int v;};void main(){}"},
        {"embedded structure", "struct S{struct T{float v;} t;};void main(){}"},
        {"self-referential structure", "struct S{S value;};void main(){}"},
        {"expired structure type", "void main(){{struct S{float v;};}S after;}"},
        {"structure hides an outer variable",
         "int S=1;void main(){struct S{float v;};gl_FragColor=vec4(float(S));}"},
        {"distinct declarations of same-named structure",
         "struct S{float v;};void main(){S outer;{struct S{float v;};S inner;outer=inner;}}"},
        {"conditional with distinct structure types",
         "struct A{float v;};struct B{float v;};void main(){float a=(true?A(0.0):B(1.0)).v;}"},
        {"returning a nested structure with an array",
         "struct A{float v[2];};struct B{A a;};B make(B a){return a;}void main(){}"},
        {"constant parameter as constant array extent",
         "struct S{int n;};void f(const in S s){float a[s.n];a[0]=0.0;}void main(){}"},
        {"constant aggregate index out of bounds",
         "struct S{int n;};const S dim=S(2);void main(){float a[dim.n];a[dim.n]=0.0;}"}
    };
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        char source[256];
        char err[128] = {0};
        snprintf(source, sizeof(source), "precision mediump float;%s", invalid[i].source);
        if (glsl_try_compile(1, source, err, sizeof(err))) {
            printf("%s accepted an invalid shader\n", invalid[i].name);
            ++fails;
        }
    }

    /* Comparing two 512-float returns retains the first while the second
     * calls little(), which needs one additional temporary float. */
    const char *scratch_overflow =
        "precision mediump float;"
        "struct Small{float x;};"
        "struct Wide{mat4 a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s,t,u,v,w,x,y,z,aa,ab,ac,ad,ae,af;};"
        "Small little(){return Small(0.25);}"
        "Wide make(){Wide w;w.a[0][0]=little().x;return w;}"
        "void main(){bool same=make()==make();gl_FragColor=vec4(float(same));}";
    char err[128] = {0};
    if (glsl_try_compile(1, scratch_overflow, err, sizeof(err)) ||
        strcmp(err, "shader exceeds scalar temporary storage limit")) {
        printf("temporary aggregate storage check failed: %s\n", err);
        ++fails;
    }
}

int main(void)
{
    check_shader_dialect();
    check_loop_and_uniform_arrays();
    check_scalar_uniform_budget();
    check_small_matrix_uniforms();
    check_register_packing();
    check_aggregate_uniforms();
    check_local_aggregates();
    check_aggregate_language_edges();
    check_dynamic_vertex_uniform_indices();
    char err[128] = {0};
    glsl_program *p = glsl_program_create();
    if (!glsl_attach_source(p, 0, VS, err, sizeof err)) { printf("VS compile error: %s\n", err); return 1; }
    if (!glsl_attach_source(p, 1, FS, err, sizeof err)) { printf("FS compile error: %s\n", err); return 1; }
    if (!glsl_link(p, err, sizeof err)) { printf("link error: %s\n", err); return 1; }

    printf("locations: position=%d color=%d texcoord=%d  mvp=%d tex0=%d  varyingFloats=%d\n",
           glsl_attrib_location(p, "position"), glsl_attrib_location(p, "color"),
           glsl_attrib_location(p, "texcoord"),
           glsl_uniform_location(p, "mvp"), glsl_uniform_location(p, "tex0"),
           glsl_num_varying_floats(p));

    /* mvp = translation by (0.1, 0.2, 0) in column-major order */
    float mvp[16] = {1,0,0,0,  0,1,0,0,  0,0,1,0,  0.1f,0.2f,0,1};
    glsl_uniform(p, glsl_uniform_location(p, "mvp"), mvp, 16);
    glsl_uniform_sampler(p, glsl_uniform_location(p, "tex0"), 0);

    /* a 2x2 texture: red, green / blue, white */
    uint32_t texels[4] = {
        0xFF0000FFu, /* (0,0) R */  0xFF00FF00u, /* (1,0) G */
        0xFFFF0000u, /* (0,1) B */  0xFFFFFFFFu, /* (1,1) W */
    };
    sgl_tex tex = {
        .w = 2, .h = 2, .texels = texels,
        .min_filter = 0, .wrap = 0,
    };
    const sgl_tex *samplers[GLSL_MAX_SAMPLERS] = {0};
    samplers[0] = &tex;

    /* vertex */
    float attribs[GLSL_MAX_ATTRIBS][4] = {{0}};
    int lp = glsl_attrib_location(p, "position");
    int lc = glsl_attrib_location(p, "color");
    int lt = glsl_attrib_location(p, "texcoord");
    attribs[lp][0]=0.5f; attribs[lp][1]=0.5f; attribs[lp][2]=0.0f; attribs[lp][3]=1.0f;
    attribs[lc][0]=1.0f; attribs[lc][1]=0.5f; attribs[lc][2]=0.25f; attribs[lc][3]=1.0f;
    attribs[lt][0]=0.0f; attribs[lt][1]=0.0f;  /* sample texel (0,0) = red */

    float clip[4], vary[GLSL_MAX_VARYING_FLOATS];
    glsl_run_vertex(p, (const float (*)[4])attribs, clip, vary);
#if !defined(SGL_BAREMETAL)
    printf("VS: clip=(%.3f,%.3f,%.3f,%.3f)\n", clip[0],clip[1],clip[2],clip[3]);
#endif
    printf("--- vertex stage (mat4*vec4 translate) ---\n");
    chk("clip.x", clip[0], 0.6f);   /* 0.5 + 0.1 */
    chk("clip.y", clip[1], 0.7f);   /* 0.5 + 0.2 */
    chk("clip.w", clip[3], 1.0f);

    /* fragment: v_color * texel(0,0)=red(1,0,0,1) -> (1,0,0,0.25? no a=1*1)=(1,0,0,1) */
    float rgba[4];
    int kept = glsl_run_fragment(p, vary, samplers, rgba);
#if defined(SGL_BAREMETAL)
    printf("FS: kept=%d\n", kept);
#else
    printf("FS: kept=%d rgba=(%.3f,%.3f,%.3f,%.3f)\n", kept, rgba[0],rgba[1],rgba[2],rgba[3]);
#endif
    printf("--- fragment stage (color * texture) ---\n");
    chk("frag.r", rgba[0], 1.0f);   /* 1.0 * 1.0 */
    chk("frag.g", rgba[1], 0.0f);   /* 0.5 * 0.0 */
    chk("frag.b", rgba[2], 0.0f);   /* 0.25 * 0.0 */
    chk("frag.a", rgba[3], 1.0f);   /* 1.0 * 1.0 */

    /* sample the white texel (1,1): color * white = color */
    vary[4]=1.0f; vary[5]=1.0f;
    glsl_run_fragment(p, vary, samplers, rgba);
    printf("--- fragment stage (white texel) ---\n");
    chk("frag.r(W)", rgba[0], 1.0f);
    chk("frag.g(W)", rgba[1], 0.5f);
    chk("frag.b(W)", rgba[2], 0.25f);

    glsl_program_destroy(p);
    printf(fails ? "\nRESULT: %d FAILURE(S)\n" : "\nRESULT: all checks passed\n", fails);
    return fails ? 1 : 0;
}
