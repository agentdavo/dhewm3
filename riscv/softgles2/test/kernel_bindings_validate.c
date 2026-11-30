/* Dynamic sampler values, uniform values, and relinked attribute locations. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "glsl.h"

static const char *vs =
"attribute vec4 _gl4es_Vertex; attribute vec4 _gl4es_Color;\n"
"uniform mat4 _gl4es_ModelViewProjectionMatrix;\n"
"varying vec4 Color; varying vec4 TexCoord_0;\n"
"void main(){gl_Position=_gl4es_ModelViewProjectionMatrix*_gl4es_Vertex;"
"Color=_gl4es_Color;TexCoord_0=vec4(0.5,0.5,0.0,1.0);}";
static const char *fs =
"precision mediump float; varying vec4 Color; varying vec4 TexCoord_0;\n"
"uniform sampler2D _gl4es_TexSampler_0;\n"
"void main(){gl_FragColor=Color*texture2D(_gl4es_TexSampler_0,TexCoord_0.xy);}";
static float vary[GLSL_MAX_VARYING_FLOATS * GLSL_SIMT_MAXLANE];
static float out[4 * GLSL_SIMT_MAXLANE], clip[4 * GLSL_SIMT_MAXLANE];
static float attrs[GLSL_MAX_ATTRIBS * 4 * GLSL_SIMT_MAXLANE];
static uint32_t red = 0xff0000ffu, green = 0xff00ff00u;

/* Doom's reflection and cube-map shaders need more than the colour output of
 * the simple MVP kernel. Check the produced coordinates, not its selection. */
static int reflection_coordinates(void)
{
    const char *vertex[] = {
        "attribute vec4 _gl4es_Vertex; attribute vec4 _gl4es_Color;"
        "attribute vec3 _gl4es_Normal; uniform mat4 _gl4es_ModelViewProjectionMatrix;"
        "uniform vec4 _gl4es_Vertex_ProgramEnv_5;"
        "varying vec4 Color; varying vec4 TC0; varying vec4 TC1;"
        "void main(){gl_Position=_gl4es_ModelViewProjectionMatrix*_gl4es_Vertex;"
        "Color=_gl4es_Color; TC0=vec4(_gl4es_Normal,1.0);"
        "TC1=_gl4es_Vertex_ProgramEnv_5-_gl4es_Vertex;}",
        "attribute vec4 _gl4es_Vertex; attribute vec4 _gl4es_Color;"
        "attribute vec4 _gl4es_MultiTexCoord0; uniform mat4 _gl4es_ModelViewProjectionMatrix;"
        "varying vec4 Color; varying vec3 TC0;"
        "void main(){gl_Position=_gl4es_ModelViewProjectionMatrix*_gl4es_Vertex;"
        "Color=_gl4es_Color; TC0=_gl4es_MultiTexCoord0.stp;}"
    };
    const char *fragment[] = {
        "precision mediump float; varying vec4 Color; varying vec4 TC0; varying vec4 TC1;"
        "void main(){gl_FragColor=Color+TC0+TC1;}",
        "precision mediump float; varying vec4 Color; varying vec3 TC0;"
        "uniform samplerCube _gl4es_TexSampler_0;"
        "void main(){gl_FragColor=Color*textureCube(_gl4es_TexSampler_0,TC0);}"
    };
    for (int kind=0; kind<2; ++kind) {
        char err[160]={0};
        glsl_program *p=glsl_program_create();
        if (!p || !glsl_attach_source(p,0,vertex[kind],err,sizeof err) ||
            !glsl_attach_source(p,1,fragment[kind],err,sizeof err) || !glsl_link(p,err,sizeof err)) {
            printf("[bindings] FAIL reflection link: %s\n",err); return 1;
        }
        float identity[16]={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
        float eye[4]={8,9,10,1};
        glsl_uniform(p,glsl_uniform_location(p,"_gl4es_ModelViewProjectionMatrix"),identity,16);
        if (!kind) glsl_uniform(p,glsl_uniform_location(p,"_gl4es_Vertex_ProgramEnv_5"),eye,4);
        float input[GLSL_MAX_ATTRIBS][4]={{0}}, expected_clip[4], expected_vary[GLSL_MAX_VARYING_FLOATS];
        for (int a=0;a<GLSL_MAX_ATTRIBS;++a) for(int c=0;c<4;++c) {
            input[a][c]=(float)(a+c+1)*0.125f;
            for(int lane=0;lane<7;++lane) attrs[(a*4+c)*GLSL_SIMT_MAXLANE+lane]=input[a][c];
        }
        glsl_run_vertex(p,input,expected_clip,expected_vary);
        for (int i=0;i<GLSL_MAX_VARYING_FLOATS*GLSL_SIMT_MAXLANE;++i) vary[i]=-999.f;
        if (!glsl_run_vertex_simt(p,attrs,7,clip,vary)) return 1;
        for(int k=0;k<p->nvaryfloats;++k) for(int lane=0;lane<7;++lane)
            if(vary[k*GLSL_SIMT_MAXLANE+lane]!=expected_vary[k]) {
                printf("[bindings] FAIL reflection kind=%d varying=%d lane=%d\n",kind,k,lane); return 1;
            }
        glsl_program_destroy(p);
    }
    return 0;
}

int kmain(void)
{
    if (reflection_coordinates()) return 1;
    glsl_program *p = glsl_program_create();
    char err[160];
    if (!p || !glsl_attach_source(p, 0, vs, err, sizeof err) ||
        !glsl_attach_source(p, 1, fs, err, sizeof err) || !glsl_link(p, err, sizeof err)) {
        printf("[bindings] FAIL link: %s\n", err); return 1;
    }
    sgl_tex a = {0}, b = {0};
    a.texels = &red; a.w = a.h = 1;
    b.texels = &green; b.w = b.h = 1;
    const sgl_tex *textures[GLSL_MAX_SAMPLERS] = {&a, &b};
    for (int c = 0; c < 4; ++c) vary[c * GLSL_SIMT_MAXLANE] = 1.f;
    vary[4 * GLSL_SIMT_MAXLANE] = vary[5 * GLSL_SIMT_MAXLANE] = 0.5f;
    if (!p->fs_kernel) { puts("[bindings] FAIL missing fragment kernel"); return 1; }
    int sampler = glsl_uniform_location(p, "_gl4es_TexSampler_0");
    for (int unit = 0; unit < 2; ++unit) {
        glsl_uniform_sampler(p, sampler, unit);
        if (!p->fs_kernel(p, vary, 1, textures, p->ustore, out) ||
            out[0] != (unit == 0 ? 1.f : 0.f) ||
            out[GLSL_SIMT_MAXLANE] != (unit == 1 ? 1.f : 0.f)) {
            puts("[bindings] FAIL sampler update"); return 1;
        }
    }
    /* A successful relink must rebuild the attribute metadata. */
    glsl_bind_attrib(p, 2, "_gl4es_Vertex");
    if (!glsl_link(p, err, sizeof err)) { puts("[bindings] FAIL relink"); return 1; }
    float m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    int loc = glsl_uniform_location(p, "_gl4es_ModelViewProjectionMatrix");
    attrs[(2 * 4) * GLSL_SIMT_MAXLANE] = 0.25f;
    attrs[(2 * 4 + 3) * GLSL_SIMT_MAXLANE] = 1.f;
    for (int scale = 1; scale <= 2; ++scale) {
        m[0] = (float)scale; glsl_uniform(p, loc, m, 16);
        if (!glsl_run_vertex_simt(p, attrs, 1, clip, vary) || clip[0] != 0.25f * scale ||
            vary[4 * GLSL_SIMT_MAXLANE] != 0.5f ||
            vary[5 * GLSL_SIMT_MAXLANE] != 0.5f ||
            vary[7 * GLSL_SIMT_MAXLANE] != 1.f) {
            puts("[bindings] FAIL relink/uniform update"); return 1;
        }
    }
    puts("[bindings] PASS sampler update, relink, attribute remap, matrix update");
    glsl_program_destroy(p);
    return 0;
}
