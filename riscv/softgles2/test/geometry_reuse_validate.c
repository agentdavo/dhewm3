#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"
#include "sg_math.h"
#include "glsl.h"

#define W 67
#define H 73
extern int sgl_fragment_rows,sgl_fragment_thin_rows,sgl_dither_enabled,sgl_vary_setup_lazy;
static float va[32],vb[32],vc[32];
static unsigned calls,lanes;
static glsl_program *program;
static sgl_tex texture;
static uint32_t texels[64*64];
static int shade(void *ctx,const float *v,int n,float *out)
{
    ++calls;lanes+=(unsigned)n;
    if(ctx==(void*)2) {
        const sgl_tex *samplers[GLSL_MAX_SAMPLERS]={&texture};
        return glsl_run_fragment_simt(program,v,8,n,samplers,out);
    }
    /* Encode every input bit into the stored RGB so sub-quantization changes
     * cannot hide in a framebuffer-only comparison. Include both coordinates. */
    for(int l=0;l<n;++l) {
        uint32_t hash=2166136261u,bits;
        for(int k=0;k<8;++k){memcpy(&bits,v+k*SGL_SIMT_LANES+l,4);hash=(hash^bits)*16777619u;}
        memcpy(&bits,sgl_simt_frag_x+l,4);hash=(hash^bits)*16777619u;
        memcpy(&bits,sgl_simt_frag_y+l,4);hash=(hash^bits)*16777619u;
        out[l]=(hash&255)*(1.f/255.f);
        out[SGL_SIMT_LANES+l]=((hash>>8)&255)*(1.f/255.f);
        out[2*SGL_SIMT_LANES+l]=((hash>>16)&255)*(1.f/255.f);
        out[3*SGL_SIMT_LANES+l]=.625f;
        out[4*SGL_SIMT_LANES+l]=ctx&&v[l]>.43f?1.f:0.f;
    }
    return 1;
}
static void reset(sgl_framebuffer *fb,int hidden)
{
    for(int i=0;i<W*H;++i){fb->color[i]=0x12345678u+i*31;fb->depth[i]=hidden?.1f:(i%7?.9f:.1f);fb->stencil[i]=(unsigned char)i;}
}
static void draw(sgl_framebuffer *fb,sgl_drawstate st,int cached,int reverse,int width,int real)
{
    sgl_pvert a={1.3f,-2,.3f,1,va},b={1.3f+width,8,.5f,.7f,vb},c={2.1f,76,.4f,.4f,vc};
    if(width<0){a.x=-3.f;a.y=-5.f;b.x=31.f-width;b.y=35.f;c.x=65.f;c.y=75.f;}
    sgl_pvert *B=reverse?&c:&b,*C=reverse?&b:&c;
    sgl_tri_setup setup;
    if(cached&&!sgl_tri_setup_init(&setup,&a,B,C,8,&st))return;
    int tilew=width<0?64:16,tileh=width<0?16:8;
    for(int y=0;y<H;y+=tileh)for(int x=0;x<W&&(width<0||x<=1.3f+width);x+=tilew) {
        st.clip_x0=x;st.clip_x1=x+tilew;st.clip_y0=y;st.clip_y1=y+tileh;
        void *ctx=real?(void*)2:st.has_discard?(void*)1:0;
        if(cached)sgl_raster_tri_prepared(fb,&setup,8,&st,0,shade,ctx);
        else sgl_raster_tri_prog(fb,&a,B,C,8,&st,0,shade,ctx);
    }
}
int kmain(void)
{
    extern int sgl_hiz_enabled;sgl_hiz_enabled=0;
    sgl_framebuffer *ref=sgl_fb_create(W,H),*fb=sgl_fb_create(W,H);
    if(!ref||!fb){puts("[geometry] FAIL allocation");return 1;}
    for(int k=0;k<32;++k){va[k]=.17f+k*.013f;vb[k]=.87f-k*.011f;vc[k]=.57f+k*.007f;}
    for(int i=0;i<64*64;++i)texels[i]=0xff000000u+(unsigned)i*7919u;
    texture.w=texture.h=64;texture.texels=texels;texture.wrap=1;
    const char *vs="attribute vec4 pos;varying vec4 c;varying vec4 uv;void main(){gl_Position=pos;c=pos;uv=pos;}";
    const char *fs="precision mediump float;varying vec4 c;varying vec4 uv;uniform sampler2D tex;void main(){gl_FragColor=c*texture2D(tex,uv.xy);}";
    program=glsl_program_create();char err[256];
    if(!program||!glsl_attach_source(program,0,vs,err,sizeof err)||!glsl_attach_source(program,1,fs,err,sizeof err)||!glsl_link(program,err,sizeof err)||!glsl_fs_simt_ok(program)) {
        printf("[geometry] FAIL program %s\n",err);return 1;
    }
    int failures=0,cases=0;
    /* Guard against silently pooling a batch-sensitive sampler. */
    extern int sgl_rvv_mag_downgrade_enabled;
    sg_frag_ctx fc;const sgl_tex *bound[GLSL_MAX_SAMPLERS]={&texture};
    sg_frag_ctx_init(&fc,program,bound);
    if(!sg_frag_batch_rows_safe(&fc))++failures;
    texture.min_filter=1;
    if(!sg_frag_batch_rows_safe(&fc))++failures;
    sgl_rvv_mag_downgrade_enabled=1;
    if(sg_frag_batch_rows_safe(&fc))++failures;
    sgl_rvv_mag_downgrade_enabled=0;
    texture.nmip=2;texture.mip_filter=1;
    if(sg_frag_batch_rows_safe(&fc))++failures;
    texture.nmip=texture.mip_filter=0;texture.max_aniso=2;
    if(sg_frag_batch_rows_safe(&fc))++failures;
    texture.max_aniso=0;
    texture.min_filter=0;
    sgl_tex face={0};face.min_filter=1;face.max_aniso=2;texture.is_cube=1;texture.cube_faces[5]=&face;
    if(sg_frag_batch_rows_safe(&fc))++failures;
    texture.is_cube=0;texture.cube_faces[5]=0;
    unsigned oldcalls=0,newcalls=0;
    for(int shape=0;shape<2;++shape)
    for(int width=2;width<=32;width*=2)for(int mode=0;mode<32;++mode)
    for(int reverse=0;reverse<2;++reverse)for(int real=0;real<3;++real) {
        texture.min_filter=real==2;
        sgl_drawstate st={0};st.color_mask=(mode&8)?8:15;
        st.depth_test=st.depth_write=1;st.depth_func=SGL_DEPTH_LESS;
        st.has_discard=!real&&(mode&1);st.stencil_test=(mode&2)!=0;
        st.stencil_frontface=reverse;st.stencil_front.func=st.stencil_back.func=SGL_DEPTH_LEQUAL;
        st.stencil_front.ref=st.stencil_back.ref=72;
        st.stencil_front.read_mask=st.stencil_back.read_mask=255;
        st.stencil_front.write_mask=st.stencil_back.write_mask=0x5a;
        st.stencil_front.sfail=st.stencil_back.sfail=SGL_STENCIL_INCR_WRAP;
        st.stencil_front.zfail=st.stencil_back.zfail=SGL_STENCIL_DECR_WRAP;
        st.stencil_front.zpass=st.stencil_back.zpass=SGL_STENCIL_INVERT;
        if(mode&4){st.blend=SGL_BLEND_GENERIC;st.blendf=(sgl_blend_state){GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,GL_ONE,GL_ONE_MINUS_SRC_ALPHA,GL_FUNC_ADD,GL_FUNC_ADD,0,{0}};}
        st.poly_off_on=1;st.poly_off_factor=.01f;st.poly_off_units=1;
        st.scissor_on=1;st.sx0=2;st.sx1=W-3;st.sy0=3;st.sy1=H-4;
        st.batch_rows_safe=1;st.skip_derivatives=1;
        sgl_dither_enabled=(mode&16)!=0;sgl_vary_setup_lazy=reverse;
        int span=shape?-width:width;
        reset(ref,0);sgl_fragment_rows=0;calls=lanes=0;draw(ref,st,0,reverse,span,real);oldcalls+=calls;
        for(int arm=1;arm<=3;++arm) {
            reset(fb,0);sgl_fragment_rows=(arm&2)!=0;calls=lanes=0;
            draw(fb,st,arm&1,reverse,span,real);
            if(arm==3)newcalls+=calls;
            int bad=memcmp(ref->color,fb->color,W*H*4)||memcmp(ref->depth,fb->depth,W*H*4)||memcmp(ref->stencil,fb->stencil,W*H);
            if(bad&&failures++<6)printf("[geometry] mismatch width=%d mode=%d reverse=%d real=%d arm=%d\n",span,mode,reverse,real,arm);
            ++cases;
        }
    }
    printf("[geometry] %s cases=%d failures=%d calls_before=%u calls_after=%u\n",failures?"FAIL":"PASS",cases,failures,oldcalls,newcalls);
    if(failures)return 1;
    sgl_vary_setup_lazy=0;sgl_dither_enabled=0;texture.min_filter=0;
    for(int width=2;width<=32;width*=2)for(int hidden=0;hidden<2;++hidden) {
        sgl_drawstate st={0};st.color_mask=15;st.depth_test=1;st.depth_func=SGL_DEPTH_LESS;
        st.batch_rows_safe=1;st.skip_derivatives=st.skip_fragcoord=1;
        reset(fb,hidden);sgl_fragment_rows=1;
        for(int round=0;round<5;++round)for(int turn=0;turn<2;++turn) {
            int arm=turn^(round&1);sgl_fragment_thin_rows=arm;calls=lanes=0;
            uint64_t begin=timer_ticks();
            for(int i=0;i<100;++i)draw(fb,st,0,0,-width,1);
            printf("[thin-perf] width=%d hidden=%d arm=%d round=%d ticks=%llu calls=%u lanes=%u\n",width,hidden,arm,round,(unsigned long long)(timer_ticks()-begin),calls,lanes);
        }
    }
    sgl_fragment_thin_rows=1;
    for(int width=2;width<=32;width*=2)for(int hidden=0;hidden<2;++hidden) {
        sgl_drawstate st={0};st.color_mask=15;st.depth_test=1;st.depth_func=SGL_DEPTH_LESS;
        st.batch_rows_safe=1;st.skip_derivatives=1;st.skip_fragcoord=1;
        reset(fb,hidden);
        for(int round=0;round<3;++round)for(int turn=0;turn<4;++turn) {
            int arm=(turn+round)%4;sgl_fragment_rows=(arm&2)!=0;
            calls=lanes=0;
            uint64_t begin=timer_ticks();
            for(int i=0;i<100;++i)draw(fb,st,arm&1,0,width,1);
            printf("[geometry-perf] width=%d hidden=%d arm=%d round=%d ticks=%llu calls=%u lanes=%u\n",width,hidden,arm,round,(unsigned long long)(timer_ticks()-begin),calls,lanes);
        }
    }
    return 0;
}
