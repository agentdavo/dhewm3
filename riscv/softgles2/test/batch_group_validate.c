#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"
#include "glsl.h"

#define W 67
#define H 35
extern int sgl_fragment_rows,sgl_fragment_cross_triangles,sgl_fragment_fill_rows;
extern int sgl_fragment_all_rows;
extern int sgl_fragment_stage_rows;
extern int sgl_hiz_enabled,sgl_dither_enabled;
static unsigned calls,lanes,full_batches,batch_sequence;
static glsl_program *program;
static sgl_tex texture;
static uint32_t texels[64*64];
static int shader(void *ctx,const float *v,int n,float *out)
{
    ++calls;lanes+=(unsigned)n;full_batches+=n==SGL_SIMT_LANES;
    batch_sequence=(batch_sequence^(unsigned)n)*16777619u;
    if(ctx==(void *)2) {
        const sgl_tex *textures[GLSL_MAX_SAMPLERS]={&texture};
        return glsl_run_fragment_simt(program,v,8,n,textures,out);
    }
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
static void reset(sgl_framebuffer *fb)
{
    for(int i=0;i<W*H;++i){fb->color[i]=0x12345678u+i*31;fb->depth[i]=i%7?.9f:.1f;fb->stencil[i]=(unsigned char)i;}
}
static void scene(sgl_framebuffer *fb,int mode,int arm,int real)
{
    sgl_fragment_rows=arm>=0&&arm<8;
    sgl_fragment_stage_rows=arm==8;
    sgl_fragment_fill_rows=arm>=0&&(arm&1);
    sgl_fragment_cross_triangles=arm>=0&&(arm&2);
    sgl_fragment_all_rows=arm>=0&&(arm&4);
    sgl_drawstate st={0};st.color_mask=(mode&8)?8:15;
    st.depth_test=1;st.depth_write=(mode&32)==0;
    st.depth_func=(mode&64)?SGL_DEPTH_LEQUAL:SGL_DEPTH_LESS;
    st.has_discard=!real&&(mode&1);st.stencil_test=(mode&2)!=0;
    st.stencil_front.func=st.stencil_back.func=SGL_DEPTH_LEQUAL;
    st.stencil_front.ref=st.stencil_back.ref=72;
    st.stencil_front.read_mask=st.stencil_back.read_mask=255;
    st.stencil_front.write_mask=st.stencil_back.write_mask=0x5a;
    st.stencil_front.sfail=SGL_STENCIL_INCR_WRAP;st.stencil_back.sfail=SGL_STENCIL_DECR_WRAP;
    st.stencil_front.zfail=SGL_STENCIL_DECR_WRAP;st.stencil_back.zfail=SGL_STENCIL_INCR_WRAP;
    st.stencil_front.zpass=SGL_STENCIL_INVERT;st.stencil_back.zpass=SGL_STENCIL_REPLACE;
    if(mode&4){st.blend=SGL_BLEND_GENERIC;st.blendf=(sgl_blend_state){GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,GL_ONE,GL_ONE_MINUS_SRC_ALPHA,GL_FUNC_ADD,GL_FUNC_ADD,0,{0}};}
    st.poly_off_on=1;st.poly_off_factor=.01f;st.poly_off_units=1;
    st.scissor_on=1;st.sx0=1;st.sx1=W-2;st.sy0=1;st.sy1=H-2;
    st.batch_rows_safe=1;st.skip_derivatives=1;
    sgl_dither_enabled=(mode&16)!=0;
    for(int y=0;y<H;y+=16)for(int x=0;x<W;x+=64) {
        st.clip_x0=x;st.clip_x1=x+64;st.clip_y0=y;st.clip_y1=y+16;
        for(int command=0;command<3;++command) {
            void *ctx=real?(void *)2:st.has_discard?(void *)1:0;
            if(arm>=0&&(arm&2))sgl_raster_rows_begin(fb,8,&st,shader,ctx,x,y,W-x<64?W-x:64,H-y<16?H-y:16);
            for(int i=0;i<48;++i) {
                float va[8],vb[8],vc[8];
                for(int k=0;k<8;++k){va[k]=.17f+k*.013f+(i%5)*.11f;vb[k]=.87f-k*.011f;vc[k]=.57f+k*.007f;}
                float px=(float)((i%12)*5),py=(float)((i/12)*8);
                /* Adjacent slivers, repeated overlapping primitives, and wide
                 * unpooled triangles exercise every flush boundary. */
                if(command==1){px=(float)((i%4)*12);py=(float)((i/12)*8);}
                int wide=command==2&&i%7==0;
                sgl_pvert a={px+.3f,py-.2f,.3f+(i%3)*.1f,1,va};
                sgl_pvert b={px+(wide?35.f:3.4f),py+1.1f,.5f,.7f,vb};
                sgl_pvert c={px+.9f,py+6.7f,.4f,.4f,vc};
                st.stencil_frontface=(i&1)!=0;
                sgl_raster_tri_prog(fb,&a,(i&1)?&c:&b,(i&1)?&b:&c,8,&st,0,shader,ctx);
            }
            sgl_raster_rows_end();
            /* Explicit command boundary and local clear, including depth and
             * stencil, must observe every deferred output from the draw. */
            if(command==1)for(int yy=y;yy<y+2&&yy<H;++yy)for(int xx=x;xx<x+3&&xx<W;++xx){int p=yy*W+xx;fb->color[p]=0x87654321;fb->depth[p]=.6f;fb->stencil[p]=31;}
        }
    }
}
int kmain(void)
{
    sgl_hiz_enabled=0;
    sgl_framebuffer *ref=sgl_fb_create(W,H),*fb=sgl_fb_create(W,H);
    if(!ref||!fb){puts("[batch-group] FAIL allocation");return 1;}
    int cases=0,failures=0;
    for(int mode=0;mode<128;++mode) {
        calls=lanes=0;batch_sequence=2166136261u;
        reset(ref);scene(ref,mode,-1,0);
        unsigned ref_calls=calls,ref_lanes=lanes,ref_sequence=batch_sequence;
        for(int arm=0;arm<9;++arm) {
            calls=lanes=0;batch_sequence=2166136261u;
            reset(fb);scene(fb,mode,arm,0);++cases;
            int bad=memcmp(ref->color,fb->color,W*H*4)||memcmp(ref->depth,fb->depth,W*H*4)||memcmp(ref->stencil,fb->stencil,W*H);
            if(arm==8)bad|=calls!=ref_calls||lanes!=ref_lanes||batch_sequence!=ref_sequence;
            if(bad&&failures++<8)printf("[batch-group] mismatch mode=%d arm=%d\n",mode,arm);
        }
    }
    printf("[batch-group] %s cases=%d failures=%d\n",failures?"FAIL":"PASS",cases,failures);
    if(failures)return 1;
    const char *vs="attribute vec4 pos;varying vec4 c;varying vec4 uv;void main(){gl_Position=pos;c=pos;uv=pos;}";
    const char *fs="precision mediump float;varying vec4 c;varying vec4 uv;uniform sampler2D tex;void main(){gl_FragColor=c*texture2D(tex,uv.xy);}";
    program=glsl_program_create();char err[256];
    if(!program||!glsl_attach_source(program,0,vs,err,sizeof err)||!glsl_attach_source(program,1,fs,err,sizeof err)||!glsl_link(program,err,sizeof err)) {printf("[batch-group] FAIL shader %s\n",err);return 1;}
    for(int i=0;i<64*64;++i)texels[i]=0xff000000u+(unsigned)i*7919u;
    texture.w=texture.h=64;texture.texels=texels;texture.wrap=1;
    for(int round=0;round<5;++round)for(int turn=0;turn<4;++turn) {
        int arm=(turn+round)%4;reset(fb);calls=lanes=full_batches=0;
        uint64_t begin=timer_ticks();
        for(int i=0;i<10;++i){reset(fb);scene(fb,0,arm,1);}
        printf("[batch-group-perf] round=%d arm=%d ticks=%llu calls=%u lanes=%u full=%u\n",round,arm,(unsigned long long)(timer_ticks()-begin),calls,lanes,full_batches);
    }
    return 0;
}
