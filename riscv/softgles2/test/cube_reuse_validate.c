#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sg_math.h"
#include "cube_reference.h"

static __attribute__((noinline)) void reference(const sgl_tex *t,const float *xyz,int vl,float *out)
{
    vfloat32m2_t r,g,b,a;
    cube_reference_m2(t,__riscv_vle32_v_f32m2(xyz,vl),
        __riscv_vle32_v_f32m2(xyz+SGL_SIMT_LANES,vl),
        __riscv_vle32_v_f32m2(xyz+2*SGL_SIMT_LANES,vl),vl,1.f/255.f,&r,&g,&b,&a);
    __riscv_vse32_v_f32m2(out,r,vl); __riscv_vse32_v_f32m2(out+SGL_SIMT_LANES,g,vl);
    __riscv_vse32_v_f32m2(out+2*SGL_SIMT_LANES,b,vl); __riscv_vse32_v_f32m2(out+3*SGL_SIMT_LANES,a,vl);
}
static uint32_t pixels[6][16*16], mip1[6][8*8], mip2[6][4*4];
static sgl_tex faces[6],cube;
static struct sgl_mip_level levels[6][3];
static float xyz[3*SGL_SIMT_LANES],a[4*SGL_SIMT_LANES],b[4*SGL_SIMT_LANES];
static void inputs(int mode) {
    for(int l=0;l<SGL_SIMT_LANES;++l) {
        float d[3]={.13f+l*.013f,-.21f+l*.001f,.31f};
        int face=mode==0?l%6:mode==1?0:mode%6;
        d[face/2]=(face&1)?-2.f:2.f;
        if(mode==2) d[0]=d[1]=d[2]=l&1?-1.f:1.f;
        if(mode==3) d[0]=d[1]=d[2]=0.f;
        for(int c=0;c<3;++c)xyz[c*SGL_SIMT_LANES+l]=d[c];
    }
}
int kmain(void) {
    for(int f=0;f<6;++f) {
        for(int i=0;i<256;++i)pixels[f][i]=0xff000000u+f*123457u+i*7919u;
        for(int i=0;i<64;++i)mip1[f][i]=0xabc12345u+f*123u+i*137u;
        for(int i=0;i<16;++i)mip2[f][i]=0x12345678u+f*137u+i*7919u;
        levels[f][0]=(struct sgl_mip_level){16,16,pixels[f]};
        levels[f][1]=(struct sgl_mip_level){8,8,mip1[f]};
        levels[f][2]=(struct sgl_mip_level){4,4,mip2[f]};
        faces[f].w=faces[f].h=16; faces[f].texels=pixels[f];
        faces[f].mips=levels[f]; faces[f].nmip=3; cube.cube_faces[f]=&faces[f];
    }
    cube.is_cube=1; cube.w=cube.h=16; cube.texels=pixels[0];
    int widths[]={1,2,3,8,17,31,32,63,64},failures=0,cases=0;
    for(int filter=0;filter<2;++filter)for(int mip=0;mip<3;++mip)
    for(int wrap=0;wrap<2;++wrap)for(int mode=0;mode<6;++mode)
    for(int missing=0;missing<3;++missing)for(unsigned w=0;w<sizeof widths/sizeof widths[0];++w) {
        int n=widths[w];if(n>SGL_SIMT_LANES)continue;
        for(int f=0;f<6;++f) {faces[f].min_filter=filter;faces[f].mip_filter=mip;
            faces[f].wrap=wrap;faces[f].max_aniso=4.f;}
        cube.cube_faces[2]=missing==1?0:&faces[2];
        const sgl_tex *t=missing==2?0:&cube;
        inputs(mode);
        for(int i=0;i<4*SGL_SIMT_LANES;++i)a[i]=b[i]=12345.f;
        reference(t,xyz,n,a);sgl_sample_cube_rows(t,xyz,n,1.f/255.f,b);
        if(memcmp(a,b,sizeof a)) {
            if(++failures<5)printf("[cube-reuse] mismatch filter=%d mip=%d wrap=%d mode=%d missing=%d vl=%d\n",filter,mip,wrap,mode,missing,n);
        }
        ++cases;
    }
    printf("[cube-reuse] %s cases=%d failures=%d\n",failures?"FAIL":"PASS",cases,failures);
    if(failures)return 1;
    cube.cube_faces[2]=&faces[2];
    for(int f=0;f<6;++f){faces[f].mip_filter=0;faces[f].min_filter=0;faces[f].wrap=0;}
    for(int mixed=0;mixed<2;++mixed)for(int w=0;w<3;++w) {
        int n=w==0?1:w==1?8:SGL_SIMT_LANES;inputs(mixed?0:1);
        for(int warm=0;warm<50;++warm){reference(&cube,xyz,n,a);sgl_sample_cube_rows(&cube,xyz,n,1.f/255.f,b);}
        for(int round=0;round<4;++round) {
            uint64_t ticks[2];
            for(int turn=0;turn<2;++turn){int arm=turn^(round&1);uint64_t start=timer_ticks();
                for(int i=0;i<1000;++i){if(arm)sgl_sample_cube_rows(&cube,xyz,n,1.f/255.f,b);else reference(&cube,xyz,n,a);}
                ticks[arm]=timer_ticks()-start;
            }
            printf("[cube-perf] vl=%d mixed=%d round=%d old=%lu shared=%lu\n",n,mixed,round,(unsigned long)ticks[0],(unsigned long)ticks[1]);
        }
    }
    return 0;
}
