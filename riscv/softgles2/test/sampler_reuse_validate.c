#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sg_core.h"
#include <riscv_vector.h>

int sgl_rvv_mag_downgrade_enabled,sgl_mip_enabled=1,sgl_mip_trilinear_enabled=1,sgl_bilinear_swar=1;
typedef void (*sample_fn)(const sgl_tex*,const float*,const float*,int,const sgl_uv_deriv*,float*);
#define DECL(N) extern void sampler_reference_m##N(const sgl_tex*,const float*,const float*,int,const sgl_uv_deriv*,float*); \
                extern void sampler_candidate_m##N(const sgl_tex*,const float*,const float*,int,const sgl_uv_deriv*,float*)
DECL(1);DECL(2);
static uint32_t texels[6000];
static struct sgl_mip_level levels[7];
static float u[64],v[64],reference[256],candidate[256];
static volatile float sink;

static sgl_tex texture(int w,int h)
{
    sgl_tex t={0};t.w=w;t.h=h;t.texels=texels;t.min_filter=1;t.mips=levels;
    int offset=0;
    for(int level=0;;++level) {
        levels[level]=(struct sgl_mip_level){w,h,texels+offset};
        for(int i=0;i<w*h;++i)texels[offset+i]=0x12345678u+(unsigned)(i+level*97)*2654435761u;
        offset+=w*h;++t.nmip;if(w==1&&h==1)break;
        if(w>1)w/=2;
        if(h>1)h/=2;
    }
    return t;
}
static void coords(int pattern,int w,int h)
{
    for(int l=0;l<64;++l) {
        if(pattern==0){u[l]=(l+.75f)/w;v[l]=2.25f/h;}
        else if(pattern==1){u[l]=(float)((l*13)%43-8)/17.f;v[l]=(float)((l*7)%37-5)/19.f;}
        else {u[l]=l%4==0?-.01f:l%4==1?1.01f:.5f/w;v[l]=l%3==0?0.f:l%3==1?1.f:.5f/h;}
    }
}
int kmain(void)
{
    const int dims[][2]={{64,64},{7,5},{1,16},{16,1},{1,1},{2,2}};
    const int widths[]={1,2,8,16,32,64};
    const sgl_uv_deriv derivatives[]={{.001f,0.f,0.f,.001f},{.11f,.02f,.01f,.07f},{.28f,.004f,.001f,.027f}};
    int failures=0,cases=0;
    for(int shape=0;shape<6;++shape)for(int pattern=0;pattern<3;++pattern)
    for(int wrap=0;wrap<2;++wrap)for(int mip=0;mip<3;++mip)for(int d=0;d<4;++d)
    for(int wi=0;wi<6;++wi)for(int group=1;group<=2;++group) {
        int n=widths[wi];size_t max=group==1?__riscv_vsetvlmax_e32m1():__riscv_vsetvlmax_e32m2();
        if((size_t)n>max)continue;
        sgl_tex t=texture(dims[shape][0],dims[shape][1]);t.wrap=wrap;
        t.mip_filter=mip==1?1:2;t.max_aniso=d==3?8.f:1.f;
        sgl_mip_enabled=mip!=0;sgl_mip_trilinear_enabled=wi&1;sgl_rvv_mag_downgrade_enabled=pattern==2;
        coords(pattern,t.w,t.h);
        for(int i=0;i<256;++i)reference[i]=candidate[i]=12345.f;
        const sgl_uv_deriv *deriv=d?&derivatives[d-1]:0;
        sample_fn old=group==1?sampler_reference_m1:sampler_reference_m2;
        sample_fn now=group==1?sampler_candidate_m1:sampler_candidate_m2;
        old(&t,u,v,n,deriv,reference);now(&t,u,v,n,deriv,candidate);
        int bad=memcmp(reference,candidate,sizeof reference)!=0;
        for(int c=0;c<4;++c)for(int l=n;l<64;++l)
            if(reference[c*64+l]!=12345.f||candidate[c*64+l]!=12345.f)bad=1;
        if(bad&&failures++<5)printf("[sampler-reuse] mismatch shape=%d pattern=%d wrap=%d mip=%d deriv=%d vl=%d m=%d\n",shape,pattern,wrap,mip,d,n,group);
        ++cases;
    }
    /* Exercise LOD boundaries and nearly equal major axes: the optimized
     * isotropic path chooses the squared maximum before taking one sqrt. */
    for(int level=0;level<6;++level)for(int edge=-1;edge<=1;++edge)
    for(int axis=0;axis<3;++axis)for(int group=1;group<=2;++group) {
        sgl_tex t=texture(64,64);t.wrap=1;t.mip_filter=2;t.max_aniso=1.f;
        sgl_mip_enabled=sgl_mip_trilinear_enabled=1;sgl_rvv_mag_downgrade_enabled=0;
        union { float f; uint32_t u; } rho={.f=(float)(1<<level)/64.f};
        rho.u+=edge;
        float a=rho.f,b=axis==0?a:axis==1?a*.99999988f:a*1.00000012f;
        sgl_uv_deriv d={a,0.f,0.f,b};
        coords(1,t.w,t.h);
        for(int i=0;i<256;++i)reference[i]=candidate[i]=12345.f;
        sample_fn old=group==1?sampler_reference_m1:sampler_reference_m2;
        sample_fn now=group==1?sampler_candidate_m1:sampler_candidate_m2;
        old(&t,u,v,8,&d,reference);now(&t,u,v,8,&d,candidate);
        if(memcmp(reference,candidate,sizeof reference)&&failures++<5)
            printf("[sampler-reuse] LOD mismatch level=%d edge=%d axis=%d m=%d\n",level,edge,axis,group);
        ++cases;
    }
    printf("[sampler-reuse] %s cases=%d failures=%d\n",failures?"FAIL":"PASS",cases,failures);
    if(failures)return 1;
    sgl_mip_enabled=sgl_mip_trilinear_enabled=1;sgl_rvv_mag_downgrade_enabled=0;
#ifdef SGL_SAMPLER_AXIS_BENCH
    const int perf_shapes=3;
#else
    const int perf_shapes=1;
#endif
    for(int shape=0;shape<perf_shapes;++shape)
    for(int wi=1;wi<6;++wi)for(int pattern=0;pattern<2;++pattern)for(int mode=0;mode<3;++mode) {
        int n=widths[wi];if((size_t)n>__riscv_vsetvlmax_e32m2())continue;
        sgl_tex t=texture(shape==2?1:64,shape==1?1:64);t.wrap=1;t.mip_filter=mode?2:0;t.max_aniso=mode==2?8.f:1.f;
        coords(pattern,t.w,t.h);
        const sgl_uv_deriv *d=&derivatives[mode];
        for(int i=0;i<100;++i){sampler_candidate_m2(&t,u,v,n,d,candidate);sampler_reference_m2(&t,u,v,n,d,reference);}
        for(int round=0;round<5;++round)for(int turn=0;turn<2;++turn) {
            int arm=turn^(round&1);sample_fn fn=arm?sampler_candidate_m2:sampler_reference_m2;
            uint64_t begin=timer_ticks();
            int iterations=n==2&&mode==2?10000:1000;
            for(int i=0;i<iterations;++i)fn(&t,u,v,n,d,candidate);
            uint64_t ticks=timer_ticks()-begin;sink=candidate[0];
            printf("[sampler-reuse-perf] shape=%d vl=%d pattern=%d mode=%d round=%d arm=%d ticks=%llu\n",shape,n,pattern,mode,round,arm,(unsigned long long)ticks);
        }
    }
    return 0;
}
