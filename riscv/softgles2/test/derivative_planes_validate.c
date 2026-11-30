/* Cached gradient planes must preserve mip/anisotropy inputs, including masks
 * and a zero perspective denominator. Standalone host or dOS payload. */
#if defined(SGL_BAREMETAL)
#include "dos/runtime/libc/libc.h"
#define ENTRY int kmain(void)
#else
#include <stdio.h>
#include <string.h>
#define ENTRY int main(void)
#endif
#include "sg_core.h"

static unsigned rng=0x6d697073u;
static float sample(void) {
    rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
    return ((int)(rng&65535)-32768)/4096.f;
}
ENTRY {
    int failures=0, checked=0;
    float max_error=0.f;
    for(int t=0;t<1000;++t) {
        float Ax[3],Ay[3],iw[3],e[3],pa[32],pb[32],pc[32],dx[32],dy[32];
        float invArea=.0001f+(sample()+8.f)*.01f;
        for(int j=0;j<3;++j) {
            Ax[j]=sample(); Ay[j]=sample(); iw[j]=(sample()+8.f)*.1f;
        }
        for(int k=0;k<32;++k) {pa[k]=sample();pb[k]=sample();pc[k]=sample();}
        unsigned mask=t&1?0x55555555u:~0u;
        sgl_deriv_planes planes;
        sgl_deriv_planes_init(&planes,Ax,Ay,invArea,iw,pa,pb,pc,mask);
        for(int point=0;point<8;++point) {
            for(int j=0;j<3;++j)e[j]=point?sample()+8.f:0.f;
            for(int k=0;k<32;++k)dx[k]=dy[k]=123.f;
            sgl_deriv_planes_eval(&planes,e,invArea,iw,pa,pb,pc,mask,dx,dy);
            for(int k=0;k<32;++k) {
                float rx=123.f,ry=123.f,p[3]={pa[k],pb[k],pc[k]};
                if(mask&(1u<<k))sgl_vary_screen_deriv(e,Ax,Ay,invArea,iw,p,&rx,&ry);
                /* FMA contraction can round the factored expressions differently.
                 * Compare at float precision; inactive components stay exact. */
                float ex=dx[k]-rx,ey=dy[k]-ry;
                if (ex < 0) ex = -ex;
                if (ey < 0) ey = -ey;
                float ax = rx < 0 ? -rx : rx, ay = ry < 0 ? -ry : ry;
                ex /= ax > 1.f ? ax : 1.f;
                ey /= ay > 1.f ? ay : 1.f;
                if (ex > max_error) max_error = ex;
                if (ey > max_error) max_error = ey;
                if(!(ex<=0.00001f&&ey<=0.00001f))++failures;
                ++checked;
            }
        }
    }
    printf("[derivative-planes] %s checked=%d failures=%d\n",failures?"FAIL":"PASS",checked,failures);
    printf("[derivative-planes] max_error_ppb=%u\n",(unsigned)(max_error*1e9f));
    return failures!=0;
}
