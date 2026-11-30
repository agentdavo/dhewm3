/* Constant-depth planes must stay constant across triangles and tile origins.
 * Otherwise coplanar shadow caps fail depth inconsistently and corrupt stencil. */
#include "dos/runtime/libc/libc.h"
#include "sgl.h"
#include "sg_core.h"
static int batch(void *ctx,const float *v,int vl,float *out) {
    (void)ctx;(void)v;(void)vl;(void)out;return 1;
}
int kmain(void) {
    sgl_framebuffer *fb=sgl_fb_create(257,8);
    if(!fb){puts("[depthplane] FAIL allocation");return 1;}
    int failures=0,checks=0;
    float depths[]={.1f,.5f,.75f,.99f,1.f};
    for(int prog=0;prog<2;++prog)for(int d=0;d<5;++d)for(int tile=0;tile<2;++tile) {
        float z=depths[d];
        sgl_drawstate st={0};st.depth_test=st.depth_write=1;st.depth_func=SGL_DEPTH_ALWAYS;
        if(tile){st.clip_x0=17;st.clip_x1=243;st.clip_y0=1;st.clip_y1=7;}
        for(int i=0;i<257*8;++i)fb->depth[i]=-1.f;
        if(prog) {
            sgl_pvert a={-30.25f,-20.25f,z,1,0},b={600.75f,-20.25f,z,1,0},c={-30.25f,200.75f,z,1,0};
            sgl_raster_tri_prog(fb,&a,&b,&c,0,&st,0,batch,0);
        } else {
            sgl_scrvert a={0},b={0},c={0};
            a.x=c.x=-30.25f;a.y=b.y=-20.25f;b.x=600.75f;c.y=200.75f;
            a.z=b.z=c.z=z;a.invw=b.invw=c.invw=1;
            sgl_raster_tri(fb,a,b,c,&st);
        }
        for(int y=0;y<8;++y)for(int x=0;x<257;++x) {
            float want=tile&&(x<17||x>=243||y<1||y>=7)?-1.f:z;
            if(fb->depth[y*257+x]!=want)++failures;
            ++checks;
        }
    }
    printf("[depthplane] %s checks=%d failures=%d\n",failures?"FAIL":"PASS",checks,failures);
    return failures!=0;
}
