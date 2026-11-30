/* Independent GL clear oracle: checks preserved channels and pixels, not just
 * equivalence between two paths sharing the same implementation. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sgl.h"
#include "sgl_gl.h"

extern int sgl_framebin_enabled;
extern volatile unsigned long sgl_dbg_mt_engaged;
#define W (SGL_SIMT_LANES*3+5)
#define H (SGL_SIMT_LANES*2+21)

int kmain(void)
{
    sgl_framebuffer *fb=sgl_fb_create(W,H);
    if(!fb){puts("[clear] FAIL allocation");return 1;}
    sglMakeCurrent(fb);
    int bad=0,cases=0;
    const int rects[][4]={{0,0,W,H},{3,7,W-11,H-19},{-9,-5,23,17},
                            {W+1,0,20,H},{0,0,0,H}};
    const unsigned smasks[]={0,15,165,255};
    for(int deferred=0;deferred<2;++deferred) {
        sgl_framebin_enabled=deferred;
        unsigned long engaged=sgl_dbg_mt_engaged;
        for(int cm=0;cm<16;++cm)for(int dm=0;dm<2;++dm)
        for(int sm=0;sm<4;++sm)for(int r=0;r<5;++r) {
            /* Seed directly after the preceding glFinish, outside the API
             * under test, so a broken full clear cannot hide an error. */
            for(int i=0;i<W*H;++i) {
                fb->color[i]=0x12345678u;fb->depth[i]=.25f;fb->stencil[i]=0x96;
            }
            glEnable(GL_SCISSOR_TEST);
            glScissor(rects[r][0],rects[r][1],rects[r][2],rects[r][3]);
            glColorMask(cm&1,cm&2,cm&4,cm&8);glDepthMask(dm);
            glStencilMaskSeparate(GL_FRONT,smasks[sm]);
            glStencilMaskSeparate(GL_BACK,255-smasks[sm]);
            glClearColor(1,0,1,0);glClearDepthf(.75f);glClearStencil(0x69);
            /* Repetition forces tiled admission for full rectangles. */
            for(int k=0;k<16;++k)
                glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
            /* Mutate all state before draining: recorded clears own snapshots. */
            glScissor(0,0,1,1);glColorMask(0,0,0,0);glDepthMask(0);glStencilMask(0);
            glClearColor(0,1,0,1);glClearDepthf(0);glClearStencil(0);
            glFinish();
            unsigned mask=0;
            for(int c=0;c<4;++c)if(cm&(1<<c))mask|=255u<<(8*c);
            int failures=0;
            for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
                int gy=H-1-y,inside=x>=rects[r][0]&&x<rects[r][0]+rects[r][2]&&
                    gy>=rects[r][1]&&gy<rects[r][1]+rects[r][3];
                unsigned color=inside?(0x12345678u&~mask)|(0x00ff00ffu&mask):0x12345678u;
                float depth=inside&&dm?.75f:.25f;
                unsigned stencil=inside?(0x96&~smasks[sm])|(0x69&smasks[sm]):0x96;
                int i=y*W+x;
                if(fb->color[i]!=color||fb->depth[i]!=depth||fb->stencil[i]!=stencil)++failures;
            }
            if(failures&&bad==0)printf("[clear] FAIL deferred=%d cm=%d dm=%d sm=%d rect=%d pixels=%d\n",deferred,cm,dm,sm,r,failures);
            bad+=failures;++cases;
        }
        if(deferred&&engaged==sgl_dbg_mt_engaged){puts("[clear] FAIL tiled path not reached");++bad;}
    }
    printf("[clear] %s cases=%d differences=%d\n",bad?"FAIL":"PASS",cases,bad);
    sgl_fb_destroy(fb);sbi_shutdown();return bad?1:0;
}
