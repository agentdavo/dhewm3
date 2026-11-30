/* Same-process eager/full versus lazy/live setup. Hash the shader inputs as
 * well as comparing all framebuffer attachments: rounded colour alone could
 * conceal a changed interpolant or derivative. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sgl.h"
#include "sg_core.h"

#define W 79
#define H 9
extern int sgl_vary_setup_lazy, sgl_vary_liveness_enabled, sgl_deriv_planes_fast;
static float av[32], bv[32], cv[32];
static unsigned calls, digest, inputs, derivatives;
static int capture, prepared;

static void hash_float(float value) {
    union { float f; unsigned u; } bits = { value };
    digest = (digest ^ bits.u) * 16777619u;
}
static int shader(void *ctx, const float *v, int n, float *out) {
    ++calls;
    if (capture) {
        digest = (digest ^ (unsigned)n) * 16777619u;
        unsigned m = inputs;
        while (m) {
            int k = __builtin_ctz(m); m &= m-1u;
            for (int l=0;l<n;++l) hash_float(v[k*SGL_SIMT_LANES+l]);
        }
        digest = (digest ^ (unsigned)sgl_simt_deriv_valid) * 16777619u;
        if (sgl_simt_deriv_valid) {
            m = derivatives;
            while (m) {
                int k = __builtin_ctz(m); m &= m-1u;
                hash_float(sgl_simt_vary_ddx[k]); hash_float(sgl_simt_vary_ddy[k]);
            }
        }
    }
    for (int l=0;l<n;++l) {
        for (int c=0;c<4;++c) out[c*SGL_SIMT_LANES+l]=v[c*SGL_SIMT_LANES+l];
        if (ctx) out[4*SGL_SIMT_LANES+l]=v[l]>.4f?1.f:0.f;
    }
    return 1;
}
static void reset(sgl_framebuffer *fb, int hidden) {
    for (int i=0;i<W*H;++i) {
        fb->color[i]=0x98765432u+i*7919u;
        fb->depth[i]=hidden?.1f:(i%3?.9f:.1f);
        fb->stencil[i]=(uint8_t)i;
    }
}
static void draw(sgl_framebuffer *fb, const sgl_drawstate *st, int nv, int reverse) {
    sgl_pvert a={-1,-1,.5f,1,av}, b={160,-1,.6f,.75f,bv}, c={-1,24,.4f,.5f,cv};
    if (prepared) {
        sgl_tri_setup setup;
        if (sgl_tri_setup_init(&setup,&a,reverse?&c:&b,reverse?&b:&c,nv,st))
            sgl_raster_tri_prepared(fb,&setup,nv,st,0,shader,st->has_discard?(void*)1:0);
    } else sgl_raster_tri_prog(fb,&a,reverse?&c:&b,reverse?&b:&c,nv,st,0,shader,
                              st->has_discard?(void*)1:0);
}
static sgl_drawstate state(int span) {
    sgl_drawstate st={0};
    st.color_mask=15; st.depth_test=st.depth_write=1; st.depth_func=SGL_DEPTH_LESS;
    st.clip_x0=1; st.clip_x1=1+span; st.clip_y0=1; st.clip_y1=H;
    st.skip_fragcoord=1;
    st.stencil_frontface=1; st.stencil_front.func=SGL_DEPTH_ALWAYS;
    st.stencil_front.read_mask=st.stencil_front.write_mask=255;
    st.stencil_front.zpass=SGL_STENCIL_INCR_WRAP;
    st.stencil_front.zfail=SGL_STENCIL_DECR_WRAP; st.stencil_front.sfail=SGL_STENCIL_KEEP;
    return st;
}
int kmain(void) {
    sgl_framebuffer *fb=sgl_fb_create(W,H), *ref=sgl_fb_create(W,H);
    if (!fb||!ref) { puts("[vary-setup] FAIL allocation"); return 1; }
    for (int k=0;k<32;++k) { av[k]=.2f+k*.01f; bv[k]=.8f-k*.01f; cv[k]=.6f; }
    int widths[]={1,2,4,8,17,67}, counts[]={4,8,12,32}, failures=0, cases=0;
    capture=1;
    for (int nv_idx=0;nv_idx<4;++nv_idx) for (int w=0;w<6;++w)
    for (int mode=0;mode<8;++mode) for (int deriv=0;deriv<3;++deriv)
    for (int live=0;live<4;++live) {
        int nv=counts[nv_idx]; unsigned all=nv==32?~0u:(1u<<nv)-1u;
        sgl_drawstate st=state(widths[w]);
        st.color_mask=mode&1?0:15; st.has_discard=mode&2; st.stencil_test=mode&4;
        st.vary_live_mask=live?15u:0u;
        /* Include the top bit, and a derivative-only input outside shader liveness. */
        if (nv==32 && live) st.vary_live_mask|=1u<<31;
        st.derivative_mask=live>=2?1u<<(nv-1):0u;
        st.skip_derivatives=deriv==0; sgl_deriv_planes_fast=deriv==2;
        sgl_vary_liveness_enabled=live!=3;
        inputs=sgl_vary_liveness_enabled&&st.vary_live_mask?st.vary_live_mask:all;
        derivatives=st.derivative_mask?st.derivative_mask:inputs;
        int hidden=w==0 && (mode&4);
        reset(ref,hidden); calls=0; digest=2166136261u;
        prepared=0; sgl_vary_setup_lazy=0; draw(ref,&st,nv,w&1);
        unsigned want_calls=calls, want_digest=digest;
        for (int arm=0;arm<2;++arm) {
        prepared=arm;
        reset(fb,hidden); calls=0; digest=2166136261u;
        sgl_vary_setup_lazy=1; draw(fb,&st,nv,w&1);
        if (calls!=want_calls || digest!=want_digest ||
            memcmp(ref->color,fb->color,W*H*4) || memcmp(ref->depth,fb->depth,W*H*4) ||
            memcmp(ref->stencil,fb->stencil,W*H)) ++failures;
        ++cases;
        }
    }
    capture=prepared=0; sgl_vary_liveness_enabled=1; sgl_deriv_planes_fast=1;
    for (int span=2;span<=8;span*=2) for (int hidden=0;hidden<2;++hidden)
    for (int sparse=0;sparse<2;++sparse) {
        sgl_drawstate st=state(span); st.depth_write=0;
        st.vary_live_mask=sparse?0x3ffffu:0u; st.derivative_mask=0xffu;
        reset(fb,hidden);
        for (int arm=0;arm<2;++arm) {
            sgl_vary_setup_lazy=arm;
            for (int i=0;i<100;++i) draw(fb,&st,32,0);
        }
        for (int round=0;round<4;++round) {
            uint64_t ticks[2];
            for (int turn=0;turn<2;++turn) {
                int arm=turn^(round&1); sgl_vary_setup_lazy=arm;
                uint64_t start=timer_ticks();
                for (int i=0;i<5000;++i) draw(fb,&st,32,0);
                ticks[arm]=timer_ticks()-start;
            }
            printf("[vary-setup-perf] span=%d hidden=%d sparse=%d round=%d eager_ticks=%lu lazy_ticks=%lu\n",
                   span,hidden,sparse,round,(unsigned long)ticks[0],(unsigned long)ticks[1]);
        }
    }
    sgl_vary_setup_lazy=1;
    printf("[vary-setup] %s cases=%d failures=%d\n",failures?"FAIL":"PASS",cases,failures);
    return failures!=0;
}
