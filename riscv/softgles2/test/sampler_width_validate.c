/* Compare the shared m1/m2 sampler with identical batches and LOD inputs. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#define SGL_SAMPLE_M1
#include "sg_sample_rvv.inc"

int sgl_rvv_mag_downgrade_enabled;
int sgl_mip_enabled = 1;
int sgl_mip_trilinear_enabled = 1;
int sgl_bilinear_swar = 1;
int sgl_rvv_coherent_gather_enabled = 1;

#define SAMPLE(N) \
static __attribute__((noinline)) void sample_m##N(const sgl_tex *t, const float *u, const float *v, \
                                                 int vl, const sgl_uv_deriv *d, float *out) \
{ \
    vfloat32m##N##_t r, g, b, a; \
    sgl_rvv_sample2d_m##N(t, __riscv_vle32_v_f32m##N(u, vl), __riscv_vle32_v_f32m##N(v, vl), \
                         vl, 1.f/255.f, t->min_filter, t->wrap, d, &r, &g, &b, &a); \
    __riscv_vse32_v_f32m##N(out, r, vl); \
    __riscv_vse32_v_f32m##N(out + 64, g, vl); \
    __riscv_vse32_v_f32m##N(out + 128, b, vl); \
    __riscv_vse32_v_f32m##N(out + 192, a, vl); \
}
SAMPLE(1)
SAMPLE(2)
#undef SAMPLE

int kmain(void)
{
    static uint32_t pixels[32*32], mip1[16*16], mip2[8*8];
    struct sgl_mip_level levels[] = {{32,32,pixels}, {16,16,mip1}, {8,8,mip2}};
    sgl_tex tex = {0};
    tex.w=32; tex.h=32; tex.texels=pixels; tex.nmip=3; tex.mips=levels;
    float u[64], v[64], a[256], b[256];
    const int widths[] = {1, 3, 16, 31, 32};
    const sgl_uv_deriv derivs[] = {{.125f,0.f,0.f,.125f}, {.4f,.02f,.001f,.02f}};
    int cases=0, failures=0;
    for (int i=0;i<64;++i) { u[i]=(float)(i-8)/11.f; v[i]=(float)((i*7)%43-5)/17.f; }
    for (int depth=0;depth<2;++depth) {
        tex.is_depth=depth;
        for (int i=0;i<32*32;++i) {
            union {float f; uint32_t u;} d; d.f=(float)i/1024.f;
            pixels[i]=depth ? d.u : 0x12345678u+(unsigned)i*2654435761u;
        }
        for (int i=0;i<16*16;++i) mip1[i]=0x7f356789u+(unsigned)i*1234567u;
        for (int i=0;i<8*8;++i) mip2[i]=0x93abcdefu+(unsigned)i*7654321u;
        for (int filter=0;filter<2;++filter) for (int wrap=0;wrap<2;++wrap)
        for (int mip=0;mip<3;++mip) for (int deriv=0;deriv<3;++deriv)
        for (int mag=0;mag<2;++mag) for (unsigned w=0;w<sizeof(widths)/sizeof(widths[0]);++w) {
            int vl=widths[w];
            if ((size_t)vl > __riscv_vsetvlmax_e32m1()) continue;
            tex.min_filter=filter; tex.wrap=wrap; tex.mip_filter=mip;
            tex.max_aniso=deriv==2 ? 8.f : 1.f;
            sgl_rvv_mag_downgrade_enabled=mag;
            const sgl_uv_deriv *d=deriv ? &derivs[deriv-1] : 0;
            for (int i=0;i<256;++i) a[i]=b[i]=12345.f;
            sample_m1(&tex,u,v,vl,d,a); sample_m2(&tex,u,v,vl,d,b);
            int bad=memcmp(a,b,sizeof(a))!=0;
            for (int c=0;c<4;++c) for (int l=vl;l<64;++l)
                if (a[c*64+l]!=12345.f || b[c*64+l]!=12345.f) bad=1;
            ++cases;
            if (bad && ++failures<=5)
                printf("[sampler-width] mismatch depth=%d filter=%d wrap=%d mip=%d deriv=%d mag=%d vl=%d\n",depth,filter,wrap,mip,deriv,mag,vl);
        }
    }
    /* A normalized GLES repeat coordinate at the seam filters across the last
     * and first texels. Only S repeats in the first case. The second case
     * mirrors S and clamps T. */
    uint32_t rgba[] = {0xff0000ffu, 0xff00ff00u, 0xffff0000u, 0xffffffffu};
    const sgl_uv_deriv mag = {0.f, 0.f, 0.f, 0.f};
    const sgl_uv_deriv min = {1.f, 0.f, 0.f, 1.f};
    tex = (sgl_tex){.w = 2, .h = 2, .texels = rgba,
                    .mag_filter = 2, .wrap = SGL_WRAP_EXPLICIT | 1};
    sgl_rvv_mag_downgrade_enabled = 0;
    u[0] = 0.f;
    v[0] = -0.25f;
    sample_m1(&tex, u, v, 1, &mag, a);
    sample_m2(&tex, u, v, 1, &mag, b);
    ++cases;
    if (a[0] != 0.5f || a[64] != 0.5f || a[128] != 0.f ||
        b[0] != a[0] || b[64] != a[64] || b[128] != a[128]) ++failures;
    tex.wrap = SGL_WRAP_EXPLICIT | 2;
    u[0] = 1.25f;
    sample_m1(&tex, u, v, 1, &min, a);
    sample_m2(&tex, u, v, 1, &min, b);
    ++cases;
    if (a[0] != 0.f || a[64] != 1.f || a[128] != 0.f ||
        b[0] != a[0] || b[64] != a[64] || b[128] != a[128]) ++failures;

    printf("[sampler-width] cases=%d failures=%d %s\n", cases,failures,failures?"FAIL":"PASS");
    sbi_shutdown();
    return failures != 0;
}
