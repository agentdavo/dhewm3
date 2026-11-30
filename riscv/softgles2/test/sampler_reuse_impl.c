/* Compile twice: the reference retains four independent corner gathers. */
#define SGL_SAMPLE_M1
#include "sg_sample_rvv.inc"
#ifdef SGL_SAMPLER_REUSE_REFERENCE
#define SAMPLE_NAME(N) sampler_reference_m##N
#else
#define SAMPLE_NAME(N) sampler_candidate_m##N
#endif
#define SAMPLE(N) \
void __attribute__((noinline)) SAMPLE_NAME(N)(const sgl_tex *t,const float *u,const float *v, \
    int n,const sgl_uv_deriv *d,float *out) \
{ \
    vfloat32m##N##_t r,g,b,a; \
    sgl_rvv_sample2d_m##N(t,__riscv_vle32_v_f32m##N(u,n),__riscv_vle32_v_f32m##N(v,n), \
                         n,1.f/255.f,t->min_filter,t->wrap,d,&r,&g,&b,&a); \
    __riscv_vse32_v_f32m##N(out,r,n);__riscv_vse32_v_f32m##N(out+64,g,n); \
    __riscv_vse32_v_f32m##N(out+128,b,n);__riscv_vse32_v_f32m##N(out+192,a,n); \
}
SAMPLE(1)
SAMPLE(2)
