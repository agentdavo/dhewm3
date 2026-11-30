/* Exact mask predicates, including lane zero, partial vectors and live tails. */
#include "dos/runtime/libc/libc.h"
#include "dos/boot/runtime.h"
#include "sg_math.h"
#include "sg_core.h"

#define CHECK_MASK(BITS,TYPE,LOAD,CMP,CAP) do { \
    size_t cap=(CAP); \
    for(size_t n=0;n<=cap;++n)for(size_t pattern=0;pattern<cap+4;++pattern) { \
        int expected=0; \
        for(size_t i=0;i<cap;++i) { \
            unsigned bit=pattern<cap?(i==pattern):pattern==cap?0: \
                pattern==cap+1?1:pattern==cap+2?(i&1):((i*13+n*7)%11<3); \
            if(i>=n)bit=1; /* Tail bits are deliberately set, never observed. */ \
            input[i]=bit; \
            if(i<n)expected|=(int)bit; \
        } \
        TYPE data=LOAD(input,cap); \
        vbool##BITS##_t mask=CMP(data,0,cap); \
        int first=__riscv_vfirst_m_b##BITS(mask,n)>=0; \
        int count=__riscv_vcpop_m_b##BITS(mask,n)!=0; \
        int selected=sgl_rvv_any_b##BITS(mask,n)!=0; \
        if(first!=expected||count!=expected||selected!=expected) { \
            printf("[mask-any] FAIL bits=%d vl=%u pattern=%u\n",BITS,(unsigned)n,(unsigned)pattern); \
            sbi_shutdown();return 1; \
        } \
        ++cases; \
    } \
} while(0)

int kmain(void)
{
    uint32_t input[SGL_SIMT_LANES];
    unsigned cases=0;
    CHECK_MASK(16,vuint32m2_t,__riscv_vle32_v_u32m2,__riscv_vmsne_vx_u32m2_b16,SGL_SIMT_LANES);
    CHECK_MASK(32,vuint32m1_t,__riscv_vle32_v_u32m1,__riscv_vmsne_vx_u32m1_b32,SGL_SIMT_LANES/2);
    printf("[mask-any] PASS cases=%u\n",cases);
    sbi_shutdown();return 0;
}
