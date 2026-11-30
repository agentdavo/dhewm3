/* Included after mip/cube textures are initialized. Compare a single combined
 * call with independently executed original groups, including untouched tails. */
{
    extern int sgl_mip_trilinear_enabled;
    extern int sgl_light_probe_enabled;
    extern int sgl_dbg_iak_light_unity;
    extern void sgl_light_probe_report_reset(void);
    int ordinary_cases=0;
    extern int sgl_fragment_sampler_reuse;
    sgl_fragment_sampler_reuse=0;
    static float combined[32*SGL_SIMT_LANES],part[32*SGL_SIMT_LANES];
    static float expected[4*SGL_SIMT_LANES],actual[4*SGL_SIMT_LANES],piece[4*SGL_SIMT_LANES];
    const int components[6]={8,9,20,21,24,25};
    const int counts[5]={1,4,9,SGL_SIMT_LANES-1,SGL_SIMT_LANES};
    int spec_loc=glsl_uniform_location(p,"_gl4es_Fragment_ProgramEnv_1");
    /* Cube alpha is deliberately unrelated to RGB and must not affect light. */
    for(int face=0;face<6;++face)for(int i=0;i<TEXSZ*TEXSZ;++i)
        g_cf[face][i]=(g_cf[face][i]&0x00ffffffu)|((uint32_t)((i*13+face*17)&255)<<24);
    for(int test=0;test<256;++test) {
        int n=counts[test%5],ng=0,base=0;
        if(n>SGL_SIMT_LANES)n=SGL_SIMT_LANES;
        sgl_sample_group groups[SGL_SIMT_LANES];
        const sgl_tex *bound[GLSL_MAX_SAMPLERS];memcpy(bound,samplers,sizeof bound);
        if(test&16)bound[(test/5)%7]=0;
        float spec[4]={!(test&32),!(test&32),!(test&32),!(test&32)};
        glsl_uniform(p,spec_loc,spec,4);
        sgl_rvv_mag_downgrade_enabled=!!(test&8);
        sgl_mip_trilinear_enabled=!(test&64);sgl_mip_enabled=!(test&128);
        for(int t=0;t<6;++t) {
            levels[t][1].texels=(test&16)?0:pixels[t];
            levels[t][2].texels=(test&32)?0:pixels[t]+1024;
            g_t2d[t].min_filter=g_face[t].min_filter=test&1;
            g_t2d[t].max_aniso=g_face[t].max_aniso=(test&4)?4.f:1.f;
            g_t2d[t].mip_filter=g_face[t].mip_filter=1+!!(test&2);
            g_face[t].wrap=(test&16)?t&1:0;
            g_face[t].nmip=(test&16)?1+t%4:4;
            if(test&16){g_face[t].min_filter=(test+t)&1;g_face[t].mip_filter=1+(t&1);}
        }
        while(base<n) {
            sgl_sample_group *g=&groups[ng];
            int len=(test&64)?1:1+(base+test)%9;if(len>n-base)len=n-base;
            if((test/8)%4==0)len=n-base;
            else if((test/8)%4==1){len=ng==0?33:n-base;if(len>n-base)len=n-base;}
            g->lanes=len;g->deriv_valid=(ng+test)%3!=0;
            for(int k=0;k<6;++k){g->dx[k]=.009f*(1+ng)*(1+k);g->dy[k]=.003f*(2+ng)*(6-k);}
            /* Same lower mip, alternating exact-zero and positive weights. */
            if(test&32) {
                g->deriv_valid=1;
                for(int k=0;k<6;k+=2) {
                    g->dx[k]=(ng&1?2.5f:2.f)/64.f;
                    g->dy[k]=g->dx[k+1]=g->dy[k+1]=0.f;
                }
            }
            if((test&64)&&ng&&ng%3) {
                g->deriv_valid=groups[ng-1].deriv_valid;
                memcpy(g->dx,groups[ng-1].dx,sizeof g->dx);
                memcpy(g->dy,groups[ng-1].dy,sizeof g->dy);
            }
            for(int l=base;l<base+len;++l) {
                for(int k=0;k<32;++k)combined[k*SGL_SIMT_LANES+l]=varys[k*SGL_SIMT_LANES+l];
                for(int k=28;k<=30;++k) {
                    const float scales[4]={0.f,1.e-20f,1.f,1000.f};
                    combined[k*SGL_SIMT_LANES+l]=scales[test%4]*(l&1?-1.f:1.f)*(k-27);
                }
                for(int k=4;k<=6;++k)combined[k*SGL_SIMT_LANES+l]=.15f;
                combined[(4+(l%6)/2)*SGL_SIMT_LANES+l]=(l&1?-1.f:1.f)*(1.f+.03f*l);
                /* Mixed faces, one face per source group, one face per call,
                 * and sparse outliers (including major-axis ties and zero). */
                int pattern=(test/16)%4;
                if(pattern==1||pattern==2) {
                    int face=pattern==1?ng%6:test%6;
                    for(int k=4;k<=6;++k)combined[k*SGL_SIMT_LANES+l]=.15f+.001f*l;
                    combined[(4+face/2)*SGL_SIMT_LANES+l]=(face&1?-1.f:1.f)*(1.f+.03f*l);
                } else if(pattern==3) {
                    for(int k=4;k<=6;++k)combined[k*SGL_SIMT_LANES+l]=l==base?0.f:1.f;
                    if(l==base+len-1)combined[6*SGL_SIMT_LANES+l]=-4.f;
                }
                for(int k=0;k<6;++k)combined[components[k]*SGL_SIMT_LANES+l]=.07f*(l+1)*(k+1);
                combined[15*SGL_SIMT_LANES+l]=ng%3==0?1.f:ng%3==1?0.f:.3f+.017f*l;
                combined[19*SGL_SIMT_LANES+l]=ng%2?1.f:.5f+.023f*l;
                if(test%7==0) {
                    combined[19*SGL_SIMT_LANES+l]=(test&1)?0.f:1.f;
                    combined[15*SGL_SIMT_LANES+l]=(l&1)?-0.f:1.f;
                }
            }
            base+=len;++ng;
        }
        for(int i=0;i<4*SGL_SIMT_LANES;++i)actual[i]=expected[i]=12345.f;
        base=0;sgl_simt_sample_group_count=0;
        for(int g=0;g<ng;++g) {
            for(int k=0;k<32;++k)memcpy(part+k*SGL_SIMT_LANES,combined+k*SGL_SIMT_LANES+base,groups[g].lanes*sizeof(float));
            sgl_simt_deriv_valid=groups[g].deriv_valid;
            for(int k=0;k<6;++k){sgl_simt_vary_ddx[components[k]]=groups[g].dx[k];sgl_simt_vary_ddy[components[k]]=groups[g].dy[k];}
            sgl_fragment_late_vectors=0;
            glsl_run_fragment_simt(p,part,32,groups[g].lanes,bound,piece);
            for(int schedule=1;schedule<=4;++schedule) {
                sgl_fragment_late_vectors=schedule;
                glsl_run_fragment_simt(p,part,32,groups[g].lanes,bound,actual);
                for(int k=0;k<4;++k)if(memcmp(piece+k*SGL_SIMT_LANES,actual+k*SGL_SIMT_LANES,groups[g].lanes*sizeof(float))) {
                    printf("[late-vectors-ordinary] FAIL case=%d group=%d schedule=%d\n",test,g,schedule);return 1;
                }
                ++ordinary_cases;
            }
            for(int k=0;k<4;++k)memcpy(expected+k*SGL_SIMT_LANES+base,piece+k*SGL_SIMT_LANES,groups[g].lanes*sizeof(float));
            base+=groups[g].lanes;
        }
        /* The moved probes must retain their counters as well as shader bits.
         * The host validator compares each adjacent pair of report lines. */
        if(test%17==0) {
            sgl_fragment_fetch_groups=0;sgl_fragment_cube_active=0;sgl_fragment_direct_inputs=0;
            for(int candidate=2;candidate<=4;++candidate)
            for(int arm=0;arm<2;++arm) {
                sgl_light_probe_enabled=1;sgl_fragment_late_vectors=arm?1:0;
                sgl_fragment_sampler_reuse=arm?candidate-1:0;
                sgl_simt_sample_groups=groups;sgl_simt_sample_group_count=ng;
                glsl_run_fragment_simt(p,combined,32,n,bound,actual);
                sgl_simt_sample_groups=0;sgl_simt_sample_group_count=0;
                for(int k=0;k<4;++k)if(memcmp(expected+k*SGL_SIMT_LANES,actual+k*SGL_SIMT_LANES,n*sizeof(float))) {
                    printf("[late-probe] FAIL case=%d arm=%d\n",test,arm);return 1;
                }
                printf("[late-probe] case=%d arm=%d\n",test*10+candidate,arm);
                sgl_light_probe_report_reset();sgl_light_probe_enabled=0;sgl_fragment_sampler_reuse=0;
            }
            /* The hot dispatcher must also retain the light-unity debug mode
             * for ordinary and grouped calls, including missing textures. */
            sgl_dbg_iak_light_unity=1;
            for(int candidate=2;candidate<=4;++candidate)
            for(int grouped=0;grouped<2;++grouped) {
                sgl_simt_sample_groups=grouped?groups:0;sgl_simt_sample_group_count=grouped?ng:0;
                sgl_fragment_late_vectors=1;sgl_fragment_sampler_reuse=0;
                glsl_run_fragment_simt(p,combined,32,n,bound,piece);
                sgl_fragment_sampler_reuse=candidate-1;
                glsl_run_fragment_simt(p,combined,32,n,bound,actual);
                for(int k=0;k<4;++k)if(memcmp(piece+k*SGL_SIMT_LANES,actual+k*SGL_SIMT_LANES,n*sizeof(float))) {
                    printf("[hot-lighting-unity] FAIL case=%d grouped=%d\n",test,grouped);return 1;
                }
            }
            sgl_simt_sample_groups=0;sgl_simt_sample_group_count=0;sgl_dbg_iak_light_unity=0;sgl_fragment_sampler_reuse=0;
        }
        /* Compare each setup experiment with original source groups. */
        for(int reuse=1;reuse<=3;++reuse)for(int direct=0;direct<4;++direct) {
            sgl_fragment_sampler_reuse=reuse;sgl_fragment_late_vectors=1;
            sgl_fragment_fetch_groups=0;sgl_fragment_cube_active=0;
            sgl_fragment_direct_inputs=direct;
            for(int i=0;i<4*SGL_SIMT_LANES;++i)actual[i]=12345.f;
            sgl_simt_sample_groups=groups;sgl_simt_sample_group_count=ng;
            glsl_run_fragment_simt(p,combined,32,n,bound,actual);
            sgl_simt_sample_groups=0;sgl_simt_sample_group_count=0;
            if(memcmp(expected,actual,sizeof actual)) {
                printf("[sampler-setup] FAIL case=%d reuse=%d direct=%d\n",test,reuse,direct);return 1;
            }
        }
        sgl_fragment_sampler_reuse=0;
        for(int schedule=1;schedule<=4;++schedule)
        for(int fetch=0;fetch<3;++fetch)for(int narrow=0;narrow<2;++narrow)for(int weights=0;weights<2;++weights)for(int compact=0;compact<3;++compact)for(int direct=0;direct<4;++direct) {
            /* Exercise each input change separately on the default path, and
             * both together across every fetch/packing configuration. */
            if((fetch||narrow||weights||compact)&&direct!=3)continue;
            sgl_fragment_late_vectors=schedule;
            sgl_fragment_fetch_groups=fetch;sgl_fragment_fetch_lanes=narrow?32:64;
            sgl_fragment_fetch_weights=weights;
            sgl_fragment_cube_active=compact;
            sgl_fragment_direct_inputs=direct;
            for(int i=0;i<4*SGL_SIMT_LANES;++i)actual[i]=12345.f;
            sgl_simt_sample_groups=groups;sgl_simt_sample_group_count=ng;
            glsl_run_fragment_simt(p,combined,32,n,bound,actual);
            sgl_simt_sample_groups=0;sgl_simt_sample_group_count=0;
            if(memcmp(expected,actual,sizeof actual)) {
                printf("[sample-groups-direct] FAIL case=%d groups=%d lanes=%d fetch=%d width=%d weights=%d cube=%d direct=%d\n",test,ng,n,fetch,narrow?32:64,weights,compact,direct);return 1;
            }
        }
    }
    for(int t=0;t<6;++t){levels[t][1].texels=pixels[t];levels[t][2].texels=pixels[t]+1024;}
    float spec[4]={1,1,1,1};glsl_uniform(p,spec_loc,spec,4);
    sgl_rvv_mag_downgrade_enabled=0;sgl_mip_enabled=sgl_mip_trilinear_enabled=1;
    for(int t=0;t<6;++t){g_t2d[t].min_filter=g_face[t].min_filter=1;g_t2d[t].max_aniso=g_face[t].max_aniso=1.f;g_face[t].wrap=0;g_face[t].nmip=4;}
    sgl_fragment_fetch_groups=0;sgl_fragment_fetch_lanes=64;
    sgl_fragment_fetch_weights=0;
    sgl_fragment_cube_active=0;
    sgl_fragment_direct_inputs=0;
    printf("[late-vectors-ordinary] PASS cases=%d\n",ordinary_cases);
    puts("[hot-lighting-unity] PASS cases=96");
    puts("[sample-groups-direct] PASS cases=39936");
    puts("[sampler-setup] PASS cases=3072");
}
