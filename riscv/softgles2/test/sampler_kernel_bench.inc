/* Included inside the gl4es fixture's kmain. Link a renamed, preserved
 * sg_kernels object to compare actual library kernels in one process. */
{
    extern void old_glsl_fs_classify(glsl_program *);
    old_glsl_fs_classify(p);glsl_fs_kernel_fn oldfn=p->fs_kernel;
    glsl_fs_classify(p);kfn=p->fs_kernel;
    if(!oldfn||!kfn){puts("[sampler-kernel] FAIL classifier");return 1;}
#ifdef IAK_PROJECTIVE_BENCH
    /* The paired vertex kernel writes TexCoord_2.w = 1. Preserve the other
     * random projective coordinate so both direct-row and divide paths run. */
    for(int l=0;l<GLSL_SIMT_MAXLANE;++l)varys[15*GLSL_SIMT_MAXLANE+l]=1.f;
#endif
    static uint32_t mipdata[6][32*32+16*16];
    static struct sgl_mip_level mips[6][3];
    const int widths[]={1,4,8,16,GLSL_SIMT_MAXLANE};
    int cases=0;
    for(int t=0;t<6;++t) {
#ifdef IAK_LUT_BENCH
        if(t==1)g_t2d[t].w=1;
        if(t==5)g_t2d[t].h=1;
#endif
        for(int i=0;i<32*32+16*16;++i)mipdata[t][i]=0xff000000u+(unsigned)(t*67+i)*7919u;
        int w=g_t2d[t].w,h=g_t2d[t].h;
        mips[t][0]=(struct sgl_mip_level){w,h,g_2d[t]};
        mips[t][1]=(struct sgl_mip_level){w>1?w/2:1,h>1?h/2:1,mipdata[t]};
        mips[t][2]=(struct sgl_mip_level){w>1?w/4:1,h>1?h/4:1,mipdata[t]+32*32};
        g_t2d[t].mips=mips[t];g_t2d[t].nmip=3;
    }
    /* Warm both library bodies before the first measured case, including the
     * point path. Short initial samples otherwise amplify cold host stalls. */
    for(int t=0;t<6;++t)g_t2d[t].min_filter=0;
    for(int arm=0;arm<2;++arm) {
        p->fs_kernel=arm?kfn:oldfn;
        for(int i=0;i<100000;++i)glsl_run_fragment_simt(p,varys,nv,8,samplers,kout);
    }
    for(int mode=0;mode<5;++mode)for(int matte=0;matte<2;++matte) {
        float spec[4]={!matte,!matte,!matte,!matte};
        glsl_uniform(p,glsl_uniform_location(p,"_gl4es_Fragment_ProgramEnv_1"),spec,4);
        for(int t=0;t<6;++t){g_t2d[t].min_filter=mode!=0;g_t2d[t].mip_filter=mode>=2?2:0;g_t2d[t].max_aniso=mode>=3?8.f:1.f;
            if(mode==4&&(t==1||t==5)){g_t2d[t].min_filter=1;g_t2d[t].mip_filter=0;g_t2d[t].max_aniso=1.f;}}
        sgl_simt_deriv_valid=mode>=2;
        for(int k=0;k<nv;k+=2) {
            sgl_simt_vary_ddx[k]=mode>=3?.28f:.11f;sgl_simt_vary_ddx[k+1]=.02f;
            sgl_simt_vary_ddy[k]=.001f;sgl_simt_vary_ddy[k+1]=mode>=3?.027f:.07f;
        }
        for(unsigned w=0;w<sizeof widths/sizeof widths[0];++w) {
            int n=widths[w];
            for(int i=0;i<4*GLSL_SIMT_MAXLANE;++i)vout[i]=kout[i]=12345.f;
            p->fs_kernel=oldfn;glsl_run_fragment_simt(p,varys,nv,n,samplers,vout);
            p->fs_kernel=kfn;glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
            for(int c=0;c<4;++c)if(memcmp(vout+c*GLSL_SIMT_MAXLANE,kout+c*GLSL_SIMT_MAXLANE,n*sizeof(float))) {
                printf("[sampler-kernel] FAIL mode=%d matte=%d vl=%d\n",mode,matte,n);return 1;
            }
            for(int c=0;c<4;++c)for(int l=n;l<GLSL_SIMT_MAXLANE;++l)
                if(vout[c*GLSL_SIMT_MAXLANE+l]!=12345.f||kout[c*GLSL_SIMT_MAXLANE+l]!=12345.f) {
                    puts("[sampler-kernel] FAIL inactive lane");return 1;
                }
            ++cases;
#ifdef IAK_LIFETIME_BENCH
            /* Probe relocation must preserve both rendering and the observed
             * counters. The runner compares the paired report lines. */
            extern int old_sgl_light_probe_enabled,sgl_light_probe_enabled;
            extern void old_sgl_light_probe_report_reset(void),sgl_light_probe_report_reset(void);
            old_sgl_light_probe_enabled=sgl_light_probe_enabled=1;
            p->fs_kernel=oldfn;glsl_run_fragment_simt(p,varys,nv,n,samplers,vout);
            p->fs_kernel=kfn;glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
            for(int c=0;c<4;++c)if(memcmp(vout+c*GLSL_SIMT_MAXLANE,kout+c*GLSL_SIMT_MAXLANE,n*sizeof(float))) {
                puts("[lifetime-probe] FAIL output");return 1;
            }
            printf("[lifetime-probe] case=%d reference\n",cases);old_sgl_light_probe_report_reset();
            printf("[lifetime-probe] case=%d candidate\n",cases);sgl_light_probe_report_reset();
            old_sgl_light_probe_enabled=sgl_light_probe_enabled=0;
#endif
            for(int arm=0;arm<2;++arm){p->fs_kernel=arm?kfn:oldfn;for(int i=0;i<100;++i)glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);}
            for(int round=0;round<5;++round)for(int turn=0;turn<2;++turn) {
                int arm=turn^(round&1);p->fs_kernel=arm?kfn:oldfn;
                uint64_t begin=timer_ticks();
                for(int i=0;i<1000;++i)glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
                printf("[sampler-kernel-perf] mode=%d matte=%d vl=%d round=%d arm=%d ticks=%llu\n",mode,matte,n,round,arm,(unsigned long long)(timer_ticks()-begin));
            }
        }
    }
    printf("[sampler-kernel] PASS cases=%d\n",cases);return 0;
}
