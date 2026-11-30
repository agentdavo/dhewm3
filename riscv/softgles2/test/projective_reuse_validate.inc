/* Inside the interaction fixture: compare projective row reuse against the VM,
 * including zero-q guarding, filtering, absent/depth textures and ABI modes. */
{
    extern int sgl_sampler_rows_enabled;
    static float saved_q[2*GLSL_SIMT_MAXLANE];
    static uint32_t depth_pixels[64*64];
    const int widths[]={1,3,8,16,vl};
    for(int l=0;l<GLSL_SIMT_MAXLANE;++l) {
        saved_q[l]=varys[15*GLSL_SIMT_MAXLANE+l];
        saved_q[GLSL_SIMT_MAXLANE+l]=varys[19*GLSL_SIMT_MAXLANE+l];
    }
    for(int i=0;i<64*64;++i){float d=(float)i/4096.f;memcpy(depth_pixels+i,&d,4);}
    int saved_rows=sgl_sampler_rows_enabled,cases=0;
    uint32_t *saved_pixels=g_t2d[1].texels;
    for(int qp=0;qp<5;++qp)for(int filter=0;filter<2;++filter)
    for(int depth=0;depth<2;++depth)for(int missing=0;missing<2;++missing)
    for(int rows=0;rows<3;++rows)for(unsigned wi=0;wi<sizeof widths/sizeof widths[0];++wi) {
        int n=widths[wi];
        if(n>vl)continue;
        for(int t=0;t<6;++t)g_t2d[t].min_filter=filter;
        g_t2d[1].is_depth=depth;g_t2d[1].texels=depth?depth_pixels:saved_pixels;
        samplers[2]=missing?0:&g_t2d[1];samplers[3]=missing?0:&g_t2d[2];
        sgl_sampler_rows_enabled=rows;
        for(int l=0;l<GLSL_SIMT_MAXLANE;++l) {
            float q=qp==1?1.f:qp==2?(l&1?-0.f:0.f):qp==3?(l&1?0.f:1.f):(l%4==0?0.f:l%4==1?1.f:l%4==2?-.5f:2.f);
            varys[15*GLSL_SIMT_MAXLANE+l]=qp?q:saved_q[l];
            varys[19*GLSL_SIMT_MAXLANE+l]=qp?q:saved_q[GLSL_SIMT_MAXLANE+l];
        }
        for(int i=0;i<4*GLSL_SIMT_MAXLANE;++i)vout[i]=kout[i]=12345.f;
        p->fs_kernel=0;glsl_run_fragment_simt(p,varys,nv,n,samplers,vout);
        p->fs_kernel=kfn;glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
        if(memcmp(vout,kout,sizeof vout)) {
            printf("[projective-reuse] FAIL q=%d filter=%d depth=%d missing=%d rows=%d vl=%d\n",qp,filter,depth,missing,rows,n);
            return 1;
        }
        ++cases;
    }
    for(int l=0;l<GLSL_SIMT_MAXLANE;++l) {
        varys[15*GLSL_SIMT_MAXLANE+l]=saved_q[l];
        varys[19*GLSL_SIMT_MAXLANE+l]=saved_q[GLSL_SIMT_MAXLANE+l];
    }
    for(int t=0;t<6;++t)g_t2d[t].min_filter=0;
    g_t2d[1].texels=saved_pixels;g_t2d[1].is_depth=0;
    samplers[2]=&g_t2d[1];samplers[3]=&g_t2d[2];
    sgl_sampler_rows_enabled=saved_rows;
    printf("[projective-reuse] PASS cases=%d\n",cases);
}
