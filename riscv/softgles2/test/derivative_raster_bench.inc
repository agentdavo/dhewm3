/* Paired whole-triangle test: include interpolation, derivative evaluation,
 * real interaction shading and stores. Each arm selects its mask per draw. */
{
    extern int sgl_fragment_rows,sgl_lod_deriv_enabled,sgl_hiz_enabled;
    sgl_fragment_rows=0;sgl_lod_deriv_enabled=1;sgl_hiz_enabled=0;
    const int w=67,h=40,widths[]={2,8,32};
    sgl_framebuffer *ref=sgl_fb_create(w,h),*fb=sgl_fb_create(w,h);
    if(!ref||!fb){puts("[derivative-raster] FAIL allocation");return 1;}
    float av[32],bv[32],cv[32];
    for(int k=0;k<nv;++k){av[k]=varys[k*GLSL_SIMT_MAXLANE];bv[k]=varys[k*GLSL_SIMT_MAXLANE+1];cv[k]=varys[k*GLSL_SIMT_MAXLANE+2];}
    av[15]=bv[15]=cv[15]=1.f;
    sg_frag_ctx fc;sg_frag_ctx_init(&fc,p,samplers);
    for(int mode=0;mode<3;++mode)for(int wi=0;wi<3;++wi) {
        for(int t=0;t<6;++t){g_t2d[t].min_filter=mode==1;g_t2d[t].max_aniso=1.f;g_t2d[t].mip_filter=0;}
        if(mode==2){g_t2d[0].min_filter=1;g_t2d[0].max_aniso=4.f;}
        sgl_drawstate st={0};st.color_mask=15;st.skip_fragcoord=1;
        st.vary_live_mask=glsl_fs_vary_live_mask(p);
        sgl_pvert a={1.3f,1.f,.3f,1.f,av},b={1.3f+widths[wi],4.f,.5f,.75f,bv},c={2.1f,38.f,.4f,.5f,cv};
        for(int i=0;i<w*h;++i){ref->color[i]=fb->color[i]=0x12345678u;ref->depth[i]=fb->depth[i]=1.f;ref->stencil[i]=fb->stencil[i]=0;}
        for(int arm=0;arm<2;++arm) {
            st.derivative_mask=arm?glsl_fs_sampler_derivative_mask(p,samplers):glsl_fs_derivative_mask(p);
            st.skip_derivatives=st.derivative_mask==0;
            sgl_raster_tri_prog(arm?fb:ref,&a,&b,&c,nv,&st,sg_frag_cb_scalar,sg_frag_cb_simt,&fc);
        }
        if(memcmp(ref->color,fb->color,w*h*4)||memcmp(ref->depth,fb->depth,w*h*4)||memcmp(ref->stencil,fb->stencil,w*h)) {
            printf("[derivative-raster] FAIL mode=%d width=%d\n",mode,widths[wi]);return 1;
        }
        for(int round=0;round<5;++round)for(int turn=0;turn<2;++turn) {
            int arm=turn^(round&1);uint64_t begin=timer_ticks();
            for(int i=0;i<30;++i) {
                st.derivative_mask=arm?glsl_fs_sampler_derivative_mask(p,samplers):glsl_fs_derivative_mask(p);
                st.skip_derivatives=st.derivative_mask==0;
                sgl_raster_tri_prog(fb,&a,&b,&c,nv,&st,sg_frag_cb_scalar,sg_frag_cb_simt,&fc);
            }
            printf("[derivative-raster-perf] mode=%d width=%d round=%d arm=%d ticks=%llu\n",mode,widths[wi],round,arm,(unsigned long long)(timer_ticks()-begin));
        }
    }
    puts("[derivative-raster] PASS cases=9");return 0;
}
