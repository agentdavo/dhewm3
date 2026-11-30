/* Full analytic inputs versus the draw-specific mask. Poison omitted entries
 * so an accidental read of stale derivative storage cannot silently pass. */
{
    extern int sgl_mip_enabled,sgl_rvv_mag_downgrade_enabled;
    sgl_tex saved[6];
    static uint32_t mip_pixels[6][32*32+16*16],depth_pixels[64*64];
    static struct sgl_mip_level levels[6][3];
    const int units[]={1,4,5},offsets[]={8,20,24},widths[]={1,8,vl};
    int saved_mip=sgl_mip_enabled,saved_mag=sgl_rvv_mag_downgrade_enabled,cases=0;
    for(int t=0;t<6;++t) {
        saved[t]=g_t2d[t];
        for(int i=0;i<32*32+16*16;++i)mip_pixels[t][i]=0xff000000u+(unsigned)(i+t*37)*7919u;
        levels[t][0]=(struct sgl_mip_level){64,64,g_2d[t]};
        levels[t][1]=(struct sgl_mip_level){32,32,mip_pixels[t]};
        levels[t][2]=(struct sgl_mip_level){16,16,mip_pixels[t]+32*32};
    }
    for(int i=0;i<64*64;++i){float d=(float)i/4096.f;memcpy(depth_pixels+i,&d,4);}
    for(int config=0;config<216;++config)for(int mip=0;mip<2;++mip)for(int mag=0;mag<2;++mag) {
        unsigned expected=0;int code=config;
        sgl_mip_enabled=mip;sgl_rvv_mag_downgrade_enabled=mag;
        for(int k=0;k<3;++k) {
            int kind=code%6;code/=6;int t=units[k]-1;
            g_t2d[t]=saved[t];g_t2d[t].min_filter=kind!=0;
            g_t2d[t].mip_filter=kind==2?2:0;g_t2d[t].max_aniso=kind==3?4.f:1.f;
            g_t2d[t].nmip=kind==2?3:1;g_t2d[t].mips=levels[t];
            g_t2d[t].is_depth=kind==5;g_t2d[t].texels=kind==5?depth_pixels:g_2d[t];
            samplers[units[k]]=kind==4?0:&g_t2d[t];
            if(kind>=1&&kind<=3&&(mag||kind==3||(kind==2&&mip)))expected|=3u<<offsets[k];
        }
        unsigned mask=glsl_fs_sampler_derivative_mask(p,samplers);
        if(mask!=expected){printf("[derivative-prune] FAIL mask config=%d mip=%d mag=%d got=%x expected=%x\n",config,mip,mag,mask,expected);return 1;}
        for(unsigned wi=0;wi<sizeof widths/sizeof widths[0];++wi) {
            int n=widths[wi];
            if(n>vl)continue;
            for(int i=0;i<4*GLSL_SIMT_MAXLANE;++i)vout[i]=kout[i]=12345.f;
            for(int k=0;k<nv;++k){sgl_simt_vary_ddx[k]=.02f+k*.001f;sgl_simt_vary_ddy[k]=.001f+k*.0001f;}
            sgl_simt_deriv_valid=1;glsl_run_fragment_simt(p,varys,nv,n,samplers,vout);
            union {uint32_t u;float f;} poison={.u=0x7fc12345u};
            for(int k=0;k<nv;++k)if(!(mask&(1u<<k)))sgl_simt_vary_ddx[k]=sgl_simt_vary_ddy[k]=poison.f;
            sgl_simt_deriv_valid=mask!=0;glsl_run_fragment_simt(p,varys,nv,n,samplers,kout);
            if(memcmp(vout,kout,sizeof vout)){printf("[derivative-prune] FAIL output config=%d mip=%d mag=%d vl=%d\n",config,mip,mag,n);return 1;}
            ++cases;
        }
    }
    for(int t=0;t<6;++t){g_t2d[t]=saved[t];samplers[t+1]=&g_t2d[t];}
    sgl_mip_enabled=saved_mip;sgl_rvv_mag_downgrade_enabled=saved_mag;sgl_simt_deriv_valid=0;
    printf("[derivative-prune] PASS cases=%d\n",cases);
}
