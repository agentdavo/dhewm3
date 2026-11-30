/* Real interaction shader: retain the original mip choice for every source
 * batch while packing disjoint rows/triangles. Compare all attachments. */
{
    extern int sgl_fragment_rows,sgl_fragment_mip_rows,sgl_fragment_cross_triangles;
    extern int sgl_fragment_all_rows;
    extern int sgl_fragment_fill_rows;
    extern int sgl_fragment_stage_rows;
    extern int sgl_lod_deriv_enabled,sgl_hiz_enabled,sgl_deriv_planes_fast,sgl_vary_setup_lazy;
    extern int sgl_mip_enabled,sgl_rvv_mag_downgrade_enabled;
    static uint32_t pixels[6][32*32+16*16+8*8];
    static struct sgl_mip_level levels[6][4];
#ifdef IAK_STAGE_BENCH
    static struct sgl_mip_level cube_levels[6][4];
#ifdef IAK_SAMPLE_GROUP_BENCH
    const int mode_count=64;
#else
    const int mode_count=32;
#endif
#else
    const int mode_count=128;
#endif
    const int w=67,h=35,widths[]={2,8,16,64},uv[]={8,20,24};
    const float scales[]={.005f,.1f,.4f,2.f};
    sgl_framebuffer *ref=sgl_fb_create(w,h),*fb=sgl_fb_create(w,h);
    if(!ref||!fb){puts("[mip-group] FAIL allocation");return 1;}
    sgl_hiz_enabled=0;sgl_lod_deriv_enabled=1;sgl_mip_enabled=1;
    sgl_rvv_mag_downgrade_enabled=0;sgl_fragment_mip_rows=1;
    sgl_fragment_stage_rows=0;
    /* The older cohort/staging tests exercise their own admission contract. */
    sgl_fragment_sample_groups=0;
    for(int t=0;t<6;++t) {
        for(unsigned i=0;i<sizeof pixels[t]/sizeof pixels[t][0];++i)
            pixels[t][i]=0xff000000u|(unsigned)(i*7919+t*193);
        levels[t][0]=(struct sgl_mip_level){64,64,g_2d[t]};
        levels[t][1]=(struct sgl_mip_level){32,32,pixels[t]};
        levels[t][2]=(struct sgl_mip_level){16,16,pixels[t]+1024};
        levels[t][3]=(struct sgl_mip_level){8,8,pixels[t]+1280};
        g_t2d[t].min_filter=1;g_t2d[t].max_aniso=1;
        g_t2d[t].nmip=(t==0||t==3||t==4)?4:1;g_t2d[t].mips=levels[t];
#ifdef IAK_STAGE_BENCH
        g_t2d[t].nmip=4;
        memcpy(cube_levels[t],levels[t],sizeof levels[t]);
        cube_levels[t][0].texels=g_cf[t];
        g_face[t].min_filter=1;g_face[t].nmip=4;g_face[t].mips=cube_levels[t];
#endif
    }
#ifdef IAK_SAMPLE_GROUP_BENCH
#include "sample_groups_validate.inc"
#endif
    int cases=0;
#ifdef IAK_SAMPLE_GROUP_BENCH
    sgl_fragment_sample_groups=1;
#endif
#ifdef IAK_SAMPLE_GROUP_BENCH
    for(int reuse=1;reuse<=3;++reuse)
#endif
    for(int mode=0;mode<mode_count;++mode)for(int wi=0;wi<4;++wi)for(int si=0;si<4;++si) {
        sgl_fragment_all_rows=!!(mode&32);
        sgl_fragment_fill_rows=!!(mode&64);
        for(int t=0;t<6;++t)g_t2d[t].mip_filter=g_t2d[t].nmip>1?1+(mode&1):0;
#ifdef IAK_STAGE_BENCH
        for(int t=0;t<6;++t){g_t2d[t].max_aniso=mode&8?4.f:1.f;g_face[t].mip_filter=1+(mode&1);}
#endif
#ifdef IAK_SAMPLE_GROUP_BENCH
        sgl_lod_deriv_enabled=!(mode&32);
        sgl_fragment_fetch_groups=0;
        sgl_fragment_fetch_weights=1;
        sgl_fragment_cube_active=2;
        sgl_fragment_direct_inputs=3;
        for(int t=0;t<6;++t)g_face[t].nmip=(mode&16)?1:4;
        sgl_fragment_fetch_lanes=(mode&16)?32:64;
#endif
        sgl_deriv_planes_fast=!!(mode&2);sgl_vary_setup_lazy=!!(mode&4);
        sg_frag_ctx fc;sg_frag_ctx_init(&fc,p,samplers);
        sgl_drawstate st={0};st.color_mask=15;st.skip_fragcoord=1;
        st.depth_test=1;st.depth_write=1;st.depth_func=SGL_DEPTH_LEQUAL;
#ifdef IAK_SAMPLE_GROUP_BENCH
        /* Exercise deferred masked output and overlap ordering, including
         * depth/stencil rejection, blending and channel preservation. */
        extern int sgl_dither_enabled;
        st.depth_write=!(mode&16);st.color_mask=(mode&8)?5:15;
        st.stencil_test=!!(mode&2);
        st.stencil_front.func=st.stencil_back.func=SGL_DEPTH_LEQUAL;
        st.stencil_front.ref=st.stencil_back.ref=72;
        st.stencil_front.read_mask=st.stencil_back.read_mask=255;
        st.stencil_front.write_mask=st.stencil_back.write_mask=0x5a;
        st.stencil_front.sfail=st.stencil_back.sfail=SGL_STENCIL_INCR_WRAP;
        st.stencil_front.zfail=st.stencil_back.zfail=SGL_STENCIL_DECR_WRAP;
        st.stencil_front.zpass=st.stencil_back.zpass=SGL_STENCIL_INVERT;
        if(mode&1) {
            st.blend=SGL_BLEND_GENERIC;
            st.blendf=(sgl_blend_state){GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,
                GL_ONE,GL_ONE_MINUS_SRC_ALPHA,GL_FUNC_ADD,GL_FUNC_ADD,0,{0}};
        }
        sgl_dither_enabled=!!(mode&4);
#endif
        st.vary_live_mask=glsl_fs_vary_live_mask(p);
        st.derivative_mask=glsl_fs_sampler_derivative_mask(p,samplers);
#ifndef IAK_STAGE_BENCH
        st.batch_rows_safe=sg_frag_batch_rows_safe(&fc);
        if(st.batch_rows_safe!=2){puts("[mip-group] FAIL eligibility");return 1;}
#endif
#ifdef IAK_SAMPLE_GROUP_BENCH
        sgl_fragment_sample_groups=1;
        st.batch_rows_safe=sg_frag_batch_rows_safe(&fc);
        if(st.batch_rows_safe!=3){puts("[sample-groups] FAIL eligibility");return 1;}
#endif
        for(int i=0;i<w*h;++i){ref->color[i]=fb->color[i]=0x12345678u;ref->depth[i]=fb->depth[i]=i%7?1.f:.1f;ref->stencil[i]=fb->stencil[i]=0;}
#ifdef IAK_SAMPLE_GROUP_BENCH
        for(int i=0;i<w*h;++i)ref->stencil[i]=fb->stencil[i]=(unsigned char)i;
#endif
        for(int arm=0;arm<2;++arm) {
            sgl_fragment_rows=arm;sgl_fragment_cross_triangles=!!(mode&8);
#ifdef IAK_STAGE_BENCH
#ifdef IAK_SAMPLE_GROUP_BENCH
            sgl_fragment_rows=arm;sgl_fragment_cross_triangles=0;
            sgl_fragment_stage_rows=0;sgl_fragment_sample_groups=arm;
            sgl_fragment_late_vectors=arm?1:0;
            sgl_fragment_sampler_reuse=arm?reuse:0;
#else
            sgl_fragment_rows=0;sgl_fragment_cross_triangles=0;sgl_fragment_stage_rows=arm;
#endif
#endif
            sgl_framebuffer *dst=arm?fb:ref;
            for(int ty=0;ty<h;ty+=16)for(int tx=0;tx<w;tx+=64) {
                int tw=w-tx<64?w-tx:64,th=h-ty<16?h-ty:16;
                st.scissor_on=1;st.sx0=tx;st.sy0=ty;st.sx1=tx+tw-1;st.sy1=ty+th-1;
                sgl_raster_rows_begin(dst,nv,&st,sg_frag_cb_simt,&fc,tx,ty,tw,th);
                for(int tri=0;tri<5;++tri) {
                    float av[32],bv[32],cv[32];
                    for(int k=0;k<nv;++k){av[k]=varys[k*GLSL_SIMT_MAXLANE];bv[k]=varys[k*GLSL_SIMT_MAXLANE+1];cv[k]=varys[k*GLSL_SIMT_MAXLANE+2];}
                    av[15]=bv[15]=cv[15]=1.f;
                    for(int j=0;j<3;++j)for(int k=uv[j];k<uv[j]+2;++k) {
                        av[k]=.1f;bv[k]=.1f+scales[si]*widths[wi];cv[k]=.2f+scales[si]*30.f;
                    }
                    float x=tri==4?1.3f:1.3f+tri*16;
                    sgl_pvert a={x,1.f,.3f,1.f,av},b={x+widths[wi],4.f,.5f,(mode&16)?.7f:1.f,bv},c={x+.8f,33.f,.4f,(mode&16)?.4f:1.f,cv};
                    sgl_raster_tri_prog(dst,&a,&b,&c,nv,&st,sg_frag_cb_scalar,sg_frag_cb_simt,&fc);
                }
                sgl_raster_rows_end();
            }
        }
        if(memcmp(ref->color,fb->color,w*h*4)||memcmp(ref->depth,fb->depth,w*h*4)||memcmp(ref->stencil,fb->stencil,w*h)) {
            printf("[mip-group] FAIL mode=%d width=%d scale=%d\n",mode,widths[wi],si);return 1;
        }
        ++cases;
    }
#ifndef IAK_STAGE_BENCH
    {
        sg_frag_ctx fc;sg_frag_ctx_init(&fc,p,samplers);
        g_t2d[0].max_aniso=4.f;
        if(sg_frag_batch_rows_safe(&fc)){puts("[mip-group] FAIL anisotropy gate");return 1;}
        g_t2d[0].max_aniso=1.f;g_t2d[1].nmip=4;g_t2d[1].mip_filter=2;
        if(sg_frag_batch_rows_safe(&fc)){puts("[mip-group] FAIL projected gate");return 1;}
        g_t2d[1].nmip=1;g_t2d[1].mip_filter=0;sgl_rvv_mag_downgrade_enabled=1;
        if(sg_frag_batch_rows_safe(&fc)){puts("[mip-group] FAIL magnification gate");return 1;}
        sgl_rvv_mag_downgrade_enabled=0;
    }
    printf("[mip-group] PASS cases=%d\n",cases);return 0;
#else
#ifdef IAK_SAMPLE_GROUP_BENCH
    printf("[sample-groups] PASS cases=%d\n",cases);return 0;
#else
    printf("[stage-group] PASS cases=%d\n",cases);return 0;
#endif
#endif
}
