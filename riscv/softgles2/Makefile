# softgles2 v0 — host golden images + bare-metal RISC-V payloads.
#
#   make host    x86 reference triangle  -> build/tri.ppm
#   make rv      bare-metal RVV triangle payload
#   make glhost  x86 GLES2-API scene     -> build/gl.ppm
#   make glrv    bare-metal RVV GLES2-API payload
#   make glrun   boot the GLES2 payload on QEMU
#   make all     everything

# ---- host (x86, scalar path) ----
HOST_CC     ?= cc
HOST_CFLAGS := -std=c11 -O2 -fno-math-errno -Iinclude -Isrc -Itest -I.. -Wall -Wextra
FULL_NPOT ?= 0
HOST_CFLAGS += -DSGL_TEXTURE_FULL_NPOT=$(FULL_NPOT)

# ---- RISC-V bare metal (RVV v1.0 path) ----
include ../toolchain/toolchain.mk
RVCC   := $(CROSS)gcc
RVSIZE := $(CROSS)size
# rva23s64 + explicit optional extensions, matched by run.sh's QEMU CPU
# line. Each build uses an SoA width equal to e32m2 VLMAX; runtime detection
# validates the actual machine geometry. Keep aligned with the CMake toolchain.
RVV_VLEN ?= 256
RVV_MODE ?= fixed
SIMT_LANES ?= $(shell expr $(RVV_VLEN) / 16)
ISA    ?= rv64gcbv
ifeq ($(ISA),rv64gcv)
ARCH   ?= rv64gcv_zvl$(RVV_VLEN)b
else ifeq ($(ISA),rv64gcvb)
ARCH   ?= rv64gcv_zba_zbb_zbs_zvl$(RVV_VLEN)b
else ifeq ($(ISA),rv64gcbv)
ARCH   ?= rv64gcbv_zvl$(RVV_VLEN)b
else ifeq ($(ISA),rva23noh)
ARCH   ?= rva23u64_zifencei_ssccptr_sscofpmf_sscounterenw_ssnpm_ssstateen_sstc_sstvala_sstvecd_ssu64xl_svade_svbare_svinval_svnapot_svpbmt_zvl$(RVV_VLEN)b
else
ARCH   ?= rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfwma_zvbc_zvkng_zvksg_zvl$(RVV_VLEN)b
endif
ABI    ?= lp64d
RVV_BITS := zvl
RV_OPT := -O2
ifeq ($(RVV_MODE),scalable)
ARCH := rv64gcbv
RVV_BITS := scalable
RV_OPT := -O3
SIMT_LANES := 64
else ifneq ($(RVV_MODE),fixed)
$(error RVV_MODE must be fixed or scalable)
endif

# -mrvv-vector-bits=zvl: VLEN is fixed at the zvl minimum (1024) on this target,
# so fold every runtime `csrr vlenb` into an immediate (RVV audit §2: simt_run_ir
# -8.8%, sgl_raster_tri_prog -22.6%). Matches the CMake shipping flags.
RVCFLAGS := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany -mrvv-vector-bits=$(RVV_BITS) \
            -ffreestanding -nostdlib -fno-pic -fno-common \
            -fno-tree-loop-distribute-patterns -fno-math-errno \
            $(RV_OPT) -g -Wall -Wextra -ffunction-sections -fdata-sections \
            -DSGL_BAREMETAL -DSGL_SIMT_LANES=$(SIMT_LANES) -DSGL_TEXTURE_FULL_NPOT=$(FULL_NPOT) \
            -Iinclude -Isrc -Itest -I..
RVLDFLAGS := -nostdlib -Wl,--gc-sections -Wl,-T../dos/boot/linker.ld -lgcc

# fdt.c is required by runtime.c (timer_init_from_dtb / the Sstc probe). It only
# linked without it because --gc-sections happened to drop the timer_arm path;
# any test that arms a timer or parks would fail to link.
RT     := ../dos/boot/start.S ../dos/boot/runtime.c ../dos/boot/sbi.c ../dos/boot/trap.c ../dos/boot/fdt.c \
          ../dos/runtime/libc/string.c ../dos/runtime/libc/printf.c ../dos/runtime/libc/malloc.c
include sources.mk
CORE := $(SGL_RASTER_SOURCES)
GLCORE := $(CORE) $(SGL_GLSL_SOURCES) $(SGL_PIPELINE_SOURCES)
GLSLCORE := $(SGL_GLSL_SOURCES) $(SGL_ASM_SOURCES)
RVGLCORE := $(CORE) $(GLSLCORE) $(SGL_PIPELINE_SOURCES) $(SGL_PROFILE_SOURCES)

BUILD := build

FRAMEBENCH_MODES := vertex arith tex_nearest tex_bilinear \
	overdraw1 overdraw2 overdraw4 overdraw8 \
	tex64_clamp tex64_repeat tex512_clamp tex512_repeat tex2048_clamp tex2048_repeat \
	tex64_bilinear tex512_bilinear tex2048_bilinear \
	blend discard depth stencil colormask
FRAMEBENCH_TARGETS := $(addprefix framebench_,$(FRAMEBENCH_MODES))
FRAMEBENCH_RUN_TARGETS := $(addsuffix run,$(FRAMEBENCH_TARGETS))

.PHONY: all host nearclip nearcliprv nearcliprun nearclipglhost blendrv blendrun blendhost polyoffrv polyoffrun polyoffhost rv glhost glrv glsltest cubehost compressedhost fbohost stencilhost apihost glsl_glhost glsl_glrv glsl_glrun run glrun simtrv simtrun iakernrv iakernrun ovkrv ovkrun atestrv atestrun cmaskrv cmaskrun vtxrv vtxrun rvvmath rvvmathrun fbbenchrv fbbenchrun framebenchrv framebenchrun $(FRAMEBENCH_TARGETS) $(FRAMEBENCH_RUN_TARGETS) mt_layout_bench mt_contracts full fullrun hiz hizrun fp16 fp16run mtoverlay mtoverlayrun clean
all: host rv glhost glrv glsl_glhost glsl_glrv cubehost compressedhost fbohost stencilhost apihost full

.PHONY: c11check rvvc11check framearenahost
c11check:
	$(HOST_CC) $(HOST_CFLAGS) -pedantic-errors -fsyntax-only $(SGL_SOURCES)

rvvc11check:
	$(RVCC) -std=c11 -pedantic-errors -fsyntax-only -march=rv64gcbv -mabi=$(ABI) \
		-mrvv-vector-bits=scalable -O3 -ffreestanding -DSGL_BAREMETAL \
		-Iinclude -Isrc -I.. $(SGL_SOURCES) $(SGL_PROFILE_SOURCES)

framearenahost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) -DSG_FRAME_ARENA_ONLY -DSG_FRAME_RESERVE_BYTES=256 src/sg_state.c test/frame_arena_validate.c -o $(BUILD)/frame_arena_validate
	./$(BUILD)/frame_arena_validate

mt_contracts: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) src/sg_framebin.c test/mt_contracts.c -o $(BUILD)/mt_contracts
	./$(BUILD)/mt_contracts

mt_layout_bench: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) src/sg_framebin.c test/mt_layout_bench.c -o $(BUILD)/mt_layout_bench

# Full standalone renderer demo: real GLSL (A2 IR), VBOs, two textures
# (bilinear+nearest), depth-tested overdraw, lambert lighting, alpha blend -> PNG.
full: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/softgles2_full.c $(RVLDFLAGS) -o $(BUILD)/full_rv.elf
	@$(RVSIZE) $(BUILD)/full_rv.elf
fullrun: full
	../tools/run/run.sh $(BUILD)/full_rv.elf

# Hierarchical-Z occlusion cull bench: front-to-back overdraw, hi-Z OFF vs ON.
hiz: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/hiz_bench.c $(RVLDFLAGS) -o $(BUILD)/hiz_bench.elf
	@$(RVSIZE) $(BUILD)/hiz_bench.elf
hizrun: hiz
	../tools/run/run.sh $(BUILD)/hiz_bench.elf

# fp16 (zvfh) shading bench: 2D-overlay archetype, fp32 64-lane vs fp16 128-lane.
fp16: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/fp16_bench.c $(RVLDFLAGS) -o $(BUILD)/fp16_bench.elf
	@$(RVSIZE) $(BUILD)/fp16_bench.elf
fp16run: fp16
	../tools/run/run.sh $(BUILD)/fp16_bench.elf

# Coverage-aware MT gate: gl4es-style 4-vertex fullscreen blit must engage harts.
mtoverlay: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/mt_overlay_test.c $(RVLDFLAGS) -o $(BUILD)/mt_overlay_test.elf
	@$(RVSIZE) $(BUILD)/mt_overlay_test.elf
mtoverlayrun: mtoverlay
	../tools/run/run.sh $(BUILD)/mt_overlay_test.elf

# A3 SIMT-on-RVV gate: validate SIMT executor vs scalar-IR oracle + measure (QEMU).
simtrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(GLSLCORE) test/simt_validate.c $(RVLDFLAGS) -o $(BUILD)/simt_validate.elf
	@$(RVSIZE) $(BUILD)/simt_validate.elf
simtrun: simtrv
	../tools/run/run.sh $(BUILD)/simt_validate.elf

# Interaction-archetype kernel proof: register-resident kernel vs the per-op VM
# (bit-exact + speedup) on a representative bump+diffuse+specular shader (QEMU).
iakernrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) src/sg_prof.c $(GLSLCORE) test/iakern_validate.c $(RVLDFLAGS) -o $(BUILD)/iakern_validate.elf
	@$(RVSIZE) $(BUILD)/iakern_validate.elf
iakernrun: iakernrv
	../tools/run/run.sh $(BUILD)/iakern_validate.elf

# Real gl4es-emitted interaction shader (id=2): classifier must bind the
# interaction_gl4es kernel; kernel output must be bit-identical to the VM.
iakgl4esrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) src/sg_prof.c $(GLSLCORE) test/iakern_gl4es_validate.c $(RVLDFLAGS) -o $(BUILD)/iakern_gl4es_validate.elf
	@$(RVSIZE) $(BUILD)/iakern_gl4es_validate.elf
iakgl4esrun: iakgl4esrv
	../tools/run/run.sh $(BUILD)/iakern_gl4es_validate.elf

.PHONY: samplerwidthrv samplerwidthrun
samplerwidthrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) test/sampler_width_validate.c $(RVLDFLAGS) -o $(BUILD)/sampler_width_validate.elf
samplerwidthrun: samplerwidthrv
	../tools/run/run.sh $(BUILD)/sampler_width_validate.elf

# Exact SSAA resolve (tails, clamped edges, all channels) and same-process timing.
resolverv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) src/sg_state.c test/resolve_validate.c $(RVLDFLAGS) -o $(BUILD)/resolve_validate.elf

kernelbindingsrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) src/sg_prof.c $(GLSLCORE) test/kernel_bindings_validate.c $(RVLDFLAGS) -o $(BUILD)/kernel_bindings_validate.elf

# 2D-overlay kernel + coherent gather: classifier binds it, bit-identical vs VM.
ovkrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DSGL_GATHER_RUNTIME_TOGGLE $(RT) src/sg_prof.c $(GLSLCORE) test/overlay_validate.c $(RVLDFLAGS) -o $(BUILD)/overlay_validate.elf
	@$(RVSIZE) $(BUILD)/overlay_validate.elf
ovkrun: ovkrv
	../tools/run/run.sh $(BUILD)/overlay_validate.elf

# alpha-test overlay (id=3) + 2-stage env-combine (id=8) kernels: bit-exact vs VM
# (incl. the discard kill mask for the alpha-test one). QEMU, uses glsl.c compiler.
atestrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) src/sg_prof.c $(GLSLCORE) test/atest_validate.c $(RVLDFLAGS) -o $(BUILD)/atest_validate.elf
	@$(RVSIZE) $(BUILD)/atest_validate.elf
atestrun: atestrv
	../tools/run/run.sh $(BUILD)/atest_validate.elf

# colour-mask shading early-out gate (Doom 3 stencil/shadow-volume passes): verify
# cmask==0 skips the fragment VM while depth-write still lands. QEMU, no glsl.c.
cmaskrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/cmask_validate.c $(RVLDFLAGS) -o $(BUILD)/cmask_validate.elf
	@$(RVSIZE) $(BUILD)/cmask_validate.elf
cmaskrun: cmaskrv
	../tools/run/run.sh $(BUILD)/cmask_validate.elf

# GL_EXT_depth_bounds_test: dst-depth-bounds reject culls shading + stencil fill.
dbrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/depthbounds_validate.c $(RVLDFLAGS) -o $(BUILD)/depthbounds_validate.elf
	@$(RVSIZE) $(BUILD)/depthbounds_validate.elf
dbrun: dbrv
	../tools/run/run.sh $(BUILD)/depthbounds_validate.elf

# Parallel-vertex range-split contract: every vertex owned by exactly one worker,
# swept over many (count, nworkers). Pure integer arithmetic -- host, no QEMU.
vsmt_ranges: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) -DSG_VS_RANGE_ONLY -DSGL_SIMT_LANES=$(SIMT_LANES) src/sg_vertex.c test/vsmt_ranges.c -o $(BUILD)/vsmt_ranges
	./$(BUILD)/vsmt_ranges

# Vertex dedupe equivalence gate: same indexed mesh drawn with the post-transform
# dedupe off and on, IN ONE PROCESS, compared byte for byte. QEMU.
vsdeduprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/vsdedup_validate.c $(RVLDFLAGS) -o $(BUILD)/vsdedup_validate.elf
	@$(RVSIZE) $(BUILD)/vsdedup_validate.elf
vsdeduprun: vsdeduprv
	../tools/run/run.sh $(BUILD)/vsdedup_validate.elf

# FrameBin equivalence gate: the SAME scene rendered immediate and deferred in
# ONE process, compared byte for byte. Replaces the whole-engine [fbhash] A/B for
# this question -- that one compares two QEMU runs whose frame content is
# wall-clock dependent, so it reports differences even between two runs of the
# identical binary. QEMU.
framebinrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/framebin_validate.c $(RVLDFLAGS) -o $(BUILD)/framebin_validate.elf
	@$(RVSIZE) $(BUILD)/framebin_validate.elf
framebinrun: framebinrv
	../tools/run/run.sh $(BUILD)/framebin_validate.elf

# Lazy/live varying setup: exact callback inputs, derivatives and framebuffer,
# plus alternating same-process short-span/occluded-triangle timings.
.PHONY: varysetuprv varysetuprun
varysetuprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/vary_setup_validate.c $(RVLDFLAGS) -o $(BUILD)/vary_setup_validate.elf
varysetuprun: varysetuprv
	../tools/run/run.sh $(BUILD)/vary_setup_validate.elf

.PHONY: geometryreuserv geometryreuserun
geometryreuserv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/geometry_reuse_validate.c $(RVLDFLAGS) -o $(BUILD)/geometry_reuse_validate.elf
geometryreuserun: geometryreuserv
	../tools/run/run.sh $(BUILD)/geometry_reuse_validate.elf

.PHONY: derivativeprunerv derivativeprunerun
derivativeprunerv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DIAK_DERIV_RASTER_BENCH -DIAK_USE_PRODUCTION_SAMPLER $(RT) $(RVGLCORE) test/iakern_gl4es_validate.c $(RVLDFLAGS) -o $(BUILD)/derivative_prune_validate.elf
derivativeprunerun: derivativeprunerv
	../tools/run/run.sh $(BUILD)/derivative_prune_validate.elf

.PHONY: batchgrouprv batchgrouprun mipgrouprv mipgrouprun stagegrouprv stagegrouprun
batchgrouprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/batch_group_validate.c $(RVLDFLAGS) -o $(BUILD)/batch_group_validate.elf
batchgrouprun: batchgrouprv
	../tools/run/run.sh $(BUILD)/batch_group_validate.elf
mipgrouprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DSGL_LIGHTING_AB_CLONES=1 -DIAK_MIP_GROUP_BENCH -DIAK_USE_PRODUCTION_SAMPLER $(RT) $(RVGLCORE) test/iakern_gl4es_validate.c $(RVLDFLAGS) -o $(BUILD)/mip_group_validate.elf
mipgrouprun: mipgrouprv
	../tools/run/run.sh $(BUILD)/mip_group_validate.elf
stagegrouprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DSGL_LIGHTING_AB_CLONES=1 -DIAK_MIP_GROUP_BENCH -DIAK_STAGE_BENCH -DIAK_USE_PRODUCTION_SAMPLER $(RT) $(RVGLCORE) test/iakern_gl4es_validate.c $(RVLDFLAGS) -o $(BUILD)/stage_group_validate.elf
stagegrouprun: stagegrouprv
	../tools/run/run.sh $(BUILD)/stage_group_validate.elf

.PHONY: samplegroupsrv samplegroupsrun
samplegroupsrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DSGL_LIGHTING_AB_CLONES=1 -DIAK_MIP_GROUP_BENCH -DIAK_STAGE_BENCH -DIAK_SAMPLE_GROUP_BENCH -DIAK_USE_PRODUCTION_SAMPLER $(RT) $(RVGLCORE) test/iakern_gl4es_validate.c $(RVLDFLAGS) -o $(BUILD)/sample_groups_validate.elf
samplegroupsrun: samplegroupsrv
	../tools/run/run.sh $(BUILD)/sample_groups_validate.elf

.PHONY: samplerreuserv samplerreuserun
samplerreuserv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DSGL_SAMPLER_REUSE_REFERENCE -c test/sampler_reuse_impl.c -o $(BUILD)/sampler_reference.o
	$(RVCC) $(RVCFLAGS) -c test/sampler_reuse_impl.c -o $(BUILD)/sampler_candidate.o
	$(RVCC) $(RVCFLAGS) $(RT) test/sampler_reuse_validate.c $(BUILD)/sampler_reference.o $(BUILD)/sampler_candidate.o $(RVLDFLAGS) -o $(BUILD)/sampler_reuse_validate.elf
samplerreuserun: samplerreuserv
	../tools/run/run.sh $(BUILD)/sampler_reuse_validate.elf

.PHONY: cubereuserv cubereuserun clearrv clearrun
clearrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/clear_validate.c $(RVLDFLAGS) -o $(BUILD)/clear_validate.elf
clearrun: clearrv
	../tools/run/run.sh $(BUILD)/clear_validate.elf
cubereuserv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/cube_reuse_validate.c $(RVLDFLAGS) -o $(BUILD)/cube_reuse_validate.elf
cubereuserun: cubereuserv
	../tools/run/run.sh $(BUILD)/cube_reuse_validate.elf

# C2 blend gate: real glBlendFunc/Equation/Color factors vs an independent
# GL-spec reference, across every factor + all three equations. QEMU.
blendrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/blend_validate.c $(RVLDFLAGS) -o $(BUILD)/blend_validate.elf
	@$(RVSIZE) $(BUILD)/blend_validate.elf
blendrun: blendrv
	../tools/run/run.sh $(BUILD)/blend_validate.elf

# #16 glPolygonOffset gate: coplanar decal wins/loses the depth test per the
# offset factor/units + enable. QEMU.
polyoffrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/polyoff_validate.c $(RVLDFLAGS) -o $(BUILD)/polyoff_validate.elf
	@$(RVSIZE) $(BUILD)/polyoff_validate.elf
polyoffrun: polyoffrv
	../tools/run/run.sh $(BUILD)/polyoff_validate.elf

# Host (x86) versions of the validation harnesses — fast, no QEMU. Same
# dual-mode sources as the *run targets above.
nearclipglhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/nearclip_gl.c -o $(BUILD)/nearclip_gl_host -lm
	./$(BUILD)/nearclip_gl_host
blendhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/blend_validate.c -o $(BUILD)/blend_validate_host -lm
	./$(BUILD)/blend_validate_host
polyoffhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/polyoff_validate.c -o $(BUILD)/polyoff_validate_host -lm
	./$(BUILD)/polyoff_validate_host

# SIMT vertex (T&L) gate: validate glsl_run_vertex_simt vs scalar oracle + measure.
vtxrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(GLSLCORE) src/sg_vertex.c test/vtx_validate.c $(RVLDFLAGS) -o $(BUILD)/vtx_validate.elf
	@$(RVSIZE) $(BUILD)/vtx_validate.elf
vtxrun: vtxrv
	../tools/run/run.sh $(BUILD)/vtx_validate.elf

rvvmath: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) test/rvv_math_test.c $(RVLDFLAGS) -o $(BUILD)/rvv_math_test.elf
	@$(RVSIZE) $(BUILD)/rvv_math_test.elf
rvvmathrun: rvvmath
	../tools/run/run.sh $(BUILD)/rvv_math_test.elf

.PHONY: maskanyrv maskanyrun
maskanyrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) test/mask_any_validate.c $(RVLDFLAGS) -o $(BUILD)/mask_any_validate.elf
	@$(RVSIZE) $(BUILD)/mask_any_validate.elf
maskanyrun: maskanyrv
	RVV_VLEN=$(RVV_VLEN) ../tools/run/run.sh $(BUILD)/mask_any_validate.elf

fbbenchrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/fb_2048_bench.c $(RVLDFLAGS) -o $(BUILD)/fb_2048_bench.elf
	@$(RVSIZE) $(BUILD)/fb_2048_bench.elf
fbbenchrun: fbbenchrv
	../tools/run/run.sh $(BUILD)/fb_2048_bench.elf

framebenchrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(GLSLCORE) test/frame_2048_bench.c $(RVLDFLAGS) -o $(BUILD)/frame_2048_bench.elf
	@$(RVSIZE) $(BUILD)/frame_2048_bench.elf
framebenchrun: framebenchrv
	../tools/run/run.sh $(BUILD)/frame_2048_bench.elf

$(FRAMEBENCH_TARGETS): framebench_%: | $(BUILD)
	$(RVCC) $(RVCFLAGS) -DFRAME_BENCH_MODE=\"$*\" $(RT) $(GLSLCORE) test/frame_2048_bench.c $(RVLDFLAGS) -o $(BUILD)/frame_2048_$*.elf
	@$(RVSIZE) $(BUILD)/frame_2048_$*.elf

$(FRAMEBENCH_RUN_TARGETS): framebench_%run: framebench_%
	../tools/run/run.sh $(BUILD)/frame_2048_$*.elf

glsltest: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/glsl_test.c -o $(BUILD)/glsl_test -lm
	./$(BUILD)/glsl_test

cubehost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/cube_host.c -o $(BUILD)/cube_host -lm
	./$(BUILD)/cube_host

compressedhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/compressed_host.c -o $(BUILD)/compressed_host -lm
	./$(BUILD)/compressed_host

fbohost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/fbo_caps_host.c -o $(BUILD)/fbo_caps_host -lm
	./$(BUILD)/fbo_caps_host

stencilhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/stencil_host.c -o $(BUILD)/stencil_host -lm
	./$(BUILD)/stencil_host

apihost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/api_surface_host.c -o $(BUILD)/api_surface_host -lm
	./$(BUILD)/api_surface_host

glsl_glhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/glsl_gl_host.c -o $(BUILD)/glsl_gl_host -lm
	./$(BUILD)/glsl_gl_host

glsl_glrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/glsl_gl_rv.c $(RVLDFLAGS) -o $(BUILD)/glsl_gl_rv.elf
	@$(RVSIZE) $(BUILD)/glsl_gl_rv.elf

glsl_glrun: glsl_glrv
	../tools/run/run.sh $(BUILD)/glsl_gl_rv.elf

$(BUILD):
	mkdir -p $(BUILD)

host: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/tri_host.c -o $(BUILD)/tri_host -lm
	./$(BUILD)/tri_host

# C3 near-plane clipper unit test (pure clip-space math, host, no QEMU).
nearclip: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) -DSG_CLIP_ONLY src/sg_vertex.c test/nearclip_validate.c -o $(BUILD)/nearclip -lm
	./$(BUILD)/nearclip

# C3 near-plane clip integration test: clip through the real pipeline equals
# directly rendering the pre-clipped polygon. QEMU.
nearcliprv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/nearclip_gl.c $(RVLDFLAGS) -o $(BUILD)/nearclip_gl.elf
	@$(RVSIZE) $(BUILD)/nearclip_gl.elf
nearcliprun: nearcliprv
	../tools/run/run.sh $(BUILD)/nearclip_gl.elf

rv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/tri_rv.c $(RVLDFLAGS) -o $(BUILD)/tri_rv.elf
	@$(RVSIZE) $(BUILD)/tri_rv.elf

glhost: | $(BUILD)
	$(HOST_CC) $(HOST_CFLAGS) $(GLCORE) test/gl_host.c -o $(BUILD)/gl_host -lm
	./$(BUILD)/gl_host

glrv: | $(BUILD)
	$(RVCC) $(RVCFLAGS) $(RT) $(RVGLCORE) test/gl_rv.c $(RVLDFLAGS) -o $(BUILD)/gl_rv.elf
	@$(RVSIZE) $(BUILD)/gl_rv.elf

run: rv
	../tools/run/run.sh $(BUILD)/tri_rv.elf

glrun: glrv
	../tools/run/run.sh $(BUILD)/gl_rv.elf

clean:
	rm -rf $(BUILD)
