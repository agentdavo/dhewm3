# SoftGLES2 source inventory. The bare-metal CMake target reads the src/ paths here.
SGL_RASTER_SOURCES := src/sg_state.c src/sg_raster.c

SGL_GLSL_SOURCES := src/glsl.c \
    src/glsl_simt.c \
    src/sg_kernels.c

SGL_ASM_SOURCES := src/sg_asm_bilinear.S

SGL_PIPELINE_SOURCES := src/sg_vertex.c \
    src/sg_framebin.c \
    src/sg_prof.c \
    src/sg_texture.c \
    src/sg_draw.c \
    src/bm_depth_fill.c

SGL_OVERLAY_SOURCES :=
SGL_PROFILE_SOURCES :=

# C backend used by the bridge and SDL smoke builds.
SGL_SOURCES := $(SGL_RASTER_SOURCES) $(SGL_GLSL_SOURCES) $(SGL_PIPELINE_SOURCES) \
    $(SGL_OVERLAY_SOURCES)
