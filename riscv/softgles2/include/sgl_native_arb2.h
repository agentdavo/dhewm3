#ifndef SGL_NATIVE_ARB2_H
#define SGL_NATIVE_ARB2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sgl_native_arb2_program sgl_native_arb2_program;

typedef struct {
    const void *vertices;
    size_t vertex_bytes;
    size_t stride;
    size_t xyz, st, tangent_s, tangent_t, normal, rgba8;
    int vertex_count;
    const int *indices;
    size_t index_bytes;
    int index_count;
} sgl_native_arb2_geometry;

typedef struct {
    float mvp[16];            /* Column-major, as supplied to the existing GLES program. */
    float vertex_env[14][4]; /* Slots 4 through 17. */
    float fragment_env0[4];
    float fragment_env1[4];
    float fragment_env21[4];
} sgl_native_arb2_uniforms;

typedef struct {
    sgl_native_arb2_geometry geometry;
    sgl_native_arb2_uniforms uniforms;
    uint32_t texture[7];     /* Native SoftGLES2 object IDs: cube 0 and 2D 1â€“6. */
} sgl_native_arb2_packet;

/* Compile only the captured stock interaction program. */
sgl_native_arb2_program *sgl_native_arb2_create(void);
void sgl_native_arb2_destroy(sgl_native_arb2_program *program);

/* Submit complete GL_TRIANGLES with current framebuffer and fixed-function
 * state. Zero means rejected before submission, so the caller may fall back.
 * Once accepted, errors follow the existing SoftGLES2 error path. The packet
 * and its vertex/index storage may be reused after this call. */
int sgl_native_arb2_draw(sgl_native_arb2_program *program,
                         const sgl_native_arb2_packet *packet);

#ifdef __cplusplus
}
#endif

#endif
