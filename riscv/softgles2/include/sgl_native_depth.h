#ifndef SGL_NATIVE_DEPTH_H
#define SGL_NATIVE_DEPTH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sgl_native_depth_program sgl_native_depth_program;

typedef struct {
    const void *vertices;
    size_t vertex_bytes;
    size_t stride;
    size_t xyz;
    int vertex_count;
    const int *indices;
    size_t index_bytes;
    int index_count;
    float mvp[16];
} sgl_native_depth_packet;

/* Position-only depth program: gl_Position = MVP * vec4(xyz, 1). */
sgl_native_depth_program *sgl_native_depth_create(void);
void sgl_native_depth_destroy(sgl_native_depth_program *program);

/* Zero means rejected before triangles are queued. One means the draw was
 * consumed and must not be repeated through gl4es. */
int sgl_native_depth_draw(sgl_native_depth_program *program,
                          const sgl_native_depth_packet *packet);

#ifdef __cplusplus
}
#endif

#endif
