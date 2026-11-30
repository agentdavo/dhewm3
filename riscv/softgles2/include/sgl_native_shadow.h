#ifndef SOFTGLES2_NATIVE_SHADOW_H
#define SOFTGLES2_NATIVE_SHADOW_H

#include "sgl_gl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sgl_native_shadow_program sgl_native_shadow_program;

sgl_native_shadow_program *sgl_native_shadow_create(void);
void sgl_native_shadow_destroy(sgl_native_shadow_program *program);

/* Borrow a readable, bounded vertex-buffer span through immediate submission. */
const void *sgl_native_shadow_buffer_bytes(GLuint buffer, size_t offset, size_t bytes);

/* Submit an already-extruded stencil volume with no shader coverage effects.
 * The caller owns readable XYZW and signed index spans until return and must
 * set the effective framebuffer, viewport, scissor, and depth/stencil state.
 * A zero return rejects without queuing a draw. One consumes the draw and
 * preserves the normal GLES error reporting for failures during submission. */
int sgl_native_shadow_draw(sgl_native_shadow_program *program, const float *xyzw,
    GLsizei vertex_count, const int *indices, GLsizei index_count, const float mvp[16]);

#ifdef __cplusplus
}
#endif

#endif
