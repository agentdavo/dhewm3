#ifndef SOFTGLES2_DIRECT_H
#define SOFTGLES2_DIRECT_H

#include <stddef.h>
#include <stdint.h>
#include "sgl_gl.h"
#include "sgl_native_arb2.h"
#include "sgl_native_depth.h"
#include "sgl_native_shadow.h"
#include "sgl_native_texture.h"
#include "sgl_native_mvp.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *ptr;
    GLsizei stride;
    GLenum type;
    uint8_t size;
    uint8_t normalized;
    uint8_t enabled;
} sgl_direct_attrib;

typedef struct {
    GLuint program;
    GLenum mode;
    const sgl_direct_attrib *attribs;
    int attrib_count;
    const GLuint *textures;   /* Native SoftGLES2 texture IDs per unit, or NULL. */
    int texture_count;
    const int *indices;
    GLsizei index_count;
    GLsizei vertex_count;
} sgl_direct_draw_packet;

/* Game-agnostic direct submission into SoftGLES2, bypassing gl4es state
 * translation and client-shadow copies. Returns 1 if submitted, 0 if rejected. */
int sgl_direct_draw_indexed(const sgl_direct_draw_packet *packet);

#ifdef __cplusplus
}
#endif

#endif
