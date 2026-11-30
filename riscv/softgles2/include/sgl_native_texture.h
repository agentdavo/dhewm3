#ifndef SOFTGLES2_NATIVE_TEXTURE_H
#define SOFTGLES2_NATIVE_TEXTURE_H

#include "sgl_gl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    GLenum min_filter, mag_filter;
    GLenum wrap_s, wrap_t;
    float anisotropy;
} sgl_native_sampler;

/* Owns an ordinary SoftGLES2 texture name usable by direct draw packets.
 * Allocation, upload and sampler changes leave the active unit and its
 * bindings alone. Destroy uses normal deferred-draw and attachment lifetime. */
GLuint sgl_native_texture_create(GLenum target);
void sgl_native_texture_destroy(GLuint texture);

/* Target is GL_TEXTURE_2D or a cube face. Source is RGBA8 with explicit byte
 * pitch and extent. GL_RGB/GL_RGB8 storage forces opaque alpha. */
int sgl_native_texture_upload_rgba8(GLuint texture, GLenum target, GLint level,
    GLenum internalformat, GLsizei w, GLsizei h, const void *pixels,
    size_t row_bytes, size_t bytes);
int sgl_native_texture_set_sampler(GLuint texture, const sgl_native_sampler *sampler);

#ifdef __cplusplus
}
#endif

#endif
