/*
 * dos_gl.h — the dOS surface functions the SDL3 "dos" video driver calls.
 *
 * Implemented by the payload. The SDL driver forwards calls through this ABI.
 *
 * Naming convention:
 *   DOS_*  = static SDL video-driver callbacks inside SDL_dosvideo.c.
 *   dos_*  = this C ABI boundary, implemented by the payload.
 */
#ifndef DOS_GL_H
#define DOS_GL_H

#ifdef __cplusplus
extern "C" {
#endif

/* GL entry points and pending work belong to the payload renderer. */
void *dos_gl_get_proc_address(const char *name);
void  dos_gl_flush(void);
/* Bind the context owner's softgles2 framebuffer to the payload renderer. */
struct sgl_framebuffer;
void  dos_gl_bind_framebuffer(struct sgl_framebuffer *surface);

/* GL context lifecycle. dos_gl_create_context creates a softgles2 framebuffer
 * of (w,h), makes it the current render surface, and returns
 * an opaque context token (non-NULL on success). It leaves the context current.
 * SDL assumes creation makes the context current. */
void *dos_gl_create_context(int w, int h);
int   dos_gl_make_current(void *ctx);       /* 0 ok; NULL = release (no-op) */

/* Supersampling factor (1..4). Call before dos_gl_create_context. When >1 the
 * (w,h) passed to create_context is treated as the supersampled render size and
 * the scanout is downsampled to (w/s, h/s) at present. Defaults to BM_SSAA. */
void  dos_gl_set_ssaa(int s);
/* Main frame's bottom-left viewport; reduced crops expand to the scanout. */
void  dos_gl_set_render_crop(int width, int height);
void  dos_gl_destroy_context(void *ctx);

/* Present the current GL surface: scan it out to the virtio-gpu device. Capture
 * is host-side via the QEMU monitor `screendump`. 0 on success. */
int   dos_gl_present(void *ctx);

/* Software (non-GL) blit straight to the dOS framebuffer sink.
 * rects is numrects quadruples of (x,y,w,h) ints, or NULL for full surface.
 * pixels is XRGB8888, pitch in bytes. 0 on success. */
int   dos_fb_blit(const void *pixels, int pitch, int w, int h,
                  const int *rects, int numrects);

/* Framebuffer geometry for VideoInit's SDL_AddBasicVideoDisplay. */
void  dos_fb_get_size(int *w, int *h);

#ifdef __cplusplus
}
#endif

#endif /* DOS_GL_H */
