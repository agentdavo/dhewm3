#ifndef SGL_GLES_PROC_H
#define SGL_GLES_PROC_H

#ifdef __cplusplus
extern "C" {
#endif

/* Core GLES resolver. Unknown names return NULL. */
void *sgl2_getprocaddress(const char *name);

#ifdef __cplusplus
}
#endif

#endif
