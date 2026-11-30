/* Provider-independent GLES2 procedure table. No desktop GL imports. */
#include "sgl2_names.h"
#include "sgl_gl.h"
#include "gles_proc.h"

#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdio.h>
#  include <stdlib.h>
#  include <string.h>
#endif

/* gl4es forwards these GLES2 core calls without a NULL check. SoftGLES2
 * has no hint-dependent algorithms or multisample buffers. */
static void sgl2_hint(GLenum target, GLenum mode)
{
    (void)target;
    (void)mode;
}

static void sgl2_sample_coverage(GLfloat value, GLboolean invert)
{
    (void)value;
    (void)invert;
}

static void bridge_trace_impl(const char *name)
{
#if !defined(SGL_BAREMETAL)
    if (getenv("BRIDGE_TRACE")) fprintf(stderr, "[proc] %-26s -> impl\n", name);
#else
    (void)name;
#endif
}

static void bridge_trace_missing(const char *name)
{
    enum { MAX_MISSING_LOG = 64, MAX_PROC_NAME = 48 };
    static char seen[MAX_MISSING_LOG][MAX_PROC_NAME];
    static unsigned nseen;
    if (!name) return;
    for (unsigned i = 0; i < nseen; ++i)
        if (!strcmp(seen[i], name)) return;
    if (nseen < MAX_MISSING_LOG) {
        unsigned j = 0;
        for (; j + 1 < MAX_PROC_NAME && name[j]; ++j) seen[nseen][j] = name[j];
        seen[nseen][j] = 0;
        ++nseen;
    }
#if defined(SGL_BAREMETAL)
    printf("gl4es-bridge: unavailable %s\n", name);
#else
    if (getenv("BRIDGE_TRACE")) fprintf(stderr, "[proc] %-26s -> unavailable\n", name);
#endif
}

typedef void (*sgl_proc_fn)(void);
typedef struct { const char *name; sgl_proc_fn fn; } proc_entry;

/* The resolver ABI represents function addresses as data pointers.
 * Transfer their bits without a nonstandard C pointer conversion. */
_Static_assert(sizeof(sgl_proc_fn) == sizeof(void *), "GLES resolver pointer ABI");

/* identifiers here are rewritten to sgl2_* by sgl2_names.h; the name strings
 * are the real GLES2 names gl4es will ask for. */
static const proc_entry g_table[] = {
    { "glViewport",                 (sgl_proc_fn)glViewport },
    { "glClearColor",               (sgl_proc_fn)glClearColor },
    { "glClearDepthf",              (sgl_proc_fn)glClearDepthf },
    { "glClearStencil",             (sgl_proc_fn)glClearStencil },
    { "glClear",                    (sgl_proc_fn)glClear },
    { "glEnable",                   (sgl_proc_fn)glEnable },
    { "glDisable",                  (sgl_proc_fn)glDisable },
    { "glIsEnabled",                (sgl_proc_fn)glIsEnabled },
    { "glDepthFunc",                (sgl_proc_fn)glDepthFunc },
    { "glDepthMask",                (sgl_proc_fn)glDepthMask },
    { "glDepthRangef",              (sgl_proc_fn)glDepthRangef },
    { "glDepthBoundsEXT",           (sgl_proc_fn)glDepthBoundsEXT },
    { "glColorMask",                (sgl_proc_fn)glColorMask },
    { "glStencilFunc",              (sgl_proc_fn)glStencilFunc },
    { "glStencilFuncSeparate",      (sgl_proc_fn)glStencilFuncSeparate },
    { "glStencilMask",              (sgl_proc_fn)glStencilMask },
    { "glStencilMaskSeparate",      (sgl_proc_fn)glStencilMaskSeparate },
    { "glStencilOp",                (sgl_proc_fn)glStencilOp },
    { "glStencilOpSeparate",        (sgl_proc_fn)glStencilOpSeparate },
    { "glScissor",                  (sgl_proc_fn)glScissor },
    { "glPolygonOffset",            (sgl_proc_fn)glPolygonOffset },
    { "glBlendFunc",                (sgl_proc_fn)glBlendFunc },
    { "glBlendFuncSeparate",        (sgl_proc_fn)glBlendFuncSeparate },
    { "glBlendEquation",            (sgl_proc_fn)glBlendEquation },
    { "glBlendEquationSeparate",    (sgl_proc_fn)glBlendEquationSeparate },
    { "glBlendColor",               (sgl_proc_fn)glBlendColor },
    { "glCullFace",                 (sgl_proc_fn)glCullFace },
    { "glFrontFace",                (sgl_proc_fn)glFrontFace },
    { "glGetError",                 (sgl_proc_fn)glGetError },
    { "glGetString",                (sgl_proc_fn)glGetString },
    { "glGetIntegerv",              (sgl_proc_fn)glGetIntegerv },
    { "glGetFloatv",                (sgl_proc_fn)glGetFloatv },
    { "glGetBooleanv",              (sgl_proc_fn)glGetBooleanv },
    { "glHint",                     (sgl_proc_fn)sgl2_hint },
    { "glLineWidth",                (sgl_proc_fn)glLineWidth },
    { "glSampleCoverage",           (sgl_proc_fn)sgl2_sample_coverage },
    { "glGenBuffers",               (sgl_proc_fn)glGenBuffers },
    { "glDeleteBuffers",            (sgl_proc_fn)glDeleteBuffers },
    { "glIsBuffer",                 (sgl_proc_fn)glIsBuffer },
    { "glBindBuffer",               (sgl_proc_fn)glBindBuffer },
    { "glBufferData",               (sgl_proc_fn)glBufferData },
    { "glBufferSubData",            (sgl_proc_fn)glBufferSubData },
    { "glGetBufferParameteriv",     (sgl_proc_fn)glGetBufferParameteriv },
    { "glGenFramebuffers",          (sgl_proc_fn)glGenFramebuffers },
    { "glDeleteFramebuffers",       (sgl_proc_fn)glDeleteFramebuffers },
    { "glIsFramebuffer",            (sgl_proc_fn)glIsFramebuffer },
    { "glBindFramebuffer",          (sgl_proc_fn)glBindFramebuffer },
    { "glCheckFramebufferStatus",   (sgl_proc_fn)glCheckFramebufferStatus },
    { "glFramebufferTexture2D",     (sgl_proc_fn)glFramebufferTexture2D },
    { "glFramebufferRenderbuffer",  (sgl_proc_fn)glFramebufferRenderbuffer },
    { "glGetFramebufferAttachmentParameteriv", (sgl_proc_fn)glGetFramebufferAttachmentParameteriv },
    { "glGenRenderbuffers",         (sgl_proc_fn)glGenRenderbuffers },
    { "glDeleteRenderbuffers",      (sgl_proc_fn)glDeleteRenderbuffers },
    { "glIsRenderbuffer",           (sgl_proc_fn)glIsRenderbuffer },
    { "glBindRenderbuffer",         (sgl_proc_fn)glBindRenderbuffer },
    { "glRenderbufferStorage",      (sgl_proc_fn)glRenderbufferStorage },
    { "glGetRenderbufferParameteriv", (sgl_proc_fn)glGetRenderbufferParameteriv },
    { "glEnableVertexAttribArray",  (sgl_proc_fn)glEnableVertexAttribArray },
    { "glDisableVertexAttribArray", (sgl_proc_fn)glDisableVertexAttribArray },
    { "glVertexAttribPointer",      (sgl_proc_fn)glVertexAttribPointer },
    { "glVertexAttrib1f",           (sgl_proc_fn)glVertexAttrib1f },
    { "glVertexAttrib2f",           (sgl_proc_fn)glVertexAttrib2f },
    { "glVertexAttrib3f",           (sgl_proc_fn)glVertexAttrib3f },
    { "glVertexAttrib4f",           (sgl_proc_fn)glVertexAttrib4f },
    { "glVertexAttrib1fv",          (sgl_proc_fn)glVertexAttrib1fv },
    { "glVertexAttrib2fv",          (sgl_proc_fn)glVertexAttrib2fv },
    { "glVertexAttrib3fv",          (sgl_proc_fn)glVertexAttrib3fv },
    { "glVertexAttrib4fv",          (sgl_proc_fn)glVertexAttrib4fv },
    { "glGenTextures",              (sgl_proc_fn)glGenTextures },
    { "glDeleteTextures",           (sgl_proc_fn)glDeleteTextures },
    { "glIsTexture",                (sgl_proc_fn)glIsTexture },
    { "glActiveTexture",            (sgl_proc_fn)glActiveTexture },
    { "glBindTexture",              (sgl_proc_fn)glBindTexture },
    { "glTexParameteri",            (sgl_proc_fn)glTexParameteri },
    { "glTexParameterf",            (sgl_proc_fn)glTexParameterf },
    { "glTexParameteriv",           (sgl_proc_fn)glTexParameteriv },
    { "glTexParameterfv",           (sgl_proc_fn)glTexParameterfv },
    { "glGetTexParameteriv",        (sgl_proc_fn)glGetTexParameteriv },
    { "glGetTexParameterfv",        (sgl_proc_fn)glGetTexParameterfv },
    { "glPixelStorei",              (sgl_proc_fn)glPixelStorei },
    { "glTexImage2D",               (sgl_proc_fn)glTexImage2D },
    { "glTexSubImage2D",            (sgl_proc_fn)glTexSubImage2D },
    { "glCompressedTexImage2D",     (sgl_proc_fn)glCompressedTexImage2D },
    { "glCompressedTexSubImage2D",  (sgl_proc_fn)glCompressedTexSubImage2D },
    { "glCopyTexImage2D",           (sgl_proc_fn)glCopyTexImage2D },
    { "glCopyTexSubImage2D",        (sgl_proc_fn)glCopyTexSubImage2D },
    { "glGenerateMipmap",           (sgl_proc_fn)glGenerateMipmap },
    { "glReadPixels",               (sgl_proc_fn)glReadPixels },
    { "glCreateShader",             (sgl_proc_fn)glCreateShader },
    { "glDeleteShader",             (sgl_proc_fn)glDeleteShader },
    { "glIsShader",                 (sgl_proc_fn)glIsShader },
    { "glShaderSource",             (sgl_proc_fn)glShaderSource },
    { "glCompileShader",            (sgl_proc_fn)glCompileShader },
    { "glGetShaderiv",              (sgl_proc_fn)glGetShaderiv },
    { "glGetShaderInfoLog",         (sgl_proc_fn)glGetShaderInfoLog },
    { "glGetShaderSource",          (sgl_proc_fn)glGetShaderSource },
    { "glGetShaderPrecisionFormat", (sgl_proc_fn)glGetShaderPrecisionFormat },
    { "glReleaseShaderCompiler",    (sgl_proc_fn)glReleaseShaderCompiler },
    { "glShaderBinary",             (sgl_proc_fn)glShaderBinary },
    { "glCreateProgram",            (sgl_proc_fn)glCreateProgram },
    { "glDeleteProgram",            (sgl_proc_fn)glDeleteProgram },
    { "glIsProgram",                (sgl_proc_fn)glIsProgram },
    { "glAttachShader",             (sgl_proc_fn)glAttachShader },
    { "glDetachShader",             (sgl_proc_fn)glDetachShader },
    { "glLinkProgram",              (sgl_proc_fn)glLinkProgram },
    { "glValidateProgram",          (sgl_proc_fn)glValidateProgram },
    { "glGetProgramiv",             (sgl_proc_fn)glGetProgramiv },
    { "glGetProgramInfoLog",        (sgl_proc_fn)glGetProgramInfoLog },
    { "glGetAttachedShaders",       (sgl_proc_fn)glGetAttachedShaders },
    { "glGetActiveAttrib",          (sgl_proc_fn)glGetActiveAttrib },
    { "glGetActiveUniform",         (sgl_proc_fn)glGetActiveUniform },
    { "glUseProgram",               (sgl_proc_fn)glUseProgram },
    { "glBindAttribLocation",       (sgl_proc_fn)glBindAttribLocation },
    { "glGetAttribLocation",        (sgl_proc_fn)glGetAttribLocation },
    { "glGetUniformLocation",       (sgl_proc_fn)glGetUniformLocation },
    { "glUniform1i",                (sgl_proc_fn)glUniform1i },
    { "glUniform1f",                (sgl_proc_fn)glUniform1f },
    { "glUniform2f",                (sgl_proc_fn)glUniform2f },
    { "glUniform3f",                (sgl_proc_fn)glUniform3f },
    { "glUniform1iv",               (sgl_proc_fn)glUniform1iv },
    { "glUniform1fv",               (sgl_proc_fn)glUniform1fv },
    { "glUniform2iv",               (sgl_proc_fn)glUniform2iv },
    { "glUniform2fv",               (sgl_proc_fn)glUniform2fv },
    { "glUniform3iv",               (sgl_proc_fn)glUniform3iv },
    { "glUniform3fv",               (sgl_proc_fn)glUniform3fv },
    { "glUniform4f",                (sgl_proc_fn)glUniform4f },
    { "glUniform2i",                (sgl_proc_fn)glUniform2i },
    { "glUniform3i",                (sgl_proc_fn)glUniform3i },
    { "glUniform4i",                (sgl_proc_fn)glUniform4i },
    { "glUniform4iv",               (sgl_proc_fn)glUniform4iv },
    { "glUniform4fv",               (sgl_proc_fn)glUniform4fv },
    { "glUniformMatrix4fv",         (sgl_proc_fn)glUniformMatrix4fv },
    { "glUniformMatrix2fv",         (sgl_proc_fn)glUniformMatrix2fv },
    { "glUniformMatrix3fv",         (sgl_proc_fn)glUniformMatrix3fv },
    { "glDrawArrays",               (sgl_proc_fn)glDrawArrays },
    { "glDrawElements",             (sgl_proc_fn)glDrawElements },
    { "glFlush",                    (sgl_proc_fn)glFlush },
    { "glFinish",                   (sgl_proc_fn)glFinish },
};

void *sgl2_getprocaddress(const char *name)
{
    if (!name) return NULL;
    for (unsigned i = 0; i < sizeof(g_table) / sizeof(g_table[0]); ++i) {
        if (!strcmp(name, g_table[i].name)) {
            void *address;
            memcpy(&address, &g_table[i].fn, sizeof(address));
            bridge_trace_impl(name);
            return address;
        }
    }
    bridge_trace_missing(name);
    return NULL;
}
