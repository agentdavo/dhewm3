#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#  define FBO_ERROR(...) printf(__VA_ARGS__)
#  define FBO_TEST_ENTRY kmain
#else
#  include <stdio.h>
#  include <string.h>
#  define FBO_ERROR(...) fprintf(stderr, __VA_ARGS__)
#  define FBO_TEST_ENTRY main
#endif
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"

static int fail(const char *msg)
{
    FBO_ERROR("fbo_caps_host: FAIL: %s glerr=0x%04x\n", msg, glGetError());
    return 1;
}

static int expect_u8(const char *msg, unsigned got, unsigned want)
{
    if (got != want) {
        FBO_ERROR("fbo_caps_host: FAIL: %s got=%u want=%u\n", msg, got, want);
        return 1;
    }
    return 0;
}

static GLuint make_shader(GLenum stage, const char *source)
{
    GLuint shader = glCreateShader(stage);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint compiled;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled) return shader;
    glDeleteShader(shader);
    return 0;
}

static GLuint make_program(const char *fragment_source)
{
    GLuint vs = make_shader(GL_VERTEX_SHADER,
        "attribute vec2 aPosition; uniform float uZ;\n"
        "void main() { gl_Position = vec4(aPosition, uZ, 1.0); }\n");
    GLuint fs = make_shader(GL_FRAGMENT_SHADER, fragment_source);
    GLuint program = glCreateProgram();
    glBindAttribLocation(program, 0, "aPosition");
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked) return program;
    glDeleteProgram(program);
    return 0;
}

static int check_depth_value(GLint x, GLint y, GLfloat expected)
{
    GLfloat value = -1.f;
    glReadPixels(x, y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &value);
    if (glGetError() != GL_NO_ERROR || value != expected) {
        FBO_ERROR("fbo_caps_host: FAIL depth at (%d,%d) got=%f expected=%f\n", x, y, value, expected);
        return 1;
    }
    return 0;
}

static int check_depth_sampling(GLuint color_fbo, GLuint depth_tex)
{
    GLuint program = make_program(
        "precision mediump float; uniform sampler2D uDepth; uniform vec2 uUV;\n"
        "void main() { gl_FragColor = texture2D(uDepth, uUV); }\n");
    if (!program) return fail("link depth sampling program");
    glUseProgram(program);
    glBindFramebuffer(GL_FRAMEBUFFER, color_fbo);
    glBindTexture(GL_TEXTURE_2D, depth_tex);
    glDisable(GL_DEPTH_TEST);
    glViewport(0, 0, 4, 4);
    glUniform1i(glGetUniformLocation(program, "uDepth"), 0);
    const GLint uv = glGetUniformLocation(program, "uUV");
    const GLfloat coords[][2] = {{.25f, .25f}, {.25f, .75f}, {.5f, .5f}};
    const int expected[] = {64, 255, 175};
    for (int i = 0; i < 3; ++i) {
        GLenum filter = i == 2 ? GL_LINEAR : GL_NEAREST;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
        glUniform2f(uv, coords[i][0], coords[i][1]);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
        unsigned char rgba[4] = {0};
        glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        int r = rgba[0];
        if (glGetError() != GL_NO_ERROR || r < expected[i] - 1 || r > expected[i] + 1 ||
            rgba[1] != rgba[0] || rgba[2] != rgba[0] || rgba[3] != 255)
            return fail("depth sampling orientation or filtering");
    }
    glUseProgram(0);
    glDeleteProgram(program);
    return 0;
}

static int check_immediate_depth_update(GLuint depth_program)
{
    int framebin = sgl_framebin_enabled;
    int hiz = sgl_hiz_enabled;
    sgl_framebin_enabled = 0;
    sgl_hiz_enabled = 1;
    glViewport(0, 0, 2, 2);
    glClearDepthf(0.f);
    glClear(GL_DEPTH_BUFFER_BIT);  /* Seeds the whole Hi-Z tile with near depth. */
    const uint16_t far_depth = UINT16_MAX;
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &far_depth);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(depth_program);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    int result = check_depth_value(0, 0, .5f) || check_depth_value(0, 1, 0.f);
    glDisable(GL_DEPTH_TEST);
    sgl_framebin_enabled = framebin;
    sgl_hiz_enabled = hiz;
    return result;
}

static int check_depth_texture_attachment(GLuint color_fbo, GLuint color_tex, GLuint depth_program)
{
    GLuint fbo[2], textures[2];
    glGenFramebuffers(2, fbo);
    glGenTextures(2, textures);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[0], 1);
    if (glGetError() != GL_INVALID_VALUE) return fail("nonzero depth attachment level");
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[0], 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT)
        return fail("undefined depth texture attachment");
    const uint16_t data[] = {0, 0, 65535, 65535};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, 2, 2, 0, GL_DEPTH_COMPONENT,
                 GL_UNSIGNED_SHORT, data);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("depth-only texture complete");
    if (check_depth_value(0, 0, 0.f) || check_depth_value(0, 1, 1.f)) return 1;

    GLint param = -1;
    static const GLenum color_bits[] = {GL_RED_BITS, GL_GREEN_BITS, GL_BLUE_BITS, GL_ALPHA_BITS};
    for (size_t i = 0; i < sizeof color_bits / sizeof color_bits[0]; ++i) {
        glGetIntegerv(color_bits[i], &param);
        if (param != 0) return fail("depth-only attachment reports no color bits");
    }
    glGetIntegerv(GL_DEPTH_BITS, &param);
    if (param <= 0) return fail("depth texture attachment reports depth bits");
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_BYTE, data);
    if (glGetError() != GL_INVALID_OPERATION || check_depth_value(0, 0, 0.f))
        return fail("invalid depth upload preserved the attachment");
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &param);
    if (param != GL_TEXTURE) return fail("depth texture attachment type");
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &param);
    if (param != (GLint)textures[0]) return fail("depth texture attachment name");
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                          GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL, &param);
    if (param != 0) return fail("depth texture attachment level");
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                          GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE, &param);
    if (param != 0) return fail("2D depth texture attachment cube face");
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS)
        return fail("depth texture dimensions checked against color");
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);

    glViewport(0, 0, 2, 2);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 1, 1);
    glClearDepthf(.25f);
    glClear(GL_DEPTH_BUFFER_BIT);
    const uint32_t max_depth = UINT32_MAX;
    glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 0, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, &max_depth);
    if (check_depth_value(1, 0, 1.f)) return 1;
    glScissor(1, 0, 1, 1);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(depth_program);
    glUniform1f(glGetUniformLocation(depth_program, "uZ"), 0.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glDisable(GL_SCISSOR_TEST);
    if (check_depth_value(0, 0, .25f) || check_depth_value(1, 0, .5f) || check_depth_value(0, 1, 1.f))
        return 1;

    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 2, 2);
    if (glGetError() != GL_INVALID_OPERATION) return fail("depth texture copy feedback");
    glBindTexture(GL_TEXTURE_2D, textures[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, 2, 2, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, NULL);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 2, 2);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[1], 0);
    if (check_depth_value(0, 0, .25f) || check_depth_value(0, 1, 1.f)) return 1;
    if (check_depth_sampling(color_fbo, textures[0])) return 1;

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    if (check_immediate_depth_update(depth_program)) return fail("attached upload invalidates Hi-Z");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, textures[0], 0);
    if (check_depth_value(0, 0, .5f)) return 1;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT)
        return fail("redefined color image is invalid as depth");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT)
        return fail("rebound FBO sees redefined image format");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, 4, 4, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, NULL);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || check_depth_value(3, 3, 0.f))
        return fail("redefined depth storage updated bound framebuffer");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || check_depth_value(3, 3, 0.f))
        return fail("rebound FBO sees new depth storage and size");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glDeleteTextures(1, &textures[0]);
    if (glIsTexture(textures[0]) || glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT)
        return fail("deleted depth texture detached from current framebuffer");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || check_depth_value(3, 3, 0.f))
        return fail("deleted depth texture survived in unbound framebuffer");
    GLuint rb;
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 1, 1);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb);
    if (check_depth_value(0, 0, 1.f)) return 1;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &param);
    if (param != GL_RENDERBUFFER) return fail("renderbuffer replaced depth texture");

    glBindFramebuffer(GL_FRAMEBUFFER, color_fbo);
    glBindTexture(GL_TEXTURE_2D, color_tex);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(1, &textures[1]);
    glDeleteRenderbuffers(1, &rb);
    return glGetError() == GL_NO_ERROR ? 0 : fail("depth texture attachment left an error");
}

static int check_optional_attachments(GLuint color_fbo, GLuint color_tex)
{
    static const GLfloat vertices[] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
    GLuint program = make_program(
        "precision mediump float;\n"
        "uniform float uKill;\n"
        "void main() { if (uKill > 0.5) discard; gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n");
    if (!program) return fail("link optional-attachment program");
    glUseProgram(program);
    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, 4, 4);

    /* Depth testing and writes are ignored when there is no depth attachment. */
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_NEVER);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    unsigned char rgba[4] = {0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    if (glGetError() != GL_NO_ERROR || rgba[0] != 255 || rgba[2] != 0)
        return fail("color-only draw must pass depth test");

    GLuint fbo, depth, stencil;
    glGenFramebuffers(1, &fbo);
    if (glIsFramebuffer(fbo)) return fail("generated framebuffer is not yet created");
    glGenRenderbuffers(1, &depth);
    glGenRenderbuffers(1, &stencil);
    if (glIsRenderbuffer(depth)) return fail("generated renderbuffer is not yet created");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glBindRenderbuffer(GL_RENDERBUFFER, depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 4, 4);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("depth-only complete");
    glClearDepthf(1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDepthFunc(GL_LESS);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glUniform1f(glGetUniformLocation(program, "uZ"), -.5f);
    glUniform1f(glGetUniformLocation(program, "uKill"), 1.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    GLfloat z = -1.f;
    glReadPixels(1, 1, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &z);
    if (glGetError() != GL_NO_ERROR || z != .5f)
        return fail("depth-only draw or discard failed");
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    if (glGetError() != GL_INVALID_OPERATION) return fail("color read from depth-only framebuffer");

    glBindRenderbuffer(GL_RENDERBUFFER, stencil);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_STENCIL_INDEX8, 4, 4);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, stencil);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("stencil-only complete");
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDepthFunc(GL_NEVER);
    glEnable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glStencilFunc(GL_ALWAYS, 2, 0xff);
    glUniform1f(glGetUniformLocation(program, "uKill"), 0.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glStencilFunc(GL_ALWAYS, 3, 0xff);
    glUniform1f(glGetUniformLocation(program, "uKill"), 1.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, color_fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, stencil);
    glDeleteRenderbuffers(1, &stencil);
    if (glIsRenderbuffer(stencil)) return fail("deleted renderbuffer still has a public name");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("deleted renderbuffer lost from unbound framebuffer");
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilFunc(GL_EQUAL, 2, 0xff);
    glUniform1f(glGetUniformLocation(program, "uKill"), 0.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    if (glGetError() != GL_NO_ERROR || rgba[0] != 255 || rgba[2] != 0)
        return fail("stencil-only draw or discard failed");
    glBindFramebuffer(GL_FRAMEBUFFER, color_fbo);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &depth);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    if (check_depth_texture_attachment(color_fbo, color_tex, program)) return 1;
    glDisableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDeleteBuffers(1, &buffer);
    glUseProgram(0);
    glDeleteProgram(program);
    return glGetError() == GL_NO_ERROR ? 0 : fail("optional attachments left an error");
}

int FBO_TEST_ENTRY(void)
{
    sgl_framebuffer *fb = sgl_fb_create(4, 4);
    if (!fb) return fail("fb alloc");
    sglMakeCurrent(fb);
    GLint v = -1;
    glGetIntegerv(GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, &v);
    if (v != 0) return fail("vertex texture units should be zero");
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT, &v);
    if (v != GL_RGBA) return fail("read format query");
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &v);
    if (v != GL_UNSIGNED_BYTE) return fail("read type query");

    glClearColor(1.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("color-only FBO incomplete");

    glClearColor(0.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    unsigned char px[4];
    memset(px, 0, sizeof(px));
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("fbo blue r", px[0], 0)) return 1;
    if (expect_u8("fbo blue b", px[2], 255)) return 1;
    if (check_optional_attachments(fbo, tex)) return 1;

    GLuint depth;
    glGenRenderbuffers(1, &depth);
    glBindRenderbuffer(GL_RENDERBUFFER, depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 2, 2);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS)
        return fail("mismatched depth size");
    glClear(GL_COLOR_BUFFER_BIT);
    if (glGetError() != GL_INVALID_FRAMEBUFFER_OPERATION) return fail("incomplete clear error");
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("texture resize did not update the FBO");
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("resized fbo blue b", px[2], 255)) return 1;
    GLuint saved_fbo;
    glGenFramebuffers(1, &saved_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, saved_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glDeleteTextures(1, &tex);
    if (glIsTexture(tex) || glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("texture deletion did not detach color");
    glBindFramebuffer(GL_FRAMEBUFFER, saved_fbo);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("deleted texture lost from unbound framebuffer");
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("deleted texture backing survived", px[2], 255)) return 1;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glDeleteRenderbuffers(1, &depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT)
        return fail("renderbuffer deletion did not detach depth");

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteFramebuffers(1, &saved_fbo);
    memset(px, 0, sizeof(px));
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("default stayed red r", px[0], 255)) return 1;
    if (expect_u8("default stayed red b", px[2], 0)) return 1;

    GLenum err = glGetError();
    sgl_fb_destroy(fb);
    if (err != GL_NO_ERROR) {
        FBO_ERROR("fbo_caps_host: FAIL: final glerr=0x%04x\n", err);
        return 1;
    }
    printf("fbo_caps_host: ok\n");
    return 0;
}
