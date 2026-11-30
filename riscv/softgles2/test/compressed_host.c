#include <stdint.h>
#include <stdio.h>
#include "sgl.h"
#include "sgl_gl.h"

static int check_px(const char *label, uint32_t got, uint32_t want)
{
    if (got == want) return 0;
    printf("compressed_host: %s got=0x%08X want=0x%08X\n", label, got, want);
    return 1;
}

int main(void)
{
    sgl_framebuffer *fb = sgl_fb_create(4, 4);
    if (!fb) return 2;
    sglMakeCurrent(fb);

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    GLint nfmt = 0;
    GLint fmts[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &nfmt);
    glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS, fmts);
    if (nfmt != 4 || fmts[0] != GL_COMPRESSED_RGB_S3TC_DXT1_EXT) {
        printf("compressed_host: compressed format query failed n=%d first=0x%04X\n", nfmt, fmts[0]);
        return 1;
    }

    /* DXT1: color0=red 565, color1=green 565, all indices 0 => solid red. */
    const uint8_t red_dxt1[8] = { 0x00, 0xF8, 0xE0, 0x07, 0x00, 0x00, 0x00, 0x00 };
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                           4, 4, 0, sizeof(red_dxt1), red_dxt1);
    if (glGetError() != GL_NO_ERROR) {
        printf("compressed_host: upload error\n");
        return 1;
    }

    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT) {
        printf("compressed_host: compressed image accepted as a render target\n");
        return 1;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);

    const GLchar *vs = "#version 100\nattribute vec4 p; void main() { gl_Position = p; }";
    const GLchar *fs = "#version 100\nprecision mediump float; uniform sampler2D t; "
                       "void main() { gl_FragColor = texture2D(t, vec2(0.5)); }";
    GLuint vertex = glCreateShader(GL_VERTEX_SHADER), fragment = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint program = glCreateProgram();
    glShaderSource(vertex, 1, &vs, NULL);
    glCompileShader(vertex);
    glAttachShader(program, vertex);
    glShaderSource(fragment, 1, &fs, NULL);
    glCompileShader(fragment);
    glAttachShader(program, fragment);
    glBindAttribLocation(program, 0, "p");
    glLinkProgram(program);
    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) return 1;
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "t"), 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const GLfloat vertices[] = { -1.f, -1.f, 3.f, -1.f, -1.f, 3.f };
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, vertices);
    glEnableVertexAttribArray(0);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    uint8_t px[4] = {0, 0, 0, 0};
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    uint32_t got = (uint32_t)px[0] | ((uint32_t)px[1] << 8) | ((uint32_t)px[2] << 16) | ((uint32_t)px[3] << 24);
    int fail = check_px("solid red DXT1", got, 0xFF0000FFu);
    GLenum err = glGetError();
    printf("compressed_host: %s glGetError=0x%04X\n", !fail && err == GL_NO_ERROR ? "ok" : "fail", err);
    glDeleteProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    glDeleteTextures(1, &tex);
    sgl_fb_destroy(fb);
    return (!fail && err == GL_NO_ERROR) ? 0 : 1;
}
