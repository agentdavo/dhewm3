#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#  define API_ERROR(...) printf(__VA_ARGS__)
#  define API_TEST_ENTRY kmain
#else
#  include <stdio.h>
#  include <string.h>
#  define API_ERROR(...) fprintf(stderr, __VA_ARGS__)
#  define API_TEST_ENTRY main
#endif
#include <stdalign.h>
#include <stdint.h>
#include "sgl.h"
#include "sgl_gl.h"
#include "sg_core.h"

static int fail(const char *msg)
{
    API_ERROR("api_surface_host: FAIL: %s glerr=0x%04x\n", msg, glGetError());
    return 1;
}

static int expect_u8(const char *msg, unsigned got, unsigned want)
{
    if (got != want) {
        API_ERROR("api_surface_host: FAIL: %s got=%u want=%u\n", msg, got, want);
        return 1;
    }
    return 0;
}

static void make_depth_stencil(GLuint *depth, GLuint *stencil, int w, int h)
{
    glGenRenderbuffers(1, depth);
    glBindRenderbuffer(GL_RENDERBUFFER, *depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glGenRenderbuffers(1, stencil);
    glBindRenderbuffer(GL_RENDERBUFFER, *stencil);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_STENCIL_INDEX8, w, h);
}

static int attach_texture_fbo(GLuint tex, GLuint depth, GLuint stencil, GLuint *fbo)
{
    glGenFramebuffers(1, fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, *fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, stencil);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("FBO incomplete");
    return 0;
}

static int check_buffer_and_shader_api(void)
{
    GLint limit = 0;
    glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &limit);
    if (limit < 8) return fail("too few vertex attribute locations");
    glGetIntegerv(GL_MAX_VARYING_VECTORS, &limit);
    if (limit < 8) return fail("too few varying vectors");
    glGetIntegerv(GL_MAX_FRAGMENT_UNIFORM_VECTORS, &limit);
    if (limit < 16) return fail("too few fragment uniform vectors");

    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffer);
    const uint16_t indices[] = {0, 1, 2};
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof indices, indices, GL_STREAM_DRAW);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, -1, sizeof indices, indices);
    if (glGetError() != GL_INVALID_VALUE) return fail("negative buffer offset");
    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, NULL);
    if (glGetError() != GL_INVALID_ENUM) return fail("32-bit indices without the extension");
    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, (const void *)(uintptr_t)1);
    if (glGetError() != GL_INVALID_OPERATION) return fail("out-of-bounds index buffer access");
    glDeleteBuffers(1, &buffer);
    glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &limit);
    if (limit != 0) return fail("deleted buffer remained bound");

    const GLchar *vs = "attribute vec4 a; attribute vec4 b; void main(){ gl_Position=a+b; }";
    const GLchar *fs = "precision mediump float; void main(){ gl_FragColor=vec4(1.0); }";
    const GLchar *uncompiled = "#version 300 es\nvoid main(){}";
    GLuint vertex = glCreateShader(GL_VERTEX_SHADER), fragment = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint program = glCreateProgram();
    glShaderSource(vertex, 1, &vs, NULL);
    glCompileShader(vertex);
    glAttachShader(program, vertex);
    glShaderSource(fragment, 1, &fs, NULL);
    glCompileShader(fragment);
    glAttachShader(program, fragment);
    glShaderSource(fragment, 1, &uncompiled, NULL);
    glDeleteShader(fragment);
    glBindAttribLocation(program, 1, "a");
    glBindAttribLocation(program, 2, "a");
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &limit);
    if (!limit || glGetAttribLocation(program, "a") != 2 || glGetAttribLocation(program, "b") != 0)
        return fail("link did not preserve the compiled shader or latest attribute binding");
    glDeleteProgram(program);
    if (glIsShader(fragment)) return fail("detaching did not release deleted shader");
    glDeleteShader(vertex);
    return 0;
}

static int check_points_and_lines(void)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 4, 4);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glLineWidth(0.f);
    if (glGetError() != GL_INVALID_VALUE) return fail("zero line width");
    glLineWidth(2.25f);
    GLfloat width = 0.f, range[2] = {0.f, 0.f};
    glGetFloatv(GL_LINE_WIDTH, &width);
    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, range);
    if (width != 2.25f || range[0] != 1.f || range[1] != 1.f)
        return fail("line width or available line width range");

    const GLchar *vs =
        "attribute vec2 p; attribute vec2 b; attribute vec2 s; attribute vec2 u;"
        "varying vec4 col;"
        "void main(){ gl_Position=vec4(p,0.0,1.0); gl_PointSize=1.0;"
        "col=vec4((b.x+1.0)*0.5,(s.y+1.0)*0.5,u.x,u.y); }";
    const GLchar *fs =
        "precision mediump float; varying vec4 col;"
        "void main(){ gl_FragColor=col+vec4(gl_PointCoord.x,0.0,0.0,gl_PointCoord.y); }";
    GLuint vertex = glCreateShader(GL_VERTEX_SHADER), fragment = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint program = glCreateProgram();
    glShaderSource(vertex, 1, &vs, NULL);
    glShaderSource(fragment, 1, &fs, NULL);
    glCompileShader(vertex);
    glCompileShader(fragment);
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) return fail("point shader link");
    glUseProgram(program);

    const int32_t fixed_xy[2] = {-8192, 8192};
    const int8_t signed_bytes[2] = {INT8_MIN, INT8_MAX};
    const int16_t signed_shorts[2] = {INT16_MIN, INT16_MAX};
    const uint16_t unsigned_shorts[2] = {32768, 16384};
    uint8_t vertices[1 + sizeof(fixed_xy) + sizeof(signed_bytes) +
                     sizeof(signed_shorts) + sizeof(unsigned_shorts)] = {0};
    const void *values[4] = {fixed_xy, signed_bytes, signed_shorts, unsigned_shorts};
    size_t sizes[4] = {sizeof(fixed_xy), sizeof(signed_bytes), sizeof(signed_shorts),
                       sizeof(unsigned_shorts)};
    GLenum formats[4] = {GL_FIXED, GL_BYTE, GL_SHORT, GL_UNSIGNED_SHORT};
    const char *names[4] = {"p", "b", "s", "u"};
    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    size_t offset = 1;
    for (int i = 0; i < 4; ++i) {
        GLint loc = glGetAttribLocation(program, names[i]);
        if (loc < 0) return fail("point shader attribute");
        memcpy(vertices + offset, values[i], sizes[i]);
        glVertexAttribPointer((GLuint)loc, 2, formats[i], GL_TRUE, sizeof(vertices),
                              (const void *)(uintptr_t)offset);
        glEnableVertexAttribArray((GLuint)loc);
        offset += sizes[i];
    }
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glDrawArrays(GL_POINTS, 0, 1);
    uint8_t px[4] = {0};
    glReadPixels(1, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("fixed point and pointCoord x", px[0], 64) ||
        expect_u8("normalized SHORT", px[1], 255) ||
        expect_u8("normalized UNSIGNED_SHORT", px[2], 128) ||
        expect_u8("programmable point alpha and pointCoord y", px[3], 128)) return 1;
    for (int i = 0; i < 4; ++i)
        glDisableVertexAttribArray((GLuint)glGetAttribLocation(program, names[i]));
    glDeleteBuffers(1, &vbo);
    glUseProgram(0);
    glDeleteProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    glClear(GL_COLOR_BUFFER_BIT);
    glBindTexture(GL_TEXTURE_2D, 0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glVertexAttrib4f(SGL_ATTRIB_COLOR, 0.25f, 0.f, 0.f, 1.f);
    glEnableVertexAttribArray(SGL_ATTRIB_POSITION);
    const float strip[] = {-0.75f, -0.25f, -0.25f, -0.25f, 0.75f, -0.25f};
    glVertexAttribPointer(SGL_ATTRIB_POSITION, 2, GL_FLOAT, GL_FALSE, 0, strip);
    glDrawArrays(GL_LINE_STRIP, 0, 3);
    uint8_t row[16] = {0};
    glReadPixels(0, 1, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, row);
    for (int i = 0; i < 4; ++i)
        if (expect_u8("half-open line strip coverage", row[4 * i], i == 3 ? 0 : 64)) return 1;

    glDisable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT);
    const float clip_line[] = {-2.f, -0.25f, 0.75f, -0.25f};
    glVertexAttribPointer(SGL_ATTRIB_POSITION, 2, GL_FLOAT, GL_FALSE, 0, clip_line);
    glEnable(GL_SCISSOR_TEST);
    glScissor(2, 1, 1, 1);
    glDrawArrays(GL_LINES, 0, 2);
    glDisable(GL_SCISSOR_TEST);
    glReadPixels(0, 1, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, row);
    for (int i = 0; i < 4; ++i)
        if (expect_u8("clipped and scissored line", row[4 * i], i == 2 ? 64 : 0)) return 1;

    glClear(GL_COLOR_BUFFER_BIT);
    const float loop[] = {-0.75f, -0.75f, 0.75f, -0.75f, 0.75f, 0.75f, -0.75f, 0.75f};
    const GLushort indices[] = {0, 1, 2, 3};
    glVertexAttribPointer(SGL_ATTRIB_POSITION, 2, GL_FLOAT, GL_FALSE, 0, loop);
    glDrawElements(GL_LINE_LOOP, 4, GL_UNSIGNED_SHORT, indices);
    glReadPixels(0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glDisableVertexAttribArray(SGL_ATTRIB_POSITION);
    if (expect_u8("indexed line loop closure", px[0], 64) || glGetError() != GL_NO_ERROR)
        return fail("point or line state");
    return 0;
}

static int check_matrix_attribute(void)
{
    static const GLfloat position[] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
    const GLchar *vs =
        "attribute mat3 transform; attribute vec2 position; attribute vec4 idle;"
        "uniform mat4 unused[40]; varying vec3 color;"
        "void main(){ vec3 p=transform*vec3(position,1.0);"
        "gl_Position=vec4(p.xy,0.0,1.0); color=transform[2]; }";
    const GLchar *fs =
        "precision mediump float; varying vec3 color;"
        "void main(){ gl_FragColor=vec4(color,1.0); }";
    GLuint vertex = glCreateShader(GL_VERTEX_SHADER);
    GLuint fragment = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint program = glCreateProgram();
    glShaderSource(vertex, 1, &vs, NULL);
    glShaderSource(fragment, 1, &fs, NULL);
    glCompileShader(vertex);
    glCompileShader(fragment);
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glBindAttribLocation(program, 4, "transform");
    glLinkProgram(program);

    GLint linked, attributes, uniforms;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) return fail("mat3 attribute shader link");
    glGetProgramiv(program, GL_ACTIVE_ATTRIBUTES, &attributes);
    glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &uniforms);
    GLint location = glGetAttribLocation(program, "position");
    if (attributes != 2 || uniforms != 0 || location < 0 ||
        (location >= 4 && location <= 6) || glGetAttribLocation(program, "transform") != 4 ||
        glGetAttribLocation(program, "idle") != -1 ||
        glGetUniformLocation(program, "unused") != -1)
        return fail("matrix attribute slots or inactive reflection");
    int reflected_matrix = 0;
    for (GLint i = 0; i < attributes; ++i) {
        GLchar name[24];
        GLint size;
        GLenum type;
        glGetActiveAttrib(program, (GLuint)i, sizeof(name), NULL, &size, &type, name);
        if (strcmp(name, "transform") == 0)
            reflected_matrix = size == 1 && type == GL_FLOAT_MAT3;
    }
    if (!reflected_matrix) return fail("matrix attribute reflection type");

    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, sizeof(position), position, GL_STATIC_DRAW);
    glVertexAttribPointer((GLuint)location, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray((GLuint)location);
    glVertexAttrib3f(4, 0.5f, 0.f, 0.f);
    glVertexAttrib3f(5, 0.f, 0.5f, 0.f);
    glVertexAttrib3f(6, 0.f, 0.f, 1.f);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDisable(GL_BLEND);
    glViewport(0, 0, 4, 4);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glUseProgram(program);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    unsigned char center[4] = {0}, corner[4] = {0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, center);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, corner);
    if (center[0] || center[1] || center[2] != 255 || center[3] != 255 ||
        corner[0] || corner[1] || corner[2] || corner[3] || glGetError() != GL_NO_ERROR)
        return fail("mat3 attribute transform and draw");

    glUseProgram(0);
    glDisableVertexAttribArray((GLuint)location);
    glDeleteBuffers(1, &buffer);
    GLint limit;
    glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &limit);
    glBindAttribLocation(program, (GLuint)(limit - 2), "transform");
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    glDeleteProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    return linked ? fail("accepted a matrix that extends past the last slot") : 0;
}

static int check_local_aggregate_draw(void)
{
    alignas(64) static const GLfloat position[] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
    const GLchar *vs =
        "attribute vec2 position; struct Vertex { vec2 xy; };"
        "Vertex lift(vec2 xy) { return Vertex(xy*0.5); }"
        "void main(){ struct Selection { int slot; }; const Selection selected=Selection(1);"
        "Vertex vertices[selected.slot+1]; vertices[selected.slot]=lift(position);"
        "Vertex v=vertices[selected.slot]; gl_Position=vec4(v.xy,0.0,1.0); }";
    const GLchar *fs =
        "precision mediump float; struct Pixel { vec3 rgb; float alpha; };"
        "uniform Pixel paint;"
        "Pixel shade(inout Pixel value, out Pixel original) {"
        "original=value; value.rgb=vec3(0.0,1.0,0.0); return value; }"
        "void main(){ const Pixel expected=Pixel(vec3(1.0,0.0,0.0),1.0);"
        "Pixel p=paint; Pixel original;"
        "bool matches=(p==expected || shade(p,original)==expected);"
        "Pixel result=(original=p, (matches && p==expected) ? shade(p,original) : expected);"
        "gl_FragColor=(p==result && original==expected && result!=expected)"
        " ? vec4(p.rgb,p.alpha) : vec4(1.0,0.0,0.0,1.0); }";
    const GLchar *sources[] = {vs, fs};
    GLuint shaders[] = {glCreateShader(GL_VERTEX_SHADER), glCreateShader(GL_FRAGMENT_SHADER)};
    GLuint program = glCreateProgram();
    for (int i = 0; i < 2; ++i) {
        glShaderSource(shaders[i], 1, &sources[i], NULL);
        glCompileShader(shaders[i]);
        GLint compiled;
        glGetShaderiv(shaders[i], GL_COMPILE_STATUS, &compiled);
        if (!compiled) {
            GLchar log[256];
            glGetShaderInfoLog(shaders[i], sizeof(log), NULL, log);
            API_ERROR("api_surface_host: FAIL: aggregate shader %d: %s\n", i, log);
            return 1;
        }
        glAttachShader(program, shaders[i]);
        glDeleteShader(shaders[i]);
    }
    glLinkProgram(program);
    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    GLint location = glGetAttribLocation(program, "position");
    if (!linked || location < 0) {
        GLchar log[256];
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        API_ERROR("api_surface_host: FAIL: aggregate program: %s\n", log);
        return 1;
    }
    GLint rgb = glGetUniformLocation(program, "paint.rgb");
    GLint alpha = glGetUniformLocation(program, "paint.alpha");
    if (rgb < 0 || alpha < 0) return fail("whole uniform struct reflection");

    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, sizeof(position), position, GL_STATIC_DRAW);
    glVertexAttribPointer((GLuint)location, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray((GLuint)location);
    glViewport(0, 0, 4, 4);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glUseProgram(program);
    glUniform3f(rgb, 1.f, 0.f, 0.f);
    glUniform1f(alpha, 1.f);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    unsigned char center[4] = {0}, corner[4] = {0};
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, center);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, corner);

    glUseProgram(0);
    glDisableVertexAttribArray((GLuint)location);
    glDeleteBuffers(1, &buffer);
    glDeleteProgram(program);
    if (center[0] || center[1] != 255 || center[2] || center[3] != 255 ||
        corner[0] || corner[1] || corner[2] || corner[3] || glGetError() != GL_NO_ERROR)
        return fail("local aggregate vertex and fragment execution");
    return 0;
}

static int check_microtile(sgl_framebuffer *fb)
{
    int saved_mt = sgl_tex_microtile;
    uint32_t img[16 * 16], sub[7 * 6];
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            img[y * 16 + x] = 0x80000000u | ((uint32_t)(x * 13) << 16) |
                              ((uint32_t)(y * 15) << 8) | (uint32_t)((x ^ y) * 7 + 3);
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 7; ++x)
            sub[y * 7 + x] = 0xff000000u | ((uint32_t)(200 - x * 17) << 16) |
                             ((uint32_t)(40 + y * 29) << 8) | (uint32_t)(x * 23 + y * 11);

    /* Ensure default FB is bound with deterministic pixels for glCopyTexSubImage2D. */
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    for (int row = 0; row < fb->h; ++row)
        for (int col = 0; col < fb->w; ++col)
            fb->color[(size_t)row * (size_t)fb->w + (size_t)col] =
                0xff000000u | ((uint32_t)((col * 53 + row * 19) & 0xff) << 16) |
                ((uint32_t)((row * 61 + 7) & 0xff) << 8) | (uint32_t)((col * 41 + 13) & 0xff);

    GLuint t_lin = 0, t_mt = 0;
    glGenTextures(1, &t_lin);
    glGenTextures(1, &t_mt);

    for (int pass = 0; pass < 2; ++pass) {
        sgl_tex_microtile = pass;
        glBindTexture(GL_TEXTURE_2D, pass ? t_mt : t_lin);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);
        /* Unaligned subimage crossing 4x4 microtile boundaries. */
        glTexSubImage2D(GL_TEXTURE_2D, 0, 3, 5, 7, 6, GL_RGBA, GL_UNSIGNED_BYTE, sub);
        /* Copy subrect from framebuffer into microtiled texture. */
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 2, 3, 0, 0, 4, 4);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    sgl_tex_microtile = saved_mt;

    sgl_tex *lin = &g_textures[t_lin].tex;
    sgl_tex *mt = &g_textures[t_mt].tex;
    if (lin->microtile != 0 || mt->microtile != 1) return fail("microtile flag mismatch");
    if (mt->nmip != 5 || !mt->mips) return fail("microtile mip count");
    if (mt->mip_microtile_mask != 0x07u)
        return fail("microtile per-mip eligibility");

    /* Verify every mip level texel-for-texel bit-exact between linear and microtile. */
    for (int lv = 0; lv < mt->nmip; ++lv) {
        const struct sgl_mip_level *ml = &lin->mips[lv];
        const struct sgl_mip_level *mm = &mt->mips[lv];
        int mm_mt = (mt->mip_microtile_mask >> lv) & 1u;
        if (ml->w != mm->w || ml->h != mm->h) return fail("microtile mip dims");
        for (int y = 0; y < mm->h; ++y) {
            for (int x = 0; x < mm->w; ++x) {
                uint32_t a = ml->texels[(size_t)y * (size_t)ml->w + (size_t)x];
                uint32_t b = mm->texels[mm_mt ? sgl_tex_microtile_index(mm->w, x, y)
                                              : (size_t)y * (size_t)mm->w + (size_t)x];
                if (a != b) return fail("microtile mip texel mismatch");
            }
        }
    }

    /* Verify scalar sgl_sample() (nearest + bilinear) is bit-exact. */
    for (int filt = 0; filt < 2; ++filt) {
        lin->min_filter = mt->min_filter = filt;
        lin->mag_filter = mt->mag_filter = filt ? 2 : 1;
        for (int iy = 0; iy < 32; ++iy) {
            for (int ix = 0; ix < 32; ++ix) {
                float u = ((float)ix - 2.3f) / 27.f;
                float v = ((float)iy - 1.7f) / 29.f;
                float a[4], b[4];
                sgl_sample(lin, u, v, a);
                sgl_sample(mt, u, v, b);
                if (memcmp(a, b, sizeof(a)) != 0) return fail("microtile sgl_sample mismatch");
            }
        }
    }

    /* Attach microtiled texture to FBO: must unswizzle cleanly and match glReadPixels. */
    GLuint fbo_mt = 0;
    glGenFramebuffers(1, &fbo_mt);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_mt);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t_mt, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE || mt->microtile != 0)
        return fail("microtile FBO unswizzle");
    uint32_t readback[16 * 16];
    glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, readback);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            /* GL glReadPixels y=0 is bottom (fb row h-1), matching tex row 15-y. */
            uint32_t got = readback[y * 16 + x];
            uint32_t want = lin->texels[(15 - y) * 16 + x];
            if (got != want) return fail("microtile FBO glReadPixels mismatch");
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo_mt);
    glDeleteTextures(1, &t_lin);
    glDeleteTextures(1, &t_mt);
    return glGetError() != GL_NO_ERROR ? fail("microtile glGetError") : 0;
}

int API_TEST_ENTRY(void)
{
    sgl_framebuffer *fb = sgl_fb_create(4, 4);
    if (!fb) return fail("fb alloc");
    sglMakeCurrent(fb);
    if (check_buffer_and_shader_api()) return 1;
    if (check_matrix_attribute()) return 1;
    if (check_local_aggregate_draw()) return 1;

    /* Core ES 2.0 error and clamping semantics.  These are easy for a renderer
     * focused on the hot draw path to miss, but applications rely on sticky
     * first-error behaviour and on invalid calls leaving state unchanged. */
    glViewport(1, 2, 3, 4);
    glViewport(9, 9, -1, 4);
    if (glGetError() != GL_INVALID_VALUE) return fail("negative viewport");
    glDepthFunc(0xDEADu);
    if (glGetError() != GL_INVALID_ENUM) return fail("invalid depth func");
    glEnable(0xDEADu);
    if (glGetError() != GL_INVALID_ENUM) return fail("invalid enable cap");
    if (glGetString(0xDEADu) != NULL || glGetError() != GL_INVALID_ENUM)
        return fail("invalid string name");
    glEnableVertexAttribArray(SGL_MAX_VERTEX_ATTRIBS);
    if (glGetError() != GL_INVALID_VALUE) return fail("invalid attrib index");
    glVertexAttribPointer(0, 5, GL_FLOAT, GL_FALSE, 0, NULL);
    if (glGetError() != GL_INVALID_VALUE) return fail("invalid attrib size");
    glClear(0x1u);
    if (glGetError() != GL_INVALID_VALUE) return fail("invalid clear mask");
    { GLfloat m2[4] = { 1, 0, 0, 1 };
      glUniformMatrix2fv(-1, 1, GL_TRUE, m2);
      if (glGetError() != GL_INVALID_VALUE) return fail("matrix transpose must be false"); }
    glViewport(0, 0, 4, 4);

    glClearColor(1.f, 0.f, 0.f, 1.f);
    glClearDepthf(0.25f);
    glClearStencil(7);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    unsigned char px[16];
    memset(px, 0, sizeof(px));
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (expect_u8("read rgba r", px[0], 255)) return 1;
    if (expect_u8("read rgba g", px[1], 0)) return 1;
    if (expect_u8("read rgba b", px[2], 0)) return 1;
    unsigned char st = 0;
    glReadPixels(0, 0, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &st);
    if (expect_u8("read stencil", st, 7)) return 1;
    float z = 0.f;
    glReadPixels(0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &z);
    if (z < 0.249f || z > 0.251f) return fail("read depth");

    GLint v = 0;
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
    glBlendEquation(GL_FUNC_ADD);
    glGetIntegerv(GL_BLEND_SRC_RGB, &v);
    if (v != GL_SRC_ALPHA) return fail("blend src rgb query");
    glGetIntegerv(GL_BLEND_DST_ALPHA, &v);
    if (v != GL_ZERO) return fail("blend dst alpha query");

    GLuint depth = 0, stencil = 0;
    make_depth_stencil(&depth, &stencil, 4, 4);

    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    if (attach_texture_fbo(tex, depth, stencil, &fbo)) return 1;
    glClearColor(0.f, 1.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    memset(px, 0, sizeof(px));
    glReadPixels(0, 0, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, px);
    if (expect_u8("fbo read r", px[0], 0)) return 1;
    if (expect_u8("fbo read g", px[1], 255)) return 1;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    GLuint copied = 0, fbo2 = 0;
    glGenTextures(1, &copied);
    glBindTexture(GL_TEXTURE_2D, copied);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 0, 0, 4, 4, 0);
    if (attach_texture_fbo(copied, depth, stencil, &fbo2)) return 1;
    memset(px, 0, sizeof(px));
    glReadPixels(0, 0, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, px);
    if (expect_u8("copy read r", px[0], 255)) return 1;
    if (expect_u8("copy read g", px[1], 0)) return 1;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    for (int row = 0; row < fb->h; ++row) {
        for (int col = 0; col < fb->w; ++col) {
            fb->color[(size_t)row * (size_t)fb->w + (size_t)col] =
                (uint32_t)(col * 40) | ((uint32_t)(row * 50) << 8) | 0xFF000000u;
        }
    }
    glBindTexture(GL_TEXTURE_2D, copied);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    if (glGetError() != GL_INVALID_ENUM) return fail("sized texture internal format");
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 1, 1, 2, 2);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo2);
    memset(px, 0, sizeof(px));
    glReadPixels(1, 2, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, px);
    if (expect_u8("subcopy read r", px[0], 40)) return 1;
    if (expect_u8("subcopy read g", px[1], 100)) return 1;
    if (check_microtile(fb)) return 1;
    if (check_points_and_lines()) return 1;

    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        API_ERROR("api_surface_host: FAIL: final glerr=0x%04x\n", err);
        return 1;
    }
    sgl_fb_destroy(fb);
    printf("api_surface_host: ok\n");
    return 0;
}
