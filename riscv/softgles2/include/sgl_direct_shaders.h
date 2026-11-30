#ifndef SOFTGLES2_DIRECT_SHADERS_H
#define SOFTGLES2_DIRECT_SHADERS_H

/* Static GLSL ES 1.00 shaders for direct SoftGLES2 submission (gl4es-free).
 * Covers FPE modulate2D, alpha-tested cutout, projective fog/blendlight,
 * cubemap/skybox, and 2D/HUD immediate-mode quads. */

static const char *const SGL_DIRECT_VS_MVP_COLOR_UV =
    "attribute highp vec4 a_pos;\n"
    "attribute mediump vec2 a_uv;\n"
    "attribute lowp vec4 a_col;\n"
    "uniform highp mat4 u_mvp;\n"
    "uniform highp mat4 u_texmat;\n"
    "varying mediump vec2 v_uv;\n"
    "varying lowp vec4 v_col;\n"
    "void main() {\n"
    "    v_uv = (u_texmat * vec4(a_uv, 0.0, 1.0)).xy;\n"
    "    v_col = a_col;\n"
    "    gl_Position = u_mvp * a_pos;\n"
    "}\n";

static const char *const SGL_DIRECT_FS_MODULATE_2D =
    "precision mediump float;\n"
    "uniform sampler2D u_tex0;\n"
    "varying vec2 v_uv;\n"
    "varying vec4 v_col;\n"
    "void main() {\n"
    "    gl_FragColor = texture2D(u_tex0, v_uv) * v_col;\n"
    "}\n";

static const char *const SGL_DIRECT_FS_MODULATE_2D_ATEST =
    "precision mediump float;\n"
    "uniform sampler2D u_tex0;\n"
    "uniform float u_alpha_ref;\n"
    "varying vec2 v_uv;\n"
    "varying vec4 v_col;\n"
    "void main() {\n"
    "    vec4 t = texture2D(u_tex0, v_uv) * v_col;\n"
    "    if (t.a <= u_alpha_ref) discard;\n"
    "    gl_FragColor = t;\n"
    "}\n";

static const char *const SGL_DIRECT_VS_FOG_PROJ =
    "attribute highp vec4 a_pos;\n"
    "uniform highp mat4 u_mvp;\n"
    "uniform highp vec4 u_plane_s;\n"
    "uniform highp vec4 u_plane_t;\n"
    "uniform highp vec4 u_plane_q;\n"
    "varying highp vec4 v_proj;\n"
    "void main() {\n"
    "    v_proj = vec4(dot(a_pos, u_plane_s), dot(a_pos, u_plane_t), 0.0, dot(a_pos, u_plane_q));\n"
    "    gl_Position = u_mvp * a_pos;\n"
    "}\n";

static const char *const SGL_DIRECT_FS_FOG_PROJ =
    "precision mediump float;\n"
    "uniform sampler2D u_tex0;\n"
    "uniform vec4 u_color;\n"
    "varying highp vec4 v_proj;\n"
    "void main() {\n"
    "    vec2 uv = v_proj.xy / v_proj.w;\n"
    "    gl_FragColor = texture2D(u_tex0, uv) * u_color;\n"
    "}\n";

static const char *const SGL_DIRECT_VS_CUBE =
    "attribute highp vec4 a_pos;\n"
    "uniform highp mat4 u_mvp;\n"
    "uniform highp mat4 u_texmat;\n"
    "varying mediump vec3 v_dir;\n"
    "void main() {\n"
    "    v_dir = (u_texmat * a_pos).xyz;\n"
    "    gl_Position = u_mvp * a_pos;\n"
    "}\n";

static const char *const SGL_DIRECT_FS_CUBE =
    "precision mediump float;\n"
    "uniform samplerCube u_cube;\n"
    "uniform vec4 u_color;\n"
    "varying vec3 v_dir;\n"
    "void main() {\n"
    "    gl_FragColor = textureCube(u_cube, v_dir) * u_color;\n"
    "}\n";

#endif
