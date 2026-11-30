#ifndef BM_DEPTH_FILL_H
#define BM_DEPTH_FILL_H

/* Opaque depth-fill routing. The decision is separate from GL so a host test
 * can drive the shipped entry. One accepted direct submission is terminal:
 * the gl4es callback is not called. Every other outcome calls it once. */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bm_depth_fill_facts {
    int enabled;
    int solid;
    int clip_planes;
    int subview;
    int index_vbo;
    int vertex_count;
    int index_count;
    int has_vertices;
    int has_indices;
} bm_depth_fill_facts;

int bm_depth_fill_dispatch(const bm_depth_fill_facts *facts,
    int (*direct_submit)(void *user), void *direct_user,
    void (*gl4es_draw)(void *user), void *gl4es_user);

#ifdef __cplusplus
}
#endif

#endif
