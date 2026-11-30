#include "bm_depth_fill.h"

static int bm_depth_fill_eligible(const bm_depth_fill_facts *facts)
{
    return facts && facts->enabled && facts->solid && !facts->clip_planes &&
        !facts->subview && !facts->index_vbo && facts->vertex_count > 0 &&
        facts->index_count >= 3 && (facts->index_count % 3) == 0 &&
        facts->has_vertices && facts->has_indices;
}

int bm_depth_fill_dispatch(const bm_depth_fill_facts *facts,
    int (*direct_submit)(void *user), void *direct_user,
    void (*gl4es_draw)(void *user), void *gl4es_user)
{
    if (bm_depth_fill_eligible(facts) && direct_submit && direct_submit(direct_user))
        return 1;
    if (gl4es_draw)
        gl4es_draw(gl4es_user);
    return 0;
}
