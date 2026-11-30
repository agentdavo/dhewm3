#include "bm_depth_fill.h"

#include <stdio.h>
#include <string.h>

static int g_direct_calls;

static int direct_ok(void *user)
{
    int *seen = user;
    ++g_direct_calls;
    if (seen) *seen += 1;
    return 1;
}

static int direct_fail(void *user)
{
    (void)user;
    ++g_direct_calls;
    return 0;
}

static void gl4es_once(void *user)
{
    int *draws = user;
    ++*draws;
}

static bm_depth_fill_facts accepted_facts(void)
{
    bm_depth_fill_facts facts;
    memset(&facts, 0, sizeof(facts));
    facts.enabled = 1;
    facts.solid = 1;
    facts.vertex_count = 4;
    facts.index_count = 6;
    facts.has_vertices = 1;
    facts.has_indices = 1;
    return facts;
}

static int expect(const char *name, int direct_calls, int gl4es_draws, int dispatch)
{
    int direct_ok_value = direct_calls == g_direct_calls;
    printf("%s direct_calls=%d gl4es_draws=%d dispatch=%d\n",
           name, g_direct_calls, gl4es_draws, dispatch);
    g_direct_calls = 0;
    return direct_ok_value ? 0 : 1;
}

int main(void)
{
    int failed = 0;
    int gl4es = 0;
    int seen = 0;
    bm_depth_fill_facts facts = accepted_facts();

    g_direct_calls = 0;
    int dispatch = bm_depth_fill_dispatch(&facts, direct_ok, &seen, gl4es_once, &gl4es);
    failed |= dispatch != 1 || gl4es != 0 || seen != 1;
    failed |= expect("accept", 1, gl4es, dispatch);

    facts = accepted_facts();
    facts.enabled = 0;
    gl4es = 0;
    dispatch = bm_depth_fill_dispatch(&facts, direct_ok, &seen, gl4es_once, &gl4es);
    failed |= dispatch != 0 || gl4es != 1;
    failed |= expect("reject_disabled", 0, gl4es, dispatch);

    facts = accepted_facts();
    facts.clip_planes = 1;
    gl4es = 0;
    dispatch = bm_depth_fill_dispatch(&facts, direct_fail, NULL, gl4es_once, &gl4es);
    failed |= dispatch != 0 || gl4es != 1;
    failed |= expect("reject_clip", 0, gl4es, dispatch);

    facts = accepted_facts();
    gl4es = 0;
    dispatch = bm_depth_fill_dispatch(&facts, direct_fail, NULL, gl4es_once, &gl4es);
    failed |= dispatch != 0 || gl4es != 1;
    failed |= expect("reject_after_failed_submit", 1, gl4es, dispatch);

    if (failed) {
        printf("DEPTH_FILL_SUBMIT_FAIL\n");
        return 1;
    }
    printf("DEPTH_FILL_SUBMIT_PASS\n");
    return 0;
}
