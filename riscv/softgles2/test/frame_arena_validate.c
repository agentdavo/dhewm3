#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "sg_core.h"

int main(void)
{
    assert(sg_frame_alloc(1) == NULL);
    assert(sg_frame_init());
    unsigned char *a = sg_frame_alloc(1);
    size_t mark = sg_frame_mark();
    unsigned char *b = sg_frame_alloc_array(2, 32);
    assert(a && b);
    assert((uintptr_t)a % 64 == 0 && (uintptr_t)b % 64 == 0);
    assert(b - a == 64);
    a[0] = 37;
    assert(sg_frame_alloc(SIZE_MAX) == NULL);
    assert(sg_frame_alloc_array(SIZE_MAX, 2) == NULL);
    assert(sg_frame_alloc(129) == NULL);
    assert(sg_frame_highwater() == 128);
    sg_frame_rewind(mark);
    assert(sg_frame_alloc(64) == b && a[0] == 37);
    sg_frame_reset();
    assert(sg_frame_alloc(256) == a && sg_frame_alloc(1) == NULL);
    puts("frame_arena_validate: PASS");
    return 0;
}
