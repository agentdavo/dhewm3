#ifndef DOS_SCALE_H
#define DOS_SCALE_H

#include <stdint.h>
#include <string.h>

/* Expand a bottom-left GL crop from a top-down colour buffer. Source and
 * destination must be distinct. Integer coordinate mapping also handles odd
 * viewport sizes without reading outside the crop or leaving unfilled edges. */
static void dos_scale_crop_rgba(const uint32_t *src, int stride, int src_h,
                               int crop_w, int crop_h,
                               uint32_t *dst, int dst_w, int dst_h)
{
    int xmap[dst_w];
    for (int x = 0; x < dst_w; ++x)
        xmap[x] = (int)((int64_t)x * crop_w / dst_w);
    int prev_y = -1;
    for (int y = 0; y < dst_h; ++y) {
        int sy = (int)((int64_t)y * crop_h / dst_h);
        uint32_t *row = dst + (size_t)y * dst_w;
        if (sy == prev_y) {
            memcpy(row, row - dst_w, (size_t)dst_w * sizeof(*row));
        } else {
            const uint32_t *s = src + (size_t)(src_h - crop_h + sy) * stride;
            for (int x = 0; x < dst_w; ++x) row[x] = s[xmap[x]];
        }
        prev_y = sy;
    }
}
#endif
