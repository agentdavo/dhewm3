/* Host validation: cc -std=c11 -Wall -Wextra -Werror scale_validate.c -o scale_validate */
#include <assert.h>
#include <stdio.h>
#include "../sdl/dos_scale.h"

int main(void)
{
    uint32_t source[7 * 5], output[13 * 11 + 2];
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x) source[y * 7 + x] = 100 * y + x;
    unsigned checks = 0;
    for (int cw = 1; cw <= 7; ++cw)
        for (int ch = 1; ch <= 5; ++ch)
            for (int dw = 1; dw <= 13; ++dw)
                for (int dh = 1; dh <= 11; ++dh) {
                    output[0] = output[dw * dh + 1] = 0xdeadbeef;
                    dos_scale_crop_rgba(source, 7, 5, cw, ch, output + 1, dw, dh);
                    assert(output[0] == 0xdeadbeef && output[dw * dh + 1] == 0xdeadbeef);
                    for (int y = 0; y < dh; ++y)
                        for (int x = 0; x < dw; ++x) {
                            /* Inverse mapping includes the GL bottom-left origin. */
                            assert(output[1 + y * dw + x] ==
                                   (uint32_t)(100 * (5 - ch + y * ch / dh) + x * cw / dw));
                            ++checks;
                        }
                }
    printf("PASS: %u crop/scale pixel checks plus boundary guards\n", checks);
    return 0;
}
