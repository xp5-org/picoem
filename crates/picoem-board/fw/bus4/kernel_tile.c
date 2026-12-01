/*
 * bus4 kernel 1b: tile render, the sc2view particle path stand-in. Sent by the host to
 * KERNEL_ADDR and called by the resident firmware once per tile.
 *
 * Arguments: a[0] tile width, a[1] tile height, a[2] attractors m, a[3] most steps maxit.
 * Data: frame width and height, then per attractor x and y in 1/16 pixel, pull and squared
 * capture radius, then 256 RGB565 palette entries. The item is the tile's corner in pixels.
 *
 * Every pixel launches a particle at its centre, at rest. Each step every attractor pulls it by
 * d * pull >> s, where s is the bit length of the squared distance less 7, so the pull falls off
 * about as one over the distance; velocity takes the sum and position the velocity >> 1. The
 * flight ends inside a capture radius, outside the frame by more than 32 pixels, or after maxit
 * steps. A caught particle gives palette entry `(attractor * 32 + steps) & 255`, any other
 * `255 - (steps & 63)`. The result is the tile's pixels in raster order. The host's reference in
 * picoem-board src/bus4.rs computes the same.
 */
#include "bus4.h"

#define MARGIN 32

__attribute__((section(".entry"))) uint32_t kernel(const volatile struct params *p, const uint32_t *in, uint32_t *out)
{
    const int32_t *scene = (const int32_t *)p->data;
    uint32_t tw = p->a[0], th = p->a[1], m = p->a[2], maxit = p->a[3];
    const int32_t *at = scene + 2;
    const uint16_t *pal = (const uint16_t *)(at + 4u * m);
    int32_t lo = -MARGIN * 16, hx = scene[0] * 16 + MARGIN * 16, hy = scene[1] * 16 + MARGIN * 16;
    uint16_t *px = (uint16_t *)out;
    uint32_t tx, ty;
    for (ty = 0; ty < th; ty++) {
        for (tx = 0; tx < tw; tx++) {
            int32_t x = (int32_t)((in[0] + tx) << 4) + 8, y = (int32_t)((in[1] + ty) << 4) + 8;
            int32_t vx = 0, vy = 0;
            uint32_t hit = m, it = 0, j;
            while (it < maxit) {
                int32_t ax = 0, ay = 0;
                for (j = 0; j < m; j++) {
                    const int32_t *a = at + 4u * j;
                    int32_t dx = a[0] - x, dy = a[1] - y, d2 = dx * dx + dy * dy, s;
                    if (d2 < a[3]) {
                        hit = j;
                        goto done;
                    }
                    s = 25 - __builtin_clz((uint32_t)d2);
                    if (s < 0)
                        s = 0;
                    ax += (dx * a[2]) >> s;
                    ay += (dy * a[2]) >> s;
                }
                vx += ax;
                vy += ay;
                x += vx >> 1;
                y += vy >> 1;
                if (x < lo || x > hx || y < lo || y > hy)
                    break;
                it++;
            }
done:
            px[ty * tw + tx] = hit < m ? pal[(hit * 32u + it) & 255u] : pal[255u - (it & 63u)];
        }
    }
    return tw * th * 2u;
}
