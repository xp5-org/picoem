/*
 * bus4 kernel 1a: correlation scan, the CSS rescan stand-in. Sent by the host to KERNEL_ADDR and
 * called by the resident firmware once per block.
 *
 * Arguments: a[0] taps per template t, a[1] templates k, a[2] lags l; data holds the k templates
 * of t int16 taps. The item is t + l int16 samples.
 * For every template k and lag l the score is the sum over j of x[l + j] * tmpl[k][j], two taps
 * per SMLAD. The best score wins; on a tie the first in template then lag order stays. t must be
 * a multiple of 4. The result is `template | lag << 16` and the score, 8 bytes. The host's
 * reference in picoem-board src/bus4.rs computes the same.
 */
#include <arm_acle.h>
#include "bus4.h"

__attribute__((section(".entry"))) uint32_t kernel(const volatile struct params *p, const uint32_t *in, uint32_t *out)
{
    const int16_t *xs = (const int16_t *)in;
    const int16_t *tmpl = (const int16_t *)p->data;
    uint32_t nt = p->a[0], nk = p->a[1], nl = p->a[2];
    int32_t best = INT32_MIN;
    uint32_t bt = 0, bl = 0, k, l, j;
    for (k = 0; k < nk; k++) {
        const int16_t *t = tmpl + k * nt;
        for (l = 0; l < nl; l++) {
            const int16_t *x = xs + l;
            int32_t acc = 0;
            for (j = 0; j < nt; j += 4) {
                uint32_t x0, x1, t0, t1;
                __builtin_memcpy(&x0, x + j, 4);
                __builtin_memcpy(&x1, x + j + 2, 4);
                __builtin_memcpy(&t0, t + j, 4);
                __builtin_memcpy(&t1, t + j + 2, 4);
                acc = __smlad(x0, t0, acc);
                acc = __smlad(x1, t1, acc);
            }
            if (acc > best) {
                best = acc;
                bt = k;
                bl = l;
            }
        }
    }
    out[0] = bt | bl << 16;
    out[1] = (uint32_t)best;
    return 8u;
}
