/* Shared by the board probe firmware; mirrored in picoem-board src/bin/probes.rs. */
#ifndef PROBES_H
#define PROBES_H
#include <stdint.h>

/* The host writes the probe's parameters here before the run and reads the result back. */
#define PARAMS_ADDR  0x2003F000u
#define RESULT_ADDR  0x2003F100u
#define RESULT_MAGIC 0x50524F42u

struct probe_params {
    uint32_t words;      /* P1: data words in the burst */
    uint32_t arg[7];
};

struct probe_result {
    uint32_t magic;      /* RESULT_MAGIC once the part has finished */
    uint32_t errors;     /* P1: bit errors */
    uint32_t first_bad;  /* P1: first word with an error, or 0xFFFFFFFF */
    uint32_t words;      /* P1: words compared */
    uint32_t value[4];
};

#define REG(a) (*(volatile uint32_t *)(a))

#define RESETS_DONE   0x40020008u
#define RESETS_CLR    0x40023000u
#define RESET_IO_PADS_PIO0 ((1u << 6) | (1u << 9) | (1u << 11))
#define IO_CTRL(n)    (0x40028000u + 0x004u + 8u * (n))
#define PADS_GPIO(n)  (0x40038000u + 0x004u + 4u * (n))
#define PAD_IE_PU_FAST ((1u << 6) | (1u << 3) | (1u << 0))
#define FUNC_PIO0     6u

#define PIO0          0x50200000u
#define PIO_CTRL      (PIO0 + 0x000u)
#define PIO_FSTAT     (PIO0 + 0x004u)
#define PIO_TXF(n)    (PIO0 + 0x010u + 4u * (n))
#define PIO_RXF(n)    (PIO0 + 0x020u + 4u * (n))
#define PIO_MEM(n)    (PIO0 + 0x048u + 4u * (n))
#define SM_CLKDIV(n)  (PIO0 + 0x0C8u + 0x18u * (n))
#define SM_EXECCTRL(n) (PIO0 + 0x0CCu + 0x18u * (n))
#define SM_SHIFTCTRL(n) (PIO0 + 0x0D0u + 0x18u * (n))
#define SM_INSTR(n)   (PIO0 + 0x0D8u + 0x18u * (n))
#define SM_PINCTRL(n) (PIO0 + 0x0DCu + 0x18u * (n))
#define FSTAT_RXEMPTY(n) (1u << (8 + (n)))
#define FSTAT_TXFULL(n)  (1u << (16 + (n)))

#define EXEC_WRAP(bottom, top) (((uint32_t)(top) << 12) | ((uint32_t)(bottom) << 7))
#define SHIFT_FJOIN_RX  (1u << 31)
#define SHIFT_FJOIN_TX  (1u << 30)
#define SHIFT_OUT_RIGHT (1u << 19)
#define SHIFT_IN_RIGHT  (1u << 18)
#define SHIFT_AUTOPULL  (1u << 17)
#define SHIFT_AUTOPUSH  (1u << 16)
#define PIN_SET(base, count) (((uint32_t)(count) << 26) | ((uint32_t)(base) << 5))
#define PIN_OUT(base, count) (((uint32_t)(count) << 20) | (uint32_t)(base))
#define PIN_IN(base)         ((uint32_t)(base) << 15)

static inline void probe_load(uint32_t off, const uint16_t *prog, uint32_t n)
{
    uint32_t i;
    for (i = 0; i < n; i++) {
        uint32_t w = prog[i];
        if ((w & 0xE000u) == 0u)
            w = (w & ~0x1Fu) | (((w & 0x1Fu) + off) & 0x1Fu);
        REG(PIO_MEM(off + i)) = w;
    }
}

static inline void probe_io_init(uint32_t first, uint32_t count)
{
    uint32_t n;
    REG(RESETS_CLR) = RESET_IO_PADS_PIO0;
    while ((REG(RESETS_DONE) & RESET_IO_PADS_PIO0) != RESET_IO_PADS_PIO0)
        ;
    for (n = first; n < first + count; n++) {
        REG(PADS_GPIO(n)) = PAD_IE_PU_FAST;
        REG(IO_CTRL(n)) = FUNC_PIO0;
    }
}

/* xorshift32, the same stream on every part. */
static inline uint32_t probe_prbs(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline uint32_t probe_popcount(uint32_t x)
{
    uint32_t n = 0;
    while (x) {
        x &= x - 1u;
        n++;
    }
    return n;
}

extern uint32_t __bss_start, __bss_end, __stack_top;

static inline void probe_bss(void)
{
    volatile uint32_t *p;
    for (p = &__bss_start; p < &__bss_end; p++)
        *p = 0;
}

#endif
