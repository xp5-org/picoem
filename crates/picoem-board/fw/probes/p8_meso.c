/*
 * Probe P8, HLD section 9.3, clocking B: a trained mesochronous PIO link between two RP2350s on
 * one clock reference.
 *
 * The board starts part A with r0 = 1, the sender, and part B with r0 = 2, the receiver. GP0 of
 * A drives GP0 of B as the data and GP1 of A drives GP1 of B as SYNC; the parts share a clock
 * reference, so their clocks never drift but each has its own phase. A bit lasts 4 system
 * clocks. The sender raises SYNC with the first bit of a TRAIN_BITS training pattern, drops it
 * for GAP_SYMBOLS symbols, then sends params.words words of xorshift32 data as packets: SYNC
 * high for a marker bit and one word, then low for PACKET_GAP symbols. The receiver samples
 * the training pattern on every clock, finds the sample offsets that read it clean and keeps
 * the middle one, the way DDR read leveling works, then samples each packet at that offset from the packet's SYNC edge. With params.arg[0] set
 * the receiver skips training and samples at offset 0, the clock the new bit first shows: clean
 * on most phases, but wherever the bit edges land in its sampling window each packet's SYNC and
 * data edges resolve their own way, and packets go wrong.
 *
 * Result: errors, first bad word and words as in P1; value[0] the mask of offsets that read
 * the training pattern clean; value[1] the offset used.
 */
#include "probes.h"
#include "pio_p8_tx.h"
#include "pio_p8_train.h"
#include "pio_p8_rx.h"

#define PRBS_SEED   0x13579BDFu
#define TRAIN_SEED  0x0BADC0DEu
#define TRAIN_BITS  64u
#define IDLE_SYMBOLS 64u
#define GAP_SYMBOLS 4096u
#define TAIL_SYMBOLS 64u
#define PACKET_GAP  4u
#define PACKET      (1u + 32u + PACKET_GAP)
#define MAX_WORDS   1024u
#define SYMBOLS(n)  (IDLE_SYMBOLS + TRAIN_BITS + GAP_SYMBOLS + PACKET * (n) + TAIL_SYMBOLS)
#define SYNC        2u
#define NOP_DELAY(k) (0xA042u | ((uint32_t)(k) << 8))
#define RX_NOP      3u
#define RX_OFFSET   2u
#define CTRL_RESTART(sm) (1u << (4 + (sm)))

static volatile struct probe_params *const P = (volatile struct probe_params *)PARAMS_ADDR;
static volatile struct probe_result *const R = (volatile struct probe_result *)RESULT_ADDR;

static uint32_t stream[SYMBOLS(MAX_WORDS) / 16u + 1u];
static uint32_t nsym;

static void sym(uint32_t v)
{
    stream[nsym / 16u] |= v << (2u * (nsym % 16u));
    nsym++;
}

static void send(void)
{
    uint32_t s = PRBS_SEED, t = TRAIN_SEED, i, b, w = 0, n = P->words;
    if (n > MAX_WORDS)
        n = MAX_WORDS;
    for (i = 0; i < IDLE_SYMBOLS; i++)
        sym(0);
    for (i = 0; i < TRAIN_BITS; i++) {
        if (i % 32u == 0u)
            w = probe_prbs(&t);
        sym(SYNC | ((w >> (i % 32u)) & 1u));
    }
    for (i = 0; i < GAP_SYMBOLS; i++)
        sym(0);
    for (i = 0; i < n; i++) {
        w = probe_prbs(&s);
        sym(SYNC | 1u);
        for (b = 0; b < 32u; b++)
            sym(SYNC | ((w >> b) & 1u));
        for (b = 0; b < PACKET_GAP; b++)
            sym(0);
    }
    for (i = 0; i < TAIL_SYMBOLS; i++)
        sym(0);
    probe_load(0, p8_tx_program, sizeof p8_tx_program / 2u);
    REG(SM_CLKDIV(0)) = 1u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(2, 2);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_TX | SHIFT_OUT_RIGHT | SHIFT_AUTOPULL;
    REG(SM_PINCTRL(0)) = PIN_SET(0, 2) | PIN_OUT(0, 2);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    for (i = 0; i < (nsym + 15u) / 16u; i++) {
        while (REG(PIO_FSTAT) & FSTAT_TXFULL(0))
            ;
        REG(PIO_TXF(0)) = stream[i];
    }
    R->words = n;
    R->magic = RESULT_MAGIC;
}

static uint32_t get(void)
{
    while (REG(PIO_FSTAT) & FSTAT_RXEMPTY(0))
        ;
    return REG(PIO_RXF(0));
}

/* Sample offsets 0 to 3 that read training bits 1 on clean, as a mask. Sample i was taken
 * 1 + i clocks after SYNC was seen, so bit b at offset o is sample 4b + o - 1. */
static uint32_t train(void)
{
    uint32_t samples[TRAIN_BITS * 4u / 32u], t = TRAIN_SEED, w = 0, i, o, b, mask = 0;
    probe_load(0, p8_train_program, sizeof p8_train_program / 2u);
    REG(SM_CLKDIV(0)) = 1u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(1, 1);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_RX | SHIFT_IN_RIGHT | SHIFT_AUTOPUSH;
    REG(SM_PINCTRL(0)) = PIN_IN(0);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    for (i = 0; i < TRAIN_BITS * 4u / 32u; i++)
        samples[i] = get();
    REG(PIO_CTRL) = 0u;
    for (o = 0; o < 4u; o++) {
        uint32_t bad = 0;
        t = TRAIN_SEED;
        for (b = 0; b < TRAIN_BITS; b++) {
            uint32_t k = 4u * b + o - 1u, want, got;
            if (b % 32u == 0u)
                w = probe_prbs(&t);
            if (b == 0u)
                continue;
            want = (w >> (b % 32u)) & 1u;
            got = (samples[k / 32u] >> (k % 32u)) & 1u;
            bad += want ^ got;
        }
        if (bad == 0u)
            mask |= 1u << o;
    }
    return mask;
}

/* The middle of the longest run of clean offsets; 1 when none is clean. */
static uint32_t pick(uint32_t mask)
{
    uint32_t o, best = 0, best_lo = 1, lo = 0, run = 0;
    for (o = 0; o < 4u; o++) {
        if (mask & (1u << o)) {
            if (run == 0u)
                lo = o;
            run++;
            if (run > best) {
                best = run;
                best_lo = lo;
            }
        } else {
            run = 0;
        }
    }
    return best ? best_lo + (best - 1u) / 2u : 1u;
}

static void receive(void)
{
    uint32_t s = PRBS_SEED, k, n = P->words, errors = 0, first = 0xFFFFFFFFu, mask, off;
    if (n > MAX_WORDS)
        n = MAX_WORDS;
    mask = train();
    off = P->arg[0] ? 0u : pick(mask);
    while (!(REG(PIO_FSTAT) & FSTAT_RXEMPTY(0)))
        (void)REG(PIO_RXF(0));
    probe_load(RX_OFFSET, p8_rx_program, sizeof p8_rx_program / 2u);
    REG(PIO_MEM(RX_OFFSET + RX_NOP)) = NOP_DELAY(1u + off);
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(RX_OFFSET, RX_OFFSET + 5u);
    REG(PIO_CTRL) = CTRL_RESTART(0);
    REG(SM_INSTR(0)) = RX_OFFSET; /* jmp RX_OFFSET */
    REG(PIO_CTRL) = 1u;
    for (k = 0; k < n; k++) {
        uint32_t want = probe_prbs(&s), e = probe_popcount(get() ^ want);
        if (e && first == 0xFFFFFFFFu)
            first = k;
        errors += e;
    }
    R->errors = errors;
    R->first_bad = first;
    R->words = n;
    R->value[0] = mask;
    R->value[1] = off;
    R->magic = RESULT_MAGIC;
}

void reset_handler(uint32_t role)
{
    probe_bss();
    probe_io_init(0, 2);
    if (role == 1u)
        send();
    else
        receive();
    for (;;)
        __asm volatile("wfi");
}

static void default_handler(void)
{
    for (;;)
        ;
}

__attribute__((section(".vectors"), used)) static void (*const vectors[16])(void) = {
    (void (*)(void))&__stack_top,
    (void (*)(void))reset_handler,
    default_handler, default_handler, default_handler, default_handler, default_handler,
    default_handler, default_handler, default_handler, default_handler, default_handler,
    default_handler, default_handler, default_handler, default_handler,
};
