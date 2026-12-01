/*
 * Probe P1, HLD section 9.3: a PIO UART burst between two RP2350s with no resynchronisation.
 *
 * The board starts part A with r0 = 1, the sender, and part B with r0 = 2, the receiver; GP0
 * of A drives GP0 of B. The sender drives the line high for IDLE_WORDS words, then sends one
 * 32-bit word whose bit 0 is the start bit and the rest ones, followed by params.words words of
 * xorshift32 data and two idle words. The receiver samples every 50 system clocks from the middle of the first
 * bit after the start bit and compares each word with the same stream, so its result counts the
 * bit errors of a link whose sample point drifts by the parts' clock difference: zero with equal
 * clocks, errors once the drift passes half a bit, about 5 000 bits at 100 ppm apart.
 */
#include "probes.h"
#include "pio_p1_tx.h"
#include "pio_p1_rx.h"

#define PRBS_SEED 0x12345678u
#define IDLE_WORDS 8u

static volatile struct probe_params *const P = (volatile struct probe_params *)PARAMS_ADDR;
static volatile struct probe_result *const R = (volatile struct probe_result *)RESULT_ADDR;

static void send(void)
{
    uint32_t s = PRBS_SEED, i, n = P->words;
    probe_load(0, p1_tx_program, sizeof p1_tx_program / 2u);
    REG(SM_CLKDIV(0)) = 2u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(1, 1);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_TX | SHIFT_OUT_RIGHT | SHIFT_AUTOPULL;
    REG(SM_PINCTRL(0)) = PIN_SET(0, 1) | PIN_OUT(0, 1);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    for (i = 0; i < IDLE_WORDS + 1u + n + 2u; i++) {
        uint32_t w;
        if (i < IDLE_WORDS || i >= IDLE_WORDS + 1u + n)
            w = 0xFFFFFFFFu;
        else if (i == IDLE_WORDS)
            w = 0xFFFFFFFEu;
        else
            w = probe_prbs(&s);
        while (REG(PIO_FSTAT) & FSTAT_TXFULL(0))
            ;
        REG(PIO_TXF(0)) = w;
    }
    R->words = n;
    R->magic = RESULT_MAGIC;
}

static void receive(void)
{
    uint32_t s = PRBS_SEED, k, n = P->words, prev = 0xFFFFFFFEu, errors = 0, first = 0xFFFFFFFFu;
    probe_load(0, p1_rx_program, sizeof p1_rx_program / 2u);
    REG(SM_CLKDIV(0)) = 2u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(4, 4);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_RX | SHIFT_IN_RIGHT | SHIFT_AUTOPUSH;
    REG(SM_PINCTRL(0)) = PIN_IN(0);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    for (k = 0; k < n; k++) {
        uint32_t next = probe_prbs(&s), want = (prev >> 1) | (next << 31), got, e;
        while (REG(PIO_FSTAT) & FSTAT_RXEMPTY(0))
            ;
        got = REG(PIO_RXF(0));
        e = probe_popcount(got ^ want);
        if (e && first == 0xFFFFFFFFu)
            first = k;
        errors += e;
        prev = next;
    }
    R->errors = errors;
    R->first_bad = first;
    R->words = n;
    R->magic = RESULT_MAGIC;
}

void reset_handler(uint32_t role)
{
    probe_bss();
    probe_io_init(0, 1);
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
