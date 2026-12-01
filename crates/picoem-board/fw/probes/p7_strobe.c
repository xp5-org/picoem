/*
 * Probe P7, HLD section 9.3, clocking A: a strobe-signalled 8-bit PIO link between two RP2350s
 * on their own clocks.
 *
 * The board starts part A with r0 = 1, the sender, and part B with r0 = 2, the receiver. GP0 to
 * GP7 of A drive GP0 to GP7 of B, and GP8 of A drives GP8 of B as the strobe. The sender sends
 * params.words words of xorshift32 data, a byte per strobe; the receiver takes each byte when it
 * sees the strobe and compares the words with the same stream. The data and the strobe come from
 * the same part and drift together, so the link must be clean at any clock difference and any
 * starting phase, with input edges inside the receiver's sampling window resolved either way.
 */
#include "probes.h"
#include "pio_p7_tx.h"
#include "pio_p7_rx.h"

#define PRBS_SEED 0x2468ACE1u
/* Loop passes the sender waits before its first strobe, so the receiver's state machine runs
 * first; about 3 clocks a pass. */
#define START_WAIT 2000u

static volatile struct probe_params *const P = (volatile struct probe_params *)PARAMS_ADDR;
static volatile struct probe_result *const R = (volatile struct probe_result *)RESULT_ADDR;

static void put(uint32_t w)
{
    while (REG(PIO_FSTAT) & FSTAT_TXFULL(0))
        ;
    REG(PIO_TXF(0)) = w;
}

static void send(void)
{
    uint32_t s = PRBS_SEED, i, n = P->words;
    for (i = 0; i < START_WAIT; i++)
        __asm volatile("nop");
    probe_load(0, p7_tx_program, sizeof p7_tx_program / 2u);
    REG(SM_CLKDIV(0)) = 1u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(4, 6);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_TX | SHIFT_OUT_RIGHT | SHIFT_AUTOPULL;
    REG(SM_PINCTRL(0)) = PIN_SET(8, 1) | PIN_OUT(0, 8);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    put(0x000000FFu);
    for (i = 0; i < n; i++)
        put(probe_prbs(&s));
    R->words = n;
    R->magic = RESULT_MAGIC;
}

static void receive(void)
{
    uint32_t s = PRBS_SEED, k, n = P->words, errors = 0, first = 0xFFFFFFFFu;
    probe_load(0, p7_rx_program, sizeof p7_rx_program / 2u);
    REG(SM_CLKDIV(0)) = 1u << 16;
    REG(SM_EXECCTRL(0)) = EXEC_WRAP(0, 2);
    REG(SM_SHIFTCTRL(0)) = SHIFT_FJOIN_RX | SHIFT_IN_RIGHT | SHIFT_AUTOPUSH;
    REG(SM_PINCTRL(0)) = PIN_IN(0);
    REG(SM_INSTR(0)) = 0x0000u; /* jmp 0 */
    REG(PIO_CTRL) = 1u;
    for (k = 0; k < n; k++) {
        uint32_t want = probe_prbs(&s), got, e;
        while (REG(PIO_FSTAT) & FSTAT_RXEMPTY(0))
            ;
        got = REG(PIO_RXF(0));
        e = probe_popcount(got ^ want);
        if (e && first == 0xFFFFFFFFu)
            first = k;
        errors += e;
    }
    R->errors = errors;
    R->first_bad = first;
    R->words = n;
    R->magic = RESULT_MAGIC;
}

void reset_handler(uint32_t role)
{
    probe_bss();
    probe_io_init(0, 9);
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
