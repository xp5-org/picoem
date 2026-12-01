/*
 * bus4 worker resident firmware, RP2350 core 0 from SRAM, no SDK.
 *
 * The board loads this image at 0x20000000 and starts the reset vector with r0 set to the
 * worker's bus id, 1 to 4. It sets up PIO0 with the receive, send and token programs, DMA
 * channel 0 for payloads, DMA channel 1 for results, and the PIO0 IRQ 0 handler; then it waits
 * for the host's START packet, which follows the kernel and the task's data.
 *
 * Bus rules this code keeps:
 * - Every header on the bus raises PIO IRQ 0 here, own packets included. The handler arms DMA
 *   for the payload, into memory when the packet is for this worker or for all, else into one
 *   discard word, and only then lets the receive machine release nBUSY.
 * - A token edge raises PIO IRQ 1. The handler sends the queued results, each as a header from
 *   the CPU, a wait for nBUSY high, then the payload by DMA channel 1 from the slot's out buffer;
 *   waits for the send machine to release the bus; waits the guard; toggles TOK_OUT; and clears
 *   the flag.
 * - While the handler waits on the bus it serves IRQ 0 itself, since a nested PIO0 interrupt of
 *   the same priority is not taken.
 * - Items arrive into two slots that are computed in turn; a slot is full once DMA channel 0
 *   has finished the transfer into it. The kernel writes the result after the item number in the
 *   slot's out buffer, which stays untouched until the result has been sent, since the host sends
 *   that slot's next item only after the result.
 * - Fault STUCK_D0, for the negative test only, gives D0 to SIO and drives it low from START
 *   on, a pin set up wrong, so the next packet on the bus fights it.
 * - Fault EARLY_TOKEN, for the negative test only, passes the token as soon as DMA has written
 *   the last word of a result, while the send machine still has up to 20 bytes to put out.
 * - MARK0 is high while computing, MARK1 while serving a header, MARK2 while holding the token,
 *   MARK3 while waiting for a block. The interrupt handler drops MARK0 and MARK3 while it runs,
 *   and serving a header drops MARK2, so at most one mark is high at a time.
 */
#include <stdint.h>
#include "bus4.h"
#include "pio_rx.h"
#include "pio_tx.h"
#include "pio_tok.h"

#define REG(a) (*(volatile uint32_t *)(a))

#define SIO_BASE      0xD0000000u
#define SIO_GPIO_IN   (SIO_BASE + 0x004u)
#define SIO_GPIO_OUT  (SIO_BASE + 0x010u)
#define SIO_OUT_SET   (SIO_BASE + 0x018u)
#define SIO_OUT_CLR   (SIO_BASE + 0x020u)
#define SIO_OUT_XOR   (SIO_BASE + 0x028u)
#define SIO_OE_SET    (SIO_BASE + 0x038u)

#define RESETS_BASE   0x40020000u
#define RESETS_DONE   (RESETS_BASE + 0x008u)
#define RESETS_CLR    (RESETS_BASE + 0x3000u)
#define RESET_BITS    ((1u << 2) | (1u << 6) | (1u << 9) | (1u << 11))

#define IO_CTRL(n)    (0x40028000u + 0x004u + 8u * (n))
#define PADS_GPIO(n)  (0x40038000u + 0x004u + 4u * (n))
#define FUNC_SIO      5u
#define FUNC_PIO0     6u

#define PIO0          0x50200000u
#define PIO_CTRL      (PIO0 + 0x000u)
#define PIO_FSTAT     (PIO0 + 0x004u)
#define PIO_FDEBUG    (PIO0 + 0x008u)
#define PIO_TXF(n)    (PIO0 + 0x010u + 4u * (n))
#define PIO_RXF(n)    (PIO0 + 0x020u + 4u * (n))
#define PIO_IRQ       (PIO0 + 0x030u)
#define PIO_MEM(n)    (PIO0 + 0x048u + 4u * (n))
#define SM_CLKDIV(n)  (PIO0 + 0x0C8u + 0x18u * (n))
#define SM_EXECCTRL(n) (PIO0 + 0x0CCu + 0x18u * (n))
#define SM_SHIFTCTRL(n) (PIO0 + 0x0D0u + 0x18u * (n))
#define SM_INSTR(n)   (PIO0 + 0x0D8u + 0x18u * (n))
#define SM_PINCTRL(n) (PIO0 + 0x0DCu + 0x18u * (n))
#define PIO_INTE0     (PIO0 + 0x170u)

#define DMA_READ(n)   (0x50000000u + 0x40u * (n))
#define DMA_WRITE(n)  (0x50000004u + 0x40u * (n))
#define DMA_COUNT(n)  (0x50000008u + 0x40u * (n))
#define DMA_CTRL(n)   (0x5000000Cu + 0x40u * (n))
#define DMA_EN        1u
#define DMA_WORDS     (2u << 2)
#define DMA_INCR_READ (1u << 4)
#define DMA_INCR_WRITE (1u << 6)
#define DMA_CHAIN(n)  ((n) << 13)
#define DMA_TREQ(n)   ((n) << 17)
#define DMA_BUSY      (1u << 26)
#define DREQ_PIO0_TX1 1u
#define DREQ_PIO0_RX0 4u

#define VTOR          0xE000ED08u
#define NVIC_ISER0    0xE000E100u
#define IRQ_PIO0_0    15u

#define RX_OFF  0u
#define TX_OFF  (RX_OFF + sizeof bus_rx_program / 2u)
#define TOK_OFF (TX_OFF + sizeof bus_tx_program / 2u)

struct result {
    uint32_t slot;
    uint32_t len;
};

extern uint32_t __bss_start, __bss_end, __stack_top;

static uint32_t my_id;
static volatile uint32_t slot_state[2];
static volatile int32_t dma_slot = -1;
static volatile uint32_t start_seen;
static volatile uint32_t discard;
static volatile struct result txq[8];
static volatile uint32_t txq_head, txq_tail;
static volatile struct params *const P = (volatile struct params *)PARAMS_ADDR;

static void mark_on(uint32_t m) { REG(SIO_OUT_SET) = 1u << (PIN_MARK0 + m); }
static void mark_off(uint32_t m) { REG(SIO_OUT_CLR) = 1u << (PIN_MARK0 + m); }

static void load_program(uint32_t off, const uint16_t *prog, uint32_t n)
{
    uint32_t i;
    for (i = 0; i < n; i++) {
        uint32_t w = prog[i];
        if ((w & 0xE000u) == 0u)
            w = (w & ~0x1Fu) | (((w & 0x1Fu) + off) & 0x1Fu);
        REG(PIO_MEM(off + i)) = w;
    }
}

static uint32_t rx_word(void)
{
    while (REG(PIO_FSTAT) & (1u << 8))
        ;
    return REG(PIO_RXF(0));
}

static int fault_here(uint32_t f)
{
    return (P->magic == PARAMS_MAGIC) && (P->faults & f) && (P->fault_id == my_id || P->fault_id == DEST_ALL);
}

static void service_rx(void)
{
    uint32_t w0, w1, dest, op, len, mine;
    uint32_t held = REG(SIO_GPIO_OUT) & (1u << (PIN_MARK0 + 2u));
    REG(SIO_OUT_CLR) = held;
    mark_on(1);
    w0 = rx_word();
    w1 = rx_word();
    dest = w0 & 0xFFu;
    op = (w0 >> 8) & 0xFFu;
    len = w0 >> 16;
    mine = dest == my_id || dest == DEST_ALL;
    if (!(mine && op == OP_BLOCK && fault_here(FAULT_NO_DMA))) {
        REG(DMA_READ(0)) = PIO_RXF(0);
        REG(DMA_WRITE(0)) = mine ? w1 : (uint32_t)&discard;
        REG(DMA_COUNT(0)) = len / 4u;
        REG(DMA_CTRL(0)) = DMA_EN | DMA_WORDS | (mine ? DMA_INCR_WRITE : 0u) | DMA_CHAIN(0u) | DMA_TREQ(DREQ_PIO0_RX0);
    }
    if (mine && op == OP_BLOCK) {
        int32_t s = w1 == SLOT1_ADDR;
        slot_state[s] = 1;
        dma_slot = s;
    }
    if (mine && op == OP_START)
        start_seen = 1;
    REG(PIO_TXF(0)) = len - 1u;
    REG(PIO_IRQ) = 1u;
    mark_off(1);
    REG(SIO_OUT_SET) = held;
}

static void serve_while(uint32_t reg, uint32_t mask, uint32_t want)
{
    while ((REG(reg) & mask) != want) {
        if (REG(PIO_IRQ) & 1u)
            service_rx();
    }
}

static void tx_wait_done(void)
{
    serve_while(PIO_FDEBUG, 1u << 25, 1u << 25);
}

/*
 * The payload's count goes to the send machine first, then DMA feeds the words. The stall flag
 * is cleared once DMA has written the last word, so the next stall is the machine's pull after
 * it has released the bus.
 */
static void send_result(const volatile struct result *r)
{
    REG(PIO_TXF(1)) = 7u;
    REG(PIO_TXF(1)) = DEST_HOST | (OP_RESULT << 8) | (r->len << 16);
    REG(PIO_TXF(1)) = my_id;
    REG(PIO_FDEBUG) = 1u << 25;
    tx_wait_done();
    serve_while(SIO_GPIO_IN, 1u << PIN_BUSY, 1u << PIN_BUSY);
    REG(PIO_TXF(1)) = r->len - 1u;
    REG(DMA_READ(1)) = r->slot ? OUT1_ADDR : OUT0_ADDR;
    REG(DMA_WRITE(1)) = PIO_TXF(1);
    REG(DMA_COUNT(1)) = r->len / 4u;
    REG(DMA_CTRL(1)) = DMA_EN | DMA_WORDS | DMA_INCR_READ | DMA_CHAIN(1u) | DMA_TREQ(DREQ_PIO0_TX1);
    serve_while(DMA_CTRL(1), DMA_BUSY, 0u);
    if (fault_here(FAULT_EARLY_TOKEN))
        return;
    REG(PIO_FDEBUG) = 1u << 25;
    tx_wait_done();
}

static void send_queued(void)
{
    uint32_t n = 0;
    while (txq_head != txq_tail && n < 4u) {
        send_result(&txq[txq_tail]);
        txq_tail = (txq_tail + 1u) & 7u;
        n++;
    }
}

static void service_token(void)
{
    uint32_t i, g;
    mark_on(2);
    send_queued();
    g = P->magic == PARAMS_MAGIC ? P->guard : 8u;
    for (i = 0; i < g; i++)
        __asm volatile("nop");
    REG(SIO_OUT_XOR) = 1u << PIN_TOKOUT;
    REG(PIO_IRQ) = 2u;
    mark_off(2);
}

void pio0_irq0(void)
{
    uint32_t held = REG(SIO_GPIO_OUT) & (9u << PIN_MARK0);
    REG(SIO_OUT_CLR) = held;
    for (;;) {
        uint32_t f = REG(PIO_IRQ);
        if (f & 1u)
            service_rx();
        else if (f & 2u)
            service_token();
        else
            break;
    }
    REG(SIO_OUT_SET) = held;
}

static void init_hw(void)
{
    uint32_t n;
    REG(RESETS_CLR) = RESET_BITS;
    while ((REG(RESETS_DONE) & RESET_BITS) != RESET_BITS)
        ;
    for (n = 0; n < 16u; n++) {
        REG(PADS_GPIO(n)) = (1u << 6) | (1u << 4) | (1u << 1);
        REG(IO_CTRL(n)) = n <= PIN_TOKIN ? FUNC_PIO0 : FUNC_SIO;
    }
    REG(SIO_OUT_CLR) = 0xFu << PIN_MARK0 | 1u << PIN_TOKOUT;
    REG(SIO_OE_SET) = 0xFu << PIN_MARK0 | 1u << PIN_TOKOUT;

    load_program(RX_OFF, bus_rx_program, sizeof bus_rx_program / 2u);
    load_program(TX_OFF, bus_tx_program, sizeof bus_tx_program / 2u);
    load_program(TOK_OFF, bus_tok_program, sizeof bus_tok_program / 2u);

    for (n = 0; n < 3u; n++)
        REG(SM_CLKDIV(n)) = 1u << 16;

    /* RX: side-set drives the nBUSY direction; shift right, autopush at 32. */
    REG(SM_EXECCTRL(0)) = (1u << 29) | ((TX_OFF - 1u) << 12) | (RX_OFF << 7);
    REG(SM_SHIFTCTRL(0)) = (1u << 16) | (1u << 18) | (1u << 19);
    REG(SM_PINCTRL(0)) = (1u << 29) | (1u << 26) | (0u << 15) | (PIN_BUSY << 10) | (PIN_BUSY << 5);
    REG(SM_INSTR(0)) = 0xE000u;
    REG(SM_INSTR(0)) = RX_OFF;

    /* TX: side-set is the STB level; autopull at 32, shift right. */
    REG(SM_EXECCTRL(1)) = ((TOK_OFF - 1u) << 12) | (TX_OFF << 7);
    REG(SM_SHIFTCTRL(1)) = (1u << 17) | (1u << 18) | (1u << 19);
    REG(SM_PINCTRL(1)) = (1u << 29) | (1u << 26) | (8u << 20) | (PIN_STB << 10) | (PIN_STB << 5);
    REG(SM_INSTR(1)) = TX_OFF;

    REG(SM_EXECCTRL(2)) = ((TOK_OFF + sizeof bus_tok_program / 2u - 1u) << 12) | (TOK_OFF << 7);
    REG(SM_INSTR(2)) = TOK_OFF;

    REG(PIO_INTE0) = (1u << 8) | (1u << 9);
    REG(VTOR) = 0x20000000u;
    REG(NVIC_ISER0) = 1u << IRQ_PIO0_0;
    REG(PIO_CTRL) = 0x7u;
}

static void work(void)
{
    uint32_t s = 0;
    for (;;) {
        const uint32_t *slot;
        uint32_t *out;
        uint32_t head, len;
        mark_on(3);
        for (;;) {
            __asm volatile("cpsid i");
            if (slot_state[s] == 1u && dma_slot == (int32_t)s && !(REG(DMA_CTRL(0)) & DMA_BUSY))
                slot_state[s] = 2u;
            __asm volatile("cpsie i");
            if (slot_state[s] == 2u)
                break;
        }
        mark_off(3);
        mark_on(0);
        slot = (const uint32_t *)(s ? SLOT1_ADDR : SLOT0_ADDR);
        out = (uint32_t *)(s ? OUT1_ADDR : OUT0_ADDR);
        out[0] = slot[0];
        len = ((kernel_fn)(P->entry | 1u))(P, slot + 1, out + 1);
        mark_off(0);
        __asm volatile("cpsid i");
        head = txq_head;
        txq[head].slot = s;
        txq[head].len = len + 4u;
        txq_head = (head + 1u) & 7u;
        slot_state[s] = 0;
        __asm volatile("cpsie i");
        s ^= 1u;
    }
}

void reset_handler(uint32_t id)
{
    volatile uint32_t *p;
    for (p = &__bss_start; p < &__bss_end; p++)
        *p = 0;
    my_id = id;
    dma_slot = -1;
    init_hw();
    for (;;) {
        __asm volatile("cpsid i");
        if (start_seen && !(REG(DMA_CTRL(0)) & DMA_BUSY) && P->magic == PARAMS_MAGIC) {
            __asm volatile("cpsie i");
            break;
        }
        __asm volatile("cpsie i");
    }
    if (fault_here(FAULT_STUCK_D0)) {
        REG(IO_CTRL(0)) = FUNC_SIO;
        REG(SIO_OUT_CLR) = 1u;
        REG(SIO_OE_SET) = 1u;
    }
    work();
}

static void default_handler(void)
{
    for (;;)
        ;
}

__attribute__((section(".vectors"), used)) static void (*const vectors[48])(void) = {
    (void (*)(void))&__stack_top,
    (void (*)(void))reset_handler,
    default_handler, default_handler, default_handler, default_handler, default_handler,
    default_handler, default_handler, default_handler, default_handler, default_handler,
    default_handler, default_handler, default_handler, default_handler,
    [16 + IRQ_PIO0_0] = pio0_irq0,
};
