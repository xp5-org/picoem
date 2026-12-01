/* Shared by the bus4 worker firmware and its kernel; mirrored in picoem-board src/bus4.rs. */
#ifndef BUS4_H
#define BUS4_H
#include <stdint.h>

#define KERNEL_ADDR    0x20040000u
#define PARAMS_ADDR    0x20044000u
#define DATA_ADDR      0x20045000u
#define SLOT0_ADDR     0x2004A000u
#define SLOT1_ADDR     0x2004B000u
#define OUT0_ADDR      0x2004C000u
#define OUT1_ADDR      0x2004E000u

#define OP_LOAD   1u
#define OP_START  2u
#define OP_BLOCK  3u
#define OP_RESULT 4u

#define DEST_HOST  0u
#define DEST_ALL   0xFFu

#define FAULT_STUCK_D0    1u
#define FAULT_NO_DMA      2u
#define FAULT_EARLY_TOKEN 4u

#define PIN_STB    8u
#define PIN_BUSY   9u
#define PIN_TOKIN  10u
#define PIN_TOKOUT 11u
#define PIN_MARK0  12u

#define PARAMS_MAGIC 0xB0554A02u

/* The START payload. data points at the task's broadcast data; a holds the task's arguments. */
struct params {
    uint32_t magic;
    uint32_t guard;
    uint32_t faults;
    uint32_t fault_id;
    uint32_t entry;
    uint32_t data;
    uint32_t a[4];
};

/*
 * A kernel takes one item's payload, after its item number, and writes its result to out, which
 * holds up to 8188 bytes. It returns the result's length in bytes, a multiple of 4.
 */
typedef uint32_t (*kernel_fn)(const volatile struct params *p, const uint32_t *in, uint32_t *out);

#endif
