@ pingpong.S: stage 0 firmware of picoem-board, run from SRAM at 0x20000000 on core 0.
@ GPIO0 is the input, GPIO1 the output. Each change seen on GPIO0 toggles GPIO1 once.
@ r4 is set by the board: non-zero makes this chip toggle GPIO1 once at start, the first ping.
@ Rebuild: arm-none-eabi-as -mcpu=cortex-m33 -mthumb pingpong.S -o pingpong.o
@          arm-none-eabi-objcopy -O binary pingpong.o pingpong.bin
    .syntax unified
    .thumb
    .text
start:
    ldr   r0, =0xd0000000       @ SIO
    movs  r1, #1                @ GPIO0 mask
    movs  r2, #2                @ GPIO1 mask
    str   r2, [r0, #0x38]       @ GPIO_OE_SET
    ldr   r3, [r0, #4]          @ GPIO_IN
    ands  r3, r1                @ last input level
    cmp   r4, #0
    beq   wait
    str   r2, [r0, #0x28]       @ GPIO_OUT_XOR: the first ping
wait:
    ldr   r5, [r0, #4]
    ands  r5, r1
    cmp   r5, r3
    beq   wait
    mov   r3, r5
    str   r2, [r0, #0x28]       @ GPIO_OUT_XOR: answer
    b     wait
    .ltorg
