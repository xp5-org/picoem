/* bus4 kernel images: the entry function first, at KERNEL_ADDR; no data or bss. */
MEMORY { ram (rx) : ORIGIN = 0x20040000, LENGTH = 0x4000 }
ENTRY(kernel)
SECTIONS
{
    .text : { KEEP(*(.entry)) *(.text*) *(.rodata*) } > ram
    /DISCARD/ : { *(.data*) *(.bss*) *(COMMON) *(.ARM.attributes) *(.comment) }
}
