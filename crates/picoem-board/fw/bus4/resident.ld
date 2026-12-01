/* bus4 resident image: vectors first at the start of SRAM, below the kernel. */
MEMORY { ram (rwx) : ORIGIN = 0x20000000, LENGTH = 0x40000 }
ENTRY(reset_handler)
SECTIONS
{
    .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) } > ram
    .data : { *(.data*) } > ram
    .bss (NOLOAD) : { . = ALIGN(4); __bss_start = .; *(.bss*) *(COMMON) . = ALIGN(4); __bss_end = .; } > ram
    __stack_top = 0x20080000;
}
