#!/bin/sh
# Builds the board probe firmware of HLD section 9.3 into OUT: one image per probe, pN_*.bin.
#
#   build.sh OUT
#
# Needs the Arm GNU toolchain in TC and pioasm in PIOASM, both set by the caller. pioasm turns
# each .pio file into hex words, which become a C array named after the file.
set -eu
out=${1:?usage: build.sh OUT}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for f in "$here"/*.pio; do
    p=$(basename "$f" .pio)
    "$PIOASM" -o hex "$f" "$out/$p.hex"
    {
        printf 'static const uint16_t %s_program[] = {\n' "$p"
        sed 's/^\(.*\)$/    0x\1,/' "$out/$p.hex"
        printf '};\n'
    } >"$out/pio_$p.h"
done
cflags="-mcpu=cortex-m33 -mthumb -O2 -ffreestanding -nostdlib -Wall -Wextra -Werror -Wl,--no-warn-rwx-segments -I$here -I$out"
for c in "$here"/p[0-9]_*.c; do
    e=$(basename "$c" .c)
    "$TC/bin/arm-none-eabi-gcc" $cflags -T "$here/probes.ld" -o "$out/$e.elf" "$c"
    "$TC/bin/arm-none-eabi-objcopy" -O binary "$out/$e.elf" "$out/$e.bin"
    echo "$e: $(wc -c <"$out/$e.bin") bytes"
done
