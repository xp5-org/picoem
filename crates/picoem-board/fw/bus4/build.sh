#!/bin/sh
# Builds the bus4 worker firmware into OUT: resident.bin, kernel_corr.bin, kernel_tile.bin and
# size.json.
#
#   build.sh OUT
#
# Needs the Arm GNU toolchain in TC and pioasm in PIOASM, both set by the caller. pioasm turns
# each .pio file into hex words, which become a C array of the same name.
set -eu
out=${1:?usage: build.sh OUT}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for p in rx tx tok; do
    "$PIOASM" -o hex "$here/$p.pio" "$out/$p.hex"
    {
        printf 'static const uint16_t bus_%s_program[] = {\n' "$p"
        sed 's/^\(.*\)$/    0x\1,/' "$out/$p.hex"
        printf '};\n'
    } >"$out/pio_$p.h"
done
cflags="-mcpu=cortex-m33 -mthumb -O2 -ffreestanding -nostdlib -Wall -Wextra -Werror -Wl,--no-warn-rwx-segments -I$here -I$out"
"$TC/bin/arm-none-eabi-gcc" $cflags -T "$here/resident.ld" -o "$out/resident.elf" "$here/resident.c"
for k in corr tile; do
    "$TC/bin/arm-none-eabi-gcc" $cflags -T "$here/kernel.ld" -o "$out/kernel_$k.elf" "$here/kernel_$k.c"
done
for e in resident kernel_corr kernel_tile; do
    "$TC/bin/arm-none-eabi-objcopy" -O binary "$out/$e.elf" "$out/$e.bin"
done
slots=$(cat "$out"/rx.hex "$out"/tx.hex "$out"/tok.hex | wc -l)
set -- $("$TC/bin/arm-none-eabi-size" "$out/resident.elf" | tail -n 1)
rt=$1 rd=$2 rb=$3
set -- $("$TC/bin/arm-none-eabi-size" "$out/kernel_corr.elf" | tail -n 1)
kc=$1
set -- $("$TC/bin/arm-none-eabi-size" "$out/kernel_tile.elf" | tail -n 1)
printf '{"resident": {"text": %s, "data": %s, "bss": %s}, "kernel_corr": {"text": %s}, "kernel_tile": {"text": %s}, "pio_slots": %s}\n' \
    "$rt" "$rd" "$rb" "$kc" "$1" "$slots" >"$out/size.json"
cat "$out/size.json"
