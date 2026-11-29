#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PIN_FILE="${PIN_FILE:-flash.pcf}"
mkdir -p build
yosys -l build/synth.log -p '
    read_verilog -I. -sv rtl/spi_byte_link.sv rtl/flash_byte.sv rtl/flash_operation.sv rtl/top_load_flash.sv
    synth_ice40 -top top_load_flash -dsp -json build/top_load_flash.json
    check -assert
    stat
'
nextpnr-ice40 --up5k --package sg48 --freq 12 \
    --pcf "$PIN_FILE" --json build/top_load_flash.json --asc build/top_load_flash.asc \
    2>&1 | tee build/pnr.log
icepack build/top_load_flash.asc build/top_load_flash.pending.bin
test -s build/top_load_flash.pending.bin
mv build/top_load_flash.pending.bin build/top_load_flash.bin
echo 'Built build/top_load_flash.bin'
