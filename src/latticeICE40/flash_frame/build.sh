#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PIN_FILE="${PIN_FILE:-flash.pcf}"
mkdir -p build
yosys -l build/synth.log -p '
    read_verilog -I. -sv rtl/spi_byte_link.sv rtl/flash_byte.sv rtl/flash_frame.sv rtl/top_flash_frame.sv
    synth_ice40 -top top_flash_frame -dsp -json build/top_flash_frame.json
    check -assert
    stat
'
nextpnr-ice40 --up5k --package sg48 --freq 12 \
    --pcf "$PIN_FILE" --json build/top_flash_frame.json --asc build/top_flash_frame.asc \
    2>&1 | tee build/pnr.log
icepack build/top_flash_frame.asc build/top_flash_frame.pending.bin
test -s build/top_flash_frame.pending.bin
mv build/top_flash_frame.pending.bin build/top_flash_frame.bin
echo 'Built build/top_flash_frame.bin'
