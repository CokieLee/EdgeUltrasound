#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PIN_FILE="${PIN_FILE:-flash.pcf}"
mkdir -p build
yosys -l build/synth.log -p '
    read_verilog -I. -sv rtl/spi_byte_link.sv rtl/flash_byte.sv rtl/flash_frame.sv rtl/rf_preprocess.sv rtl/ann_v2_core.sv rtl/top_ann_preprocess.sv
    synth_ice40 -top top_ann_preprocess -dsp -json build/top_ann_preprocess.json
    check -assert
    stat
'
nextpnr-ice40 --up5k --package sg48 --freq 12 \
    --pcf "$PIN_FILE" --json build/top_ann_preprocess.json --asc build/top_ann_preprocess.asc \
    2>&1 | tee build/pnr.log
icepack build/top_ann_preprocess.asc build/top_ann_preprocess.pending.bin
test -s build/top_ann_preprocess.pending.bin
mv build/top_ann_preprocess.pending.bin build/top_ann_preprocess.bin
echo 'Built build/top_ann_preprocess.bin'
