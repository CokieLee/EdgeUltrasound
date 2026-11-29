#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 sim/vectors.py
iverilog -g2012 -I . -s tb_ann_preprocess -o build/tb_ann_preprocess \
    rtl/spi_byte_link.sv rtl/flash_byte.sv rtl/flash_frame.sv rtl/rf_preprocess.sv \
    rtl/ann_v2_core.sv rtl/top_ann_preprocess.sv sim/tb_ann_preprocess.sv
vvp build/tb_ann_preprocess
