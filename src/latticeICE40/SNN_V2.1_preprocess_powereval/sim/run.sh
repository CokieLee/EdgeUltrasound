#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 sim/vectors.py
iverilog -g2012 -I . -s tb_snn_preprocess -o build/tb_snn_preprocess \
    rtl/spi_byte_link.sv rtl/flash_byte.sv rtl/flash_frame.sv rtl/rf_preprocess.sv \
    rtl/snn_v2_core.sv rtl/top_snn_preprocess.sv sim/tb_snn_preprocess.sv
vvp build/tb_snn_preprocess
