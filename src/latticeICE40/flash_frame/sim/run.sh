#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p build
iverilog -g2012 -s tb_flash_frame -o build/tb_flash_frame rtl/flash_byte.sv rtl/flash_frame.sv rtl/spi_byte_link.sv rtl/top_flash_frame.sv sim/tb_flash_frame.sv
vvp build/tb_flash_frame
