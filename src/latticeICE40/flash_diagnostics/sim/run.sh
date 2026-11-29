#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p build
iverilog -g2012 -s tb_flash -o build/tb_flash rtl/flash_byte.sv rtl/flash_operation.sv sim/tb_flash.sv
vvp build/tb_flash
