# UPduino full-frame flash test

This test uses the stock single-lane SPI wiring, FT232H and 12 MHz clock on
GPIO 20. Use the same WSL USB attachment as for the scratch-page diagnostic.

The input is a reduced, selected RF frame in model event order. The exporter
accepts signed int16 arrays with shape (8, 64, 250), or (8, 64, 256) with six
trailing zero pads per channel. It exports 256,000 bytes of little-endian int16
in event, channel, sample order. This matches the RF payload from the ESP32
preprocessing benchmark. The flash image has no NumPy header.

## Run

From this project directory in WSL, set the path to the existing reduced frame.

```bash
rf='/mnt/c/Users/ethan/Documents/Duke/Classes/Neuromorphic/Stanford_Murine_Processed_RFData_SNNV2/skip8_V2.1_1127/unprocessed/rat01_frame00.npy'

bash sim/run.sh
bash build.sh
python3 host/flash_frame.py prepare "$rf" build/rat01_frame00.bin
iceprog build/top_flash_frame.bin
iceprog -o 1M build/rat01_frame00.bin
python3 host/flash_frame.py verify build/rat01_frame00.bin
```

Install host dependencies from requirements.txt if needed. The simulation
uses Icarus Verilog. The bitstream build uses Yosys, nextpnr-ice40 and icepack.

The first iceprog command installs the diagnostic bitstream at address 0. The
second writes the frame at 0x100000 and verifies it via the FTDI programmer.
Reserve 0x100000–0x13ffff for this test. With 64 KiB erases, staging the frame
erases those four sectors. The existing scratch-page test at 0x3ff000 is in a
separate sector. Use the offset command as shown and avoid a bulk erase.

## Verification

The Python verifier computes CRC-32 locally from the image and sends the FPGA
an identity check and start command. After the FTDI releases the shared bus,
the FPGA wakes the flash, checks its JEDEC ID, and reads one contiguous
256,000-byte burst from 0x100000. The FPGA accumulates CRC-32 one byte at a
time. It releases the bus and returns its byte count and CRC. No frame data is
uploaded over the application link, and the FPGA needs no frame-sized buffer.

A matching byte count and CRC produce `PASS: whole-frame flash read`.
The testbench models the FTDI host and flash and checks the full burst,
including its address, length, CRC and bus handoff. The project tests storage
and readout. It does not run preprocessing or inference.
