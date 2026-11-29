# UPduino — load into flash

A small experiment for the factory flash configuration of the UPduino v3.1. It checks the path from the laptop through the onboard FT232H to the FPGA, then from the FPGA to the W25Q32 SPI flash and back. Use the verified 12 MHz OSC connection to GPIO 20 and keep the device attached to WSL.

The SystemVerilog design checks for JEDEC ID `EF 40 16`, reads the target bytes, checks write-enable, runs Page Program, waits for the flash to finish, and reads the programmed 32 bytes back. The host sends a pattern containing alternating bits, walking bits and mixed values and compares the returned bytes exactly. Use read-only mode after a full power cycle to verify persistence.

The FPGA accepts only 16 aligned scratch pages from `0x3FF000` through `0x3FFF00`. It programs the first 32 bytes of a page and refuses if any of them are nonblank. It contains no erase command. This reserves the final 4 KiB of the 4 MiB device for testing. Use only if that region is available. The host issues GO, releases its SPI outputs in the same FTDI command stream, and waits while the FPGA owns the flash bus. A hardware timeout releases the FPGA's outputs within 100 ms of GO. The host waits 250 ms and then requests the result. Keep one host process attached and let the handoff finish before restarting the script or opening the programmer.

## Build and run

The diagnostic temporarily replaces the boot application. Keep your working SNN or ANN .bin so that you can flash it back. The `iceprog` step erases the sectors occupied by the diagnostic image at the beginning of flash. The end-of-flash test data is written later by the FPGA.

From the extracted directory in WSL:

```bash
python3 -m pip install -r requirements.txt
bash sim/run.sh
bash build.sh
iceprog build/top_load_flash.bin
python3 host/load_into_flash.py
```

The first run targets `0x3FF000` and should print `PASS: all 32 flash bytes match`. To confirm persistence, power-cycle the board, reattach it to WSL if needed, and run:

```bash
python3 host/load_into_flash.py --read-only
```

To write again without erasing, use `--page 1` through `--page 15` and pass that same page number to the read-only command. Archive the scratch data first if reusing this board in another project.

The Python response handling passed mocked tests. The package includes a behavioral flash model for the Verilog test. HDL simulation, synthesis and the physical handoff remain unverified.
