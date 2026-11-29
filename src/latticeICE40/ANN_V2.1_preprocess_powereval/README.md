# UPduino ANN V2.1 + RF preprocessing power benchmark

This is the ANN counterpart to `SNN_V2.1_preprocess_powereval`. It uses the
same 12 MHz FPGA clock, 6 MHz single-lane flash SPI clock, 250 kHz FT232H
application link, and reduced 256,000-byte RF image at `0x100000`. The tested
ANN-only Skip-8 core and the matching ANN V2.1 checkpoint replace the SNN.
The ANN has the same preprocessing gain (81.0234375) and clip (5.0).

## Build and run from WSL

```bash
bash sim/run.sh
bash build.sh
iceprog build/top_ann_preprocess.bin

frame='../flash_frame/build/rat01_frame00.bin'
python3 host/run_ann_preprocess.py run "$frame"
python3 host/run_ann_preprocess.py run "$frame" --benchmark --output ann_preprocess_power.json
```

The existing verified frame can stay in flash. The bitstream goes at offset
zero. If you need to stage a replacement frame, prepare its binary and use
`iceprog -o 1M "$frame"`. This overwrites the four frame sectors at
`0x100000–0x13ffff`. Use signed int16 reduced RF from the `unprocessed`
folder with shape [8,64,250] or [8,64,256] with six trailing zero pads per
channel. For example:

```bash
python3 host/run_ann_preprocess.py prepare /path/to/rat01_frame00.npy build/rat01_frame00.bin
frame=build/rat01_frame00.bin
iceprog -o 1M "$frame"
```

If needed, install the host dependencies in requirements.txt. Icarus
Verilog runs the testbench. Yosys, nextpnr-ice40, and icepack build the
bitstream.

## Checks and timing

The single-frame run checks the RF CRC-32, Q12 token CRC-16, and ANN Q20
score against Python. On the same staged frame, the RF and token CRCs
should match the SNN build. The ANN score is checked against its own
weights. The firmware identity includes the ANN weight ID
`7154f1d8cc03266c`, so the host detects an SNN or wrong-checkpoint bitstream.

Benchmark mode waits 2 seconds, then repeats the complete flash read,
preprocessing, and ANN pass for 30 seconds plus the remainder of the final
frame. It reports FPGA-clock elapsed time, frame count, time per frame,
throughput, and score agreement. CRC updates are disabled during the timed
run. Take mean current on the 1.2 V FPGA core rail. The elapsed time includes
flash access, and the rail measurement excludes the flash chip's own supply.

The simulation exercises the 6 MHz setting. It checks one single-frame pass
and two benchmark passes, including exact Q12 tokens, the ANN score, both
single-frame CRCs, and SPI bus release.
