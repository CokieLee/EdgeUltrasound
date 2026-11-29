# UPduino SNN V2.1 + RF preprocessing power benchmark

Uses the UPduino's stock single-lane SPI flash and shared FT232H link at a
12 MHz FPGA clock. The V2.1 Skip-8 checkpoint is identified by
`16cfb6c8ee5e4f7b`. Use the same WSL USB attachment as the flash diagnostic.

## Data path

1. The laptop stages a reduced, little-endian int16 RF frame in flash at
   `0x100000`. It sends a start command over the application SPI link and
   releases the bus.
2. The FPGA reads 256,000 RF bytes directly from flash. A separate RTL
   preprocessor computes magnitudes and 8-channel by 16-sample bin sums. The
   last bin includes six implicit zeros per channel. The stage applies
   gain 81.0234375, clips to [0,5], and writes Q12 tokens in time-major address
   order into the SNN's existing token RAM. It needs only 16 partial sums at
   once. The flash clock pauses at each channel group boundary while those
   sums are normalized and written.
3. The unchanged SNN inference core resets its neuron state for each frame
   and processes the 16 time bins. The head produces a signed Q20 score.

## WSL commands

```bash
bash sim/run.sh
bash build.sh
iceprog build/top_snn_preprocess.bin

# You can reuse the exact .bin that passed the full-frame flash test.
frame='../flash_frame/build/rat01_frame00.bin'

# If the frame is still staged at 0x100000, skip the next command.
iceprog -o 1M "$frame"

python3 host/run_snn_preprocess.py run "$frame"
python3 host/run_snn_preprocess.py run "$frame" --benchmark --output snn_preprocess_power.json
```

To generate another flash image from selected RF rather than reuse an existing
one, run the following. The host accepts signed int16 arrays shaped
[8,64,250] or [8,64,256] with six zero pads per channel. Use the selected RF
from the `unprocessed` directory.

```bash
python3 host/run_snn_preprocess.py prepare /path/to/rat01_frame00.npy build/rat01_frame00.bin
frame=build/rat01_frame00.bin
iceprog -o 1M "$frame"
```

The flash region `0x100000–0x13ffff` is reserved for the frame. Staging
overwrites those sectors. The configuration bitstream is installed at offset 0.
Avoid a bulk erase. The local frame given to `run` is used for verification.

## What the modes measure

- Single-frame mode compares the FPGA's RF CRC-32, token CRC-16, and Q20 score
  against the Python reference. The token CRC follows hardware emission order.
  It reports clock cycles for one full flash-to-score pass.
- The power benchmark waits 2 seconds on the FPGA, then rereads flash,
  preprocesses RF, and runs the SNN repeatedly for at least 30 seconds. It
  finishes the last frame and reports the actual cycles, count, mean
  milliseconds per inference, throughput, and score. CRC updates are
  disabled during the benchmark. The host verifies the score against Python
  and checks that all repeats agree. Use single-frame mode to validate the
  staged frame and tokens before measuring power.
- Timing includes flash access, shared-bus handoff inside the device,
  preprocessing and inference. It excludes initial flash programming,
  the two-second settle and host SPI result retrieval. The host lets the bus
  remain idle until the result is safe to fetch.

The simulation uses a faster flash clock and a shorter benchmark window to
test one single pass and two repeated passes. It checks each Q12 token,
both single-frame CRCs, the flash burst, the Q20 score, and bus release.
