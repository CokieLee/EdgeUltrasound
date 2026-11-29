# UPduino ANN V2.1 power benchmark

This project deploys the supplied `analog_skip8` checkpoint on the UPduino v3.1. It uses the same onboard FT232H SPI link, clock pin, 12 MHz timing target, token buffer and power benchmark controller as the uploaded SNN V2.1 power project. The bitstream includes all 665 ANN parameters.

The ANN uses two recurrent eight-unit ReLU layers. The second layer uses dense multiply–accumulate operations on layer-one activations. The readout averages the second layer's **pre-ReLU voltage** and adds the input skip. The core stores pre-ReLU voltages and clamps them when feeding the next layer and next timestep. It uses Q12 inputs, signed int16 weights with 15 fractional bits, signed Q18 states and signed Q20 scores. Both dense currents round when converted to Q18, and the final score rounds to Q20. The host reports the float32 and fixed-point references for normal inference. Exact FPGA agreement is checked against the fixed-point reference.

## Build and test in WSL

Use the same WSL USB attachment, OSS CAD Suite, and 12 MHz OSC connection to GPIO 20 as the working SNN SPI setup.

```bash
python3 -m pip install -r requirements.txt
python3 sim/test_host.py
python3 sim/test_ftdi.py
bash sim/run.sh
bash build.sh
iceprog build/top_upduino_ann_power.bin
```

## 1. Dummy and 2. single real frame

```bash
python3 host/run_ann_v2.py --ftdi --dummy --trace

tokens='/mnt/c/Users/ethan/Documents/Duke/Classes/Neuromorphic/Stanford_Murine_Processed_RFData_SNNV2/skip8_V2.1_1127/tokens/float32'
python3 host/run_ann_v2.py --ftdi --normalized "$tokens/rat01_frame00.npy" --trace
```

The ANN's UPduino dummy should return **-1187368 Q20**, or about -1.13236237. This is the original UPduino synthetic input pattern. Use the same real token file for a comparison with the ESP32 ANN. The trace checks both layers' signed pre-ReLU voltages and positive-activation masks at all 16 timesteps, and confirms the input CRC and score. The host checks an ANN-specific bitstream identity.

## 3. Repeated inference for power

```bash
python3 host/run_ann_v2.py --ftdi --normalized "$tokens/rat01_frame00.npy" \
  --benchmark active --output upduino_ann_active.json
python3 host/run_ann_v2.py --ftdi --normalized "$tokens/rat01_frame00.npy" \
  --benchmark idle --output upduino_ann_idle.json
```

The host loads one frame, then leaves SPI quiet during the two-second settle period and approximately 30-second window. Active mode repeats inference on-chip, resets recurrent state for each frame, verifies repeat-score consistency, and ends after a complete inference. Idle mode runs no inference with the same bitstream and input buffer. Both report elapsed cycles, completed frames, and input CRC. See the measured throughput rather than assuming the SNN benchmark's count. With measured mean current, pass `--current-ma`, `--voltage` and optionally `--idle-current-ma` to record core-rail power and energy.

This is a token-input benchmark. For a report, label the hardware power boundary as the UPduino FPGA core rail. Host input selection and preprocessing are outside the measurement.

Python reference, ROM, mocked SPI exchange, and benchmark-response checks passed. Real HDL simulation, synthesis/placement, 12 MHz timing and board operation are pending.
