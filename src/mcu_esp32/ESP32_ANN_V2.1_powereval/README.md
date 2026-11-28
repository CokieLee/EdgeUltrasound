# ESP32 ANN V2.1 baseline and power evaluation

This Arduino/PlatformIO project uses the supplied `analog_skip8` checkpoint. Flash one firmware for score checks, trace checks, and the repeat benchmark.

The recurrence has two eight-unit layers. Each layer computes its dense current plus 0.875 times the previous ReLU state. The second layer takes the first layer's ReLU values. The head averages the second layer's **pre-ReLU** values across 16 steps and adds the biasless input skip. All 665 parameters are float32. The same RF-derived `[16,64]` token files used with ESP32 SNN V2.1 can be reused if they were normalized using gain 81.0234375 and clip 5. The Python sender converts normalized tokens to the existing pre-gain serial format, and firmware applies the usual gain division and clipping inside inference.

Use the provided ESP32-S3 DevKitC-1 Arduino config or carry over your working ESP32 SNN power project's relevant hardware settings, especially CPU frequency, before testing. Read the actual MHz printed by the sender. The model header, config and NumPy reference are included. Normal and trace requests use one frame at a time. The normal sender can also process a directory of normalized files.

From the project directory in PowerShell, use your ESP32's COM port:

```powershell
python -m pip install -r requirements.txt
pio run -t upload --upload-port COM11

$tokens = 'C:\Users\ethan\Documents\Duke\Classes\Neuromorphic\Stanford_Murine_Processed_RFData_SNNV2\skip8_V2.1_1127\tokens\float32'
python tools/send_snn.py COM11 --dummy --trace
python tools/send_snn.py COM11 --normalized "$tokens\rat01_frame00.npy" --trace
python tools/send_snn.py COM11 --normalized "$tokens\rat01_frame00.npy" --power-benchmark 30
```

The dummy standardized score should be close to **-1.242161**. The sender compares each result with an independent NumPy float32 forward pass using the supplied checkpoint. Trace mode additionally checks 512 values: both layers' pre-ReLU voltages and post-ReLU activations for all 16 steps. Trace mode measures correctness. Use the repeat benchmark for latency and energy. The real-frame expected score is calculated on the host from your supplied tokens and differs from the SNN's score.

Power mode loads the frame once, acknowledges it, and leaves a two-second countdown before repeating. The board timer covers normalization, state reset, dense recurrent operations and readout, including loop overhead and occasional scheduler yields. The timer excludes serial transfer and trace output. Raw RF preprocessing is outside this project. Use the same board, CPU clock, normalized frame, meter connection, and time window as the SNN-only run. Optional arguments `--voltage`, `--current-ma` and `--idle-current-ma` record measurements and calculate energy. Completed runs append to `mcu_ann_power_v2.1.json` with actual MHz and UTC time.

The C++ inference and protocol passed desktop tests with Arduino serial and timer stubs. Those tests covered zero, full-scale, dummy and random frames with the NumPy reference. ESP32 compilation, physical serial communication and on-device timing are pending.
