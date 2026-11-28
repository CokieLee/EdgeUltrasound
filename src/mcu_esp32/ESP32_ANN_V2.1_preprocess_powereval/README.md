# ESP32 ANN V2.1 RF preprocessing benchmark

This separate PlatformIO project combines the verified float32 ANN model with the same `src/preprocess.cpp` and `include/preprocess.h` as the ESP32 SNN V2.1 RF benchmark. Select the same CPU frequency in both projects and confirm the MHz printed by the sender. Use the existing ESP32-S3 Arduino settings if they differ from the bundled defaults.

## Run

From this project in PowerShell:

```powershell
python -m pip install -r requirements.txt
pio run -t upload --upload-port COM11
python tools/send_snn.py COM11 --power-benchmark 30
```

The default file is `skip8_V2.1_1127\unprocessed\rat01_frame00.npy` under your existing dataset path. Pass an RF file or folder after COM11 to override it. Folder mode runs each .npy in filename order. The sender accepts the verified [8,64,256] signed int16 export, checks the six padding samples, and transfers 256,000 RF bytes. It also accepts unpadded [8,64,250], pre-strided [384,64,250] and full [384,128,1000] RF files. Host-side acquisition selection is outside the timing.

After the upload and two-second countdown, the ESP32 repeats the following for the requested window: pool the buffered RF, divide by gain and clip, then run the ANN and readout. The pooling module uses the same mean absolute amplitude and zero-padding rules as the SNN RF benchmark. The model uses recurrent ReLU activations and the pre-ReLU stage-two readout. USB transfer and CRC calculation are outside the timed loop, which includes timing checks and occasional scheduler yields. For the same frame you traced in the token-only ANN, expect a score near -0.9807845 and passes for the RF CRC, pooled-token CRC, and Python ANN score.

Record average supply-branch current during the timed window. Runs append to `mcu_ann_preprocess_power_v2.1.json` with MHz, timestamp, throughput and check results. To record a known current and compute rail energy, use `--voltage 3.3 --current-ma VALUE` and optionally `--idle-current-ma VALUE`. The frame uses 250 KiB of internal RAM, with the same allocation scheme as the SNN RF build. Use the separate token-only ANN project for per-step traces.

Desktop checks passed for the RF layouts, both CRCs, the ANN score, and consecutive uploads and JSON saves. I used simulated serial and timer interfaces, so target compilation, power and timing are unverified.
