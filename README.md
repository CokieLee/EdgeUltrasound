# EdgeUltrasound

EdgeUltrasound contains the code accompanying our final report on estimating liver fat from ultrasound radio-frequency (RF) data. The repository includes a desktop Python implementation for reproducing speed-of-sound estimates, data preparation scripts, and embedded implementations of a spiking neural network (SNN) and an artificial neural network (ANN) baseline.

For the final embedded power benchmarks, start with the **ESP32-S3** and **Lattice iCE40UP5K** projects. The **Cmod S7** projects document the initial FPGA development.

## Dataset and data preparation

Download the Stanford Dahl Lab's original [Pulse-Echo Ultrasound Murine In Vivo Acquisitions](https://doi.org/10.25452/figshare.plus.28291985.v1) from Figshare+. Use the full synthetic aperture (FSA) acquisitions and the accompanying per-rat metadata for the workflow below. The associated study describes the acquisition and speed-of-sound estimation method. [Study DOI](https://doi.org/10.1088/1361-6560/ac4562)

The training-data folder contains the scripts used to turn the downloaded data into training and deployment inputs.

1. **Format the RF data for training.** Run `training_rawRF_formatting.py` to convert the raw FSA captures into the frame format used for model training.
2. **Generate the training targets.** Run the training targets Python script on the Stanford per-rat metadata. Its CSV output contains the per-rat target values, including liver fat percentage.
3. **Prepare inputs for embedded inference.** Run `final_processing_snnv2_data.py` on the formatted RF frames. Use the exported normalized tokens for inference-only projects, or the reduced RF frames for projects that perform preprocessing on the device.

The Stanford murine dataset text file summarizes the source data. The FSA viewer is useful for inspecting individual acquisitions.

## Source directories

| Directory | What to run there |
|---|---|
| [`src/PC_python/fsa_speed_of_sound`](src/PC_python/fsa_speed_of_sound) | Reproduce the speed-of-sound estimates from raw ultrasound data on a desktop or laptop using Python. |
| [`src/mcu_esp32`](src/mcu_esp32) | Build the ESP32-S3 firmware and run the SNN or ANN power benchmarks. |
| [`src/latticeICE40`](src/latticeICE40) | Build and run the final FPGA benchmarks on the Lattice iCE40UP5K (UPduino v3.1). |
| [`src/fpga_CMODS7`](src/fpga_CMODS7) | Explore the early Digilent Cmod S7 prototypes. Development on this board ended with SNN V2. |

All three embedded platforms have a working `SNN_V2` implementation. The ESP32-S3 and UPduino projects also include `powereval` variants that repeatedly run one SNN or ANN input for power measurement. The `preprocess_powereval` variants repeat RF preprocessing and inference together. The ESP32-S3 stages the reduced RF frame in SRAM, and the UPduino reads it from onboard SPI flash on each repeat. The Cmod S7 projects cover single-frame inference through SNN V2.

The embedded projects generally use Python host scripts to load inputs and collect predictions over USB. The ESP32-S3 and Cmod S7 use serial links. The UPduino uses the onboard FTDI interface in SPI mode. Use the host script that accompanies the selected firmware or bitstream.

## Building the embedded projects

**ESP32-S3.** Open the selected project folder in VS Code with the PlatformIO extension. Build and upload the C++ firmware using PlatformIO and its Xtensa GCC toolchain. Generate the ESP32 firmware locally from the source.

**Cmod S7.** The FPGA project folders typically include a simulation script (`sim/run.sh`), a build script (`build.sh`), and a generated bitstream. Icarus Verilog simulates the SystemVerilog RTL, Yosys synthesizes it, and nextpnr with the OpenXC7 flow places and routes the design. The build assembles the routed output into a `.bit` file, which you can load over USB with `openFPGALoader`. Follow the selected project's instructions for its board constraints and tool paths.

**UPduino.** The Lattice projects use the same simulation and synthesis tools. `nextpnr-ice40` places and routes the design, `icepack` generates the `.bin` bitstream, and `iceprog` writes it to the board. FPGA bitstreams are included alongside the source projects.


## Quantization experiments
**quantization** contains the code needed to analyze and reproduce results of quantization of the SNN and ANN. For reproducing results read the quantization_notes.md file

## Earlier experiments

- [`reports/`](reports) contains midterm outputs from the initial CNN and convolutional SNN.
- [`results/`](results) primarily contains archived CNN training and parameter-search results. The `CNN_V1` projects are earlier prototypes. Use the SNN V2/V2.1 and ANN benchmark projects to reproduce the final report.
