# Build and run the embedded implementations

Start in the repository's `src/` directory, then open the project for your board and workload. Use the Python host script from that same project so it matches the installed firmware or bitstream. The **ESP32-S3** and **UPduino** were used for the final power benchmarks. The **Cmod S7** runs the earlier SNN V2 inference demonstration.

| Board | Source directory | Build and programming | Run the host script |
|---|---|---|---|
| ESP32-S3 | [`mcu_esp32/`](mcu_esp32) | PlatformIO | Windows serial port |
| Lattice iCE40UP5K (UPduino v3.1) | [`latticeICE40/`](latticeICE40) | Yosys, nextpnr-ice40, IceStorm | FTDI SPI from WSL |
| Digilent Cmod S7 | [`fpga_CMODS7/`](fpga_CMODS7) | Yosys, OpenXC7, openFPGALoader | Windows serial port after programming |

The root README describes how to generate the two kinds of input used below. **Inference-only** builds take normalized tokens from a `.npy` file. **Preprocessing** builds start from a reduced signed 16-bit RF frame. Replace the example ports and file paths with your own.

## ESP32-S3

Open the selected V2.1 PlatformIO project under `mcu_esp32/` in VS Code. Use its `platformio.ini` and open a PlatformIO terminal in the project directory. Connect the board over USB and close any serial monitor before uploading or running the Python host.

In PowerShell:

```powershell
python -m pip install numpy pyserial
python -m serial.tools.list_ports
pio run
pio run -t upload --upload-port COM11
```

In the **inference-only** firmware, start with the dummy frame. For the power evaluation, build and upload the corresponding `powereval` project first. Both the SNN and ANN ESP32 projects use the filename `tools/send_snn.py`.

```powershell
python tools/send_snn.py COM11 --dummy
python tools/send_snn.py COM11 --normalized "C:\path\to\tokens\rat01_frame00.npy"
python tools/send_snn.py COM11 --normalized "C:\path\to\tokens\rat01_frame00.npy" --power-benchmark 30
```

In the **preprocessing** project (`preprocess_powereval`), pass an RF file as a positional argument. The host loads it into the ESP32-S3's SRAM before the timed loop.

```powershell
python tools/send_snn.py COM11 "C:\path\to\unprocessed\rat01_frame00.npy" --power-benchmark 30
```

## FPGA tools and USB access

The commands below use WSL. Put Icarus Verilog and Yosys on your WSL `PATH`, along with the board-specific tools listed below. Run the commands in the selected FPGA project directory. Where a bitstream is already included, you can start at the programming command using that project's matching image.

For both boards, use [usbipd-win](https://learn.microsoft.com/en-us/windows/wsl/connect-usb) to pass the USB device to WSL. Keep a WSL terminal open. In PowerShell, find the board's bus ID, bind it once from an administrator shell, then attach it:

```powershell
usbipd list
usbipd bind --busid <BUSID>
usbipd attach --wsl --busid <BUSID>
```

### UPduino v3.1

Use the iCE40 toolchain (`nextpnr-ice40`, `icepack`, and `iceprog`, available in the OSS CAD Suite). The design expects the board's 12 MHz oscillator connected to FPGA GPIO 20 through the OSC jumper. Keep USB attached to WSL for both programming and running the Python host. The host uses PyFtdi over the FT232H USB interface.

From the **SNN V2.1 inference-only power** project:

```bash
python3 -m pip install -r requirements.txt
bash sim/run.sh
bash build.sh
iceprog build/top_upduino_power.bin
python3 host/run_snn_v2.py --ftdi --dummy --trace
python3 host/run_snn_v2.py --ftdi --normalized /path/to/tokens/rat01_frame00.npy \
  --benchmark active --output snn_power.json
```

For the ANN inference-only power project, run the same simulation and build commands there, program `build/top_upduino_ann_power.bin`, and use `host/run_ann_v2.py` with the same flags. The standard SNN SPI project uses `build/top_upduino_spi.bin` and supports the single-frame command.

From the **SNN V2.1 preprocessing power** project:

```bash
python3 -m pip install -r requirements.txt
bash sim/run.sh
bash build.sh
iceprog build/top_snn_preprocess.bin

python3 host/run_snn_preprocess.py prepare /path/to/unprocessed/rat01_frame00.npy build/frame.bin
iceprog -o 1M build/frame.bin
python3 host/run_snn_preprocess.py run build/frame.bin
python3 host/run_snn_preprocess.py run build/frame.bin --benchmark --output snn_preprocess_power.json
```

For ANN preprocessing, use its project, `build/top_ann_preprocess.bin`, and `host/run_ann_preprocess.py`. The RF frame is written at flash offset `0x100000`. The bitstream is programmed at offset zero. Only one tool should be using the shared FTDI interface at a time.

### Digilent Cmod S7

Use the Spartan-7 Yosys/OpenXC7 flow and `openFPGALoader`. The SNN V2 `build.sh` uses the Spartan-7 chip database with `nextpnr-himbaechel` and assembles the routed output into a `.bit` using `fpga-as` and the Project X-Ray database. If your installation paths differ from the script defaults, set `NEXTPNR`, `CHIPDB`, `FPGA_AS`, and `XRAY_DB` before building.

In WSL, from the Cmod S7 SNN V2 project:

```bash
python3 -m pip install -r requirements.txt
bash sim/run.sh
bash build.sh
openFPGALoader -b cmod_s7 build/top_snn_v2.bit
```

Return the USB device to Windows with `usbipd detach --busid <BUSID>`, then run the serial host from the same project directory in PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m serial.tools.list_ports
python host/run_snn_v2.py --port COM7 --dummy --trace
python host/run_snn_v2.py --port COM7 --normalized "C:\path\to\tokens\rat01_frame00.npy"
```
