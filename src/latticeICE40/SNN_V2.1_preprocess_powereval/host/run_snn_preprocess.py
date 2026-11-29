"""Stage an RF frame for flash and check SNN preprocessing on the UPduino."""
# frame='../flash_frame/build/rat01_frame00.bin'
# python3 host/run_snn_preprocess.py run "$frame"
# python3 host/run_snn_preprocess.py run "$frame" --benchmark --output snn_preprocess_power.json

import argparse
from binascii import crc_hqx
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
from time import sleep
from zlib import crc32

import numpy as np

from ftdi_spi import CLOCK_DATA_OUTPUTS, EXCHANGE, FLASH_CS, SEND_IMMEDIATE, SET_LOW, FtdiSpi
from reference import SCORE_SCALE, infer_fixed, load_weights, normalize, quantize

FRAME_SHAPE = (8, 64, 250)
FRAME_BYTES = 256_000
CLOCK_HZ = 12_000_000
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
RESULT = struct.Struct("<BBIIiBIH")


def export_frame(source, target):
    frame = np.load(source, allow_pickle=False, mmap_mode="r")
    if frame.dtype.kind != "i" or frame.dtype.itemsize != 2:
        raise ValueError("Expected signed int16 RF samples")
    if frame.shape == (8, 64, 256):
        if np.any(frame[..., 250:]):
            raise ValueError("Expected six zero padding samples at the end of each channel")
        frame = frame[..., :250]
    if frame.shape != FRAME_SHAPE:
        raise ValueError(f"Got shape {frame.shape}; expected (8, 64, 250) or (8, 64, 256)")
    target.write_bytes(np.ascontiguousarray(frame, dtype="<i2").tobytes())


def reference_for_image(data, config, weights):
    if config["gain"] != 81.0234375 or config["clip"] != 5.0:
        raise ValueError("The RF preprocessing RTL expects gain 81.0234375 and clip 5.0")
    rf = np.frombuffer(data, dtype="<i2").reshape(FRAME_SHAPE).astype(np.int32)
    padded = np.pad(rf, ((0, 0), (0, 0), (0, 6)))
    sums = np.abs(padded).reshape(8, 8, 8, 16, 16).sum(axis=(2, 4))
    pooled = (sums.reshape(64, 16).T / 128).astype(np.float32)
    tokens = quantize(normalize(pooled, config))
    score, _ = infer_fixed(weights, tokens)
    # FPGA emits each feature's 16 bins before advancing to the next feature.
    token_crc = crc_hqx(tokens.T.tobytes(order="C"), 0xffff)
    return score, token_crc, tokens


def read_reply(link, size, stage):
    response = bytearray()
    for _ in range(24):
        response.extend(link.read(size - len(response)))
        if len(response) == size:
            return bytes(response)
    raise TimeoutError(f"{stage}: got {len(response)} of {size} bytes")


def run_fpga(url, model_id, benchmark):
    with FtdiSpi(url) as link:
        link.read(1)  # Idle slot after the initial CS pulse.
        link.write(b"H")
        identity = read_reply(link, 10, "Bitstream identity")
        if identity != b"\xb8\x01" + model_id:
            raise RuntimeError(f"Unexpected bitstream or checkpoint identity: {identity.hex(' ')}")
        link.write(b"B" if benchmark else b"I")
        if read_reply(link, 1, "Run acknowledgment") != b"\xa1":
            raise RuntimeError("FPGA did not arm the run")

        if benchmark:
            print("Active window starts in 2 s. Read mean core current during the next 30 s.", flush=True)
        else:
            print("FPGA reading flash, preprocessing, and running inference.", flush=True)
        # The only clocks sent here are the GO slot. Then FTDI releases its outputs.
        go = struct.pack("<BH", EXCHANGE, 1) + b"\x01G"
        link._write(go + bytes([SET_LOW, 0, 0, SEND_IMMEDIATE]))
        # 2 s settle + 30 s active + at most one full pass of overshoot.
        # The flash watchdog bounds a pass, and the SNN takes under 2 ms.
        sleep(35 if benchmark else 2.5)
        if bytes(link._read(2)) != b"\x00\x00":
            raise OSError("Unexpected GO slot reply")
        link._check_boot()

        link._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS | FLASH_CS]))
        if link._gpio() & FLASH_CS:
            raise OSError("Could not assert CS for slot alignment")
        link._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS]))
        link._check_boot()
        return RESULT.unpack(read_reply(link, RESULT.size, "Run result"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Export reduced .npy RF into the onboard flash image")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("image", type=Path)
    run = commands.add_parser("run", help="Run one frame or the 30-second power benchmark")
    run.add_argument("image", type=Path, help="Local copy of the staged RF image for reference checks")
    run.add_argument("--ftdi", default="ftdi://ftdi:232h/1")
    run.add_argument("--benchmark", action="store_true", help="Repeat complete flash-to-score passes")
    run.add_argument("--output", type=Path, help="Save the run as JSON")
    args = parser.parse_args()

    if args.command == "prepare":
        export_frame(args.source, args.image)
    data = args.image.read_bytes()
    if len(data) != FRAME_BYTES:
        raise ValueError(f"Expected {FRAME_BYTES:,} bytes, got {len(data):,}")
    expected_rf_crc = crc32(data)
    print(f"{args.image}: {len(data):,} bytes, CRC-32 {expected_rf_crc:08x}", flush=True)
    if args.command == "prepare":
        return

    config, _, weights = load_weights(WEIGHTS)
    expected, expected_token_crc, _ = reference_for_image(data, config, weights)
    model_id = bytes.fromhex(config["weights_sha256"][:16])
    tag, status, cycles, frames, score, changes, rf_crc, token_crc = run_fpga(
        args.ftdi, model_id, args.benchmark
    )
    if tag != 0xd3:
        raise RuntimeError(f"Unexpected run result tag 0x{tag:02x}")
    if status:
        status_message = {1: "Unexpected flash JEDEC ID", 2: "Flash read timed out"}
        raise RuntimeError(status_message.get(status, f"FPGA status {status}"))
    if not cycles or not frames or (not args.benchmark and frames != 1):
        raise RuntimeError(f"Unexpected measurement: {frames} frames in {cycles} cycles")
    if args.benchmark and cycles < 30 * CLOCK_HZ:
        raise RuntimeError("Power benchmark returned before the 30-second clock budget")

    elapsed = cycles / CLOCK_HZ
    mean_ms = 1000 * elapsed / frames
    rf_match = None if args.benchmark else rf_crc == expected_rf_crc
    token_match = None if args.benchmark else token_crc == expected_token_crc
    print(f"{frames} frame(s) in {elapsed:.6f} s; {mean_ms:.3f} ms/frame; {frames / elapsed:.3f} frames/s")
    print(f"FPGA score {score}; Python fixed-point reference {expected}; all repeats agree: {not changes}")
    if not args.benchmark:
        print(f"RF CRC-32: FPGA {rf_crc:08x}, reference {expected_rf_crc:08x} {'PASS' if rf_match else 'FAIL'}")
        print(f"Q12 token CRC-16: FPGA {token_crc:04x}, reference {expected_token_crc:04x} "
              f"{'PASS' if token_match else 'FAIL'}")
    good = score == expected and not changes and rf_match is not False and token_match is not False
    if args.output:
        args.output.write_text(json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "power_benchmark" if args.benchmark else "single_frame",
            "scope": "flash read + RF preprocessing + SNN",
            "image": str(args.image),
            "model_id": model_id.hex(),
            "clock_hz": CLOCK_HZ,
            "elapsed_cycles": cycles,
            "elapsed_seconds": elapsed,
            "inferences": frames,
            "mean_ms_per_inference": mean_ms,
            "inferences_per_second": frames / elapsed,
            "score_q20": score,
            "score_standardized": score / SCORE_SCALE,
            "expected_score_q20": expected,
            "all_repeats_agree": not changes,
            "rf_crc_match": rf_match,
            "token_crc_match": token_match,
            "pass": good,
        }, indent=2) + "\n")
    if not good:
        raise RuntimeError("FPGA results differ from the reference")
    print("PASS: flash-to-SNN pipeline")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None
