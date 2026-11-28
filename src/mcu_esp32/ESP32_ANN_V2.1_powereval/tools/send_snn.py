#!/usr/bin/env python3
"""Check ANN Skip-8 inference or benchmark repeated inference on the ESP32-S3."""
# to use: $tokens = 'C:\Users\ethan\Documents\Duke\Classes\Neuromorphic\Stanford_Murine_Processed_RFData_SNNV2\skip8_V2.1_1127\tokens\float32'
# python tools/send_snn.py COM11 --dummy
# python tools/send_snn.py COM11 --normalized "$tokens\rat01_frame00.npy"

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import time

import numpy as np


TOKEN_SHAPE = (16, 64)
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
GAIN = np.float32(CONFIG["gain"])
POWER_REPORT = "mcu_ann_power_v2.1.json"
POWER_CHUNK_BYTES = 256


def reference(tokens):
    with np.load(Path(__file__).with_name("reference_weights.npz"), allow_pickle=False) as data:
        w = dict(data)
    x = np.clip(np.asarray(tokens, dtype=np.float32) / GAIN, 0, CONFIG["clip"])
    h1 = np.zeros(8, np.float32)
    h2 = h1.copy()
    total = h1.copy()
    trace = []
    for token in x:
        v1 = np.float32(CONFIG["beta"]) * h1 + (w["fc1.weight"] @ token + w["fc1.bias"])
        h1 = np.maximum(v1, 0)
        v2 = np.float32(CONFIG["beta"]) * h2 + (w["fc2.weight"] @ h1 + w["fc2.bias"])
        h2 = np.maximum(v2, 0)
        total += v2
        trace.append((v1, h1, v2, h2))
    score = w["out.weight"] @ (total / 16) + w["out.bias"] + w["skip.weight"] @ x.mean(axis=0)
    return float(score[0]), np.asarray(trace)


def smoke_tokens():
    values = np.arange(np.prod(TOKEN_SHAPE), dtype=np.int32)
    return ((values * 17 % 97).astype(np.float32) * 0.5).reshape(TOKEN_SHAPE)


def token_payload(tokens):
    if tokens.shape != TOKEN_SHAPE:
        raise ValueError(f"Expected tokens of shape {TOKEN_SHAPE}, got {tokens.shape}")
    tokens = np.asarray(tokens, dtype="<f4", order="C")
    if not np.isfinite(tokens).all():
        raise ValueError("Tokens must be finite")
    return tokens.tobytes()


def send(link, payload):
    if link.write(payload) != len(payload):
        raise RuntimeError("The token payload was only partially written")
    link.flush()


def parse_cpu_mhz(value):
    mhz = int(value)
    if mhz <= 0:
        raise ValueError("Invalid ESP32 CPU frequency")
    return mhz


def predict(link, tokens, trace):
    if trace:
        upload(link, tokens, 0)
    else:
        send(link, token_payload(tokens))
    captured = []
    cpu_mhz = None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        line = link.readline()
        if line.startswith(b"SNN_CPU_MHZ "):
            cpu_mhz = parse_cpu_mhz(line.split()[1])
            print(f"ESP32 CPU frequency {cpu_mhz} MHz", flush=True)
        elif line.startswith(b"ANN_TRACE "):
            _, step, *values = line.split()
            if int(step) != len(captured) or len(values) != 32:
                raise RuntimeError("Invalid ANN trace step")
            captured.append([float(v) for v in values])
        elif line.startswith(b"SNN_RESULT "):
            _, score, percentage, elapsed = line.split()
            if link.read(1) != b"\xaa":
                raise RuntimeError("Missing ESP32 acknowledgment byte")
            if trace and len(captured) != 16:
                raise RuntimeError(f"Expected 16 ANN trace steps, received {len(captured)}")
            return float(score), float(percentage), int(elapsed), cpu_mhz, captured
    raise RuntimeError("No ESP32 result received")


def power_reply(link, tag, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = link.readline().split()
        if line and line[0] == b"SNN_POWER_ERROR":
            raise RuntimeError(b" ".join(line[1:]).decode("ascii", errors="replace"))
        if line and line[0] == tag:
            return line[1:]
    raise TimeoutError(f"No {tag.decode()} received. Check that the power benchmark firmware is loaded.")


def upload(link, tokens, duration_ms):
    payload = token_payload(tokens)
    send(link, b"\xff"*4 + struct.pack("<I", duration_ms))
    try:
        power_reply(link, b"SNN_POWER_READY", 5)
    except TimeoutError as exc:
        raise RuntimeError("ESP32 did not acknowledge the benchmark command. "
                           "Flash the matching power-eval main.cpp and reset the board.") from exc
    print("Upload command accepted. Uploading one frame.", flush=True)
    for offset in range(0, len(payload), POWER_CHUNK_BYTES):
        end = min(offset + POWER_CHUNK_BYTES, len(payload))
        send(link, payload[offset:end])
        if end < len(payload):
            try:
                received = power_reply(link, b"SNN_POWER_RX", 5)
            except TimeoutError as exc:
                raise RuntimeError(f"ESP32 did not acknowledge frame bytes {offset + 1}–{end}. "
                                   "Reset the board before retrying.") from exc
            if received != [str(end).encode("ascii")]:
                raise RuntimeError(f"Unexpected frame acknowledgment {received}; expected {end} bytes")


def power_benchmark(link, tokens, args):
    duration_ms = args.power_benchmark * 1000
    timestamp = datetime.now(timezone.utc)
    upload(link, tokens, duration_ms)
    try:
        start = power_reply(link, b"SNN_POWER_START", 5)
    except TimeoutError as exc:
        raise RuntimeError("ESP32 accepted the benchmark and acknowledged the first "
                           f"{len(payload) - POWER_CHUNK_BYTES} frame bytes but did not start. "
                           "Reset the board before retrying.") from exc
    if len(start) != 3:
        raise RuntimeError("Benchmark firmware did not report CPU MHz. Flash the updated main.cpp.")
    settle_ms, requested_ms = map(int, start[:2])
    cpu_mhz = parse_cpu_mhz(start[2])
    if requested_ms != duration_ms or not 0 <= settle_ms <= 10000:
        raise RuntimeError("Unexpected benchmark start response")
    print(f"ESP32 CPU frequency {cpu_mhz} MHz", flush=True)
    print(f"Inference starts in {settle_ms / 1000:g} s and runs for "
          f"{requested_ms / 1000:g} s. Read average rail current during that window.", flush=True)
    count_raw, elapsed_raw, score_raw = power_reply(
        link, b"SNN_POWER_RESULT", (settle_ms + duration_ms)/1000 + 10)
    count, elapsed_us, score = int(count_raw), int(elapsed_raw), float(score_raw)
    if link.read(1) != b"\xaa":
        raise RuntimeError("Missing ESP32 acknowledgment byte")
    if count <= 0 or elapsed_us < duration_ms * 1000 or not math.isfinite(score):
        raise RuntimeError("Invalid benchmark result")

    mean_us = elapsed_us / count
    rate = 1e6 / mean_us
    report = dict(mode="power_benchmark", requested_seconds=args.power_benchmark,
                  inferences=count, elapsed_us=elapsed_us, mean_us_per_inference=mean_us,
                  inferences_per_second=rate, score=score, rail_voltage_v=args.voltage,
                  cpu_mhz=cpu_mhz, request_timestamp_utc=timestamp.isoformat())
    print(f"Finished {count} inferences in {elapsed_us/1e6:.3f} s")
    print(f"Throughput {rate:.2f} inferences/s, {mean_us:.2f} µs per inference including loop overhead")
    print(f"Standardized score {score:.7f}")
    if args.current_ma is None:
        print("Use --current-ma with your measured mean current to calculate rail power and energy.")
        return report

    power_mw = args.voltage * args.current_ma
    energy_uj = power_mw * 1000 / rate
    report.update(current_ma=args.current_ma, rail_power_mw=power_mw, energy_per_inference_uj=energy_uj)
    print(f"Rail power {power_mw:.2f} mW; rail energy {energy_uj:.2f} µJ/inference")
    if args.idle_current_ma is not None:
        extra_mw = args.voltage * (args.current_ma - args.idle_current_ma)
        extra_uj = extra_mw * 1000 / rate
        report.update(idle_current_ma=args.idle_current_ma, extra_power_mw=extra_mw,
                      extra_energy_per_inference_uj=extra_uj)
        print(f"Above idle {extra_mw:.2f} mW; {extra_uj:.2f} µJ/inference")
    return report


def save_benchmark(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stored = json.loads(output.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        stored = {"runs": []}
    if isinstance(stored, dict) and stored.get("mode") == "power_benchmark" and "runs" not in stored:
        stored = {"runs": [stored]}
    if not isinstance(stored, dict) or not isinstance(stored.get("runs"), list):
        raise ValueError(f"Expected a benchmark report or runs list in {output}")

    stored["runs"].append(report)
    # Write beside the original so a failed save cannot truncate earlier runs.
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                prefix=f".{output.name}.", suffix=".tmp", delete=False) as file:
            temp_path = Path(file.name)
            json.dump(stored, file, indent=2)
            file.write("\n")
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Saved run {len(stored['runs'])} to {output}")
    return output


def input_paths(parser, args):
    source = args.normalized or args.tokens
    if source is None:
        return [None]
    if args.normalized is not None and source.is_dir():
        paths = sorted(path for path in source.glob("*.npy") if path.is_file())
        if not paths:
            parser.error(f"{source} contains no .npy files")
        return paths
    if not source.is_file():
        parser.error(f"Input file not found: {source}")
    return [source]


def load_tokens(path, normalized):
    if path is None:
        return smoke_tokens()
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError("Expected a NumPy .npy array")
    if not normalized:
        return data
    if data.shape != TOKEN_SHAPE or data.dtype.kind != "f" or data.dtype.itemsize != 4:
        raise ValueError(f"Expected float32 tokens of shape {TOKEN_SHAPE}")
    if not np.isfinite(data).all() or np.any((data < 0) | (data > 5)):
        raise ValueError("Normalized tokens must be finite and in [0,5]")
    # The firmware applies the gain and clipping to the float32 wire values.
    return data * GAIN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Serial port, for example COM11 or /dev/ttyACM0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--normalized", type=Path, help="Normalized float32 .npy or folder of those files")
    mode.add_argument("--dummy", action="store_true", help="Send the original smoke test (default)")
    parser.add_argument("--output", type=Path, help="JSON path for inference. Benchmarks use its directory and the fixed report filename.")
    mode.add_argument("--tokens", type=Path, help="One pre-gain amplitude summary .npy")
    parser.add_argument("--trace", action="store_true", help="Compare all per-step voltages and activations")
    parser.add_argument("--power-benchmark", type=int, metavar="SECONDS",
                        help="Repeat one frame on the ESP32 for 1–60 seconds")
    parser.add_argument("--voltage", type=float, default=3.3, help="Measured rail voltage, default 3.3 V")
    parser.add_argument("--current-ma", type=float, help="Measured average rail current during the run")
    parser.add_argument("--idle-current-ma", type=float, help="Optional idle baseline current")
    args = parser.parse_args()
    if args.trace and args.power_benchmark is not None:
        parser.error("--trace is a single-inference diagnostic; choose --trace or --power-benchmark")
    paths = input_paths(parser, args)
    batch = args.normalized is not None and args.normalized.is_dir()

    if args.power_benchmark is not None:
        if not 1 <= args.power_benchmark <= 60 or len(paths) != 1 or batch:
            parser.error("--power-benchmark requires 1–60 seconds and a single frame or dummy input")
        if not math.isfinite(args.voltage) or args.voltage <= 0:
            parser.error("--voltage must be finite and positive")
    elif args.current_ma is not None or args.idle_current_ma is not None:
        parser.error("Current options require --power-benchmark")
    for current in (args.current_ma, args.idle_current_ma):
        if current is not None and (not math.isfinite(current) or current < 0):
            parser.error("Current must be finite and nonnegative")
    if args.idle_current_ma is not None and args.current_ma is None:
        parser.error("--idle-current-ma requires --current-ma")

    import serial

    reports = []
    with serial.Serial(args.port, 500000, timeout=0.5, write_timeout=5) as link:
        time.sleep(2)
        link.reset_input_buffer()
        for path in paths:
            if path is not None:
                print(f"Frame {path.name}", flush=True)
            try:
                tokens = load_tokens(path, normalized=args.normalized is not None)
                expected_score, expected_trace = reference(tokens)
                if args.power_benchmark is not None:
                    report = power_benchmark(link, tokens, args)
                    if path is not None:
                        report["input"] = str(path)
                    output = (args.output or Path(POWER_REPORT)).parent / POWER_REPORT
                    report["model"] = CONFIG["model"]
                    report["reference_score"] = expected_score
                    report["score_match"] = math.isclose(report["score"], expected_score,
                                                         rel_tol=1e-5, abs_tol=1e-6)
                    save_benchmark(output, report)
                    if not report["score_match"]:
                        raise RuntimeError(f"ANN score differs from Python reference {expected_score:.8f}")
                    return
                score, percentage, elapsed, cpu_mhz, trace = predict(link, tokens, args.trace)
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit(f'{path if path is not None else "Dummy frame"}: {exc}') from exc
            print(f"Standardized score {score:.7f}")
            print(f"Predicted liver fat {percentage:.7f}%")
            print(f"On-device inference {elapsed} µs")
            report = dict(score=score, predicted_target_percent=percentage, inference_us=elapsed)
            report["cpu_mhz"] = cpu_mhz
            report["model"] = CONFIG["model"]
            report["reference_score"] = expected_score
            report["score_match"] = math.isclose(score, expected_score, rel_tol=1e-5, abs_tol=1e-6)
            print(f"Python ANN reference {expected_score:.8f}; "
                  f"score {'PASS' if report['score_match'] else 'MISMATCH'}")
            if args.trace:
                actual = np.asarray(trace).reshape(16, 4, 8)
                close = np.isclose(actual, expected_trace, rtol=1e-5, atol=1e-6)
                report["trace_match"] = bool(close.all())
                report["trace_max_abs_error"] = float(np.max(np.abs(actual - expected_trace)))
                if not close.all():
                    step, stage, neuron = np.argwhere(~close)[0]
                    print(f"First mismatch: step {step}, {('v1', 'relu1', 'v2', 'relu2')[stage]}, "
                          f"neuron {neuron}, ESP32 {actual[step, stage, neuron]:.8f}, "
                          f"Python {expected_trace[step, stage, neuron]:.8f}")
                print(f"All 512 trace values {'PASS' if report['trace_match'] else 'MISMATCH'}")
            if path is not None:
                report["input"] = str(path)
            reports.append(report)

    if batch:
        print(f"Processed {len(reports)} frames.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = dict(frames=reports) if batch else reports[0]
        args.output.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    if any(not row["score_match"] or not row.get("trace_match", True) for row in reports):
        raise SystemExit("ANN verification failed")


if __name__ == "__main__":
    main()
