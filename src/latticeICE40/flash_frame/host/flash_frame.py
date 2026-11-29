"""Export a reduced RF frame and verify that UPduino reads it from flash."""
import argparse
from pathlib import Path
import struct
from time import sleep
from zlib import crc32

import numpy as np

from ftdi_spi import CLOCK_DATA_OUTPUTS, EXCHANGE, FLASH_CS, SEND_IMMEDIATE, SET_LOW, FtdiSpi

FRAME_BYTES = 256_000
STATUS = {1: "Unexpected flash JEDEC ID (expected ef 40 16)", 2: "FPGA flash read timed out"}


def export_frame(source, target):
    frame = np.load(source, allow_pickle=False, mmap_mode="r")
    if frame.dtype.kind != "i" or frame.dtype.itemsize != 2:
        raise ValueError("Expected signed int16 RF samples")
    if frame.shape == (8, 64, 256):
        if np.any(frame[..., 250:]):
            raise ValueError("Expected six zero padding samples at the end of each channel")
        frame = frame[..., :250]
    if frame.shape != (8, 64, 250):
        raise ValueError(f"Got shape {frame.shape}; expected (8, 64, 250) or (8, 64, 256)")
    target.write_bytes(np.ascontiguousarray(frame, dtype="<i2").tobytes())
    return target


def read_reply(link, size, stage):
    response = bytearray()
    for _ in range(20):
        response.extend(link.read(size - len(response)))
        if len(response) == size:
            return bytes(response)
    raise TimeoutError(f"{stage}: got {len(response)} of {size} bytes")


def read_fpga(url):
    with FtdiSpi(url) as link:
        link.read(1)  # An idle slot immediately after the initial CS reset.
        link.write(b"H")
        if read_reply(link, 1, "Bitstream identity") != b"\xf2":
            raise RuntimeError("Load the full-frame flash diagnostic bitstream")
        link.write(b"B")
        if read_reply(link, 1, "Read acknowledgment") != b"\xa1":
            raise RuntimeError("FPGA did not arm the frame read")

        # Send GO and release SCK/MOSI together, before FPGA bus ownership.
        go = struct.pack("<BH", EXCHANGE, 1) + b"\x01G"
        link._write(go + bytes([SET_LOW, 0, 0, SEND_IMMEDIATE]))
        print("FPGA reading flash. Waiting for the bus to be released.", flush=True)
        sleep(2.5)  # The reader watchdog releases the bus within 2 seconds at 12 MHz.
        if bytes(link._read(2)) != b"\x00\x00":
            raise OSError("Unexpected GO slot reply")
        link._check_boot()

        link._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS | FLASH_CS]))
        if link._gpio() & FLASH_CS:
            raise OSError("Could not assert CS for slot alignment")
        link._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS]))
        link._check_boot()

        tag, status, count, checksum = struct.unpack("<BBII", read_reply(link, 10, "Frame result"))
        if tag != 0xf3:
            raise RuntimeError(f"Unexpected frame result tag 0x{tag:02x}")
        if status:
            raise RuntimeError(f"{STATUS.get(status, f'FPGA error {status}')}; {count:,} bytes read")
        return count, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert the selected int16 RF .npy to raw flash bytes")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("image", type=Path)
    verify = commands.add_parser("verify", help="Ask FPGA to read flash and verify byte count and CRC")
    verify.add_argument("image", type=Path)
    verify.add_argument("--ftdi", default="ftdi://ftdi:232h/1")
    args = parser.parse_args()

    if args.command == "prepare":
        export_frame(args.source, args.image)
    data = args.image.read_bytes()
    if len(data) != FRAME_BYTES:
        raise ValueError(f"Expected {FRAME_BYTES:,} bytes, got {len(data):,}")
    expected_crc = crc32(data)
    print(f"{args.image}: {len(data):,} bytes, CRC-32 {expected_crc:08x}")
    if args.command == "verify":
        count, checksum = read_fpga(args.ftdi)
        print(f"FPGA: {count:,} bytes, CRC-32 {checksum:08x}")
        if (count, checksum) != (len(data), expected_crc):
            raise RuntimeError("FPGA flash read differs from the local frame")
        print("PASS: whole-frame flash read")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None
