"""Check an UPduino running the flash_diagnostics bitstream.

Place this beside the patched load_into_flash.py and ftdi_spi.py.
Reads only by default. --write programs 32 bytes on a blank scratch page.
"""

# Print raw SPI slots, check all three replies, then read JEDEC and scratch data.
# python3 host/check_flash.py

# Also program the 32-byte pattern and verify it twice.
# python3 host/check_flash.py --write --page 1

import argparse
import struct

from ftdi_spi import EXCHANGE, SEND_IMMEDIATE
from load_into_flash import FlashLink, PATTERN, transfer

IDLE_SLOT = b"\x00\x00"
BLANK = b"\xff" * len(PATTERN)


def exchange_slots(link, slots):
    command = struct.pack("<BH", EXCHANGE, len(slots) - 1)
    link._write(command + slots + bytes([SEND_IMMEDIATE]))
    reply = bytes(link._read(len(slots)))
    pairs = " | ".join(reply[i:i + 2].hex(" ") for i in range(0, len(reply), 2))
    print(f"  MOSI {slots.hex(' ')} -> MISO {pairs}")
    return reply


def check_host_link(url, page):
    print("[1] Raw FTDI-to-FPGA slots")
    tests = (
        ("Identity", b"\x01H", 0xf0),
        ("Unknown command", b"\x01?", 0xee),
        ("Arm read without starting it", bytes([1, ord("R"), 1, page]), 0xa1),
    )
    for label, request, expected in tests:
        print(f"{label} (expect 01 {expected:02x})")
        with FlashLink(url) as link:
            print(f"  GPIO 0x{link._gpio():02x}")
            reply = bytearray(exchange_slots(link, IDLE_SLOT))
            for offset in range(0, len(request), 2):
                reply.extend(exchange_slots(link, request[offset:offset + 2]))
            for _ in range(4):
                reply.extend(exchange_slots(link, IDLE_SLOT))

        if any(tag not in (0, 1) for tag in reply[::2]):
            raise RuntimeError(f"{label}: invalid SPI slot flag")
        data = bytes(value for tag, value in zip(reply[::2], reply[1::2]) if tag == 1)
        if data != bytes([expected]):
            raise RuntimeError(f"{label}: expected {expected:02x}, received {data.hex(' ') or '(none)'}")
        print("  PASS")


def scratch_transfer(url, page, *, read_only):
    with FlashLink(url) as link:
        exchange_slots(link, IDLE_SLOT)
        return transfer(link, page, read_only=read_only)


def verify_pattern(label, actual):
    print(f"  Expected {PATTERN.hex(' ')}")
    print(f"  Read     {actual.hex(' ')}")
    if actual != PATTERN:
        raise RuntimeError(f"{label}: data mismatch")
    print("  PASS: all 32 bytes match")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ftdi", default="ftdi://ftdi:232h/1", help="PyFtdi device URL")
    parser.add_argument("--page", type=int, choices=range(16), default=0, help="Scratch page index")
    parser.add_argument("--write", action="store_true", help="Program and verify a blank scratch page")
    args = parser.parse_args()
    address = 0x3ff000 + 256 * args.page

    check_host_link(args.ftdi, args.page)
    print(f"[2] FPGA JEDEC and scratch read at 0x{address:06x}")
    data = scratch_transfer(args.ftdi, args.page, read_only=True)
    print(f"  Scratch {data.hex(' ')}")
    print("  PASS: FPGA completed the flash read")

    if not args.write:
        print("[3] Pattern write skipped. Use --write to test a blank scratch page.")
        return
    if data != BLANK:
        raise RuntimeError(f"Scratch page {args.page} is already programmed. Choose a blank --page.")

    print(f"[3] Program and verify 32 bytes at 0x{address:06x}")
    verify_pattern("Immediate readback", scratch_transfer(args.ftdi, args.page, read_only=False))
    print("Fresh SPI session readback")
    verify_pattern("Fresh readback", scratch_transfer(args.ftdi, args.page, read_only=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None
