"""Program and verify 32 bytes using the UPduino FPGA's SPI flash controller."""
import argparse
import struct
from time import monotonic, sleep

from ftdi_spi import (CLOCK_DATA_OUTPUTS, EXCHANGE, FLASH_CS, SEND_IMMEDIATE,
                      SET_LOW, FtdiSpi)

PATTERN = bytes.fromhex(
    "00 ff 55 aa 01 80 7f fe 12 34 56 78 89 ab cd ef "
    "10 20 40 80 03 0f f0 c3 5a a5 24 42 de ad be ef"
)
STATUS = {
    1: "JEDEC flash ID was not EF4016",
    2: "Scratch bytes are already programmed; choose another --page",
    3: "Flash refused write-enable or was busy",
    4: "FPGA flash operation timed out",
}


class FlashLink(FtdiSpi):
    def direct_exchange(self, data):
        # Selecting flash releases the FPGA's MISO output.
        select = bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS | FLASH_CS])
        deselect = bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS])
        spi = struct.pack("<BH", EXCHANGE, len(data)-1) + data
        self._write(select + spi + deselect + bytes([SEND_IMMEDIATE]))
        return bytes(self._read(len(data)))

    def direct_jedec(self):
        return self.direct_exchange(b"\x9f\x00\x00\x00")[1:]

    def turn(self):
        # Queue the GO slot and bus release in one FTDI transaction. The FPGA
        # waits 1 ms after receiving GO before it enables its drivers.
        go_slot = b"\x01G"
        command = struct.pack("<BH", EXCHANGE, len(go_slot)-1) + go_slot
        self._write(command + bytes([SET_LOW, 0, 0, SEND_IMMEDIATE]))
        sleep(0.25)  # The FPGA hardware releases its outputs within 100 ms.
        if bytes(self._read(2)) != b"\x00\x00":
            raise OSError("Unexpected GO response; no additional SPI clocks sent")
        self._check_boot()
        # Deselecting after a CS pulse resets link alignment. No flash SPI
        # clocks occur while CS is low. The FPGA retains its result.
        self._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS | FLASH_CS]))
        if self._gpio() & FLASH_CS:
            raise OSError("Could not reset SPI slot alignment")
        self._write(bytes([SET_LOW, 0, CLOCK_DATA_OUTPUTS]))
        self._check_boot()


def read_exact(link, count, stage):
    deadline = monotonic() + 4
    result = bytearray()
    while len(result) < count:
        result.extend(link.read(count - len(result)))
        if len(result) < count and monotonic() >= deadline:
            raise TimeoutError(f"{stage}: received {len(result)} of {count} bytes")
    return bytes(result)


def transfer(link, page, read_only):
    link.write(b"H")
    if read_exact(link, 1, "Bitstream identity") != b"\xf0":
        raise RuntimeError("Expected flash-test bitstream identity")
    link.write((b"R" if read_only else b"W") + bytes([page]) +
               (b"" if read_only else PATTERN))
    if read_exact(link, 1, "Scratch operation acknowledgment") != b"\xa1":
        raise RuntimeError("FPGA did not arm the scratch operation")
    link.turn()
    tag, status = read_exact(link, 2, "FPGA flash result header")
    if tag != 0xf1:
        raise RuntimeError(f"Unexpected result tag 0x{tag:02x}")
    jedec = read_exact(link, 3, "FPGA JEDEC ID")
    print(f"FPGA read JEDEC: {jedec.hex(' ')}", flush=True)
    if status:
        raise RuntimeError(STATUS.get(status, f"Unexpected status 0x{status:02x}"))
    return read_exact(link, len(PATTERN), "Flash data readback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ftdi", default="ftdi://ftdi:232h/1")
    parser.add_argument("--page", type=int, choices=range(16), default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose", action="store_true",
                      help="Compare two read-only JEDEC paths and dump the scratch bytes")
    mode.add_argument("--read-only", action="store_true",
                        help="Verify previously written bytes without programming")
    args = parser.parse_args()
    addr = 0x3ff000 + 256 * args.page
    with FlashLink(args.ftdi) as link:
        # Run FPGA first, so it must wake the flash on its own.
        print(f"{'Read' if args.read_only or args.diagnose else 'Program and verify'} 32 bytes at 0x{addr:06x}",
              flush=True)
        if args.diagnose:
            try:
                actual = transfer(link, args.page, True)
            except RuntimeError as exc:
                print(f"FPGA result: {exc}", flush=True)
                actual = None
            raw_id = link.direct_jedec()
            print(f"FTDI read JEDEC: {raw_id.hex(' ')}", flush=True)
            if raw_id != b"\xef\x40\x16":
                link.direct_exchange(b"\xab")
                sleep(0.01)
                raw_id = link.direct_jedec()
                print(f"FTDI read JEDEC after wake: {raw_id.hex(' ')}", flush=True)
        else:
            actual = transfer(link, args.page, args.read_only)
    if args.diagnose:
        if actual is None:
            raise SystemExit("FPGA flash read did not pass")
        print(f"Scratch data: {actual.hex(' ')}")
        if raw_id != b"\xef\x40\x16":
            raise SystemExit("Direct FTDI JEDEC read differs")
        print("PASS: both paths read EF 40 16")
        return
    print(f"Expected:  {PATTERN.hex(' ')}")
    print(f"Read back: {actual.hex(' ')}")
    if actual != PATTERN:
        raise SystemExit("FAIL: flash readback differs")
    print("PASS: all 32 flash bytes match")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
