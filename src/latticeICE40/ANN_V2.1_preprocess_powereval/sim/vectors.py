"""Generate full-frame SPI flash and golden token/packet fixtures."""
from pathlib import Path
import sys
from zlib import crc32

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))
from run_ann_preprocess import FRAME_SHAPE, WEIGHTS, reference_for_image
from reference import load_weights


def write_hex(path, values, digits):
    path.write_text("".join(f"{int(value):0{digits}x}\n" for value in values))


cfg, _, weights = load_weights(WEIGHTS)
e, c, s = np.indices(FRAME_SHAPE)
rf = ((e * 137 + c * 53 + s * 47 + e * c * s) % 641 - 320).astype("<i2")
rf[0, 0, :16] = 0
rf[0, 0, 0] = -32768
rf[1, :8, :16] = 65
rf[1, 0, 0] += 52  # Sum 8372 exercises float32 tie rounding.
rf[7, 56:, 240:] = -1024  # Final bin includes six zeros per channel.
image = rf.tobytes()
score, token_crc, tokens = reference_for_image(image, cfg, weights)
assert tokens[0, 8] == 3306  # Q12 round-to-nearest-even at the float32 tie.
folder = Path("build/vectors")
folder.mkdir(parents=True, exist_ok=True)
write_hex(folder / "rf.mem", image, 2)
write_hex(folder / "tokens.mem", tokens.ravel(), 4)
write_hex(folder / "result.mem", [score & 0xffffffff, crc32(image), token_crc], 8)
print(f"Reference score {score}, RF CRC {crc32(image):08x}, token CRC {token_crc:04x}")
