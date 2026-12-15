"""Split a three-panel turnaround sheet into the views the multi-view shape model wants.

python tools/split_turnaround.py <turnaround.png> <views_dir> [size]

The sheet is FRONT | LEFT SIDE (facing image-left) | BACK on white. Panels are
separated at the two widest runs of near-white columns near the 1/3 and 2/3
marks (falling back to equal thirds). Each panel is cropped to its subject,
padded to a white square with a 6% margin and resized. right.png is the
mirrored left view, which assumes the character is roughly left-right
symmetric.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageOps

src, out = sys.argv[1], sys.argv[2]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
im = Image.open(src).convert("RGB")
a = np.asarray(im).astype(np.int16)
ink = (255 - a.min(axis=2)) > 28  # anything clearly not white
col = ink.mean(axis=0)
W = im.width


def best_gap(lo, hi):
    """Centre of the longest run of empty columns in [lo, hi)."""
    empty = col[lo:hi] < 0.004
    best, run, start = (0, (lo + hi) // 2), 0, 0
    for i, e in enumerate(empty):
        if e:
            if run == 0:
                start = i
            run += 1
            if run > best[0]:
                best = (run, lo + start + run // 2)
        else:
            run = 0
    return best[1] if best[0] >= 3 else (lo + hi) // 2


c1 = best_gap(int(W * 0.22), int(W * 0.45))
c2 = best_gap(int(W * 0.55), int(W * 0.78))
print(f"panel cuts at x={c1}, {c2} of {W}")
os.makedirs(out, exist_ok=True)
for name, (x0, x1) in zip(("front", "left", "back"), ((0, c1), (c1, c2), (c2, W))):
    m = ink[:, x0:x1]
    ys, xs = np.where(m)
    if len(xs) == 0:
        raise SystemExit(f"empty panel {name}")
    bx0, bx1, by0, by1 = xs.min() + x0, xs.max() + x0 + 1, ys.min(), ys.max() + 1
    crop = im.crop((bx0, by0, bx1, by1))
    side = int(max(crop.size) * 1.12)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    sq = sq.resize((size, size), Image.LANCZOS)
    sq.save(os.path.join(out, f"{name}.png"))
    if name == "left":
        ImageOps.mirror(sq).save(os.path.join(out, "right.png"))
    print(f"{name}: subject {bx1 - bx0}x{by1 - by0}")
