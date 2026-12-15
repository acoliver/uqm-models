"""Contact sheet for one character: original art, concept, turnaround and model renders.

python tools/contact_sheet.py <race_dir> <out.png> [title]

Uses whichever of these exist in <race_dir>: sprite_4x.png, hero.png, turnaround.png
(or turnaround_*.png), previews/clay_035.png, previews/tex_{000,035,325,090,180}.png
and game_regions.png. Missing panels are left out.
"""
import glob
import os
import sys

from PIL import Image, ImageDraw, ImageFont

d, out = sys.argv[1], sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(os.path.normpath(d))
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
FS = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
CELL_H = 420
GAP = 12


def load(p):
    return Image.open(p).convert("RGB") if p and os.path.exists(p) else None


def first(*pats):
    for pat in pats:
        hits = sorted(glob.glob(os.path.join(d, pat)))
        if hits:
            return hits[0]
    return None


rows = [
    [("original sprite", first("sprite_4x.png")), ("concept", first("hero.png")),
     ("turnaround", first("turnaround.png", "turnaround_*.png"))],
    [("clay, three-quarter", first("previews/clay_035.png")), ("front", first("previews/tex_000.png")),
     ("three-quarter left", first("previews/tex_035.png")), ("three-quarter right", first("previews/tex_325.png"))],
    [("side", first("previews/tex_090.png")), ("back", first("previews/tex_180.png")),
     ("what the game animates", first("game_regions.png"))],
]
built = []
for row in rows:
    cells = []
    for label, p in row:
        im = load(p)
        if im is None:
            continue
        h = CELL_H if label != "what the game animates" else int(CELL_H * 1.6)
        im = im.resize((max(1, int(im.width * h / im.height)), h), Image.LANCZOS)
        cells.append((label, im))
    if cells:
        built.append(cells)
W = max(sum(im.width for _, im in r) + GAP * (len(r) + 1) for r in built)
H = 60 + sum(max(im.height for _, im in r) + 34 + GAP for r in built)
sheet = Image.new("RGB", (W, H), (22, 22, 26))
dr = ImageDraw.Draw(sheet)
dr.text((GAP, 16), title, fill=(255, 225, 120), font=F)
y = 60
for r in built:
    x = GAP
    for label, im in r:
        dr.text((x, y), label, fill=(200, 200, 210), font=FS)
        sheet.paste(im, (x, y + 24))
        x += im.width + GAP
    y += max(im.height for _, im in r) + 34 + GAP
sheet.save(out)
small = sheet.copy()
small.thumbnail((1600, 1600))
small.save(os.path.splitext(out)[0] + ".look.jpg", quality=82)
print(f"wrote {out} ({W}x{H})")
