"""Grey-clay comparison sheet: concept crops, original head, transferred neutral/fold/motion and audit verdict."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PANELS = (
    ("upper_front", "neutral (frame 1) front"),
    ("upper_side", "neutral side"),
    ("fold_front", "reference pose f2 (fold)"),
    ("fold_quarter", "fold quarter"),
    ("head_front", "head front"),
    ("head_side", "head side"),
    ("head_quarter", "head quarter"),
    ("head_yaw", "head yaw 30 deg"),
    ("blink_L", "eyeBlink_L = 1"),
    ("blink_R", "eyeBlink_R = 1"),
    ("jaw_open", "jawOpen = 1"),
    ("jaw_open_side", "jawOpen side"),
    ("funnel", "mouthFunnel = 1"),
    ("yaw_blink_jaw", "yaw + both blinks + jaw 0.6"),
    ("fold_yaw_blink_jaw", "fold + yaw + blink + jaw"),
)
BEFORE = (("original_head_front", "input Body.blend head front"), ("original_head_side", "input head side"))
TILE = 300
LABEL = 22
BG = (32, 34, 38)


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _tile(path: Path | None, label: str, colour, crop=None):
    tile = Image.new("RGB", (TILE, TILE + LABEL), BG)
    d = ImageDraw.Draw(tile)
    if path is not None and Path(path).exists():
        im = Image.open(path).convert("RGB")
        if crop:
            im = im.crop(crop)
        im.thumbnail((TILE, TILE))
        tile.paste(im, ((TILE - im.width) // 2, LABEL + (TILE - im.height) // 2))
        missing = False
    else:
        d.text((10, LABEL + TILE // 2), "missing render", fill=(230, 80, 80), font=_font(14, True))
        missing = True
    d.rectangle([0, 0, TILE - 1, 3], fill=colour)
    d.text((6, 5), label, fill=(225, 225, 225), font=_font(13))
    return tile, missing


def compose_sheet(render_dir, work_dir, reference, crops, out, audit: dict) -> list[str]:
    """Write the sheet; returns the names of panels whose render was missing."""
    render_dir, work_dir = Path(render_dir), Path(work_dir)
    tiles, missing = [], []
    amber, grey, blue = (230, 170, 60), (150, 150, 150), (90, 150, 230)
    if reference is not None:
        for k, crop in enumerate(crops):
            tiles.append(_tile(reference, "concept (upper body)" if k == 0 else "concept (face)", amber, crop)[0])
    for name, label in BEFORE:
        tiles.append(_tile(work_dir / f"{name}.png", label, grey)[0])
    for name, label in PANELS:
        tile, gone = _tile(render_dir / f"{name}.png", label, blue)
        tiles.append(tile)
        if gone:
            missing.append(name)
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    header = 60
    checks = audit.get("checks", [])
    footer = 24 + 16 * ((len(checks) + 1) // 2)
    sheet = Image.new("RGB", (cols * TILE, header + rows * (TILE + LABEL) + footer), BG)
    d = ImageDraw.Draw(sheet)
    verdict = "AUDIT PASSED" if audit.get("passed") else "AUDIT FAILED"
    d.text((10, 8), "human_transfer: ICT face fitted onto the continuous body head (grey clay, no masks)",
           fill=(240, 240, 240), font=_font(20, True))
    d.text((10, 36), f"{verdict}  {sum(c['passed'] for c in checks)}/{len(checks)} checks of the reopened file;"
           "  amber = concept art, grey = input body, blue = transferred result", fill=(200, 200, 200), font=_font(13))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * TILE, header + (i // cols) * (TILE + LABEL)))
    y0 = header + rows * (TILE + LABEL) + 8
    for i, c in enumerate(checks):
        x = 10 + (i % 2) * (cols * TILE // 2)
        y = y0 + 16 * (i // 2)
        d.text((x, y), ("PASS  " if c["passed"] else "FAIL  ") + c["name"],
               fill=(120, 210, 120) if c["passed"] else (235, 90, 90), font=_font(12))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return missing
