"""Proof sheet: the supplied reference crop beside the actual folded clay torso, expressive head shots, verdicts."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (32, 34, 38)
TEXT = (230, 230, 230)


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _scaled(path, crop, height):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(tuple(crop))
    w = max(1, round(im.width * height / im.height))
    return im.resize((w, height), Image.LANCZOS)


def compose_proof_sheet(reference, body_crop, face_crop, fold_render, head_shots, lines, passed, out,
                        height: int = 640, head: int = 260) -> dict:
    """Write the sheet. Returns placement boxes and the labels of missing head shots."""
    label_h, pad, title_h = 24, 12, 58
    top = []
    if reference is not None and Path(reference).exists():
        top.append(("supplied reference (hero.png), waist up", _scaled(reference, body_crop, height)))
    top.append(("clay: actual folded torso at the fold frame", _scaled(fold_render, None, height)))
    heads, missing = [], []
    if reference is not None and Path(reference).exists() and face_crop:
        heads.append(("reference face", _scaled(reference, face_crop, head)))
    for path, label in head_shots:
        if Path(path).exists():
            heads.append((label, _scaled(path, None, head)))
        else:
            missing.append(label)
            heads.append((label + " (missing)", Image.new("RGB", (head, head), (90, 40, 40))))
    top_w = sum(im.width for _, im in top) + pad * (len(top) + 1)
    head_w = sum(im.width for _, im in heads) + pad * (len(heads) + 1)
    width = max(top_w, head_w, 900)
    text_h = 20 * len(lines) + 16
    total_h = title_h + label_h + height + pad + label_h + head + pad + text_h
    sheet = Image.new("RGB", (width, total_h), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), "human_motion proof: reference vs folded clay, expressive head shots (Workbench grey clay)",
           fill=(245, 245, 245), font=font(19, True))
    d.text((pad, 33), ("VALIDATION PASSED" if passed else "VALIDATION FAILED") + "  (reopened Human.blend; details "
           "in metrics.json)", fill=(120, 210, 120) if passed else (235, 90, 90), font=font(14, True))
    boxes = {}
    x = pad
    y = title_h + label_h
    for label, im in top:
        d.text((x, y - label_h + 3), label, fill=TEXT, font=font(14))
        sheet.paste(im, (x, y))
        key = "reference_box" if label.startswith("supplied") else "fold_box"
        boxes[key] = (x, y, x + im.width, y + im.height)
        x += im.width + pad
    x = pad
    y = title_h + label_h + height + pad + label_h
    for label, im in heads:
        d.text((x, y - label_h + 3), label, fill=TEXT, font=font(13))
        sheet.paste(im, (x, y))
        x += im.width + pad
    y += head + pad
    for line in lines:
        d.text((pad, y), line, fill=TEXT, font=font(13))
        y += 20
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return {**boxes, "missing": missing, "size": list(sheet.size)}
