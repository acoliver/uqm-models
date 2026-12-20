"""Looping side-by-side GIF (front and three-quarter clay views) with a one-line caption per frame."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .sheet import BG, font

CAPTION = 26


def compose_preview(front: list, quarter: list, labels: list, out: Path, fps: int) -> dict:
    if not front or len(front) != len(quarter) or len(front) != len(labels):
        raise ValueError("front, quarter and labels must be non-empty and of equal length")
    frames = []
    f = font(14)
    for a, b, text in zip(front, quarter, labels):
        ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
        h = max(ia.height, ib.height)
        canvas = Image.new("RGB", (ia.width + ib.width, h + CAPTION), BG)
        canvas.paste(ia, (0, CAPTION))
        canvas.paste(ib, (ia.width, CAPTION))
        ImageDraw.Draw(canvas).text((8, 5), text, fill=(235, 235, 235), font=f)
        frames.append(canvas.convert("L"))  # grey clay: a fixed 256-level grey palette, no per-frame dithering
    frame_ms = int(round(1000 / fps / 10.0)) * 10 if fps > 0 else 40  # GIF delays are in 10 ms units
    frame_ms = max(frame_ms, 40)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, duration=frame_ms, disposal=1,
                   optimize=False)
    return {"frames": len(frames), "frame_ms": frame_ms, "size": list(frames[0].size), "path": str(out)}
