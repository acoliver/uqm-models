"""Render private full-resolution timed head closeups for expression review."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "keelmove" / "expression-study"
FFMPEG = ROOT.parents[1] / "human-lab/pose-system/repair/model-study/facet/radio/ffmpeg"
COUNTS = {"003": 37, "040": 174}
SIZE = 1200
FPS = 24


def crop_regions(frame: np.ndarray) -> dict[str, Image.Image]:
    """Return separately labeled eye and mouth review crops from a square frame."""
    frame = np.asarray(frame)
    if frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
        raise ValueError("frame must be a 1200x1200 RGB uint8 image")
    image = Image.fromarray(frame)
    return {
        "eyes": image.crop((300, 330, 900, 560)),
        "mouth": image.crop((390, 570, 810, 810)),
    }


def selected_frames(key: str, aperture: np.ndarray) -> list[int]:
    """Select event frames and adjacent frames for blinks and mouth transitions."""
    if key not in COUNTS:
        raise ValueError("key must be '003' or '040'")
    aperture = np.asarray(aperture, dtype=np.float64)
    if aperture.shape != (COUNTS[key],) or not np.isfinite(aperture).all():
        raise ValueError(f"{key} aperture must contain {COUNTS[key]} finite values")
    blink_events = (10,) if key == "003" else (51, 93, 136)
    peak = int(np.argmax(aperture))
    seal = 16 if key == "003" else 51
    events = {0, COUNTS[key] - 1, peak, seal, *blink_events}
    chosen = {max(0, min(COUNTS[key] - 1, event + delta))
              for event in events for delta in (-1, 0, 1)}
    return sorted(chosen)


def encode_arguments(movie: Path, audio: Path) -> list[str]:
    return [str(FFMPEG), "-nostdin", "-n", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
            "-framerate", str(FPS), "-i", "pipe:0", "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
            "-threads", "1", "-preset", "fast", "-crf", "15",
            "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
            "-c:a", "aac", "-ar", "44100", "-b:a", "128k",
            "-movflags", "+faststart", str(movie)]


def _write_sheet(frames: dict[int, np.ndarray], indexes: list[int], key: str, path: Path) -> None:
    tile_w, tile_h, label_h = 300, 138, 22
    columns = 4
    rows = (len(indexes) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * (2 * tile_h + label_h + 4)), "#171620")
    draw = ImageDraw.Draw(sheet)
    for cell, index in enumerate(indexes):
        crops = crop_regions(frames[index])
        x, y = (cell % columns) * tile_w, (cell // columns) * (2 * tile_h + label_h + 4)
        draw.text((x + 4, y + 3), f"{key} frame {index:03d}  eyes / mouth", fill="white")
        for row, name in enumerate(("eyes", "mouth")):
            crop = crops[name]
            crop.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            sheet.paste(crop, (x + (tile_w - crop.width) // 2, y + label_h + row * (tile_h + 2)))
    sheet.save(path, format="JPEG", quality=88, subsampling=1)


def _decode_selected(movie: Path, key: str, indexes: list[int]) -> dict[int, np.ndarray]:
    process = subprocess.Popen([str(FFMPEG), "-nostdin", "-v", "error", "-i", str(movie),
                                "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                               stdout=subprocess.PIPE)
    assert process.stdout is not None
    frame_bytes = SIZE * SIZE * 3
    wanted = set(indexes)
    selected: dict[int, np.ndarray] = {}
    frame_index = 0
    while True:
        raw = process.stdout.read(frame_bytes)
        if not raw:
            break
        if len(raw) != frame_bytes:
            process.wait()
            raise ValueError("truncated decoded closeup frame")
        if frame_index in wanted:
            selected[frame_index] = np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3).copy()
        frame_index += 1
    result = process.wait()
    if result:
        raise RuntimeError(f"FFmpeg decode failed with status {result}")
    if frame_index != COUNTS[key]:
        raise ValueError(f"decoded {frame_index} frames for {key}, expected {COUNTS[key]}")
    return selected


def export() -> Path:
    destination = STUDY / "delivery" / "portrait"
    destination.mkdir(parents=True, exist_ok=False)
    from keelmove import portrait

    for key, count in COUNTS.items():
        source = np.load(ROOT / "tidalvoice" / f"{key}.npz", allow_pickle=False)
        audio = ROOT / "tidalvoice" / f"{key}.wav"
        try:
            if len(source["indices"]) != count:
                raise ValueError(f"{key} motion must contain {count} frames")
            if not audio.is_file():
                raise FileNotFoundError(audio)
            indexes = selected_frames(key, portrait.oral._study(key)["weights"][:, 0])
            movie = destination / f"{key}.mp4"
            process = subprocess.Popen(encode_arguments(movie, audio), stdin=subprocess.PIPE)
            assert process.stdin is not None
            try:
                for frame_index in range(count):
                    if frame_index % 24 == 0:
                        print(f"{key} {frame_index}/{count}", flush=True)
                    frame = portrait.render(key, frame_index)
                    if frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
                        raise ValueError(f"portrait.render({key}, {frame_index}) must return RGB uint8 1200x1200")
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                if process.wait():
                    raise RuntimeError(f"FFmpeg encode failed for {key}")
            except BaseException:
                if process.poll() is None:
                    process.stdin.close()
                    process.wait()
                raise
            decoded = _decode_selected(movie, key, indexes)
            _write_sheet(decoded, indexes, key, destination / f"{key}-review.jpg")
            print(f"{key}: encoded and decoded {count} frames; review frames {indexes}", flush=True)
        finally:
            source.close()
    return destination


if __name__ == "__main__":
    export()
