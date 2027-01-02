"""Assess completed expression-study movies through private real-time playback."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from keelmove import perform

STUDY = Path(__file__).resolve().parent / "expression-study"
FPS = 24.0
RESOLUTIONS = {"seated": (1458, 642), "portrait": (1200, 1200)}
PTS_PATTERN = re.compile(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:\s*(-?[\d.]+)")
SIZE_PATTERN = re.compile(r"\bn:\s*\d+.*?\bs:(\d+)x(\d+)")
SELECTED = {
    "003": list(range(13, 19)),
    "040": list(range(24, 30)) + [51, 93, 136] + list(range(158, 165)),
}


def validate_presentation_timestamps(timestamps: list[float], fps: float = FPS) -> int:
    if not timestamps or not np.isfinite(timestamps).all():
        raise ValueError("presentation timestamps must be nonempty and finite")
    period = 1.0 / fps
    for previous, current in zip(timestamps, timestamps[1:]):
        delta = current - previous
        if delta <= 1e-9:
            raise ValueError("duplicate or unordered presentation timestamp")
        if abs(delta - period) > 0.002:
            raise ValueError(f"missing presentation timestamp: interval {delta:.6f}s")
    return len(timestamps)


def validate_scores(audio_lag: float, correlation: float) -> bool:
    if not np.isfinite([audio_lag, correlation]).all():
        raise ValueError("playback scores must be finite")
    return True


def validate_audio_alignment(audio_lag: float, correlation: float) -> bool:
    validate_scores(audio_lag, correlation)
    if abs(audio_lag) > 1 or correlation < .90:
        raise ValueError(f"audio alignment failed: offset={audio_lag} samples correlation={correlation:.5f}")
    return True


def validate_resolution(size: tuple[int, int], view: str) -> tuple[int, int]:
    try:
        expected = RESOLUTIONS[view]
    except KeyError as error:
        raise ValueError("view must be seated or portrait") from error
    if size != expected:
        raise ValueError(f"resolution {size[0]}x{size[1]} != expected {expected[0]}x{expected[1]} for {view}")
    return expected


def validate_delivery(key: str, frame_count: int, view: str) -> tuple[int, int]:
    if key not in perform.DELIVERIES:
        raise ValueError(f"unknown delivery key: {key}")
    expected = perform.DELIVERIES[key]
    if frame_count != expected:
        raise ValueError(f"frame count {frame_count} != expected {expected} for {key}")
    return RESOLUTIONS[view] if view in RESOLUTIONS else validate_resolution((0, 0), view)


def selected_frames(key: str) -> list[int]:
    try:
        return list(SELECTED[key])
    except KeyError as error:
        raise ValueError(f"unknown delivery key: {key}") from error


def face_crop(frame: np.ndarray, view: str) -> Image.Image:
    height, width = frame.shape[:2]
    validate_resolution((width, height), view)
    if view == "seated":
        box = (int(width * .72), int(height * .055), int(width * .88), int(height * .46))
    else:
        box = (int(width * .25), int(height * .20), int(width * .75), int(height * .70))
    return Image.fromarray(frame).crop(box)


def ensure_new_output(path: str | Path, exists: bool | None = None) -> None:
    target_exists = Path(path).exists() if exists is None else exists
    if target_exists:
        raise FileExistsError(f"refusing to overwrite {path}")


def _present(movie: Path) -> tuple[list[float], tuple[int, int]]:
    command = [str(perform.FFMPEG), "-nostdin", "-hide_banner", "-v", "info", "-re",
               "-i", str(movie), "-map", "0:v:0", "-map", "0:a:0", "-vf", "showinfo",
               "-f", "null", "-"]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"private playback failed for {movie.name}: {result.stderr[-1200:]}")
    timestamps = [float(value) for value in PTS_PATTERN.findall(result.stderr)]
    sizes = {(int(width), int(height)) for width, height in SIZE_PATTERN.findall(result.stderr)}
    if len(sizes) != 1:
        raise ValueError(f"could not determine one real video resolution for {movie.name}: {sorted(sizes)}")
    validate_presentation_timestamps(timestamps)
    return timestamps, sizes.pop()


def _decode_frames(movie: Path, size: tuple[int, int]) -> list[np.ndarray]:
    width, height = size
    command = [str(perform.FFMPEG), "-nostdin", "-v", "error", "-i", str(movie),
               "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.check_output(command)
    frame_size = width * height * 3
    if len(raw) % frame_size:
        raise ValueError(f"truncated decoded frame from {movie}")
    return [np.frombuffer(raw[index:index + frame_size], dtype=np.uint8)
            .reshape(height, width, 3).copy()
            for index in range(0, len(raw), frame_size)]


def write_review(reviews: list[tuple[str, dict[int, np.ndarray]]], view: str, path: str | Path) -> None:
    cells = [(key, index, frames[index]) for key, frames in reviews
             for index in selected_frames(key)]
    columns, tile_w, tile_h, label_h = (6, 200, 220, 22)
    rows = (len(cells) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h)), "#171620")
    draw = ImageDraw.Draw(sheet)
    for cell, (key, index, frame) in enumerate(cells):
        image = face_crop(frame, view)
        image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
        x, y = (cell % columns) * tile_w, (cell // columns) * (tile_h + label_h)
        sheet.paste(image, (x, y + label_h))
        draw.text((x + 5, y + 4), f"{key} frame {index:03d}", fill="white")
    sheet.save(path, format="JPEG", quality=88, optimize=True)


def assess(view: str) -> Path:
    if view not in RESOLUTIONS:
        raise ValueError("view must be seated or portrait")
    destination = STUDY / "delivery" / view
    if not destination.is_dir():
        raise FileNotFoundError(destination)
    review_path = destination / "playcheck-review.jpg"
    summary_path = destination / "playcheck-summary.txt"
    ensure_new_output(review_path)
    ensure_new_output(summary_path)
    summaries: list[str] = []
    reviews: list[tuple[str, dict[int, np.ndarray]]] = []
    for key in ("003", "040"):
        movie = destination / f"{key}.mp4"
        if not movie.is_file():
            raise FileNotFoundError(f"required movie is missing: {movie}")
        timestamps, size = _present(movie)
        actual_size = validate_resolution(size, view)
        validate_delivery(key, len(timestamps), view)
        frames = _decode_frames(movie, actual_size)
        if len(frames) != len(timestamps):
            raise ValueError(f"playback/decode count mismatch for {movie.name}")
        indexes = selected_frames(key)
        if max(indexes) >= len(frames):
            raise ValueError(f"selected review frame is missing from {movie.name}")
        audio_path = STUDY.parent.parent / "tidalvoice" / f"{key}.wav"
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        source = perform._read_source_audio(audio_path)
        encoded = perform._decode_audio(movie)
        lag, corr = perform.audio_alignment(source, encoded)
        validate_audio_alignment(lag, corr)
        reviews.append((key, {index: frames[index] for index in indexes}))
        summaries.append(f"{key}: presented={len(timestamps)} resolution={size[0]}x{size[1]} duration={len(timestamps) / FPS:.3f}s audio_lag={lag} samples correlation={corr:.5f}")
    write_review(reviews, view, review_path)
    summary_path.write_text("\n".join(summaries) + "\n", encoding="utf-8")
    print("\n".join(summaries))
    print(f"review: {review_path}")
    return summary_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=tuple(RESOLUTIONS))
    assess(parser.parse_args(argv).view)


if __name__ == "__main__":
    main()
