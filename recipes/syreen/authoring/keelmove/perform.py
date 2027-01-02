"""Export and validate the two timed native oral performances."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import wave

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import correlate, correlation_lags

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "keelmove" / "expression-study"
FFMPEG = ROOT.parents[1] / "human-lab/pose-system/repair/model-study/facet/radio/ffmpeg"
DELIVERIES = {"003": 37, "040": 174}
INPUT_SIZE = (1944, 856)
OUTPUT_SIZE = (1458, 642)
FPS = 24
AUDIO_RATE = 44100


def resolve_destination(base: Path, relative: str, create: bool = False) -> Path:
    """Resolve and optionally reserve a new directory beneath expression-study."""
    relative_path = Path(relative)
    if (not relative or not relative_path.parts or relative_path.is_absolute() or
            any(part in (".", "..") for part in relative_path.parts)):
        raise ValueError("destination must be a fresh relative child of expression-study")
    base = Path(base).resolve()
    destination = base / relative_path
    if not destination.resolve().is_relative_to(base):
        raise ValueError("destination must remain inside expression-study")
    if create:
        destination.mkdir(parents=True, exist_ok=False)
    elif destination.exists():
        raise FileExistsError(destination)
    return destination


def ffmpeg_encode_arguments(movie: Path, audio: Path = Path("audio.wav")) -> list[str]:
    return [
        str(FFMPEG), "-nostdin", "-n", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1944x856",
        "-framerate", str(FPS), "-i", "pipe:0", "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
        "-threads", "1", "-preset", "fast", "-crf", "14",
        "-vf", "scale=1458:642:out_color_matrix=bt709,format=yuv420p",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-c:a", "aac", "-ac", "1", "-ar", str(AUDIO_RATE), "-b:a", "128k",
        "-movflags", "+faststart", str(movie),
    ]


def audio_alignment(source: np.ndarray, decoded: np.ndarray) -> tuple[int, float]:
    """Return decoded offset in samples and peak normalized cross-correlation."""
    source = np.asarray(source, dtype=np.float64).reshape(-1)
    decoded = np.asarray(decoded, dtype=np.float64).reshape(-1)
    if min(len(source), len(decoded)) < 2 or not np.isfinite(source).all() or not np.isfinite(decoded).all():
        raise ValueError("audio signals must contain finite samples")
    if np.linalg.norm(source) < 1e-8 or np.linalg.norm(decoded) < 1e-8:
        raise ValueError("audio signal is silent")
    full = correlate(decoded, source, mode="full", method="fft")
    lags = correlation_lags(len(decoded), len(source), mode="full")
    lag = int(lags[np.argmax(full)])
    if lag >= 0:
        left, right = source[:min(len(source), len(decoded) - lag)], decoded[lag:lag + min(len(source), len(decoded) - lag)]
    else:
        left, right = source[-lag:-lag + min(len(source) + lag, len(decoded))], decoded[:min(len(source) + lag, len(decoded))]
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    score = float(np.dot(left, right) / denom) if denom else 0.
    return lag, score


def validate_video_metrics(frame_count: int, fps: float, duration: float,
                           frame_mae: list[float], expected_frames: int) -> bool:
    if frame_count != expected_frames:
        raise ValueError(f"frame count {frame_count} != expected {expected_frames}")
    if not np.isfinite(fps) or abs(fps - FPS) > 0.01:
        raise ValueError(f"frame rate {fps} != {FPS}")
    expected_duration = expected_frames / FPS
    if abs(duration - expected_duration) > 1 / FPS + 0.002:
        raise ValueError(f"duration {duration:.6f} != expected {expected_duration:.6f}")
    if len(frame_mae) != expected_frames - 1 or any(not np.isfinite(x) or x > 35. for x in frame_mae):
        raise ValueError("decoded frame continuity check failed")
    return True


def filmstrip_groups(frame_count: int) -> list[list[int]]:
    if frame_count < 24:
        raise ValueError("filmstrip requires at least 24 decoded frames")
    pages = (frame_count + 39) // 40
    quotient, remainder = divmod(frame_count, pages)
    groups, start = [], 0
    for page in range(pages):
        size = quotient + (page < remainder)
        groups.append(list(range(start, start + size)))
        start += size
    if any(not 24 <= len(group) <= 40 for group in groups):
        raise ValueError("cannot divide frames into review sheets of 24 to 40 frames")
    return groups


def _decode_audio(movie: Path) -> np.ndarray:
    data = subprocess.check_output([
        str(FFMPEG), "-nostdin", "-v", "error", "-i", str(movie), "-vn",
        "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(data, dtype="<f4").copy()


def _read_source_audio(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        channels, width, rate, count = (source.getnchannels(), source.getsampwidth(),
                                        source.getframerate(), source.getnframes())
        raw = source.readframes(count)
    if channels != 1 or width != 2:
        raise ValueError(f"expected original mono 16-bit WAV: {path}")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.
    if rate != AUDIO_RATE:
        # Resampling is for comparison only; the source WAV remains the encoded input unchanged.
        from scipy.signal import resample_poly
        from math import gcd
        factor = gcd(AUDIO_RATE, rate)
        samples = resample_poly(samples, AUDIO_RATE // factor, rate // factor).astype(np.float32)
    return samples


def _face_crop(frame: np.ndarray) -> Image.Image:
    height, width = frame.shape[:2]
    # The wide portrait keeps the speaking head on the right; crop from decoded pixels.
    box = (int(width * .72), int(height * .055), int(width * .88), int(height * .46))
    return Image.fromarray(frame).crop(box)


def _write_sheets(frames: list[np.ndarray], key: str, destination: Path, kind: str) -> None:
    groups = filmstrip_groups(len(frames))
    for page, indexes in enumerate(groups, 1):
        columns = 5
        tile_w, tile_h = ((320, 163) if kind == "wide" else (240, 270))
        label_h = 22
        rows = (len(indexes) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h)), "#171620")
        draw = ImageDraw.Draw(sheet)
        for cell, index in enumerate(indexes):
            image = Image.fromarray(frames[index]) if kind == "wide" else _face_crop(frames[index])
            image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            x, y = (cell % columns) * tile_w, (cell // columns) * (tile_h + label_h)
            sheet.paste(image, (x, y + label_h))
            draw.text((x + 5, y + 4), f"{key} frame {index:03d}", fill="white")
        path = destination / f"{key}-{kind}-{page:02d}.jpg"
        sheet.save(path, format="JPEG", quality=90, subsampling=0)


def _encode(key: str, audio: Path, movie: Path, renderer) -> None:
    command = ffmpeg_encode_arguments(movie, audio)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for index in range(DELIVERIES[key]):
            if index % 24 == 0: print(key, index, flush=True)
            frame = renderer(key, index, wide=True)
            if frame.shape != (INPUT_SIZE[1], INPUT_SIZE[0], 3) or frame.dtype != np.uint8:
                raise ValueError(f"render({key}, {index}, wide=True) must return RGB uint8 1944x856")
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        result = process.wait()
        if result:
            raise RuntimeError(f"FFmpeg encode failed with status {result}")
    except BaseException:
        if process.poll() is None:
            process.stdin.close()
            process.wait()
        raise


def _validate_and_review(key: str, movie: Path, audio: Path, destination: Path) -> None:
    # FFmpeg emits every decoded RGB frame; metrics and review sheets use this decode, not render input.
    command = [str(FFMPEG), "-nostdin", "-v", "error", "-i", str(movie), "-map", "0:v:0",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert process.stdout is not None
    frame_bytes = OUTPUT_SIZE[0] * OUTPUT_SIZE[1] * 3
    decoded: list[np.ndarray] = []
    differences: list[float] = []
    previous = None
    while True:
        raw = process.stdout.read(frame_bytes)
        if not raw:
            break
        if len(raw) != frame_bytes:
            process.wait()
            raise ValueError("truncated decoded video frame")
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3).copy()
        if previous is not None:
            differences.append(float(np.mean(np.abs(frame.astype(np.int16) - previous.astype(np.int16)))))
        previous = frame
        decoded.append(frame)
    result = process.wait()
    if result:
        raise RuntimeError(f"FFmpeg decode failed with status {result}")

    capture = cv.VideoCapture(str(movie))
    if not capture.isOpened():
        raise ValueError(f"cannot inspect encoded movie {movie}")
    metadata_count = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv.CAP_PROP_FPS))
    capture.release()
    if metadata_count != len(decoded):
        raise ValueError(f"metadata reports {metadata_count} frames but decoded {len(decoded)}")
    duration = metadata_count / fps if fps > 0 else float("nan")
    validate_video_metrics(len(decoded), fps, duration, differences, DELIVERIES[key])

    original = _read_source_audio(audio)
    encoded = _decode_audio(movie)
    lag, corr = audio_alignment(original, encoded)
    audio_duration_delta = abs(len(encoded) - len(original)) / AUDIO_RATE
    if abs(lag) > 1 or corr < .90:
        raise ValueError(f"{key} audio alignment failed: offset={lag} samples correlation={corr:.5f}")
    if audio_duration_delta > 1 / FPS:
        raise ValueError(f"{key} audio duration differs from source by {audio_duration_delta:.4f}s")
    print(f"{key}: decoded={len(decoded)} frames duration={duration:.3f}s continuity_max_mae={max(differences, default=0.):.3f} audio_offset={lag}/{AUDIO_RATE}s corr={corr:.5f}")
    _write_sheets(decoded, key, destination, "wide")
    _write_sheets(decoded, key, destination, "face")


def export(destination_subdir: str) -> Path:
    destination = resolve_destination(STUDY, destination_subdir, create=True)
    from keelmove import portrait
    for key, count in DELIVERIES.items():
        motion = np.load(STUDY / "delivery" / f"{key}.npz", allow_pickle=False)
        try:
            if len(motion["indices"]) != count:
                raise ValueError(f"{key} timed native motion has {len(motion['indices'])} frames, expected {count}")
        finally:
            motion.close()
        audio = ROOT / "tidalvoice" / f"{key}.wav"
        if not audio.is_file():
            raise FileNotFoundError(audio)
        movie = destination / f"{key}.mp4"
        _encode(key, audio, movie, portrait.render)
        _validate_and_review(key, movie, audio, destination)
    return destination


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", help="fresh relative directory inside keelmove/expression-study")
    arguments = parser.parse_args(argv)
    export(arguments.destination)


if __name__ == "__main__":
    main()
