#!/usr/bin/env python3
"""Assemble the radio performance renders and source dialogue into MP4s."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import cv2
import numpy as np

FPS = 24
RATE = 11025
WIDTH = 1280
HEIGHT = 720
THREADS = 4
FFMPEG = None


def fit_pcm(data, sample_count):
    """Force decoded signed-16 mono PCM to its catalog granule length."""
    wanted = sample_count * 2
    return data[:wanted] + bytes(max(0, wanted - len(data)))


def pcm_sha256(data):
    return hashlib.sha256(data).hexdigest()


def require_fresh_outputs(directory, paths, exists=Path.exists):
    collisions = [str(directory / path) for path in paths if exists(directory / path)]
    if collisions:
        raise FileExistsError("refusing to overwrite output(s): " + ", ".join(collisions))


def validate_patch(x, y, patch, frame_shape):
    if not isinstance(patch, np.ndarray) or patch.dtype != np.uint8 or patch.ndim != 3 or patch.shape[2] != 3:
        raise ValueError("Stage patch must be uint8 BGR")
    h, w = patch.shape[:2]
    frame_h, frame_w = frame_shape
    if not h or not w or h % 2 or w % 2 or x % 2 or y % 2:
        raise ValueError("Stage patch dimensions and position must be positive and even")
    if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
        raise ValueError("Stage patch is outside the background")


def decode_ogg(path, expected_samples):
    """Decode using FFmpeg and return exactly catalog.samples."""
    command = [str(FFMPEG), "-v", "error", "-i", str(path),
               "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1"]
    decoded = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    return fit_pcm(decoded, expected_samples)


def _write_base(path, base):
    if base.shape != (HEIGHT, WIDTH, 3) or base.dtype != np.uint8 or not base.flags.c_contiguous:
        raise ValueError("Stage.base must be contiguous uint8 BGR with shape (720, 1280, 3)")
    if not cv2.imwrite(str(path), base):
        raise RuntimeError(f"could not write static base PNG: {path}")


def encode_patch_video(destination, base, patch_frames, patch_xy, patch_shape, nframes, audio_path):
    """Pipe only the changing patch to FFmpeg; background remains a single PNG."""
    x, y = patch_xy
    ph, pw = patch_shape
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
        scratch = Path(scratch)
        base_path = scratch / "base.png"
        _write_base(base_path, base)
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-n",
               "-filter_complex_threads", "1", "-framerate", str(FPS), "-i", str(base_path),
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{pw}x{ph}",
               "-framerate", str(FPS), "-i", "pipe:0", "-i", str(audio_path),
               "-filter_complex", f"[0:v]format=yuv420p,loop=loop=-1:size=1:start=0,setpts=N/(24*TB)[base];[base][1:v]overlay={x}:{y}:shortest=1,format=yuv420p[v]",
               "-map", "[v]", "-map", "2:a:0", "-frames:v", str(nframes),
               "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
               "-threads", str(THREADS), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
               "-ac", "1", "-ar", "44100", "-movflags", "+faststart", str(destination)]
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            count = 0
            for patch in patch_frames():
                if patch.shape != (ph, pw, 3) or patch.dtype != np.uint8 or not patch.flags.c_contiguous:
                    raise ValueError("patch geometry/dtype/contiguity changed during render")
                process.stdin.write(memoryview(patch))
                count += 1
            if count != nframes:
                raise ValueError(f"Stage yielded {count} frames, expected {nframes}")
            process.stdin.close()
            status = process.wait()
        except BaseException:
            process.stdin.close()
            process.wait()
            raise
        if status:
            raise subprocess.CalledProcessError(status, cmd)


def _catalog():
    records = json.loads((Path(__file__).parent / "assets" / "catalog.json").read_text(encoding="utf-8"))
    if len(records) != 1 or records[0]["id"] != "commander-001":
        raise ValueError("catalog must contain only commander-001")
    for row in records:
        if row["rate"] != RATE:
            raise ValueError(f"unexpected sample rate for {row['id']}: {row['rate']}")
    return records[0]


def build_pilot(voice, destination, Stage):
    row = _catalog()
    pcm = decode_ogg(voice, row["samples"])
    outputs = [Path("pilot.mp4"), Path("close.mp4"), Path("pilot.json"), Path("close.json")]
    require_fresh_outputs(destination, outputs)
    for close, filename in ((False, "pilot.mp4"), (True, "close.mp4")):
        stage = Stage(close=close)
        frames = 182
        end_sample = (frames * RATE + FPS // 2) // FPS
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
            audio = Path(scratch) / "pilot.wav"
            with wave.open(str(audio), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(fit_pcm(pcm, end_sample))
            iterator = iter(stage.frames(row, np.frombuffer(pcm, dtype="<i2"), frames))
            x, y, patch = next(iterator)
            validate_patch(x, y, patch, (HEIGHT, WIDTH))
            def generate():
                yield patch
                for item in iterator:
                    px, py, frame = item
                    validate_patch(px, py, frame, (HEIGHT, WIDTH))
                    if (px, py) != (x, y):
                        raise ValueError("Stage patch location changed within a clip")
                    yield frame
            encode_patch_video(destination / filename, stage.base, lambda: generate(), (x, y), patch.shape[:2], frames, audio)
        manifest = {"id": row["id"], "phrase": row["phrase"], "frames": frames, "fps": FPS,
                    "duration": frames / FPS, "source_pcm_sha256": pcm_sha256(pcm), "audio_samples": len(pcm) // 2}
        (destination / filename.replace(".mp4", ".json")).write_text(json.dumps(manifest, indent=2) + "\n")



def build_say(pcm, phones, text, destination, Stage):
    """Render fresh synthesized audio and its Flite Segment alignment."""
    frames = int(np.ceil(len(pcm) / 2 * FPS / RATE)) + 12
    end_sample = (frames * RATE + FPS // 2) // FPS
    outputs = [Path(name) for name in ("wide.mp4", "close.mp4", "wide.json", "close.json", "phones.json", "speech.wav")]
    require_fresh_outputs(destination, outputs)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
        audio = Path(scratch) / "speech-padded.wav"
        with wave.open(str(audio), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(fit_pcm(pcm, end_sample))
        for close, filename in ((False, "wide.mp4"), (True, "close.mp4")):
            stage = Stage(close=close)
            row = {"id": "generated-dialogue", "phones": phones}
            iterator = iter(stage.frames(row, np.frombuffer(pcm, dtype="<i2"), frames))
            x, y, patch = next(iterator)
            validate_patch(x, y, patch, (HEIGHT, WIDTH))

            def generate():
                yield patch
                for px, py, frame in iterator:
                    validate_patch(px, py, frame, (HEIGHT, WIDTH))
                    if (px, py) != (x, y):
                        raise ValueError("Stage patch location changed within a clip")
                    yield frame

            encode_patch_video(destination / filename, stage.base, generate,
                               (x, y), patch.shape[:2], frames, audio)
            manifest = {"text": text, "voice": "Flite cmu_us_rms", "frames": frames,
                        "fps": FPS, "duration": frames / FPS, "audio_samples": len(pcm) // 2,
                        "sample_rate": RATE, "phone_track": "phones.json"}
            (destination / filename.replace(".mp4", ".json")).write_text(
                json.dumps(manifest, indent=2) + "\n")
    with wave.open(str(destination / "speech.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm)
    (destination / "phones.json").write_text(json.dumps({"text": text, "phones": phones}, indent=2) + "\n")
