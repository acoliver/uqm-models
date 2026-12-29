#!/usr/bin/env python3
"""Build and verify the reviewed two-view Commander station pilot."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import wave

PROJECT = Path(__file__).resolve().parents[1]
RECIPE = PROJECT / "recipes" / "commander" / "station"
DEFAULT_OUTPUT = PROJECT / "tmp" / "commander-portable"
REVIEWED = {
    "pilot.mp4": "ec7f4cac69cb59353ef3b000c9dfaa636ceb58339a4c3650c8a06505a5f50e88",
    "close.mp4": "7483ab1e286c0a348b4bb5c2a611d9e368f158ed518c84e34a633cd8a8813bc3",
}


class BuildError(RuntimeError):
    pass


def synthesize(text: str, destination: Path) -> tuple[bytes, list[tuple[str, float, float]]]:
    """Use Flite's US RMS voice for PCM and its own Segment timing."""
    if not text.strip():
        raise BuildError("--say requires non-empty text")
    core_path = Path("/usr/lib/x86_64-linux-gnu/libflite.so.1")
    voice_path = Path("/usr/lib/x86_64-linux-gnu/libflite_cmu_us_rms.so.1")
    if not core_path.is_file() or not voice_path.is_file():
        raise BuildError("the local Flite US RMS voice libraries are required for --say")
    core = ctypes.CDLL(str(core_path), mode=ctypes.RTLD_GLOBAL)
    voice_lib = ctypes.CDLL(str(voice_path), mode=ctypes.RTLD_GLOBAL)
    pointer = ctypes.c_void_p
    core.flite_init.argtypes = []
    core.flite_init.restype = None
    voice_lib.register_cmu_us_rms.argtypes = []
    voice_lib.register_cmu_us_rms.restype = pointer
    core.flite_synth_text.argtypes = [ctypes.c_char_p, pointer]
    core.flite_synth_text.restype = pointer
    core.utt_relation.argtypes = [pointer, ctypes.c_char_p]
    core.utt_relation.restype = pointer
    core.relation_head.argtypes = [pointer]
    core.relation_head.restype = pointer
    core.item_feat_string.argtypes = [pointer, ctypes.c_char_p]
    core.item_feat_string.restype = ctypes.c_char_p
    core.item_feat_float.argtypes = [pointer, ctypes.c_char_p]
    core.item_feat_float.restype = ctypes.c_float
    core.item_next.argtypes = [pointer]
    core.item_next.restype = pointer
    core.utt_wave.argtypes = [pointer]
    core.utt_wave.restype = pointer
    core.cst_wave_resample.argtypes = [pointer, ctypes.c_int]
    core.cst_wave_resample.restype = None
    core.cst_wave_save_riff.argtypes = [pointer, ctypes.c_char_p]
    core.cst_wave_save_riff.restype = ctypes.c_int
    core.flite_init()
    voice = voice_lib.register_cmu_us_rms()
    utterance = core.flite_synth_text(text.encode("utf-8"), voice)
    if not utterance:
        raise BuildError("Flite could not synthesize the supplied text")
    relation = core.utt_relation(utterance, b"Segment")
    item = core.relation_head(relation) if relation else None
    phones = []
    while item:
        name = core.item_feat_string(item, b"name")
        end = float(core.item_feat_float(item, b"end"))
        if not name or not end > (phones[-1][2] if phones else 0):
            raise BuildError("Flite returned invalid Segment timing")
        start = phones[-1][2] if phones else 0.0
        label = name.decode("ascii").upper()
        phones.append(("SIL" if label in {"PAU", "SIL"} else label, start, end))
        item = core.item_next(item)
    if not phones:
        raise BuildError("Flite returned no timed Segment phones")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_wave = core.utt_wave(utterance)
    core.cst_wave_resample(output_wave, 11025)
    if core.cst_wave_save_riff(output_wave, os.fsencode(destination)) != 0:
        raise BuildError(f"Flite could not write speech WAV: {destination}")
    with wave.open(str(destination), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise BuildError("Flite produced unexpected WAV format")
        pcm = source.readframes(source.getnframes())
        rate = source.getframerate()
    if rate != 11025:
        raise BuildError(f"Flite produced {rate} Hz audio, expected 11025 Hz")
    return pcm, phones


def validate_output(project: Path, destination: Path) -> Path:
    project, destination = project.resolve(), destination.expanduser().resolve()
    if destination == project or project not in destination.parents:
        raise BuildError(f"output must be inside the project: {destination}")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise BuildError(f"output directory is not fresh: {destination}")
    return destination


def verify(directory: Path, expected=REVIEWED) -> list[str]:
    failures = []
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failures.append(name)
    return failures


def build(voice: Path, destination: Path, ffmpeg: Path | None = None) -> Path:
    voice = voice.expanduser().resolve()
    if not voice.is_file():
        raise BuildError(f"voice recording does not exist: {voice}")
    destination = validate_output(PROJECT, destination)
    executable = str(ffmpeg.expanduser().resolve()) if ffmpeg else shutil.which("ffmpeg")
    if not executable or not Path(executable).is_file():
        raise BuildError("FFmpeg not found; supply --ffmpeg with the local executable")
    painting = PROJECT / "characters/races/commander/hero.png"
    if not painting.is_file():
        raise BuildError(f"Commander painting is missing: {painting}")

    destination.mkdir(parents=True, exist_ok=True)
    (PROJECT / "tmp").mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="commander-portable-", dir=PROJECT / "tmp"))
    old_env = os.environ.copy()
    os.environ.update({"TMPDIR": str(scratch), "HOME": str(scratch), "XDG_CACHE_HOME": str(scratch),
                       "NUMBA_CACHE_DIR": str(scratch / "numba"), "OPENBLAS_NUM_THREADS": "1",
                       "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    sys.path.insert(0, str(PROJECT / "tools"))
    sys.path.insert(0, str(RECIPE))
    try:
        import cv2
        import numpy as np
        from PIL import Image
        import encode
        import performance
        from human_face.station_uniform import dress

        class UniformStage(performance.Stage):
            def __init__(self, close=False):
                super().__init__(close=close)
                if close:
                    return
                before = cv2.cvtColor(self.base, cv2.COLOR_BGR2RGB)
                uniform = np.asarray(Image.open(painting).convert("RGB"))
                self.base = cv2.cvtColor(dress(before, uniform), cv2.COLOR_RGB2BGR)
                self.img = self.base[self.y:self.y + self.img.shape[0], self.x:self.x + self.img.shape[1]].copy()

        encode.FFMPEG = Path(executable)
        encode.build_pilot(voice, destination, UniformStage)
    finally:
        sys.path.remove(str(RECIPE))
        sys.path.remove(str(PROJECT / "tools"))
        os.environ.clear()
        os.environ.update(old_env)
        shutil.rmtree(scratch, ignore_errors=True)
    return destination


def build_say(text: str, destination: Path, ffmpeg: Path | None = None) -> Path:
    destination = validate_output(PROJECT, destination)
    executable = str(ffmpeg.expanduser().resolve()) if ffmpeg else shutil.which("ffmpeg")
    if not executable or not Path(executable).is_file():
        raise BuildError("FFmpeg not found; supply --ffmpeg with the local executable")
    painting = PROJECT / "characters/races/commander/hero.png"
    if not painting.is_file():
        raise BuildError(f"Commander painting is missing: {painting}")
    destination.mkdir(parents=True, exist_ok=True)
    tmp_root = PROJECT / "tmp"
    tmp_root.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="commander-say-", dir=tmp_root))
    old_env = os.environ.copy()
    os.environ.update({"TMPDIR": str(scratch), "HOME": str(scratch), "XDG_CACHE_HOME": str(scratch),
                       "NUMBA_CACHE_DIR": str(scratch / "numba"), "OPENBLAS_NUM_THREADS": "1",
                       "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    sys.path.insert(0, str(PROJECT / "tools"))
    sys.path.insert(0, str(RECIPE))
    try:
        import encode
        import performance
        from PIL import Image
        import cv2
        import numpy as np
        from human_face.station_uniform import dress

        class UniformStage(performance.Stage):
            def __init__(self, close=False):
                super().__init__(close=close)
                if close:
                    return
                before = cv2.cvtColor(self.base, cv2.COLOR_BGR2RGB)
                uniform = np.asarray(Image.open(painting).convert("RGB"))
                self.base = cv2.cvtColor(dress(before, uniform), cv2.COLOR_RGB2BGR)
                self.img = self.base[self.y:self.y + self.img.shape[0], self.x:self.x + self.img.shape[1]].copy()

        encode.FFMPEG = Path(executable)
        pcm, phones = synthesize(text, scratch / "synthesized.wav")
        encode.build_say(pcm, phones, text, destination, UniformStage)
    finally:
        sys.path.remove(str(RECIPE))
        sys.path.remove(str(PROJECT / "tools"))
        os.environ.clear()
        os.environ.update(old_env)
        shutil.rmtree(scratch, ignore_errors=True)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--voice", type=Path, help="original commander-001.ogg recording")
    mode.add_argument("--say", help="synthesize new dialogue with the local Flite voice")
    parser.add_argument("--ffmpeg", type=Path, help="local FFmpeg executable; otherwise use PATH")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fresh output directory inside this checkout")
    parser.add_argument("--verify", action="store_true", help="verify pilot.mp4 and close.mp4 against reviewed SHA-256s")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            failures = verify(args.output.expanduser().resolve())
            if failures:
                raise BuildError("reviewed SHA-256 mismatch or missing output: " + ", ".join(failures))
            print(f"Verified reviewed hashes in {args.output}")
            return 0
        if args.say is not None:
            output = build_say(args.say, args.output, args.ffmpeg)
            print(f"Synthesized and rendered {output / 'wide.mp4'} and {output / 'close.mp4'}")
            return 0
        if args.voice is None:
            raise BuildError("--voice or --say is required for a build")
        output = build(args.voice, args.output, args.ffmpeg)
        failures = verify(output)
        if failures:
            raise BuildError("new output failed reviewed SHA-256 verification: " + ", ".join(failures))
    except BuildError as exc:
        parser.error(str(exc))
    print(f"Built and verified {output / 'pilot.mp4'} and {output / 'close.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
