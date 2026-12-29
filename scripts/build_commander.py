#!/usr/bin/env python3
"""Build and verify the reviewed two-view Commander station pilot."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
RECIPE = PROJECT / "recipes" / "commander" / "station"
DEFAULT_OUTPUT = PROJECT / "tmp" / "commander-portable"
REVIEWED = {
    "pilot.mp4": "ec7f4cac69cb59353ef3b000c9dfaa636ceb58339a4c3650c8a06505a5f50e88",
    "close.mp4": "7483ab1e286c0a348b4bb5c2a611d9e368f158ed518c84e34a633cd8a8813bc3",
}


class BuildError(RuntimeError):
    pass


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", type=Path, help="original commander-001.ogg recording")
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
        if args.voice is None:
            raise BuildError("--voice is required for a build")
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
