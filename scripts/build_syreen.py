#!/usr/bin/env python3
"""Render one frame from the tracked Syreen portrait study."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
RECIPE = PROJECT / "recipes" / "syreen" / "portrait"
DEFAULT_KEY = "003"
DEFAULT_FRAME = 14


def render_frame(key: str, frame: int, output: Path, yaw: float = 0.0, wide: bool = False) -> Path:
    """Render one calibrated portrait or wide frame without touching other outputs."""
    if key not in ("003", "040"):
        raise ValueError("key must be '003' or '040'")
    if frame < 0:
        raise ValueError("frame must be non-negative")
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    module_paths = (
        PROJECT / "recipes",
        RECIPE,
        RECIPE / "studio",
        PROJECT / "tools" / "human_face",
        RECIPE / "port",
    )
    for path in module_paths:
        sys.path.insert(0, str(path))
    try:
        from keelmove.portrait import render
        from PIL import Image

        image = Image.fromarray(render(key, frame, yaw=yaw, wide=wide))
    finally:
        for path in module_paths:
            sys.path.remove(str(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        image.save(destination, format="PNG")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", choices=("003", "040"), default=DEFAULT_KEY)
    parser.add_argument("--frame", type=int, default=DEFAULT_FRAME)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--wide", action="store_true", help="render the 1944 x 856 seated composition")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.frame < 0:
        parser.error("--frame must be non-negative")
    if not -89.0 <= args.yaw <= 89.0:
        parser.error("--yaw must be within [-89, 89]")
    destination = render_frame(args.key, args.frame, args.output, args.yaw, args.wide)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
