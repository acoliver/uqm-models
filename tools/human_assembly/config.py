"""Configuration for reusable body/face registration and neck assembly."""
from __future__ import annotations

import json
import math
from pathlib import Path

DEFAULT_TRIM_Z_OFFSET = 0.0


def read_config(path: str | Path | None) -> dict:
    defaults = {
        "body_anchors": {"eye_l": "FaceAnchor.eye_l", "eye_r": "FaceAnchor.eye_r", "neck": "FaceAnchor.neck"},
        "face_anchors": {"eye_l": "EyeAnchor_R", "eye_r": "EyeAnchor_L", "neck": "NeckAttach"},
        "trim_z_offset": DEFAULT_TRIM_Z_OFFSET,
    }
    if not path:
        return defaults
    with open(path, encoding="utf-8") as stream:
        override = json.load(stream)
    for key in ("body_anchors", "face_anchors"):
        defaults[key].update(override.get(key, {}))
    defaults["trim_z_offset"] = float(override.get("trim_z_offset", defaults["trim_z_offset"]))
    if not math.isfinite(defaults["trim_z_offset"]):
        raise ValueError("trim_z_offset must be finite")
    return defaults
