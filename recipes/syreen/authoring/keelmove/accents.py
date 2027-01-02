"""Local vowel-timing corrections layered over the original native cues."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from keelmove import performance


# Keys are timeline rows, not the native motion indices stored in `indices`.
_LOCAL_KEYFRAMES = {
    "003": {
        12: (0.160, 0.080, 0.72, 0.16),
        13: (0.300, 0.080, 0.72, 0.16),
        15: (0.300, 0.040, 0.36, 0.08),
        16: (0.0, 0.0, 0.0, 0.0),
        17: (0.0, 0.0, 0.0, 0.0),
        18: (0.280, 0.040, 0.36, 0.08),
        19: (0.240, 0.035, 0.32, 0.07),
        20: (0.200, 0.030, 0.28, 0.06),
        21: (0.160, 0.025, 0.24, 0.05),
        22: (0.120, 0.020, 0.18, 0.04),
        23: (0.080, 0.015, 0.12, 0.03),
        24: (0.040, 0.010, 0.08, 0.02),
        25: (0.020, 0.005, 0.04, 0.01),
        26: (0.0, 0.0, 0.0, 0.0),
        27: (0.0, 0.0, 0.0, 0.0),
        28: (0.0, 0.0, 0.0, 0.0),
        29: (0.0, 0.0, 0.0, 0.0),
        30: (0.0, 0.0, 0.0, 0.0),
        31: (0.0, 0.0, 0.0, 0.0),
        32: (0.0, 0.0, 0.0, 0.0),
        33: (0.0, 0.0, 0.0, 0.0),
        34: (0.0, 0.0, 0.0, 0.0),
        35: (0.0, 0.0, 0.0, 0.0),
        36: (0.0, 0.0, 0.0, 0.0),
    },
    "040": {
        25: (0.120, 0.025, 0.24, 0.05),
        26: (0.450, 0.060, 0.60, 0.12),
        27: (0.100, 0.020, 0.20, 0.04),
        28: (0.0, 0.0, 0.0, 0.0),
        29: (0.0, 0.0, 0.0, 0.0),
        158: (0.240, 0.050, 0.45, 0.10),
        159: (0.240, 0.050, 0.45, 0.10),
        160: (0.100, 0.020, 0.20, 0.04),
        161: (0.0, 0.0, 0.0, 0.0),
        162: (0.0, 0.0, 0.0, 0.0),
        163: (0.220, 0.045, 0.42, 0.09),
        164: (0.180, 0.035, 0.34, 0.07),
    },
}


def adjust_source(performance_id: str, source: dict) -> dict:
    """Copy source cues and merge only the requested timeline-row keyframes."""
    if performance_id not in _LOCAL_KEYFRAMES:
        raise ValueError(f"Unsupported native performance {performance_id!r}")
    result = {name: np.asarray(value).copy() for name, value in source.items()}
    indices = np.asarray(result["indices"], dtype=np.int64)
    aperture = np.asarray(result["aperture"], dtype=np.float32)
    controls = np.asarray(result["controls"], dtype=np.float32)
    if aperture.shape != (len(indices),) or controls.shape != (len(indices), 4):
        raise ValueError("Native cue frames, aperture and controls must align")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Native cue frame indices must be unique")
    keyframes = _LOCAL_KEYFRAMES[performance_id]
    if any(row < 0 or row >= len(indices) for row in keyframes):
        raise ValueError("Accent timeline row is outside the native cue schedule")
    for row, keyframe in keyframes.items():
        aperture[row] = np.float32(keyframe[0])
        controls[row] = np.asarray(keyframe, dtype=np.float32)
    if performance_id == "003":
        aperture[14] = np.asarray(source["aperture"], dtype=np.float32)[19]
        controls[14] = np.asarray(source["controls"], dtype=np.float32)[19]
    result["aperture"] = aperture
    result["controls"] = controls
    return result


def apply_accented_performance(
    performance_id: str, day: dict, motion: dict, source: dict, blink: np.ndarray
) -> dict:
    """Apply localized vowel timing while retaining the original blink schedule."""
    adjusted = adjust_source(performance_id, source)
    original_blink = np.asarray(blink)
    if original_blink.shape not in ((len(source["indices"]),), (len(source["indices"]), 2)):
        raise ValueError("Original blink mask must align with native source cue rows")
    baseline = performance.apply_performance(day, motion, source, original_blink)
    accented = performance.apply_performance(day, motion, adjusted, original_blink)
    windows = {"003": ((12, 36),), "040": ((25, 29), (158, 164))}[performance_id]

    def changed(row: int) -> bool:
        return any(start <= row <= end for start, end in windows)

    indices = np.asarray(baseline["indices"], dtype=np.int32)
    if not np.array_equal(indices, accented["indices"]):
        raise ValueError("Accented and baseline performances must share native cue indices")
    weights = np.stack([
        accented["weights"][row] if changed(row) else baseline["weights"][row]
        for row in range(len(indices))
    ])
    vertices = np.stack([
        accented["v"][row] if changed(row) else baseline["v"][row]
        for row in range(len(indices))
    ])
    motion_v = baseline["motion_v"].copy()
    for row, frame in enumerate(indices):
        if changed(row):
            motion_v[int(frame)] = accented["motion_v"][int(frame)]
    return {
        "v": vertices,
        "indices": indices,
        "weights": weights,
        "names": baseline["names"].copy(),
        "blink": baseline["blink"].copy(),
        "motion_v": motion_v,
    }


def generate_deliveries(destination: Path) -> list[Path]:
    """Regenerate the two accented native performances without replacing files."""
    destination = Path(destination)
    existing = [destination / f"{key}.npz" for key in ("003", "040") if (destination / f"{key}.npz").exists()]
    if existing:
        raise FileExistsError(existing[0])
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "daybreakfit/curve/day-rig.npz", allow_pickle=False) as archive:
        day = {name: archive[name].copy() for name in archive.files}
    with np.load(Path(__file__).with_name("motion.npz"), allow_pickle=False) as archive:
        motion = {name: archive[name].copy() for name in archive.files}

    paths = []
    for performance_id in ("003", "040"):
        with np.load(root / f"tidalvoice/{performance_id}.npz", allow_pickle=False) as archive:
            source = {name: archive[name].copy() for name in archive.files}
        blink = performance.blink_mask(performance_id, len(source["indices"]))
        result = apply_accented_performance(performance_id, day, motion, source, blink)
        np.testing.assert_array_equal(result["motion_v"][[0, -1]], motion["v"][[0, -1]])
        paths.append(performance.save_study(performance_id, result, Path(destination)))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        help="output directory (defaults to expression-study/delivery; files are never overwritten)",
    )
    arguments = parser.parse_args(argv)
    destination = arguments.destination
    if destination is None:
        destination = Path(__file__).with_name("expression-study") / "delivery"
    for path in generate_deliveries(destination):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
