from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from keelmove import expression

EXPRESSION_NAMES = (
    "jawDrop",
    "lipPucker_L",
    "lipPucker_R",
    "lipStretcher_L",
    "lipStretcher_R",
    "lipCornerPuller_L",
    "lipCornerPuller_R",
    "eyesClosed_L",
    "eyesClosed_R",
)

BLINK_ENVELOPE = np.asarray(
    [[0.18, 0.12], [0.62, 0.46], [1.0, 1.0], [0.90, 0.96], [0.64, 0.76], [0.32, 0.46]],
    dtype=np.float32,
)


def blink_mask(performance_id: str, frame_count: int) -> np.ndarray:
    schedule = {"003": (10,), "040": (51, 93, 136)}
    if performance_id not in schedule:
        raise ValueError(f"Unsupported native performance {performance_id!r}")
    blink = np.zeros((frame_count, 2), dtype=np.float32)
    for peak in schedule[performance_id]:
        if peak >= frame_count:
            raise ValueError(f"Blink frame {peak} is outside performance {performance_id}")
        start = peak - 2
        if start < 0 or peak + 3 >= frame_count:
            raise ValueError(f"Blink envelope around frame {peak} is outside performance {performance_id}")
        blink[start : peak + 4] = np.maximum(blink[start : peak + 4], BLINK_ENVELOPE)
    return blink


def _smooth_controls(values: np.ndarray, preserve_peaks: bool = False) -> np.ndarray:
    if len(values) < 3:
        return values.copy()
    smoothed = values.copy()
    smoothed[1:-1] = values[1:-1] * 0.6 + (values[:-2] + values[2:]) * 0.2
    if preserve_peaks:
        peaks = (values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
        smoothed[1:-1][peaks] = values[1:-1][peaks]
    return smoothed


def expression_weights(aperture: np.ndarray, controls: np.ndarray, blink: np.ndarray) -> np.ndarray:
    aperture = np.asarray(aperture, dtype=np.float32)
    controls = np.asarray(controls, dtype=np.float32)
    blink = np.asarray(blink)
    if controls.shape != (len(aperture), 4) or blink.shape not in (aperture.shape, (len(aperture), 2)):
        raise ValueError("Performance aperture, four controls and blink mask must align by frame")
    if not np.isfinite(aperture).all() or not np.isfinite(controls).all() or not np.isfinite(blink).all():
        raise ValueError("Performance controls must be finite")
    if np.any((aperture < 0) | (aperture > 1)) or np.any((controls < 0) | (controls > 1)):
        raise ValueError("Performance controls must be in [0, 1]")
    if np.any((blink < 0) | (blink > 1)):
        raise ValueError("Blink weights must be in [0, 1]")

    smooth_aperture = _smooth_controls(aperture, preserve_peaks=True)
    smooth_controls = _smooth_controls(controls)
    result = np.zeros((len(aperture), len(EXPRESSION_NAMES)), dtype=np.float32)
    # Preserve local aperture peaks and exact closed-mouth samples from the audio analysis.
    jaw = np.minimum(smooth_aperture * 0.32, 0.32)
    jaw[aperture == 0] = 0.0
    result[:, 0] = jaw
    result[:, 1:3] = smooth_controls[:, 1, None] * 0.22
    result[:, 3:5] = smooth_controls[:, 2, None] * 0.18
    result[:, 5:7] = smooth_controls[:, 3, None] * 0.14
    result[aperture == 0, 1:7] = 0.0
    if blink.shape == aperture.shape:
        result[:, 7:9] = blink[:, None].astype(np.float32)
    else:
        result[:, 7:9] = blink.astype(np.float32)
    return result


def apply_performance(day: dict, motion: dict, source: dict, blink: np.ndarray) -> dict:
    indices = np.asarray(source["indices"], dtype=np.int64)
    if len(indices) != len(source["aperture"]) or np.any(indices < 0) or np.any(indices >= len(motion["v"])):
        raise ValueError("Source performance indices do not map to the saved seated motion")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Source performance indices must be unique")
    weights = expression_weights(source["aperture"], source["controls"], blink)
    names = np.asarray(EXPRESSION_NAMES)
    result = np.asarray(motion["v"], dtype=np.float32).copy()
    expressed = []

    for row, index in enumerate(indices):
        if index in (0, len(result) - 1) or not np.any(weights[row]):
            expressed.append(result[index].copy())
            continue
        state_day = dict(day)
        state_day["lilt_state"] = np.asarray(motion["state"][index]).copy()
        active = {name: float(value) for name, value in zip(EXPRESSION_NAMES, weights[row]) if value > 0}
        posed, state, joint_names = expression._evaluate_native(state_day, active)
        neutral, neutral_state, neutral_names = expression._evaluate_native(state_day, {})
        if not np.array_equal(state, state_day["lilt_state"]) or not np.array_equal(neutral_state, state_day["lilt_state"]):
            raise ValueError(f"Native evaluation changed saved seated state at frame {index}")
        if not np.array_equal(joint_names, neutral_names):
            raise ValueError("Native expression evaluation changed joint ordering")
        posed_studio = expression._studio_pose(posed, state, joint_names)
        neutral_studio = expression._studio_pose(neutral, neutral_state, neutral_names)
        delta = posed_studio - neutral_studio
        result[index] += delta.astype(result.dtype, copy=False)
        expressed.append(result[index].copy())

    return {
        "v": np.stack(expressed),
        "indices": indices.astype(np.int32),
        "weights": weights,
        "names": names,
        "blink": np.any(np.asarray(blink) > 0, axis=1) if np.asarray(blink).ndim == 2 else np.asarray(blink, dtype=bool),
        "motion_v": result,
    }


def resolve_study_directory(base: Path, destination_subdir: str | None = None) -> Path:
    base = Path(base)
    if destination_subdir is None:
        return base
    relative = Path(destination_subdir)
    if relative.is_absolute() or not relative.parts or any(part in (".", "..") for part in relative.parts):
        raise ValueError("Destination subdirectory must be a safe relative path")
    destination = base / relative
    if not destination.resolve().is_relative_to(base.resolve()):
        raise ValueError("Destination subdirectory must remain inside expression-study")
    return destination


def save_study(performance_id: str, result: dict, directory: Path) -> Path:
    if performance_id not in {"003", "040"}:
        raise ValueError(f"Unsupported native performance {performance_id!r}")
    path = Path(directory) / f"{performance_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        np.savez_compressed(output, **{key: result[key] for key in ("v", "indices", "weights", "names", "blink")})
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination-subdir", help="safe subdirectory within expression-study")
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "daybreakfit/curve/day-rig.npz", allow_pickle=False) as archive:
        day = {key: archive[key].copy() for key in archive.files}
    with np.load(Path(__file__).with_name("motion.npz"), allow_pickle=False) as archive:
        motion = {key: archive[key].copy() for key in archive.files}
    base = Path(__file__).with_name("expression-study")
    destination = resolve_study_directory(base, arguments.destination_subdir)
    for performance_id in ("003", "040"):
        with np.load(root / f"tidalvoice/{performance_id}.npz", allow_pickle=False) as archive:
            source = {key: archive[key].copy() for key in archive.files}
        blink = blink_mask(performance_id, len(source["indices"]))
        result = apply_performance(day, motion, source, blink)
        path = save_study(performance_id, result, destination)
        np.testing.assert_array_equal(result["motion_v"][[0, -1]], motion["v"][[0, -1]])
        print(f"wrote {path}: v={result['v'].shape}, indices={result['indices'].shape}, weights={result['weights'].shape}")


if __name__ == "__main__":
    main()
