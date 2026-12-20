"""Build a fresh human body and bounded face fit from one complete reference image.

Full builds transfer the fitted face onto the continuous MPFB body surface
with ``human_transfer`` (no head cut or neck bridge). ``--parts-only`` stops
after the independent body and face builds.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


@dataclass(frozen=True)
class Dependencies:
    blender: Path
    python: Path
    model_dir: Path
    face_detector: Path
    pose_detector: Path
    body_calibration: Path


@dataclass(frozen=True)
class Job:
    input_image: Path
    output_dir: Path
    resources: Path
    dependencies: Dependencies
    profile: dict
    parts_only: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="full character reference image")
    parser.add_argument("--output-dir", type=Path, required=True, help="new or empty directory for generated assets")
    parser.add_argument("--resources", type=Path, help="absolute local dependency root; defaults to UQM_HUMAN_RESOURCES")
    parser.add_argument("--recipe", type=Path, help="optional people profile JSON; inferred from the image path when omitted")
    parser.add_argument("--parts-only", action="store_true", help="build independent body and face assets without continuous transfer")
    return parser


def _profile_path(image: Path, explicit: Path | None) -> Path | None:
    if explicit:
        return explicit.expanduser().resolve()
    race = image.parent.name
    candidate = ROOT / "recipes" / "people" / f"{race}.json"
    return candidate if candidate.is_file() else None


def load_job(input_image: Path, output_dir: Path, resources: Path | None,
             recipe_path: Path | None = None, parts_only: bool = False) -> Job:
    input_image = input_image.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    resource_value = resources or (Path(os.environ["UQM_HUMAN_RESOURCES"]) if os.environ.get("UQM_HUMAN_RESOURCES") else None)
    if resource_value is None or not resource_value.is_absolute():
        raise ValueError("--resources or UQM_HUMAN_RESOURCES must name an absolute dependency directory")
    resources = resource_value.expanduser().resolve()
    if not input_image.is_file():
        raise ValueError(f"input image does not exist: {input_image}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory must be empty to prevent stale-subject reuse: {output_dir}")
    profile_path = _profile_path(input_image, recipe_path)
    profile = json.loads(profile_path.read_text(encoding="utf8")) if profile_path else {}
    if not isinstance(profile, dict):
        raise ValueError("profile must be a JSON object")
    calibration_path = ROOT / "recipes" / "people" / "human-body-calibration.json"
    dependencies = Dependencies(
        blender=resources / "blender" / "blender",
        python=resources / "venv" / "bin" / "python",
        model_dir=resources / "models" / "ICT-FaceKit" / "FaceXModel",
        face_detector=resources / "models" / "mediapipe" / "face_landmarker.task",
        pose_detector=resources / "models" / "mediapipe" / "pose_landmarker_heavy.task",
        body_calibration=calibration_path.resolve(),
    )
    return Job(input_image, output_dir, resources, dependencies, profile, parts_only)


def validate_job(job: Job) -> None:
    missing = [name for name, path in vars(job.dependencies).items() if not path.exists()]
    if missing:
        raise ValueError("missing dependency paths: " + ", ".join(missing))
    for label, path in (("Blender", job.dependencies.blender), ("Python", job.dependencies.python)):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"{label} path is not executable: {path}")
    for label, path in (("ICT model", job.dependencies.model_dir),):
        if not path.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
    for label, path in (("face detector", job.dependencies.face_detector),
                        ("pose detector", job.dependencies.pose_detector),
                        ("body calibration", job.dependencies.body_calibration)):
        if not path.is_file():
            raise ValueError(f"{label} path is not a file: {path}")


def face_crop_from_fraction(image: Path, fraction: tuple[float, float, float, float], size: tuple[int, int]) -> dict:
    values = tuple(float(value) for value in fraction)
    if len(values) != 4 or any(value < 0 or value > 1 for value in values) or values[0] >= values[2] or values[1] >= values[3]:
        raise ValueError("face crop fraction must be ordered normalized xyxy bounds inside [0, 1]")
    width, height = size
    return {"source_image": str(image.resolve()),
            "crop_xyxy_px": [round(values[0] * width), round(values[1] * height),
                             round(values[2] * width), round(values[3] * height)],
            "image_size_px": [width, height], "method": "configured fractional crop"}


def detect_face_crop(image: Path, detector_path: Path, configured_fraction=None) -> dict:
    with Image.open(image) as source:
        width, height = source.size
    if configured_fraction:
        crop = face_crop_from_fraction(image, configured_fraction, (width, height))
    else:
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(detector_path)),
                                               num_faces=1)
        detector = vision.FaceLandmarker.create_from_options(options)
        try:
            result = detector.detect(mp.Image.create_from_file(str(image)))
        finally:
            detector.close()
        if not result.face_landmarks:
            raise ValueError(f"no face detected in full image {image}")
        points = result.face_landmarks[0]
        left, right = min(point.x for point in points), max(point.x for point in points)
        top, bottom = min(point.y for point in points), max(point.y for point in points)
        pad_x, pad_y = (right - left) * 0.24, (bottom - top) * 0.30
        bounds = (max(0.0, left - pad_x), max(0.0, top - pad_y),
                  min(1.0, right + pad_x), min(1.0, bottom + pad_y))
        crop = face_crop_from_fraction(image, bounds, (width, height))
        crop["method"] = "MediaPipe face detection with proportional padding"
    return crop


def detect_body_landmarks(image: Path, detector_path: Path) -> dict:
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(detector_path)),
                                           num_poses=1, output_segmentation_masks=False)
    detector = vision.PoseLandmarker.create_from_options(options)
    try:
        result = detector.detect(mp.Image.create_from_file(str(image)))
    finally:
        detector.close()
    if not result.pose_landmarks:
        raise ValueError(f"no body pose detected in {image}")
    with Image.open(image) as source:
        width, height = source.size
    names = {"left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
             "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24,
             "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28}
    landmarks = {}
    for name, index in names.items():
        point = result.pose_landmarks[0][index]
        landmarks[name] = [float(point.x * width), float(point.y * height),
                           float(min(point.visibility, point.presence))]
    visible_points = [(x, y) for x, y, confidence in landmarks.values() if confidence >= 0.25]
    if len(visible_points) < 4:
        raise ValueError("pose detector returned too few visible body landmarks")
    return {"image_size": [width, height], "landmarks": landmarks,
            "detected_bounds_px": [min(p[0] for p in visible_points), min(p[1] for p in visible_points),
                                   max(p[0] for p in visible_points), max(p[1] for p in visible_points)]}


def body_observation(image_size: tuple[int, int], landmarks: dict, calibration: dict,
                     identity: str = "input-identity") -> dict:
    width, height = image_size
    height_m = float(calibration["body_height_cm"]) / 100.0
    visible_fraction = float(calibration.get("visible_height_fraction", 1.0))
    if height_m <= 0 or not 0 < visible_fraction <= 1:
        raise ValueError("body calibration requires positive stature and visible_height_fraction in (0, 1]")
    visible = [(float(x), float(y)) for x, y, confidence in landmarks.values() if float(confidence) >= 0.25]
    if len(visible) < 4:
        raise ValueError("body pose has fewer than four confident landmarks")
    top, bottom = min(point[1] for point in visible), max(point[1] for point in visible)
    px_per_m = max((bottom - top) / (height_m * visible_fraction), 1e-6)
    pairs = {"shoulder_elbow": (("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow")),
             "elbow_wrist": (("left_elbow", "left_wrist"), ("right_elbow", "right_wrist")),
             "hip_knee": (("left_hip", "left_knee"), ("right_hip", "right_knee")),
             "knee_ankle": (("left_knee", "left_ankle"), ("right_knee", "right_ankle"))}
    measurements, span_values, fit_landmarks = {}, {}, {}
    priors = calibration["template_priors_m"]
    for name, sides in pairs.items():
        observed = []
        for first, second in sides:
            if first not in landmarks or second not in landmarks:
                continue
            x1, y1, c1 = landmarks[first]
            x2, y2, c2 = landmarks[second]
            confidence = min(float(c1), float(c2))
            if confidence < 0.25:
                continue
            pixels = ((float(x2) - float(x1)) ** 2 + (float(y2) - float(y1)) ** 2) ** 0.5
            observed.append((pixels, confidence))
        if observed:
            pixels, confidence = max(observed, key=lambda row: row[1])
            projected = pixels / px_per_m
            prior = float(priors[name])
            maximum = prior * (1 + float(calibration.get("relative_anatomy_bounds", 0.15)))
            if projected > maximum:
                measurements[name] = {
                    "status": "inferred from calibration prior", "source": "template calibration",
                    "prior_m": prior, "reason": "projected span exceeds calibrated bound",
                    "detected_projected_span_m": projected, "confidence": confidence,
                }
            else:
                measurements[name] = {"status": "measured projected span", "source": "image landmarks",
                                      "pixel_span": pixels, "projected_lower_bound_m": projected,
                                      "confidence": confidence, "rest_length_is_depth_ambiguous": True}
                fit_landmarks[name] = [pixels, confidence]
                span_values[name] = projected
        else:
            measurements[name] = {"status": "inferred from calibration prior", "source": "template calibration",
                                  "prior_m": float(priors[name]), "reason": "landmarks occluded or below confidence threshold"}
    view = {"pose_id": "input-image-pose", "identity": identity, "scale_px_per_m": px_per_m,
            "landmarks": fit_landmarks}
    return {"views": [view], "measurements": measurements, "pixels_per_metre_estimate": px_per_m,
            "height_scale_assumption": {"body_height_cm": height_m * 100,
                                        "visible_height_fraction": visible_fraction,
                                        "detected_vertical_span_px": bottom - top,
                                        "calibration_source": "body calibration stature and visible fraction"},
            "template_priors_m": priors}


TRANSFER_CHECKS = 17
TRANSFER_KEYS = 53


def transfer_command(job: Job, body_blend: Path, face_blend: Path, transfer_dir: Path) -> list[str]:
    command = [str(job.dependencies.python), "-m", "human_transfer.cli",
               "--body", str(body_blend), "--face", str(face_blend),
               "--output-dir", str(transfer_dir),
               "--reference", str(job.input_image),
               "--detector", str(job.dependencies.face_detector),
               "--blender", str(job.dependencies.blender),
               "--blender-user-resources", str(job.resources / "blender_user")]
    transfer_profile = job.profile.get("transfer", {})
    if isinstance(transfer_profile, dict):
        if transfer_profile.get("config"):
            command.extend(("--config", str((ROOT / transfer_profile["config"]).resolve())))
        if transfer_profile.get("reference_crops"):
            command.extend(("--reference-crops", str(transfer_profile["reference_crops"])))
    return command


def _resolve_transfer_profile_value(job: Job, key: str):
    transfer_profile = job.profile.get("transfer", {})
    if not isinstance(transfer_profile, dict) or transfer_profile.get(key) is None:
        return None
    if key == "config":
        return str((ROOT / transfer_profile[key]).resolve())
    return transfer_profile[key]


def verify_transfer_audit(transfer_dir: Path) -> dict:
    audit_path = transfer_dir / "audit.json"
    if not audit_path.is_file():
        raise RuntimeError("transfer audit missing: " + str(audit_path))
    try:
        audit = json.loads(audit_path.read_text(encoding="utf8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"transfer audit is not valid JSON: {audit_path}: {error}") from error
    checks = audit.get("checks")
    if not isinstance(checks, list) or len(checks) != TRANSFER_CHECKS:
        raise RuntimeError(
            f"transfer audit must contain exactly {TRANSFER_CHECKS} checks, got "
            f"{len(checks) if isinstance(checks, list) else type(checks).__name__}")
    if audit.get("passed") is not True or not all(check.get("passed") is True for check in checks):
        raise RuntimeError("transfer audit did not pass all reopened checks")
    key_checks = [check for check in checks if "keys" in check]
    keys = key_checks[0].get("keys") if key_checks else None
    if keys != TRANSFER_KEYS:
        raise RuntimeError(f"transfer audit must report exactly {TRANSFER_KEYS} expression keys, got {keys}")
    return {"audit": str(audit_path), "passed": True, "checks": len(checks), "keys": keys,
            "report": str(transfer_dir / "transfer-report.json"),
            "comparison": str(transfer_dir / "comparison.png")}


def _run(command: list[str], env: dict[str, str]) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def run_job(job: Job) -> None:
    validate_job(job)
    calibration = json.loads(job.dependencies.body_calibration.read_text(encoding="utf8"))
    job.output_dir.mkdir(parents=True, exist_ok=True)
    body_dir, face_dir, transfer_dir = (job.output_dir / name for name in ("body", "face", "transfer"))
    for directory in (body_dir, face_dir):
        directory.mkdir()
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(TOOLS) + os.pathsep + env.get("PYTHONPATH", ""),
                "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                "BLENDER_USER_RESOURCES": str(job.resources / "blender_user")})
    face_crop = detect_face_crop(job.input_image, job.dependencies.face_detector,
                                 job.profile.get("face", {}).get("crop_fraction"))
    crop_path = job.output_dir / "face-input.png"
    bounds = face_crop["crop_xyxy_px"]
    with Image.open(job.input_image) as source:
        source.crop(tuple(bounds)).save(crop_path)
    pose = detect_body_landmarks(job.input_image, job.dependencies.pose_detector)
    body_data = body_observation(tuple(pose["image_size"]), pose["landmarks"], calibration,
                                 identity=job.profile.get("training_identity", "input-identity"))
    body_config = {"body": job.profile.get("body", {"height_cm": calibration["body_height_cm"], "sex": "neutral"}),
                   "template_priors_m": job.profile.get("template_priors_m", calibration["template_priors_m"]),
                   "relative_anatomy_bounds": job.profile.get("relative_anatomy_bounds",
                                                              calibration.get("relative_anatomy_bounds", 0.15)),
                   "training_identity": job.profile.get("training_identity", "input-identity"),
                   "views": body_data["views"], "references": [str(job.input_image)],
                   "uncertainty": {"image_pose": "2D pose landmarks; depth and foreshortening remain unresolved",
                                   "proportion_fit": "projected segment spans are lower bounds; unobserved segments retain calibrated priors"}}
    if "reference_arms" in job.profile:
        body_config["reference_arms"] = job.profile["reference_arms"]
    if "render_views" in job.profile:
        body_config["render_views"] = job.profile["render_views"]
    if "reference_controls" in job.profile:
        body_config["reference_controls"] = job.profile["reference_controls"]
    if "poses" in job.profile:
        body_config["poses"] = job.profile["poses"]
    body_config_path = job.output_dir / "body-config.json"
    body_config_path.write_text(json.dumps(body_config, indent=2) + "\n", encoding="utf8")
    face_manifest = {"front": {"name": job.input_image.stem, "image": str(crop_path),
                                "yaw": float(job.profile.get("face", {}).get("yaw_radians", 0.0)),
                                "inferred": False, "source": str(job.input_image),
                                "crop_xyxy_px": bounds, "provenance": face_crop["method"]}}
    face_manifest_path = job.output_dir / "face-manifest.json"
    face_manifest_path.write_text(json.dumps(face_manifest, indent=2) + "\n", encoding="utf8")

    _run([str(job.dependencies.blender), "-b", "--threads", "2", "--python-exit-code", "1",
          "-P", str(TOOLS / "human_body" / "build.py"), "--", str(body_config_path), str(body_dir)], env)
    face_command = [str(job.dependencies.python), "-m", "human_face.build", "--manifest", str(face_manifest_path),
                    "--model-dir", str(job.dependencies.model_dir), "--detector", str(job.dependencies.face_detector),
                    "--output-dir", str(face_dir), "--blender", str(job.dependencies.blender),
                    "--python", str(job.dependencies.python)]
    if "identity_prior" in job.profile.get("face", {}):
        face_command.extend(("--identity-prior", str(job.profile["face"]["identity_prior"])))
    _run(face_command, env)
    transfer_evidence = None
    if not job.parts_only:
        transfer_dir.mkdir()
        _run(transfer_command(job, body_dir / "Body.blend", face_dir / "Face.blend", transfer_dir), env)
        transfer_evidence = verify_transfer_audit(transfer_dir)
        transfer_evidence.update({"reference": str(job.input_image),
                                  "config": _resolve_transfer_profile_value(job, "config"),
                                  "reference_crops": _resolve_transfer_profile_value(job, "reference_crops"),
                                  "body": str(body_dir / "Body.blend"),
                                  "face": str(face_dir / "Face.blend"),
                                  "output": str(transfer_dir / "Human.blend")})
    evidence = {"format": "human-build-evidence-v1", "mode": "parts-only" if job.parts_only else "transferred",
                "source_image": str(job.input_image), "resources": str(job.resources),
                "calibration_source": str(job.dependencies.body_calibration),
                "body": {"fit_report": str(body_dir / "fit.json"), "measured_vs_inferred": body_data["measurements"],
                         "height_scale_assumption": body_data["height_scale_assumption"],
                         "pose_landmarks": pose["landmarks"],
                         "profile_body": job.profile.get("body"),
                         "reference_arms": job.profile.get("reference_arms"),
                         "render_views": job.profile.get("render_views"),
                         "poses": job.profile.get("poses")},
                "face": {"source_image": str(job.input_image), "crop_image": str(crop_path),
                         "crop_xyxy_px": bounds, "crop_method": face_crop["method"],
                         "fit_report": str(face_dir / "fit.json"),
                         "identity_prior": job.profile.get("face", {}).get("identity_prior"),
                         "identity_coefficient_bound_sd": job.profile.get("face", {}).get(
                             "identity_coefficient_bound_sd")},
                "transfer": transfer_evidence,
                "outputs": {"body": str(body_dir / "Body.blend"),
                            "face": str(face_dir / "Face.blend"),
                            "transfer": None if job.parts_only else str(transfer_dir / "Human.blend")},
                "limitations": ["single-image depth and self-occlusion remain ambiguous",
                                "body detector does not establish unobserved limb geometry",
                                "transfer audit establishes surface and key integrity; visual likeness still needs review"]}
    (job.output_dir / "build-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    expected = [body_dir / "Body.blend", face_dir / "Face.blend"]
    if not job.parts_only:
        expected.extend((transfer_dir / "Human.blend", transfer_dir / "audit.json",
                         transfer_dir / "transfer-report.json", transfer_dir / "comparison.png"))
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError("pipeline did not produce required artifacts: " + ", ".join(missing))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        job = load_job(args.image, args.output_dir, args.resources, args.recipe, args.parts_only)
        run_job(job)
    except (OSError, ValueError, subprocess.CalledProcessError, RuntimeError, KeyError) as error:
        print(f"build_character: {error}", file=sys.stderr)
        return 1
    print(f"Built body and face parts under {job.output_dir}; mode={'parts-only' if job.parts_only else 'transferred'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
