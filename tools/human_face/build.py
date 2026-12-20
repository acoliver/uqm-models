"""Rebuild a populated, appendable face asset from a front/optional profile reference manifest."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, env):
    subprocess.run(command, check=True, env=env)


def read_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    front = data.get("front")
    if not isinstance(front, dict) or not front.get("image"):
        raise ValueError("manifest must provide front.image for a real front reference")
    refs = {"front": (path.parent / front["image"]).resolve()}
    side = data.get("side")
    if side is not None:
        if not isinstance(side, dict) or not side.get("image"):
            raise ValueError("side reference, when present, must provide image")
        refs["side"] = (path.parent / side["image"]).resolve()
    return data, refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON with front {image} and optional side {image} references")
    parser.add_argument("--model-dir", required=True, help="ICT FaceXModel directory containing the explicit model assets")
    parser.add_argument("--detector", required=True, help="MediaPipe face_landmarker.task")
    parser.add_argument("--output-dir", required=True, help="new or empty output directory")
    parser.add_argument("--blender", required=True, help="Blender executable")
    parser.add_argument("--python", default=sys.executable, help="Python with the local MediaPipe/scipy dependencies")
    parser.add_argument("--identity-prior", type=float, default=1.0)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    model_dir = Path(args.model_dir).resolve()
    detector = Path(args.detector).resolve()
    blender = Path(args.blender).resolve()
    output = Path(args.output_dir).resolve()
    try:
        manifest, references = read_manifest(manifest_path)
    except (ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    front = manifest["front"]
    side = manifest.get("side")
    for label, path in {"model_dir": model_dir, "detector": detector, "blender": blender,
                        **references}.items():
        if not path.exists():
            parser.error(f"{label} does not exist: {path}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"output directory must be empty: {output}")

    template = output / "template"
    fitted = output / "fitted"
    renders = output / "renders"
    template.mkdir()
    fitted.mkdir()
    renders.mkdir()
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    resources = Path(env.get("BLENDER_USER_RESOURCES", Path(args.blender).resolve().parents[1] / "blender_user"))
    env["BLENDER_USER_RESOURCES"] = str(resources)
    fit_path = output / "fit.json"
    fit_command = [args.python, str(HERE / "fit_commander.py"), "--template", str(template),
                   "--front", str(references["front"]), "--front-yaw", str(front.get("yaw", 0.0)),
                   "--front-name", str(front.get("name", "front")), "--model-dir", str(model_dir),
                   "--detector", str(detector), "--identity-prior", str(args.identity_prior),
                   "--output", str(fit_path)]
    if "side" in references:
        fit_command.extend(["--profile", str(references["side"]),
                            "--profile-yaw", str(side.get("yaw", 1.5707963267948966)),
                            "--profile-name", str(side.get("name", "side"))])

    run([args.blender, "-b", "-P", str(TOOLS / "ict_face.py"), "--", "render", "none", str(template)], env)
    run(fit_command, env)
    run([args.blender, "-b", "-P", str(TOOLS / "ict_face.py"), "--", "render", str(fit_path), str(fitted)], env)
    run([args.python, str(TOOLS / "ict_face.py"), "warp", str(fitted), str(references["front"])], env)
    raw_blend = output / "raw.blend"
    run([args.blender, "-b", "-P", str(TOOLS / "ict_face.py"), "--", "show", str(fit_path),
         str(fitted), str(references["front"]), str(output / "preview"), "--blend", str(raw_blend)], env)
    final_blend = output / "Face.blend"
    run([args.blender, "-b", str(raw_blend), "--python", str(HERE / "prepare_scene.py"), "--",
         str(final_blend), str(renders)], env)
    validation = output / "reopen_validation.json"
    run([args.blender, "-b", str(final_blend), "--python", str(HERE / "validate_blend.py"), "--",
         str(final_blend), str(validation)], env)

    from PIL import Image, ImageDraw
    import numpy as np
    panels = [("Neutral clay", "clay_front.png"), ("Textured neutral", "motion_neutral.png"),
              ("Blink", "motion_blink_L.png"), ("Open jaw", "motion_jaw_open.png"),
              ("Profile clay", "clay_profile.png"), ("Textured profile", "profile.png")]
    tile_w, tile_h, label_h = 360, 390, 30
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 2), (30, 30, 34))
    draw = ImageDraw.Draw(sheet)
    for panel_index, (label, filename) in enumerate(panels):
        with Image.open(renders / filename) as source:
            source = source.convert("RGB")
            source.thumbnail((tile_w, tile_h - label_h))
            x = (panel_index % 3) * tile_w + (tile_w - source.width) // 2
            y = (panel_index // 3) * tile_h + label_h
            sheet.paste(source, (x, y))
        draw.text(((panel_index % 3) * tile_w + 12, (panel_index // 3) * tile_h + 8), label, fill="white")
    sheet_path = output / "visual_sheet.png"
    sheet.save(sheet_path)
    reference_details = {}
    for label, path in references.items():
        with Image.open(path) as image:
            reference_details[label] = {
                "image": str(path), "image_size_px": list(image.size),
                "name": manifest.get(label, {}).get("name", label),
                "yaw_radians": manifest.get(label, {}).get("yaw", 0.0 if label == "front" else 1.5707963267948966),
                "inferred": bool(manifest.get(label, {}).get("inferred", label == "side")),
                "provenance": manifest.get(label, {}).get("provenance"),
                "source": manifest.get(label, {}).get("source"),
                "crop_xyxy_px": manifest.get(label, {}).get("crop_xyxy_px"),
            }
    blender_version = subprocess.check_output([str(blender), "--version"], text=True).splitlines()[0]
    record = {
        "format": "human-face-build-v1", "status": "built; inspect renders and fit diagnostics before acceptance",
        "tool_versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                          "mediapipe": importlib.metadata.version("mediapipe"), "blender": blender_version},
        "references": reference_details,
        "command_inputs": {"manifest": str(manifest_path), "model_dir": str(model_dir),
                           "detector": str(detector), "output_dir": str(output)},
        "sha256": {"manifest": sha256(manifest_path), "detector": sha256(detector),
                   "fit_coefficients": sha256(fit_path), "artifact_blend": sha256(final_blend),
                   "model_assets": {path.name: sha256(path) for path in sorted(model_dir.iterdir()) if path.is_file()},
                   **{f"reference_{key}": sha256(path) for key, path in references.items()}},
        "calibration": {"coordinate_system": "ICT centimetres Y-up converted to Blender metres Z-up; forward -Y",
                        "projection": "orthographic; yaw in radians; fitted per view",
                        "identity_prior": args.identity_prior,
                        "front_is_real_portrait": True,
                        "side_is_inferred": bool(side),
                        "profile_occlusion": "not estimated; inferred profile is retained as a contour-only holdout and excluded from identity fitting until view-specific visibility/correspondence is validated"},
        "visual_sheet": str(sheet_path),
        "fit": json.loads(fit_path.read_text()),
        "scene_validation": json.loads((output / "scene_validation.json").read_text()),
        "reopen_validation": json.loads(validation.read_text()),
        "limitations": ["The front portrait contains a slight smile; mouth landmarks are excluded from identity fit, but texture still contains the observed expression.",
                        "A single front view does not constrain hidden profile geometry.",
                        "The inferred profile is not numerically fitted or scored because no profile-specific correspondence has been validated.",
                        "No identity or visual-quality approval is implied by the numeric fit or Blender reopen checks."],
    }
    (output / "build_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"blend": str(final_blend), "record": str(output / "build_record.json"),
                      "fit_rmse_px": record["fit"]["diagnostics"]["per_view_rmse_px"]}, indent=2))


if __name__ == "__main__":
    main()
