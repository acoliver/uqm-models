"""Run an offline native MHR pose-corrective comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any


def validate_resources(repo: Path, assets: Path, recipe_path: Path) -> dict[str, Path]:
    """Validate caller-supplied resources against the recipe before loading code."""
    repo = Path(repo).expanduser().resolve()
    assets = Path(assets).expanduser().resolve()
    recipe_path = Path(recipe_path).expanduser().resolve()
    if not (repo / "mhr" / "__init__.py").is_file():
        raise ValueError(f"MHR repository does not contain mhr/__init__.py: {repo}")
    if not recipe_path.is_file():
        raise ValueError(f"recipe does not exist: {recipe_path}")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if not assets.is_dir():
        raise ValueError(f"asset directory does not exist: {assets}")
    pinned = recipe.get("assets")
    if not isinstance(pinned, dict) or not pinned:
        raise ValueError("recipe must pin assets by filename and SHA-256")
    for name, details in pinned.items():
        if Path(name).name != name:
            raise ValueError(f"asset pin must be a filename, not a path: {name}")
        expected = details.get("sha256") if isinstance(details, dict) else None
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"recipe has invalid SHA-256 pin for {name}")
        path = assets / name
        if not path.is_file():
            raise ValueError(f"pinned asset is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}: expected {expected}, got {digest.hexdigest()}")
    return {"repo": repo, "assets": assets}


def summarize_results(*, faces, identity, outputs, joint_names) -> dict[str, Any]:
    """Summarize measured output arrays; identity, pose, and correctives stay distinct."""
    neutral_on = outputs["neutral_on"][0]
    bent_on = outputs["bent_on"][0]
    bent_off = outputs["bent_off"][0]
    corrective_delta = abs(bent_on - bent_off)
    pose_delta = abs(bent_on - neutral_on)
    return {
        "topology": {
            "vertices": int(neutral_on.shape[1]),
            "faces": int(faces.shape[0]),
            "joints": len(joint_names),
        },
        "identity": {
            "parameter_count": int(identity.shape[1]),
            "nonzero_parameter_count": int((identity != 0).sum()),
            "values": "all zero (native MHR base identity)",
        },
        "timings_seconds": {name: float(output[2]) for name, output in outputs.items()},
        "measurements": {
            "bent_corrective_max_abs_cm": float(corrective_delta.max()),
            "bent_corrective_mean_abs_cm": float(corrective_delta.mean()),
            "bent_pose_max_abs_cm": float(pose_delta.max()),
            "corrective_comparison": "same bent pose and identity; apply_correctives differs",
        },
        "units": "centimetres",
    }


def load_model(repo: Path, assets: Path, lod: int):
    """Load upstream's native pure-PyTorch model from explicit local resources."""
    import torch

    sys.path.insert(0, str(repo))
    from mhr import MHR

    torch.set_num_threads(2)
    return MHR.from_files(
        folder=str(assets), device=torch.device("cpu"), lod=lod,
        wants_pose_correctives=True,
    )


def run_comparison(repo: Path, assets: Path, output: Path, recipe_path: Path) -> dict[str, Any]:
    paths = validate_resources(repo, assets, recipe_path)
    recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
    lod = int(recipe["lod"])
    model = load_model(paths["repo"], paths["assets"], lod)
    import numpy as np
    import torch

    names = list(model.character_torch.parameter_transform.parameter_names)
    elbow_name = recipe["test_pose"]["parameter"]
    elbow_index = names.index(elbow_name)
    pose_count = int(recipe["test_pose"]["parameter_count"])
    if elbow_index >= pose_count:
        raise ValueError(f"test pose parameter {elbow_name} is outside the native pose vector")
    identity = torch.zeros((1, model.get_num_identity_blendshapes()), dtype=torch.float32)
    face = torch.zeros((1, model.get_num_face_expression_blendshapes()), dtype=torch.float32)
    neutral = torch.zeros((1, pose_count), dtype=torch.float32)
    bent = neutral.clone()
    bent[0, elbow_index] = float(recipe["test_pose"]["value_radians"])

    outputs = {}
    results_dir = Path(output).expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    for pose_name, pose in (("neutral", neutral), ("bent", bent)):
        for correctives in (True, False):
            suffix = "on" if correctives else "off"
            tag = f"{pose_name}_{suffix}"
            with torch.no_grad():
                started = time.perf_counter()
                vertices, skeleton = model(
                    identity, pose, face, apply_correctives=correctives,
                )
                seconds = time.perf_counter() - started
            vertices_np = vertices.cpu().numpy()
            skeleton_np = skeleton.cpu().numpy()
            faces_np = model.faces.cpu().numpy()
            np.savez_compressed(
                results_dir / f"{tag}.npz", vertices=vertices_np,
                faces=faces_np, skeleton_state=skeleton_np,
                apply_correctives=np.array([correctives]),
                identity=identity.cpu().numpy(), pose=pose.cpu().numpy(),
            )
            outputs[tag] = (vertices_np, skeleton_np, seconds)
    report = summarize_results(
        faces=faces_np, identity=identity.cpu().numpy(), outputs=outputs,
        joint_names=model.character_torch.skeleton.joint_names,
    )
    report.update({
        "upstream_revision": recipe["upstream"]["revision"],
        "asset_release": recipe["upstream"]["asset_release"],
        "lod": lod,
        "coordinate_system": recipe["coordinate_system"],
        "test_pose": recipe["test_pose"],
        "resource_sha256": {name: data["sha256"] for name, data in recipe["assets"].items()},
        "mhr_identity_parameter_count": int(model.get_num_identity_blendshapes()),
        "mhr_face_expression_parameter_count": int(model.get_num_face_expression_blendshapes()),
    })
    (results_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mhr-repo", required=True, type=Path, help="existing local MHR source checkout")
    parser.add_argument("--assets", required=True, type=Path, help="existing local directory containing pinned rig.npz and LOD data")
    parser.add_argument("--output", required=True, type=Path, help="directory for generated comparison outputs")
    parser.add_argument("--recipe", type=Path, default=Path(__file__).resolve().parents[2] / "recipes/people/commander-mhr.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_comparison(args.mhr_repo, args.assets, args.output, args.recipe)
    print(json.dumps({"output": str(args.output.expanduser().resolve()), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
