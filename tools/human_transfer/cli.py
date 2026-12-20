"""Fit a keyed donor face (e.g. a fitted ICT FaceKit head) onto a rigged body head and save a new scene.

Stages: Blender extraction and front renders of both inputs, MediaPipe landmark pairing, numeric fit and key
transfer, Blender build of the new scene, then a fresh-process reopened audit with grey-clay renders and a
comparison sheet. Inputs are only read; every output goes to a new or empty --output-dir.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent

AUDIT_FORMAT = "human-transfer-audit-v1"
AUDIT_CHECKS = 17
AUDIT_KEYS = 53


@dataclass(frozen=True)
class TransferPaths:
    body: Path
    face: Path
    output_dir: Path
    config: Path | None
    reference: Path | None
    detector: Path | None
    blender: Path | None
    blender_user: Path | None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--body", type=Path, required=True, help="rigged body blend (mesh, rig, skin group)")
    p.add_argument("--face", type=Path, required=True, help="keyed donor face blend")
    p.add_argument("--output-dir", type=Path, required=True, help="new or empty directory for all outputs")
    p.add_argument("--config", type=Path, help="optional JSON overrides of human_transfer.config")
    p.add_argument("--reference", type=Path, help="concept image for the comparison sheet")
    p.add_argument("--reference-crops", default="330,0,750,831;420,0,660,280",
                   help="'x0,y0,x1,y1;...' crops of --reference (upper body; face)")
    p.add_argument("--detector", type=Path, help="MediaPipe face_landmarker.task")
    p.add_argument("--blender", type=Path, help="Blender 4.5 executable (default: blender on PATH)")
    p.add_argument("--blender-user-resources", type=Path, help="BLENDER_USER_RESOURCES for every Blender run")
    return p


def _abs(p: Path | None) -> Path | None:
    return p.expanduser().resolve() if p is not None else None


def resolve_paths(args: argparse.Namespace) -> TransferPaths:
    blender = args.blender or (Path(shutil.which("blender")) if shutil.which("blender") else None)
    return TransferPaths(_abs(args.body), _abs(args.face), _abs(args.output_dir), _abs(args.config),
                         _abs(args.reference), _abs(args.detector), _abs(blender),
                         _abs(args.blender_user_resources))


def validate_output_dir(out: Path, inputs) -> None:
    out = Path(out).resolve()
    for src in inputs:
        parent = Path(src).resolve().parent
        if parent == out or out in parent.parents:
            raise ValueError(f"output directory {out} would contain input {src}")
    if out.exists():
        if not out.is_dir():
            raise ValueError(f"output path {out} is not a directory")
        if any(out.iterdir()):
            raise ValueError(f"output directory {out} is not empty")


def blender_command(blender: Path, script: Path, blend: Path | None, args) -> list[str]:
    cmd = [str(blender), "-b"]
    if blend is not None:
        cmd.append(str(blend))
    return cmd + ["--threads", "2", "--python-exit-code", "1", "-P", str(script), "--", *map(str, args)]


def blender_env(base: dict, user_resources: Path | None) -> dict:
    env = dict(base)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "2"
    if user_resources is not None:
        env["BLENDER_USER_RESOURCES"] = str(user_resources)
    return env


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_blender(paths: TransferPaths, script: str, blend: Path | None, args, log: Path) -> None:
    cmd = blender_command(paths.blender, HERE / script, blend, args)
    env = blender_env(os.environ, paths.blender_user)
    env["PYTHONPATH"] = str(HERE.parent) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"[human_transfer] {script}: {' '.join(cmd)}", flush=True)
    with open(log, "w") as fh:
        res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if res.returncode != 0:
        tail = log.read_text(errors="replace").splitlines()[-30:]
        raise RuntimeError(f"{script} failed ({res.returncode}); log {log}:\n" + "\n".join(tail))


def _load_npz(path: Path) -> dict:
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["camera"] = json.loads(str(data.pop("camera_json")))
    return data


def verify_audit_data(audit, path: Path) -> dict:
    """Enforce the reopened-audit contract on parsed audit data.

    The standalone CLI and the full builder apply the same gate: the audit
    must be the expected format, carry exactly AUDIT_CHECKS checks, have
    every check and the top-level verdict pass, and report exactly one
    key-bearing check with AUDIT_KEYS expression keys. A failed audit is
    reported by check name so the failing evidence can be found.
    """
    if not isinstance(audit, dict):
        raise RuntimeError(f"transfer audit {path} must be a JSON object, got {type(audit).__name__}")
    if audit.get("format") != AUDIT_FORMAT:
        raise RuntimeError(f"transfer audit {path} has format {audit.get('format')!r}, expected {AUDIT_FORMAT!r}")
    checks = audit.get("checks")
    if not isinstance(checks, list) or len(checks) != AUDIT_CHECKS:
        raise RuntimeError(
            f"transfer audit {path} must contain exactly {AUDIT_CHECKS} checks, got "
            f"{len(checks) if isinstance(checks, list) else type(checks).__name__}")
    failed = [check.get("name") or f"check {i}" for i, check in enumerate(checks)
              if not isinstance(check, dict) or check.get("passed") is not True]
    if audit.get("passed") is not True or failed:
        raise RuntimeError(
            f"transfer audit {path} did not pass all reopened checks: "
            f"{len(checks) - len(failed)}/{len(checks)} passed"
            + (f"; failed: {', '.join(failed)}" if failed else ""))
    key_checks = [check for check in checks if isinstance(check, dict) and "keys" in check]
    if len(key_checks) != 1:
        raise RuntimeError(
            f"transfer audit {path} must report exactly one check with a keys count, got {len(key_checks)}; "
            f"expected exactly {AUDIT_KEYS} expression keys")
    keys = key_checks[0].get("keys")
    if isinstance(keys, bool) or not isinstance(keys, int) or keys != AUDIT_KEYS:
        raise RuntimeError(
            f"transfer audit {path} must report exactly {AUDIT_KEYS} expression keys, got {keys!r}")
    return audit


def verify_audit(path: Path) -> dict:
    """Load an audit file and enforce the reopened-audit contract."""
    if not Path(path).is_file():
        raise RuntimeError(f"transfer audit missing: {path}")
    try:
        audit = json.loads(Path(path).read_text(encoding="utf8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"transfer audit is not valid JSON: {path}: {error}") from error
    return verify_audit_data(audit, Path(path))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_paths(args)
    for need, label in ((paths.body, "--body"), (paths.face, "--face"), (paths.detector, "--detector"),
                        (paths.blender, "--blender")):
        if need is None or not need.exists():
            raise SystemExit(f"{label} is missing or does not exist: {need}")
    validate_output_dir(paths.output_dir, [paths.body, paths.face])
    from .config import load_config

    cfg = load_config(paths.config)
    out = paths.output_dir
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cfg_path = work / "config.json"
    cfg_path.write_text(json.dumps(cfg.to_json(), indent=2))
    input_hashes = {"body": sha256(paths.body), "face": sha256(paths.face)}

    _run_blender(paths, "blender_extract.py", paths.body,
                 ["--role", "body", "--config", cfg_path, "--out", work / "body.npz", "--render-dir", work],
                 work / "extract-body.log")
    _run_blender(paths, "blender_extract.py", paths.face,
                 ["--role", "face", "--config", cfg_path, "--out", work / "face.npz", "--render-dir", work],
                 work / "extract-face.log")
    import numpy as np

    from .fit import run_transfer
    from .landmarks import detect_landmarks

    body, face = _load_npz(work / "body.npz"), _load_npz(work / "face.npz")
    body_px = detect_landmarks(work / "body_front.png", paths.detector)
    face_px = detect_landmarks(work / "face_front.png", paths.detector)
    np.savez(work / "landmarks.npz", body=body_px, face=face_px)
    result = run_transfer(body, face, body_px, face_px, cfg)
    report = result.pop("report")
    np.savez_compressed(work / "transfer.npz", **result)
    report["inputs"] = {"body": str(paths.body), "face": str(paths.face), "sha256": input_hashes}
    (out / "transfer-report.json").write_text(json.dumps(report, indent=2))
    print(f"[human_transfer] fit: {json.dumps(report['fit'])}", flush=True)
    print(f"[human_transfer] transfer: {json.dumps(report['transfer'])}", flush=True)

    _run_blender(paths, "blender_build.py", paths.body,
                 ["--config", cfg_path, "--transfer", work / "transfer.npz", "--out", out / "Human.blend",
                  "--body-sha256", input_hashes["body"], "--face-sha256", input_hashes["face"]],
                 work / "build.log")
    _run_blender(paths, "blender_audit.py", out / "Human.blend",
                 ["--config", cfg_path, "--transfer", work / "transfer.npz", "--body-npz", work / "body.npz",
                  "--render-dir", out / "renders", "--out", out / "audit.json"],
                 work / "audit.log")
    from .sheet import compose_sheet

    crops = [tuple(int(v) for v in c.split(",")) for c in args.reference_crops.split(";") if c]
    audit_path = out / "audit.json"
    try:
        audit_data = json.loads(audit_path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError):
        audit_data = None
    if isinstance(audit_data, dict):
        # Compose the sheet before gating so a failed audit still leaves a
        # comparison sheet next to audit.json, renders and stage logs.
        compose_sheet(out / "renders", work, paths.reference, crops, out / "comparison.png", audit_data)
    verify_audit(audit_path)
    if sha256(paths.body) != input_hashes["body"] or \
            sha256(paths.face) != input_hashes["face"]:
        raise RuntimeError("an input file changed during the run")
    print(f"[human_transfer] done in {time.time() - started:.0f} s: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
