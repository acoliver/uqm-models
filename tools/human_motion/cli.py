"""Build an editable FK motion demonstration on a human_transfer result and validate it on the reopened file.

Stages (each Blender stage is a fresh background process with two threads):
  1. blender_build.py   open the transfer's Human.blend, capture its evaluated neutral and fold frames, try the
                        arc candidates in order (crossings over every interpolated arm-motion frame), key the
                        chosen motion as a new action next to the untouched original, save <out>/Human.blend.
  2. blender_assess.py  reopen <out>/Human.blend and measure every frame: non-adjacent crossings, neck tears,
                        eye/jaw key interactions under the pose, path deviation, editability, reopen equality.
  3. blender_render.py  grey-clay Workbench frames (front + three-quarter, waist up) and proof stills.
  4. preview.gif, sheet.png and metrics.json are composed here.

The transfer directory is only read (its files are hashed before and after). The output directory must be new,
empty, or a previous human_motion output (then its own outputs are replaced); --keep names other files that may
stay there untouched (for example a launcher script and its log).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from human_transfer.cli import blender_env, sha256  # noqa: E402

MARKER = ".human-motion-output"
OUTPUT_NAMES = (MARKER, "Human.blend", "Human.blend1", "preview.gif", "sheet.png", "metrics.json", "renders",
                "work")
REQUIRED = {"blend": "Human.blend", "transfer_npz": "work/transfer.npz", "body_npz": "work/body.npz",
            "transfer_config": "work/config.json"}


@dataclass(frozen=True)
class MotionPaths:
    transfer_dir: Path
    output_dir: Path
    config: Path | None
    reference: Path | None
    evaluator: Path | None
    evidence: Path | None
    blender: Path | None
    blender_user: Path | None
    keep: tuple


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transfer-dir", type=Path, required=True, help="human_transfer output directory")
    p.add_argument("--output-dir", type=Path, required=True, help="new, empty or previous human_motion output")
    p.add_argument("--config", type=Path, help="JSON overrides of human_motion.config.MotionConfig")
    p.add_argument("--reference", type=Path, help="supplied concept image for the proof sheet")
    p.add_argument("--reference-crop", default="250,0,850,740", help="x0,y0,x1,y1 waist-up crop of --reference")
    p.add_argument("--face-crop", default="440,10,680,290", help="x0,y0,x1,y1 face crop of --reference")
    p.add_argument("--evaluator", type=Path, help="fold-fit evaluate.py for a crossing-count parity check")
    p.add_argument("--evidence", type=Path, help="reference evidence JSON that --evaluator needs")
    p.add_argument("--blender", type=Path, help="Blender 4.5 executable (default: blender on PATH)")
    p.add_argument("--blender-user-resources", type=Path, help="BLENDER_USER_RESOURCES for every Blender run")
    p.add_argument("--keep", action="append", default=[], help="file name in --output-dir to leave untouched")
    return p


def _abs(p):
    return p.expanduser().resolve() if p is not None else None


def resolve_paths(args) -> MotionPaths:
    blender = args.blender or (Path(shutil.which("blender")) if shutil.which("blender") else None)
    return MotionPaths(_abs(args.transfer_dir), _abs(args.output_dir), _abs(args.config), _abs(args.reference),
                       _abs(args.evaluator), _abs(args.evidence), _abs(blender), _abs(args.blender_user_resources),
                       tuple(args.keep))


def transfer_inputs(transfer_dir: Path) -> dict:
    transfer_dir = Path(transfer_dir)
    found = {k: transfer_dir / v for k, v in REQUIRED.items()}
    missing = [str(p) for p in found.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("human_transfer output is incomplete; missing: " + ", ".join(missing))
    return found


def prepare_output_dir(out: Path, transfer_dir: Path, keep) -> None:
    out, transfer_dir = Path(out).resolve(), Path(transfer_dir).resolve()
    if out == transfer_dir or transfer_dir in out.parents or out in transfer_dir.parents:
        raise ValueError(f"output directory {out} may not contain or sit inside the transfer directory")
    if out.exists():
        if not out.is_dir():
            raise ValueError(f"output path {out} is not a directory")
        entries = {p.name for p in out.iterdir()} - set(keep)
        if entries and MARKER not in entries:
            raise ValueError(f"output directory {out} is not empty and is not a human_motion output: "
                             f"{sorted(entries)}")
        foreign = sorted(entries - set(OUTPUT_NAMES))
        if foreign:
            raise ValueError(f"output directory {out} holds files human_motion does not own: {foreign}")
        for name in entries:
            p = out / name
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("created by tools/human_motion; outputs here are replaced on rerun\n")


def stage_command(blender: Path, script: str, blend: Path | None, args) -> list:
    cmd = [str(blender), "-b"]
    if blend is not None:
        cmd.append(str(blend))
    return cmd + ["--threads", "2", "--python-exit-code", "1", "-P", str(HERE / script), "--", *map(str, args)]


def _run(paths: MotionPaths, script: str, blend: Path | None, args, log: Path) -> None:
    cmd = stage_command(paths.blender, script, blend, args)
    env = blender_env(os.environ, paths.blender_user)
    env["PYTHONPATH"] = str(HERE.parent) + os.pathsep + env.get("PYTHONPATH", "")
    print(f"[human_motion] {script}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(f"[human_motion] {script} finished in {time.time() - t0:.0f} s (exit {res.returncode})", flush=True)
    if res.returncode != 0:
        tail = log.read_text(errors="replace").splitlines()[-40:]
        raise RuntimeError(f"{script} failed ({res.returncode}); log {log}:\n" + "\n".join(tail))


def _crop(text: str):
    v = tuple(int(x) for x in text.split(","))
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3]:
        raise ValueError(f"crop must be x0,y0,x1,y1 with x0<x1 and y0<y1: {text}")
    return v


def summary_lines(metrics: dict) -> list:
    a = metrics["assess"]
    s = a["sections"]
    arc, neck, face, reo = s["arc_crossings"], s["neck"], s["face"], s["reopen"]
    build = metrics["build"]
    lines = [
        f"arc: '{build['chosen_arc']}' (candidates: " + ", ".join(
            f"{c['name']} +{c['new_total']}" for c in build["candidates"]) + "; direct shortest-path control "
        f"+{build['direct_control']['new_total']})",
        f"non-adjacent crossings over all {arc['frames']} frames: new vs input = {arc['new_total']}, max per frame "
        f"{arc['max_total']} (input baseline {arc['baseline']})",
        f"neck: tears {neck['max_tears']}, folded {neck['max_flipped']}, max edge stretch "
        f"{neck['max_stretch']:.3f} at frame {neck['worst_frame']}",
        f"face: {face['frames']} frames, rule failures {len(face['failures'])}; pose-added eye/teeth crossings "
        f"visible {face['max_pose_added_visible_part_crossings']}, hidden {face['max_pose_added_hidden_part_crossings']}; rigid-head residual {face['max_rigid_residual_mm']:.4f} mm; "
        f"key-driven crossings eye {face['max_eye_part_crossings']} (neutral {face['neutral_part_crossings']['eye']}),"
        f" mouth {face['max_mouth_part_crossings']} (neutral {face['neutral_part_crossings']['mouth']})",
        f"reopen vs transfer input: start {reo['errors_m']['start']:.2e} m, fold {reo['errors_m']['fold']:.2e} m, "
        f"loop end {reo['errors_m']['loop_end']:.2e} m",
        f"editable: {s['shape_keys_editable']['count']} expression keys, {s['bones_editable']['count']} FK bones; "
        f"original action preserved: {s['original_action']['passed']}",
    ]
    if a["sections"].get("evaluator_parity"):
        p = a["sections"]["evaluator_parity"]
        lines.append(f"fold-fit/evaluate.py parity at fold frame: ours {p['ours']} vs evaluate.py {p['theirs']}")
    return lines


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_paths(args)
    if paths.blender is None or not paths.blender.exists():
        raise SystemExit(f"--blender is missing or does not exist: {paths.blender}")
    if (paths.evaluator is None) != (paths.evidence is None):
        raise SystemExit("--evaluator and --evidence go together")
    inputs = transfer_inputs(paths.transfer_dir)
    prepare_output_dir(paths.output_dir, paths.transfer_dir, paths.keep)
    from .config import load_config

    cfg = load_config(paths.config)
    tcfg = json.loads(inputs["transfer_config"].read_text())
    overrides = json.loads(paths.config.read_text()) if paths.config else {}
    cfg = replace(cfg, body_mesh=overrides.get("body_mesh", tcfg.get("body_mesh", cfg.body_mesh)),
                  rig=overrides.get("rig", tcfg.get("rig", cfg.rig)))
    out = paths.output_dir
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    cfg_path = work / "config.json"
    cfg_path.write_text(json.dumps(cfg.to_json(), indent=2))
    hashes = {k: sha256(p) for k, p in inputs.items()}
    started = time.time()

    _run(paths, "blender_build.py", inputs["blend"],
         ["--config", cfg_path, "--out", out / "Human.blend", "--capture", work / "input_capture.npz",
          "--report", work / "build-report.json"], work / "build.log")
    assess_args = ["--config", cfg_path, "--capture", work / "input_capture.npz", "--transfer-npz",
                   inputs["transfer_npz"], "--body-npz", inputs["body_npz"], "--build-report",
                   work / "build-report.json", "--out", work / "assess.json"]
    if paths.evaluator:
        assess_args += ["--evaluator", paths.evaluator, "--evidence", paths.evidence]
    _run(paths, "blender_assess.py", out / "Human.blend", assess_args, work / "assess.log")
    _run(paths, "blender_render.py", out / "Human.blend",
         ["--config", cfg_path, "--body-npz", inputs["body_npz"], "--assess", work / "assess.json",
          "--render-dir", out / "renders", "--out", work / "render.json",
          "--fold-aspect", _aspect(_crop(args.reference_crop))], work / "render.log")

    from .preview import compose_preview
    from .sheet import compose_proof_sheet

    build = json.loads((work / "build-report.json").read_text())
    assess = json.loads((work / "assess.json").read_text())
    render = json.loads((work / "render.json").read_text())
    preview = compose_preview([Path(p) for p in render["front"]], [Path(p) for p in render["quarter"]],
                              render["labels"], out / "preview.gif", cfg.fps)
    metrics = {"format": "human-motion-metrics-v1", "passed": assess["verdict"]["passed"],
               "transfer_dir": str(paths.transfer_dir), "inputs_sha256": hashes, "output": str(out / "Human.blend"),
               "config": cfg.to_json(), "build": build, "assess": assess, "preview": preview,
               "stills": render["stills"]}
    lines = summary_lines(metrics)
    sheet = compose_proof_sheet(paths.reference, _crop(args.reference_crop), _crop(args.face_crop),
                                Path(render["stills"]["fold_front"]["path"]),
                                [(Path(s["path"]), s["label"]) for s in render["stills"]["heads"]],
                                lines, assess["verdict"]["passed"], out / "sheet.png", height=cfg.sheet_height)
    metrics["sheet"] = sheet
    after = {k: sha256(p) for k, p in inputs.items()}
    metrics["inputs_unchanged"] = after == hashes
    if after != hashes:
        metrics["passed"] = False
    metrics["elapsed_s"] = round(time.time() - started, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for line in lines:
        print("[human_motion] " + line, flush=True)
    print(f"[human_motion] {'PASSED' if metrics['passed'] else 'FAILED'} in {metrics['elapsed_s']:.0f} s: {out}",
          flush=True)
    return 0 if metrics["passed"] else 3


def _aspect(crop) -> float:
    return (crop[2] - crop[0]) / (crop[3] - crop[1])


if __name__ == "__main__":
    sys.exit(main())
