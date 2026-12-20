"""Blender stage 3: grey-clay Workbench frames and proof stills of the saved motion scene. Never saves.

blender -b OUT/Human.blend -P blender_render.py -- --config CFG --body-npz B.npz --assess assess.json \
    --render-dir DIR --out render.json --fold-aspect W_OVER_H
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from human_motion.blender_measure import evaluated, load_cfg  # noqa: E402
from human_transfer import blender_render as br  # noqa: E402

SHORT = {"eyeBlink_L": "blink L", "eyeBlink_R": "blink R", "jawOpen": "jaw", "mouthFunnel": "funnel",
         "mouthClose": "close", "mouthSmile_L": "smile L", "mouthSmile_R": "smile R", "browInnerUp_L": "brow",
         "mouthPress_L": "press", "mouthStretch_L": "stretch", "cheekSquint_L": "squint"}


def args():
    p = argparse.ArgumentParser()
    for name in ("--config", "--body-npz", "--assess", "--render-dir", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--fold-aspect", type=float, default=0.8)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def caption(row, last):
    parts = [f"frame {row['frame']:3d}/{last}", row["phase"]]
    if row["yaw_deg"]:
        parts.append(f"head yaw {row['yaw_deg']:+.0f} deg")
    cues = []
    for k, v in row["keys"].items():
        if k in SHORT and v >= 0.05:
            cues.append(f"{SHORT[k]} {v:.2f}" if not k.startswith("eyeBlink") else SHORT[k])
    if cues:
        parts.append(", ".join(cues))
    return "   ".join(parts)


def main():
    a = args()
    cfg = load_cfg(a.config)
    scene = bpy.context.scene
    rig, body = bpy.data.objects[cfg.rig], bpy.data.objects[cfg.body_mesh]
    rows = {r["frame"]: r for r in json.loads(a.assess.read_text())["frames"]}
    b = dict(np.load(a.body_npz))
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    br.clay_materials()

    scene.frame_set(cfg.frame_start)
    co = evaluated(body)
    top = float(co[:, 2].max())
    hips = [rig.matrix_world @ rig.pose.bones[n].head for n in ("thigh_l", "thigh_r") if n in rig.pose.bones]
    waist = float(np.mean([h.z for h in hips])) + 0.06 if hips else top - 0.8
    box = b["head_box"]
    head_y = float((box[1] + box[4]) / 2)
    out_dir = a.render_dir
    shots = {"front": [], "quarter": [], "labels": []}

    # loop frames: front and three-quarter, waist up, close framing
    br.setup(scene, cfg.panel_size)
    height = (top - waist) * 1.06
    target = Vector((0.0, head_y, (top + waist) / 2))
    lens = 70.0
    last = cfg.frame_end - 1
    for f in range(cfg.frame_start, cfg.frame_end):
        scene.frame_set(f)
        for view, yaw in (("front", 0.0), ("quarter", 35.0)):
            br.camera(scene, "MotionReview", target, br.yaw_direction(yaw), br.distance_for(height, lens), lens)
            path = out_dir / view / f"f{f:04d}.png"
            br.render(scene, path)
            shots[view].append(str(path))
        shots["labels"].append(caption(rows[f], last))
        if f % 20 == 0:
            print(f"[render] frame {f}", flush=True)

    # fold still: orthographic front framed like the reference crop (head top near the top, waist at the bottom)
    stills = {}
    res_h = 800
    scene.render.resolution_y = res_h
    scene.render.resolution_x = int(round(res_h * a.fold_aspect))
    extent = (top - waist) / 0.925
    zc = top + 0.025 * extent - extent / 2
    scale = extent * max(1.0, a.fold_aspect)  # ortho_scale spans the larger image dimension
    scene.frame_set(cfg.fold_frame)
    br.camera(scene, "MotionFold", Vector((0.0, head_y, zc)), br.yaw_direction(0.0), 3.0, ortho_scale=scale)
    path = out_dir / "fold_front.png"
    br.render(scene, path)
    stills["fold_front"] = {"path": str(path), "frame": cfg.fold_frame, "projection": "orthographic front"}

    # expressive head shots, picked from the measured frames
    br.setup(scene, 520)
    head = Vector(((box[0] + box[3]) / 2, head_y, (box[2] + box[5]) / 2))
    head_h = float(box[5] - box[2]) * 1.15
    picks, used = [], set()

    def pick(label, score):
        cand = [(score(r), f) for f, r in rows.items() if f < cfg.frame_end and f not in used and score(r) > 0]
        if cand:
            f = max(cand)[1]
            used.add(f)
            picks.append((label, f))

    k = lambda r, n: r["keys"].get(n, 0.0)  # noqa: E731
    pick("neutral", lambda r: 1.0 if r["frame"] == cfg.frame_start else 0.0)
    pick("blink L only", lambda r: k(r, "eyeBlink_L") * (k(r, "eyeBlink_R") < 0.05))
    pick("blink R only", lambda r: k(r, "eyeBlink_R") * (k(r, "eyeBlink_L") < 0.05))
    pick("speech: jawOpen peak", lambda r: k(r, "jawOpen"))
    pick("speech: funnel", lambda r: k(r, "mouthFunnel"))
    pick("smile", lambda r: k(r, "mouthSmile_L"))
    pick("head yaw left", lambda r: max(0.0, r["yaw_deg"]))
    heads = []
    for label, f in picks:
        scene.frame_set(f)
        br.camera(scene, "MotionHead", head, br.yaw_direction(0.0), br.distance_for(head_h, 85.0), 85.0)
        path = out_dir / "heads" / f"f{f:04d}.png"
        br.render(scene, path)
        r = rows[f]
        cues = ", ".join(f"{SHORT.get(n, n)} {v:.2f}" for n, v in r["keys"].items() if v >= 0.05)
        yaw = f", yaw {r['yaw_deg']:+.0f}" if r["yaw_deg"] else ""
        heads.append({"path": str(path), "frame": f, "label": f"{label} (f{f}{yaw})", "keys": cues})
    stills["heads"] = heads
    scene.frame_set(cfg.frame_start)
    a.out.write_text(json.dumps({**shots, "stills": stills, "framing": {"top_z": top, "waist_z": waist}}, indent=1))
    print(f"[render] done {len(shots['front'])} frames", flush=True)


if __name__ == "__main__":
    main()
