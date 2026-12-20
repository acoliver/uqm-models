"""Blender stage 1: key the motion demonstration on a copy of a human_transfer scene.

blender -b Human.blend -P blender_build.py -- --config CFG --out OUT.blend --capture CAP.npz --report REP.json

The opened input is never saved. Its original rig action stays untouched (kept with a fake user); the motion is
a new action on the rig plus a new shape-key action. Arc candidates are tried in configuration order on every
interpolated arm-motion frame; the first that adds no non-adjacent crossings over the input baseline is kept.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from human_motion import rotations as rot  # noqa: E402
from human_motion.blender_measure import (Crossings, action_fingerprint, bone_matrices, evaluated,  # noqa: E402
                                          hand_clearance, load_cfg, plan_from, pose_eulers, rest_rotations)
from human_motion.criteria import arc_verdict, select_candidate  # noqa: E402
from human_motion.plan import next_key_frame  # noqa: E402


def args():
    p = argparse.ArgumentParser()
    for name in ("--config", "--out", "--capture", "--report"):
        p.add_argument(name, type=Path, required=True)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def log(msg):
    print(f"[build] {msg}", flush=True)


def capture_input(scene, rig, body, cfg, out):
    act = rig.animation_data.action if rig.animation_data else None
    if act is None:
        raise RuntimeError("the input rig has no action; human_motion needs the neutral and fold frames")
    bad_paths = sorted({fc.data_path.rsplit(".", 1)[-1] for fc in act.fcurves} - {"rotation_euler"})
    modes = {pb.rotation_mode for pb in rig.pose.bones}
    if bad_paths or modes != {"XYZ"}:
        raise RuntimeError(f"expected an XYZ Euler rotation-only action; found paths {bad_paths}, modes {modes}")
    keys = body.data.shape_keys
    if keys and keys.animation_data and keys.animation_data.action:
        raise RuntimeError("the input body already has a shape-key action")
    names = [pb.name for pb in rig.pose.bones]
    data = {"bone_names": np.array(names), "action_fp": np.array(action_fingerprint(act)),
            "action_name": np.array(act.name), "rest_rot": np.array([rest_rotations(rig)[n] for n in names])}
    for label, frame in (("neutral", cfg.input_neutral_frame), ("fold", cfg.input_fold_frame)):
        scene.frame_set(frame)
        e = pose_eulers(rig)
        data[f"{label}_euler"] = np.array([e[n] for n in names])
        data[f"{label}_bones"] = bone_matrices(rig, names)
        data[f"{label}_co"] = evaluated(body)
    data["key_values"] = np.array([kb.value for kb in keys.key_blocks]) if keys else np.zeros(0)
    np.savez_compressed(out, **data)
    return {k: data[k] for k in data}


def key_motion(rig, plan, cfg, name):
    """New action keyed from the plan for every pose bone, densified until the interpolated rotation follows the
    planned path within path_tolerance_deg. Returns (action, per-bone key report)."""
    act = bpy.data.actions.new(name)
    rig.animation_data.action = act
    report = {}
    for pb in rig.pose.bones:
        for f, e in plan.bone_keys(pb.name):
            pb.rotation_euler = e
            pb.keyframe_insert("rotation_euler", frame=f, group=pb.name)
    frames = range(cfg.frame_start, cfg.frame_end + 1)
    for pb in rig.pose.bones:
        path = f'pose.bones["{pb.name}"].rotation_euler'
        curves = [act.fcurves.find(path, index=i) for i in range(3)]
        keyed = set(plan.key_frames(pb.name))
        added = []
        while True:
            dev = {}
            for f in frames:
                e = [c.evaluate(f) for c in curves]
                dev[f] = math.degrees(rot.quat_angle(rot.quat_from_euler_xyz(e), plan.pose_quat(pb.name, f)))
            nxt = next_key_frame(dev, keyed, cfg.path_tolerance_deg)
            if nxt is None or len(added) >= cfg.densify_max_keys:
                break
            compat = [c.evaluate(nxt) for c in curves]
            pb.rotation_euler = plan.euler_at(pb.name, nxt, compat)
            pb.keyframe_insert("rotation_euler", frame=nxt, group=pb.name)
            keyed.add(nxt)
            added.append(nxt)
        if plan.role[pb.name] != "static" or pb.name in plan.yaw_bones:
            report[pb.name] = {"keys": len(keyed), "densified": sorted(added),
                               "max_path_deviation_deg": max(dev.values())}
    return act, report


def key_expressions(body, plan, name):
    keys = body.data.shape_keys
    sched = plan.shape_keys()
    missing = [k for k in sched if k not in keys.key_blocks]
    if missing:
        raise RuntimeError(f"shape keys named in the config are missing from the body: {missing}")
    if keys.animation_data is None:
        keys.animation_data_create()
    act = bpy.data.actions.new(name)
    keys.animation_data.action = act
    for k, pts in sched.items():  # only scheduled expression keys; body-shape (macro) keys keep their values
        kb = keys.key_blocks[k]
        before = kb.value
        for f, v in pts:
            kb.value = v
            kb.keyframe_insert("value", frame=f)
        kb.value = before
    return act, {k: len(v) for k, v in sched.items()}


def arm_frames(cfg):
    out = set()
    for w in list(cfg.fold_in.values()) + list(cfg.unfold.values()):
        out.update(range(w[0], w[1] + 1))
    return sorted(out)


def measure_arc(scene, body, crossings, frames, plan):
    """Crossings on every arm-motion frame and the smallest hand-torso clearance while each hand is still
    sweeping in (path progress below 0.85; the fold itself rests the right hand on the chest)."""
    per, clear = {}, {"l": float("inf"), "r": float("inf")}
    sweep = {s: set(plan.sweep_frames(s)) for s in ("l", "r")}
    for f in frames:
        scene.frame_set(f)
        co = evaluated(body)
        per[f] = crossings.count(co)[0]
        if f in sweep["l"] or f in sweep["r"]:
            c = hand_clearance(co, crossings)
            for s in ("l", "r"):
                if f in sweep[s]:
                    clear[s] = min(clear[s], c[s])
    return per, clear


def main():
    a = args()
    cfg = load_cfg(a.config)
    scene = bpy.context.scene
    rig, body = bpy.data.objects[cfg.rig], bpy.data.objects[cfg.body_mesh]
    t0 = time.time()
    cap = capture_input(scene, rig, body, cfg, a.capture)
    original = rig.animation_data.action
    crossings = Crossings(body, rig)
    base = {}
    for f in (cfg.input_neutral_frame, cfg.input_fold_frame):
        scene.frame_set(f)
        for k, n in crossings.count(evaluated(body))[0].items():
            base[k] = max(base.get(k, 0), n)
    log(f"input baseline non-adjacent crossings {base} ({time.time() - t0:.0f} s)")
    original.use_fake_user = True

    from human_motion.config import ArcVariant
    from dataclasses import asdict

    frames = arm_frames(cfg)
    control_plan = plan_from(cap, cfg, asdict(ArcVariant("direct-shortest")))
    act, _ = key_motion(rig, control_plan, cfg, "human_motion.control")
    per, clear = measure_arc(scene, body, crossings, frames, control_plan)
    control = arc_verdict(per, base)
    control["sweep_hand_torso_clearance_m"] = clear
    log(f"control direct-shortest: new {control['new_total']} frames {control['frames_with_new'][:12]} "
        f"clearance {clear}")
    rig.animation_data.action = original
    bpy.data.actions.remove(act)

    results, chosen = [], None
    for arc in cfg.arc_candidates:
        plan = plan_from(cap, cfg, asdict(arc))
        act, keys = key_motion(rig, plan, cfg, f"human_motion.{arc.name}")
        per, clear = measure_arc(scene, body, crossings, frames, plan)
        v = arc_verdict(per, base)
        res = {"name": arc.name, "arc": asdict(arc), "new_total": v["new_total"],
               "sweep_hand_torso_clearance_m": clear,
               "frames_with_new": v["frames_with_new"], "by_pair_max_new": v["by_pair_max_new"],
               "max_total": v["max_total"], "keys": keys}
        results.append(res)
        log(f"candidate {arc.name}: new {v['new_total']} frames {v['frames_with_new'][:12]} "
            f"pairs {v['by_pair_max_new']} clearance {clear} ({time.time() - t0:.0f} s)")
        rig.animation_data.action = original
        bpy.data.actions.remove(act)
        if not v["frames_with_new"]:
            break
    idx = select_candidate(results)
    chosen = results[idx]
    plan = plan_from(cap, cfg, chosen["arc"])
    motion, keys = key_motion(rig, plan, cfg, f"{original.name}.motion")
    motion.use_fake_user = False
    expr, expr_keys = key_expressions(body, plan, f"{body.data.shape_keys.name}.motion")
    scene.frame_start = cfg.frame_start
    scene.frame_end = cfg.frame_end - 1  # frame_end equals frame_start, so playback loops without a repeat
    scene.render.fps = cfg.fps
    scene.frame_set(cfg.frame_start)
    meta = {"format": "human-motion-v1", "original_action": original.name, "original_action_fingerprint":
            str(cap["action_fp"]), "motion_action": motion.name, "shape_key_action": expr.name,
            "arc": chosen["arc"], "fold_frame": cfg.fold_frame, "loop": [cfg.frame_start, cfg.frame_end - 1],
            "schema": "pose bones keep XYZ local Euler radians; keys follow shortest quaternion arcs on "
                      "compatible Euler branches; assign the original action to restore the input frames 1-2"}
    rig["human_motion"] = json.dumps(meta)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out), copy=True)
    report = {"baseline_crossings": base, "frames_measured": frames, "direct_control": control,
              "candidates": results, "chosen_arc": chosen["name"], "chosen_index": idx,
              "bone_keys": keys, "shape_keys": expr_keys, "meta": meta, "elapsed_s": round(time.time() - t0, 1)}
    a.report.write_text(json.dumps(report, indent=2))
    log(f"saved {a.out} with arc {chosen['name']} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
