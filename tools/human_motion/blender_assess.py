"""Blender stage 2: validate the saved motion scene in a fresh process. Never saves.

blender -b OUT/Human.blend -P blender_assess.py -- --config CFG --capture CAP.npz --transfer-npz T.npz \
    --body-npz B.npz --build-report REP.json --out assess.json [--evaluator evaluate.py --evidence EV.json]

Order: the reopened evaluated start/fold/loop-end frames are captured before anything else is touched. Controls
are probed by muting their F-curves in memory; every frame from frame_start to frame_end is then evaluated.
"""
import argparse
import importlib.util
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
                                          hand_clearance, load_cfg, mesh_topology, plan_from, triangle_overlaps)
from human_motion.criteria import (aggregate, arc_verdict, editable_verdict, face_frame_failures,  # noqa: E402
                                   neck_verdict, reopen_verdict)
from human_transfer.criteria import aperture_mm  # noqa: E402
from human_transfer.geometry import edge_stretch, flipped_triangles  # noqa: E402

REQUIRED = ("reopen", "original_action", "motion_action", "shape_keys_editable", "bones_editable", "arc_crossings",
            "neck", "face", "path", "joint_ranges")


def args():
    p = argparse.ArgumentParser()
    for name in ("--config", "--capture", "--transfer-npz", "--body-npz", "--build-report", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--evaluator", type=Path)
    p.add_argument("--evidence", type=Path)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def log(msg):
    print(f"[assess] {msg}", flush=True)


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


class Muted:
    """Mute every F-curve of the given actions in memory so manual control values survive evaluation."""

    def __init__(self, *actions):
        self.curves = [fc for a in actions if a for fc in a.fcurves]

    def __enter__(self):
        for fc in self.curves:
            fc.mute = True
        return self

    def __exit__(self, *exc):
        for fc in self.curves:
            fc.mute = False


def head_local(rig, head_bone, co):
    pb = rig.pose.bones[head_bone]
    d = np.array(rig.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted())
    return (co - d[:3, 3]) @ np.linalg.inv(d[:3, :3]).T


def main():
    a = args()
    t0 = time.time()
    cfg = load_cfg(a.config)
    scene = bpy.context.scene
    rig, body = bpy.data.objects[cfg.rig], bpy.data.objects[cfg.body_mesh]
    meta = json.loads(rig["human_motion"])
    hmeta = json.loads(body["human_transfer"])
    cap = dict(np.load(a.capture))
    names = [str(n) for n in cap["bone_names"]]
    keys = body.data.shape_keys
    motion = rig.animation_data.action
    expr = keys.animation_data.action if keys.animation_data else None
    sections = {}

    # 1. reopened evaluated frames against the transfer input, before anything is touched
    errors, details = {}, {}
    for label, frame, ref in (("start", cfg.frame_start, "neutral"), ("fold", cfg.fold_frame, "fold"),
                              ("loop_end", cfg.frame_end, "neutral")):
        scene.frame_set(frame)
        co = evaluated(body)
        errors[label] = float(np.abs(co - cap[f"{ref}_co"]).max())
        details[label] = {"frame": frame, "bone_matrix_error": float(np.abs(bone_matrices(rig, names)
                                                                           - cap[f"{ref}_bones"]).max()),
                          "max_key_value": float(max(keys.key_blocks[n].value for n in hmeta["keys"]))}
    reo = reopen_verdict(errors, cfg.reopen_tolerance_m)
    reo["details"] = details
    scene.frame_set(cfg.frame_start)
    values = np.array([kb.value for kb in keys.key_blocks])
    reo["shape_key_value_error"] = float(np.abs(values - cap["key_values"]).max()) \
        if len(values) == len(cap["key_values"]) else float("inf")
    reo["passed"] = reo["passed"] and reo["shape_key_value_error"] == 0.0
    reo["passed"] = reo["passed"] and all(d["bone_matrix_error"] < 1e-6 and d["max_key_value"] == 0.0
                                          for d in details.values())
    sections["reopen"] = reo
    log(f"reopen {errors}")

    orig = bpy.data.actions.get(meta["original_action"])
    fp = action_fingerprint(orig)
    sections["original_action"] = {"passed": orig is not None and fp == str(cap["action_fp"]) and orig.use_fake_user
                                    and orig != motion, "fingerprint": fp, "input_fingerprint": str(cap["action_fp"]),
                                    "fake_user": bool(orig and orig.use_fake_user)}
    rot_curves = {fc.data_path for fc in motion.fcurves}
    sections["motion_action"] = {
        "passed": motion.name == meta["motion_action"] and expr is not None and expr.name == meta["shape_key_action"]
        and all(f'pose.bones["{n}"].rotation_euler' in rot_curves for n in names)
        and scene.frame_start == cfg.frame_start and scene.frame_end == cfg.frame_end - 1,
        "action": motion.name, "fcurves": len(motion.fcurves), "keyed_bones": len(rot_curves),
        "keyframes": int(sum(len(fc.keyframe_points) for fc in motion.fcurves)),
        "shape_key_action": expr.name if expr else None,
        "shape_key_fcurves": {fc.data_path.split('"')[1]: len(fc.keyframe_points) for fc in expr.fcurves} if expr else {},
        "scene_range": [scene.frame_start, scene.frame_end]}

    # 2. topology, regions, measurement vertex sets
    n_skin = int(hmeta["skin_vertices"])
    _, tris = mesh_topology(body.data)
    skin_t = tris[(tris < n_skin).all(1)]
    part_t = tris[(tris >= n_skin).all(1)]
    tri_mat = np.zeros(len(body.data.loop_triangles), np.int64)
    body.data.loop_triangles.foreach_get("material_index", tri_mat)
    mats = [m.name if m else "" for m in body.data.materials]
    part_mat = np.array([mats[i] for i in tri_mat[(tris >= n_skin).all(1)]], dtype=object)
    eye_t, mouth_t = part_t[part_mat == "Transfer eye"], part_t[part_mat != "Transfer eye"]
    t = dict(np.load(a.transfer_npz))
    b = dict(np.load(a.body_npz))
    skin_old = np.where(b["skin"])[0]
    old_to_new = -np.ones(len(b["skin"]), np.int64)
    old_to_new[skin_old] = np.arange(len(skin_old))
    free = t["free"][skin_old]
    head_t = skin_t[free[skin_t].any(1)]
    mv = {k: {p: [int(old_to_new[i]) for i in v] for p, v in d.items()}
          for k, d in json.loads(str(t["measure_vertices_json"])).items()}
    gi = body.vertex_groups[cfg.neck_bone].index
    neck_w = np.zeros(len(body.data.vertices))
    for v in body.data.vertices:
        for g in v.groups:
            if g.group == gi:
                neck_w[v.index] = g.weight
    neck_v = neck_w[:n_skin] >= cfg.neck_min_weight
    hi = body.vertex_groups[cfg.head_bone].index
    head_w = np.zeros(len(body.data.vertices))
    for v in body.data.vertices:
        for g in v.groups:
            if g.group == hi:
                head_w[v.index] = g.weight
    deform = {body.vertex_groups[n].index for n in names if n in body.vertex_groups}
    total_w = np.zeros(len(body.data.vertices))
    for v in body.data.vertices:
        total_w[v.index] = sum(g.weight for g in v.groups if g.group in deform)
    rigid = free & (head_w[:n_skin] >= 0.9999 * np.maximum(total_w[:n_skin], 1e-12))
    visible = b["visible"][skin_old].astype(bool)
    vis_head_t = head_t[visible[head_t].any(1)]
    neck_t = skin_t[neck_v[skin_t].any(1)]
    crossings = Crossings(body, rig)

    def gaps(local):
        return {k: aperture_mm(local, d["upper"], d["lower"]) for k, d in mv.items()}

    # 3. editability: every expression key and every pose bone responds when its F-curves are muted
    arm = [m for m in body.modifiers if m.type == "ARMATURE"]
    scene.frame_set(cfg.frame_start)
    drivers = {d.data_path for d in keys.animation_data.drivers} if keys.animation_data else set()
    controls = []
    blink_side = {}
    saved_values = {kb.name: kb.value for kb in keys.key_blocks}
    with Muted(expr, motion):
        for name in hmeta["keys"]:  # expression keys only; body-shape (macro) keys keep their values
            if name in keys.key_blocks:
                keys.key_blocks[name].value = 0.0
        for m in arm:
            m.show_viewport = False
        rest0 = evaluated(body)
        g0 = gaps(rest0)
        for name in hmeta["keys"]:
            kb = keys.key_blocks.get(name)
            if kb is None:
                controls.append({"name": name, "moved_mm": 0.0, "driven": False, "muted": False, "slider_max": 0})
                continue
            kb.value = 1.0
            co = evaluated(body)
            kb.value = 0.0
            controls.append({"name": name, "moved_mm": float(np.linalg.norm(co - rest0, axis=1).max() * 1000),
                             "driven": f'key_blocks["{name}"].value' in drivers, "muted": kb.mute,
                             "slider_max": kb.slider_max})
            if name in cfg.blink_keys.values():
                g = gaps(co)
                closure = {e: 1 - g[e] / g0[e] for e in ("eye_a", "eye_b")}
                blink_side[name] = max(closure, key=closure.get)
        for m in arm:
            m.show_viewport = True
        posed0 = evaluated(body)
        bones = []
        for pb in rig.pose.bones:
            old = tuple(pb.rotation_euler)
            pb.rotation_euler = (old[0] + 0.15, old[1], old[2])
            co = evaluated(body)
            pb.rotation_euler = old
            bones.append({"name": pb.name, "moved_mm": float(np.linalg.norm(co - posed0, axis=1).max() * 1000),
                          "driven": bool(pb.constraints), "muted": bool(any(pb.lock_rotation)),
                          "slider_max": 1.0, "rotation_mode": pb.rotation_mode})
    for name, v in saved_values.items():
        keys.key_blocks[name].value = v
    scene.frame_set(cfg.frame_start)
    sk = editable_verdict(controls, expected=len(hmeta["keys"]))
    sk["animated"] = sorted(sections["motion_action"]["shape_key_fcurves"])
    sk["min_moved_mm"] = min(c["moved_mm"] for c in controls)
    sections["shape_keys_editable"] = sk
    bv = editable_verdict(bones, expected=len(names))
    bv["passed"] = bv["passed"] and all(x["rotation_mode"] == "XYZ" for x in bones)
    bv["min_moved_mm"] = min(x["moved_mm"] for x in bones)
    sections["bones_editable"] = bv
    log(f"editable keys {sk['count']} inert {sk['inert']} bones {bv['count']} inert {bv['inert']} "
        f"blink sides {blink_side} ({time.time() - t0:.0f} s)")

    # 4. every frame of the loop
    plan = plan_from(cap, cfg, meta["arc"])
    moving = [n for n in names if plan.role[n] != "static" or n in plan.yaw_bones]
    axis = np.asarray(cfg.twist_axis, float)
    scene.frame_set(cfg.frame_start)
    neutral = evaluated(body)
    neutral_local = head_local(rig, cfg.head_bone, neutral)
    g_neutral = gaps(neutral_local)
    neutral_parts = {"eye": triangle_overlaps(neutral, head_t, eye_t), "mouth": triangle_overlaps(neutral, head_t, mouth_t)}
    neck_base_st = edge_stretch(cap["neutral_co"][:n_skin], cap["fold_co"][:n_skin], neck_t)
    base_tears = int(((neck_base_st >= cfg.tear_stretch) | (neck_base_st <= cfg.tear_compress)).sum())
    base_flip = flipped_triangles(cap["neutral_co"][:n_skin], cap["fold_co"][:n_skin], neck_t)
    animated_keys = [k for k in sk["animated"] if k in keys.key_blocks]
    rows, per_cross, per_neck, face_rows, failures = [], {}, {}, [], []
    path_dev, steps, prev_q = {n: 0.0 for n in moving}, {n: 0.0 for n in moving}, {}
    elbow, twist = {"l": [], "r": []}, {"l": [], "r": []}
    sweep = {s: set(plan.sweep_frames(s)) for s in ("l", "r")}
    clearance = {"l": float("inf"), "r": float("inf")}
    for f in range(cfg.frame_start, cfg.frame_end + 1):
        scene.frame_set(f)
        co = evaluated(body)
        nonadj, adj = crossings.count(co)
        per_cross[f] = nonadj
        if f in sweep["l"] or f in sweep["r"]:
            c = hand_clearance(co, crossings)
            for s in ("l", "r"):
                if f in sweep[s]:
                    clearance[s] = min(clearance[s], c[s])
        st = edge_stretch(neutral[:n_skin], co[:n_skin], neck_t)
        tears = int(((st >= cfg.tear_stretch) | (st <= cfg.tear_compress)).sum())
        per_neck[f] = {"tears": tears, "flipped": flipped_triangles(neutral[:n_skin], co[:n_skin], neck_t),
                       "max_stretch": float(st.max()), "min_stretch": float(st.min())}
        for n in moving:
            q = rot.quat_from_euler_xyz(tuple(rig.pose.bones[n].rotation_euler))
            path_dev[n] = max(path_dev[n], math.degrees(rot.quat_angle(q, plan.pose_quat(n, f))))
            if n in prev_q:
                steps[n] = max(steps[n], math.degrees(rot.quat_angle(q, prev_q[n])))
            prev_q[n] = q
        for s in ("l", "r"):
            up, lo = rig.pose.bones[cfg.upper_bones[s]], rig.pose.bones[cfg.lower_bones[s]]
            du = np.array(up.tail - up.head)
            dl = np.array(lo.tail - lo.head)
            elbow[s].append(math.degrees(math.acos(np.clip(du @ dl / np.linalg.norm(du) / np.linalg.norm(dl), -1, 1))))
            q = rot.quat_from_euler_xyz(tuple(lo.rotation_euler))
            q0 = rot.quat_from_euler_xyz(plan.neutral[lo.name])
            twist[s].append(rot.twist_angle(rot.quat_mul(rot.quat_conj(q0), q), axis))
        kv = {k: round(float(keys.key_blocks[k].value), 4) for k in animated_keys}
        yaw = plan.head_yaw_deg(f)
        row = {"frame": f, "phase": plan.phase(f), "yaw_deg": round(yaw, 2),
               "keys": {k: v for k, v in kv.items() if v > 1e-3}, "crossings": nonadj,
               "crossings_total": int(sum(nonadj.values())), "adjacent_total": int(sum(adj.values())),
               "neck_max_stretch": round(per_neck[f]["max_stretch"], 4), "neck_tears": tears}
        if f == cfg.frame_start or yaw != 0.0 or row["keys"]:
            local = head_local(rig, cfg.head_bone, co)
            g = gaps(local)
            closure = {e: 1 - g[e] / g_neutral[e] for e in ("eye_a", "eye_b")}
            for m in arm:
                m.show_viewport = False
            rest_keys = evaluated(body)
            for m in arm:
                m.show_viewport = True
            resid = np.linalg.norm(local[:n_skin] - rest_keys[:n_skin], axis=1) * 1000
            eye_x, mouth_x = triangle_overlaps(co, head_t, eye_t), triangle_overlaps(co, head_t, mouth_t)
            fm = {"frame": f, "keys": kv, "closure": closure, "lip_gap_change_mm": g["mouth"] - g_neutral["mouth"],
                  "eye_part_crossings": eye_x, "mouth_part_crossings": mouth_x,
                  "all_part_crossings": eye_x + mouth_x,
                  "rest_all_part_crossings": triangle_overlaps(rest_keys, head_t, eye_t)
                  + triangle_overlaps(rest_keys, head_t, mouth_t),
                  "part_crossings": triangle_overlaps(co, vis_head_t, part_t),
                  "rest_part_crossings": triangle_overlaps(rest_keys, vis_head_t, part_t),
                  "rigid_residual_mm": float(resid[rigid].max()),
                  "blended_face_residual_mm": {"p95": float(np.percentile(resid[free], 95)),
                                               "max": float(resid[free].max())}}
            fails = face_frame_failures(fm, blink_side)
            failures += fails
            face_rows.append(fm)
            row["face"] = {"closure": {k: round(v, 3) for k, v in closure.items()},
                           "lip_gap_change_mm": round(fm["lip_gap_change_mm"], 2),
                           "eye_part_crossings": eye_x, "mouth_part_crossings": mouth_x}
        rows.append(row)
        if f % 20 == 0:
            log(f"frame {f}: crossings {nonadj} neck {per_neck[f]['max_stretch']:.3f} ({time.time() - t0:.0f} s)")

    base = {k: int(v) for k, v in json.loads(a.build_report.read_text())["baseline_crossings"].items()}
    arc = arc_verdict(per_cross, base)
    pairs = {}
    for c in per_cross.values():
        for k, v in c.items():
            pairs[k] = max(pairs.get(k, 0), v)
    arc["max_per_pair_over_loop"] = dict(sorted(pairs.items()))
    arc["fold_frame_crossings"] = per_cross[cfg.fold_frame]
    arc["hands_or_forearms_vs_torso_max"] = {k: v for k, v in pairs.items() if "torso" in k}
    arc["sweep_hand_torso_clearance_m"] = clearance
    sections["arc_crossings"] = arc
    neck = neck_verdict(per_neck, base_tears, base_flip)
    neck["neck_triangles"] = int(len(neck_t))
    neck["input_fold_max_stretch"] = float(neck_base_st.max())
    sections["neck"] = neck
    blink_peaks = [r for r in face_rows if any(r["keys"].get(k, 0) >= 0.95 for k in cfg.blink_keys.values())]
    sections["face"] = {
        "passed": not failures and len(blink_side) == len(cfg.blink_keys) and len(set(blink_side.values())) == 2,
        "frames": len(face_rows), "failures": failures, "blink_side": blink_side, "neutral_gaps_mm": g_neutral,
        "neutral_part_crossings": neutral_parts,
        "max_eye_part_crossings": max(r["eye_part_crossings"] for r in face_rows),
        "max_mouth_part_crossings": max(r["mouth_part_crossings"] for r in face_rows),
        "max_pose_added_visible_part_crossings": max(r["part_crossings"] - r["rest_part_crossings"]
                                                     for r in face_rows),
        "max_pose_added_hidden_part_crossings": max(
            (r["all_part_crossings"] - r["part_crossings"]) - (r["rest_all_part_crossings"] - r["rest_part_crossings"])
            for r in face_rows),
        "neutral_visible_part_crossings": triangle_overlaps(neutral, vis_head_t, part_t),
        "max_visible_part_crossings": max(r["part_crossings"] for r in face_rows),
        "max_rigid_residual_mm": max(r["rigid_residual_mm"] for r in face_rows),
        "rigid_vertices": int(rigid.sum()),
        "max_jaw_lip_gap_change_mm": max(r["lip_gap_change_mm"] for r in face_rows),
        "blink_peak_closures": [{"frame": r["frame"], "closure": r["closure"],
                                 "keys": {k: r["keys"].get(k, 0) for k in cfg.blink_keys.values()}}
                                for r in blink_peaks],
        "max_open_eye_closure_without_key": max(
            (r["closure"][e] for r in face_rows for e in r["closure"]
             if r["keys"].get(next(k for k, s in blink_side.items() if s == e), 0) <= 0.05), default=0.0),
        "blended_face_residual_mm_p95_max": max(r["blended_face_residual_mm"]["p95"] for r in face_rows),
        "note": "part crossings count donor eye/teeth/gum triangles overlapping head skin triangles; the input "
                "already has many at neutral (eyeballs in their sockets, teeth and gums inside the mouth); the "
                "gate is that the pose adds none on visible skin (human_transfer's 7-direction front visibility) beyond the "
                "same key values at rest; hidden-pocket changes are reported separately"}
    sections["path"] = {"passed": max(path_dev.values()) <= cfg.path_tolerance_deg
                        and max(steps.values()) <= cfg.max_step_deg,
                        "max_deviation_deg": path_dev, "max_step_deg_per_frame": steps,
                        "tolerance_deg": cfg.path_tolerance_deg, "step_limit_deg": cfg.max_step_deg}
    fold_twist = {s: abs(twist[s][cfg.fold_frame - cfg.frame_start]) for s in ("l", "r")}
    tw_lim = {s: max(abs(x) for x in cfg.forearm_twist_range) for s in ("l", "r")}
    sections["joint_ranges"] = {
        "passed": all(max(abs(x) for x in twist[s]) <= max(tw_lim[s], fold_twist[s]) + 1e-6 for s in ("l", "r"))
        and all(max(elbow[s]) <= math.degrees(cfg.elbow_flexion_range[1]) for s in ("l", "r")),
        "elbow_intersegment_deg": {s: [min(elbow[s]), max(elbow[s])] for s in ("l", "r")},
        "elbow_intersegment_deg_at_fold": {s: elbow[s][cfg.fold_frame - cfg.frame_start] for s in ("l", "r")},
        "forearm_twist_rad": {s: [min(twist[s]), max(twist[s])] for s in ("l", "r")},
        "forearm_twist_rad_at_fold": {s: twist[s][cfg.fold_frame - cfg.frame_start] for s in ("l", "r")},
        "limits": {"elbow_intersegment_max_deg": math.degrees(cfg.elbow_flexion_range[1]),
                   "forearm_twist_abs_rad": tw_lim["l"]}}
    sections["diagnostics"] = {"passed": True, "max_adjacent_total": max(r["adjacent_total"] for r in rows),
                               "fold_frame_adjacent_total": rows[cfg.fold_frame - cfg.frame_start]["adjacent_total"]}

    if a.evaluator:
        spec = importlib.util.spec_from_file_location("fold_fit_evaluate", a.evaluator)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rep = mod.measure(body, rig, str(a.evidence), frame=cfg.fold_frame, blend=bpy.data.filepath)
        theirs = rep["crossings"]["nonadjacent_triangle_pairs"]
        ours = per_cross[cfg.fold_frame]
        sections["evaluator_parity"] = {"passed": theirs == ours, "ours": ours, "theirs": theirs,
                                        "evaluator": str(a.evaluator), "frame": cfg.fold_frame,
                                        "contact": rep["contact"],
                                        "penetration_m": rep["max_penetration_depth_m_nearest_normal"],
                                        "projection_rms": rep["projection_vs_reference"]["rms_joint_error"]}
        log(f"evaluator parity ours {ours} theirs {theirs}")
    required = REQUIRED + (("evaluator_parity",) if a.evaluator else ())
    verdict = aggregate(sections, required)
    out = {"format": "human-motion-assess-v1", "file": bpy.data.filepath, "verdict": verdict,
           "sections": _plain(sections), "frames": _plain(rows), "elapsed_s": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(out, indent=1))
    log(f"{'PASSED' if verdict['passed'] else 'FAILED'} failed={verdict['failed']} missing={verdict['missing']} "
        f"in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
