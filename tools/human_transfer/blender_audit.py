"""Blender stage 4: audit the saved scene in a fresh process and render grey-clay review views.

blender -b Human.blend -P blender_audit.py -- --config CFG --transfer transfer.npz --body-npz body.npz \
    --render-dir DIR --out audit.json

Poses and key values are changed in memory only; the reopened file is never saved.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from human_transfer import blender_render as br  # noqa: E402
from human_transfer.blender_common import action_fingerprint, evaluated_co, mesh_arrays  # noqa: E402
from human_transfer.criteria import aperture_mm, blink_verdict, isolation_verdict  # noqa: E402
from human_transfer.geometry import edge_stretch, flipped_triangles, region_motion  # noqa: E402
from human_transfer.geometry import topology_report, triangle_normals, vertex_normals  # noqa: E402

MEASURE_KEYS = ("eyeBlink_L", "eyeBlink_R", "jawOpen", "mouthFunnel", "mouthSmile_L", "browInnerUp_L")


def args():
    p = argparse.ArgumentParser()
    for name in ("--config", "--transfer", "--body-npz", "--render-dir", "--out"):
        p.add_argument(name, type=Path, required=True)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


class Audit:
    def __init__(self):
        self.checks = []
        self.values = {}

    def check(self, name, passed, **details):
        self.checks.append({"name": name, "passed": bool(passed), **_plain(details)})
        print(f"AUDIT {'PASS' if passed else 'FAIL'} {name} {json.dumps(_plain(details))}", flush=True)


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def self_intersections(co, tris):
    tree = BVHTree.FromPolygons([Vector(v) for v in co], tris.tolist(), all_triangles=True)
    count = 0
    for i, j in tree.overlap(tree):
        if i < j and not set(tris[i]) & set(tris[j]):
            count += 1
    return count


class Scene:
    def __init__(self, cfg):
        self.scene = bpy.context.scene
        self.body = bpy.data.objects[cfg["body_mesh"]]
        self.rig = bpy.data.objects[cfg["rig"]]
        self.keys = self.body.data.shape_keys.key_blocks
        self.arm = [m for m in self.body.modifiers if m.type == "ARMATURE"]
        self._held = None

    def evaluate(self, armature: bool):
        for m in self.arm:
            m.show_viewport = armature
        co = evaluated_co(self.body, bpy.context.evaluated_depsgraph_get())
        for m in self.arm:
            m.show_viewport = True
        return co

    def set_keys(self, values: dict):
        for kb in self.keys:
            if kb.name in values:
                kb.value = values[kb.name]
        bpy.context.view_layer.update()

    def head_yaw(self, degrees: float):
        """Turn the head about its own long axis on top of the current frame's pose. Renders re-evaluate the
        action, so while turned the action is detached in memory and the captured pose is held; 0 restores
        the action and the frame. The file is never saved."""
        ad = self.rig.animation_data
        if degrees == 0.0:
            if self._held is not None:
                ad.action = self._held[0]
                self.scene.frame_set(self.scene.frame_current)
                self._held = None
        else:
            if self._held is None:
                pose = {pb.name: pb.matrix_basis.copy() for pb in self.rig.pose.bones}
                self._held = (ad.action if ad else None, pose)
                if ad:
                    ad.action = None
                for pb in self.rig.pose.bones:
                    pb.matrix_basis = pose[pb.name]
            base = self._held[1]["head"]
            self.rig.pose.bones["head"].matrix_basis = base @ Matrix.Rotation(math.radians(degrees), 4, "Y")
        bpy.context.view_layer.update()


def main():
    a = args()
    cfg = json.loads(a.config.read_text())
    t = dict(np.load(a.transfer))
    b = dict(np.load(a.body_npz))
    s = Scene(cfg)
    audit = Audit()
    meta = json.loads(s.body["human_transfer"])
    n_skin = meta["skin_vertices"]
    skin_old = np.where(b["skin"])[0]
    old_to_new = -np.ones(len(b["skin"]), np.int64)
    old_to_new[skin_old] = np.arange(len(skin_old))
    free = t["free"][skin_old]
    key_names = [str(k) for k in t["key_names"]]

    # structure and topology of the reopened file
    _, tris = mesh_arrays(s.body.data)
    nv = len(s.body.data.vertices)
    skin_t = tris[(tris < n_skin).all(1)]
    part_t = tris[(tris >= n_skin).all(1)]
    mixed = len(tris) - len(skin_t) - len(part_t)
    orig_t = old_to_new[b["tris"][b["skin"][b["tris"]].all(1)]]
    me_edges = np.zeros(len(s.body.data.edges) * 2, np.int64)
    s.body.data.edges.foreach_get("vertices", me_edges)
    me_edges = np.sort(me_edges.reshape(-1, 2), 1)
    new_edges = {tuple(e) for e in me_edges[(me_edges < n_skin).all(1)].tolist()}
    oe = b["edges"][b["skin"][b["edges"]].all(1)]
    old_edges = {tuple(e) for e in np.sort(old_to_new[oe], 1).tolist()}
    audit.check("helpers removed (no mask modifier, only skin and donor parts)",
                not any(m.type == "MASK" for m in s.body.modifiers) and nv == n_skin + meta["part_vertices"]
                and n_skin == len(skin_old), vertices=nv, skin=n_skin, parts=meta["part_vertices"])
    audit.check("one armature deformation path", len(s.arm) == 1 and s.arm[0].object == s.rig)
    audit.check("skin topology identical to the input body (same vertices and polygon edges)",
                new_edges == old_edges and len(skin_t) == len(orig_t), edges=len(new_edges),
                triangles=len(skin_t))
    topo = topology_report(skin_t)
    audit.check("skin is one closed surface (no seams or boundary edges)",
                topo["boundary_edges"] == 0 and topo["nonmanifold_edges"] == 0 and mixed == 0,
                **topo, skin_part_bridging_triangles=mixed)
    missing = [k for k in key_names if k not in s.keys]
    audit.check("expression keys present at zero", not missing and all(s.keys[k].value == 0 for k in key_names),
                keys=len(key_names), missing=missing)

    # neutral rest shape
    s.scene.frame_set(1)
    rest = s.evaluate(armature=False)
    expect = b["co"][skin_old] + t["displacement"][skin_old]
    err = np.abs(rest[:n_skin] - expect).max()
    audit.check("neutral rest equals input rest plus fitted displacement", err < 1e-5, max_error_m=float(err))
    orig_rest = b["co"][skin_old]
    region_t = skin_t[free[skin_t].any(1)]
    flips = flipped_triangles(orig_rest, rest[:n_skin], region_t)
    st = edge_stretch(orig_rest, rest[:n_skin], region_t)
    audit.values["rest_edge_stretch"] = {"min": float(st.min()), "p01": float(np.percentile(st, 1)),
                                         "p99": float(np.percentile(st, 99)), "max": float(st.max())}
    audit.check("no folded triangles in the fitted region", flips == 0, flipped=flips,
                triangles=len(region_t), **audit.values["rest_edge_stretch"])
    xi_new = self_intersections(rest[:n_skin], region_t)
    xi_old = self_intersections(orig_rest, region_t)
    audit.check("fit adds no self-intersections in the head region", xi_new <= xi_old,
                intersecting_pairs=xi_new, input_pairs=xi_old)

    # expressions: measured on the rest surface
    mv = {k: {p: [int(old_to_new[i]) for i in v] for p, v in d.items()}
          for k, d in json.loads(str(t["measure_vertices_json"])).items()}
    donor_motion = json.loads(str(t["donor_motion_json"]))
    centres = {k: np.array(v) for k, v in json.loads(str(t["centres_json"])).items()}
    dist = lambda c: np.linalg.norm(rest[:n_skin] - c, axis=1)  # noqa: E731
    regions = {"eye_a": dist(centres["eye_a"]) < 0.016, "eye_b": dist(centres["eye_b"]) < 0.016,
               "mouth": dist(centres["mouth"]) < 0.024}

    def gaps(co):
        g = {k: aperture_mm(co, d["upper"], d["lower"]) for k, d in mv.items()}
        c = mv["mouth"]["corners"]
        g["mouth_width"] = float(np.linalg.norm(co[c[0]] - co[c[1]]) * 1000)
        return g

    neutral = gaps(rest)
    audit.values["neutral_gaps_mm"] = neutral
    eye_parts = _eye_part_vertices(s.body, n_skin)
    eye_sets = {k: eye_parts[np.linalg.norm(rest[eye_parts] - centres[k], axis=1) < 0.03] for k in ("eye_a", "eye_b")}

    def eye_visibility(co):
        return {k[-1]: _eye_visibility(co, skin_t, v) for k, v in eye_sets.items()}

    expr = {"neutral": {"eye_visible_fraction": eye_visibility(rest)}}
    for key in MEASURE_KEYS:
        if key not in s.keys:
            continue
        s.set_keys({key: 1.0})
        co = s.evaluate(armature=False)
        s.set_keys({key: 0.0})
        g = gaps(co)
        delta = co[:n_skin] - rest[:n_skin]
        expr[key] = {
            "gaps_mm": g,
            "closure": {"a": 1 - g["eye_a"] / neutral["eye_a"], "b": 1 - g["eye_b"] / neutral["eye_b"]},
            "lip_gap_change_mm": g["mouth"] - neutral["mouth"],
            "mouth_width_change_mm": g["mouth_width"] - neutral["mouth_width"],
            "region_motion_mm": region_motion(delta, regions),
            "donor_region_motion_mm": donor_motion.get(key),
            "outside_free_motion_mm": float(np.linalg.norm(delta[~free], axis=1).max() * 1000),
            "flipped_triangles": flipped_triangles(rest[:n_skin], co[:n_skin], region_t),
        }
        if key.startswith("eyeBlink"):
            expr[key]["eye_visible_fraction"] = eye_visibility(co)
    audit.values["expressions"] = expr
    sides = {}
    for key in ("eyeBlink_L", "eyeBlink_R"):
        e = expr[key]
        v = blink_verdict(e["closure"], e["eye_visible_fraction"], expr["neutral"]["eye_visible_fraction"])
        mouth = isolation_verdict(e["region_motion_mm"]["mouth"], e["donor_region_motion_mm"]["mouth"])
        sides[key] = v["side"]
        audit.check(f"{key} closes one eye only (lid gap and eyeball visibility) and leaves the mouth",
                    v["passed"] and mouth["passed"] and e["outside_free_motion_mm"] == 0.0, verdict=v,
                    mouth=mouth, gaps_mm=e["gaps_mm"])
    audit.check("left and right blink keys act on different eyes", sides["eyeBlink_L"] != sides["eyeBlink_R"],
                **sides)
    for key, need in (("jawOpen", "lip_gap_change_mm"), ("mouthFunnel", "mouth_width_change_mm")):
        e = expr[key]
        iso = {k: isolation_verdict(e["region_motion_mm"][k], e["donor_region_motion_mm"][k]) for k in ("eye_a", "eye_b")}
        moved = e["lip_gap_change_mm"] >= 5.0 if key == "jawOpen" else e["mouth_width_change_mm"] <= -2.0
        audit.check(f"{key} moves the lips; eye regions move no more than the donor's own",
                    moved and all(x["passed"] for x in iso.values()), lip_gap_change_mm=e["lip_gap_change_mm"],
                    mouth_width_change_mm=e["mouth_width_change_mm"], eyes=iso)

    # body motion: the input rig, action and posed skin outside the fitted region are unchanged
    audit.check("rig action unchanged", action_fingerprint(s.rig) == str(b["action"]),
                action=action_fingerprint(s.rig))
    names = [str(x) for x in b["bone_names"]]
    for frame in (1, 2):
        s.scene.frame_set(frame)
        posed = s.evaluate(armature=True)
        bones = np.array([np.array(s.rig.pose.bones[nm].matrix) for nm in names])
        bone_err = float(np.abs(bones - b[f"bones_f{frame}"]).max())
        out_err = float(np.abs(posed[:n_skin][~free] - b[f"posed_f{frame}"][skin_old][~free]).max())
        audit.check(f"frame {frame} pose identical outside the face region", bone_err < 1e-6 and out_err < 1e-5,
                    bone_matrix_error=bone_err, skin_error_m=out_err)
        if frame == 1:
            posed_f1 = posed
    s.scene.frame_set(1)
    s.head_yaw(cfg["head_yaw_degrees"])
    yawed = s.evaluate(armature=True)
    s.head_yaw(0.0)
    s.scene.frame_set(1)
    stretch = edge_stretch(posed_f1[:n_skin], yawed[:n_skin], skin_t)
    upper_lip = mv["mouth"]["upper"]
    nose = upper_lip[len(upper_lip) // 2]  # the middle of the upper lip margin
    yaw_flip = flipped_triangles(posed_f1[:n_skin], yawed[:n_skin], skin_t)
    audit.check("head yaw turns the head as one continuous surface",
                abs(yawed[nose, 0] - posed_f1[nose, 0]) > 0.02 and yaw_flip == 0 and stretch.max() < 2.0,
                degrees=cfg["head_yaw_degrees"], lip_shift_m=float(yawed[nose, 0] - posed_f1[nose, 0]),
                flipped=yaw_flip, max_edge_stretch=float(stretch.max()))

    renders = render_all(s, cfg, b, a.render_dir)
    passed = all(c["passed"] for c in audit.checks)
    out = {"format": "human-transfer-audit-v1", "file": bpy.data.filepath, "passed": passed,
           "checks": audit.checks, "measurements": _plain(audit.values), "renders": renders}
    a.out.write_text(json.dumps(out, indent=2))
    print(f"AUDIT {'PASSED' if passed else 'FAILED'} {sum(c['passed'] for c in audit.checks)}/{len(audit.checks)}",
          flush=True)


def _eye_part_vertices(body, n_skin):
    me = body.data
    eye_slots = {i for i, m in enumerate(me.materials) if m and m.name == "Transfer eye"}
    verts = set()
    for p in me.polygons:
        if p.material_index in eye_slots:
            verts.update(p.vertices)
    return np.array(sorted(v for v in verts if v >= n_skin), np.int64)


def _eye_visibility(co, skin_t, eye_verts):
    """Fraction of front-facing eyeball vertices with an unobstructed ray to a front camera."""
    if not len(eye_verts):
        return None
    tree = BVHTree.FromPolygons([Vector(v) for v in co[: skin_t.max() + 1]], skin_t.tolist(), all_triangles=True)
    d = Vector((0.0, -1.0, 0.0))
    seen = 0
    for i in eye_verts:
        if tree.ray_cast(Vector(co[i]) + d * 1e-4, d)[0] is None:
            seen += 1
    return seen / len(eye_verts)


def render_all(s, cfg, b, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = s.scene
    br.setup(scene, 720)
    br.clay_materials()
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    box = b["head_box"]
    head = (box[:3] + box[3:]) / 2
    head_h = (box[5] - box[2]) * 1.35
    upper = Vector((0.0, float(head[1]), 1.42))
    shots = []

    def shot(name, frame, target, yaw, height, lens, keys=None, head_yaw=0.0):
        scene.frame_set(frame)
        if head_yaw:
            s.head_yaw(head_yaw)
        if keys:
            s.set_keys(keys)
        br.camera(scene, "TransferReview", target, br.yaw_direction(yaw), br.distance_for(height, lens), lens)
        br.render(scene, out_dir / f"{name}.png")
        if keys:
            s.set_keys({k: 0.0 for k in keys})
        if head_yaw:
            s.head_yaw(0.0)
        shots.append({"name": name, "frame": frame, "camera_yaw": yaw, "keys": keys or {}, "head_yaw": head_yaw})

    hy = cfg["head_yaw_degrees"]
    shot("upper_front", 1, upper, 0, 0.95, 50)
    shot("upper_side", 1, upper, 90, 0.95, 50)
    shot("upper_quarter", 1, upper, 35, 0.95, 50)
    shot("fold_front", 2, upper, 0, 0.95, 50)
    shot("fold_quarter", 2, upper, 35, 0.95, 50)
    shot("head_front", 1, head, 0, head_h, 85)
    shot("head_side", 1, head, 90, head_h, 85)
    shot("head_quarter", 1, head, 35, head_h, 85)
    shot("head_yaw", 1, head, 0, head_h, 85, head_yaw=hy)
    shot("blink_L", 1, head, 0, head_h, 85, {"eyeBlink_L": 1.0})
    shot("blink_R", 1, head, 0, head_h, 85, {"eyeBlink_R": 1.0})
    shot("jaw_open", 1, head, 0, head_h, 85, {"jawOpen": 1.0})
    shot("jaw_open_side", 1, head, 90, head_h, 85, {"jawOpen": 1.0})
    shot("funnel", 1, head, 0, head_h, 85, {"mouthFunnel": 1.0})
    shot("yaw_blink_jaw", 1, head, 0, head_h, 85, {"eyeBlink_L": 1.0, "eyeBlink_R": 1.0, "jawOpen": 0.6},
         head_yaw=hy)
    shot("fold_yaw_blink_jaw", 2, upper, 0, 0.95, 50, {"eyeBlink_L": 1.0, "jawOpen": 0.6}, head_yaw=hy)
    scene.frame_set(1)
    return shots


main()
