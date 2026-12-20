"""Blender stage 1: export arrays and front renders of the body or donor face (reads only; never saves).

blender -b INPUT.blend -P blender_extract.py -- --role body|face --config CFG --out OUT.npz --render-dir DIR
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from human_transfer import blender_render as br  # noqa: E402
from human_transfer.blender_common import action_fingerprint, evaluated_co, group_weights, mesh_arrays  # noqa: E402


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=("body", "face"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--render-dir", type=Path, required=True)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


VIEW_DIRECTIONS = [(-75, 0), (-40, 0), (0, 0), (40, 0), (75, 0), (0, -35), (0, 35)]


def visible_vertices(co, tris, occluder_tris, candidates):
    """Candidates seen unoccluded (and front-facing) from at least one of several directions around the front."""
    import math

    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from human_transfer.geometry import vertex_normals

    allt = np.vstack([tris, occluder_tris])
    bvh = BVHTree.FromPolygons([Vector(v) for v in co], allt.tolist(), all_triangles=True)
    nrm = vertex_normals(co, tris)
    vis = np.zeros(len(co), bool)
    for yaw, pitch in VIEW_DIRECTIONS:
        a, b = math.radians(yaw), math.radians(pitch)
        d = np.array([math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])  # towards the viewer
        for i in np.where(candidates & ~vis & (nrm @ d > 0.1))[0]:
            o = Vector(co[i] + d * 5e-4)
            if bvh.ray_cast(o, Vector(d))[0] is None:
                vis[i] = True
    return vis


def head_box(co, mask):
    lo, hi = co[mask].min(0), co[mask].max(0)
    return np.r_[lo, hi]


def front_camera(scene, box, res, name):
    lo, hi = box[:3], box[3:]
    centre = (lo + hi) / 2
    size = 1.2 * max(hi[0] - lo[0], hi[2] - lo[2])
    br.camera(scene, name, (centre[0], lo[1], centre[2]), (0, 1, 0), 1.0, ortho_scale=size)
    return {"centre": [float(centre[0]), float(lo[1] - 1.0), float(centre[2])], "ortho_scale": float(size),
            "resolution": [res, res]}


def extract_body(cfg, out, render_dir):
    scene = bpy.context.scene
    obj = bpy.data.objects[cfg["body_mesh"]]
    rig = bpy.data.objects[cfg["rig"]]
    if not np.allclose(np.array(obj.matrix_world), np.eye(4), atol=1e-6):
        raise SystemExit("body mesh must have an identity world matrix (apply its transform first)")
    if cfg["skin_group"] not in obj.vertex_groups:
        raise SystemExit(f"body has no skin group {cfg['skin_group']!r}")
    skin = group_weights(obj, [cfg["skin_group"]]) > 0
    fit_w = group_weights(obj, cfg["fit_groups"])
    _, tris = mesh_arrays(obj.data)
    edges = np.zeros(len(obj.data.edges) * 2, np.int64)
    obj.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    arm = [m for m in obj.modifiers if m.type == "ARMATURE"]
    masks = [m for m in obj.modifiers if m.type == "MASK"]
    saved = {m.name: (m.show_viewport, m.show_render) for m in obj.modifiers}
    for m in obj.modifiers:
        m.show_viewport = False
    scene.frame_set(1)
    rest = evaluated_co(obj, bpy.context.evaluated_depsgraph_get())
    for m in arm:
        m.show_viewport = True
    posed = {}
    bones = {}
    for f in (1, 2):
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        posed[f] = evaluated_co(obj, dg)
        bones[f] = np.array([np.array(pb.matrix) for pb in rig.pose.bones])
    scene.frame_set(1)
    for m in obj.modifiers:
        m.show_viewport, m.show_render = saved[m.name]

    det_groups = [g for g in cfg["eye_helper_groups"] if g in obj.vertex_groups]
    eyes = group_weights(obj, det_groups) > 0
    stris = tris[skin[tris].all(1)]
    visible = visible_vertices(rest, stris, tris[eyes[tris].all(1)], skin & (fit_w > 0))
    box = head_box(rest, skin & (fit_w > 0.99))
    res = cfg["render_resolution"]
    br.setup(scene, res)
    br.clay_materials()
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    # detection render: skin plus the body's own eye helpers, so the detector sees eyes
    tmp = obj.vertex_groups.new(name="__human_transfer_detect")
    keep = np.where(skin | eyes)[0].tolist()
    tmp.add(keep, 1.0, "REPLACE")
    for m in masks:
        m.show_render = False
    det = obj.modifiers.new("__human_transfer_detect", "MASK")
    det.vertex_group = tmp.name
    cam = front_camera(scene, box, res, "TransferDetect")
    br.render(scene, render_dir / "body_front.png")
    obj.modifiers.remove(det)
    obj.vertex_groups.remove(tmp)
    for m in obj.modifiers:
        m.show_viewport, m.show_render = saved[m.name]
    # before views of the unmodified input as saved (its own helper masking)
    centre = (box[:3] + box[3:]) / 2
    h = (box[5] - box[2]) * 1.35
    for label, yaw in (("front", 0.0), ("side", 90.0)):
        br.camera(scene, "TransferBefore", centre, br.yaw_direction(yaw), br.distance_for(h, 85.0))
        br.render(scene, render_dir / f"original_head_{label}.png")

    np.savez_compressed(
        out, co=rest, tris=tris, edges=edges, skin=skin, fit_weight=fit_w, visible=visible,
        protected=group_weights(obj, cfg["protect_groups"]) > 0, posed_f1=posed[1], posed_f2=posed[2],
        bones_f1=bones[1], bones_f2=bones[2], bone_names=np.array([pb.name for pb in rig.pose.bones]),
        action=np.array(action_fingerprint(rig)), head_box=box, camera_json=np.array(json.dumps(cam)),
        shape_key_values=np.array([k.value for k in obj.data.shape_keys.key_blocks]) if obj.data.shape_keys
        else np.zeros(0))
    print(f"EXTRACT body vertices {len(rest)} skin {int(skin.sum())} fit {int((skin & (fit_w > 0)).sum())} "
          f"visible {int(visible.sum())} "
          f"action {action_fingerprint(rig)}", flush=True)


def extract_face(cfg, out, render_dir):
    scene = bpy.context.scene
    obj = bpy.data.objects[cfg["face_mesh"]]
    me = obj.data
    if not me.shape_keys:
        raise SystemExit("donor face has no shape keys")
    M = np.array(obj.matrix_world)
    blocks = me.shape_keys.key_blocks
    basis_block = me.shape_keys.reference_key
    n = len(me.vertices)
    basis = np.zeros(n * 3)
    basis_block.data.foreach_get("co", basis)
    basis = basis.reshape(-1, 3)
    names, deltas = [], []
    for kb in blocks:
        if kb == basis_block:
            continue
        if kb.relative_key != basis_block:
            raise SystemExit(f"key {kb.name} is not relative to the basis")
        a = np.zeros(n * 3)
        kb.data.foreach_get("co", a)
        names.append(kb.name)
        deltas.append((a.reshape(-1, 3) - basis) @ M[:3, :3].T)
    _, tris = mesh_arrays(me)
    co = basis @ M[:3, :3].T + M[:3, 3]
    a, b = cfg["donor_fit_range"]
    box = head_box(co, np.isin(np.arange(n), np.arange(a, b + 1)))
    res = cfg["render_resolution"]
    br.setup(scene, res)
    br.clay_materials()
    for k in blocks:
        k.value = 0.0
    cam = front_camera(scene, box, res, "TransferDetect")
    br.render(scene, render_dir / "face_front.png")
    np.savez_compressed(out, co=co, tris=tris, key_names=np.array(names), key_deltas=np.array(deltas, np.float32),
                        camera_json=np.array(json.dumps(cam)))
    print(f"EXTRACT face vertices {n} keys {len(names)}", flush=True)


def main():
    a = args()
    cfg = json.loads(a.config.read_text())
    a.render_dir.mkdir(parents=True, exist_ok=True)
    (extract_body if a.role == "body" else extract_face)(cfg, a.out, a.render_dir)


main()
