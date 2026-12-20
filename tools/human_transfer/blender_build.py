"""Blender stage 3: write the fitted face into a copy of the body scene.

blender -b Body.blend -P blender_build.py -- --config CFG --transfer transfer.npz --out Human.blend [...]

The body mesh keeps its skin topology, vertex order, weights, modifiers and rig action. Hidden helper geometry
(vertices outside the skin group) is deleted together with the mask that hid it; rest positions in the face
region move by the fitted displacement on every shape-key block; donor expression keys are added at zero; the
donor eyes, teeth and gums are joined as loose parts weighted to the head. The input file is never saved.
"""
import argparse
import json
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--body-sha256", default="")
    p.add_argument("--face-sha256", default="")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def skin_mask(obj, group):
    gi = obj.vertex_groups[group].index
    m = np.zeros(len(obj.data.vertices), bool)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == gi and g.weight > 0:
                m[v.index] = True
    return m


def delete_helpers(obj, skin):
    """Delete non-skin vertices, then restore every key block from saved arrays: bmesh round trips can
    propagate a basis/vertex offset into the keys, so the saved data is the authority."""
    me = obj.data
    n0 = len(me.vertices)
    saved = {kb.name: get_block(kb, n0)[skin] for kb in me.shape_keys.key_blocks}
    before = np.zeros(n0 * 3)
    me.vertices.foreach_get("co", before)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.where(~skin)[0]], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    if len(me.vertices) != int(skin.sum()):
        raise SystemExit("helper deletion removed skin vertices")
    for kb in me.shape_keys.key_blocks:
        set_block(kb, saved[kb.name])
    me.vertices.foreach_set("co", before.reshape(-1, 3)[skin].ravel())
    me.update()
    for kb in me.shape_keys.key_blocks:
        if np.abs(get_block(kb, len(me.vertices)) - saved[kb.name]).max() > 0:
            raise SystemExit(f"shape key {kb.name} changed during helper deletion")


def drop_empty_groups(obj, rig):
    used = set()
    for v in obj.data.vertices:
        for g in v.groups:
            if g.weight > 0:
                used.add(g.group)
    bones = {b.name for b in rig.data.bones}
    for vg in list(obj.vertex_groups):
        if vg.index not in used and vg.name not in bones:
            obj.vertex_groups.remove(vg)


def set_block(kb, arr):
    kb.data.foreach_set("co", np.ascontiguousarray(arr, np.float32).ravel())


def get_block(kb, n):
    a = np.zeros(n * 3, np.float32)
    kb.data.foreach_get("co", a)
    return a.reshape(-1, 3)


def part_material(name, colour):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = colour
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = colour
        bsdf.inputs["Roughness"].default_value = 0.6
    return mat


def build_parts(body, rig, data, cfg, key_names):
    co = data["part_co"].astype(float)
    tris = data["part_tris"].astype(int)
    me = bpy.data.meshes.new("Human.face_parts")
    me.from_pydata(co.tolist(), [], tris.tolist())
    me.update()
    eye_mat = part_material("Transfer eye", (0.86, 0.86, 0.84, 1.0))
    mouth_mat = part_material("Transfer mouth", (0.78, 0.74, 0.72, 1.0))
    me.materials.append(eye_mat)
    me.materials.append(mouth_mat)
    is_eye = data["part_is_eye"].astype(bool)
    me.polygons.foreach_set("material_index", np.where(is_eye[tris[:, 0]], 0, 1).astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
    obj = bpy.data.objects.new("Human.face_parts", me)
    for coll in body.users_collection:
        coll.objects.link(obj)
    obj.matrix_world = body.matrix_world.copy()
    vg = obj.vertex_groups.new(name=cfg["part_group"])
    vg.add(list(range(len(co))), 1.0, "REPLACE")
    obj.shape_key_add(name="Basis", from_mix=False)
    deltas = data["part_key_deltas"]
    for k, name in enumerate(key_names):
        kb = obj.shape_key_add(name=name, from_mix=False)
        set_block(kb, co + deltas[k])
    return obj


def main():
    a = args()
    cfg = json.loads(a.config.read_text())
    data = dict(np.load(a.transfer))
    body = bpy.data.objects[cfg["body_mesh"]]
    rig = bpy.data.objects[cfg["rig"]]
    me = body.data
    skin = skin_mask(body, cfg["skin_group"])
    n_full = len(me.vertices)
    if data["displacement"].shape[0] != n_full:
        raise SystemExit("transfer arrays do not match the body vertex count")
    masks = [m for m in body.modifiers if m.type == "MASK" and m.vertex_group == cfg["skin_group"]]
    delete_helpers(body, skin)
    for m in masks:
        body.modifiers.remove(m)
    drop_empty_groups(body, rig)

    n = len(me.vertices)
    disp = data["displacement"][skin].astype(np.float32)
    for kb in me.shape_keys.key_blocks:
        set_block(kb, get_block(kb, n) + disp)
    basis = get_block(me.shape_keys.reference_key, n)
    me.vertices.foreach_set("co", basis.ravel())
    key_names = [str(x) for x in data["key_names"]]
    existing = {kb.name for kb in me.shape_keys.key_blocks}
    clash = existing & set(key_names)
    if clash:
        raise SystemExit(f"body already has keys named {sorted(clash)}")
    deltas = data["key_deltas"][:, skin]
    for k, name in enumerate(key_names):
        kb = body.shape_key_add(name=name, from_mix=False)
        kb.relative_key = me.shape_keys.reference_key
        set_block(kb, basis + deltas[k])
        kb.value = 0.0
        kb.slider_min, kb.slider_max = 0.0, 1.0

    parts = build_parts(body, rig, data, cfg, key_names)
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    body.select_set(True)
    parts.select_set(True)
    bpy.context.view_layer.objects.active = body
    with bpy.context.temp_override(active_object=body, object=body,
                                   selected_editable_objects=[body, parts], selected_objects=[body, parts]):
        bpy.ops.object.join()
    if len(body.data.vertices) != n + len(data["part_co"]):
        raise SystemExit("joining the donor parts changed the expected vertex count")
    body.select_set(False)

    body["human_transfer"] = json.dumps({
        "format": "human-transfer-v1",
        "skin_vertices": int(n),
        "part_vertices": int(len(data["part_co"])),
        "keys": key_names,
        "inputs_sha256": {"body": a.body_sha256, "face": a.face_sha256},
        "note": "skin vertices 0..skin_vertices-1 keep the input body order; parts follow",
    })
    bpy.context.scene.frame_set(1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out), check_existing=False, copy=False)
    print(f"BUILD saved {a.out} skin {n} parts {len(data['part_co'])} keys {len(key_names)}", flush=True)


main()
