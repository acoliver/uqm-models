"""ICT-FaceKit head (MIT, USC ICT): load the morphable head with identity coefficients, render it for fitting.

The ICT Face Model Light is a light-stage-scan morphable head: one topology (face, head and neck, mouth socket,
gums and tongue, 32 separate teeth, eyeballs with sclera and iris, lacrimal fluid, eye occlusion, lashes), 100
identity principal components (coefficients are standard normal) and 53 ARKit expression shapes split left and
right. A face fitted in that space stays a plausible human face, which warping a CG face toward landmarks did not.

Blender:  blender -b -P ict_head.py -- render <coeffs.json|none> <out_dir>
    builds the head and renders a flat-lit orthographic front and side view plus ict_cam.json, for MediaPipe.
Python:   import ict_head; ict_head.load(model_dir) -> (neutral (N,3), identity deltas (100,N,3), faces, parts)
"""
import json
import os
import sys

import numpy as np

MODEL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "3d", "models", "ICT-FaceKit",
                                     "FaceXModel"))
PARTS = {"face": (0, 9408), "head": (9409, 11247), "socket": (11248, 13293), "eyesock_l": (13294, 13677),
         "eyesock_r": (13678, 14061), "gums": (14062, 17038), "teeth": (17039, 21450),
         "eye_l": (21451, 23020), "eye_r": (23021, 24590), "lacrimal_l": (24591, 24794),
         "lacrimal_r": (24795, 24998), "blend_l": (24999, 25022), "blend_r": (25023, 25046),
         "occl_l": (25047, 25198), "occl_r": (25199, 25350), "lash_l": (25351, 26034), "lash_r": (26035, 26718)}
IRIS = [(22221, 23020), (23791, 24590)]


def read_obj(path, faces=False):
    vs, vts, fs = [], [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif faces and line.startswith("vt "):
                vts.append([float(x) for x in line.split()[1:3]])
            elif faces and line.startswith("f "):
                fs.append([tuple(int(t) - 1 if t else -1 for t in (p.split("/") + ["", ""])[:2])
                           for p in line.split()[1:]])
    if faces:
        return np.array(vs), np.array(vts), fs
    return np.array(vs)


def load(model_dir=MODEL, cache=True):
    npz = os.path.join(model_dir, "..", "..", "ict_cache.npz")
    if cache and os.path.exists(npz):
        d = np.load(npz)
        return d["neutral"], d["ident"]
    neutral = read_obj(os.path.join(model_dir, "generic_neutral_mesh.obj"))
    ident = np.stack([read_obj(os.path.join(model_dir, f"identity{i:03d}.obj")) - neutral for i in range(100)])
    if cache:
        np.savez(npz, neutral=neutral, ident=ident)
    return neutral, ident


def expressions(model_dir=MODEL):
    names = json.load(open(os.path.join(model_dir, "vertex_indices.json")))["expressions"]
    neutral = read_obj(os.path.join(model_dir, "generic_neutral_mesh.obj"))
    return {n: read_obj(os.path.join(model_dir, n + ".obj")) - neutral for n in names}


def shaped(coeffs, model_dir=MODEL):
    neutral, ident = load(model_dir)
    c = np.zeros(100)
    c[:len(coeffs)] = coeffs
    return neutral + np.tensordot(c, ident, axes=1)


# ------------------------------------------------------------------------------------------------- Blender side
def build_object(V, name="ICT.head", parts=("face", "head", "socket", "eyesock_l", "eyesock_r", "gums", "teeth",
                                           "eye_l", "eye_r", "lash_l", "lash_r")):
    """A Blender mesh of the chosen parts with ICT's UVs, in Blender axes (ICT is Y-up, Z toward the viewer, in
    centimetres): Blender x = x, y = -z, z = y, metres."""
    import bpy
    _, vts, fs = read_obj(os.path.join(MODEL, "generic_neutral_mesh.obj"), faces=True)
    keep = np.zeros(len(V), bool)
    for p in parts:
        a, b = PARTS[p]
        keep[a:b + 1] = True
    remap = -np.ones(len(V), int)
    remap[keep] = np.arange(keep.sum())
    P = V[keep] * 0.01
    P = np.c_[P[:, 0], -P[:, 2], P[:, 1]]
    faces, uvs = [], []
    for f in fs:
        if all(keep[v] for v, _ in f):
            faces.append([remap[v] for v, _ in f])
            uvs.append([t for _, t in f])
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.tolist(), [], faces)
    uvl = me.uv_layers.new(name="UVMap")
    k = 0
    for poly, ft in zip(me.polygons, uvs):
        for li, t in zip(poly.loop_indices, ft):
            if t >= 0:
                uvl.data[li].uv = vts[t]
        k += 1
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["ict_index"] = np.where(keep)[0].tolist()
    return ob, remap


def _render(out, coeffs_path):
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    c = json.load(open(coeffs_path))["identity"] if coeffs_path != "none" else []
    V = shaped(c)
    ob, remap = build_object(V, parts=("face", "head", "eye_l", "eye_r", "lash_l", "lash_r"))
    me = ob.data
    # clay skin, white sclera, dark iris so the landmarker sees eyes
    def mat(name, rgb, rough=0.6):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*rgb, 1)
        b.inputs["Roughness"].default_value = rough
        me.materials.append(m)
    mat("skin", (0.62, 0.42, 0.32))
    mat("sclera", (0.85, 0.83, 0.8), 0.2)
    mat("iris", (0.08, 0.1, 0.14), 0.2)
    mat("lash", (0.03, 0.02, 0.015))
    idx = np.array(ob["ict_index"])
    part_of = np.zeros(26719, int)
    a, b = PARTS["eye_l"]
    part_of[a:b + 1] = 1
    a, b = PARTS["eye_r"]
    part_of[a:b + 1] = 1
    for a, b in IRIS:
        part_of[a:b + 1] = 2
    for p in ("lash_l", "lash_r"):
        a, b = PARTS[p]
        part_of[a:b + 1] = 3
    for poly in me.polygons:
        poly.material_index = int(part_of[idx[poly.vertices[0]]])
        poly.use_smooth = True
    sc = bpy.context.scene
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "PNG"
    sc.render.resolution_x = sc.render.resolution_y = 1024
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.5
    sc.collection.objects.link(sun)
    co = np.array([v.co[:] for v in me.vertices])
    lo, hi = co.min(0), co.max(0)
    ctr = Vector(((lo + hi) / 2).tolist())
    size = float(max(hi - lo)) * 1.05
    cams = {}
    import math
    for name, yaw in (("front", 0), ("side", -90)):
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = size
        sc.collection.objects.link(cam)
        y = math.radians(yaw)
        cam.location = ctr + Vector((math.sin(y), -math.cos(y), 0)) * 2
        cam.rotation_euler = (math.radians(90), 0, y)
        sun.rotation_euler = cam.rotation_euler
        sc.camera = cam
        sc.render.filepath = os.path.join(out, f"ict_{name}.png")
        bpy.ops.render.render(write_still=True)
        cams[name] = {"centre": list(ctr), "ortho_scale": size, "res": [1024, 1024], "yaw": yaw}
    json.dump({"cams": cams, "index": [int(x) for x in ob["ict_index"]]}, open(os.path.join(out, "ict_cam.json"), "w"))
    np.save(os.path.join(out, "ict_verts.npy"), co)
    print("ICT_RENDER", out, flush=True)


if __name__ == "__main__" and "--" in sys.argv:
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[0] == "render":
        os.makedirs(a[2], exist_ok=True)
        _render(a[2], a[1])
