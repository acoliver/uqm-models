"""Export the photo-textured ICT head (head.blend from `ict_face.py show --blend`) as a glb that comm_video can drive.

    blender -b head.blend -P ict_export.py -- <out.glb> [--jaw 0.5] [--tex 2048]

- Speech keys under the names comm_video's drive_face uses: the seven MPFB viseme keys, built from ICT's ARKit
  expressions, plus `jawOpen` (scaled by --jaw, since comm_video opens it with loudness and the full ICT jaw reads
  as shouting) and `blink`. The other ARKit keys are dropped to keep the file small.
- Every material (photo skin, photo eyes, mouth socket, gums, teeth) is baked by emission into one texture on a new
  UV layout, so the glb has a single plain textured material (glTF drops the photo-mix node graph).
"""
import os
import sys

import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
OUT = a[0]
JAW = float(a[a.index("--jaw") + 1]) if "--jaw" in a else 0.3
# target sRGB colour (0-255) for the median skin of the baked face; the photo carries its warm light, and the
# scene lights add theirs, so an unbalanced bake renders orange
SKIN = [float(x) for x in a[a.index("--skin") + 1].split(",")] if "--skin" in a else None
TEX = int(a[a.index("--tex") + 1]) if "--tex" in a else 2048

ob = next(o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys)
me = ob.data
kb = me.shape_keys.key_blocks
basis = np.empty(len(me.vertices) * 3)
kb["Basis"].data.foreach_get("co", basis)
basis = basis.reshape(-1, 3)


def delta(name):
    if name not in kb:
        return np.zeros_like(basis)
    c = np.empty(len(me.vertices) * 3)
    kb[name].data.foreach_get("co", c)
    return c.reshape(-1, 3) - basis


def both(name, w):
    return {name + "_L": w, name + "_R": w}


COMBOS = {  # jaw shares kept small: speech opens the mouth a little, and the user found wider reads as shouting
    "aa_ah_ax_01": {"jawOpen": 0.13, **both("mouthLowerDown", 0.2)},
    "ey_eh_uh_04": {"jawOpen": 0.06, **both("mouthStretch", 0.25), **both("mouthSmile", 0.1)},
    "y_iy_ih_ix_06": {"jawOpen": 0.03, **both("mouthStretch", 0.3), **both("mouthSmile", 0.15)},
    "ow_08": {"jawOpen": 0.09, "mouthFunnel": 0.45},
    "w_uw_07": {"jawOpen": 0.06, "mouthPucker": 0.6, "mouthFunnel": 0.2},
    "s_z_15": {"jawOpen": 0.03, **both("mouthStretch", 0.25), **both("mouthUpperUp", 0.15)},
    "p_b_m_21": {"mouthClose": 0.25, **both("mouthPress", 0.5)},
    "jawOpen": {"jawOpen": JAW},
    "blink": {**both("eyeBlink", 1.0), **both("eyeSquint", 0.2)},
}
new = {n: sum(delta(k) * w for k, w in parts.items()) for n, parts in COMBOS.items()}
for k in list(kb)[1:]:
    ob.shape_key_remove(k)
for n, D in new.items():
    sk = ob.shape_key_add(name=n, from_mix=False)
    sk.data.foreach_set("co", (basis + D).ravel())
    sk.value = 0.0
print("ICT_EXPORT keys:", [k.name for k in me.shape_keys.key_blocks], flush=True)

# ---- bake all materials into one texture on a fresh UV layout
bpy.context.view_layer.objects.active = ob
for o in bpy.data.objects:
    o.select_set(o is ob)
bake_uv = me.uv_layers.new(name="bake")
me.uv_layers.active = bake_uv
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.003)
bpy.ops.object.mode_set(mode="OBJECT")
img = bpy.data.images.new("ict_baked", TEX, TEX)
for m in me.materials:
    nt = m.node_tree
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if not bs.inputs["Emission Color"].links:
        bs.inputs["Emission Color"].default_value = bs.inputs["Base Color"].default_value
    bs.inputs["Emission Strength"].default_value = 1.0
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img
    for n in nt.nodes:
        n.select = False
    tn.select = True
    nt.nodes.active = tn
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 4
sc.render.bake.margin = 8
bpy.ops.object.bake(type="EMIT")
if SKIN:
    px = np.empty(TEX * TEX * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    rgb = px[:, :3]
    skinlike = (rgb[:, 0] > 0.25) & (rgb[:, 0] > rgb[:, 1]) & (rgb[:, 1] > rgb[:, 2]) & (px[:, 3] > 0.5)
    med = np.median(rgb[skinlike], axis=0)
    gain = (np.array(SKIN) / 255.0) / np.maximum(med, 1e-3)
    # full gain on skin tones, fading out toward neutral and dark pixels (teeth, eyes, mouth stay as they are)
    sat = np.clip((rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-3) * 2.0, 0, 1)[:, None]
    rgb[:] = np.clip(rgb * (1 + (gain - 1) * sat), 0, 1)
    img.pixels.foreach_set(px.ravel())
    print("ICT_EXPORT skin median %s -> %s (gain %s)" % (np.round(med * 255).astype(int), SKIN, np.round(gain, 2)),
          flush=True)
path = os.path.splitext(OUT)[0] + "_tex.png"
img.filepath_raw = path
img.file_format = "PNG"
img.save()
print("ICT_EXPORT baked", path, flush=True)

# ---- one plain material
mat = bpy.data.materials.new("head")
mat.use_nodes = True
nt = mat.node_tree
bs = nt.nodes["Principled BSDF"]
bs.inputs["Roughness"].default_value = 0.55
tn = nt.nodes.new("ShaderNodeTexImage")
tn.image = img
uvn = nt.nodes.new("ShaderNodeUVMap")
uvn.uv_map = "bake"
nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
nt.links.new(tn.outputs["Color"], bs.inputs["Base Color"])
me.materials.clear()
me.materials.append(mat)
for p in me.polygons:
    p.material_index = 0
print("ICT_EXPORT uv layers:", [u.name for u in me.uv_layers], flush=True)
for name in [u.name for u in me.uv_layers if u.name != "bake"]:
    me.uv_layers.remove(me.uv_layers[name])
bake_uv = me.uv_layers[0]
bake_uv.active = True
bake_uv.active_render = True
for o in bpy.data.objects:
    o.select_set(o is ob)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_morph=True,
                          export_morph_normal=False, export_apply=False)
print("ICT_EXPORT wrote", OUT, os.path.getsize(OUT) // 1024, "KiB", flush=True)
