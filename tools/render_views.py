"""Headless Blender preview renderer.

blender -b -P render_views.py -- <model.glb> <out_prefix> <clay|tex> <yaw,yaw,...> [res] [samples] [bg]
Yaw is degrees around the vertical axis; 0 looks at the model from Blender -Y
(glTF +Z, the shape model's front). bg: studio (gray) or space (dark nebula red).
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
model, prefix, mode, yaws = argv[0], argv[1], argv[2], [float(a) for a in argv[3].split(",")]
res = int(argv[4]) if len(argv) > 4 else 1024
samples = int(argv[5]) if len(argv) > 5 else 64
bg = argv[6] if len(argv) > 6 else "studio"
elev_deg = float(argv[7]) if len(argv) > 7 else 8.0

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=model)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]

# Normalize: center at origin, fit into a 2-unit box.
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center, size = (lo + hi) / 2, max(hi - lo)
root = bpy.data.objects.new("root", None)
bpy.context.scene.collection.objects.link(root)
for o in meshes:
    if o.parent is None:
        o.parent = root
root.location = -center * (2.0 / size)
root.scale = (2.0 / size,) * 3
for o in meshes:
    for p in o.data.polygons:
        p.use_smooth = True

for o in meshes:
    if mode == "clay":
        mat = bpy.data.materials.new("clay")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.62, 0.6, 0.57, 1)
        bsdf.inputs["Roughness"].default_value = 0.55
        o.data.materials.clear()
        o.data.materials.append(mat)
    else:
        for slot in o.material_slots:
            nt = slot.material.node_tree
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            # Keep the model's own roughness map (remaster_roughness.py); a blanket clear
            # coat made every surface look lacquered.
            if not bsdf.inputs["Roughness"].links:
                bsdf.inputs["Roughness"].default_value = 0.5
            bsdf.inputs["Coat Weight"].default_value = 0.0
            bsdf.inputs["Subsurface Weight"].default_value = 0.06
            bsdf.inputs["Subsurface Radius"].default_value = (0.4, 0.2, 0.3)
            bsdf.inputs["Subsurface Scale"].default_value = 0.05

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.render.resolution_x = res
scene.render.resolution_y = int(res * 0.75)
scene.render.film_transparent = False
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"

world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = {
    "studio": (0.18, 0.18, 0.2, 1),
    "space": (0.03, 0.006, 0.004, 1),
    "dark": (0.012, 0.014, 0.017, 1),
}[bg]
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0 if bg == "studio" else 0.6
scene.world = world


def light(name, kind, energy, loc, color=(1, 1, 1), size=3.0):
    data = bpy.data.lights.new(name, kind)
    data.energy, data.color = energy, color
    if kind == "AREA":
        data.size = size
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    obj.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(obj)
    return obj


rig = bpy.data.objects.new("rig", None)
scene.collection.objects.link(rig)
for lt in (
    light("key", "AREA", 550, (-3.5, -4.5, 3.5)),
    light("fill", "AREA", 160, (4.5, -3.5, 0.5), (0.85, 0.9, 1.0)),
    light("rim", "AREA", 700, (2.5, 4.5, 3.0), {"space": (1.0, 0.55, 0.9), "dark": (0.7, 0.85, 1.0)}.get(bg, (1, 1, 1))),
):
    lt.parent = rig

cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 60
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

for yaw in yaws:
    a = math.radians(yaw)
    dist, elev = 5.2, math.radians(elev_deg)
    cam.location = (
        math.sin(a) * dist * math.cos(elev),
        -math.cos(a) * dist * math.cos(elev),
        dist * math.sin(elev),
    )
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    rig.rotation_euler = (0, 0, a)  # lights follow the camera so every view is lit alike
    tag = f"_e{int(elev_deg)}" if len(argv) > 7 else ""
    scene.render.filepath = f"{prefix}_{mode}_{int(yaw):03d}{tag}.png"
    bpy.ops.render.render(write_still=True)
    print("WROTE", scene.render.filepath, flush=True)
