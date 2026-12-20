"""Prepare a generated ICT face as an appendable Blender collection and render validation views.

Run with Blender: blender -b SOURCE.blend --python prepare_scene.py -- OUTPUT.blend RENDER_DIR
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import bpy
from mathutils import Vector


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    out_blend, render_dir = map(os.path.abspath, args[:2])
    os.makedirs(render_dir, exist_ok=True)
    mesh = next((obj for obj in bpy.data.objects if obj.type == "MESH" and obj.data.shape_keys), None)
    if mesh is None:
        raise RuntimeError("generated ICT face with expression shape keys was not found")
    required = {"Basis", "eyeBlink_L", "eyeBlink_R", "jawOpen", "mouthClose", "mouthSmile_L", "mouthSmile_R",
                "mouthFunnel", "mouthPucker"}
    keys = {key.name for key in mesh.data.shape_keys.key_blocks}
    missing = required - keys
    if missing:
        raise RuntimeError(f"face lacks required articulation channels: {sorted(missing)}")
    root_collection = bpy.data.collections.new("HUMAN_FACE")
    bpy.context.scene.collection.children.link(root_collection)
    root = bpy.data.objects.new("HumanFaceRoot", None)
    root.empty_display_type = "PLAIN_AXES"
    root_collection.objects.link(root)
    for obj in list(bpy.context.scene.objects):
        if obj == root:
            continue
        if obj.type == "CAMERA" or obj.type == "LIGHT":
            continue
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)
        root_collection.objects.link(obj)
        world = obj.matrix_world.copy()
        obj.parent = root
        obj.matrix_world = world
    coords = [root.matrix_world.inverted() @ mesh.matrix_world @ vertex.co for vertex in mesh.data.vertices]
    lo = Vector(tuple(min(p[i] for p in coords) for i in range(3)))
    hi = Vector(tuple(max(p[i] for p in coords) for i in range(3)))
    index = list(mesh.get("ict_index", []))
    positions = {int(ict): coords[i] for i, ict in enumerate(index)}
    import ict_head
    anchors = {}
    for side, part in (("L", "eye_l"), ("R", "eye_r")):
        a, b = ict_head.PARTS[part]
        eye = [positions[i] for i in range(a, b + 1) if i in positions]
        center = sum(eye, Vector()) / max(1, len(eye))
        anchor = bpy.data.objects.new(f"EyeAnchor_{side}", None)
        anchor.empty_display_type = "SPHERE"
        anchor.empty_display_size = 0.004
        anchor.location = center
        root_collection.objects.link(anchor)
        anchor.parent = root
        anchors[f"eye_{side}"] = list(center)
    neck = Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z + 0.018))
    neck_anchor = bpy.data.objects.new("NeckAttach", None)
    neck_anchor.empty_display_type = "CIRCLE"
    neck_anchor.empty_display_size = 0.025
    neck_anchor.location = neck
    root_collection.objects.link(neck_anchor)
    neck_anchor.parent = root
    anchors["neck_attach_estimated"] = list(neck)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 720
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.render.film_transparent = False
    scene.world.color = (0.14, 0.14, 0.16)
    face_coords = [p for p in coords if p.z >= lo.z]
    center = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2))
    if mesh.data.shape_keys:
        center.z = (lo.z + hi.z) * 0.50
    photo_weight = mesh.data.attributes.get("photo_w")
    if photo_weight is not None:
        for vertex, item in zip(mesh.data.vertices, photo_weight.data):
            facing = max(0.0, -vertex.normal.y)
            fade = max(0.0, min(1.0, (facing - 0.12) / 0.48))
            item.value *= fade * fade * (3.0 - 2.0 * fade)
    for image in bpy.data.images:
        if image.source == "FILE":
            image.pack()
    camera = next((obj for obj in bpy.data.objects if obj.type == "CAMERA"), None)
    if camera is None:
        camera_data = bpy.data.cameras.new("HumanFaceCamera")
        camera = bpy.data.objects.new("HumanFaceCamera", camera_data)
        scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(hi.x - lo.x, hi.z - lo.z) * 1.25
    scene.camera = camera
    for name, loc, yaw in (("front", (0, -0.85, center.z), 0),
                           ("quarter", (0.49, -0.70, center.z), 35),
                           ("profile", (-0.85, 0, center.z), -90)):
        camera.location = loc
        direction = Vector(center) - camera.location
        camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(render_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True)
    block = mesh.data.shape_keys.key_blocks
    motions = {
        "neutral": {}, "blink_L": {"eyeBlink_L": 1.0}, "blink_R": {"eyeBlink_R": 1.0},
        "jaw_open": {"jawOpen": 0.45}, "lip_seal": {"mouthClose": 0.65},
        "smile": {"mouthSmile_L": 0.35, "mouthSmile_R": 0.35},
        "viseme_EE": {"mouthStretch_L": 0.25, "mouthStretch_R": 0.25, "jawOpen": 0.12},
        "viseme_OH": {"mouthFunnel": 0.55, "jawOpen": 0.18},
    }
    for label, values in motions.items():
        for key in block:
            key.value = 0.0
        for key, value in values.items():
            block[key].value = value
        camera.location = (0, -0.85, center.z)
        camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(render_dir, f"motion_{label}.png")
        bpy.ops.render.render(write_still=True)
    for key in block:
        key.value = 0.0
    clay = bpy.data.materials.new("FaceClayReview")
    clay.diffuse_color = (0.48, 0.48, 0.48, 1.0)
    original_materials = {obj: list(obj.data.materials) for obj in bpy.data.objects if obj.type == "MESH"}
    for obj in original_materials:
        obj.data.materials.clear()
        obj.data.materials.append(clay)
    clay_views = (("clay_front", (0, -0.85, center.z)),
                  ("clay_quarter", (0.49, -0.70, center.z)),
                  ("clay_profile", (-0.85, 0, center.z)))
    for label, location in clay_views:
        camera.location = location
        camera.rotation_euler = (Vector(center) - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = os.path.join(render_dir, f"{label}.png")
        bpy.ops.render.render(write_still=True)
    for obj, materials in original_materials.items():
        obj.data.materials.clear()
        for material in materials:
            obj.data.materials.append(material)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    validation = {"blend": out_blend, "root": "HumanFaceRoot", "collection": "HUMAN_FACE",
                  "axis": {"up": "+Z", "forward": "-Y", "units": "metres"},
                  "shape_key_count": len(block) - 1, "required_channels": sorted(required),
                  "anchors_head_space_m": anchors,
                  "bounds_head_space_m": {"min": list(lo), "max": list(hi)},
                  "individual_blinks": True, "jaw_open": True, "lip_seal_channel": True,
                  "expressions_and_visemes": sorted(motions), "renders": sorted(os.listdir(render_dir))}
    Path = __import__("pathlib").Path
    Path(os.path.join(os.path.dirname(out_blend), "scene_validation.json")).write_text(json.dumps(validation, indent=2) + "\n")


main()
