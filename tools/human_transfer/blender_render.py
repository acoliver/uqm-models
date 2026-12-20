"""Grey-clay Workbench rendering shared by the extraction and audit stages (runs inside Blender)."""
from __future__ import annotations

import math

import bpy
from mathutils import Vector

CLAY = (0.62, 0.62, 0.62, 1.0)
PART_COLOURS = {"Transfer eye": (0.86, 0.86, 0.84, 1.0), "Transfer mouth": (0.78, 0.74, 0.72, 1.0)}


def setup(scene, resolution: int, textured: bool = False, aspect: float = 1.0) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = int(resolution * aspect)
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "TEXTURE" if textured else "MATERIAL"
    sh.show_cavity = not textured
    sh.cavity_type = "BOTH"
    sh.show_specular_highlight = False
    sh.show_shadows = False
    scene.display.render_aa = "8"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("human_transfer_world")
    scene.world.color = (0.80, 0.80, 0.80)
    scene.view_settings.view_transform = "Standard"


def clay_materials() -> None:
    """In-memory display colours only; the audit never saves the file it renders."""
    for mat in bpy.data.materials:
        mat.diffuse_color = PART_COLOURS.get(mat.name, CLAY)
        mat.roughness = 0.9
        mat.metallic = 0.0


def camera(scene, name: str, target, direction, distance: float, lens: float = 85.0, ortho_scale=None):
    """Camera at target - direction * distance looking along `direction` (Z up)."""
    cam_data = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    cam = bpy.data.objects.get(name) or bpy.data.objects.new(name, cam_data)
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    d = Vector(direction).normalized()
    cam.location = Vector(target) - d * distance
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = "PERSP"
        cam_data.lens = lens
        cam_data.sensor_fit = "AUTO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 20.0
    scene.camera = cam
    return cam


def yaw_direction(degrees: float):
    """Viewing direction for a camera orbiting a -Y-facing subject: 0 = front, 90 = from subject's left (+X)."""
    a = math.radians(degrees)
    return (-math.sin(a), math.cos(a), 0.0)


def distance_for(height: float, lens: float, sensor: float = 36.0) -> float:
    return (height / 2) / math.tan(math.atan(sensor / 2 / lens))


def render(scene, path) -> None:
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
