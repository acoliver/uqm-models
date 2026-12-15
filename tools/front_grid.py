"""Render a model's orthographic front view with a normalized coordinate grid.

python tools/front_grid.py <blender> <model.glb> <out.png> [--side]

The grid uses the same normalized frame as comm_video.py: x runs 0 -> 1 from the
model's left bounding-box edge to its right edge as seen from the front, z runs
0 -> 1 from its lowest point to its highest. Lines every 0.1 (labelled) and 0.05
(faint). An AI or a person reads positions of eyes, mouth and moving parts off
this image and writes them into anim.json.

--side renders the profile (camera on the model's right, front to the left): the horizontal axis is depth d from the
model's frontmost point in model WIDTHS (comm_video's "d" units, 0 at the front), z as in the front view. Use it for
parts that stick out toward the camera and overlap the body in the front view (the Yehat's beak over its chest).
"""
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

blender, glb, out = sys.argv[1:4]
SIDE = "--side" in sys.argv
RES = 1024
BL = r'''
import bpy, json, sys
import numpy as np
glb, raw, meta = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
pts = []
for o in meshes:
    M = np.array(o.matrix_world)
    co = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3); pts.append(co @ M[:3, :3].T + M[:3, 3])
P = np.concatenate(pts)
lo, hi = P.min(0), P.max(0)
W, H = hi[0] - lo[0], hi[2] - lo[2]
SIDE = %s
D = hi[1] - lo[1]
S = max(D if SIDE else W, H) * 1.12
cx, cz = ((lo[1] + hi[1]) / 2 if SIDE else (lo[0] + hi[0]) / 2), (lo[2] + hi[2]) / 2
cam_d = bpy.data.cameras.new("c"); cam_d.type = "ORTHO"; cam_d.ortho_scale = S
cam = bpy.data.objects.new("c", cam_d); bpy.context.scene.collection.objects.link(cam)
if SIDE:
    cam.location = (hi[0] + 10 * S, cx, cz); cam.rotation_euler = (1.5707963, 0, 1.5707963)
else:
    cam.location = (cx, lo[1] - 10 * S, cz); cam.rotation_euler = (1.5707963, 0, 0)
cam_d.clip_end = 100 * S
sc = bpy.context.scene; sc.camera = cam
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "TEXTURE"
sc.display.shading.show_cavity = True
sc.render.resolution_x = sc.render.resolution_y = %d
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.18, 0.18, 0.2)
sc.render.filepath = raw
bpy.ops.render.render(write_still=True)
json.dump({"lo": lo.tolist(), "hi": hi.tolist(), "S": S, "cx": cx, "cz": cz}, open(meta, "w"))
''' % (SIDE, RES)
with tempfile.TemporaryDirectory() as td:
    script, raw, meta = (os.path.join(td, n) for n in ("g.py", "raw.png", "meta.json"))
    open(script, "w").write(BL)
    subprocess.run([blender, "-b", "-P", script, "--", glb, raw, meta], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = json.load(open(meta))
    im = Image.open(raw).convert("RGB")
lo, hi, S, cx, cz = m["lo"], m["hi"], m["S"], m["cx"], m["cz"]


def px(x_world):
    return (x_world - cx) / S * RES + RES / 2


def pz(z_world):
    return RES / 2 - (z_world - cz) / S * RES


pad = 46
canvas = Image.new("RGB", (RES + 2 * pad, RES + 2 * pad), (24, 24, 28))
canvas.paste(im, (pad, pad))
d = ImageDraw.Draw(canvas, "RGBA")
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
W, H = hi[0] - lo[0], hi[2] - lo[2]
D = hi[1] - lo[1]
for k in range(max(21, int(20 * D / W) + 1 if SIDE else 21)):
    v = k / 20
    major = k % 2 == 0
    col = (255, 220, 0, 150) if major else (255, 220, 0, 55)
    if k <= (20 * D / W if SIDE else 20) + 1e-6:
        x = pad + (px(lo[1] + v * W) if SIDE else px(lo[0] + v * W))
        d.line([(x, pad), (x, pad + RES)], fill=col, width=1)
        if major:
            d.text((x - 12, pad + RES + 6), f"{v:.1f}", fill=(255, 220, 0), font=f)
            d.text((x - 12, 8), f"{v:.1f}", fill=(255, 220, 0), font=f)
    if k <= 20:
        z = pad + pz(lo[2] + v * H)
        d.line([(pad, z), (pad + RES, z)], fill=col, width=1)
        if major:
            d.text((4, z - 9), f"{v:.1f}", fill=(80, 220, 255), font=f)
            d.text((pad + RES + 4, z - 9), f"{v:.1f}", fill=(80, 220, 255), font=f)
canvas.save(out)
print(f"wrote {out}: " + (f"d = depth from the front in model widths (yellow, 0..{D / W:.2f})" if SIDE
      else "x 0..1 = model left..right (yellow)") + ", z 0..1 = bottom..top (cyan)")
