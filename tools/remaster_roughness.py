"""Rebuild a model's roughness map from surface detail, with glossy eyes.

python tools/remaster_roughness.py <textured.glb> <eyes.json|-> <key> <profile> <out.glb>

Profiles: urquan, pet, wet, skin, fur, hard. Pass - for the eyes file to skip eyes.

The first bake made raised, bright detail glossier, which left the bumpy chitin
looking wet. This version measures how textured each part of the base colour is
(local energy of the high-pass luminance) and makes textured areas rough,
smooth skin moderately rough, and the eyes glossy. The eyes come from
eyes.json (centres and radii in glTF mesh coordinates, +z = front): triangles
inside an eye are rasterised into UV space to build an eye mask, which is also
saved next to the output as <out stem>_eyemask.png for engines that want to
drive wetness or blinks from it.

Writes <out.glb> (same mesh, new metallicRoughness texture) plus
<out stem>_roughness.png and <out stem>_eyemask.png.
"""
import json
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter

glb, eyes_path, key, profile, out_glb = sys.argv[1:6]
PROFILES = {
    # smooth -> textured roughness, eye roughness
    "urquan": (0.45, 0.88, 0.06),
    "pet": (0.72, 0.90, 0.30),
    "wet": (0.35, 0.80, 0.06),  # slimy or glossy skin, molluscs, amphibians
    "skin": (0.55, 0.88, 0.10),  # dry skin, hide, chitin
    "fur": (0.80, 0.95, 0.08),  # fur, feathers, fabric
    "hard": (0.30, 0.60, 0.10),  # machines, crystal, armour
}
r_smooth, r_textured, r_eye = PROFILES[profile]

mesh = trimesh.load(glb, force="mesh")
mat = mesh.visual.material
base = np.asarray(mat.baseColorTexture.convert("RGB")).astype(np.float32) / 255
T = base.shape[0]

# Texturedness: local energy of the high-pass luminance, normalised to 0..1.
lum = base @ np.array([0.299, 0.587, 0.114], np.float32)
height = lum - gaussian_filter(lum, 3)
energy = np.sqrt(gaussian_filter(height**2, 5))
lo, hi = np.percentile(energy, [10, 90])
detail = np.clip((energy - lo) / max(hi - lo, 1e-6), 0, 1)
rough = r_smooth + (r_textured - r_smooth) * detail

# Eye mask in UV space from triangles whose vertices all sit inside an eye.
V, F, UV = mesh.vertices, mesh.faces, mesh.visual.uv
inside = np.zeros(len(V), bool)
eyes = json.load(open(eyes_path)).get(key, []) if eyes_path != "-" else []
for e in eyes:
    cx, cy, cz = e["center"]
    rx, ry = e["radius"], e.get("radius_y", e["radius"])
    ell = ((V[:, 0] - cx) / rx) ** 2 + ((V[:, 1] - cy) / ry) ** 2
    inside |= (ell <= 1.0) & (V[:, 2] > cz - 0.6 * rx)
tri = F[inside[F].all(axis=1)]
mask_img = Image.new("L", (T, T), 0)
draw = ImageDraw.Draw(mask_img)
for f in tri:
    pts = [(UV[i, 0] * (T - 1), (1 - UV[i, 1]) * (T - 1)) for i in f]
    draw.polygon(pts, fill=255)
mask = binary_dilation(np.asarray(mask_img) > 0, iterations=2)
soft = gaussian_filter(mask.astype(np.float32), 1.5)
rough = rough * (1 - soft) + r_eye * soft
print(f"{key}: eye triangles {len(tri)}, eye texels {mask.mean():.4f}, "
      f"roughness mean {rough.mean():.2f} (min {rough.min():.2f}, max {rough.max():.2f})")

mr = np.stack([np.zeros_like(rough), rough, np.zeros_like(rough)], axis=2)
mr_img = Image.fromarray((np.clip(mr, 0, 1) * 255).astype(np.uint8))
stem = out_glb.rsplit(".", 1)[0]
mr_img.save(stem + "_roughness.png")
Image.fromarray((soft * 255).astype(np.uint8)).save(stem + "_eyemask.png")
mat.metallicRoughnessTexture = mr_img
mat.metallicFactor, mat.roughnessFactor = 1.0, 1.0
mesh.export(out_glb, include_normals=True)
print("saved", out_glb)
