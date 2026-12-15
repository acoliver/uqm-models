"""Front-project the concept image onto an untextured mesh as a UV texture.

The shape model reconstructs the object in the input image's frame, so a planar
projection along the depth axis lines the painting up with the geometry. The
axis mapping is chosen automatically by comparing the mesh silhouette with the
input alpha mask.

Usage: project_texture.py <mesh.glb> <input_rgba.png> <out.glb>
"""
import itertools
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw

mesh_path, rgba_path, out_path = sys.argv[1:4]
mesh = trimesh.load(mesh_path, force="mesh")
rgba = Image.open(rgba_path).convert("RGBA")
alpha = np.asarray(rgba)[:, :, 3] > 127
ys, xs = np.nonzero(alpha)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
crop = rgba.crop((x0, y0, x1 + 1, y1 + 1))
mask = alpha[y0 : y1 + 1, x0 : x1 + 1]
H, W = mask.shape

V = mesh.vertices
S = 160  # silhouette comparison resolution


def silhouette(u, v):
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    pu = (u - u.min()) / np.ptp(u) * (S - 1)
    pv = (v - v.min()) / np.ptp(v) * (S - 1)
    for f in mesh.faces[:: max(1, len(mesh.faces) // 60000)]:
        d.polygon([(pu[i], pv[i]) for i in f], fill=255)
    return np.asarray(img) > 0


ref = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((S, S))) > 127
best = None
for ua, va in itertools.permutations(range(3), 2):
    for su, sv in itertools.product((1, -1), repeat=2):
        u, v = su * V[:, ua], sv * V[:, va]
        sil = silhouette(u, v)
        iou = (sil & ref).sum() / (sil | ref).sum()
        if best is None or iou > best[0]:
            best = (iou, ua, va, su, sv)
iou, ua, va, su, sv = best
print(f"projection axes u={'-' if su < 0 else '+'}{'xyz'[ua]} v={'-' if sv < 0 else '+'}{'xyz'[va]} IoU={iou:.3f}")

from PIL import ImageFilter  # noqa: E402
from scipy.ndimage import binary_dilation, distance_transform_edt, maximum_filter  # noqa: E402

u, v = su * V[:, ua], sv * V[:, va]
# Normalised image-space coordinates: col in [0,1] left->right, row in [0,1] top->bottom.
col = (u - u.min()) / np.ptp(u)
row = (v - v.min()) / np.ptp(v)

# Front visibility: vertices near the front-most depth at their image position.
# glTF +Z faces the camera for Hunyuan3D output.
wa = 3 - ua - va
depth = V[:, wa]
R = 384
pc = np.clip((col * (R - 1)).astype(int), 0, R - 1)
pr = np.clip((row * (R - 1)).astype(int), 0, R - 1)
front = np.full((R, R), -np.inf)
np.maximum.at(front, (pr, pc), depth)
front = maximum_filter(front, size=3)
visible = depth >= front[pr, pc] - 0.03 * np.ptp(depth)
print(f"front-visible vertices: {visible.sum()} / {len(V)}")

# Refine the bbox fit with a small scale/offset search so the visible surface
# lines up with the painted silhouette (mesh extents differ slightly from the image).
G = 220
gh = max(1, int(G * H / W))
mask_lo = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((G, gh))) > 127


def score(p):
    sx, sy, ox, oy = p
    c = (col[visible] - 0.5) * sx + 0.5 + ox
    r = (row[visible] - 0.5) * sy + 0.5 + oy
    grid = np.zeros((gh, G), bool)
    ok = (c >= 0) & (c < 1) & (r >= 0) & (r < 1)
    grid[(r[ok] * gh).astype(int), (c[ok] * G).astype(int)] = True
    grid = binary_dilation(grid, iterations=2)
    return (grid & mask_lo).sum() / (grid | mask_lo).sum()


p = [1.0, 1.0, 0.0, 0.0]
best_s = score(p)
for step in (0.04, 0.02, 0.01, 0.005):
    improved = True
    while improved:
        improved = False
        for i in range(4):
            for d in (step, -step):
                q = list(p)
                q[i] += d
                s = score(q)
                if s > best_s:
                    p, best_s, improved = q, s, True
print(f"refined fit scale=({p[0]:.3f},{p[1]:.3f}) offset=({p[2]:+.3f},{p[3]:+.3f}) IoU={best_s:.3f}")
col = (col - 0.5) * p[0] + 0.5 + p[2]
row = (row - 0.5) * p[1] + 0.5 + p[3]

# Snap any sample that lands off the creature to the nearest painted pixel.
_, (near_r, near_c) = distance_transform_edt(~mask, return_indices=True)
ic = np.clip(np.rint(col * (W - 1)).astype(int), 0, W - 1)
ir = np.clip(np.rint(row * (H - 1)).astype(int), 0, H - 1)
off = ~mask[ir, ic]
print(f"snapped off-silhouette samples: {off.sum()}")
col[off] = near_c[ir[off], ic[off]] / (W - 1)
row[off] = near_r[ir[off], ic[off]] / (H - 1)

# Texture atlas: left half = sharp painting (front-visible surfaces), right half =
# heavily blurred painting (hidden surfaces get regional colour without eye detail).
rgb = np.asarray(crop.convert("RGB"))
filled = rgb[near_r, near_c]  # extend edge colours outward instead of white/brown
sharp = Image.fromarray(filled)
blurred = sharp.filter(ImageFilter.GaussianBlur(radius=0.06 * W))
atlas = Image.new("RGB", (2 * W, H))
atlas.paste(sharp, (0, 0))
atlas.paste(blurred, (W, 0))

# Classify per face so no triangle straddles both atlas halves, then give every
# face its own corners (keeping the original smooth normals).
F = mesh.faces
face_front = visible[F].sum(axis=1) >= 2
corner = F.reshape(-1)
corner_front = np.repeat(face_front, 3)
atlas_u = np.where(corner_front, col[corner] * 0.5, 0.5 + col[corner] * 0.5)
atlas_u = np.clip(atlas_u, np.where(corner_front, 0.0, 0.5) + 1e-4, np.where(corner_front, 0.5, 1.0) - 1e-4)
uv = np.stack([atlas_u, 1.0 - row[corner]], axis=1)  # glTF/OpenGL UV: v up

normals = mesh.vertex_normals[corner]
split = trimesh.Trimesh(
    vertices=V[corner], faces=np.arange(len(corner)).reshape(-1, 3), vertex_normals=normals, process=False
)
material = trimesh.visual.material.PBRMaterial(
    baseColorTexture=atlas, roughnessFactor=0.35, metallicFactor=0.0
)
split.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
split.export(out_path, include_normals=True)
print(f"saved {out_path}")
