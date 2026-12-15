"""Bake a UV texture for a mesh from several orthographic reference views.

Usage: project_texture_mv.py <mesh.glb> <rgba_prefix> <out.glb> [tex_res]

<rgba_prefix>_{front,left,back,right}_rgba.png are background-removed views
(as written by gen_shape_mv.py). Steps:
  1. xatlas UV unwrap.
  2. Rasterise every triangle into UV space to get a 3D position and smooth
     normal per texel.
  3. For each view: fit the mesh silhouette to the view's alpha mask, build a
     depth map for occlusion, and sample colour for texels that face that view
     and are not hidden.
  4. Blend views by (normal . view_dir)^4, fill gaps, pad chart borders.
  5. Derive a detail normal map and a roughness map from the colour's
     high-frequency luminance, and export a glTF with all three maps.
"""
import sys
import time

import numpy as np
import trimesh
import xatlas
from PIL import Image, ImageFilter
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
)

mesh_path, rgba_prefix, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
T = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)


mesh = trimesh.load(mesh_path, force="mesh")
V = mesh.vertices.astype(np.float64)
F = mesh.faces
N = mesh.vertex_normals.astype(np.float64)
log(f"mesh {len(V)} verts {len(F)} faces")


def rasterize(P, H, W, z=None):
    """Rasterise triangles P (n,3,2) in pixel coords (x=col, y=row).

    Without z: returns (pix, tri, bary) for every covered pixel centre.
    With z (n,3): returns a max-z depth buffer (H*W,), -inf where empty.
    """
    lo = np.floor(P.min(axis=1) - 0.5).astype(int)
    hi = np.ceil(P.max(axis=1) - 0.5).astype(int)
    size = np.maximum(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]) + 1
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok_tri = np.abs(den) > 1e-12
    zbuf = np.full(H * W, -np.inf) if z is not None else None
    out_pix, out_tri, out_bary = [], [], []
    s_prev = 0
    for s in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]:
        sel = np.where(ok_tri & (size > s_prev) & (size <= s))[0]
        s_prev = s
        if len(sel) == 0:
            continue
        oy, ox = np.mgrid[0:s, 0:s]
        ox, oy = ox.ravel(), oy.ravel()
        chunk = max(1, 4_000_000 // (s * s))
        for i in range(0, len(sel), chunk):
            t = sel[i : i + chunk]
            px = lo[t, 0, None] + ox[None]
            py = lo[t, 1, None] + oy[None]
            cx, cy = px + 0.5, py + 0.5
            d = den[t, None]
            w0 = ((b[t, 1, None] - c[t, 1, None]) * (cx - c[t, 0, None]) + (c[t, 0, None] - b[t, 0, None]) * (cy - c[t, 1, None])) / d
            w1 = ((c[t, 1, None] - a[t, 1, None]) * (cx - c[t, 0, None]) + (a[t, 0, None] - c[t, 0, None]) * (cy - c[t, 1, None])) / d
            w2 = 1 - w0 - w1
            m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            if not m.any():
                continue
            pix = (py * W + px)[m]
            if z is not None:
                zz = (w0 * z[t, 0, None] + w1 * z[t, 1, None] + w2 * z[t, 2, None])[m]
                np.maximum.at(zbuf, pix, zz)
            else:
                out_pix.append(pix)
                out_tri.append(np.broadcast_to(t[:, None], m.shape)[m])
                out_bary.append(np.stack([w0[m], w1[m], w2[m]], axis=1))
    if z is not None:
        return zbuf
    return np.concatenate(out_pix), np.concatenate(out_tri), np.concatenate(out_bary)


# 1. UV unwrap
vmap, Fuv, UV = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32))
log(f"xatlas: {len(vmap)} uv verts")
Vuv, Nuv = V[vmap], N[vmap]

# 2. texel -> surface position/normal
P_uv = np.stack([UV[Fuv][:, :, 0] * T, (1 - UV[Fuv][:, :, 1]) * T], axis=2)
pix, tri, bary = rasterize(P_uv, T, T)
pos = np.einsum("nk,nkd->nd", bary, Vuv[Fuv[tri]])
nrm = np.einsum("nk,nkd->nd", bary, Nuv[Fuv[tri]])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
log(f"texels covered: {len(pix)} ({100*len(pix)/T/T:.1f}%)")

# 3. per-view sampling
UP = np.array([0.0, 1.0, 0.0])
AX = {"+x": np.array([1.0, 0, 0]), "-x": np.array([-1.0, 0, 0]), "+z": np.array([0, 0, 1.0]), "-z": np.array([0, 0, -1.0])}


def load_view(name):
    try:
        im = Image.open(f"{rgba_prefix}_{name}_rgba.png").convert("RGBA")
    except FileNotFoundError:
        return None
    a = np.asarray(im).astype(np.float32) / 255.0
    return a


def fit(view, R):
    """Return (Fdir, mapper) mapping 3D points to view pixel coords, plus IoU."""
    Fdir = np.cross(R, UP)  # direction from object toward camera (right-handed: R x U)
    H, W = view.shape[:2]
    mask = view[:, :, 3] > 0.5
    rows, cols = np.where(mask)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    u, v = V @ R, -(V @ UP)
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()

    def mapper(X, sx=1.0, sy=1.0, ox=0.0, oy=0.0):
        cu = ((X @ R) - u0) / (u1 - u0)
        cv = (-(X @ UP) - v0) / (v1 - v0)
        cu = (cu - 0.5) * sx + 0.5 + ox
        cv = (cv - 0.5) * sy + 0.5 + oy
        return c0 + cu * (c1 - c0), r0 + cv * (r1 - r0)

    G = 256
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((G, G))) > 127
    samp = V[:: max(1, len(V) // 40000)]

    def score(p):
        x, y = mapper(samp, *p)
        grid = np.zeros((G, G), bool)
        gx = np.clip((x / W * G).astype(int), 0, G - 1)
        gy = np.clip((y / H * G).astype(int), 0, G - 1)
        grid[gy, gx] = True
        grid = binary_dilation(grid, iterations=2)
        return (grid & small).sum() / (grid | small).sum()

    p, best = [1.0, 1.0, 0.0, 0.0], None
    best = score(p)
    for step in (0.04, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for d in (step, -step):
                    q = list(p)
                    q[i] += d
                    s = score(q)
                    if s > best:
                        p, best, improved = q, s, True
    return Fdir, (lambda X: mapper(X, *p)), best


views = {name: load_view(name) for name in ("front", "left", "back", "right")}
views = {k: v for k, v in views.items() if v is not None}

# Side views decide which end is the head: in "left" the creature faces image-left.
choices = {}
for name in ("left", "right"):
    if name in views:
        cands = [(fit(views[name], AX[r]), r) for r in ("+z", "-z")]
        (Fd, mp, iou), r = max(cands, key=lambda c: c[0][2])
        choices[name] = (Fd, mp, iou, r)
        log(f"{name}: right-axis {r} IoU {iou:.3f}")
head = None
if "left" in choices:
    head = -AX[choices["left"][3]]
elif "right" in choices:
    head = AX[choices["right"][3]]
head = head if head is not None else np.array([0, 0, 1.0])
log(f"head points toward {head}")
for name, Fwant in (("front", head), ("back", -head)):
    if name in views:
        R = np.cross(UP, Fwant)  # R = U x F
        Fd, mp, iou = fit(views[name], R)
        choices[name] = (Fd, mp, iou, None)
        log(f"{name}: IoU {iou:.3f}")

acc = np.zeros((len(pix), 3))
wsum = np.zeros(len(pix))
ZR = 1024
for name, (Fd, mp, iou, _) in choices.items():
    view = views[name]
    H, W = view.shape[:2]
    # occlusion depth map in view pixel space (downscaled grid)
    sx_, sy_ = ZR / W, ZR / H
    x, y = mp(V)
    Pz = np.stack([x * sx_, y * sy_], axis=1)[F]
    zbuf = rasterize(Pz, ZR, ZR, z=(V @ Fd)[F]).reshape(ZR, ZR)
    zbuf = np.where(np.isfinite(zbuf), zbuf, -np.inf)
    tx, ty = mp(pos)
    zi = np.clip((ty * sy_).astype(int), 0, ZR - 1), np.clip((tx * sx_).astype(int), 0, ZR - 1)
    # take the max over a 3x3 neighbourhood to be tolerant of raster gaps
    zmax = maximum_filter(zbuf, size=3)
    depth = pos @ Fd
    eps = 0.015 * np.ptp(V @ Fd)
    visible = depth >= zmax[zi] - eps
    facing = np.clip(nrm @ Fd, 0, 1)
    rgba = np.stack([map_coordinates(view[:, :, k], [ty, tx], order=1, mode="nearest") for k in range(4)], axis=1)
    w = facing**4 * visible * (rgba[:, 3] > 0.6)
    acc += w[:, None] * rgba[:, :3]
    wsum += w
    log(f"{name}: visible {visible.mean():.2f}, contributes to {(w>0).mean():.2f} of texels")

tex = np.zeros((T * T, 3))
have = wsum > 1e-4
tex[pix[have]] = acc[have] / wsum[have, None]
log(f"texels coloured directly: {have.mean():.3f}")

# 4. fill: texels with no view (deep crevices, undersides) + padding outside charts
filled = np.zeros(T * T, bool)
filled[pix[have]] = True
img = tex.reshape(T, T, 3)
_, (ir, ic) = distance_transform_edt(~filled.reshape(T, T), return_indices=True)
img = img[ir, ic]
# soften the filled-in (not directly seen) texels so they read as shading, not smears
unseen = np.zeros(T * T, bool)
unseen[pix[~have]] = True
blur = np.stack([gaussian_filter(img[:, :, k], 6) for k in range(3)], axis=2)
img = np.where(unseen.reshape(T, T)[:, :, None], blur, img)
base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

# 5. detail normal + roughness from high-frequency luminance (per-chart approximation)
lum = (img @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
height = lum - gaussian_filter(lum, 3)
strength = 6.0
gy, gx = np.gradient(gaussian_filter(height, 0.7))
nx, ny, nz = -gx * strength * T / 1024, gy * strength * T / 1024, np.ones_like(gx)
nl = np.sqrt(nx**2 + ny**2 + nz**2)
normal_img = np.stack([nx / nl, ny / nl, nz / nl], axis=2) * 0.5 + 0.5
normal_map = Image.fromarray((normal_img * 255).astype(np.uint8))
# glTF metallicRoughness: G = roughness, B = metallic. Raised/bright bits are wetter (glossier).
hp = (height - height.mean()) / (height.std() + 1e-6)
rough = np.clip(0.42 - 0.12 * hp, 0.15, 0.75)
mr = np.stack([np.zeros_like(rough), rough, np.zeros_like(rough)], axis=2)
mr_map = Image.fromarray((mr * 255).astype(np.uint8))

stem = out_path.rsplit(".", 1)[0]
base.save(stem + "_basecolor.png")
normal_map.save(stem + "_normal.png")
mr_map.save(stem + "_roughness.png")

out = trimesh.Trimesh(vertices=Vuv, faces=Fuv, vertex_normals=Nuv, process=False)
material = trimesh.visual.material.PBRMaterial(
    baseColorTexture=base,
    normalTexture=normal_map,
    metallicRoughnessTexture=mr_map,
    metallicFactor=1.0,
    roughnessFactor=1.0,
)
out.visual = trimesh.visual.TextureVisuals(uv=UV, material=material)
out.export(out_path, include_normals=True)
log(f"saved {out_path}")
