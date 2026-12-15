"""Put the talking ICT head (ict_export.py glb) on an MPFB body (build_human.py model.glb) and export one glb.

    blender -b -P ict_attach.py -- <body.glb> <head.glb> <coeffs.json> <out.glb> [--cut 0.15] [--blend 0.05]

- The head is placed by the eyes: the ICT eyeball centres (from the fitted identity) are matched to the body's eyeball
  centres (the MPFB eye mesh), which gives position, size and the head's turn about the vertical axis.
- The body loses everything above a cut plane `--cut` metres below the eye line (the MakeHuman head, its hair,
  brows, lashes, eyes, teeth and tongue); the ICT head loses what is more than 2 cm below the same plane, so the
  two necks overlap.
- ICT neck vertices from 2 cm below to `--blend` above the cut are pulled, angle by angle, onto the body's neck
  outline at the cut (1 mm outside it), fading out upward, so the new neck sits on the old one without a step. The
  same offsets go into every shape key, so speech does not reopen the seam.
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ict_head  # noqa: E402

a = sys.argv[sys.argv.index("--") + 1:]
BODY, HEAD, COEFFS, OUT = a[:4]
CUT = float(a[a.index("--cut") + 1]) if "--cut" in a else 0.15
BLEND = float(a[a.index("--blend") + 1]) if "--blend" in a else 0.05
OVERLAP = 0.02
SKIN = [float(x) for x in a[a.index("--skin") + 1].split(",")] if "--skin" in a else None

bpy.ops.wm.read_factory_settings(use_empty=True)


def imp(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    out = [o for o in bpy.data.objects if o not in before]
    for o in out:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        bpy.context.view_layer.objects.active = o
        for x in bpy.data.objects:
            x.select_set(x is o)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return out


def co_of(o):
    c = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", c)
    return c.reshape(-1, 3)


body_objs = imp(BODY)
head = imp(HEAD)[0]
print("ATTACH body objects:", [(o.name, len(o.data.vertices)) for o in body_objs], flush=True)

# ---- the body's eyeball centres: the MPFB eye mesh is two closed balls, split by x
eyes = next(o for o in body_objs if "high-poly" in o.name.lower() or o.name.lower().startswith("human.eye"))
E = co_of(eyes)
bl = E[E[:, 0] > 0].mean(0)  # character's left eye is at +x (it faces -y)
br = E[E[:, 0] <= 0].mean(0)

# ---- the ICT eyeball centres for the same identity, in the head glb's coordinates
import json  # noqa: E402
c = json.load(open(COEFFS))["identity"] if COEFFS != "none" else []
V = ict_head.shaped(c) * 0.01
V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
ia, ib = ict_head.PARTS["eye_l"]
ja, jb = ict_head.PARTS["eye_r"]
il = V[ia:ib + 1].mean(0)
ir = V[ja:jb + 1].mean(0)
if il[0] < ir[0]:  # ICT's "eye_l" is the viewer's left; match by side, not by name
    il, ir = ir, il

s = np.linalg.norm(bl - br) / np.linalg.norm(il - ir)
ax_b = (bl - br) / np.linalg.norm(bl - br)
ax_i = (il - ir) / np.linalg.norm(il - ir)
yaw = np.arctan2(ax_b[1], ax_b[0]) - np.arctan2(ax_i[1], ax_i[0])
R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
mid_b, mid_i = (bl + br) / 2, (il + ir) / 2


def place(P):
    return (R @ ((P - mid_i) * s).T).T + mid_b


keys = head.data.shape_keys.key_blocks
kco = {}
for k in keys:
    arr = np.empty(len(head.data.vertices) * 3)
    k.data.foreach_get("co", arr)
    kco[k.name] = place(arr.reshape(-1, 3))
print("ATTACH head scale %.3f yaw %.1f deg, eye line z %.3f" % (s, np.degrees(yaw), mid_b[2]), flush=True)

cut_z = mid_b[2] - CUT
up = np.array([0, 0, 1.0])

# ---- the body's neck outline at the cut: radius per angle bin around the neck centre
body = next((o for o in body_objs if o.name in ("Human.export", "Human")), None) or max(
    [o for o in body_objs if "hair" not in o.name.lower()], key=lambda o: len(o.data.vertices))
B = co_of(body)
near = np.abs(B[:, 2] - cut_z) < 0.015
near &= np.hypot(B[:, 0] - mid_b[0], B[:, 1] - mid_b[1]) < 0.12
ring = B[near]
nc = ring[:, :2].mean(0)
NB = 36
ang = np.arctan2(ring[:, 1] - nc[1], ring[:, 0] - nc[0])
rad = np.hypot(ring[:, 0] - nc[0], ring[:, 1] - nc[1])
bins = ((ang + np.pi) / (2 * np.pi) * NB).astype(int) % NB
neck_r = np.array([rad[bins == b].max() if (bins == b).any() else np.nan for b in range(NB)])
ok = ~np.isnan(neck_r)
neck_r = np.interp(np.arange(NB), np.arange(NB)[ok], neck_r[ok], period=NB)
print("ATTACH neck at cut: centre %s, radius %.3f..%.3f m from %d vertices" % (
    np.round(nc, 3), neck_r.min(), neck_r.max(), len(ring)), flush=True)

# ---- the shirt's neckline height at every angle around the neck (a crew neck is low in front, high at the back)
# garments are the meshes that reach well below the neck (the head's own assets, hair, eyes and teeth, do not)
garments = [o for o in body_objs if o is not body and len(o.data.vertices) > 300 and "hair" not in o.name.lower()
            and co_of(o)[:, 2].min() < cut_z - 0.15]
# the neck hole is an open edge loop of the garment: its vertices give the neckline at each angle
neckline = np.full(NB, np.nan)
hole_r = np.full(NB, np.nan)  # the collar opening's radius at each angle
for g in garments:
    # glTF splits vertices along UV seams, so an imported garment is full of open edges that are only seams:
    # weld a copy first, then only the real openings (neck, sleeves, hem) remain open
    bm_ = bmesh.new()
    bm_.from_mesh(g.data)
    bmesh.ops.remove_doubles(bm_, verts=bm_.verts, dist=1e-5)
    G = np.array([v.co[:] for e in bm_.edges if e.is_boundary for v in e.verts])
    bm_.free()
    if not len(G):
        continue
    rg = np.hypot(G[:, 0] - nc[0], G[:, 1] - nc[1])
    m = (rg < 0.14) & (G[:, 2] > cut_z - 0.2) & (G[:, 2] < cut_z + 0.03)
    if m.sum() < 8:
        continue
    ag = ((np.arctan2(G[m, 1] - nc[1], G[m, 0] - nc[0]) + np.pi) / (2 * np.pi) * NB).astype(int) % NB
    for b_ in range(NB):
        if (ag == b_).any():
            top = G[m][ag == b_, 2].max()
            neckline[b_] = top if np.isnan(neckline[b_]) else max(neckline[b_], top)
            hr = float(rg[m][ag == b_].min())
            hole_r[b_] = hr if np.isnan(hole_r[b_]) else min(hole_r[b_], hr)
okh_ = ~np.isnan(hole_r)
hole_r = np.interp(np.arange(NB), np.arange(NB)[okh_], hole_r[okh_], period=NB) if okh_.any() else np.full(NB, 0.2)
okn = ~np.isnan(neckline)
neckline = np.interp(np.arange(NB), np.arange(NB)[okn], neckline[okn], period=NB) if okn.any() else np.full(NB, cut_z - 0.04)
# a seam or placket can dip the open edge far below the neck hole at one angle; a crew neck is at most a few cm
# lower in front than at the sides
crew = float(np.percentile(neckline, 50)) - 0.035
neckline = np.maximum(neckline, crew)

collar_z = float(neckline.min())
print("ATTACH neckline z %.3f..%.3f (cut %.3f)" % (neckline.min(), neckline.max(), cut_z), flush=True)


def neckline_at(f):
    return np.interp(f, np.arange(NB + 1), np.r_[neckline, neckline[0]])


# ---- the body's neck radius per height and angle, from below the collar to above the cut
H = np.arange(collar_z - 0.03, cut_z + 0.03, 0.004)
prof = np.full((len(H), NB), np.nan)
rB = np.hypot(B[:, 0] - nc[0], B[:, 1] - nc[1])
aB = ((np.arctan2(B[:, 1] - nc[1], B[:, 0] - nc[0]) + np.pi) / (2 * np.pi) * NB).astype(int) % NB
for hi, hz in enumerate(H):
    m = (np.abs(B[:, 2] - hz) < 0.005) & (rB < 0.11)
    for b_ in range(NB):
        mm = m & (aB == b_)
        if mm.any():
            prof[hi, b_] = rB[mm].max()
for hi in range(len(H)):  # fill gaps around each ring, then up and down
    row = prof[hi]
    ok_ = ~np.isnan(row)
    if ok_.sum() >= 3:
        prof[hi] = np.interp(np.arange(NB), np.arange(NB)[ok_], row[ok_], period=NB)
for b_ in range(NB):
    col = prof[:, b_]
    ok_ = ~np.isnan(col)
    prof[:, b_] = np.interp(np.arange(len(H)), np.arange(len(H))[ok_], col[ok_]) if ok_.any() else neck_r[b_]

# a lumpy profile makes a lumpy neck: smooth it around each ring and up the neck
def smooth_rows(A, k, axis, wrap):
    ker = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
    ker /= ker.sum()
    pad = 2 * k
    if wrap:
        A2 = np.concatenate([A.take(range(-pad, 0), axis), A, A.take(range(pad), axis)], axis)
    else:
        A2 = np.concatenate([np.repeat(A.take([0], axis), pad, axis), A, np.repeat(A.take([-1], axis), pad, axis)], axis)
    return np.apply_along_axis(lambda v: np.convolve(v, ker, "valid"), axis, A2)


prof = smooth_rows(smooth_rows(prof, 2, 1, True), 2, 0, False)

# ---- the ICT neck replaces the body's neck from inside the collar up: shaped to the body's neck radius at every
# height (1 mm outside), fading back to its own shape above the cut. Both necks never overlap, so no z-fighting.
base = kco["Basis"]
h = base[:, 2] - cut_z
r_i = np.hypot(base[:, 0] - nc[0], base[:, 1] - nc[1])
zone = (base[:, 2] > collar_z - 0.03) & (h < BLEND) & (r_i < 0.12)
fa_ = (np.arctan2(base[:, 1] - nc[1], base[:, 0] - nc[0]) + np.pi) / (2 * np.pi) * NB
fh = np.clip((base[:, 2] - H[0]) / (H[1] - H[0]), 0, len(H) - 1.001)
h0 = fh.astype(int)
th = fh - h0
b0 = np.floor(fa_).astype(int) % NB
b1 = (b0 + 1) % NB
tb = fa_ - np.floor(fa_)
P2 = np.vstack([prof, prof[-1:]])
# above the shirt's neckline the new neck sits 1 mm outside the old one's surface; below it, 4 mm inside the body,
# so it can never poke through a tight shirt
nl = neckline_at(fa_)
inset = np.interp(base[:, 2] - nl, [-0.006, 0.0], [-0.004, 0.001])
target_r = ((1 - th) * ((1 - tb) * P2[h0, b0] + tb * P2[h0, b1]) + th * ((1 - tb) * P2[h0 + 1, b0] + tb * P2[h0 + 1, b1])
            + inset)
# under the shirt the body's skin was removed by the build (covered skin), so the profile there is interpolated and
# can be too wide; below the neckline the new neck may only move inward, never out through the cloth
under = base[:, 2] < nl + 0.002
target_r = np.where(under, np.minimum(target_r, r_i - 0.004), target_r)
# the ICT throat stands further forward than the shirt's collar: near the neckline the new neck must fit inside the
# collar opening at every angle, or it hangs over the shirt front as a tab
near_collar = base[:, 2] < nl + 0.02
hole_at = np.interp(fa_, np.arange(NB + 1), np.r_[hole_r, hole_r[0]]) - 0.004
target_r = np.where(near_collar, np.minimum(target_r, hole_at), target_r)
zone = zone | (near_collar & (r_i < 0.14) & (base[:, 2] > collar_z - 0.03))
wgt = np.clip(1 - h / BLEND, 0, 1) * zone
wgt = wgt * wgt * (3 - 2 * wgt)
new_r = r_i + (target_r - r_i) * wgt
scale = np.where(r_i > 1e-6, new_r / np.maximum(r_i, 1e-6), 1.0)
off = np.zeros_like(base)
off[:, 0] = (base[:, 0] - nc[0]) * (scale - 1)
off[:, 1] = (base[:, 1] - nc[1]) * (scale - 1)
for k in keys:
    P = kco[k.name] + off
    k.data.foreach_set("co", P.ravel())
head.data.vertices.foreach_set("co", (base + off).ravel())
head.data.update()


def delete_where(obj, kill_fn):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    kill = [v for v in bm.verts if kill_fn(np.array(v.co))]
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return len(kill)


# the ICT mesh ends in a shoulder skirt: drop it (anything low and away from the neck), or it shows as flaps
def below_neckline(p, margin):
    f = (np.arctan2(p[1] - nc[1], p[0] - nc[0]) + np.pi) / (2 * np.pi) * NB
    return p[2] < neckline_at(f) - margin


# the ICT shoulder skirt reaches a little above the cut at the sides and back; the chin, in front, is kept
def neck_profile(p):
    f = (math.atan2(p[1] - nc[1], p[0] - nc[0]) + math.pi) / (2 * math.pi) * NB
    hh = min(max((p[2] - H[0]) / (H[1] - H[0]), 0), len(H) - 1.001)
    i0, t0 = int(hh), hh - int(hh)
    j0 = int(math.floor(f)) % NB
    j1, u0 = (j0 + 1) % NB, f - math.floor(f)
    return ((1 - t0) * ((1 - u0) * P2[i0, j0] + u0 * P2[i0, j1]) + t0 * ((1 - u0) * P2[i0 + 1, j0] + u0 * P2[i0 + 1, j1]))


def skirt(p):
    """The ICT mesh ends in a shoulder skirt. Near the neck base, anything standing more than 8 mm out from the body's
    neck is skirt (a ragged ridge above the collar at the back and sides), except the chin and jaw in front."""
    f = (math.atan2(p[1] - nc[1], p[0] - nc[0]) + math.pi) / (2 * math.pi) * NB
    if p[2] > float(neckline_at(f)) + 0.015:  # only the band just above the collar; higher up is the real neck
        return False
    if p[1] < nc[1] - 0.03 and p[2] > cut_z - 0.004:
        return False
    return math.hypot(p[0] - nc[0], p[1] - nc[1]) > neck_profile(p) + 0.008


n_head = delete_where(head, lambda p: below_neckline(p, 0.015) or skirt(p))
print("ATTACH head: removed %d vertices below the neck overlap" % n_head, flush=True)
# ---- the collar hugs the new neck. The neck sits a few mm inside the cloth below the neckline, so a loose collar
# showed its dark inside and its cut edge as a jagged ring around the neck (the "lump" at the join). Pull the
# garment's top 2.5 cm in, angle by angle, to 3 mm outside the neck.
# measured on the head as it is after trimming, so cut-away skirt does not hold the collar open
fin = co_of(head)
fa2 = (np.arctan2(fin[:, 1] - nc[1], fin[:, 0] - nc[0]) + np.pi) / (2 * np.pi) * NB
near_nl = np.abs(fin[:, 2] - neckline_at(fa2)) < 0.008
neck_at = np.full(NB, np.nan)
fb_ = np.floor(fa2).astype(int) % NB
rr_ = np.hypot(fin[:, 0] - nc[0], fin[:, 1] - nc[1])
for b_ in range(NB):
    m = near_nl & (fb_ == b_) & (rr_ < 0.16)
    if m.any():
        neck_at[b_] = np.hypot(fin[m, 0] - nc[0], fin[m, 1] - nc[1]).max()
ok_ = ~np.isnan(neck_at)
if ok_.sum() >= 3:
    neck_at = np.interp(np.arange(NB), np.arange(NB)[ok_], neck_at[ok_], period=NB)
    for g in garments:
        G = co_of(g)
        rg = np.hypot(G[:, 0] - nc[0], G[:, 1] - nc[1])
        fg = (np.arctan2(G[:, 1] - nc[1], G[:, 0] - nc[0]) + np.pi) / (2 * np.pi) * NB
        nlg = neckline_at(fg)
        tgt = np.interp(fg, np.arange(NB + 1), np.r_[neck_at, neck_at[0]]) + 0.0015
        below = nlg - G[:, 2]
        wv = np.clip(1 - below / 0.035, 0, 1) * (below > -0.01) * (rg < tgt + 0.05)
        wv = wv * wv * (3 - 2 * wv)
        newr = rg + (tgt - rg) * wv
        sc_ = np.where(rg > 1e-6, newr / np.maximum(rg, 1e-6), 1.0)
        G[:, 0] = nc[0] + (G[:, 0] - nc[0]) * sc_
        G[:, 1] = nc[1] + (G[:, 1] - nc[1]) * sc_
        g.data.vertices.foreach_set("co", G.ravel())
        g.data.update()
        print("ATTACH collar of %s pulled onto the neck: %d vertices" % (g.name, int((wv > 0.01).sum())), flush=True)


# ---- the body above the cut goes; separate head-only assets go entirely
for o in list(body_objs):
    P = co_of(o)
    if P[:, 2].min() > cut_z - 0.03 and np.hypot(*(P[:, :2].mean(0) - mid_b[:2])) < 0.15:
        print("ATTACH removed head asset", o.name, flush=True)
        body_objs.remove(o)
        bpy.data.objects.remove(o)
        continue
    if o.data.shape_keys:  # freeze the body as the glb showed it (macro and fit keys at their stored weights)
        mix = o.shape_key_add(name="mix", from_mix=True)
        arr = np.empty(len(o.data.vertices) * 3)
        mix.data.foreach_get("co", arr)
        o.shape_key_clear()
        o.data.vertices.foreach_set("co", arr)
        o.data.update()
    # the body's own neck goes from just inside the collar up (the ICT neck replaces it); garments keep everything
    if o is body:
        n = delete_where(o, lambda p: not below_neckline(p, 0.008) and np.hypot(p[0] - nc[0], p[1] - nc[1]) < 0.17)  # a thick neck reaches 12 cm back from its centre
    else:
        n = delete_where(o, lambda p: p[2] > cut_z + 0.01 and np.hypot(p[0] - mid_b[0], p[1] - mid_b[1]) < 0.11)
    if n:
        print("ATTACH %s: removed %d vertices above the cut" % (o.name, n), flush=True)

if SKIN:  # the body's skin texture to the same target tone as the baked face (see ict_export --skin)
    for m in body.data.materials:
        for n in m.node_tree.nodes if m and m.use_nodes else []:
            if n.type == "TEX_IMAGE" and n.image is not None and n.image.size[0] > 0 and any(
                    l.to_socket.name == "Base Color" for l in n.outputs["Color"].links):
                img = n.image
                px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                img.pixels.foreach_get(px)
                px = px.reshape(-1, 4)
                rgb = px[:, :3]
                skin = (rgb[:, 0] > 0.2) & (rgb[:, 0] > rgb[:, 1]) & (rgb[:, 1] > rgb[:, 2])
                med = np.median(rgb[skin], axis=0)
                gain = (np.array(SKIN) / 255.0) / np.maximum(med, 1e-3)
                sat = np.clip((rgb.max(1) - rgb.min(1)) / np.maximum(rgb.max(1), 1e-3) * 2.0, 0, 1)[:, None]
                rgb[:] = np.clip(rgb * (1 + (gain - 1) * sat), 0, 1)
                img.pixels.foreach_set(px.ravel())
                img.pack()
                print("ATTACH body skin %s: median %s -> %s" % (img.name, np.round(med * 255).astype(int), SKIN),
                      flush=True)
for x in bpy.data.objects:
    x.select_set(x in body_objs or x is head)
bpy.context.view_layer.objects.active = head
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_morph=True,
                          export_morph_normal=False, export_apply=False)
print("ATTACH wrote", OUT, os.path.getsize(OUT) // 1024, "KiB, keys", [k.name for k in keys], flush=True)
