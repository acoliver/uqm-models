"""Face shape fit: move the model's facial landmarks onto the reference's (venv, MediaPipe).

    python fit_face.py <render_dir> <ref_head_front.png> <fit.json> [--gain 0.8] [--debug out.jpg]

<render_dir> comes from fit_render.py --head --verts (head_front.png, fit_cams.json, verts.npz). MediaPipe finds the
478 face landmarks in both images. The reference set is mapped onto the model's with a similarity transform
fitted over all landmarks (translation and scale only), so what remains is the difference in shape: jaw line,
chin, cheekbones, brow, eye openings, nose and lips. Each landmark is attached to the front-most skin vertex under
it in the model render, and its remaining difference (in metres, in the face plane x/z) is added to that vertex's
entry in fit.json "face" ([vertex, dx, dy, dz] rows). fit_shape.py spreads those displacements over the head with
a smooth radial basis function, so the skull, jaw and cheeks move as one surface.
"""
import json
import sys

import numpy as np
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

MODELS = __file__.rsplit("/", 2)[0] + "/../3d/models/mediapipe/"
# forehead landmarks sit under the hair in one image or the other; the irises are not shape
SKIP = set(range(468, 478)) | {10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 9, 108, 69, 104, 68, 71,
                                 337, 299, 333, 298, 301}


def landmarks(path):
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODELS + "face_landmarker.task"), num_faces=1))
    img = mp.Image.create_from_file(path)
    r = det.detect(img)
    if not r.face_landmarks:
        raise SystemExit(f"no face in {path}")
    return np.array([[p.x * img.width, p.y * img.height] for p in r.face_landmarks[0]])


def similarity(src, dst):
    """Scale s and translation t minimising |s*src + t - dst| (no rotation: both faces are level)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    s = (a * b).sum() / (a * a).sum()
    return s, md - s * ms


def profile_edge(path, mirror=False):
    """Front-most foreground column per row of a profile facing image-left (white background). The model's side
    render faces image-right, so it is mirrored first."""
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    if mirror:
        im = im[:, ::-1]
    bg = np.median(im[:5].reshape(-1, 3), axis=0)
    m = np.abs(im - bg).max(-1) > 28
    edge = np.full(m.shape[0], np.nan)
    for y in range(m.shape[0]):
        xs = np.where(m[y])[0]
        if len(xs):
            edge[y] = xs[0]
    return edge


def profile_fit(rdir, ref_side, ref_front, Lm, Lr, co, inb, head, gain):
    cams = json.load(open(f"{rdir}/fit_cams.json"))["cams"]
    cf, cs = cams["head_front"], cams["head_side"]
    px = cs["ortho_scale"] / max(cs["res"])
    # scale: chin-to-eye-line distance, in metres on the model and in pixels on the reference front (same sheet)
    def ce(L):
        return L[152, 1] - (L[33, 1] + L[263, 1]) / 2
    ce_m = ce(Lm) * cf["ortho_scale"] / max(cf["res"])
    k = ce_m / ce(Lr)  # metres per reference pixel
    em = profile_edge(f"{rdir}/head_side.png", mirror=True)
    er = profile_edge(ref_side)
    # nose tip: the front-most point in the middle third of each image
    def tip(e):
        n = len(e)
        mid = np.arange(int(n * 0.25), int(n * 0.75))
        return mid[np.nanargmin(e[mid])]
    tm, tr = tip(em), tip(er)
    # rows from 0.9 chin-eye above the nose tip (brow) to 1.25 below it (under the chin), in metres from the tip
    zs = np.linspace(0.9 * ce_m, -1.25 * ce_m, 60)
    def at(e, t, z, sc):
        y = int(round(t - z / sc))
        return e[y] * sc if 0 <= y < len(e) else np.nan
    dm = np.array([at(em, tm, z, px) for z in zs])
    dr = np.array([at(er, tr, z, k) for z in zs])
    ok = ~np.isnan(dm) & ~np.isnan(dr)
    diff = (dr - dm)
    diff -= np.median(diff[ok])  # depth offset: only the shape of the profile counts
    # model rows -> world z; side camera at yaw -90 looks along +X, image-left is the face's front (-Y)
    cz = cs["centre"][2]
    out = {}
    mid = np.where(inb & (head > 0.5) & (np.abs(co[:, 0]) < 0.004))[0]
    z_tip = cz - (tm - cs["res"][1] / 2) * px
    for z, dd, o in zip(zs, diff, ok):
        if not o:
            continue
        wz = z_tip + z
        near = mid[np.abs(co[mid, 2] - wz) < 0.003]
        if len(near) == 0:
            continue
        v = near[np.argmin(co[near, 1])]
        out[int(v)] = (0.0, float(dd) * gain, 0.0)  # image right = backward = +Y
    print(f"FIT_FACE profile: {len(out)} midline controls, mean |depth error| {np.nanmean(np.abs(diff[ok])) * 1000:.1f} mm",
          flush=True)
    return out


def main():
    a = sys.argv[1:]
    rdir, ref_path, fit_path = a[:3]
    gain = float(a[a.index("--gain") + 1]) if "--gain" in a else 0.8
    cams = json.load(open(f"{rdir}/fit_cams.json"))["cams"]["head_front"]
    V = np.load(f"{rdir}/verts.npz")
    co, inb, head = V["co"], V["body"], V["head"]
    Lm = landmarks(f"{rdir}/head_front.png")
    Lr = landmarks(ref_path)
    keep = np.array([i for i in range(468) if i not in SKIP])
    s, t = similarity(Lr[keep], Lm[keep])
    Lr2 = Lr * s + t
    res = Lr2 - Lm  # pixels in the model image
    W, H = cams["res"]
    size = cams["ortho_scale"]
    cx, cy, cz = cams["centre"]
    px = size / max(W, H)
    # model landmark pixel -> world x, z on the camera plane (front camera looks along +Y at the face)
    wx = cx + (Lm[:, 0] - W / 2) * px
    wz = cz - (Lm[:, 1] - H / 2) * px
    cand = np.where(inb & (head > 0.5) & (V["nrm"][:, 1] < -0.2))[0]
    rows = {}
    for i in keep:
        d2 = (co[cand, 0] - wx[i]) ** 2 + (co[cand, 2] - wz[i]) ** 2
        near = cand[d2 < (0.004) ** 2]
        if len(near) == 0:
            continue
        v = near[np.argmin(co[near, 1])]  # front-most skin under the landmark
        dx, dz = res[i, 0] * px * gain, -res[i, 1] * px * gain
        rows.setdefault(int(v), []).append((dx, 0.0, dz))
    if "--side" in a:
        # profile: the front edge of the face per row, brow to under the chin, against the reference profile
        side_rows = profile_fit(rdir, a[a.index("--side") + 1], ref_path, Lm, Lr, co, inb, head, gain)
        for v, d in side_rows.items():
            rows.setdefault(v, []).append(d)
    fit = json.load(open(fit_path))
    acc = {int(r[0]): np.array(r[1:]) for r in fit.get("face", [])}
    for v, ds in rows.items():
        acc[v] = acc.get(v, np.zeros(3)) + np.mean(ds, axis=0)
    fit["face"] = [[v] + [float(x) for x in d] for v, d in sorted(acc.items())]
    json.dump(fit, open(fit_path, "w"), indent=1)
    err = np.linalg.norm(res[keep], axis=1) * px * 1000
    print(f"FIT_FACE landmarks {len(keep)}, control vertices {len(rows)}, mean error {err.mean():.2f} mm, "
          f"max {err.max():.2f} mm, scale ref->model {s:.3f}", flush=True)
    if "--debug" in a:
        from PIL import ImageDraw
        im = Image.open(f"{rdir}/head_front.png").convert("RGB")
        dr = ImageDraw.Draw(im)
        for i in keep:
            dr.line([tuple(Lm[i]), tuple(Lr2[i])], fill=(255, 0, 0), width=2)
            dr.point(tuple(Lr2[i]), fill=(0, 255, 0))
        im.save(a[a.index("--debug") + 1])


if __name__ == "__main__":
    main()
