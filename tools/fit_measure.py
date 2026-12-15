"""Measure a standing figure from a front and a side image on a plain light background (venv, MediaPipe).

    python fit_measure.py <front.png> <side.png> <out.json> [--debug <png>]

The same code measures the reference sheet and renders of the model, so the ratios between the two are like for
like. Everything is in units of the figure's height (top of hair to sole), measured at body landmarks found by
MediaPipe pose (shoulders, elbows, wrists, hips, knees, ankles) and face (eyes, chin, cheeks):

  torso_w[i], torso_d[i]   front width and side depth of the torso at 11 levels from the hip line (0) to the
                           shoulder line (1.0), plus 1.08 (deltoids, arms included)
  uarm[i], farm[i]         upper arm and forearm width across the limb at 5 points along it (front view)
  thigh[i], calf[i]        leg width across the limb (front) at 5 points; thigh_d, calf_d depth (side)
  neck_w, neck_d           neck width and depth halfway between chin and shoulder line
  head_h, face_w           chin-to-eye-line height and cheek-to-cheek width
  lengths                  upper arm, forearm, thigh, shin, torso (hip to shoulder), shoulder span
"""
import json
import sys

import numpy as np
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

MODELS = __file__.rsplit("/", 2)[0] + "/../3d/models/mediapipe/"


def mask_of(img):
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    bg = np.median(np.concatenate([a[:6].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)]), axis=0)
    d = np.abs(a - bg).max(-1)
    return d > 28


def pose_points(path):
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODELS + "pose_landmarker_heavy.task")))
    img = mp.Image.create_from_file(path)
    r = det.detect(img)
    if not r.pose_landmarks:
        raise SystemExit(f"no pose found in {path}")
    W, H = img.width, img.height
    L = r.pose_landmarks[0]
    names = {11: "sh_l", 12: "sh_r", 13: "el_l", 14: "el_r", 15: "wr_l", 16: "wr_r", 23: "hip_l", 24: "hip_r",
             25: "kn_l", 26: "kn_r", 27: "an_l", 28: "an_r", 0: "nose"}
    return {n: np.array([L[i].x * W, L[i].y * H]) for i, n in names.items()}


def face_points(path, box):
    """Chin, eye line and cheek width from the face landmarker on a crop around the head (box in pixels)."""
    im = Image.open(path).convert("RGB")
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = im.crop((x0, y0, x1, y1))
    s = 768 / max(crop.size)
    crop = crop.resize((int(crop.width * s), int(crop.height * s)), Image.LANCZOS)
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=MODELS + "face_landmarker.task"), num_faces=1))
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(crop)))
    if not r.face_landmarks:
        return None
    L = np.array([[p.x * crop.width / s + x0, p.y * crop.height / s + y0] for p in r.face_landmarks[0]])
    return {"chin": L[152], "eye_l": L[33], "eye_r": L[263], "cheek_l": L[234], "cheek_r": L[454], "all": L}


def runs(row):
    """Foreground runs in one mask row as (start, end) pairs."""
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def width_across(mask, a, b, t, max_r):
    """Width of the foreground strip crossing the segment a->b at fraction t, measured perpendicular to it."""
    p = a + (b - a) * t
    d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    n = np.array([-d[1], d[0]])
    H, W = mask.shape
    def inside(q):
        x, y = int(round(q[0])), int(round(q[1]))
        return 0 <= x < W and 0 <= y < H and mask[y, x]
    if not inside(p):
        return None
    ext = []
    for sgn in (1, -1):
        k = 0
        while k < max_r and inside(p + n * sgn * (k + 1)):
            k += 1
        ext.append(k)
    return float(sum(ext) + 1)


def measure(front, side, debug=None):
    mf = mask_of(Image.open(front))
    ms = mask_of(Image.open(side))
    ys = np.where(mf.any(1))[0]
    top, sole = ys.min(), ys.max()
    Hf = float(sole - top)
    ys2 = np.where(ms.any(1))[0]
    top_s, sole_s = ys2.min(), ys2.max()
    Hs = float(sole_s - top_s)
    P = pose_points(front)
    # the figure's own left is image right in a front view; pair by image side, it does not matter for widths
    shoulder = (P["sh_l"] + P["sh_r"]) / 2
    hip = (P["hip_l"] + P["hip_r"]) / 2
    cx = (shoulder[0] + hip[0]) / 2
    out = {"height_px": Hf}

    def rel_y(y):
        return (y - top) / Hf

    # torso levels from the hip line (0) to the shoulder line (1)
    levels = [i / 10 for i in range(11)] + [1.08]
    tw, td = [], []
    for lv in levels:
        y = int(round(hip[1] + (shoulder[1] - hip[1]) * lv))
        r = runs(mf[y])
        seg = [s for s in r if s[0] <= cx <= s[1]]
        if lv > 1.0:
            seg = [(min(s[0] for s in r), max(s[1] for s in r))]  # deltoid to deltoid
        elif seg:
            # where the hanging arm touches the torso the run takes in the arm: no torso width at this level
            ex = sorted([P["el_l"][0], P["el_r"][0]])
            if seg[0][0] <= ex[0] or seg[0][1] >= ex[1]:
                seg = []
        tw.append((seg[0][1] - seg[0][0]) / Hf if seg else None)
        # side view: the same height fraction; the widest run is the torso (the arm hangs within or beside it)
        ys_ = int(round(top_s + rel_y(y) * Hs))
        r2 = runs(ms[ys_])
        td.append(max(e - s for s, e in r2) / Hs if r2 else None)
    out["torso_w"], out["torso_d"] = tw, td
    ts = [0.2, 0.35, 0.5, 0.65, 0.8]
    maxr = int(Hf * 0.06)

    def limb(a, b):
        vals = [width_across(mf, P[a], P[b], t, maxr) for t in ts]
        vals2 = [width_across(mf, P[a.replace("_l", "_r")], P[b.replace("_l", "_r")], t, maxr) for t in ts]
        res = []
        for v1, v2 in zip(vals, vals2):
            vv = [v for v in (v1, v2) if v]
            res.append(float(np.mean(vv)) / Hf if vv else None)
        return res
    out["uarm"] = limb("sh_l", "el_l")
    out["farm"] = limb("el_l", "wr_l")
    out["thigh"] = limb("hip_l", "kn_l")
    out["calf"] = limb("kn_l", "an_l")
    # leg depth from the side at the same height fractions as the front points
    def depth_at(a, b):
        res = []
        for t in ts:
            y = (P[a][1] + (P[b][1] - P[a][1]) * t + P[a.replace("_l", "_r")][1] + (P[b.replace("_l", "_r")][1] - P[a.replace("_l", "_r")][1]) * t) / 2
            ys_ = int(round(top_s + rel_y(y) * Hs))
            r2 = runs(ms[ys_])
            res.append(max(e - s for s, e in r2) / Hs if r2 else None)
        return res
    out["thigh_d"] = depth_at("hip_l", "kn_l")
    out["calf_d"] = depth_at("kn_l", "an_l")
    L = lambda a, b: float(np.mean([np.linalg.norm(P[a] - P[b]),
                                    np.linalg.norm(P[a.replace("_l", "_r")] - P[b.replace("_l", "_r")])])) / Hf
    # arm angles from vertical in the front view (degrees, outward positive), both sides averaged
    def ang(a, b):
        v = P[b] - P[a]
        return float(np.degrees(np.arctan2(abs(v[0]), v[1])))
    out["arm_angles"] = {"uarm": (ang("sh_l", "el_l") + ang("sh_r", "el_r")) / 2,
                         "farm": (ang("el_l", "wr_l") + ang("el_r", "wr_r")) / 2}
    out["lengths"] = {"uarm": L("sh_l", "el_l"), "farm": L("el_l", "wr_l"), "thigh": L("hip_l", "kn_l"),
                      "shin": L("kn_l", "an_l"), "torso": float(np.linalg.norm(shoulder - hip)) / Hf,
                      "shoulder_span": float(np.linalg.norm(P["sh_l"] - P["sh_r"])) / Hf,
                      "hip_y": float(rel_y(hip[1])), "shoulder_y": float(rel_y(shoulder[1]))}
    # head and neck from the face landmarks
    hs = Hf * 0.09
    F = face_points(front, (P["nose"][0] - hs, P["nose"][1] - hs * 1.3, P["nose"][0] + hs, P["nose"][1] + hs * 1.1))
    if F is not None:
        eye_y = (F["eye_l"][1] + F["eye_r"][1]) / 2
        out["head_h"] = float(F["chin"][1] - eye_y) / Hf
        out["face_w"] = float(abs(F["cheek_r"][0] - F["cheek_l"][0])) / Hf
        out["chin_y"] = float(rel_y(F["chin"][1]))
        # neck: the narrowest width (front) and depth (side) between just below the chin and the shoulder line
        # mid-neck: a third of the way from the chin down to the shoulder line, the same anatomical level in
        # every figure (the narrowest row picked the jaw or the trapezius depending on the figure)
        nw, nd = [], []
        for ny in np.linspace(F["chin"][1] + 0.3 * (shoulder[1] - F["chin"][1]),
                              F["chin"][1] + 0.4 * (shoulder[1] - F["chin"][1]), 3):
            r = runs(mf[int(round(ny))])
            seg = [s for s in r if s[0] <= F["chin"][0] <= s[1]]
            if seg:
                nw.append(seg[0][1] - seg[0][0])
            r2 = runs(ms[int(round(top_s + rel_y(ny) * Hs))])
            if r2:
                nd.append(max(e - s for s, e in r2))
        out["neck_w"] = float(np.mean(nw)) / Hf if nw else None
        out["neck_d"] = float(np.mean(nd)) / Hs if nd else None
    if debug:
        from PIL import ImageDraw
        im = Image.open(front).convert("RGB")
        dr = ImageDraw.Draw(im)
        for k, p in P.items():
            dr.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], outline=(255, 0, 0), width=3)
        for lv in levels:
            y = hip[1] + (shoulder[1] - hip[1]) * lv
            dr.line([(0, y), (im.width, y)], fill=(0, 160, 255), width=1)
        if F is not None:
            for p in F["all"][::8]:
                dr.point((p[0], p[1]), fill=(0, 255, 0))
        im.save(debug)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    dbg = a[a.index("--debug") + 1] if "--debug" in a else None
    m = measure(a[0], a[1], dbg)
    json.dump(m, open(a[2], "w"), indent=1)
    def rnd(v):
        if isinstance(v, list):
            return [None if x is None else round(x, 4) for x in v]
        return v
    print("FIT_MEASURE", json.dumps({k: rnd(v) for k, v in m.items() if k not in ("lengths",)}))
