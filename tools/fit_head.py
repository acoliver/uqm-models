"""Fit the width of the lower face and neck to a reference, row by row (venv; drives Blender).

    python fit_head.py <human.json> <ref_head_front.png> [--iters 2] [--work <dir>]

human.json "body_fit" names the fit.json to update. Each round builds the human (no renders), renders its head
front-on (fit_render.py --head), and measures the outline width at rows from the eye line (f = 0) to the chin
(f = 1) and on into the neck (f up to 1.6), in units of the distance between the outer eye corners, in both the
render and the reference. The ratio per row (reference / model, damped) multiplies fit.json "head_sx", which
fit_shape.py applies as a lateral scale of the head and neck at that height.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_face import landmarks  # noqa: E402

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(TOOLS, "..", "..", "3d"))
BLENDER = os.path.join(ROOT, "blender", "blender")
# face rows only: below the chin the outline of a photo is neck plus the trapezius slope, which widened the neck
# into a bull neck when fitted
FS = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.1]


def outline(path):
    """Widths at FS rows (eye spans) and, for a render with fit_cams.json, the world z of eye line and chin."""
    L = landmarks(path)
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    bg = np.median(a[:5].reshape(-1, 3), 0)
    m = np.abs(a - bg).max(-1) > 28
    ey = (L[33, 1] + L[263, 1]) / 2
    ch = L[152, 1]
    span = np.linalg.norm(L[33] - L[263])
    cx = L[1, 0]
    w = []
    for f in FS:
        y = int(round(ey + f * (ch - ey)))
        if not 0 <= y < m.shape[0]:
            w.append(np.nan)
            continue
        d = np.diff(np.r_[0, m[y].astype(int), 0])
        runs = [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if s <= cx <= e]
        w.append((runs[0][1] - runs[0][0]) / span if runs else np.nan)
    return np.array(w), ey, ch


def run(cmd, log):
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(ROOT, "blender_user"),
                                    BUILD_HUMAN_ALLOW_BAD_POSE="1"))
    if r.returncode:
        raise SystemExit(f"failed: {cmd[:5]} (see {log})")


def main():
    a = sys.argv[1:]
    human_json, ref = os.path.abspath(a[0]), os.path.abspath(a[1])
    iters = int(a[a.index("--iters") + 1]) if "--iters" in a else 2
    work = os.path.abspath(a[a.index("--work") + 1]) if "--work" in a else os.path.join(ROOT, "scratch", "fit_head")
    os.makedirs(work, exist_ok=True)
    log = os.path.join(work, "fit_head.log")
    desc = json.load(open(human_json))
    fit_path = os.path.join(os.path.dirname(human_json), desc["body_fit"])
    wr, _, _ = outline(ref)
    for it in range(iters + 1):
        fit = json.load(open(fit_path))
        d2 = dict(desc, body_fit=fit_path)
        d2.pop("face_texture", None)
        d2.pop("hair_strands", None)
        hj = os.path.join(work, "human.json")
        json.dump(d2, open(hj, "w"), indent=1)
        b = os.path.join(work, f"b{it}")
        run([BLENDER, "-b", "--python-exit-code", "1", "-P", os.path.join(TOOLS, "build_human.py"), "--", hj, b,
             "--no-render", "--no-export"], log)
        r = os.path.join(work, f"r{it}")
        run([BLENDER, "-b", os.path.join(b, "human.blend"), "-P", os.path.join(TOOLS, "fit_render.py"), "--", r,
             "--rest", "--head"], log)
        wm, ey, ch = outline(os.path.join(r, "head_front.png"))
        cam = json.load(open(os.path.join(r, "fit_cams.json")))["cams"]["head_front"]
        px = cam["ortho_scale"] / max(cam["res"])
        eye_z = cam["centre"][2] - (ey - cam["res"][1] / 2) * px
        chin_z = cam["centre"][2] - (ch - cam["res"][1] / 2) * px
        ratio = np.where(np.isnan(wr) | np.isnan(wm), 1.0, wr / np.where(np.isnan(wm), 1, wm))
        print(f"FIT_HEAD round {it}: model " + " ".join(f"{x:.2f}" for x in wm) + " | ref " +
              " ".join(f"{x:.2f}" for x in wr) + f" | mean |log| {np.nanmean(np.abs(np.log(ratio))):.3f}", flush=True)
        if it == iters:
            break
        hs = fit.get("head_sx") or {"f": [-0.3] + FS, "sx": [1.0] * (len(FS) + 1)}
        ratio[-1] = 1.0  # the last row only fades the correction out under the chin
        # the rows are measured on the current shape; keep the eye and chin heights of the unscaled head
        hs.setdefault("eye_z", eye_z)
        hs.setdefault("chin_z", chin_z)
        hs["sx"] = [hs["sx"][0]] + [float(np.clip(s * r ** 0.85, 0.75, 1.4)) for s, r in zip(hs["sx"][1:], ratio)]
        fit["head_sx"] = hs
        fit.pop("_dir", None)
        json.dump(fit, open(fit_path, "w"), indent=1)
    print("FIT_HEAD wrote", fit_path, flush=True)


if __name__ == "__main__":
    main()
