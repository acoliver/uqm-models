"""Fit a human's body proportions to reference images (venv; drives Blender).

    python fit_body.py <human.json> <ref_front.png> <ref_side.png> [--iters 3] [--work <dir>]

Measures the reference (fit_measure.py), then repeats: build the human with the current fit (build_human.py,
no renders), render it in its rest pose with the arms at the reference's angles (fit_render.py), measure the
render the same way, and multiply each scale factor by (reference / model) ** gain. The factors are written to
<human dir>/fit/fit.json, which human.json "body_fit" points at. A comparison sheet per round goes to the work
directory (reference front, model front, reference side, model side, at the same height).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(TOOLS, "..", "..", "3d"))
BLENDER = os.path.join(ROOT, "blender", "blender")
PY = sys.executable
KEYS = ["torso_w", "torso_d", "uarm", "farm", "thigh", "calf", "thigh_d", "calf_d"]
FIT_FROM = {"torso_sx": "torso_w", "torso_sy": "torso_d", "uarm": "uarm", "farm": "farm", "thigh": "thigh",
            "calf": "calf", "thigh_d": "thigh_d", "calf_d": "calf_d"}


def run(cmd, log):
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(ROOT, "blender_user"), BUILD_HUMAN_ALLOW_BAD_POSE="1"))
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd[:4])}... see {log}")


def measure(front, side, out):
    subprocess.run([PY, os.path.join(TOOLS, "fit_measure.py"), front, side, out], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.load(open(out))


def ratio(r, m):
    if r is None or m is None or m <= 0:
        return 1.0
    return r / m


def sheet(paths, out, h=700):
    def crop(im):
        a = np.asarray(im.convert("RGB")).astype(int)
        m = (np.abs(a - a[2, 2]).max(-1) > 28)
        ys, xs = np.where(m)
        return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    ims = [crop(Image.open(p).convert("RGB")) for p in paths]
    ims = [i.resize((max(1, int(i.width * h / i.height)), h)) for i in ims]
    o = Image.new("RGB", (sum(i.width for i in ims) + 20 * len(ims), h), "white")
    x = 0
    for i in ims:
        o.paste(i, (x, 0))
        x += i.width + 20
    o.save(out, quality=85)


def main():
    a = sys.argv[1:]
    human_json, ref_front, ref_side = (os.path.abspath(p) for p in a[:3])
    iters = int(a[a.index("--iters") + 1]) if "--iters" in a else 3
    gain = float(a[a.index("--gain") + 1]) if "--gain" in a else 0.85
    hdir = os.path.dirname(human_json)
    fdir = os.path.join(hdir, "fit")
    os.makedirs(fdir, exist_ok=True)
    work = os.path.abspath(a[a.index("--work") + 1]) if "--work" in a else os.path.join(ROOT, "scratch", "fit_work")
    os.makedirs(work, exist_ok=True)
    log = os.path.join(work, "fit_body.log")
    ref = measure(ref_front, ref_side, os.path.join(fdir, "ref.json"))
    fit_path = os.path.join(fdir, "fit.json")
    fit = json.load(open(fit_path)) if os.path.exists(fit_path) and "--resume" in a else {
        "torso_sx": [1.0] * 12, "torso_sy": [1.0] * 12, "uarm": [1.0] * 5, "farm": [1.0] * 5, "thigh": [1.0] * 5,
        "calf": [1.0] * 5, "thigh_d": [1.0] * 5, "calf_d": [1.0] * 5, "neck_w": 1.0, "neck_d": 1.0, "head": 1.0,
        "neck_len": 1.0}
    desc = json.load(open(human_json))
    for it in range(iters + 1):
        json.dump(fit, open(fit_path, "w"), indent=1)
        d2 = dict(desc, body_fit=fit_path)
        d2.pop("face_texture", None)
        hj = os.path.join(work, "human.json")
        json.dump(d2, open(hj, "w"), indent=1)
        bdir = os.path.join(work, f"build{it}")
        run([BLENDER, "-b", "--python-exit-code", "1", "-P", os.path.join(TOOLS, "build_human.py"), "--", hj, bdir,
             "--no-render", "--no-export"], log)
        rdir = os.path.join(work, f"render{it}")
        run([BLENDER, "-b", os.path.join(bdir, "human.blend"), "-P", os.path.join(TOOLS, "fit_render.py"), "--",
             rdir, "--rest", "--arms", os.path.join(fdir, "ref.json")], log)
        mod = measure(os.path.join(rdir, "model_front.png"), os.path.join(rdir, "model_side.png"),
                      os.path.join(rdir, "model.json"))
        sheet([ref_front, os.path.join(rdir, "model_front.png"), ref_side, os.path.join(rdir, "model_side.png")],
              os.path.join(work, f"compare{it}.jpg"))
        errs = {}
        for fk, mk in FIT_FROM.items():
            rr = [None if (x is None or y is None or y <= 0) else x / y for x, y in zip(ref[mk], mod[mk])]
            if mk == "uarm":
                rr[0] = rr[1] = None  # next to the shoulder the arm and torso merge in the silhouette
            # levels without a measurement (arm merged with the torso) take the neighbours' ratio
            idx = [i for i, v in enumerate(rr) if v is not None]
            rr = list(np.interp(range(len(rr)), idx, [rr[i] for i in idx])) if idx else [1.0] * len(rr)
            errs[mk] = float(np.mean(np.abs(np.log(rr))))
            if it < iters:
                new = np.array([f * r ** gain for f, r in zip(fit[fk], rr)])
                if fk.startswith("torso"):
                    # neighbouring levels share their factors: single levels hit the belt buckle or the hem
                    pad = np.r_[new[0], new, new[-1]]
                    new = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
                fit[fk] = [float(x) for x in np.clip(new, 0.7, 1.75)]
        nl = (ref["lengths"]["shoulder_y"] - ref["chin_y"]) / max(mod["lengths"]["shoulder_y"] - mod["chin_y"], 1e-4)
        errs["neck_len"] = float(abs(np.log(nl)))
        if it < iters:
            fit["neck_len"] = float(np.clip(fit.get("neck_len", 1.0) * nl ** 1.3, 0.8, 1.8))
        for k in ("neck_w", "neck_d"):
            r = ratio(ref.get(k), mod.get(k))
            if abs(np.log(nl)) > 0.12:
                r = 1.0  # too little neck showing to measure it yet
            errs[k] = float(abs(np.log(r)))
            if it < iters:
                fit[k] = float(np.clip(fit[k] * r ** gain, 0.8, 1.3))
        r = ratio(ref.get("head_h"), mod.get("head_h"))
        errs["head"] = float(abs(np.log(r)))
        if it < iters:
            fit["head"] = float(np.clip(fit["head"] * r ** gain, 0.75, 1.3))
        print(f"FIT_BODY round {it}: mean |log ratio| " + ", ".join(f"{k} {v:.3f}" for k, v in errs.items()),
              flush=True)
    print("FIT_BODY wrote", fit_path, flush=True)


main()
