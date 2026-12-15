"""Fit ICT-FaceKit identity coefficients to a reference head (venv, MediaPipe).

    python fit_ict.py <neutral_render_dir> <ref_front.png> <ref_side.png> <out.json> [--lam 1.0] [--rounds 6]

<neutral_render_dir> comes from `blender -b -P ict_head.py -- render none <dir>`. MediaPipe finds the face
landmarks on the neutral ICT render, and each one is tied to the front-most ICT vertex under it, so every
landmark is a fixed linear function of the identity coefficients. The reference landmarks are matched by
alternating a similarity transform (scale, translation) and a ridge-regularised linear solve for the
coefficients. ICT coefficients are standard normal, so the ridge term (lam * |c|^2) keeps the face within the
range of real scanned faces however noisy the landmarks are. The profile adds depth: the front edge of the
reference side view constrains the depth of ICT's midline vertices (brow, nose, lips, chin).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ict_head  # noqa: E402

SKIP = set(range(468, 478)) | {10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 9, 108, 69, 104, 68, 71,
                                 337, 299, 333, 298, 301, 162, 127, 389, 356, 234, 454, 93, 323}


def landmarks(path):
    from fit_face import landmarks as lm  # noqa
    return lm(path)


def to_blender(V):
    return np.c_[V[..., 0], -V[..., 2], V[..., 1]] * 0.01 if V.ndim == 2 else None


def main():
    a = sys.argv[1:]
    ndir, ref_front, ref_side, out = a[:4]
    lam = float(a[a.index("--lam") + 1]) if "--lam" in a else 1.0
    rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else 6
    neutral, ident = ict_head.load()
    cam = json.load(open(os.path.join(ndir, "ict_cam.json")))["cams"]["front"]
    W, H = cam["res"]
    px = cam["ortho_scale"] / max(W, H)
    cx, cy, cz = cam["centre"]
    Ln = landmarks(os.path.join(ndir, "ict_front.png"))
    # jaw outline landmarks lie on the silhouette, not on fixed vertices: fitted separately below
    CONTOUR = [132, 58, 172, 136, 150, 149, 176, 148, 361, 288, 397, 365, 379, 378, 400, 377]
    keep = np.array([i for i in range(468) if i not in SKIP and i not in CONTOUR])
    # landmark -> front-most face vertex under it (face part only, in ICT index space)
    B = to_blender(neutral)
    fa, fb = ict_head.PARTS["face"]
    cand = np.arange(fa, fb + 1)
    vid = []
    for i in keep:
        wx = cx + (Ln[i, 0] - W / 2) * px
        wz = cz - (Ln[i, 1] - H / 2) * px
        d2 = (B[cand, 0] - wx) ** 2 + (B[cand, 2] - wz) ** 2
        near = cand[d2 < 0.0025 ** 2]
        vid.append(near[np.argmin(B[near, 1])] if len(near) else -1)
    vid = np.array(vid)
    ok = vid >= 0
    keep, vid = keep[ok], vid[ok]
    Lr = landmarks(ref_front)
    R = np.c_[Lr[keep, 0], -Lr[keep, 1]]  # reference landmark, y up
    # front projection of a vertex: (x, y) in ICT units
    A0 = neutral[vid][:, :2]                       # (K,2)
    Ai = ident[:, vid, :2]                          # (100,K,2)
    # midline profile vertices: per height bin the front-most (max z) face vertex near x = 0
    mid = cand[np.abs(neutral[cand, 0]) < 0.35]
    bins = np.linspace(neutral[mid, 1].min(), neutral[mid, 1].max(), 70)
    prof = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        s = mid[(neutral[mid, 1] >= b0) & (neutral[mid, 1] < b1)]
        if len(s):
            prof.append(s[np.argmax(neutral[s, 2])])
    prof = np.array(prof)
    from fit_face import profile_edge
    er = profile_edge(ref_side)
    c = np.zeros(100)
    pw = float(a[a.index("--prof") + 1]) if "--prof" in a else 0.5
    for r in range(rounds):
        P = A0 + np.tensordot(c, Ai, axes=1)
        # similarity (scale + translation) mapping model -> reference pixels
        mp, mr = P.mean(0), R.mean(0)
        s = ((P - mp) * (R - mr)).sum() / ((P - mp) ** 2).sum()
        t = mr - s * mp
        # linear system for c: s*(A0 + sum c_i Ai) + t = R
        M = [(s * Ai).reshape(100, -1).T]
        y = [(R - t - s * A0).ravel()]
        wts = [np.ones(y[0].size)]
        # profile rows: reference edge depth at the row of each midline vertex, aligned at the nose tip
        V = neutral + np.tensordot(c, ident, axes=1)
        rows = mr[1] - s * (V[prof, 1] - mp[1]) * 0 - (s * V[prof, 1] + t[1])  # pixel row = -(y_up)
        rows = -(s * V[prof, 1] + t[1])
        d_ref = np.array([er[int(round(q))] if 0 <= q < len(er) and not np.isnan(er[int(round(q))]) else np.nan
                          for q in rows])
        tip_m = np.argmax(V[prof, 2])
        # face rows only: from the brow down to just under the chin (below it the profile is the neck)
        okp = ~np.isnan(d_ref) & (V[prof, 1] > V[prof, 1][np.argmax(V[prof, 2])] - 8.0)
        if okp.sum() > 10 and not np.isnan(d_ref[tip_m]):
            # reference depth in ICT units relative to the nose tip (edge column grows backwards)
            z_ref = V[prof[tip_m], 2] - (d_ref - d_ref[tip_m]) / s
            # in pixels like the landmark rows (s pixels per ICT unit)
            M.append(s * ident[:, prof[okp], 2].T)
            y.append(s * (z_ref[okp] - neutral[prof[okp], 2]))
            wts.append(np.full(okp.sum(), pw))
            perr = np.abs(V[prof[okp], 2] - z_ref[okp]).mean() * 10
            if "--dbg" in a and r == rounds - 1:
                for q in range(0, len(prof), 5):
                    print("PROF y %.1f row %.0f model z %.1f ref z %s" % (V[prof[q], 1] - V[prof[tip_m], 1], rows[q],
                          V[prof[q], 2] - V[prof[tip_m], 2], "%.1f" % (z_ref[q] - V[prof[tip_m], 2]) if okp[q] else "-"))
        else:
            perr = -1
        # jaw outline: at each contour landmark's height, the outermost face vertex (in front of the ear line)
        # must sit at the reference outline's x
        jw = float(a[a.index("--jaw") + 1]) if "--jaw" in a else 2.0
        tipz = V[fa:fb + 1, 2].max()
        jerr = []
        for L in CONTOUR:
            rx, ry = Lr[L, 0], -Lr[L, 1]
            yrow = (ry - t[1]) / s
            sidev = np.sign((rx - t[0]) / s)
            # in front of the ear at ear height; below the ear lobe the jaw angle sits 13-15 cm behind the nose tip
            tipy = V[fa:fb + 1][np.argmax(V[fa:fb + 1, 2]), 1]
            zmin = tipz - (15.5 if yrow < tipy - 3.5 else 11.5)
            sel_ = cand[(np.abs(V[cand, 1] - yrow) < 0.35) & (V[cand, 2] > zmin)]
            if len(sel_) == 0:
                continue
            v = sel_[np.argmax(V[sel_, 0] * sidev)]
            M.append((s * ident[:, v, 0])[None, :])
            y.append(np.array([rx - t[0] - s * neutral[v, 0]]))
            wts.append(np.array([jw]))
            jerr.append(abs(s * V[v, 0] + t[0] - rx))
        Mx = np.vstack(M)
        yx = np.concatenate(y)
        wx = np.concatenate(wts)[:, None]
        c_prev = c
        c = np.linalg.solve((Mx * wx).T @ Mx + lam * np.eye(100) * (s ** 2 if False else 1.0) * Mx.shape[0] / 200,
                            (Mx * wx).T @ yx)
        if r:
            c = 0.5 * c_prev + 0.5 * c  # damped: the jaw outline vertices are re-picked every round
        P = A0 + np.tensordot(c, Ai, axes=1)
        err = np.linalg.norm(s * P + t - R, axis=1)
        iod = np.linalg.norm(Lr[33] - Lr[263])
        print(f"FIT_ICT round {r}: jaw outline error {np.mean(jerr) / iod * 100 if jerr else -1:.1f}% (before), "
              f"profile {perr:.1f} mm over {int(okp.sum())} rows, landmark error {err.mean() / iod * 100:.2f}% of eye span, |c| {np.linalg.norm(c):.2f}, "
              f"max |c_i| {np.abs(c).max():.2f}", flush=True)
    json.dump({"identity": [float(x) for x in c], "lam": lam}, open(out, "w"), indent=1)
    print("FIT_ICT wrote", out, flush=True)


main()
