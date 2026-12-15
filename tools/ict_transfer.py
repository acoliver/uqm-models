"""Give an MPFB head the shape of a fitted ICT-FaceKit head (venv).

    python ict_transfer.py <mpfb_render_dir> <ict_render_dir> <out.npz> [--debug]

<mpfb_render_dir>: fit_render.py --rest --head --verts on a build with the body fit and no face fit.
<ict_render_dir>:  ict_head.py render <coeffs.json> (the fitted ICT head).
The two heads have different topologies, so they are matched through MediaPipe landmarks found on both front
renders: (1) a similarity transform puts the ICT head on the MPFB head (landmark pairs, least squares with
scale); (2) a smooth radial-basis warp moves the MPFB face so its landmarks land on ICT's; (3) every outward-
facing MPFB skin vertex of the face snaps to the nearest point of the ICT surface, fading out where the surfaces
are far apart (ears, scalp, neck) and skipping inward-facing skin (mouth cavity, eye sockets), so lips, lids and
the mouth interior keep MPFB's layout. The displacement is smoothed over the mesh and written for every MPFB
vertex (hidden helper vertices that fit eyes and teeth follow the nearest skin), as fit.json "face_disp".
"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_face import SKIP, landmarks  # noqa: E402
import ict_head  # noqa: E402


def pix_to_world(L, cam):
    W, H = cam["res"]
    px = cam["ortho_scale"] / max(W, H)
    cx, _, cz = cam["centre"]
    return cx + (L[:, 0] - W / 2) * px, cz - (L[:, 1] - H / 2) * px


def front_vertex(co, cand, wx, wz, r=0.006):
    out = []
    for x, z in zip(wx, wz):
        d2 = (co[cand, 0] - x) ** 2 + (co[cand, 2] - z) ** 2
        near = cand[d2 < r * r]
        out.append(near[np.argmin(co[near, 1])] if len(near) else -1)
    return np.array(out)


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def rbf(P, D, Q, sigma=0.03, reg=0.3, merge=0.01):
    """Smooth landmark warp: landmarks are merged onto a `merge` grid and the fit is regularised, since hundreds
    of controls millimetres apart make the exact solution oscillate by centimetres."""
    cell = np.floor(P / merge).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    cnt = np.bincount(inv, minlength=m)[:, None]
    P2, D2 = np.zeros((m, 3)), np.zeros((m, 3))
    np.add.at(P2, inv, P)
    np.add.at(D2, inv, D)
    P, D = P2 / cnt, D2 / cnt
    K = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / sigma ** 2) + reg * np.eye(len(P))
    Wt = np.linalg.solve(K, D)
    out = np.zeros_like(Q)
    for c in range(0, len(Q), 4000):
        k = np.exp(-((Q[c:c + 4000, None] - P[None]) ** 2).sum(-1) / sigma ** 2)
        out[c:c + 4000] = k @ Wt
    return out


def main():
    a = sys.argv[1:]
    mdir, idir, out = a[:3]
    M = np.load(os.path.join(mdir, "verts.npz"))
    co, nrm, inb, head, tris = M["co"], M["nrm"], M["body"], M["head"], M["tris"]
    mcam = json.load(open(os.path.join(mdir, "fit_cams.json")))["cams"]["head_front"]
    icam_all = json.load(open(os.path.join(idir, "ict_cam.json")))
    icam, iidx = icam_all["cams"]["front"], np.array(icam_all["index"])
    iv = np.load(os.path.join(idir, "ict_verts.npy"))  # rendered ICT parts, Blender coords
    fa, fb = ict_head.PARTS["face"]
    ha, hb = ict_head.PARTS["head"]
    is_face = (iidx >= fa) & (iidx <= fb)
    is_surf = is_face | ((iidx >= ha) & (iidx <= hb))
    Lm = landmarks(os.path.join(mdir, "head_front.png"))
    Li = landmarks(os.path.join(idir, "ict_front.png"))
    keep = np.array([i for i in range(468) if i not in SKIP])
    mc = np.where(inb & (head > 0.5) & (nrm[:, 1] < -0.2))[0]
    mv = front_vertex(co, mc, *pix_to_world(Lm[keep], mcam))
    ic = np.where(is_face)[0]
    ivx = front_vertex(iv, ic, *pix_to_world(Li[keep], icam))
    ok = (mv >= 0) & (ivx >= 0)
    mv, ivx = mv[ok], ivx[ok]
    s, R, t = umeyama(iv[ivx], co[mv])
    for _ in range(2):  # drop pairs that still disagree by more than 12 mm (a landmark on the wrong surface)
        gap = np.linalg.norm((s * (R @ iv[ivx].T)).T + t - co[mv], axis=1)
        good = gap < 0.012
        mv, ivx = mv[good], ivx[good]
        s, R, t = umeyama(iv[ivx], co[mv])
    ia = (s * (R @ iv.T)).T + t
    err0 = np.linalg.norm(ia[ivx] - co[mv], axis=1).mean() * 1000
    # coarse: landmark warp over the head
    reg = inb & (head > 0.05)
    sel = np.where(reg)[0]
    d = np.zeros_like(co)
    d[sel] = rbf(co[mv], ia[ivx] - co[mv], co[sel]) * np.clip(head[sel], 0, 1)[:, None]
    p1 = co + d
    # fine: snap outward-facing face skin onto the ICT surface
    hc = co[mv].mean(0) + np.array([0, 0.06, 0])  # roughly the middle of the skull behind the face
    tree = cKDTree(ia[is_surf])
    surf = ia[is_surf]
    dist, k = tree.query(p1[sel], k=4)
    w_ = 1 / np.maximum(dist, 1e-5)
    near = (surf[k] * w_[..., None]).sum(1) / w_.sum(1, keepdims=True)
    snap = near - p1[sel]
    dd = np.linalg.norm(snap, axis=1)
    outward = ((nrm[sel] * (p1[sel] - hc)).sum(1) / np.maximum(np.linalg.norm(p1[sel] - hc, axis=1), 1e-6))
    wt = np.clip((0.03 - dd) / 0.01, 0, 1) * np.clip((outward - 0.1) / 0.2, 0, 1) * np.clip(head[sel], 0, 1)
    # the face and jaw: full in front of the ear line, fading out over the 3 cm behind it
    ear_y = hc[1] + 0.02
    front = np.clip((ear_y - p1[sel, 1]) / 0.03, 0, 1)
    wt *= front
    fine = np.zeros_like(co)
    fine[sel] = snap * wt[:, None]
    # smooth the fine field over the mesh (umbrella averaging), keeping it zero outside the head region
    n = len(co)
    E = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    E = np.vstack([E, E[:, ::-1]])
    deg = np.bincount(E[:, 0], minlength=n).astype(float)
    for _ in range(6):
        acc = np.zeros_like(fine)
        np.add.at(acc, E[:, 0], fine[E[:, 1]])
        avg = acc / np.maximum(deg, 1)[:, None]
        fine = np.where(reg[:, None], 0.5 * fine + 0.5 * avg, 0)
    disp = d + fine
    # hidden helper geometry (eyes, teeth, tongue fitting) follows the nearest skin
    skin = np.where(inb)[0]
    hidden = np.where(~inb)[0]
    _, j = cKDTree(co[skin]).query(co[hidden])
    disp[hidden] = disp[skin[j]]
    np.savez(out, disp=disp)
    fin = np.linalg.norm((co + disp)[mv] - ia[ivx], axis=1).mean() * 1000
    print(f"ICT_TRANSFER pairs {len(mv)} of {ok.sum()}, align scale {s:.3f}, landmark gap {err0:.1f} mm -> {fin:.1f} mm, "
          f"snapped {int((wt > 0.5).sum())} vertices, max displacement {np.abs(disp).max() * 1000:.1f} mm", flush=True)


if __name__ == "__main__":
    main()
