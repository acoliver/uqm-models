"""Fit the recipient face region to a donor surface and carry donor expression keys across.

Pipeline: MediaPipe landmark pairs -> similarity alignment of the donor -> eyelid and lip rim correspondence
-> injective coarse-to-fine space warp of the recipient head (warp.py) -> per-key deltas from facing
closest points, rim correspondence and a harmonic fill.
"""
from __future__ import annotations

import json

import numpy as np

from .config import TransferConfig, TransferSettings
from .geometry import SurfaceQuery, fit_similarity_robust, harmonic_extend, interpolate_at, topology_report
from .geometry import vertex_normals
from .landmarks import LID_PAIRS, LIP_MIDLINE, MOUTH_CORNERS, OrthoCamera, pair_landmark_indices
from .landmarks import pick_front_vertices
from .rims import boundary_loops, match_rim, opening_loop, opening_rims, outward_ring, split_at_corners
from .warp import fit_warp


def transfer_keys(fitted_co, tris, region, donor: SurfaceQuery, donor_deltas, settings: TransferSettings,
                  fixed=None, match=None):
    """Per-key deltas for every recipient vertex. Region vertices (limited to `match` when given) with a
    facing donor surface within `max_distance` interpolate the donor deltas; `fixed` = (vertices, a, b, t)
    pins vertices to explicit donor points; the rest of the region is a harmonic fill; outside is zero."""
    fitted_co = np.asarray(fitted_co, float)
    n = len(fitted_co)
    region = np.asarray(region, bool)
    donor_deltas = np.asarray(donor_deltas, float)
    K = donor_deltas.shape[0]
    rid = np.where(region & (True if match is None else np.asarray(match, bool)))[0]
    N = vertex_normals(fitted_co, tris)
    corr = donor.closest(fitted_co[rid], N[rid], settings.min_normal_dot, settings.max_distance)
    known = np.zeros(n, bool)
    known[rid[corr.valid]] = True
    vals = np.zeros((n, K, 3))
    sub = interpolate_at(donor_deltas, donor.tris, corr)  # (K, m, 3)
    vals[rid[corr.valid]] = np.transpose(sub[:, corr.valid], (1, 0, 2))
    n_fixed = 0
    if fixed is not None:
        fv, fa, fb, ft = (np.asarray(x) for x in fixed)
        keep = region[fv]
        fv, fa, fb, ft = fv[keep], fa[keep], fb[keep], ft[keep]
        fd = (1 - ft)[None, :, None] * donor_deltas[:, fa] + ft[None, :, None] * donor_deltas[:, fb]
        vals[fv] = np.transpose(fd, (1, 0, 2))
        known[fv] = True
        n_fixed = int(len(fv))
    filled = harmonic_extend(n, tris, region, known, vals)
    out = np.transpose(filled, (1, 0, 2))
    out[:, ~region] = 0.0
    report = {"matched_vertices": int(known.sum()), "filled_vertices": int(region.sum() - known.sum()),
              "fixed_vertices": n_fixed}
    return out, report


def donor_face_mask(co, in_range, eye_y: float, face_depth: float) -> np.ndarray:
    """Donor vertices used as the shape target: inside the configured range and in front of a coronal plane
    `face_depth` behind the eyes, which leaves out ears, scalp sides and the back of the head."""
    return np.asarray(in_range, bool) & (np.asarray(co)[:, 1] < eye_y + face_depth)


def recipient_candidates(skin, fit_weight, visible, protected, min_weight: float) -> np.ndarray:
    """Recipient vertices that seek the donor surface: visible skin fully on the fit groups, not protected."""
    return (np.asarray(skin, bool) & (np.asarray(fit_weight) >= min_weight) & np.asarray(visible, bool)
            & ~np.asarray(protected, bool))


def _stats(a: np.ndarray):
    a = np.asarray(a, float)
    if not len(a):
        return None
    return {"count": int(len(a)), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def components(n: int, tris: np.ndarray) -> np.ndarray:
    from scipy.sparse.csgraph import connected_components
    from .geometry import adjacency

    return connected_components(adjacency(n, tris), directed=False)[1]


def landmark_pairs(body: dict, face: dict, body_px: np.ndarray, face_px: np.ndarray, cfg: TransferConfig,
                   body_candidates: np.ndarray, face_candidates: np.ndarray):
    keep = np.array(pair_landmark_indices())
    bcam = OrthoCamera.from_json(body["camera"])
    fcam = OrthoCamera.from_json(face["camera"])
    bv = pick_front_vertices(body["co"], body_candidates, *bcam.pixels_to_world_xz(body_px[keep]),
                             radius=cfg.landmark_radius)
    fv = pick_front_vertices(face["co"], face_candidates, *fcam.pixels_to_world_xz(face_px[keep]),
                             radius=cfg.landmark_radius)
    ok = (bv >= 0) & (fv >= 0)
    return keep[ok], bv[ok], fv[ok]


def _lm_centre(co, lm_ids, verts, ids):
    pts = [co[v] for i, v in zip(lm_ids, verts) if i in ids]
    if not pts:
        raise ValueError(f"landmarks {sorted(ids)} were not paired")
    return np.mean(pts, axis=0)


def opening_regions(co, centres: dict, corners, radius_eye=0.02) -> dict:
    """Spatial regions holding each opening's pocket: spheres at the eyes, a box spanning the mouth corners."""
    co = np.asarray(co)
    regions = {k: np.linalg.norm(co - centres[k], axis=1) < radius_eye for k in ("eye_a", "eye_b")}
    c = centres["mouth"]
    half = 0.5 * abs(co[corners[1], 0] - co[corners[0], 0]) + 0.006
    regions["mouth"] = ((np.abs(co[:, 0] - c[0]) < half) & (np.abs(co[:, 2] - c[2]) < 0.008)
                        & (np.abs(co[:, 1] - c[1]) < 0.015))
    return regions


def donor_rims(co, tris, skin, fit_range, mouth_interior_range, centres: dict) -> dict:
    """(inner ring, outer ring) per opening on the donor. Eyes: the skin's hole loop nearest each eye and the
    ring outside it. Mouth: the first ring of the mouth-interior range and the face ring bordering it."""
    stris = tris[skin[tris].all(1)]
    loops = boundary_loops(stris)
    rims = {}
    for name in ("eye_a", "eye_b"):
        hole = min(loops, key=lambda l: np.linalg.norm(co[l].mean(0) - centres[name]))
        mask = np.zeros(len(co), bool)
        mask[hole] = True
        rims[name] = (hole, outward_ring(stris, mask))
    idx = np.arange(len(co))
    face = (idx >= fit_range[0]) & (idx <= fit_range[1])
    inner = (idx >= mouth_interior_range[0]) & (idx <= mouth_interior_range[1])
    rims["mouth"] = (opening_loop(tris, inner, face), outward_ring(tris, inner, face))
    return rims


def run_transfer(body: dict, face: dict, body_px: np.ndarray, face_px: np.ndarray, cfg: TransferConfig) -> dict:
    """Whole numeric stage. `body` and `face` are the arrays written by blender_extract.py."""
    bco = np.asarray(body["co"], float)
    btris = np.asarray(body["tris"], np.int64)
    skin = np.asarray(body["skin"], bool)
    visible = np.asarray(body["visible"], bool)
    fit_w = np.asarray(body["fit_weight"], float)
    stris = btris[skin[btris].all(1)]
    n = len(bco)
    free = skin & (fit_w > 0)
    nrm = vertex_normals(bco, stris)
    seek = recipient_candidates(skin, fit_w, visible, body["protected"], cfg.candidate_min_weight)
    body_cand = np.where(seek & (nrm[:, 1] < -0.2))[0]

    fco = np.asarray(face["co"], float)
    ftris = np.asarray(face["tris"], np.int64)
    comp = components(len(fco), ftris)
    fskin = comp == np.bincount(comp).argmax()
    a, b = cfg.donor_fit_range
    fit_vert = np.zeros(len(fco), bool)
    fit_vert[a:b + 1] = True
    fit_vert &= fskin
    fnrm = vertex_normals(fco, ftris[fskin[ftris].all(1)])
    face_cand = np.where(fit_vert & (fnrm[:, 1] < -0.2))[0]

    lm_ids, bv, fv = landmark_pairs(body, face, body_px, face_px, cfg, body_cand, face_cand)
    sim, keep = fit_similarity_robust(fco[fv], bco[bv], cfg.landmark_reject_distance)
    lm_ids, bv, fv = lm_ids[keep], bv[keep], fv[keep]
    aligned = sim.apply(fco)
    initial_gap = np.linalg.norm(aligned[fv] - bco[bv], axis=1) * 1000

    # openings: recipient rims from visibility, donor rims from topology, matched by arc length
    centres = {"eye_a": _lm_centre(bco, lm_ids, bv, set(LID_PAIRS[0])),
               "eye_b": _lm_centre(bco, lm_ids, bv, set(LID_PAIRS[1])),
               "mouth": _lm_centre(bco, lm_ids, bv, set(LIP_MIDLINE) | set(MOUTH_CORNERS))}
    corner_ix = [k for k, i in enumerate(lm_ids) if i in MOUTH_CORNERS]
    if len(corner_ix) != 2:
        raise ValueError("both mouth-corner landmarks are needed to bound the mouth rim")
    rrims = opening_rims(stris, visible, {k: r & skin for k, r in
                                          opening_regions(bco, centres, bv[corner_ix]).items()})
    drims = donor_rims(aligned, ftris, fskin, cfg.donor_fit_range, cfg.donor_mouth_interior_range, centres)
    rim_v, rim_a, rim_b, rim_t = [], [], [], []
    rim_report = {}
    for name in ("eye_a", "eye_b", "mouth"):
        rim_report[name] = []
        for rloop, dloop in zip(rrims[name], drims[name]):
            m = match_rim(bco[rloop], aligned[dloop])
            rim_v.append(rloop)
            rim_a.append(dloop[m.a])
            rim_b.append(dloop[m.b])
            rim_t.append(m.t)
            rim_report[name].append({"recipient_vertices": int(len(rloop)), "donor_vertices": int(len(dloop)),
                                     "initial_gap_mm": _stats(np.linalg.norm(m.points(aligned[dloop])
                                                                             - bco[rloop], axis=1) * 1000)})
    rim_v, rim_a, rim_b, rim_t = (np.concatenate(x) for x in (rim_v, rim_a, rim_b, rim_t))
    rim_pos = (1 - rim_t)[:, None] * aligned[rim_a] + rim_t[:, None] * aligned[rim_b]

    eye_y = float(np.mean([centres["eye_a"][1], centres["eye_b"][1]]))
    target_vert = donor_face_mask(aligned, fit_vert, eye_y, cfg.face_depth)
    target = SurfaceQuery(aligned, ftris[target_vert[ftris].all(1)])
    D, fit_report = fit_warp(bco, stris, free, seek, target, bv, aligned[fv], cfg.warp, rim_v, rim_pos)
    pocket = free & ~visible
    fitted = bco + D

    key_names = list(face["key_names"])
    deltas = np.asarray(face["key_deltas"], float)  # (K, nf, 3) in donor space
    aligned_deltas = sim.apply_vectors(deltas.reshape(-1, 3)).reshape(deltas.shape)
    donor = SurfaceQuery(aligned, ftris[fskin[ftris].all(1)])
    key_d, transfer_report = transfer_keys(fitted, stris, free, donor, aligned_deltas, cfg.transfer,
                                           fixed=(rim_v, rim_a, rim_b, rim_t), match=~pocket)

    # donor accessory parts (eyes, teeth, gums): every non-skin component, carried by the alignment
    pidx = np.where(~fskin)[0]
    remap = -np.ones(len(fco), np.int64)
    remap[pidx] = np.arange(len(pidx))
    ptris = remap[ftris[(~fskin)[ftris].all(1)]]
    part_comp = comp[pidx]
    part_eye = np.zeros(len(pidx), bool)
    for c in np.unique(part_comp):
        m = part_comp == c
        centre = aligned[pidx[m]].mean(0)
        part_eye[m] = any(np.linalg.norm(centre - centres[k]) < 0.025 for k in ("eye_a", "eye_b"))

    # visible margins (outer rim rings) for aperture and width measurements
    measure = {}
    for name in ("eye_a", "eye_b", "mouth"):
        loop = rrims[name][1]
        up, lo = split_at_corners(fitted[loop])
        measure[name] = {"upper": loop[up].tolist(), "lower": loop[lo].tolist(),
                         "corners": [int(loop[up[0]]), int(loop[up[-1]])]}

    # the donor's own motion near each opening, the reference for judging transferred isolation
    donor_motion = {}
    dskin = np.where(fskin)[0]
    for k, name in enumerate(key_names):
        mag = np.linalg.norm(aligned_deltas[k, dskin], axis=1) * 1000
        donor_motion[name] = {
            region: float(mag[np.linalg.norm(aligned[dskin] - centres[c], axis=1) < r].max(initial=0.0))
            for region, c, r in (("eye_a", "eye_a", 0.016), ("eye_b", "eye_b", 0.016), ("mouth", "mouth", 0.024))}

    report = {
        "landmark_pairs": int(len(bv)),
        "alignment": {"scale": float(sim.scale), "rotation": sim.rotation.tolist(),
                      "translation": sim.translation.tolist(),
                      "landmark_gap_after_alignment_mm": _stats(initial_gap)},
        "recipient": {"vertices": int(n), "skin_vertices": int(skin.sum()), "free_vertices": int(free.sum()),
                      "seeking_vertices": int(seek.sum()), "pocket_vertices": int(pocket.sum()),
                      "skin_topology": topology_report(stris)},
        "donor": {"vertices": int(len(fco)), "skin_vertices": int(fskin.sum()), "fit_vertices": int(fit_vert.sum()),
                  "target_vertices": int(target_vert.sum()), "part_vertices": int(len(pidx)),
                  "keys": len(key_names)},
        "rims": rim_report,
        "fit": fit_report,
        "transfer": transfer_report,
        "measure_vertices": measure,
    }
    return {
        "displacement": D,
        "key_names": np.array(key_names),
        "key_deltas": key_d.astype(np.float32),
        "part_co": aligned[pidx],
        "part_tris": ptris,
        "part_component": part_comp,
        "part_is_eye": part_eye,
        "part_key_deltas": aligned_deltas[:, pidx].astype(np.float32),
        "free": free,
        "rim_vertices": rim_v,
        "measure_vertices_json": np.array(json.dumps(measure)),
        "donor_motion_json": np.array(json.dumps(donor_motion)),
        "centres_json": np.array(json.dumps({k: v.tolist() for k, v in centres.items()})),
        "landmark_ids": lm_ids,
        "landmark_body": bv,
        "landmark_target": aligned[fv],
        "report": report,
    }
