"""Shape-fit and expression-transfer contracts on synthetic surfaces with known answers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_transfer.config import TransferSettings  # noqa: E402
from human_transfer.fit import transfer_keys  # noqa: E402
from human_transfer.geometry import SurfaceQuery, flipped_triangles, region_motion  # noqa: E402
from human_transfer.landmarks import (  # noqa: E402
    LID_PAIRS,
    LIP_MIDLINE,
    OrthoCamera,
    pair_landmark_indices,
    pick_front_vertices,
)

from test_human_transfer_geometry import grid  # noqa: E402


def bump(xy):
    r2 = (xy ** 2).sum(1)
    return 0.01 * np.exp(-r2 / 0.03 ** 2)


def donor_surface():
    co, tris = grid(41, 0.12)
    co[:, 2] = bump(co[:, :2])
    deltas = np.zeros((2, len(co), 3))
    blink = (np.abs(co[:, 0] - 0.03) < 0.015) & (np.abs(co[:, 1]) < 0.015)
    jaw = (np.abs(co[:, 0] + 0.03) < 0.015) & (np.abs(co[:, 1]) < 0.015)
    deltas[0, blink, 2] = -0.004
    deltas[1, jaw, 1] = 0.006
    return co, tris, deltas


def recipient_surface():
    co, tris = grid(31, 0.2)
    r = np.linalg.norm(co[:, :2], axis=1)
    return co, tris, r < 0.075


def test_transfer_keys_follows_donor_regions_and_keeps_them_independent():
    rco, rtris, free = recipient_surface()
    dco, dtris, deltas = donor_surface()
    query = SurfaceQuery(dco, dtris)
    fitted = rco.copy()
    fitted[:, 2] = np.where(free, bump(rco[:, :2]), 0.0)
    out, report = transfer_keys(fitted, rtris, free, query, deltas, TransferSettings())
    assert out.shape == (2, len(rco), 3)
    assert np.all(out[:, ~free] == 0.0)
    a = free & (np.abs(rco[:, 0] - 0.03) < 0.008) & (np.abs(rco[:, 1]) < 0.008)
    b = free & (np.abs(rco[:, 0] + 0.03) < 0.008) & (np.abs(rco[:, 1]) < 0.008)
    assert a.any() and b.any()
    assert np.allclose(out[0, a, 2], -0.004, atol=1e-4)
    motion_blink = region_motion(out[0], {"a": a, "b": b})
    motion_jaw = region_motion(out[1], {"a": a, "b": b})
    assert motion_blink["a"] > 3.5 and motion_blink["b"] < 0.05
    assert motion_jaw["b"] > 5.5 and motion_jaw["a"] < 0.05
    assert report["matched_vertices"] + report["filled_vertices"] == int(free.sum())


def test_transfer_keys_fills_unmatched_vertices_smoothly():
    rco, rtris, free = recipient_surface()
    dco, dtris, deltas = donor_surface()
    query = SurfaceQuery(dco, dtris)
    fitted = rco.copy()
    fitted[:, 2] = np.where(free, bump(rco[:, :2]), 0.0)
    pocket = free & (np.abs(rco[:, 0] - 0.03) < 0.004) & (np.abs(rco[:, 1]) < 0.004)
    fitted[pocket, 2] -= 0.02  # an inner pocket far behind the donor surface
    out, report = transfer_keys(fitted, rtris, free, query, deltas, TransferSettings())
    assert report["filled_vertices"] >= int(pocket.sum())
    assert np.all(out[0, pocket, 2] < -0.003)


def test_orthographic_camera_maps_pixels_to_world_like_blender():
    cam = OrthoCamera(centre=(0.1, -1.0, 1.6), ortho_scale=0.3, resolution=(600, 400))
    x, z = cam.pixels_to_world_xz(np.array([[300.0, 200.0], [600.0, 200.0], [300.0, 0.0]]))
    assert np.allclose(x, [0.1, 0.25, 0.1])
    assert np.allclose(z, [1.6, 1.6, 1.7])


def test_pick_front_vertices_takes_frontmost_candidate_or_reports_missing():
    co = np.array([[0.0, -0.10, 0.0], [0.0, -0.12, 0.0], [0.001, -0.2, 0.0], [0.5, -0.3, 0.0]])
    cand = np.array([0, 1, 3])
    idx = pick_front_vertices(co, cand, np.array([0.0, 0.2]), np.array([0.0, 0.0]), radius=0.006)
    assert idx.tolist() == [1, -1]


def test_landmark_pairs_exclude_iris_and_inner_lips_but_keep_measurement_points():
    keep = set(pair_landmark_indices())
    assert not keep & set(range(468, 478))
    assert 13 not in keep and 14 not in keep
    assert not {234, 454, 152, 127, 356} & keep  # silhouette points pick ears or neck from the front
    assert {1, 61, 291}.issubset(keep)
    for upper, lower in LID_PAIRS:
        assert upper in keep and lower in keep
    assert set(LIP_MIDLINE).issubset(keep)


def test_donor_face_mask_stops_at_the_face_depth_plane():
    from human_transfer.fit import donor_face_mask

    co = np.array([[0, -0.10, 0], [0, -0.06, 0], [0, -0.03, 0], [0.5, -0.10, 0]])
    in_range = np.array([True, True, True, False])
    mask = donor_face_mask(co, in_range, eye_y=-0.09, face_depth=0.045)
    assert mask.tolist() == [True, True, False, False]


def test_recipient_candidates_need_visibility_full_fit_weight_and_no_protection():
    from human_transfer.fit import recipient_candidates

    skin = np.array([1, 1, 1, 1, 1, 0], bool)
    fit_w = np.array([1.0, 1.0, 0.5, 1.0, 1.0, 1.0])
    visible = np.array([1, 0, 1, 1, 1, 1], bool)
    protected = np.array([0, 0, 0, 1, 0, 0], bool)
    out = recipient_candidates(skin, fit_w, visible, protected, min_weight=0.99)
    assert out.tolist() == [True, False, False, False, True, False]


def test_transfer_keys_uses_fixed_rim_correspondence_over_closest_point():
    rco, rtris, free = recipient_surface()
    dco, dtris, deltas = donor_surface()
    query = SurfaceQuery(dco, dtris)
    fitted = rco.copy()
    fitted[:, 2] = np.where(free, bump(rco[:, :2]), 0.0)
    v = int(np.where(free & (np.abs(rco[:, 0] + 0.03) < 0.004) & (np.abs(rco[:, 1]) < 0.004))[0][0])
    src = int(np.where((np.abs(dco[:, 0] - 0.03) < 0.002) & (np.abs(dco[:, 1]) < 0.002))[0][0])
    fixed = (np.array([v]), np.array([src]), np.array([src]), np.array([0.0]))
    out, report = transfer_keys(fitted, rtris, free, query, deltas, TransferSettings(), fixed=fixed)
    assert out[0, v, 2] == pytest.approx(-0.004)  # the blink delta of the donor point, not the jaw delta nearby
    assert out[1, v, 1] == pytest.approx(0.0)
    assert report["fixed_vertices"] == 1


def test_transfer_keys_match_mask_leaves_excluded_vertices_to_the_fill():
    rco, rtris, free = recipient_surface()
    dco, dtris, deltas = donor_surface()
    query = SurfaceQuery(dco, dtris)
    fitted = rco.copy()
    fitted[:, 2] = np.where(free, bump(rco[:, :2]), 0.0)
    pocket = free & (np.abs(rco[:, 0] - 0.03) < 0.004) & (np.abs(rco[:, 1]) < 0.004)
    out, report = transfer_keys(fitted, rtris, free, query, deltas, TransferSettings(), match=~pocket)
    assert report["filled_vertices"] >= int(pocket.sum())
