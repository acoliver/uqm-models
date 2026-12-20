"""Geometry contracts for the optional face-to-body shape and expression transfer tool."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_transfer.geometry import (  # noqa: E402
    SurfaceQuery,
    closest_point_triangle,
    edge_set,
    fit_similarity,
    fit_similarity_robust,
    flipped_triangles,
    harmonic_extend,
    interpolate_at,
    region_motion,
    solve_displacement,
    topology_report,
    vertex_normals,
)


def grid(n=11, size=1.0, z=0.0, flip=False):
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    co = np.column_stack([X.ravel(), Y.ravel(), np.full(n * n, z)])
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            tris += [(a, b, c), (a, c, d)]
    tris = np.array(tris)
    if flip:
        tris = tris[:, ::-1]
    return co, tris


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def test_similarity_recovers_scale_rotation_and_translation():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(12, 3))
    R = rotation([0.2, 1.0, 0.3], 0.7)
    dst = 1.37 * src @ R.T + np.array([0.1, -2.0, 1.5])
    sim = fit_similarity(src, dst)
    assert sim.scale == pytest.approx(1.37, rel=1e-9)
    assert np.allclose(sim.rotation, R, atol=1e-9)
    assert np.allclose(sim.apply(src), dst, atol=1e-9)
    assert np.allclose(sim.apply_vectors(src[1:] - src[:1]), dst[1:] - dst[:1], atol=1e-9)


def test_similarity_never_reflects_mirrored_input():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(10, 3))
    dst = src * np.array([-1.0, 1.0, 1.0])
    sim = fit_similarity(src, dst)
    assert np.linalg.det(sim.rotation) == pytest.approx(1.0)
    assert np.abs(sim.apply(src) - dst).max() > 1e-3


def test_similarity_rejects_too_few_or_collinear_points():
    with pytest.raises(ValueError, match="at least three"):
        fit_similarity(np.zeros((2, 3)), np.zeros((2, 3)))
    line = np.column_stack([np.arange(5.0), np.zeros(5), np.zeros(5)])
    with pytest.raises(ValueError, match="collinear"):
        fit_similarity(line, line)


def test_robust_similarity_drops_wrong_surface_pairs():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(40, 3)) * 0.05
    dst = src + np.array([0.0, 0.0, 1.6])
    dst[:3] += 0.05  # three landmarks found on the wrong surface
    sim, keep = fit_similarity_robust(src, dst, reject_distance=0.01)
    assert not keep[:3].any() and keep[3:].all()
    assert np.allclose(sim.apply(src[3:]), dst[3:], atol=1e-9)


def test_closest_point_triangle_covers_interior_edge_and_vertex_regions():
    a, b, c = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
    p = np.array([[0.2, 0.2, 0.5], [0.5, -1.0, 0.0], [-1.0, -1.0, 0.0], [2.0, 2.0, 0.0]])
    q, bary = closest_point_triangle(p, a[None], b[None], c[None])
    assert np.allclose(q, [[0.2, 0.2, 0], [0.5, 0, 0], [0, 0, 0], [0.5, 0.5, 0]])
    assert np.allclose(bary.sum(1), 1.0)
    assert np.allclose(bary @ np.array([a, b, c]), q)


def test_surface_query_respects_facing_and_distance():
    # Two facing sheets 1 mm apart, like closed upper and lower lips.
    lower, lt = grid(5, 0.02, 0.0)
    upper, ut = grid(5, 0.02, 0.001, flip=True)
    co = np.vstack([lower, upper])
    tris = np.vstack([lt, ut + len(lower)])
    query = SurfaceQuery(co, tris)
    pt = np.array([[0.001, 0.001, 0.0008]])
    up = np.array([[0.0, 0.0, 1.0]])
    plain = query.closest(pt)
    assert plain.point[0, 2] == pytest.approx(0.001)
    facing = query.closest(pt, normals=up, min_dot=0.5)
    assert facing.valid[0]
    assert facing.point[0, 2] == pytest.approx(0.0)
    assert facing.distance[0] == pytest.approx(0.0008)
    far = query.closest(pt + [0, 0, 0.01], normals=up, min_dot=0.5, max_distance=0.005)
    assert not far.valid[0]


def test_surface_query_rejects_projection_onto_open_boundary():
    co, tris = grid(5, 0.02, 0.0)
    query = SurfaceQuery(co, tris)
    outside = np.array([[0.03, 0.0, 0.001], [0.0, 0.0, 0.001]])
    res = query.closest(outside, reject_boundary=True)
    assert not res.valid[0]
    assert res.valid[1]


def test_interpolate_at_reproduces_linear_fields():
    co, tris = grid(6, 0.1)
    field = co @ np.array([[1.0, 0, 2], [0, 3, 0], [0, 0, 1]]) + 0.5
    pts = np.array([[0.013, -0.021, 0.0], [0.04, 0.04, 0.0]])
    res = SurfaceQuery(co, tris).closest(pts)
    out = interpolate_at(field, tris, res)
    expect = pts @ np.array([[1.0, 0, 2], [0, 3, 0], [0, 0, 1]]) + 0.5
    assert np.allclose(out, expect, atol=1e-12)
    stacked = interpolate_at(np.stack([field, 2 * field]), tris, res)
    assert stacked.shape == (2, 2, 3)
    assert np.allclose(stacked[1], 2 * expect)


def test_solve_displacement_reaches_targets_and_keeps_fixed_region_exact():
    co, tris = grid(21, 1.0)
    r = np.linalg.norm(co[:, :2], axis=1)
    free = r < 0.4
    centre = int(np.argmin(r))
    D = solve_displacement(co, tris, free, np.array([centre]), co[[centre]] + [0, 0, 0.05],
                           np.array([1e4]), smoothness=1.0)
    assert np.all(D[~free] == 0.0)
    assert D[centre, 2] == pytest.approx(0.05, abs=1e-3)
    ring = free & (np.abs(r - 0.2) < 0.03)
    assert 0 < D[ring, 2].min() < D[centre, 2]
    assert flipped_triangles(co, co + D, tris) == 0


def test_harmonic_extension_honours_known_values_and_maximum_principle():
    co, tris = grid(15, 1.0)
    r = np.linalg.norm(co[:, :2], axis=1)
    solve = r < 0.45
    known = r < 0.1
    vals = np.zeros((len(co), 2))
    vals[known] = [1.0, -2.0]
    out = harmonic_extend(len(co), tris, solve, known, vals)
    assert np.allclose(out[known], [1.0, -2.0])
    assert np.all(out[~solve] == 0.0)
    inner = solve & ~known
    assert np.all(out[inner, 0] <= 1.0 + 1e-9) and np.all(out[inner, 0] >= -1e-9)
    assert out[inner & (r < 0.2), 0].mean() > out[inner & (r > 0.35), 0].mean() > 0.0


def test_topology_report_counts_boundary_and_nonmanifold_edges():
    co, tris = grid(4, 1.0)
    rep = topology_report(tris)
    assert rep["boundary_edges"] == 12 and rep["nonmanifold_edges"] == 0
    extra = np.vstack([tris, [[5, 10, 3]]])  # a third face on an interior edge
    assert topology_report(extra)["nonmanifold_edges"] == 1
    assert edge_set(tris) == edge_set(tris[:, [1, 2, 0]])
    assert edge_set(tris) != edge_set(extra)


def test_flipped_triangles_detects_folded_surface():
    co, tris = grid(5, 1.0)
    moved = co.copy()
    centre = 12
    moved[centre, 0] += 0.6
    assert flipped_triangles(co, moved, tris) > 0
    assert flipped_triangles(co, co * 1.3, tris) == 0


def test_vertex_normals_follow_winding():
    co, tris = grid(3, 1.0)
    assert np.allclose(vertex_normals(co, tris), [0, 0, 1])
    assert np.allclose(vertex_normals(co, tris[:, ::-1]), [0, 0, -1])


def test_region_motion_reports_max_displacement_per_region_in_millimetres():
    deltas = np.zeros((4, 3))
    deltas[0] = [0.0, 0.0, -0.009]
    deltas[2] = [0.0002, 0.0, 0.0]
    masks = {"eye_a": np.array([1, 1, 0, 0], bool), "eye_b": np.array([0, 0, 1, 1], bool)}
    rep = region_motion(deltas, masks)
    assert rep == {"eye_a": pytest.approx(9.0), "eye_b": pytest.approx(0.2)}


def test_rest_weight_stops_unconstrained_regions_from_extrapolating():
    co, tris = grid(21, 1.0)
    col = np.repeat(np.arange(21), 21)
    free = col > 0
    data = np.where(col == 5)[0]
    tgt = co[data] + [0, 0, 0.01]
    w = np.full(len(data), 100.0)
    loose = solve_displacement(co, tris, free, data, tgt, w, smoothness=1.0)
    held = solve_displacement(co, tris, free, data, tgt, w, smoothness=1.0, rest_weight=1e-2)
    far = col == 20
    assert loose[far, 2].mean() > 0.015
    assert np.abs(held[far, 2]).max() < 0.005
    assert held[data, 2].mean() == pytest.approx(0.01, abs=1e-3)
