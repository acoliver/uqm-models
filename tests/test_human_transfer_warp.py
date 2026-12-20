"""Injective space warps: each step is a Gaussian RBF field whose Lipschitz bound stays below one."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_transfer.config import WarpSettings  # noqa: E402
from human_transfer.geometry import SurfaceQuery, flipped_triangles  # noqa: E402
from human_transfer.warp import RbfField, fit_warp, merge_controls  # noqa: E402

from test_human_transfer_geometry import grid  # noqa: E402


def test_rbf_field_interpolates_controls_and_bounds_its_lipschitz_constant():
    rng = np.random.default_rng(4)
    c = rng.uniform(-0.05, 0.05, size=(30, 3))
    d = rng.normal(scale=0.002, size=(30, 3))
    f = RbfField.fit(c, d, sigma=0.02, reg=1e-6)
    assert np.allclose(f(c), d, atol=2e-4)
    # numerical Jacobian never exceeds the analytic bound
    x = rng.uniform(-0.06, 0.06, size=(200, 3))
    h = 1e-6
    J = np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(3)], -1)
    assert np.linalg.norm(J, ord=2, axis=(1, 2)).max() <= f.lipschitz_bound() + 1e-9
    Jx = f.jacobian(x)
    assert np.allclose(Jx, J, atol=1e-6)
    est = f.lipschitz_at(x)
    assert est == pytest.approx(np.linalg.norm(J, ord=2, axis=(1, 2)).max(), rel=1e-5)
    assert est <= f.lipschitz_bound()
    half = f.scaled(0.5)
    assert np.allclose(half(x), 0.5 * f(x)) and half.lipschitz_bound() == pytest.approx(0.5 * f.lipschitz_bound())


def test_merge_controls_averages_points_in_grid_cells_and_keeps_weights():
    p = np.array([[0.0, 0, 0], [0.001, 0, 0], [0.05, 0, 0]])
    d = np.array([[1.0, 0, 0], [3.0, 0, 0], [5.0, 0, 0]])
    w = np.array([1.0, 1.0, 2.0])
    mp, md, mw = merge_controls(p, d, w, cell=0.01)
    order = np.argsort(mp[:, 0])
    assert np.allclose(mp[order, 0], [0.0005, 0.05])
    assert np.allclose(md[order, 0], [2.0, 5.0])
    assert np.allclose(mw[order], [2.0, 2.0])


def bump(xy, h=0.012):
    return h * np.exp(-(xy ** 2).sum(1) / 0.03 ** 2)


def test_fit_warp_reaches_a_smooth_target_without_folds_and_keeps_fixed_vertices():
    co, tris = grid(41, 0.2)
    r = np.linalg.norm(co[:, :2], axis=1)
    free = r < 0.08
    target_co, target_tris = grid(61, 0.16)
    target_co[:, 2] = bump(target_co[:, :2])
    query = SurfaceQuery(target_co, target_tris)
    seek = free & (r < 0.06)
    D, rep = fit_warp(co, tris, free, seek, query, np.zeros(0, int), np.zeros((0, 3)), WarpSettings())
    assert np.all(D[~free] == 0)
    P = co + D
    inner = r < 0.04
    assert np.abs(P[inner, 2] - bump(P[inner, :2])).max() < 1.5e-3
    assert flipped_triangles(co, P, tris) == 0
    assert all(s["lipschitz"] <= WarpSettings().max_lipschitz + 1e-9 for s in rep["steps"])
    assert rep["steps"][-1]["lipschitz_bound"] >= rep["steps"][-1]["lipschitz"]


def test_fit_warp_never_lets_a_nearby_inner_sheet_cross_the_surface():
    # an outer sheet pulled outward strongly and an inner sheet 0.5 mm behind it with no data of its own
    co, tris = grid(31, 0.12)
    inner_co = co.copy()
    inner_co[:, 2] -= 0.0005
    all_co = np.vstack([co, inner_co])
    all_tris = np.vstack([tris, tris + len(co)])
    target_co, target_tris = grid(41, 0.12)
    target_co[:, 2] = bump(target_co[:, :2], h=0.01)
    query = SurfaceQuery(target_co, target_tris)
    free = np.ones(len(all_co), bool)
    seek = np.r_[np.ones(len(co), bool), np.zeros(len(co), bool)]
    D, _ = fit_warp(all_co, all_tris, free, seek, query, np.zeros(0, int), np.zeros((0, 3)), WarpSettings())
    P = all_co + D
    # the inner sheet stays behind the outer one everywhere (same xy samples move by the same warp)
    gap = P[: len(co), 2] - P[len(co):, 2]
    assert gap.min() > 0


def test_fit_warp_moves_rim_controls_onto_their_targets():
    co, tris = grid(31, 0.12)
    r = np.linalg.norm(co[:, :2], axis=1)
    free = r < 0.055
    ring = np.where(np.abs(r - 0.02) < 0.002)[0]
    goal = co[ring] + [0.0, 0.0, -0.004]
    target_co, target_tris = grid(5, 0.001)
    D, rep = fit_warp(co, tris, free, np.zeros(len(co), bool), SurfaceQuery(target_co, target_tris),
                      np.zeros(0, int), np.zeros((0, 3)), WarpSettings(), rim_idx=ring, rim_pos=goal)
    assert np.abs((co + D)[ring, 2] + 0.004).max() < 5e-4
    assert rep["rim_gap_mm"]["max"] < 0.5
