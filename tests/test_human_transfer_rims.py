"""Opening rims (eyelid and lip margins): detection, splitting and arc-length correspondence."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_transfer.rims import (  # noqa: E402
    RimMatch,
    boundary_loops,
    match_rim,
    opening_loop,
    split_at_corners,
)


def ellipse(n, a=0.015, b=0.005, z0=0.0, y=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(t), np.full(n, y), z0 + b * np.sin(t)])


def annulus(n=24, rings=3, inner=(0.015, 0.005), step=0.004, pocket_depth=0.0):
    """Triangulated elliptical annulus; ring 0 is the opening. With pocket_depth > 0 an extra inner ring is
    pushed back (+Y) to form a pocket behind the opening."""
    pts, idx = [], []
    for r in range(rings):
        p = ellipse(n, inner[0] + r * step, inner[1] + r * step)
        pts.append(p)
        idx.append(np.arange(n) + r * n)
    if pocket_depth:
        p = ellipse(n, inner[0] * 0.9, inner[1] * 0.4, y=pocket_depth)
        pts.insert(0, p)
        idx = [np.arange(n) + r * n for r in range(rings + 1)]
    co = np.vstack(pts)
    tris = []
    for r in range(len(idx) - 1):
        a, b = idx[r], idx[r + 1]
        for i in range(n):
            j = (i + 1) % n
            tris += [(a[i], b[i], b[j]), (a[i], b[j], a[j])]
    return co, np.array(tris)


def test_boundary_loops_are_ordered_closed_cycles():
    co, tris = annulus(n=20, rings=3)
    loops = boundary_loops(tris)
    assert sorted(len(l) for l in loops) == [20, 20]
    for loop in loops:
        d = np.linalg.norm(co[loop] - co[np.roll(loop, -1)], axis=1)
        assert d.max() < 0.01  # consecutive entries are mesh neighbours


def test_opening_loop_is_the_ordered_inner_ring_bordering_the_outside():
    co, tris = annulus(n=16, rings=5)
    inner = np.zeros(len(co), bool)
    inner[:32] = True  # rings 0 and 1 form the pocket; ring 1 borders the outer surface
    loop = opening_loop(tris, inner, ~inner)
    assert sorted(loop) == list(range(16, 32))
    d = np.linalg.norm(co[loop] - co[np.roll(loop, -1)], axis=1)
    assert d.max() < 0.012  # consecutive entries are mesh neighbours


def test_opening_loop_orders_a_nearly_closed_slit_topologically():
    # a slit 0.4 mm high: angle ordering around the centre would interleave upper and lower margins
    n = 24
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = [np.column_stack([0.02 * np.cos(t) * s, np.full(n, y), 0.0002 * np.sin(t) + 0.002 * (s - 1)
                              * np.sin(t)]) for s, y in ((0.6, 0.004), (0.8, 0.002), (1.0, 0.0), (1.3, 0.0))]
    co = np.vstack(rings)
    tris = []
    for r in range(3):
        for i in range(n):
            j = (i + 1) % n
            a, b = r * n, (r + 1) * n
            tris += [(a + i, b + i, b + j), (a + i, b + j, a + j)]
    tris = np.array(tris)
    inner = np.zeros(len(co), bool)
    inner[:2 * n] = True
    loop = opening_loop(tris, inner, ~inner)
    assert sorted(loop) == list(range(n, 2 * n))
    steps = np.diff(np.r_[loop, loop[0]]) % n
    assert set(steps.tolist()) <= {1} or set(steps.tolist()) <= {n - 1}
    with pytest.raises(ValueError, match="no opening"):
        opening_loop(tris, np.zeros(len(co), bool), ~inner)


def test_split_at_corners_returns_inner_to_outer_upper_and_lower_paths():
    pts = ellipse(16)
    upper, lower = split_at_corners(pts)
    assert pts[upper[0], 0] == pytest.approx(pts[:, 0].min()) and pts[upper[-1], 0] == pytest.approx(pts[:, 0].max())
    assert pts[lower[0], 0] == pytest.approx(pts[:, 0].min()) and pts[lower[-1], 0] == pytest.approx(pts[:, 0].max())
    assert pts[upper[1:-1], 2].min() > 0 and pts[lower[1:-1], 2].max() < 0
    assert len(upper) + len(lower) == 16 + 2


def test_match_rim_maps_by_arc_length_on_the_correct_lid():
    donor = ellipse(40, 0.016, 0.006)
    rim = ellipse(12, 0.012, 0.004)
    m = match_rim(rim, donor)
    assert isinstance(m, RimMatch)
    assert m.a.shape == (12,)
    target = (1 - m.t)[:, None] * donor[m.a] + m.t[:, None] * donor[m.b]
    # corners land on corners, the top on the top, the bottom on the bottom
    assert target[0] == pytest.approx([0.016, 0, 0], abs=1e-9)
    assert target[6] == pytest.approx([-0.016, 0, 0], abs=1e-9)
    assert target[3, 2] == pytest.approx(0.006, abs=2e-4)
    assert target[9, 2] == pytest.approx(-0.006, abs=2e-4)
    assert np.all(np.sign(target[1:6, 2]) > 0) and np.all(np.sign(target[7:, 2]) < 0)


def test_match_rim_handles_a_nearly_closed_opening_by_path_not_by_height():
    # closed lips: upper and lower margins 0.4 mm apart, upper slightly higher in the middle
    x = np.linspace(-0.02, 0.02, 9)
    up = np.column_stack([x, np.zeros(9), 0.0004 * (1 - (x / 0.02) ** 2)])
    lo = np.column_stack([x[1:-1][::-1], np.zeros(7), -0.0002 * (1 - (x[1:-1][::-1] / 0.02) ** 2)])
    rim = np.vstack([up, lo])
    donor = np.vstack([ellipse(30, 0.024, 0.004)])
    m = match_rim(rim, donor)
    target = (1 - m.t)[:, None] * donor[m.a] + m.t[:, None] * donor[m.b]
    assert np.all(target[1:8, 2] > 0.002) and np.all(target[9:, 2] < -0.002)


def test_outward_ring_is_the_next_ordered_loop_outside_an_inner_set():
    from human_transfer.rims import outward_ring

    co, tris = annulus(n=16, rings=5)
    inner = np.zeros(len(co), bool)
    inner[:32] = True
    ring = outward_ring(tris, inner)
    assert sorted(ring) == list(range(32, 48))
    d = np.linalg.norm(co[ring] - co[np.roll(ring, -1)], axis=1)
    assert d.max() < 0.014
    # from a mesh-boundary loop alone (a donor eye hole) the next ring is found the same way
    hole = np.zeros(len(co), bool)
    hole[:16] = True
    assert sorted(outward_ring(tris, hole)) == list(range(16, 32))
    # an explicit outer set excludes loops that only border cut-off parts of a pocket
    far = np.zeros(len(co), bool)
    far[64:] = True
    with pytest.raises(ValueError, match="no opening"):
        outward_ring(tris, inner, outer=far)


def test_opening_rims_returns_inner_and_visible_rings_per_opening():
    from human_transfer.rims import opening_rims

    co, tris = annulus(n=16, rings=5)
    visible = np.ones(len(co), bool)
    visible[:32] = False
    rims = opening_rims(tris, visible, {"eye": np.ones(len(co), bool)})
    inner, outer = rims["eye"]
    assert sorted(inner) == list(range(16, 32)) and sorted(outer) == list(range(32, 48))
