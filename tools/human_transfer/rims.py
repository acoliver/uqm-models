"""Opening rims: eyelid and lip margins as ordered loops, and arc-length correspondence between two rims.

A rim is a cyclic vertex loop just inside an opening, ordered along mesh edges. It is split at its two corners
(extreme X) into an upper and a lower path; the path with the higher middle is the upper lid or lip. Each
recipient rim vertex maps to the donor rim point at the same normalised arc length along the same path,
so lids and lips keep their order even when an opening is nearly closed.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .geometry import edge_array


@dataclass(frozen=True)
class RimMatch:
    """Donor point for each rim vertex: (1 - t) * donor[a] + t * donor[b]."""

    a: np.ndarray
    b: np.ndarray
    t: np.ndarray

    def points(self, donor: np.ndarray) -> np.ndarray:
        return (1 - self.t)[:, None] * donor[self.a] + self.t[:, None] * donor[self.b]


def boundary_loops(tris) -> list[np.ndarray]:
    """Ordered boundary loops of a manifold triangle mesh."""
    e = edge_array(np.asarray(tris))
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    adj = defaultdict(list)
    for a, b in uniq[counts == 1]:
        adj[a].append(b)
        adj[b].append(a)
    seen, loops = set(), []
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [x for x in adj[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        loops.append(np.array(loop, np.int64))
    return loops


def opening_loop(tris, inner, outer) -> np.ndarray:
    """The ordered rim of an opening: the boundary loop of the all-`inner` triangles (a pocket behind eyelids
    or lips) whose vertices most consistently border `outer` vertices. Ordering follows mesh edges, so a
    nearly closed slit keeps its upper and lower margins apart."""
    tris = np.asarray(tris, np.int64)
    inner = np.asarray(inner, bool)
    outer = np.asarray(outer, bool)
    pocket = tris[inner[tris].all(1)]
    if not len(pocket):
        raise ValueError("no opening: the inner set has no triangles")
    e = np.unique(edge_array(tris), axis=0)
    touches = np.zeros(len(inner), bool)
    touches[e[inner[e[:, 0]] & outer[e[:, 1]], 0]] = True
    touches[e[inner[e[:, 1]] & outer[e[:, 0]], 1]] = True
    best, score = None, 0.0
    for loop in boundary_loops(pocket):
        frac = touches[loop].mean()
        if len(loop) >= 4 and frac > score:
            best, score = loop, frac
    if best is None or score < 0.5:
        raise ValueError("no opening: no pocket boundary borders the outer set")
    return best


def split_at_corners(points) -> tuple[np.ndarray, np.ndarray]:
    """Split a cyclic point loop at its extreme-X corners into (upper, lower) index paths, each running from
    the minimum-X corner to the maximum-X corner and both including the corners."""
    p = np.asarray(points, float)
    n = len(p)
    lo, hi = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    fwd = [(lo + k) % n for k in range((hi - lo) % n + 1)]
    back = [(lo - k) % n for k in range((lo - hi) % n + 1)]

    def middle_z(path):
        q = p[path]
        x0, x1 = p[lo, 0], p[hi, 0]
        mid = np.abs(q[:, 0] - (x0 + x1) / 2) <= 0.25 * (x1 - x0)
        line = p[lo, 2] + (q[:, 0] - x0) / max(x1 - x0, 1e-12) * (p[hi, 2] - p[lo, 2])
        return float((q[mid, 2] - line[mid]).mean()) if mid.any() else float(q[:, 2].mean())

    if middle_z(fwd) >= middle_z(back):
        return np.array(fwd), np.array(back)
    return np.array(back), np.array(fwd)


def _arc(p):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def match_rim(rim_points, donor_loop_points) -> RimMatch:
    """Map each rim point (cyclic order) onto the donor loop (cyclic order) by normalised arc length along
    the matching upper or lower path. Corners map to corners."""
    rim = np.asarray(rim_points, float)
    don = np.asarray(donor_loop_points, float)
    ru, rl = split_at_corners(rim)
    du, dl = split_at_corners(don)
    a = np.zeros(len(rim), np.int64)
    b = np.zeros(len(rim), np.int64)
    t = np.zeros(len(rim))
    for rpath, dpath in ((ru, du), (rl, dl)):
        ds = _arc(don[dpath])
        for v, s in zip(rpath, _arc(rim[rpath])):
            k = int(np.clip(np.searchsorted(ds, s, side="right") - 1, 0, len(dpath) - 2))
            span = ds[k + 1] - ds[k]
            a[v], b[v] = dpath[k], dpath[k + 1]
            t[v] = 0.0 if span <= 0 else float(np.clip((s - ds[k]) / span, 0.0, 1.0))
    return RimMatch(a, b, t)


def outward_ring(tris, inner, outer=None) -> np.ndarray:
    """The ordered vertex loop one edge outside `inner` (an opening's pocket, or a mesh hole's rim) that
    borders `outer` (default: everything outside the grown set)."""
    tris = np.asarray(tris, np.int64)
    inner = np.asarray(inner, bool)
    e = np.unique(edge_array(tris), axis=0)
    grown = inner.copy()
    grown[e[inner[e[:, 0]], 1]] = True
    grown[e[inner[e[:, 1]], 0]] = True
    return opening_loop(tris, grown, ~grown if outer is None else np.asarray(outer, bool) & ~grown)


def opening_rims(tris, visible, regions: dict) -> dict:
    """For each named region around an opening: (first hidden ring, first visible ring), both ordered.
    The same visibility rule on donor and recipient gives the two meshes matching margin semantics."""
    visible = np.asarray(visible, bool)
    out = {}
    for name, region in regions.items():
        pocket = ~visible & np.asarray(region, bool)
        out[name] = (opening_loop(tris, pocket, visible), outward_ring(tris, pocket, visible))
    return out
