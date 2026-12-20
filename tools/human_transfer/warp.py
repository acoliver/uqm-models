"""Coarse-to-fine injective space warp of the recipient head onto a donor surface.

Each step is a Gaussian RBF displacement field d(x) fitted to the current correspondences (landmarks, rim
pairs, facing closest points, zero anchors outside the free region). The field is scaled so its largest
Jacobian norm, evaluated at every free vertex and edge midpoint, stays below `max_lipschitz` < 1 (with a
safety margin); then x -> x + d(x) is locally injective around the surface, so lips, eyelid pockets and
nostrils move together instead of passing through each other. The analytic global bound (sum of weight norms)
is recorded too; it is rigorous but too conservative to steer by. Steps run from wide to narrow kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .geometry import SurfaceQuery, flipped_triangles, vertex_normals

GRAD_MAX = math.sqrt(2.0 / math.e)  # max |d/dr exp(-r^2/s^2)| * s


@dataclass(frozen=True)
class RbfField:
    centres: np.ndarray
    weights: np.ndarray
    sigma: float

    @classmethod
    def fit(cls, centres, values, sigma: float, reg: float, confidence=None) -> "RbfField":
        c = np.asarray(centres, float)
        v = np.asarray(values, float)
        conf = np.ones(len(c)) if confidence is None else np.asarray(confidence, float)
        K = _kernel(c, c, sigma) + np.diag(reg / np.maximum(conf, 1e-12))
        return cls(c, np.linalg.solve(K, v), float(sigma))

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        out = np.zeros((len(x), 3))
        for s in range(0, len(x), 2048):
            out[s:s + 2048] = _kernel(x[s:s + 2048], self.centres, self.sigma) @ self.weights
        return out

    def jacobian(self, x) -> np.ndarray:
        """d(field)/dx at each point, shape (n, 3, 3) with J[n, i, j] = d field_i / d x_j."""
        x = np.asarray(x, float)
        out = np.zeros((len(x), 3, 3))
        for s in range(0, len(x), 1024):
            xs = x[s:s + 1024]
            k = _kernel(xs, self.centres, self.sigma)  # (b, m)
            diff = xs[:, None, :] - self.centres[None]  # (b, m, 3)
            out[s:s + 1024] = -2.0 / self.sigma ** 2 * np.einsum("bm,mi,bmj->bij", k, self.weights, diff)
        return out

    def lipschitz_at(self, x) -> float:
        """Largest Jacobian spectral norm over the sample points."""
        if not len(x):
            return 0.0
        return float(np.linalg.norm(self.jacobian(x), ord=2, axis=(1, 2)).max())

    def lipschitz_bound(self) -> float:
        return float(np.linalg.norm(self.weights, axis=1).sum() * GRAD_MAX / self.sigma)

    def scaled(self, factor: float) -> "RbfField":
        return RbfField(self.centres, self.weights * factor, self.sigma)


def _kernel(a, b, sigma):
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-np.maximum(d2, 0.0) / sigma ** 2)


def merge_controls(points, disp, weights, cell: float):
    """Weighted averages of controls sharing a grid cell; weights add up. Dense controls millimetres apart
    would otherwise make the kernel system ill-conditioned."""
    p = np.asarray(points, float)
    d = np.asarray(disp, float)
    w = np.asarray(weights, float)
    _, inv = np.unique(np.floor(p / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    ws = np.bincount(inv, weights=w, minlength=m)
    mp = np.stack([np.bincount(inv, weights=w * p[:, k], minlength=m) for k in range(3)], 1) / ws[:, None]
    md = np.stack([np.bincount(inv, weights=w * d[:, k], minlength=m) for k in range(3)], 1) / ws[:, None]
    return mp, md, ws


def fit_warp(co, tris, free, seek, target: SurfaceQuery, lm_idx, lm_pos, settings, rim_idx=None, rim_pos=None):
    """Displacement for every vertex (zero outside `free`) from a composed sequence of injective RBF steps."""
    from scipy.spatial import cKDTree

    co = np.asarray(co, float)
    free = np.asarray(free, bool)
    fidx = np.where(free)[0]
    seek_idx = np.where(np.asarray(seek, bool) & free)[0]
    lm_idx = np.asarray(lm_idx, np.int64)
    lm_pos = np.asarray(lm_pos, float).reshape(-1, 3)
    rim_idx = np.zeros(0, np.int64) if rim_idx is None else np.asarray(rim_idx, np.int64)
    rim_pos = np.zeros((0, 3)) if rim_pos is None else np.asarray(rim_pos, float).reshape(-1, 3)
    fixed = np.where(~free)[0]
    if len(fixed) and len(fidx):
        near, _ = cKDTree(co[fidx]).query(co[fixed], distance_upper_bound=settings.anchor_radius)
        anchors = fixed[np.isfinite(near)]
    else:
        anchors = np.zeros(0, np.int64)
    from .geometry import edge_array

    e = np.unique(edge_array(np.asarray(tris)), axis=0)
    edges = e[free[e].any(1)]
    P = co.copy()
    steps = []
    for sigma in settings.sigmas:
        for _ in range(settings.iterations):
            pts, disp, w = [P[anchors]], [np.zeros((len(anchors), 3))], [np.full(len(anchors), settings.anchor_weight)]
            if len(lm_idx):
                pts.append(P[lm_idx]), disp.append(lm_pos - P[lm_idx])
                w.append(np.full(len(lm_idx), settings.landmark_weight))
            if len(rim_idx):
                pts.append(P[rim_idx]), disp.append(rim_pos - P[rim_idx])
                w.append(np.full(len(rim_idx), settings.rim_weight))
            matched = 0
            if len(seek_idx):
                N = vertex_normals(P, tris)
                corr = target.closest(P[seek_idx], N[seek_idx], settings.min_normal_dot,
                                      max(settings.min_distance, settings.distance_factor * sigma),
                                      reject_boundary=True)
                v = seek_idx[corr.valid]
                matched = int(len(v))
                pts.append(P[v]), disp.append(corr.point[corr.valid] - P[v])
                w.append(np.full(len(v), settings.data_weight))
            mp, md, mw = merge_controls(np.vstack(pts), np.vstack(disp), np.concatenate(w),
                                        settings.cell_factor * sigma)
            field = RbfField.fit(mp, md, sigma, settings.reg, mw)
            samples = np.vstack([P[fidx], 0.5 * (P[edges[:, 0]] + P[edges[:, 1]])])
            lip = field.lipschitz_at(samples) * settings.lipschitz_margin
            scale = min(1.0, settings.max_lipschitz / lip) if lip > 0 else 1.0
            field = field.scaled(scale)
            P[fidx] += field(P[fidx])
            steps.append({"sigma": sigma, "controls": int(len(mp)), "matched": matched, "scale": float(scale),
                          "lipschitz": float(lip * scale), "lipschitz_bound": float(field.lipschitz_bound())})
    D = P - co
    D[~free] = 0.0
    P = co + D
    report = {"steps": steps, "anchors": int(len(anchors)),
              "max_displacement_mm": float(np.linalg.norm(D, axis=1).max() * 1000) if len(D) else 0.0,
              "flipped_triangles": flipped_triangles(co, P, tris)}
    if len(seek_idx):
        corr = target.closest(P[seek_idx], vertex_normals(P, tris)[seek_idx], settings.min_normal_dot,
                              settings.min_distance, reject_boundary=True)
        report["final_surface_gap_mm"] = _stats(corr.distance[corr.valid] * 1000)
    report["landmark_gap_mm"] = _stats(np.linalg.norm(P[lm_idx] - lm_pos, axis=1) * 1000)
    report["rim_gap_mm"] = _stats(np.linalg.norm(P[rim_idx] - rim_pos, axis=1) * 1000)
    return D, report


def _stats(a):
    a = np.asarray(a, float)
    if not len(a):
        return None
    return {"count": int(len(a)), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}
