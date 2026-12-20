"""Mesh geometry for shape fitting, key transfer and audits (numpy; scipy where solving or searching)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# scipy is imported inside the functions that need it so Blender's bundled Python (numpy only) can use the
# topology and measurement helpers.


@dataclass(frozen=True)
class Similarity:
    """x -> scale * rotation @ x + translation, a proper rotation (no reflection)."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(points) @ self.rotation.T + self.translation

    def apply_vectors(self, vectors: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(vectors) @ self.rotation.T


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> Similarity:
    """Least-squares similarity src -> dst (Umeyama), restricted to proper rotations."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3 or len(src) != len(dst):
        raise ValueError("similarity needs at least three paired points")
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    sv = np.linalg.svd(a, compute_uv=False)
    if sv[0] <= 0 or sv[1] < 1e-9 * sv[0]:
        raise ValueError("similarity points are collinear")
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    return Similarity(s, R, md - s * R @ ms)


def fit_similarity_robust(src, dst, reject_distance: float, rounds: int = 2):
    """Fit, then drop pairs whose residual exceeds `reject_distance` (landmarks found on a wrong surface)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    keep = np.ones(len(src), bool)
    sim = fit_similarity(src, dst)
    for _ in range(rounds):
        keep = np.linalg.norm(sim.apply(src) - dst, axis=1) < reject_distance
        sim = fit_similarity(src[keep], dst[keep])
    return sim, keep


def triangle_normals(co: np.ndarray, tris: np.ndarray, normalize: bool = True) -> np.ndarray:
    n = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    if normalize:
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return n


def vertex_normals(co: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals following the triangle winding."""
    fn = triangle_normals(co, tris, normalize=False)
    vn = np.zeros_like(co, dtype=float)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)


def closest_point_triangle(p, a, b, c):
    """Closest point on triangles abc to points p (rowwise, broadcasting); returns (point, barycentrics)."""
    p, a, b, c = (np.asarray(x, float) for x in (p, a, b, c))
    p, a, b, c = np.broadcast_arrays(p, a, b, c)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    bary = np.zeros(p.shape[:-1] + (3,))
    done = np.zeros(p.shape[:-1], bool)

    def put(mask, w):
        nonlocal done
        m = mask & ~done
        bary[m] = w[m] if np.ndim(w) == bary.ndim else w
        done |= m

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), np.array([1.0, 0, 0]))
        put((d3 >= 0) & (d4 <= d3), np.array([0, 1.0, 0]))
        put((d6 >= 0) & (d5 <= d6), np.array([0, 0, 1.0]))
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v, v, 0 * v], -1))
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - w, 0 * w, w], -1))
        u = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([0 * u, 1 - u, u], -1))
        den = va + vb + vc
        vv, ww = vb / den, vc / den
        put(np.ones_like(done), np.stack([1 - vv - ww, vv, ww], -1))
    q = bary[..., :1] * a + bary[..., 1:2] * b + bary[..., 2:] * c
    return q, bary


def edge_array(tris: np.ndarray) -> np.ndarray:
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.sort(e, axis=1)


def edge_set(tris: np.ndarray) -> frozenset:
    return frozenset(map(tuple, np.unique(edge_array(np.asarray(tris)), axis=0).tolist()))


def topology_report(tris: np.ndarray) -> dict:
    _, counts = np.unique(edge_array(np.asarray(tris)), axis=0, return_counts=True)
    return {"edges": int(len(counts)), "boundary_edges": int((counts == 1).sum()),
            "nonmanifold_edges": int((counts > 2).sum())}


@dataclass
class Correspondence:
    tri: np.ndarray
    bary: np.ndarray
    point: np.ndarray
    distance: np.ndarray
    valid: np.ndarray


class SurfaceQuery:
    """Closest-point queries on a triangle mesh with optional facing, distance and open-boundary filters."""

    def __init__(self, co: np.ndarray, tris: np.ndarray):
        self.co = np.asarray(co, float)
        self.tris = np.asarray(tris, np.int64)
        from scipy.spatial import cKDTree

        self.normals = triangle_normals(self.co, self.tris)
        self._tree = cKDTree(self.co[self.tris].mean(1))
        e = edge_array(self.tris)
        uniq, inv, counts = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        nt = len(self.tris)
        # stacked edge slots (0,1), (1,2), (2,0) lie opposite triangle vertices 2, 0, 1
        order = [2, 0, 1]
        boundary = counts[inv] == 1
        self._edge_open = np.zeros((nt, 3), bool)
        for slot, opp in enumerate(order):
            self._edge_open[:, opp] = boundary[slot * nt:(slot + 1) * nt]
        bverts = np.unique(uniq[counts == 1])
        self._vertex_open = np.zeros(len(self.co), bool)
        self._vertex_open[bverts] = True

    def closest(self, points, normals=None, min_dot=None, max_distance=np.inf, reject_boundary=False,
                k: int = 24) -> Correspondence:
        pts = np.atleast_2d(np.asarray(points, float))
        m = len(pts)
        k = min(k, len(self.tris))
        _, cand = self._tree.query(pts, k=k)
        cand = cand.reshape(m, k)
        t = self.tris[cand]
        q, bary = closest_point_triangle(pts[:, None, :], self.co[t[..., 0]], self.co[t[..., 1]],
                                         self.co[t[..., 2]])
        dist = np.linalg.norm(q - pts[:, None, :], axis=-1)
        ok = np.ones_like(dist, bool)
        if normals is not None and min_dot is not None:
            nq = np.atleast_2d(np.asarray(normals, float))
            ok &= (self.normals[cand] * nq[:, None, :]).sum(-1) >= min_dot
        score = np.where(ok, dist, np.inf)
        best = np.argmin(score, axis=1)
        rows = np.arange(m)
        tri = cand[rows, best]
        b = bary[rows, best]
        point = q[rows, best]
        d = score[rows, best]
        valid = np.isfinite(d) & (d <= max_distance)
        if reject_boundary:
            eps = 1e-7
            on_open_edge = ((b < eps) & self._edge_open[tri]).any(1)
            vt = self.tris[tri]
            on_open_vertex = ((b > 1 - eps) & self._vertex_open[vt]).any(1)
            valid &= ~(on_open_edge | on_open_vertex)
        tri = np.where(valid, tri, -1)
        return Correspondence(tri, b, point, np.where(valid, d, np.inf), valid)


def interpolate_at(values: np.ndarray, tris: np.ndarray, corr: Correspondence) -> np.ndarray:
    """Barycentric interpolation of per-vertex values (n, d) or stacked (K, n, d); zero where invalid."""
    values = np.asarray(values)
    t = tris[np.where(corr.valid, corr.tri, 0)]
    w = np.where(corr.valid[:, None], corr.bary, 0.0)
    if values.ndim == 2:
        return (values[t] * w[..., None]).sum(1)
    return (values[:, t] * w[None, ..., None]).sum(2)


def adjacency(n: int, tris: np.ndarray):
    from scipy import sparse

    e = np.unique(edge_array(np.asarray(tris)), axis=0)
    data = np.ones(2 * len(e))
    A = sparse.coo_matrix((data, (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    return A.tocsr()


def uniform_laplacian(n: int, tris: np.ndarray, normalized: bool = True):
    from scipy import sparse

    A = adjacency(n, tris)
    deg = np.asarray(A.sum(1)).ravel()
    if normalized:
        inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-30), 0.0)
        return (sparse.identity(n) - sparse.diags(inv) @ A).tocsr()
    return (sparse.diags(deg) - A).tocsr()


def solve_displacement(co, tris, free, idx, targets, weights, smoothness: float,
                       rest_weight: float = 0.0) -> np.ndarray:
    """Displacement D minimising sum_i w_i |co_i + D_i - target_i|^2 + smoothness * |L D|^2 with D = 0 off `free`.

    L is the normalised graph Laplacian, so the regulariser is a bending energy on the displacement field: the
    field decays smoothly into the fixed region instead of creasing at its edge. `rest_weight` adds
    rest_weight * |D_i|^2 for every free vertex so regions without data decay to rest instead of extrapolating.
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu

    co = np.asarray(co, float)
    n = len(co)
    free = np.asarray(free, bool)
    idx = np.asarray(idx, np.int64)
    targets = np.asarray(targets, float).reshape(-1, 3)
    weights = np.asarray(weights, float).ravel()
    keep = free[idx]
    idx, targets, weights = idx[keep], targets[keep], weights[keep]
    D = np.zeros((n, 3))
    fidx = np.where(free)[0]
    if len(fidx) == 0:
        return D
    pos = -np.ones(n, np.int64)
    pos[fidx] = np.arange(len(fidx))
    L = uniform_laplacian(n, tris)
    Lf = L[:, fidx]
    rows = np.unique(Lf.nonzero()[0])
    Lf = Lf[rows]
    wdiag = np.bincount(pos[idx], weights=weights, minlength=len(fidx))
    rhs = np.zeros((len(fidx), 3))
    np.add.at(rhs, pos[idx], weights[:, None] * (targets - co[idx]))
    M = (smoothness * (Lf.T @ Lf) + sparse.diags(wdiag + rest_weight + 1e-12)).tocsc()
    D[fidx] = splu(M).solve(rhs)
    return D


def harmonic_extend(n: int, tris, solve_mask, known_mask, known_values) -> np.ndarray:
    """Harmonic interpolation over `solve_mask`: known values are Dirichlet data, other vertices are zero."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    solve_mask = np.asarray(solve_mask, bool)
    known_mask = np.asarray(known_mask, bool)
    vals = np.asarray(known_values, float)
    flat = vals.reshape(n, -1)
    out = np.zeros_like(flat)
    out[known_mask] = flat[known_mask]
    unknown = np.where(solve_mask & ~known_mask)[0]
    if len(unknown):
        L = uniform_laplacian(n, tris, normalized=False)
        Luu = L[unknown][:, unknown]
        rhs = -(L[unknown] @ out)
        M = (Luu + sparse.identity(len(unknown)) * 1e-12).tocsc()
        out[unknown] = splu(M).solve(np.asarray(rhs))
    return out.reshape(vals.shape)


def flipped_triangles(co_before, co_after, tris, mask=None) -> int:
    """Triangles whose orientation reverses (normal dot <= 0) between two embeddings of the same topology."""
    n0 = triangle_normals(np.asarray(co_before, float), tris)
    n1 = triangle_normals(np.asarray(co_after, float), tris)
    flipped = (n0 * n1).sum(1) <= 0.0
    if mask is not None:
        flipped &= np.asarray(mask, bool)
    return int(flipped.sum())


def edge_stretch(co_before, co_after, tris) -> np.ndarray:
    e = np.unique(edge_array(np.asarray(tris)), axis=0)
    l0 = np.linalg.norm(co_before[e[:, 0]] - co_before[e[:, 1]], axis=1)
    l1 = np.linalg.norm(co_after[e[:, 0]] - co_after[e[:, 1]], axis=1)
    return l1 / np.maximum(l0, 1e-12)


def region_motion(deltas: np.ndarray, masks: dict) -> dict:
    """Largest displacement (mm) inside each named vertex region."""
    mag = np.linalg.norm(np.asarray(deltas, float), axis=-1) * 1000.0
    return {name: float(mag[np.asarray(m, bool)].max()) if np.any(m) else 0.0 for name, m in masks.items()}
