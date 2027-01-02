"""Smooth raised gold piping sampled from the supplied posed body surface."""
from __future__ import annotations

from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[2]
BODY = Q / 'daybreakfit/curve/day-bed.npz'


def _normal_field(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = v[f]
    area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(v, dtype=np.float64)
    for corner in range(3):
        np.add.at(out, f[:, corner], area)
    return out / np.maximum(np.linalg.norm(out, axis=1)[:, None], 1e-12)


def _zero_chains(rest: np.ndarray, posed: np.ndarray, faces: np.ndarray,
                 field) -> list[np.ndarray]:
    """Weld triangle zero crossings in rest space and map them to posed space."""
    segments: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def crossing(i: int, j: int, di: float, dj: float):
        t = np.clip(di / (di - dj), 0., 1.) if abs(di - dj) > 1e-12 else .5
        rp = rest[i] + t * (rest[j] - rest[i])
        pp = posed[i] + t * (posed[j] - posed[i])
        key = tuple(np.round(rp, 4))
        return key, pp

    for tri in faces:
        values = np.asarray([field(rest[i]) for i in tri])
        if values.min() > 0 or values.max() < 0:
            continue
        hits = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = values[a], values[b]
            if da == 0:
                hit = (tuple(np.round(rest[tri[a]], 4)), posed[tri[a]])
            elif db == 0:
                hit = (tuple(np.round(rest[tri[b]], 4)), posed[tri[b]])
            elif (da < 0) != (db < 0):
                hit = crossing(int(tri[a]), int(tri[b]), float(da), float(db))
            else:
                continue
            if all(hit[0] != old[0] for old in hits):
                hits.append(hit)
        if len(hits) == 2:
            a, b = hits
            if a[0] != b[0]:
                segments[tuple(sorted((a[0], b[0])))] = (a, b)

    adjacency: dict[tuple, list[tuple]] = {}
    points = {}
    for a, b in segments.values():
        points[a[0]], points[b[0]] = a[1], b[1]
        adjacency.setdefault(a[0], []).append(b[0])
        adjacency.setdefault(b[0], []).append(a[0])
    unused = set(segments)
    chains = []
    while unused:
        edge = next(iter(unused))
        start = edge[0] if len(adjacency[edge[0]]) == 1 else edge[1]
        chain, previous, current = [start], None, start
        while True:
            candidates = [n for n in adjacency[current] if n != previous and tuple(sorted((current, n))) in unused]
            if not candidates:
                break
            nxt = candidates[0]
            unused.remove(tuple(sorted((current, nxt))))
            chain.append(nxt)
            previous, current = current, nxt
            if current == start:
                break
        if len(chain) >= 4 and chain[-1] == chain[0]:
            chains.append(np.asarray([points[k] for k in chain[:-1]]))
    return chains


def _catmull_closed(points: np.ndarray, steps: int = 3) -> np.ndarray:
    p = np.asarray(points, np.float64)
    out = []
    for i in range(len(p)):
        p0, p1, p2, p3 = (p[(i + j) % len(p)] for j in (-1, 0, 1, 2))
        for t in np.linspace(0., 1., steps, endpoint=False):
            t2, t3 = t*t, t*t*t
            out.append(.5 * ((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2
                             + (-p0+3*p1-3*p2+p3)*t3))
    return np.asarray(out)


def _sweep(points: np.ndarray, normals: np.ndarray, radius: float = 3.0,
           sides: int = 10) -> tuple[np.ndarray, np.ndarray]:
    center = _catmull_closed(points)
    # Smooth the interpolated surface normals over the same periodic curve.
    normal = _catmull_closed(normals)
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    across = np.cross(tangent, normal)
    across /= np.maximum(np.linalg.norm(across, axis=1)[:, None], 1e-12)
    normal = np.cross(across, tangent)
    angles = np.arange(sides) * (2*np.pi/sides)
    ring = center[:, None, :] + 1.45*normal[:, None, :] + radius * (
        np.cos(angles)[None, :, None] * normal[:, None, :] +
        np.sin(angles)[None, :, None] * across[:, None, :])
    v = ring.reshape(-1, 3)
    faces = []
    count = len(center)
    for i in range(count):
        j = (i + 1) % count
        for k in range(sides):
            l = (k + 1) % sides
            a, b, c, d = i*sides+k, j*sides+k, j*sides+l, i*sides+l
            faces.extend(((a, b, c), (a, c, d)))
    return v, np.asarray(faces, np.int64)


def build() -> dict[str, np.ndarray]:
    """Return closed, raised gold piping in the posed mesh's world millimetres."""
    with np.load(BODY, allow_pickle=False) as a:
        rest = np.asarray(a['rest'], np.float64)
        posed = np.asarray(a['v'], np.float64)
        faces = np.asarray(a['f'], np.int64)
    absx = lambda p: abs(float(p[0]))
    fields = (
        lambda p: p[1] - (45. + .31*absx(p)),
        lambda p: p[1] - (-135. + .94*absx(p)),
        lambda p: p[1] - (381. + 56.*np.exp(-((absx(p)-76.)/62.)**2)),
        lambda p: p[1] - 300.,
    )
    vertex_normals = _normal_field(posed, faces)
    vparts, fparts = [], []
    for index, field in enumerate(fields):
        chains = _zero_chains(rest, posed, faces, field)
        if index == 0:
            chains = [max(chains, key=len)] if chains else []
        elif index == 1:
            chains = [c for c in chains if len(c) >= 60 and abs(c[:, 0].mean()) < 120]
        elif index == 2:
            chains = [max(chains, key=len)] if chains else []
        else:
            chains = [max(chains, key=len)] if chains else []
        for chain in chains:
            # Interpolate posed vertex normals from the nearest body samples.
            # The contour itself was already interpolated exactly by edge barycentrics.
            from scipy.spatial import cKDTree
            _, nearest = cKDTree(posed).query(chain, k=3)
            near = posed[nearest]
            dist = np.maximum(np.linalg.norm(near-chain[:, None, :], axis=2), .05)
            weights = 1. / dist
            normals = np.sum(vertex_normals[nearest] * weights[:, :, None], axis=1)
            normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
            v, f = _sweep(chain, normals)
            f += sum(len(x) for x in vparts)
            vparts.append(v)
            fparts.append(f)
    if not vparts:
        raise ValueError('no closed garment opening contours found on body surface')
    v = np.vstack(vparts)
    f = np.vstack(fparts)
    return {'v': v, 'f': f, 'mat': np.full(len(f), 4, np.uint8)}
