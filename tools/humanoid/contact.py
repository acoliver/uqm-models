"""Body-independent self-contact operations for skinned triangle meshes."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu


# Edges may bend this far past flat before the crease solve resists, or as far as they already bend at rest.
_BEND_LIMIT = np.radians(60)
_BEND_WEIGHT = 1000.0
# Edges built bent, such as a cap's square rim, are held this much inside their rest angle so they cannot pass it.
_BEND_MARGIN = np.radians(3)
# A face resists once its area, seen along its carried rest normal, falls under this share of its rest area.
_UPRIGHT_FLOOR = 0.25
_UPRIGHT_WEIGHT = 100.0
# Skin whose edges keep their length this closely and stay this flat against each other was carried rigidly.
_RIGID_STRETCH = 0.05
_RIGID_BEND = 0.2
# How strongly the crease solve keeps the filled volume, as a stiffness on the mean offset of the solved skin.
_VOLUME_WEIGHT = 1.0
# Rays across the longest side of a mesh when measuring how much of it is filled twice.
_VOLUME_RAYS = 512


@njit
def _segment_triangle(p0, p1, tri):
    direction = p1 - p0
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    h = np.cross(direction, e2)
    det = np.dot(e1, h)
    if abs(det) < 1e-11:
        return False
    inv = 1.0 / det
    s = p0 - tri[0]
    u = inv * np.dot(s, h)
    if u < -1e-10 or u > 1.0 + 1e-10:
        return False
    q = np.cross(s, e1)
    v = inv * np.dot(direction, q)
    if v < -1e-10 or u + v > 1.0 + 1e-10:
        return False
    t = inv * np.dot(e2, q)
    return -1e-10 <= t <= 1.0 + 1e-10


@njit
def _triangles_intersect(a, b):
    for k in range(3):
        if _segment_triangle(a[k], a[(k + 1) % 3], b):
            return True
        if _segment_triangle(b[k], b[(k + 1) % 3], a):
            return True
    return False


@njit
def _sweep(vertices, faces):
    tri = vertices[faces]
    lo = np.empty((len(faces), 3)); hi = np.empty((len(faces), 3))
    for i in range(len(faces)):
        for axis in range(3):
            lo[i, axis] = min(tri[i, 0, axis], tri[i, 1, axis], tri[i, 2, axis])
            hi[i, axis] = max(tri[i, 0, axis], tri[i, 1, axis], tri[i, 2, axis])
    order = np.argsort(lo[:, 0])
    result = []
    for oi in range(len(order)):
        i = order[oi]
        for oj in range(oi + 1, len(order)):
            j = order[oj]
            if lo[j, 0] > hi[i, 0]:
                break
            shared = False
            for x in range(3):
                for y in range(3):
                    shared |= faces[i, x] == faces[j, y]
            if shared or lo[j, 1] > hi[i, 1] or hi[j, 1] < lo[i, 1] or lo[j, 2] > hi[i, 2] or hi[j, 2] < lo[i, 2]:
                continue
            if _triangles_intersect(tri[i], tri[j]):
                result.append((i, j))
    return result


def regions(weights, joint_names, groups, faces=None):
    """Return dominant-joint region labels and, when faces are given, face labels."""
    weights = np.asarray(weights)
    names = np.asarray(joint_names, dtype=object)
    if weights.ndim != 2 or weights.shape[1] != len(names):
        raise ValueError("weights must have one column per joint name")
    missing = set(names) - set(groups)
    if missing:
        raise ValueError(f"joint region grouping is missing: {sorted(missing)}")
    labels = np.asarray([groups[name] for name in names[np.argmax(weights, axis=1)]], dtype=object)
    if faces is None:
        return labels
    face_labels = []
    for face in np.asarray(faces, dtype=np.int64):
        counts = Counter(labels[face].tolist())
        face_labels.append(min(counts, key=lambda label: (-counts[label], str(label))))
    return labels, np.asarray(face_labels, dtype=object)


def crossing_pairs(vertices, faces, method="sweep"):
    """Return intersecting, non-adjacent triangle index pairs."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if method == "sweep":
        return np.sort(np.asarray(_sweep(vertices, faces), dtype=np.int64).reshape(-1, 2), axis=1)
    if method != "brute":
        raise ValueError("method must be 'sweep' or 'brute'")
    tri = vertices[faces]
    found = []
    for i in range(len(faces)):
        for j in range(i + 1, len(faces)):
            if np.intersect1d(faces[i], faces[j]).size:
                continue
            if np.all(tri[i].max(0) >= tri[j].min(0)) and np.all(tri[j].max(0) >= tri[i].min(0)) and _triangles_intersect(tri[i], tri[j]):
                found.append((i, j))
    return np.asarray(found, dtype=np.int64).reshape(-1, 2)


@lru_cache(maxsize=64)
def _holes(data):
    """Rim edges, their hole numbers and each hole's vertices, for int64 faces given as bytes."""
    net = Counter()
    for f in np.frombuffer(data, np.int64).reshape(-1, 3).tolist():
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            net[(a, b) if a < b else (b, a)] += 1 if a < b else -1
    rim = np.array([(b, a) if n > 0 else (a, b) for (a, b), n in sorted(net.items()) for _ in range(abs(n))],
                   dtype=np.int64).reshape(-1, 2)
    if not len(rim):
        return rim, np.empty(0, np.int64), ()
    ring, local = np.unique(rim, return_inverse=True)
    local = local.reshape(-1, 2)
    holes, hole = csgraph.connected_components(
        sparse.coo_matrix((np.ones(len(rim)), (local[:, 0], local[:, 1])), shape=(len(ring), len(ring))), directed=False)
    return rim, hole[local[:, 0]], tuple(ring[hole == h] for h in range(holes))


def _closed_patch(vertices, faces):
    """Close every hole with a fan around its centre, wound to match the patch."""
    # The holes depend only on the faces, and finding them again for every moved mesh was slow.
    rim, hole, rings = _holes(np.asarray(faces, np.int64).tobytes())
    if not len(rim):
        return vertices, faces
    centers = np.array([vertices[ring].mean(axis=0) for ring in rings])
    fans = np.column_stack((len(vertices) + hole, rim))
    return np.vstack((vertices, centers)), np.vstack((faces, fans))


@njit
def _closest_point_triangle(p, tri):
    a, b, c = tri
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0 and d2 <= 0: return a
    bp = p - b; d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0 and d4 <= d3: return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0: return a + d1 / (d1 - d3) * ab
    cp = p - c; d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0 and d5 <= d6: return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0: return a + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0: return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


@njit
def _winding(point, triangles):
    total = 0.0
    px, py, pz = point[0], point[1], point[2]
    for t in range(len(triangles)):
        ax, ay, az = triangles[t, 0, 0] - px, triangles[t, 0, 1] - py, triangles[t, 0, 2] - pz
        bx, by, bz = triangles[t, 1, 0] - px, triangles[t, 1, 1] - py, triangles[t, 1, 2] - pz
        cx, cy, cz = triangles[t, 2, 0] - px, triangles[t, 2, 1] - py, triangles[t, 2, 2] - pz
        la = np.sqrt(ax * ax + ay * ay + az * az)
        lb = np.sqrt(bx * bx + by * by + bz * bz)
        lc = np.sqrt(cx * cx + cy * cy + cz * cz)
        numerator = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
        denominator = (la * lb * lc + (ax * bx + ay * by + az * bz) * lc
                       + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb)
        total += 2.0 * np.arctan2(numerator, denominator)
    return abs(total) / (4.0 * np.pi)


@njit
def _query(points, triangles, caps, lo, hi):
    n=len(points); dist=np.empty(n); closest=np.zeros((n,3)); normals=np.zeros((n,3)); excluded=np.zeros(n,np.bool_)
    for pi in range(n):
        p=points[pi]; best=1e300; bi=-1; bq=np.zeros(3)
        for ti in range(len(triangles)):
            bound=0.
            for k in range(3):
                d=max(lo[ti,k]-p[k],0.,p[k]-hi[ti,k]); bound+=d*d
            if bound<=best:
                q=_closest_point_triangle(p,triangles[ti]); delta=p-q; qd=np.dot(delta,delta)
                if qd<best: best=qd; bi=ti; bq=q
        if bi<0: dist[pi]=0.; continue
        if caps[bi]: excluded[pi]=True; dist[pi]=np.nan; continue
        delta=p-bq; length=np.sqrt(best); inside=_winding(p, triangles) > 0.5; dist[pi]=-length if inside else length
        if length>1e-10: normals[pi]=-delta/length if inside else delta/length
        else:
            nn=np.zeros(3)
            for ti in range(len(triangles)):
                tri=triangles[ti]; raw=np.cross(tri[1]-tri[0],tri[2]-tri[0]); area=np.linalg.norm(raw)
                if area>1e-20:
                    q=_closest_point_triangle(p,tri); r2=np.dot(p-q,p-q)
                    if r2 < 1e-4: nn += raw / (area * max(r2, 1e-8))
            normals[pi]=nn/max(np.linalg.norm(nn),1e-12)
        closest[pi]=bq
    return dist,closest,normals,excluded


def crossing_depths(vertices, faces, pairs):
    """How far each crossing pair passes through, in mesh units: the smallest corner overhang past either plane."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    triangles = np.asarray(vertices, float)[np.asarray(faces, np.int64)]

    def overhang(moving, plane):
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        height = np.einsum("ijk,ik->ij", moving - plane[:, :1], normal)
        return np.minimum(np.maximum(height.max(axis=1), 0), np.maximum(-height.min(axis=1), 0))

    first, second = triangles[pairs[:, 0]], triangles[pairs[:, 1]]
    return np.minimum(overhang(first, second), overhang(second, first))


def penetration(vertices, faces, vertex_regions, face_regions, region_a, region_b):
    """Signed distances from region A vertices to B's capped patch, in metres."""
    vertices=np.asarray(vertices,float); faces=np.asarray(faces,np.int64); vr=np.asarray(vertex_regions); fr=np.asarray(face_regions)
    ids=np.flatnonzero(vr==region_a); patch=faces[fr==region_b]
    if not len(ids) or not len(patch): return np.zeros(len(ids)),np.empty((len(ids),3)),np.empty((len(ids),3)),np.zeros(len(ids),bool)
    pv,pf=_closed_patch(vertices.copy(),patch); caps=np.zeros(len(pf),bool); caps[len(patch):]=True
    triangles=pv[pf]
    return _query(vertices[ids],triangles,caps,triangles.min(axis=1),triangles.max(axis=1))


def _edge_range(before,after,faces):
    edges=np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    old=np.linalg.norm(before[edges[:,0]]-before[edges[:,1]],axis=1); new=np.linalg.norm(after[edges[:,0]]-after[edges[:,1]],axis=1)
    ratio=new/np.maximum(old,1e-12)
    return (float(ratio.min()),float(ratio.max())) if len(ratio) else (1.,1.)


@njit
def _signed_distance(points, triangles, real, band):
    """Distance to the first ``real`` triangles, negative inside the whole closed patch.

    Also lists every triangle within ``band`` of the nearest one, weighted down
    to zero at the band edge, so ties between triangles do not pick one side.
    """
    distance = np.empty(len(points))
    rows = []
    near = []
    weights = []
    closest = []
    bounds = np.empty(real)
    low, high = np.empty((real, 3)), np.empty((real, 3))
    for t in range(real):
        for k in range(3):
            x, y, z = triangles[t, 0, k], triangles[t, 1, k], triangles[t, 2, k]
            low[t, k], high[t, k] = min(x, y, z), max(x, y, z)
    for i in range(len(points)):
        best = 1e300
        for t in range(real):
            bound = 0.0
            for k in range(3):
                gap = max(low[t, k] - points[i, k], 0.0, points[i, k] - high[t, k])
                bound += gap * gap
            bounds[t] = bound
            if bound < best:
                best = min(best, ((points[i] - _closest_point_triangle(points[i], triangles[t])) ** 2).sum())
        best = np.sqrt(best)
        for t in range(real):
            if bounds[t] < (best + band) ** 2:
                q = _closest_point_triangle(points[i], triangles[t])
                weight = 1 - (np.sqrt(((points[i] - q) ** 2).sum()) - best) / band
                if weight > 0:
                    rows.append(i); near.append(t); weights.append(weight); closest.append((q[0], q[1], q[2]))
        distance[i] = best * (-1.0 if _winding(points[i], triangles) > 0.5 else 1.0)
    return distance, rows, near, weights, closest


def _barycentric(points, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normal = np.cross(b - a, c - a)
    square = np.maximum(np.einsum("ij,ij->i", normal, normal), 1e-30)
    v = np.einsum("ij,ij->i", np.cross(points - a, c - a), normal) / square
    w = np.einsum("ij,ij->i", np.cross(b - a, points - a), normal) / square
    return np.stack([1 - v - w, v, w], axis=1)


def _patch_volume(vertices, patch):
    """Enclosed volume of a capped patch and its gradient for the original vertices."""
    closed, faces = _closed_patch(vertices, patch)
    a, b, c = (closed[faces[:, k]] for k in range(3))
    gradient = np.zeros_like(closed)
    for k, value in enumerate((np.cross(b, c), np.cross(c, a), np.cross(a, b))):
        np.add.at(gradient, faces[:, k], value / 6)
    count = len(vertices)
    for center in range(count, len(closed)):
        ring = np.unique(faces[(faces == center).any(axis=1)])
        ring = ring[ring < count]
        gradient[ring] += gradient[center] / len(ring)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6), gradient[:count]


def _edges(faces):
    return np.unique(np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)


def _bending(vertices, faces, width):
    """Thin-sheet stiffness: a point load makes a smooth dent about ``width`` wide."""
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    count = len(vertices)
    mass = np.bincount(faces.ravel(), np.repeat(area / 3, 3), count)
    mass = np.maximum(mass, 1e-3 * mass[mass > 0].mean())
    laplacian = sparse.csr_matrix((count, count))
    for k in range(3):
        i, j = faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        u, v = vertices[i] - vertices[faces[:, k]], vertices[j] - vertices[faces[:, k]]
        cot = np.clip(np.einsum("ij,ij->i", u, v) / np.maximum(2 * area, 1e-20), -5, 5) / 2
        laplacian = laplacian + sparse.coo_matrix(
            (np.r_[cot, cot, -cot, -cot], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(count, count)).tocsr()
    return (sparse.diags(mass) + width ** 4 * laplacian @ sparse.diags(1 / mass) @ laplacian).tocsr()


def _samples(faces, count):
    """Vertices, edge midpoints and face centres as rows of vertex weights."""
    vertices, edges = np.unique(faces), _edges(faces)
    rows = np.r_[np.arange(len(vertices)), len(vertices) + np.repeat(np.arange(len(edges)), 2),
                 len(vertices) + len(edges) + np.repeat(np.arange(len(faces)), 3)]
    weights = np.r_[np.ones(len(vertices)), np.full(2 * len(edges), 1 / 2), np.full(3 * len(faces), 1 / 3)]
    return sparse.csr_matrix((weights, (rows, np.r_[vertices, edges.ravel(), faces.ravel()])),
                             shape=(rows[-1] + 1, count))


def _pierced_samples(vertices, faces, crossings, side, other, face_regions):
    """Points on side's edges midway between the places where they pierce the other region."""
    hits = defaultdict(list)
    for pair in crossings:
        for f, g in (pair, pair[::-1]):
            if face_regions[f] != side or face_regions[g] != other:
                continue
            a, b, c = vertices[faces[g]]
            for k in range(3):
                edge = tuple(sorted((int(faces[f, k]), int(faces[f, (k + 1) % 3]))))
                p, d = vertices[edge[0]], vertices[edge[1]] - vertices[edge[0]]
                if _segment_triangle(p, p + d, vertices[faces[g]]):
                    normal = np.cross(b - a, c - a)
                    hits[edge].append(float(np.clip(normal @ (a - p) / (normal @ d), 0, 1)))
    rows, columns, weights = [], [], []
    for edge, cuts in sorted(hits.items()):
        cuts = np.unique(np.r_[0, cuts, 1])
        for t in (cuts[1:] + cuts[:-1]) / 2:
            row = len(rows) // 2
            rows += [row, row]; columns += edge; weights += [1 - t, t]
    return sparse.csr_matrix((weights, (rows, columns)), shape=(len(rows) // 2, len(vertices)))


def _patch_directions(samples, normals, depth, adjacency):
    """Mean push direction of each connected buried patch, repeated per sample."""
    first = samples.indices[samples.indptr[:-1]]
    touched = np.unique(samples.indices)
    _, component = csgraph.connected_components(adjacency[touched][:, touched], directed=False)
    component = component[np.searchsorted(touched, first)]
    total = np.zeros((component.max(initial=0) + 1, 3))
    np.add.at(total, component, normals * depth[:, None])
    return (total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12))[component]


def _hinges(faces):
    """Every edge shared by two consistently wound faces: its two ends and the vertex opposite in each face."""
    sides = {}
    for face in faces.tolist():
        for k in range(3):
            sides[face[k], face[(k + 1) % 3]] = face[(k + 2) % 3]
    return np.asarray([(a, b, c, sides[b, a]) for (a, b), c in sides.items() if a < b and (b, a) in sides],
                      dtype=np.int64).reshape(-1, 4)


def _normals(vertices, a, b, c):
    return np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])


def _dihedral(vertices, hinges):
    """Signed angle between the two face normals at each hinge, zero when flat, with both normals and the edge."""
    a, b, c, d = hinges.T
    first, second = _normals(vertices, a, b, c), _normals(vertices, b, a, d)
    edge = vertices[b] - vertices[a]
    length = np.maximum(np.linalg.norm(edge, axis=1), 1e-12)
    sine = np.einsum("ij,ij->i", np.cross(first, second), edge) / length
    return np.arctan2(sine, np.einsum("ij,ij->i", first, second)), first, second, edge


def _folded_faces(rest, posed, faces):
    """Vertices of each face turned more than a right angle against a neighbour it was not turned against at rest."""
    hinges = _hinges(faces)
    # Edges built square, such as a cap's rim, must not count as folded from rounding.
    square = np.pi / 2 + 1e-6
    turned = (np.abs(_dihedral(posed, hinges)[0]) > square) & (np.abs(_dihedral(rest, hinges)[0]) <= square)
    a, b, c, d = hinges[turned].T
    beside = np.vstack((np.c_[a, b, c], np.c_[b, a, d]))
    return np.unique(np.sort(beside, axis=1), axis=0)


@njit
def _ray_hits(triangles, low, step, columns, rows):
    """Where rays along z pass through triangles: ray number, height and whether the ray enters there."""
    rays, heights, signs = [], [], []
    for t in range(len(triangles)):
        a, b, c = triangles[t, 0], triangles[t, 1], triangles[t, 2]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if area == 0.0:
            continue
        first = max(int(np.ceil((min(a[0], b[0], c[0]) - low[0]) / step)), 0)
        last = min(int(np.floor((max(a[0], b[0], c[0]) - low[0]) / step)), columns - 1)
        bottom = max(int(np.ceil((min(a[1], b[1], c[1]) - low[1]) / step)), 0)
        top = min(int(np.floor((max(a[1], b[1], c[1]) - low[1]) / step)), rows - 1)
        for i in range(first, last + 1):
            x = low[0] + i * step
            for j in range(bottom, top + 1):
                y = low[1] + j * step
                u = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / area
                v = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / area
                if u >= 0 and v >= 0 and u + v <= 1:
                    rays.append(i * rows + j)
                    heights.append(u * a[2] + v * b[2] + (1 - u - v) * c[2])
                    signs.append(-1 if area > 0 else 1)
    return np.array(rays, np.int64), np.array(heights, np.float64), np.array(signs, np.int64)


def _doubled_volume(vertices, faces):
    """Volume the signed volume counts wrongly: space wound more than once, or inside out.

    Sampled along rays, so a surface has to be closed where a ray crosses it; rays that leave through a hole
    are left out.
    """
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    step = float((high - low).max()) / _VOLUME_RAYS
    # An even number of rays about the centre gives a mirrored mesh the same samples and keeps rays off its
    # mid plane, where a symmetric mesh has its vertices.
    columns, rows = 2 * np.ceil((high - low)[:2] / step / 2).astype(int)
    start = (low + high) / 2 - step * np.array([(columns - 1) / 2, (rows - 1) / 2, 0])
    rays, heights, signs = _ray_hits(vertices[faces], start, step, columns, rows)
    if not len(rays):
        return 0.0
    order = np.lexsort((heights, rays))
    rays, heights, signs = rays[order], heights[order], signs[order]
    starts = np.flatnonzero(np.r_[True, rays[1:] != rays[:-1]])
    total = np.cumsum(signs)
    before = np.repeat(np.r_[0, total][starts], np.diff(np.r_[starts, len(rays)]))
    winding = total - before
    closed = np.repeat(winding[np.r_[starts[1:], len(rays)] - 1] == 0, np.diff(np.r_[starts, len(rays)]))
    wrong = np.where(winding > 1, winding - 1, np.maximum(-winding, 0))
    inside = np.r_[(rays[1:] == rays[:-1]) & closed[1:], False]
    return float((wrong[inside] * (heights[np.flatnonzero(inside) + 1] - heights[inside])).sum() * step ** 2)


def _carried_normals(rest, faces):
    """Where each face's rest normal points once the skin around it has carried it along.

    Rigidly carried faces give their own turn, and bent skin takes turns interpolated from them. A crease folds
    the skinned mesh over itself, so its own normals there cannot say which side of a face is out.
    Returns a function of the posed vertices giving one unit normal per face.
    """
    count = len(faces)
    corners = sparse.csr_matrix((np.ones(3 * count), (np.repeat(np.arange(count), 3), faces.ravel())),
                                shape=(count, len(rest)))
    near = ((corners @ corners.T) > 0).astype(float)
    near = near - sparse.diags(near.diagonal())
    laplacian = (sparse.diags(np.asarray(near.sum(axis=1)).ravel()) - near).tocsr()
    hinges = _hinges(faces)
    owner = {(face[k], face[(k + 1) % 3]): index for index, face in enumerate(faces.tolist()) for k in range(3)}
    beside = np.asarray([(owner[a, b], owner[b, a]) for a, b in hinges[:, :2].tolist()], dtype=np.int64).reshape(-1, 2)

    def frames(vertices):
        first = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        second = vertices[faces[:, 2]] - vertices[faces[:, 0]]
        normal = np.cross(first, second)
        size = np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
        return np.stack([first, second, normal / np.sqrt(size)[:, None]], axis=2), normal / size[:, None]

    def lengths(vertices):
        return np.linalg.norm(vertices[faces] - vertices[faces[:, [1, 2, 0]]], axis=2)

    def rotations(matrices):
        left, _, right = np.linalg.svd(matrices)
        left[:, :, 2] *= np.sign(np.linalg.det(left @ right))[:, None]
        return left @ right

    rest_frames, rest_normal = frames(rest)
    rest_lengths = np.maximum(lengths(rest), 1e-30)
    rest_angle = _dihedral(rest, hinges)[0]

    def carried(posed):
        own = rotations(frames(posed)[0] @ rest_frames.transpose(0, 2, 1)).reshape(count, 9)
        rigid = (np.abs(lengths(posed) / rest_lengths - 1) < _RIGID_STRETCH).all(axis=1)
        turn = _dihedral(posed, hinges)[0] - rest_angle
        rigid[beside[np.abs(np.angle(np.exp(1j * turn))) > _RIGID_BEND].ravel()] = False
        values = own.copy()
        loose = ~rigid
        if loose.any():
            # The slight pull to each face's own turn settles pieces with no rigid skin at all.
            rows = laplacian[loose]
            system = (rows[:, loose] + 1e-6 * sparse.eye(int(loose.sum()))).tocsc()
            values[loose] = splu(system).solve(1e-6 * own[loose] - rows[:, rigid] @ own[rigid])
        return np.einsum("fij,fj->fi", rotations(values.reshape(count, 3, 3)), rest_normal)

    return carried


def _turned(vertices, faces, upright):
    """Which faces face against their carried rest normal."""
    return np.einsum("ij,ij->i", _normals(vertices, *faces.T), upright) <= 0


def _shape_guard(rest, faces, free):
    """Penalty against faces turning over and against edges folding back.

    The displacement energy is quadratic and the barrier only sees surfaces about to touch, so without this
    a face can fold onto its neighbour for free. The orientation term is signed, so it also pushes back the
    faces the skinned pose already turned over. An area floor could not: it keeps a turned face turned.
    Returns a function of the vertices and the carried normals giving the energy and, on request, its gradient
    and Gauss-Newton Hessian, which is positive semidefinite by construction.
    """
    hinges = _hinges(faces)
    hinges = hinges[free[hinges].any(axis=1)]
    moving = free[faces].any(axis=1)
    faces = faces[moving]
    bend_limit = np.maximum(np.abs(_dihedral(rest, hinges)[0]) - _BEND_MARGIN, _BEND_LIMIT)
    area = np.linalg.norm(_normals(rest, *faces.T), axis=1) / 2
    area = np.maximum(area, 1e-3 * np.median(area))
    count = len(rest)

    def guard(x, upright, derivatives=False):
        upright = upright[moving]
        angle, first, second, edge = _dihedral(x, hinges)
        bent = np.flatnonzero(np.abs(angle) > bend_limit)
        excess = np.abs(angle[bent]) - bend_limit[bent]
        share = np.einsum("ij,ij->i", _normals(x, *faces.T), upright) / (2 * area)
        low = np.flatnonzero(share < _UPRIGHT_FLOOR)
        deficit = 1 - share[low] / _UPRIGHT_FLOOR
        value = _BEND_WEIGHT * (excess @ excess) + _UPRIGHT_WEIGHT * (deficit @ deficit)
        if not derivatives:
            return value

        gradient = np.zeros((count, 3))
        rows, columns, entries = [], [], []

        def add(corners, jacobian, residual, weight):
            np.add.at(gradient, corners, 2 * weight * residual[:, None, None] * jacobian)
            dofs = (3 * corners[:, :, None] + np.arange(3)).reshape(len(corners), 3 * corners.shape[1])
            flat = jacobian.reshape(dofs.shape)
            rows.append(np.repeat(dofs, dofs.shape[1], axis=1).ravel())
            columns.append(np.tile(dofs, (1, dofs.shape[1])).ravel())
            entries.append((2 * weight * flat[:, :, None] * flat[:, None, :]).ravel())

        corners, along, first, second = hinges[bent], edge[bent], first[bent], second[bent]
        square = np.maximum(np.einsum("ij,ij->i", along, along), 1e-24)
        length = np.sqrt(square)
        jacobian = np.empty((len(bent), 4, 3))
        for k, face_normal in ((2, first), (3, second)):
            jacobian[:, k] = -length[:, None] * face_normal / np.maximum(
                np.einsum("ij,ij->i", face_normal, face_normal), 1e-12)[:, None]
        # Where each opposite vertex projects along the edge shares its gradient between the two ends.
        share = [np.einsum("ij,ij->i", x[corners[:, k]] - x[corners[:, 0]], along) / square for k in (2, 3)]
        jacobian[:, 0] = -(1 - share[0])[:, None] * jacobian[:, 2] - (1 - share[1])[:, None] * jacobian[:, 3]
        jacobian[:, 1] = -share[0][:, None] * jacobian[:, 2] - share[1][:, None] * jacobian[:, 3]
        add(corners, jacobian * np.sign(angle[bent])[:, None, None], excess, _BEND_WEIGHT)

        corners, out = faces[low], upright[low]
        jacobian = np.empty((len(low), 3, 3))
        jacobian[:, 1] = np.cross(x[corners[:, 2]] - x[corners[:, 0]], out)
        jacobian[:, 2] = np.cross(out, x[corners[:, 1]] - x[corners[:, 0]])
        jacobian[:, 0] = -jacobian[:, 1] - jacobian[:, 2]
        add(corners, -jacobian / (2 * area[low] * _UPRIGHT_FLOOR)[:, None, None], deficit, _UPRIGHT_WEIGHT)

        hessian = sparse.csc_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
                                    shape=(3 * count, 3 * count))
        return value, gradient.ravel(), hessian

    return guard


def _elastic_crease(rest, skin, faces, softness, rest_pairs, seeds, fractions, max_iterations, carried):
    """Bend the skin near `seeds` along `fractions` without letting it pass through itself.

    Minimises stretch, bending and a weak pull, all measured from the skinned target, plus an
    incremental-potential-contact barrier, a guard against turned faces and folded edges, and the loss of the
    volume the skinned pose fills. Lengths scale with
    the local edge length (ten units per edge).
    Returns the final vertices (None if the path stayed blocked), the solved-vertex mask and a small report.
    """
    try:
        import ipctk
    except ImportError as error:
        raise ImportError("resolve_bend requires ipctk for elastic self-contact resolution") from error
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    near = faces[np.isin(faces, seeds).any(axis=1)]
    edge = np.median(np.linalg.norm(rest[near] - rest[np.roll(near, 1, axis=1)], axis=2))
    scale = 10.0 / edge
    # The pose can crease skin that touches nothing, and the solve has to reach that as well.
    creased = _folded_faces(rest, skin(fractions[-1]), faces)
    distance = cKDTree(rest[np.union1d(seeds, creased)]).query(rest)[0] * scale
    solved = (distance < 30.0) & (softness > 0)
    in_patch = (distance[faces] < 55.0).any(axis=1)
    report = {"iterations": 0, "excluded_rest_pairs": sum(bool(in_patch[a] and in_patch[b]) for a, b in rest_pairs)}
    if not solved.any():
        return None, solved, report
    ids, local = np.unique(faces[in_patch], return_inverse=True)
    local = local.reshape(-1, 3)
    n, free = len(ids), solved[ids]
    dof = np.repeat(free, 3)

    links = _edges(local)
    rows = np.arange(len(links))
    difference = sparse.csr_matrix((np.r_[np.ones(len(links)), -np.ones(len(links))],
                                    (np.r_[rows, rows], np.r_[links[:, 0], links[:, 1]])), shape=(len(links), n))
    laplacian = difference.T @ difference
    umbrella = sparse.diags(1 / np.maximum(laplacian.diagonal(), 1)) @ laplacian
    pull = sparse.diags(0.01 / np.maximum(softness[ids], 1e-3))
    stiffness = sparse.kron(laplacian + umbrella.T @ umbrella + pull, sparse.eye(3)).tocsc()

    # Faces that already cross at rest cannot start a barrier, so they take no part in contact.
    known = np.zeros(len(faces), dtype=bool)
    inside = [pair for pair in rest_pairs if in_patch[pair[0]] and in_patch[pair[1]]]
    if inside:
        known[np.unique(np.asarray(inside))] = True
    touching, contact_faces = np.unique(local[~known[in_patch]], return_inverse=True)
    contact_faces = np.asarray(contact_faces.reshape(-1, 3), np.int32, order="F")
    picked = sparse.kron(sparse.csr_matrix((np.ones(len(touching)), (np.arange(len(touching)), touching)),
                                           shape=(len(touching), n)), sparse.eye(3)).tocsc()
    mesh = ipctk.CollisionMesh(np.asarray(rest[ids][touching] * scale, order="F"),
                               np.asarray(ipctk.edges(contact_faces), np.int32, order="F"), contact_faces)
    reach = 0.5
    barrier = ipctk.BarrierPotential(reach, 10.0)
    surface = lambda x: np.asarray(x[touching], order="F")
    guard = _shape_guard(rest[ids] * scale, local, free)
    skin_area = np.linalg.norm(_normals(rest[ids] * scale, *local[free[local].any(axis=1)].T), axis=1).sum() / 2
    held_twice = _doubled_volume(rest, faces)

    def contacts(x):
        found = ipctk.NormalCollisions()
        found.build(mesh, surface(x), reach)
        return found

    def energy(x, target, upright, filled):
        u = (x - target).ravel()
        excess = _patch_volume(x, local)[0] - filled
        return (0.5 * u @ (stiffness @ u) + barrier(contacts(x), mesh, surface(x)) + guard(x, upright)
                + _VOLUME_WEIGHT * excess ** 2 / skin_area)

    def advance(x, target, upright, filled):
        size = np.inf
        for _ in range(max_iterations):
            report["iterations"] += 1
            found, points = contacts(x), surface(x)
            _, resisting, curvature = guard(x, upright, derivatives=True)
            volume, swelling = _patch_volume(x, local)
            swelling = swelling.ravel()
            stretched = 2 * _VOLUME_WEIGHT / skin_area
            gradient = (stiffness @ (x - target).ravel() + picked.T @ barrier.gradient(found, mesh, points) + resisting
                        + stretched * (volume - filled) * swelling)
            hessian = (stiffness + curvature + picked.T @ barrier.hessian(
                found, mesh, points, ipctk.PSDProjectionMethod.CLAMP) @ picked).tocsc()
            step = np.zeros(3 * n)
            step[~dof] = (target - x).ravel()[~dof]
            held_left = np.abs(step).max(initial=0)
            rows_free = hessian[dof]
            factor = splu(rows_free[:, dof].tocsc())
            held = swelling[~dof] @ step[~dof]
            sides = np.column_stack((-gradient[dof] - rows_free[:, ~dof] @ step[~dof] - stretched * held * swelling[dof],
                                     swelling[dof]))
            plain, spread = factor.solve(sides).T
            # The volume term couples every vertex, so it is added to the sparse solve as a rank-one correction.
            step[dof] = plain - spread * (stretched * (swelling[dof] @ plain) / (1 + stretched * (swelling[dof] @ spread)))
            size = np.abs(step).max()
            if size < 1e-3:
                break
            move = step.reshape(-1, 3)
            length = ipctk.compute_collision_free_stepsize(mesh, points, surface(x + move))
            length = 1.0 if length >= 1 else 0.9 * length
            if held_left < 1e-9:
                here = energy(x, target, upright, filled)
                while length > 1e-8 and energy(x + length * move, target, upright, filled) > here:
                    length /= 2
                # Any gain is not enough: a full move can land as far beyond the minimum as it started before it,
                # and the solve then jumps back and forth until it runs out of iterations.
                there = energy(x + length * move, target, upright, filled)
                while length > 1e-8:
                    half = energy(x + length / 2 * move, target, upright, filled)
                    if half >= there:
                        break
                    length, there = length / 2, half
                while length >= 1 and ipctk.is_step_collision_free(mesh, points, surface(x + 2 * length * move)):
                    twice = energy(x + 2 * length * move, target, upright, filled)
                    if twice >= there:
                        break
                    length, there = 2 * length, twice
            if length < 1e-7:
                break
            x = x + length * move
        return x, bool(size < 1e-3 and np.abs((target - x)[~free]).max(initial=0) < 1e-6)

    at, waiting = fractions[0], list(fractions[1:])
    smallest = (fractions[-1] - fractions[0]) / (len(fractions) - 1) / 16
    x = skin(at)[ids] * scale
    while waiting:
        target = skin(waiting[0])
        aim = target[ids] * scale
        filled = _patch_volume(aim, local)[0] - max(_doubled_volume(target, faces) - held_twice, 0.0) * scale ** 3
        moved, done = advance(x, aim, carried(target)[in_patch], filled)
        if done:
            x, at = moved, waiting.pop(0)
        elif waiting[0] - at > smallest:
            x = moved  # still free of crossings, and closer to the next target
            waiting.insert(0, (at + waiting[0]) / 2)
        else:
            return None, solved, report
    out = np.array(skin(fractions[-1]), dtype=float)
    out[ids[free]] = x[free] / scale
    return out, solved, report


def _carried_rigidly(rest, posed, faces, pair, tolerance=1e-6):
    """Whether both faces moved from rest as one rigid piece, to within a micrometre.

    Such a pair is exactly as close as it was at rest, so a crossing that appears is rounding.
    """
    ids = np.unique(faces[list(pair)])
    a, b = rest[ids] - rest[ids].mean(axis=0), posed[ids] - posed[ids].mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return bool(np.linalg.norm(a @ turn - b, axis=1).max() < tolerance)


def new_crossing_pairs(rest, posed, faces, rest_pairs=None):
    """Face pairs that cross in the pose but not at rest, and how many more were only rounding.

    ``rest_pairs`` optionally supplies the rest crossings as a set of face pairs.
    """
    rest, posed = np.asarray(rest, dtype=float), np.asarray(posed, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if rest_pairs is None:
        rest_pairs = {tuple(pair) for pair in crossing_pairs(rest, faces).tolist()}
    found = [tuple(pair) for pair in crossing_pairs(posed, faces).tolist() if tuple(pair) not in rest_pairs]
    kept = [pair for pair in found if not _carried_rigidly(rest, posed, faces, pair)]
    return kept, len(found) - len(kept)


def resolve_bend(rest_vertices, skinned_vertices, faces, softness, substeps=48, max_iterations=200):
    """Follow a skinned bend and report whether its new self-contacts settled."""
    rest = np.asarray(rest_vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    softness = np.asarray(softness, dtype=float)
    if rest.ndim != 2 or rest.shape[1] != 3:
        raise ValueError("rest_vertices must have shape (n, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0) or np.any(faces >= len(rest)):
        raise ValueError("faces must contain valid triangle vertex indices")
    if softness.shape != (len(rest),) or np.any(~np.isfinite(softness)) or np.any((softness < 0) | (softness > 1)):
        raise ValueError("softness must have one value in 0..1 per vertex")
    if not callable(skinned_vertices):
        raise TypeError("skinned_vertices must be callable")
    if substeps < 1 or max_iterations < 1:
        raise ValueError("substeps and max_iterations must be positive")

    rest_pairs = {tuple(pair) for pair in crossing_pairs(rest, faces).tolist()}
    targets = []
    for step in range(int(substeps) + 1):
        target = np.asarray(skinned_vertices(step / substeps), dtype=float)
        if target.shape != rest.shape or np.any(~np.isfinite(target)):
            raise ValueError("skinned_vertices must return finite vertices matching rest_vertices")
        targets.append(target)
    final_target = targets[-1]

    path_pairs = [new_crossing_pairs(rest, target, faces, rest_pairs)[0] for target in targets]
    before_pairs = path_pairs[-1]
    carried = _carried_normals(rest, faces)
    current, settled, solved = final_target.copy(), True, np.zeros(len(rest), dtype=bool)
    solve_report = {"iterations": 0, "excluded_rest_pairs": 0}
    if path_pairs[0]:
        raise ValueError("skinned_vertices(0) must match the crossings of rest_vertices")
    # The barrier cannot act on faces that already cross at rest, so their new pairs start no solve; they are still reported.
    rest_faces = {face for pair in rest_pairs for face in pair}
    path_pairs = [[pair for pair in pairs if not rest_faces.intersection(pair)] for pairs in path_pairs]
    if any(path_pairs):
        first = next(step for step, pairs in enumerate(path_pairs) if pairs)
        seeds = np.unique(faces[np.unique(np.asarray([pair for pairs in path_pairs for pair in pairs]))])
    else:
        # Skin can fold over without touching anything, and then the folds are what ask for the solve.
        seeds = np.unique(_folded_faces(rest, final_target, faces))
        if len(seeds):
            first = next(step for step in range(1, len(targets)) if len(_folded_faces(rest, targets[step], faces)))
    if len(seeds):
        skin = lambda fraction: np.asarray(skinned_vertices(fraction), dtype=float)
        bent, solved, solve_report = _elastic_crease(
            rest, skin, faces, softness, rest_pairs, seeds,
            [step / substeps for step in range(first - 1, int(substeps) + 1)], int(max_iterations), carried)
        settled = bent is not None
        if settled:
            current = bent

    after_pairs, rounding_pairs = new_crossing_pairs(rest, current, faces, rest_pairs)
    movement = np.linalg.norm(current - final_target, axis=1)
    ref, out = final_target[faces], current[faces]
    upright = carried(final_target)
    turned_before, turned_after = _turned(final_target, faces, upright), _turned(current, faces, upright)
    volume_target = np.einsum("ij,ij->i", ref[:, 0], np.cross(ref[:, 1], ref[:, 2])).sum() / 6
    volume_out = np.einsum("ij,ij->i", out[:, 0], np.cross(out[:, 1], out[:, 2])).sum() / 6
    crease = np.zeros(len(rest), dtype=bool)
    if after_pairs:
        crease[np.unique(faces[np.asarray(after_pairs)].ravel())] = True
    return current, {
        "new_crossing_pairs": len(after_pairs),
        "crossings_before": len(before_pairs),
        "crossings_after": len(after_pairs),
        "rigid_rounding_pairs": rounding_pairs,
        "deepest_remaining_penetration_m": float(crossing_depths(current, faces, after_pairs).max(initial=0.0)) if after_pairs else 0.0,
        "max_displacement_m": float(movement.max(initial=0.0)),
        "p95_displacement_m": float(np.percentile(movement[solved], 95)) if solved.any() else 0.0,
        "inverted_faces_away_from_crease": int(np.count_nonzero(turned_after & ~np.any(crease[faces], axis=1))),
        "solver_fault_faces": int(np.count_nonzero(turned_after & ~turned_before)),
        "skinned_turned_faces_left": int(np.count_nonzero(turned_after & turned_before)),
        "volume_change": float(volume_out / volume_target - 1) if abs(volume_target) > 1e-20 else 0.0,
        "folded_faces": len(_folded_faces(rest, current, faces)),
        **solve_report,
        "settled": bool(settled and not after_pairs),
        "converged": bool(settled and not after_pairs),
    }


def resolve(vertices, faces, regions, pairs, stiffness, fixed, max_depth_m=0.012):
    """Separate the listed region pairs with the smoothest skin displacement that does it.

    The skin bends like a thin sheet around the contacts. Every buried point
    must reach a small clearance outside the other region, and every region
    keeps its enclosed volume. ``stiffness`` is softness in 0..1; 0 is rigid.
    """
    original = np.asarray(vertices, float); faces = np.asarray(faces, np.int64); labels = np.asarray(regions)
    softness = np.asarray(stiffness, float); fixed = np.asarray(fixed, bool); cap = float(max_depth_m)
    count = len(original)
    if softness.shape != (count,) or fixed.shape != (count,):
        raise ValueError("stiffness and fixed must have one value per vertex")
    if np.any((softness < 0) | (softness > 1)): raise ValueError("stiffness values must be in 0..1")
    if cap < 0: raise ValueError("max_depth_m must be nonnegative")
    softness = np.where(fixed, 0.0, softness)
    pairs = list(pairs)
    face_labels = np.asarray([Counter(labels[f].tolist()).most_common(1)[0][0] for f in faces])
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    patches = {name: faces[face_labels == name] for name in names}
    keys = {tuple(sorted(pair, key=str)) for pair in pairs}
    involved = np.flatnonzero(np.isin(face_labels, names))

    def crossings(mesh):
        found = involved[crossing_pairs(mesh, faces[involved])] if len(involved) else np.empty((0, 2), int)
        return [(int(i), int(j)) for i, j in found
                if tuple(sorted((face_labels[i], face_labels[j]), key=str)) in keys]

    def tally(found):
        return dict(Counter(tuple(sorted((face_labels[i], face_labels[j]), key=str)) for i, j in found))

    edges = _edges(faces)
    lengths = np.linalg.norm(original[edges[:, 0]] - original[edges[:, 1]], axis=1)
    adjacency = sparse.coo_matrix((np.r_[lengths, lengths], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                                  shape=(count, count)).tocsr()

    def near(seeds, limit):
        return csgraph.dijkstra(adjacency, directed=False, indices=seeds, limit=limit, min_only=True) < limit

    areas = [np.linalg.norm(np.cross(original[p[:, 1]] - original[p[:, 0]], original[p[:, 2]] - original[p[:, 0]]), axis=1).sum() / 2
             for p in patches.values() if len(p)]
    reach = 0.25 * np.sqrt(min(areas, default=1.0))
    width, clearance = reach / 3, reach / 200
    reach = 2 * width
    before = crossings(original)
    sides = []
    for a, b in pairs:
        seam = np.intersect1d(patches[a], patches[b])
        beside_seam = near(seam, width / 2) if len(seam) else np.zeros(count, bool)
        for side, other in ((a, b), (b, a)):
            if len(patches[side]) and len(patches[other]):
                sides.append({"side": side, "other": other, "beside_seam": beside_seam,
                              "samples": _samples(patches[side], count), "touched": None,
                              "push": np.empty((0, 3))})

    def measure(mesh, entry):
        """Signed distance, push direction and target weights for every relevant sample."""
        samples, patch = entry["samples"], patches[entry["other"]]
        closed, closed_faces = _closed_patch(mesh, patch)
        triangles = closed[closed_faces]
        points = samples @ mesh
        low, high = triangles.min(axis=(0, 1)) - clearance, triangles.max(axis=(0, 1)) + clearance
        chosen = np.all((points >= low) & (points <= high), axis=1)
        chosen &= (samples @ entry["beside_seam"].astype(float)) == 0
        if entry["touched"] is not None:
            chosen |= entry["touched"]
        ids = np.flatnonzero(chosen)
        if not len(ids):
            return ids, np.empty(0), np.empty((0, 3)), sparse.csr_matrix((0, count))
        distance, tied, nearest, share, closest = _signed_distance(points[ids], triangles, len(patch), clearance)
        tied, nearest = np.array(tied), np.array(nearest)
        bary = _barycentric(np.array(closest), mesh[patch[nearest]]) * np.array(share)[:, None]
        target = sparse.csr_matrix((bary.ravel(), (np.repeat(tied, 3), patch[nearest].ravel())), shape=(len(ids), count))
        target = (sparse.diags(1 / np.bincount(tied, share, len(ids))) @ target).tocsr()
        keep = distance < clearance + 1e-12
        if entry["touched"] is not None:
            keep |= entry["touched"][ids] & (distance < width + 1e-12)
        ids, distance, target = ids[keep], distance[keep], target[keep]
        offset = points[ids] - target @ mesh
        raw = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        outward = np.sign(np.einsum("ij,ij->", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) or 1.0)
        smooth = np.zeros_like(closed)
        for k in range(3):
            np.add.at(smooth, closed_faces[:, k], raw * outward)
        smooth = target @ smooth[:count]
        smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-30)
        size = np.linalg.norm(offset, axis=1, keepdims=True)
        normal = np.where(size > 1e-3 * clearance, offset * np.sign(distance)[:, None] / np.maximum(size, 1e-30), smooth)
        return ids, distance, normal, target

    start_volume = {name: _patch_volume(original, patch)[0] for name, patch in patches.items() if len(patch)}
    moved = np.zeros_like(original)
    domain = np.zeros(count, bool)
    bending = _bending(original, faces, width)
    factor = None
    iterations = 0
    final_change = 0.0
    final_residual = 0.0
    settled = False
    cap_limited = False
    cap_streak = 0
    relaxation = 0.5
    previous_residual = np.inf
    for iteration in range(150):
        iterations = iteration + 1
        mesh = original + moved
        rows, normals, needs = [], [], []
        for entry in sides:
            ids, distance, normal, target = measure(mesh, entry)
            if not len(ids):
                continue
            if entry["touched"] is None:
                entry["touched"] = np.zeros(entry["samples"].shape[0], bool)
            entry["touched"][ids] = True
            samples = entry["samples"][ids]
            depth = np.maximum(clearance - distance, 0)
            blend = np.clip(depth / width, 0, 1)[:, None]
            push = (1 - blend) * normal + blend * _patch_directions(samples, normal, depth, adjacency)
            push /= np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-12)
            # A direction that follows the moving skin keeps the outer loop from settling, so hold it from first touch.
            held_push = np.full((entry["samples"].shape[0], 3), np.nan)
            held_push[:len(entry["push"])] = entry["push"]
            fresh = np.isnan(held_push[ids, 0])
            held_push[ids[fresh]] = push[fresh]
            entry["push"] = held_push
            push = held_push[ids]
            along = np.einsum("ij,ij->i", push, normal)
            push = np.where(along[:, None] > 0.3, push, normal)
            along = np.where(along > 0.3, along, 1.0)
            relative = (samples - target).tocsr()
            limit = 0.95 * cap * ((samples + target) @ softness)
            rows.append(relative); normals.append(push)
            needs.append(np.minimum(np.einsum("ij,ij->i", push, relative @ moved) + (clearance - distance) / along, limit))
        if not rows:
            settled = True
            break
        rows, normals, needs = sparse.vstack(rows).tocsr(), np.vstack(normals), np.concatenate(needs)
        wanted = domain | near(np.unique(rows.indices), reach)
        if factor is None or np.any(wanted != domain):
            domain = wanted
            free = np.flatnonzero(domain & (softness > 0))
            if not len(free):
                break
            factor = splu(bending[free][:, free].tocsc())
        weights = (rows[:, free] @ sparse.diags(softness[free])).tocsr()
        held, targets, gradients = [], [], []
        for name, volume in start_volume.items():
            current, gradient = _patch_volume(mesh, patches[name])
            local = gradient[free] * softness[free, None]
            if np.any(local):
                held.append(local); gradients.append(factor.solve(local))
                targets.append(np.sum(gradient * moved) - (current - volume))
        held, inflate, targets = np.array(held), np.array(gradients), np.array(targets)
        volume_matrix = np.einsum("aik,bik->ab", held, inflate)
        volume_matrix += 1e-9 * np.trace(volume_matrix) * np.eye(len(held))
        coupling = np.stack([np.einsum("ij,ij->i", normals, weights @ field) for field in inflate], axis=1)
        needed = needs - coupling @ np.linalg.solve(volume_matrix, targets)
        # Few contacts carry load, so solve a working set and add whatever it leaves violated.
        working, response = np.empty(0, int), np.empty((len(free), 0))
        shortfall = needed
        while True:
            open_contacts = np.setdiff1d(np.flatnonzero(shortfall > 1e-3 * clearance), working)
            if not len(open_contacts):
                break
            ranked = open_contacts[np.argsort(-shortfall[open_contacts], kind="stable")]
            batch = 100
            cutoff = shortfall[ranked[min(batch - 1, len(ranked) - 1)]]
            added = ranked[shortfall[ranked] >= cutoff - 1e-12 * max(1.0, abs(cutoff))]
            working = np.r_[working, added]
            response = np.hstack((response, factor.solve(weights[added].T.toarray())))
            compliance = (weights[working] @ response) * (normals[working] @ normals[working].T)
            reduced = compliance - coupling[working] @ np.linalg.solve(volume_matrix, coupling[working].T)
            reduced = (reduced + reduced.T) / 2 + 1e-5 * np.diag(compliance).max() * np.eye(len(working))
            lower = np.linalg.cholesky(reduced)
            load = nnls(lower.T, solve_triangular(lower, needed[working], lower=True), maxiter=20 * len(working))[0]
            pressure = np.linalg.solve(volume_matrix, targets - coupling[working].T @ load)
            step = response @ (load[:, None] * normals[working]) + np.einsum("a,aik->ik", pressure, inflate)
            shortfall = needs - np.einsum("ij,ij->i", normals, weights @ step)
        if not len(working):
            step = np.einsum("a,aik->ik", np.linalg.solve(volume_matrix, targets), inflate)
        updated = np.zeros_like(moved)
        updated[free] = step * softness[free, None]
        size = np.linalg.norm(updated, axis=1)
        updated *= np.minimum(1.0, cap / np.maximum(size, 1e-30))[:, None]
        residual = float(np.abs(updated - moved).max(initial=0.0))
        final_residual = residual
        if residual > previous_residual * (1 + 1e-6):
            relaxation = max(relaxation * 0.5, 0.25)
        previous_residual = residual
        next_moved = moved + relaxation * (updated - moved)
        change = float(np.abs(next_moved - moved).max(initial=0.0))
        final_change = change
        moved = next_moved
        capped_fraction = np.mean(size[free] >= cap * (1 - 1e-6)) if cap > 0 and len(free) else 0.0
        cap_streak = cap_streak + 1 if capped_fraction > 0.25 else 0
        if cap_streak >= 3 and residual > 0.25 * cap:
            cap_limited = True
            break
        if residual < 1e-4 * clearance:
            settled = True
            remaining = crossings(original + moved)
            added = False
            for entry in sides:
                extra = _pierced_samples(original + moved, faces, remaining, entry["side"], entry["other"], face_labels)
                # Skin beside a shared seam always touches its neighbour, so asking for clearance there never settles.
                extra = extra[np.flatnonzero((extra @ entry["beside_seam"].astype(float)) == 0)]
                if extra.shape[0] and not entry.get("pierced"):
                    entry["samples"] = sparse.vstack([entry["samples"], extra]).tocsr()
                    entry["touched"] = np.r_[entry["touched"] if entry["touched"] is not None
                                             else np.zeros(entry["samples"].shape[0] - extra.shape[0], bool),
                                             np.ones(extra.shape[0], bool)]
                    entry["pierced"] = added = True
            if not added:
                break
            relaxation = 0.5
            previous_residual = np.inf
            settled = False
    out = original + moved
    found_after = crossings(out)
    after = tally(found_after)
    seams = {tuple(sorted((entry["side"], entry["other"]), key=str)): entry["beside_seam"] for entry in sides}
    seam_after = tally([(i, j) for i, j in found_after
                        if np.any(seams[tuple(sorted((face_labels[i], face_labels[j]), key=str))][faces[[i, j]]])])
    deepest, excluded = 0.0, 0
    for entry in sides:
        distance, _, _, capped = penetration(out, faces, labels, face_labels, entry["side"], entry["other"])
        excluded += int(capped.sum())
        deepest = max(deepest, float(np.max(-distance[~capped], initial=0.0)))
    volume = {}
    for label in np.unique(labels).tolist():
        patch = faces[face_labels == label]
        if len(patch):
            old, new = _patch_volume(original, patch)[0], _patch_volume(out, patch)[0]
            volume[label] = (new - old) / old if old else 0.0
    move = np.linalg.norm(moved, axis=1)
    t0, t1 = original[faces], out[faces]
    n0 = np.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0]); n1 = np.cross(t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0])
    return out, {
        "crossings_before": tally(before), "crossings_after": after, "crossings_beside_seam_after": seam_after, "deepest_remaining_penetration_m": deepest,
        "max_displacement_m": float(move.max(initial=0)), "p95_displacement_m": float(np.percentile(move, 95)),
        "volume_change": volume, "edge_stretch_range": _edge_range(original, out, faces),
        "inverted_faces": int(np.count_nonzero(np.einsum("ij,ij->i", n0, n1) < 0)), "cap_excluded_vertices": excluded,
        "iterations": iterations, "final_change_m": final_change, "final_residual_m": final_residual, "settled": settled, "cap_limited": cap_limited,
        "converged": settled and not any(after.values())}
