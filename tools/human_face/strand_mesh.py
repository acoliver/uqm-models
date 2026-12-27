"""Accelerated centerline intersection filtering against a triangle mesh."""

import numpy as np
from numba import njit


@njit(cache=True)
def _build_grid(vertices, faces, lower, cell_size, dims):
    counts = np.zeros(dims[0] * dims[1] * dims[2], dtype=np.int32)
    triangle_cells = np.empty((len(faces), 6), dtype=np.int32)
    for tri in range(len(faces)):
        a = vertices[faces[tri, 0]]
        b = vertices[faces[tri, 1]]
        c = vertices[faces[tri, 2]]
        for axis in range(3):
            lo = min(a[axis], b[axis], c[axis])
            hi = max(a[axis], b[axis], c[axis])
            first = int(np.floor((lo - lower[axis]) / cell_size))
            last = int(np.floor((hi - lower[axis]) / cell_size))
            if first < 0:
                first = 0
            if last >= dims[axis]:
                last = dims[axis] - 1
            triangle_cells[tri, axis] = first
            triangle_cells[tri, axis + 3] = last
        for z in range(triangle_cells[tri, 2], triangle_cells[tri, 5] + 1):
            for y in range(triangle_cells[tri, 1], triangle_cells[tri, 4] + 1):
                for x in range(triangle_cells[tri, 0], triangle_cells[tri, 3] + 1):
                    counts[(z * dims[1] + y) * dims[0] + x] += 1

    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    for cell in range(len(counts)):
        offsets[cell + 1] = offsets[cell] + counts[cell]
    entries = np.empty(offsets[-1], dtype=np.int32)
    cursor = offsets[:-1].copy()
    for tri in range(len(faces)):
        for z in range(triangle_cells[tri, 2], triangle_cells[tri, 5] + 1):
            for y in range(triangle_cells[tri, 1], triangle_cells[tri, 4] + 1):
                for x in range(triangle_cells[tri, 0], triangle_cells[tri, 3] + 1):
                    cell = (z * dims[1] + y) * dims[0] + x
                    entries[cursor[cell]] = tri
                    cursor[cell] += 1
    return offsets, entries


@njit(cache=True)
def _segment_hits(start, end, vertices, faces, offsets, entries, lower, cell_size, dims):
    segment = end - start
    seg_len_sq = np.dot(segment, segment)
    if seg_len_sq <= 1e-24:
        return False
    cell_lo = np.empty(3, dtype=np.int32)
    cell_hi = np.empty(3, dtype=np.int32)
    for axis in range(3):
        lo = min(start[axis], end[axis])
        hi = max(start[axis], end[axis])
        first = int(np.floor((lo - lower[axis]) / cell_size))
        last = int(np.floor((hi - lower[axis]) / cell_size))
        if last < 0 or first >= dims[axis]:
            return False
        cell_lo[axis] = max(0, first)
        cell_hi[axis] = min(dims[axis] - 1, last)

    for z in range(cell_lo[2], cell_hi[2] + 1):
        for y in range(cell_lo[1], cell_hi[1] + 1):
            for x in range(cell_lo[0], cell_hi[0] + 1):
                cell = (z * dims[1] + y) * dims[0] + x
                for offset in range(offsets[cell], offsets[cell + 1]):
                    tri = entries[offset]
                    a = vertices[faces[tri, 0]]
                    edge1 = vertices[faces[tri, 1]] - a
                    edge2 = vertices[faces[tri, 2]] - a
                    p = np.cross(segment, edge2)
                    determinant = np.dot(edge1, p)
                    if abs(determinant) <= 1e-12:
                        continue
                    inverse = 1.0 / determinant
                    tvec = start - a
                    u = np.dot(tvec, p) * inverse
                    if u < -1e-10 or u > 1.0 + 1e-10:
                        continue
                    q = np.cross(tvec, edge1)
                    v = np.dot(segment, q) * inverse
                    if v < -1e-10 or u + v > 1.0 + 1e-10:
                        continue
                    t = np.dot(edge2, q) * inverse
                    if t > 1e-6 and t <= 1.0 + 1e-10:
                        return True
    return False


@njit(cache=True)
def _collide(points, ids, bc, vertices, faces, offsets, entries, lower, cell_size, dims):
    result = np.zeros(len(points), dtype=np.bool_)
    for strand in range(len(points)):
        face_id = ids[strand]
        face = faces[face_id]
        root = (bc[strand, 0] * vertices[face[0]] +
                bc[strand, 1] * vertices[face[1]] +
                bc[strand, 2] * vertices[face[2]])
        normal = np.cross(vertices[face[1]] - vertices[face[0]],
                          vertices[face[2]] - vertices[face[0]])
        first_end = points[strand, 1].astype(np.float64)
        if np.dot(normal, first_end - root) < -1e-12:
            result[strand] = True
            continue
        if _segment_hits(root, first_end, vertices, faces, offsets, entries,
                         lower, cell_size, dims):
            result[strand] = True
            continue
        for point in range(2, points.shape[1]):
            if _segment_hits(points[strand, point - 1].astype(np.float64),
                             points[strand, point].astype(np.float64), vertices,
                             faces, offsets, entries, lower, cell_size, dims):
                result[strand] = True
                break
    return result


def collision_mask(points, ids, bc, vertices, faces):
    """Return strands departing inward or intersecting any mesh triangle.

    ``ids`` and ``bc`` identify each exact surface root. Segment zero starts at
    the barycentrically reconstructed root, and a hit at its t=0 endpoint is
    excluded so ordinary surface attachment is not classified as a collision.
    """
    points = np.ascontiguousarray(points, dtype=np.float32)
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    bc = np.ascontiguousarray(bc, dtype=np.float64)
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    if points.ndim != 3 or points.shape[1:] != (30, 3):
        raise ValueError("points must have shape (N, 30, 3)")
    if ids.shape != (len(points),) or bc.shape != (len(points), 3):
        raise ValueError("ids and bc must have shapes (N,) and (N, 3)")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("vertices and faces must have shapes (V, 3) and (F, 3)")
    if len(ids) == 0:
        return np.zeros(0, dtype=bool)
    if np.any(ids < 0) or np.any(ids >= len(faces)):
        raise ValueError("ids contains an invalid face index")
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    span = float(np.max(upper - lower))
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("mesh must have finite, nonzero extent")
    # Index only cells reached by the groom. Triangle AABBs straddling
    # the boundary are still included even if all three vertices lie outside.
    if not np.isfinite(points).all() or not np.isfinite(bc).all():
        raise ValueError('nonfinite trajectory or attachment')
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError('invalid triangle index')
    lower = points.min(axis=(0,1)).astype(float) - .001
    upper = points.max(axis=(0,1)).astype(float) + .001
    cell_size = max(3., float(max(upper-lower))/128)
    dims = np.maximum(1, np.ceil((upper - lower) / cell_size).astype(np.int32) + 1)
    offsets, entries = _build_grid(vertices, faces, lower, cell_size, dims)
    return _collide(points, ids, bc, vertices, faces, offsets, entries,
                    lower, cell_size, dims)
