"""Accelerated centerline intersection filtering against a triangle mesh."""

import numpy as np
from numba import njit


_CONTACT_EPSILON = 1e-10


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
            first = int(np.floor((lo - _CONTACT_EPSILON - lower[axis]) / cell_size))
            last = int(np.floor((hi + _CONTACT_EPSILON - lower[axis]) / cell_size))
            first = max(0, first)
            last = min(dims[axis] - 1, last)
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
def _triangle_segment_hit(start, end, a, b, c):
    """Return first segment contact and whether it overlaps the face in-plane."""
    direction = end - start
    edge1 = b - a
    edge2 = c - a
    normal = np.cross(edge1, edge2)
    normal_length = np.sqrt(np.dot(normal, normal))
    if normal_length <= 1e-24:
        return False, 0.0, False

    distance0 = np.dot(start - a, normal) / normal_length
    distance1 = np.dot(end - a, normal) / normal_length
    tolerance = 1e-10
    if abs(distance0) <= tolerance and abs(distance1) <= tolerance:
        axis = 0
        if abs(normal[1]) > abs(normal[axis]):
            axis = 1
        if abs(normal[2]) > abs(normal[axis]):
            axis = 2
        first = (axis + 1) % 3
        second = (axis + 2) % 3
        area = ((b[first] - a[first]) * (c[second] - a[second]) -
                (b[second] - a[second]) * (c[first] - a[first]))
        if abs(area) <= 1e-24:
            return False, 0.0, False
        sign = 1.0 if area > 0.0 else -1.0
        lower_t = 0.0
        upper_t = 1.0
        for edge_index in range(3):
            if edge_index == 0:
                p, q = a, b
            elif edge_index == 1:
                p, q = b, c
            else:
                p, q = c, a
            ex = q[first] - p[first]
            ey = q[second] - p[second]
            sx = start[first] - p[first]
            sy = start[second] - p[second]
            value0 = sign * (ex * sy - ey * sx)
            slope = sign * (ex * direction[second] - ey * direction[first])
            if abs(slope) <= 1e-24:
                if value0 < -tolerance:
                    return False, 0.0, False
                continue
            boundary = (-tolerance - value0) / slope
            if slope > 0.0:
                lower_t = max(lower_t, boundary)
            else:
                upper_t = min(upper_t, boundary)
            if lower_t > upper_t + tolerance:
                return False, 0.0, False
        if upper_t < -tolerance or lower_t > 1.0 + tolerance:
            return False, 0.0, False
        hit_t = max(0.0, lower_t)
        return True, hit_t, upper_t > hit_t + tolerance

    denominator = distance0 - distance1
    if abs(denominator) <= 1e-24:
        return False, 0.0, False
    hit_t = distance0 / denominator
    if hit_t < -tolerance or hit_t > 1.0 + tolerance:
        return False, 0.0, False
    point = start + hit_t * direction
    d00 = np.dot(edge1, edge1)
    d01 = np.dot(edge1, edge2)
    d11 = np.dot(edge2, edge2)
    relative = point - a
    d20 = np.dot(relative, edge1)
    d21 = np.dot(relative, edge2)
    determinant = d00 * d11 - d01 * d01
    if determinant <= 1e-24:
        return False, 0.0, False
    u = (d11 * d20 - d01 * d21) / determinant
    v = (d00 * d21 - d01 * d20) / determinant
    if u < -tolerance or v < -tolerance or u + v > 1.0 + tolerance:
        return False, 0.0, False
    return True, max(0.0, hit_t), False


@njit(cache=True)
def _segment_hits(start, end, vertices, faces, offsets, entries, lower, cell_size, dims,
                  allow_root_contact):
    segment = end - start
    seg_len_sq = np.dot(segment, segment)
    if seg_len_sq <= 1e-24:
        return False
    cell_lo = np.empty(3, dtype=np.int32)
    cell_hi = np.empty(3, dtype=np.int32)
    for axis in range(3):
        lo = min(start[axis], end[axis])
        hi = max(start[axis], end[axis])
        first = int(np.floor((lo - _CONTACT_EPSILON - lower[axis]) / cell_size))
        last = int(np.floor((hi + _CONTACT_EPSILON - lower[axis]) / cell_size))
        if last < -1 or first > dims[axis]:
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
                    b = vertices[faces[tri, 1]]
                    c = vertices[faces[tri, 2]]
                    separated = False
                    for axis in range(3):
                        tri_lo = min(a[axis], b[axis], c[axis]) - _CONTACT_EPSILON
                        tri_hi = max(a[axis], b[axis], c[axis]) + _CONTACT_EPSILON
                        if tri_hi < min(start[axis], end[axis]) or tri_lo > max(start[axis], end[axis]):
                            separated = True
                            break
                    if separated:
                        continue
                    hit, t, coplanar_overlap = _triangle_segment_hit(start, end, a, b, c)
                    if hit and (t > 1e-10 or coplanar_overlap or not allow_root_contact):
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
                         lower, cell_size, dims, True):
            result[strand] = True
            continue
        for point in range(2, points.shape[1]):
            if _segment_hits(points[strand, point - 1].astype(np.float64),
                             points[strand, point].astype(np.float64), vertices,
                             faces, offsets, entries, lower, cell_size, dims, False):
                result[strand] = True
                break
    return result


def collision_mask(points, ids, bc, vertices, faces):
    """Return strands departing inward or intersecting any mesh triangle.

    ``ids`` and ``bc`` identify each exact surface root. Only a non-coplanar
    contact at the initial root endpoint is ignored; later segment-start hits
    and any positive-length coplanar overlap are collisions.
    """
    points = np.asarray(points)
    ids = np.asarray(ids)
    bc = np.asarray(bc)
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    if not all(np.issubdtype(array.dtype, np.number) and
               not np.issubdtype(array.dtype, np.complexfloating)
               for array in (points, ids, bc, vertices, faces)):
        raise ValueError("points, indices, barycentric coordinates, and mesh must be numeric")
    if points.ndim != 3 or points.shape[1:] != (30, 3):
        raise ValueError("points must have shape (N, 30, 3)")
    if ids.shape != (len(points),) or bc.shape != (len(points), 3):
        raise ValueError("ids and bc must have shapes (N,) and (N, 3)")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("vertices and faces must have shapes (V, 3) and (F, 3)")
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("vertices and faces must be nonempty")
    if not np.isfinite(points).all() or not np.isfinite(vertices).all():
        raise ValueError("nonfinite trajectory or mesh")
    if (not np.isfinite(ids).all() or np.any(ids != np.floor(ids)) or
            not np.isfinite(faces).all() or np.any(faces != np.floor(faces))):
        raise ValueError("invalid triangle index")
    if np.any(ids < 0) or np.any(ids >= len(faces)):
        raise ValueError("ids contains an invalid face index")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("invalid triangle index")
    if not np.isfinite(bc).all():
        raise ValueError("invalid barycentric coordinates")
    if (np.any(bc < -1e-10) or np.any(bc > 1.0 + 1e-10) or
            not np.allclose(bc.sum(axis=1), 1.0, atol=1e-10, rtol=0.0)):
        raise ValueError("invalid barycentric coordinates")
    points = np.ascontiguousarray(points, dtype=np.float32)
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    bc = np.ascontiguousarray(bc, dtype=np.float64)
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    if len(ids) == 0:
        return np.zeros(0, dtype=bool)
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    span = float(np.max(upper - lower))
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("mesh must have finite, nonzero extent")
    lower = points.min(axis=(0, 1)).astype(float) - .001
    upper = points.max(axis=(0, 1)).astype(float) + .001
    cell_size = max(3., float(max(upper - lower)) / 128)
    dims = np.maximum(1, np.ceil((upper - lower) / cell_size).astype(np.int32) + 1)
    offsets, entries = _build_grid(vertices, faces, lower, cell_size, dims)
    return _collide(points, ids, bc, vertices, faces, offsets, entries,
                    lower, cell_size, dims)
