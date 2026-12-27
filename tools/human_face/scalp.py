"""Stereographic scalp chart. All guides start on the held portrait mesh."""

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

ORIGIN = np.array([0.0, 1630.0, 34.0])
SCALE = np.array([82.0, 103.0, 98.0])


def border(angle):
    return np.interp(
        np.abs(angle),
        [
            0,
            7,
            16,
            26,
            36,
            43,
            49,
            54,
            61,
            67,
            71,
            76,
            82,
            87,
            92,
            100,
            113,
            122,
            135,
            156,
            180,
        ],
        [
            1694,
            1696,
            1697,
            1696,
            1690,
            1680,
            1672,
            1668,
            1654,
            1631,
            1612,
            1605,
            1615,
            1629,
            1641,
            1647,
            1642,
            1618,
            1581,
            1568,
            1564,
        ],
    )


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def chart(vertices):
    displacement = (vertices - ORIGIN) / SCALE
    radius = np.linalg.norm(displacement, axis=1)
    denominator = np.maximum(0.05, radius + displacement[:, 1])
    uv = 180 * displacement[:, [0, 2]] / denominator[:, None]
    return uv, radius


def surface(vertices, faces):
    uv, radius = chart(vertices)
    # Remove pinnae from the envelope used for combing along the skull.
    x, y, z = vertices.T
    valid = (
        (y > 1530)
        & (radius > 0.72)
        & (radius < 1.38)
        & ~((abs(x) > 68) & (y < 1647) & (z < 43))
    )
    grid = np.column_stack((uv + 410, radius))
    depth = _raster(grid, faces[valid[faces].all(1)], 821, 821)
    missing = ~np.isfinite(depth)
    nearest = distance_transform_edt(
        missing,
        return_distances=False,
        return_indices=True,
    )
    field = depth[tuple(nearest)]
    return gaussian_filter(field, 2.5)


def unchart(uv, field):
    radius = map_coordinates(field, (uv[:, ::-1] + 410).T, order=1, mode="nearest")
    x, z = (uv / 180).T
    squared_radius = x * x + z * z
    direction = np.column_stack((2 * x, 1 - squared_radius, 2 * z))
    direction /= (1 + squared_radius)[:, None]
    points = ORIGIN + direction * radius[:, None] * SCALE
    normal = direction / SCALE
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return points, normal


def roots(vertices, faces, rng, rate):
    eligible = np.where((vertices[faces, 1] > 1530).all(1))[0]
    first, second, third = vertices[faces[eligible]].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(second - first, third - first), axis=1) * 0.5
    ids = np.repeat(eligible, rng.poisson(area * 1.58 * rate))
    barycentrics = rng.dirichlet([1] * 3, len(ids))
    points = np.einsum("ij,ijk->ik", barycentrics, vertices[faces[ids]])
    x, y, z = points.T
    azimuth = np.degrees(np.arctan2(x, z - 34))
    absolute_azimuth = abs(azimuth)
    margin = (
        y
        - border(azimuth)
        + 1.35 * np.sin(0.38 * azimuth)
        + 1.2 * np.cos(0.17 * azimuth)
        + 0.72 * np.sin(azimuth * 1.71)
        + 1.45 * np.sin(azimuth * 0.056)
    )
    # Angular distance matters more than height on the vertical temple edge.
    margin /= 1 + 1.98 * smooth((absolute_azimuth - 49) / 19) * smooth(
        (99 - absolute_azimuth) / 14
    )
    probability = smooth((margin + 8) / 21.0) * (0.84 + 0.16 * smooth((y - 1600) / 73))
    accepted = (
        (rng.random(len(x)) < probability)
        & ~((y < 1647) & (abs(x) > 68) & (z < 43))
        & ((y > 1630) | (absolute_azimuth > 65))
    )
    return ids[accepted], barycentrics[accepted], points[accepted], margin[accepted]


@njit(cache=False)
def _raster(points, faces, width, height):
    depth = np.full((height, width), -np.inf, np.float32)
    for face in range(len(faces)):
        a = points[faces[face, 0]]
        b = points[faces[face, 1]]
        c = points[faces[face, 2]]
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - a[0], c[1] - a[1]
        determinant = ux * vy - uy * vx
        if abs(determinant) < 1.0e-10:
            continue
        ymin = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        ymax = min(height, int(np.floor(max(a[1], b[1], c[1]))) + 1)
        xmin = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        xmax = min(width, int(np.floor(max(a[0], b[0], c[0]))) + 1)
        for y in range(ymin, ymax):
            for x in range(xmin, xmax):
                h = ((x - a[0]) * vy - (y - a[1]) * vx) / determinant
                k = ((y - a[1]) * ux - (x - a[0]) * uy) / determinant
                g = 1.0 - h - k
                if min(g, h, k) < -1.0e-7:
                    continue
                value = a[2] * g + b[2] * h + c[2] * k
                if value > depth[y, x]:
                    depth[y, x] = value
    return depth
