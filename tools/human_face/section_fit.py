"""Section-based head and neck carriage sculpt with edge-strain relaxation."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize


@dataclass(frozen=True)
class Profile:
    """Section stations and anatomical control points in the registered millimetre frame."""

    stations: tuple = (
        (1405, 0, 0, 0), (1450, 2, 1, 1), (1480, 5, 1, 3),
        (1500, 10, 0, 4), (1520, 4, 1, 6), (1540, 5, 15, 4),
        (1560, -5, 5, 1), (1580, -9, 0, 0), (1600, -6, 0, 0),
        (1630, 0, 0, 0), (1680, 3, 0, 0), (1720, 0, 0, 0),
    )
    angle: tuple = (44.0, 1540.0)
    chin: tuple = (138.0, 1510.0)
    hinge: tuple = (38.0, 1587.0)
    mastoid: tuple = (7.0, 1562.0)
    sternum: tuple = (71.0, 1435.0)
    jaw_flare: float = 4.7
    jaw_depth: float = 4.1
    scm: float = 4.8


COMMANDER = Profile()


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _band(distance, radius):
    return np.exp(-((distance / radius) ** 2))


def _line(first, second, coordinate):
    return first[1] + (second[1] - first[1]) * (coordinate - first[0]) / (second[0] - first[0])


def cage(vertices, allowed, profile=COMMANDER):
    """Return active vertices and requested displacement for the anatomical profile."""
    vertices = np.asarray(vertices, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or allowed.shape != (len(vertices),):
        raise ValueError("vertices must have shape (n, 3) and allowed must have shape (n,)")

    x, y, z = vertices.T
    absolute_x = abs(x)
    stations = np.asarray(profile.stations)
    back, narrow, advance = PchipInterpolator(
        stations[:, 0], stations[:, 1:], axis=0
    )(np.clip(y, stations[0, 0], stations[-1, 0])).T

    lower = y - _line(profile.angle, profile.chin, z)
    posterior = z - _line(profile.angle[::-1], profile.hinge[::-1], y)
    side = _smooth((absolute_x - 17) / 29)
    ear = _smooth((1578 - y) / 20)
    body = _smooth((lower + 20) / 24) * _smooth((posterior + 17) / 18)
    angle = body * side * _band(lower, 24) * _band(posterior, 63) * ear
    cheek = body * side * _band(posterior - 9, 22) * _band(y - 1555, 32)
    under = _band(lower + 15, 12) * _smooth((z - 23) / 30) * _smooth((130 - z) / 42)

    track = _line(profile.mastoid[::-1], profile.sternum[::-1], y)
    neck = ((1 - body) * ear * side * _smooth((87 - absolute_x) / 31)
            * _smooth((y - 1420) / 65))
    column = _band(z - track, 13) * _band(y - 1503, 69)
    lateral = neck * (
        -narrow - 4.5 * _band(z - 15, 21) * _band(y - 1540, 19)
        + profile.scm * column - 2.1 * _band(z - track - 17, 11)
    )
    lateral += (profile.jaw_flare * angle + 0.65 * cheek - 5.2 * under * side
                - 16.4 * _band(z - 45, 17) * _band(lower + 20, 10) * side)
    rear = _smooth((9 - z) / 48)
    dz = rear * back + advance * (1 - rear) * (1 - body) * _smooth((71 - z) / 30)
    dz += profile.jaw_depth * _band(y - 1524, 23) * _smooth((z - 89) / 46)
    dz -= 2.2 * cheek + 1.8 * under * side
    dy = -2.3 * angle - 1.4 * _band(y - 1521, 19) * _smooth((z - 90) / 42) + 2.0 * under
    dy -= (4.5 * _band(y - 1482, 31) * _smooth((absolute_x - 39) / 28)
           * _smooth((109 - absolute_x) / 32) * _band(z, 61))

    scale = (_smooth((110 - absolute_x) / 32) * _smooth((y - 1405) / 30)
             * _smooth((1721 - y) / 22))
    shoulder_freeze = 1 - _smooth(absolute_x / 76) * _smooth((1490 - y) / 18)
    masseter_relief = 2.0 * _band(y - 1555, 18) * _smooth((posterior + 7) / 18) * side
    lateral -= masseter_relief
    active = (
        ((absolute_x < 69) | (y > 1510))
        & ~((absolute_x < 14) & (z > 59) & (y < 1503))
        & allowed & (scale > 0)
        & (((y < 1579) & ((y < 1542) | (z < 110))) | ((z < 3) & (y < 1721)))
    )
    displacement = np.column_stack((np.sign(x) * lateral, dy, dz)) * scale[:, None]
    displacement *= shoulder_freeze[:, None]
    displacement[~active] = 0
    return active, displacement


def fit(vertices, previous, fresh, faces, guarded_rest, allowed, profile=COMMANDER):
    """Apply the profile displacement and relax it against mesh-edge strain bounds.

    ``previous`` is the predecessor neutral. For ``fresh``, supply that same
    neutral on the first pass and the fitted neutral on the held pass (mm);
    ``guarded_rest`` is the rest mesh. ``allowed`` is the caller's T-face and
    geometric vertex mask. The return is a copy of ``vertices`` with the fit
    applied only to active cage vertices.
    """
    vertices = np.asarray(vertices, dtype=float)
    previous = np.asarray(previous, dtype=float)
    fresh = np.asarray(fresh, dtype=float)
    guarded_rest = np.asarray(guarded_rest, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    allowed = np.asarray(allowed, dtype=bool)
    if (vertices.ndim != 2 or vertices.shape[1] != 3
            or previous.shape != vertices.shape or fresh.shape != vertices.shape
            or guarded_rest.shape != vertices.shape or allowed.shape != (len(vertices),)):
        raise ValueError("vertices, predecessor meshes, guarded rest, and mask shapes must agree")
    if faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("faces must be valid triangles indexing vertices")

    domain, target = cage(vertices, allowed, profile)
    edge_faces = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(edge_faces, axis=1), axis=0)
    edges = edges[np.any(domain[edges], axis=1)]
    if not len(edges):
        return vertices.copy()

    ids, inverse = np.unique(edges.ravel(), return_inverse=True)
    i, j = inverse.reshape(-1, 2).T
    active = domain[ids]
    target = target[ids]
    target[~active] = 0
    origin = vertices[ids]
    a, b = edges.T
    reference_length = np.linalg.norm(guarded_rest[a] - guarded_rest[b], axis=1)
    previous_length = np.linalg.norm(previous[a] - previous[b], axis=1)
    lower = np.maximum(0.507 * reference_length, 0.505 * previous_length)
    upper = np.minimum(1.492 * reference_length, 1.492 * previous_length)
    fresh_length = np.linalg.norm(fresh[a] - fresh[b], axis=1)
    lower = np.maximum(lower, 0.501 * fresh_length)
    upper = np.minimum(upper, 1.499 * fresh_length)
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("edge strain bounds must be finite")
    if np.any(lower > upper):
        raise ValueError("infeasible edge strain bounds")

    def objective_gradient(q, weight):
        delta = np.zeros_like(origin)
        delta[active] = q.reshape(-1, 3)
        difference = delta - target
        edge_delta = delta[i] - delta[j]
        current = origin[i] - origin[j] + edge_delta
        size = np.linalg.norm(current, axis=1)
        error = size - np.clip(size, lower, upper)
        strain_gradient = np.divide(weight * error, size, out=np.zeros_like(size), where=size > 0)
        loss = (np.sum(difference ** 2) + 0.125 * np.sum(edge_delta ** 2)
                + weight * np.dot(error, error))
        pair_gradient = 0.125 * edge_delta + strain_gradient[:, None] * current
        for axis in range(3):
            difference[:, axis] += (
                np.bincount(i, pair_gradient[:, axis], len(ids))
                - np.bincount(j, pair_gradient[:, axis], len(ids))
            )
        return 0.5 * loss, difference[active].ravel()

    q = target[active].ravel()
    for weight in (30.0, 400.0, 3000.0):
        q = minimize(
            objective_gradient, q, args=(weight,), jac=True, method="L-BFGS-B",
            options={"maxiter": 230, "ftol": 1e-12},
        ).x
        if q.shape != (int(active.sum()) * 3,) or not np.isfinite(q).all():
            raise RuntimeError("optimizer returned an invalid displacement")
    result = vertices.copy()
    result[ids[active]] += q.reshape(-1, 3)
    if not np.isfinite(result).all():
        raise RuntimeError("optimizer produced non-finite final vertices")

    final_length = np.linalg.norm(result[a] - result[b], axis=1)
    for reference in (reference_length, previous_length, fresh_length):
        reference_lower = 0.5 * reference
        reference_upper = 1.5 * reference
        tolerance = 1e-8 * np.maximum(1.0, reference)
        if np.any(final_length < reference_lower - tolerance) or np.any(
                final_length > reference_upper + tolerance):
            raise RuntimeError("final edge strain is outside [0.5, 1.5]")
    return result
