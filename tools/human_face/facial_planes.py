"""Reusable registered-mm facial plane and auricle pass for carriage meshes."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .auricle import field as auricle_field


@dataclass(frozen=True)
class Profile:
    rim_recede: float = 3.0
    crest_advance: float = 3.4
    cheek_arch: float = 2.0
    temple_recede: float = 2.0
    nape_depth: float = 3.65
    nape_y_center: float = 1530.0
    nape_y_width: float = 11.0
    nape_width: float = 30.0
    nape_center_length: float = 1.25
    cheek_taper: float = 10.5
    masseter_projection: float = 2.4
    nape_round: float = 1.8
    neck_insertion: float = 2.05
    posterior_round: float = 1.5
    cheek_breadth: float = 0.0


COMMANDER = Profile()


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _band(distance, radius):
    return np.exp(-np.square(distance / radius))


def cage(vertices, profile, allowed, *, ear=None, neck=None):
    """Return the skull and auricle domain plus target displacement."""
    vertices = np.asarray(vertices, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or allowed.shape != (len(vertices),):
        raise ValueError("vertices must have shape (N, 3) and allowed must have shape (N,)")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite")
    x, y, z = vertices.T
    absolute_x = np.abs(x)

    rim = _band(absolute_x - 30.0, 10.5) * _band(y - 1605.0, 15.0) * _band(z - 126.0, 16.0)
    crest = _band(absolute_x - 50.0, 11.0) * _band(y - 1598.0, 16.0) * _band(z - 112.0, 19.0)
    crest *= _smooth((z - 96.0) / 13.0)
    cheek_plane = _band(absolute_x - 54.0, 17.0) * _band(y - 1598.0, 27.0) * _band(z - 70.0, 24.0)
    masseter_arch = _band(absolute_x - 66.0, 16.0) * _band(y - 1577.0, 28.0) * _band(z - 58.0, 24.0)
    lower_cheek = _band(absolute_x - 64.0, 15.0) * _band(y - 1570.0, 14.0) * _band(z - 76.0, 26.0)
    masseter = _band(absolute_x - 60.0, 13.0) * _band(y - 1575.0, 19.0) * _band(z - 58.0, 19.0)
    temple = _band(absolute_x - 52.0, 13.0) * _band(y - 1617.0, 18.0) * _band(z - 76.0, 22.0)

    nape = _band(y - profile.nape_y_center, profile.nape_y_width) * _band(z + 40.0, 27.0)
    nape_break = _band(y - 1550.0, 11.0) * _band(z + 52.0, 22.0) * _band(absolute_x, 64.0)
    nape *= profile.nape_center_length * _band(absolute_x, profile.nape_width)
    face_dz = -profile.rim_recede * rim + profile.crest_advance * crest
    face_dz += profile.cheek_arch * (cheek_plane + 0.72 * masseter_arch) - profile.temple_recede * temple
    face_dz += profile.masseter_projection * masseter
    malar_inset = 7.5 * _band(absolute_x - 50.0, 15.0) * _band(y - 1598.0, 22.0) * _band(z - 112.0, 28.0)
    dx = 1.25 * cheek_plane + 0.55 * masseter_arch - 0.55 * temple - malar_inset
    dx -= profile.cheek_taper * lower_cheek
    # Span the lateral arch and masseter without widening the central chin.
    side = _smooth((absolute_x - 42.) / 18.) * _smooth((76. - absolute_x) / 7.)
    side *= _smooth((z - 32.) / 18.) * _smooth((111. - z) / 30.)
    side *= _smooth((1621. - y) / 23.) * _smooth((y - 1555.) / 16.)
    dx += np.clip(profile.cheek_breadth, -4., 4.) * side
    dy = -0.35 * (cheek_plane + 0.72 * masseter_arch)
    face_scale = _smooth((absolute_x - 18.0) / 10.0) * _smooth((104.0 - absolute_x) / 24.0)
    face_scale *= _smooth((y - 1555.0) / 11.0) * _smooth((1721.0 - y) / 22.0)
    face_scale *= _smooth((z + 60.0) / 22.0) * _smooth((180.0 - z) / 24.0)
    eye_falloff = _smooth((absolute_x - 15.0) / 4.0) * _smooth((47.0 - absolute_x) / 4.0)
    eye_falloff *= _smooth((y - 1616.0) / 4.0) * _smooth((1634.0 - y) / 4.0)
    eye_falloff *= _smooth((z - 91.0) / 4.0)
    face_scale *= 1.0 - eye_falloff
    nape_scale = _smooth((y - 1495.0) / 24.0) * _smooth((1556.0 - y) / 14.0)
    nape_scale *= _smooth((z + 60.0) / 22.0) * _smooth((-3.0 - z) / 14.0) * _smooth((82.0 - absolute_x) / 12.0)
    insertion = _smooth((y - 1511.0) / 4.0) * _smooth((1537.0 - y) / 12.0)
    insertion *= _smooth((absolute_x - 49.0) / 5.0) * _smooth((67.0 - absolute_x) / 7.0)
    insertion *= _smooth((z - 20.0) / 3.0) * _smooth((36.0 - z) / 6.0)
    insertion *= _band(y - 1516.0, 16.0)

    protected_eye = (absolute_x >= 19.0) & (absolute_x <= 43.0) & (y >= 1620.0) & (y <= 1630.0) & (z > 95.0)
    face_domain = (absolute_x > 22.0) & (absolute_x < 78.0) & (y >= 1555.0) & (y < 1721.0) & (z > -60.0) & (z < 180.0)
    nape_domain = (absolute_x < 82.0) & (y >= 1495.0) & (y < 1556.0) & (z > -60.0) & (z < 20.0)
    occipital = _band(y - 1590.0, 12.0) * _band(z + 72.0, 20.0) * _band(absolute_x, 64.0)
    occipital_smoothing = _band(y - 1600.0, 10.0) * _band(z + 75.0, 24.0) * _band(absolute_x, 68.0)
    occipital_domain = (absolute_x < 82.0) & (y >= 1556.0) & (y < 1645.0) & (z > -100.0) & (z < 0.0)
    face_domain &= ~protected_eye & (face_scale > 1e-5)
    nape_domain &= nape_scale > 1e-5
    insertion_domain = (neck is None) & (absolute_x < 82.0) & (y >= 1495.0) & (y < 1556.0) & (z > -60.0) & (z < 43.0)
    insertion_domain &= (profile.neck_insertion > 0.0) & (insertion > 1e-5)
    domain = (face_domain | nape_domain | occipital_domain | insertion_domain) & allowed
    displacement = np.column_stack((np.sign(x) * dx, dy, face_dz)) * face_scale[:, None]
    displacement[:, 2] -= profile.nape_depth * nape * nape_scale
    vault = _band(y - 1591.0, 29.0) * _band(z + 73.0, 28.0) * _band(absolute_x, 64.0)
    displacement[:, 2] -= (4.5 * occipital + 0.93 * vault) * occipital_domain
    displacement[:, 2] += profile.posterior_round * occipital_smoothing * occipital_domain
    if neck is None:
        displacement[:, 0] += np.sign(x) * profile.neck_insertion * insertion
    displacement[:, 2] -= profile.nape_round * nape_break
    displacement[~domain] = 0.0

    if neck is not None:
        from . import cervical
        active, extra = cervical.field(vertices, neck)
        domain |= active & allowed
        displacement += extra * allowed[:, None]
    if ear is None:
        ear_active, ear_displacement = auricle_field(vertices)
    else:
        from . import pinna
        ear_active, ear_displacement = pinna.field(vertices, ear)
    ear_active &= allowed
    displacement += ear_displacement * allowed[:, None]
    return domain | ear_active, displacement


def _edges(faces):
    edge_faces = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    return np.unique(np.sort(edge_faces, axis=1), axis=0)


def _relaxed(vertices, previous, fresh, faces, rest, allowed, profile, ear, neck):
    domain, target = cage(vertices, profile, allowed, ear=ear, neck=neck)
    edges = _edges(faces)
    edges = edges[np.any(domain[edges], axis=1)]
    if not len(edges):
        return vertices.copy()
    ids, inverse = np.unique(edges.ravel(), return_inverse=True)
    i, j = inverse.reshape(-1, 2).T
    active = domain[ids]
    target = target[ids].copy()
    target[~active] = 0.0
    origin = vertices[ids]
    a, b = edges.T
    reference_length = np.linalg.norm(rest[a] - rest[b], axis=1)
    previous_length = np.linalg.norm(previous[a] - previous[b], axis=1)
    lower = np.maximum(0.507 * reference_length, 0.505 * previous_length)
    upper = np.minimum(1.492 * reference_length, 1.492 * previous_length)
    fresh_length = np.linalg.norm(fresh[a] - fresh[b], axis=1)
    lower = np.maximum(lower, 0.501 * fresh_length)
    upper = np.minimum(upper, 1.499 * fresh_length)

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
    result = vertices.copy()
    result[ids[active]] += q.reshape(-1, 3)
    return result


def apply(previous_carriage, rest_points, face_tags, profile=COMMANDER, *, ear=None, neck=None):
    """Fit facial planes to both carriage poses while retaining all other arrays.

    Inputs are a carriage dictionary containing ``faces``, ``neutral_mm`` and
    ``trial_mm``, the registered rest vertices in millimetres, and one tag per
    face. The returned dictionary copies every input array and replaces only
    the two fitted pose arrays.
    """
    if not isinstance(previous_carriage, dict):
        raise ValueError("previous_carriage must be a dictionary of arrays")
    carriage = {key: np.asarray(value).copy() for key, value in previous_carriage.items()}
    required = {"faces", "neutral_mm", "trial_mm"}
    if not required.issubset(carriage):
        raise ValueError("carriage requires faces, neutral_mm, and trial_mm arrays")
    faces = np.asarray(carriage["faces"], dtype=np.int64)
    rest_points = np.asarray(rest_points, dtype=np.float64)
    tags = np.asarray(face_tags)
    neutral = np.asarray(carriage["neutral_mm"], dtype=np.float64)
    trial = np.asarray(carriage["trial_mm"], dtype=np.float64)
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or neutral.ndim != 2 or neutral.shape[1] != 3
            or trial.shape != neutral.shape or rest_points.shape != neutral.shape
            or tags.shape != (len(faces),)):
        raise ValueError("carriage poses, rest points, faces, and face tags must have matching mesh shapes")
    if (np.any(faces < 0) or np.any(faces >= len(neutral))
            or not all(np.isfinite(points).all() for points in (neutral, trial, rest_points))):
        raise ValueError("mesh indices must be valid and mesh points finite")

    allowed = np.ones(len(rest_points), dtype=bool)
    allowed[faces[tags != "T"]] = False
    for pose in (neutral, trial):
        x, y, _ = pose.T
        allowed &= (np.abs(x) < 110.0) & (y > 1405.0)
        allowed &= (np.abs(x) < 69.0) | (y > 1510.0)
    fitted_neutral = _relaxed(neutral, neutral, neutral, faces, rest_points, allowed, profile, ear, neck)
    fitted_trial = _relaxed(trial, neutral, fitted_neutral, faces, rest_points, allowed, profile, ear, neck)
    carriage["neutral_mm"] = fitted_neutral
    carriage["trial_mm"] = fitted_trial
    return carriage
