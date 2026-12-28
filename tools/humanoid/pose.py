"""General pose solving for any humanoid skeleton.

A pose goal is data in schema ``humanoid-pose.v1``: a name, an optional
camera, a list of free parameter names, and a list of terms. Each term
asks for one measurable property of the joint positions produced by a
differentiable forward-kinematics callable. ``solve`` runs multi-start
bounded optimization over the free parameters and reports residuals in
each term's own unit.

Two optional top-level fields extend the goal without extra scripts:

* ``points`` defines derived points from joint positions. A point is
  either a fraction along a segment between two joints or points, or a
  signed offset from an origin along the normal of a plane through
  three joints or points. Terms that accept a joint name accept a
  point name instead, and points are defined in order, so a later
  point may build on an earlier one.

* ``coupled`` groups several body parameters behind one optimised
  value: a coupled name listed in ``free`` drives each of its listed
  parameters by a fixed share of the coupled value. The caller's
  limits for a driven parameter narrow the coupled range, so driven
  parameters always stay inside their limits. ``solve`` reports the
  real body parameters under ``parameters`` and the coupled values
  separately under ``coupled``.

A ``skin_point`` term rests a joint on the body's own skin, so one goal
fits bodies of different shapes. It takes the point at ``fraction``
along ``segment`` and the part of ``side`` perpendicular to the
segment. The target lies ``offset_cm`` beyond the outermost skin of
``region`` in that direction and follows the pose. The residual is the
distance in cm from ``joint`` to the target, within when it is at most
``sigma``. ``joint`` and the segment ends may be derived points.

No body model is imported or assumed: the caller supplies the
forward-kinematics callable, parameter names, limits and joint names.
Segment lengths are a property of the supplied callable; the solver
only ever moves parameters, so it cannot change them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import torch


SCHEMA = "humanoid-pose.v1"
SKIN_SAMPLES = 800
SKIN_TERMS = ("skin_clearance", "skin_point")

TOP_FIELDS = {"schema", "name", "camera", "free", "terms", "points", "coupled"}
CAMERA_FIELDS = {"focal_px", "cx", "cy", "distance_cm", "height_cm"}
POINT_FIELDS = {
    "segment": {"segment", "fraction"},
    "plane": {"origin", "plane", "distance_cm"},
}
COUPLED_FIELDS = {"limits", "drives"}
TERM_FIELDS = {
    "image_point": {"type", "joint", "pixel", "sigma", "inferred", "weight"},
    "world_point": {"type", "joint", "position_cm", "sigma"},
    "direction": {"type", "segment", "direction", "sigma_deg"},
    "separation": {"type", "segment", "other", "fixed", "min_cm"},
    "in_front": {"type", "nearer", "farther", "margin_cm"},
    "skin_clearance": {"type", "region", "other", "max_depth_cm", "weight"},
    "skin_point": {"type", "joint", "region", "segment", "fraction", "side", "offset_cm", "sigma"},
    "rest": {"type", "parameter", "value", "weight", "sigma"},
}


@dataclass(frozen=True)
class Skin:
    """Body surface for the skin terms: a differentiable map from the free
    parameters to vertices in cm, outward-wound faces and per-vertex region shares."""
    vertices: Callable
    faces: object
    regions: dict


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _check_number(value, where):
    if not _is_number(value):
        raise ValueError(f"{where} must be a finite number, got {value!r}")


def _check_vec3(value, where):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{where} must be a list of 3 numbers, got {value!r}")
    for component in value:
        _check_number(component, where)


def _check_joint(name, joint_names, where):
    if name not in joint_names:
        raise ValueError(f"{where} refers to unknown joint: {name!r}")


def _check_segment(value, joint_names, where):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where} must be a pair of joint names, got {value!r}")
    for name in value:
        _check_joint(name, joint_names, where)


def _validate_points(points, joint_names):
    """Validate the optional ``points`` field; return the point names in order."""
    if points is None:
        return []
    if not isinstance(points, dict):
        raise ValueError("points must be a JSON object")
    joint_set = set(joint_names)
    known = set(joint_set)
    names = []
    for name, definition in points.items():
        where = f"points[{name!r}]"
        if name in joint_set:
            raise ValueError(
                f"points[{name!r}] must not have the same name as a joint")
        if not isinstance(definition, dict):
            raise ValueError(f"{where} must be a JSON object")
        if "segment" in definition:
            for key in sorted(set(definition) - POINT_FIELDS["segment"]):
                raise ValueError(f"{where} has unknown field: {key}")
            if "fraction" not in definition:
                raise ValueError(f"{where} is missing field: fraction")
            if not isinstance(definition["segment"], (list, tuple)) \
                    or len(definition["segment"]) != 2:
                raise ValueError(
                    f"{where} segment must be a pair of joint or point names")
            for ref in definition["segment"]:
                if ref not in known:
                    raise ValueError(
                        f"{where} segment refers to unknown joint or point: {ref!r}")
            _check_number(definition["fraction"], f"{where} fraction")
            if not 0.0 <= definition["fraction"] <= 1.0:
                raise ValueError(f"{where} fraction must be from 0 to 1")
        elif "plane" in definition:
            for key in sorted(set(definition) - POINT_FIELDS["plane"]):
                raise ValueError(f"{where} has unknown field: {key}")
            for key in ("origin", "plane", "distance_cm"):
                if key not in definition:
                    raise ValueError(f"{where} is missing field: {key}")
            if definition["origin"] not in known:
                raise ValueError(
                    f"{where} origin refers to unknown joint or point: "
                    f"{definition['origin']!r}")
            if not isinstance(definition["plane"], (list, tuple)) \
                    or len(definition["plane"]) != 3:
                raise ValueError(
                    f"{where} plane must be a triple of joint or point names")
            for ref in definition["plane"]:
                if ref not in known:
                    raise ValueError(
                        f"{where} plane refers to unknown joint or point: {ref!r}")
            _check_number(definition["distance_cm"], f"{where} distance_cm")
            if definition["distance_cm"] == 0:
                raise ValueError(f"{where} distance_cm must be nonzero")
        else:
            raise ValueError(
                f"{where} must have either a segment or a plane definition")
        known.add(name)
        names.append(name)
    return names


def _validate_coupled(coupled, free, parameter_names):
    """Validate the optional ``coupled`` field and return the driven order."""
    if coupled is None:
        return []
    if not isinstance(coupled, dict):
        raise ValueError("coupled must be a JSON object")
    free_set = set(free)
    parameter_set = set(parameter_names)
    driven = {}
    for name, definition in coupled.items():
        where = f"coupled[{name!r}]"
        if name not in free_set:
            raise ValueError(f"{where} must be listed in free")
        if name in parameter_set:
            raise ValueError(
                f"{where} must not have the same name as a body parameter")
        if not isinstance(definition, dict):
            raise ValueError(f"{where} must be a JSON object")
        for key in sorted(set(definition) - COUPLED_FIELDS):
            raise ValueError(f"{where} has unknown field: {key}")
        for key in ("limits", "drives"):
            if key not in definition:
                raise ValueError(f"{where} is missing field: {key}")
        limits = definition["limits"]
        if not isinstance(limits, (list, tuple)) or len(limits) != 2:
            raise ValueError(f"{where} limits must be a pair [lo, hi]")
        for component in limits:
            _check_number(component, f"{where} limits")
        if not limits[0] < limits[1]:
            raise ValueError(f"{where} limits must have lo < hi")
        drives = definition["drives"]
        if not isinstance(drives, dict) or not drives:
            raise ValueError(f"{where} drives must be a non-empty object")
        for parameter, share in drives.items():
            if parameter not in parameter_set:
                raise ValueError(
                    f"{where} drives unknown parameter: {parameter!r}")
            if parameter in free_set:
                raise ValueError(
                    f"{where} drives {parameter!r}, which is also in free")
            if parameter in driven:
                raise ValueError(
                    f"{where} drives {parameter!r}, already driven by "
                    f"{driven[parameter]!r}")
            _check_number(share, f"{where} drives[{parameter!r}]")
            if share == 0:
                raise ValueError(
                    f"{where} drives[{parameter!r}] share must be nonzero")
            driven[parameter] = name
    return list(driven)


def body_parameters(goal):
    """Return the body parameter order ``solve`` expands the free values into.

    The free names that are not coupled, in order, followed by the
    driven parameters in definition order. With no ``coupled`` field
    this is exactly ``goal["free"]``.
    """
    coupled = goal.get("coupled") or {}
    return ([name for name in goal["free"] if name not in coupled]
            + [parameter for definition in coupled.values()
               for parameter in definition["drives"]])


def _validate_term(term, index, joint_names, parameter_names, camera, coupled=None):
    where = f"terms[{index}]"
    if not isinstance(term, dict):
        raise ValueError(f"{where} must be a JSON object")
    kind = term.get("type")
    if kind not in TERM_FIELDS:
        raise ValueError(f"{where} has unknown type: {kind!r}")
    for key in sorted(set(term) - TERM_FIELDS[kind]):
        raise ValueError(f"{where} ({kind}) has unknown field: {key}")
    required = {
        "image_point": ("joint", "pixel", "sigma"),
        "world_point": ("joint", "position_cm", "sigma"),
        "direction": ("segment", "direction", "sigma_deg"),
        "separation": ("segment", "min_cm"),
        "in_front": ("nearer", "farther", "margin_cm"),
        "skin_clearance": ("region", "other", "max_depth_cm"),
        "skin_point": ("joint", "region", "segment", "fraction", "side", "offset_cm", "sigma"),
        "rest": ("parameter",),
    }[kind]
    for key in required:
        if key not in term:
            raise ValueError(f"{where} ({kind}) is missing field: {key}")

    if kind == "image_point":
        _check_joint(term["joint"], joint_names, where)
        if not isinstance(term["pixel"], (list, tuple)) or len(term["pixel"]) != 2:
            raise ValueError(f"{where} pixel must be a pair of numbers")
        for component in term["pixel"]:
            _check_number(component, f"{where} pixel")
        _check_number(term["sigma"], f"{where} sigma")
        if term["sigma"] <= 0:
            raise ValueError(f"{where} sigma must be positive")
        if "inferred" in term and not isinstance(term["inferred"], bool):
            raise ValueError(f"{where} inferred must be a boolean")
        if "weight" in term:
            _check_number(term["weight"], f"{where} weight")
            if term["weight"] <= 0:
                raise ValueError(f"{where} weight must be positive")
        if camera is None:
            raise ValueError(f"{where} image_point requires a camera")
    elif kind == "world_point":
        _check_joint(term["joint"], joint_names, where)
        _check_vec3(term["position_cm"], f"{where} position_cm")
        _check_number(term["sigma"], f"{where} sigma")
        if term["sigma"] <= 0:
            raise ValueError(f"{where} sigma must be positive")
    elif kind == "separation":
        _check_segment(term["segment"], joint_names, where)
        has_other = "other" in term
        has_fixed = "fixed" in term
        if has_other == has_fixed:
            raise ValueError(
                f"{where} separation needs exactly one of 'other' or 'fixed'")
        if has_other:
            _check_segment(term["other"], joint_names, where)
        else:
            if not isinstance(term["fixed"], (list, tuple)) or len(term["fixed"]) != 2:
                raise ValueError(f"{where} fixed must be a pair of positions")
            _check_vec3(term["fixed"][0], f"{where} fixed[0]")
            _check_vec3(term["fixed"][1], f"{where} fixed[1]")
        _check_number(term["min_cm"], f"{where} min_cm")
        if term["min_cm"] < 0:
            raise ValueError(f"{where} min_cm must be non-negative")
    elif kind == "direction":
        _check_segment(term["segment"], joint_names, f"{where} segment")
        _check_vec3(term["direction"], f"{where} direction")
        if not any(term["direction"]):
            raise ValueError(f"{where} direction must not be zero")
        _check_number(term["sigma_deg"], f"{where} sigma_deg")
        if term["sigma_deg"] <= 0:
            raise ValueError(f"{where} sigma_deg must be positive")
    elif kind == "skin_clearance":
        if not isinstance(term["other"], (list, tuple)) or not term["other"]:
            raise ValueError(f"{where} other must be a non-empty list of regions")
        for key in ("max_depth_cm", "weight"):
            if key in term:
                _check_number(term[key], f"{where} {key}")
                if term[key] < 0:
                    raise ValueError(f"{where} {key} must be non-negative")
    elif kind == "skin_point":
        _check_joint(term["joint"], joint_names, where)
        _check_segment(term["segment"], joint_names, f"{where} segment")
        if term["segment"][0] == term["segment"][1]:
            raise ValueError(f"{where} segment ends must differ")
        _check_number(term["fraction"], f"{where} fraction")
        if not 0.0 <= term["fraction"] <= 1.0:
            raise ValueError(f"{where} fraction must be from 0 to 1")
        _check_vec3(term["side"], f"{where} side")
        if not any(term["side"]):
            raise ValueError(f"{where} side must not be zero")
        _check_number(term["offset_cm"], f"{where} offset_cm")
        _check_number(term["sigma"], f"{where} sigma")
        if term["sigma"] <= 0:
            raise ValueError(f"{where} sigma must be positive")
    elif kind == "in_front":
        _check_joint(term["nearer"], joint_names, where)
        _check_joint(term["farther"], joint_names, where)
        _check_number(term["margin_cm"], f"{where} margin_cm")
        if term["margin_cm"] < 0:
            raise ValueError(f"{where} margin_cm must be non-negative")
    elif kind == "rest":
        if term["parameter"] not in parameter_names and term["parameter"] not in (coupled or {}):
            raise ValueError(
                f"{where} rest refers to unknown parameter: {term['parameter']!r}")
        if "value" in term:
            _check_number(term["value"], f"{where} value")
        if "weight" in term:
            _check_number(term["weight"], f"{where} weight")
            if term["weight"] <= 0:
                raise ValueError(f"{where} weight must be positive")
        if "sigma" in term:
            _check_number(term["sigma"], f"{where} sigma")
            if term["sigma"] <= 0:
                raise ValueError(f"{where} sigma must be positive")


def validate_goal(data, joint_names, parameter_names):
    """Validate a ``humanoid-pose.v1`` goal dict and return it.

    Raises ``ValueError`` with a specific message for unknown fields,
    joints or parameters, and for malformed values. Does not mutate
    ``data``.
    """
    if not isinstance(data, dict):
        raise ValueError("goal must be a JSON object")
    for key in sorted(set(data) - TOP_FIELDS):
        raise ValueError(f"unknown field: {key}")
    for key in ("schema", "name", "free", "terms"):
        if key not in data:
            raise ValueError(f"missing field: {key}")
    if data["schema"] != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}, got {data['schema']!r}")
    if not isinstance(data["name"], str) or not data["name"]:
        raise ValueError("name must be a non-empty string")

    camera = data.get("camera")
    if camera is not None:
        if not isinstance(camera, dict):
            raise ValueError("camera must be a JSON object")
        for key in sorted(set(camera) - CAMERA_FIELDS):
            raise ValueError(f"camera has unknown field: {key}")
        for key in ("focal_px", "cx", "cy", "distance_cm", "height_cm"):
            if key not in camera:
                raise ValueError(f"camera is missing field: {key}")
            _check_number(camera[key], f"camera {key}")
        if camera["focal_px"] <= 0:
            raise ValueError("camera focal_px must be positive")
        if camera["distance_cm"] <= 0:
            raise ValueError("camera distance_cm must be positive")

    point_names = _validate_points(data.get("points"), joint_names)
    joint_names = list(joint_names) + point_names
    if not isinstance(data["free"], (list, tuple)) or not data["free"]:
        raise ValueError("free must be a non-empty list of parameter names")
    seen = set()
    for name in data["free"]:
        if name not in parameter_names and name not in (data.get("coupled") or {}):
            raise ValueError(f"free refers to unknown parameter: {name!r}")
        if name in seen:
            raise ValueError(f"free has duplicate parameter: {name!r}")
        seen.add(name)

    _validate_coupled(data.get("coupled"), data["free"], parameter_names)

    if not isinstance(data["terms"], (list, tuple)) or not data["terms"]:
        raise ValueError("terms must be a non-empty list")
    for index, term in enumerate(data["terms"]):
        _validate_term(term, index, joint_names, parameter_names, camera,
                       data.get("coupled") or {})
    return data


def load_goal(path, joint_names, parameter_names):
    """Load and validate a pose goal JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return validate_goal(json.load(handle), joint_names, parameter_names)


def project(camera, position):
    """Project a world position (cm) to a pixel, like tmp/fold1/solve.py.

    The camera looks along -z from ``distance_cm``; ``height_cm`` is the
    y coordinate of the principal point in world space.
    """
    z = camera["distance_cm"] - position[..., 2]
    u = camera["cx"] + camera["focal_px"] * position[..., 0] / z
    v = camera["cy"] - camera["focal_px"] * (position[..., 1]
                                             - camera["height_cm"]) / z
    return torch.stack([u, v], -1)


def _segment_distance(a, b, c, e, samples=24):
    """Smooth minimum distance between two segments, differentiable.

    Samples both segments and averages the pairwise distances with weights
    that favour the closest pairs. A log-sum-exp minimum reads about 1 cm
    short here because it grows with the number of near-equal pairs.
    """
    t = torch.linspace(0, 1, samples, dtype=a.dtype, device=a.device)[:, None]
    x = a[..., None, :] + (b - a)[..., None, :] * t
    y = c[..., None, :] + (e - c)[..., None, :] * t
    distances = torch.cdist(x, y).flatten(-2)
    return (torch.softmax(-10.0 * distances, -1) * distances).sum(-1)


def _region_vertices(skin, names, kind):
    """Indices of the vertices that belong mostly to the named skin regions."""
    for name in names:
        if name not in skin.regions:
            raise ValueError(f"{kind} refers to unknown region: {name!r}")
    share = sum(torch.as_tensor(skin.regions[name]).float() for name in names)
    return torch.nonzero(share > 0.5)[:, 0]


def _skin_depths(terms, skin):
    """Return a function giving each term's overlap depth in cm at sampled region vertices.

    Depth is measured along the normal of the nearest vertex of the other skin.
    A region is open where it joins its neighbours, so a nearest vertex on that
    rim cannot tell inside from outside and counts as clear.
    """
    faces = torch.as_tensor(skin.faces)
    pairs = []
    for term in terms:
        own = _region_vertices(skin, [term["region"]], "skin_clearance")
        other = _region_vertices(skin, term["other"], "skin_clearance")
        inside = torch.zeros(int(faces.max()) + 1, dtype=torch.bool)
        inside[other] = True
        corners = inside[faces]
        rim = torch.zeros_like(inside)
        rim[faces[corners.any(1) & ~corners.all(1)].flatten()] = True
        pairs.append((own[::max(1, len(own) // SKIN_SAMPLES)], other, rim))

    def depths(vertices):
        with torch.no_grad():
            corners = vertices[faces]
            normals = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normals = torch.zeros_like(vertices).index_add_(0, faces.flatten(), normals.repeat_interleave(3, 0))
            normals = torch.nn.functional.normalize(normals, dim=1)
            nearest = [other[torch.cdist(vertices[own], vertices[other]).argmin(1)] for own, other, _ in pairs]
        return [torch.relu(((vertices[near] - vertices[own]) * normals[near]).sum(1)) * ~rim[near]
                for (own, _, rim), near in zip(pairs, nearest)]

    return depths


def _ray_hit(corners, origin, direction):
    """Distance along a unit ray to the farthest of the triangles it crosses, or None.

    The triangle is chosen without gradients; the distance to its plane keeps them.
    """
    with torch.no_grad():
        first = corners[:, 1] - corners[:, 0]
        second = corners[:, 2] - corners[:, 0]
        ray = direction.expand_as(second)
        p = torch.linalg.cross(ray, second)
        det = (first * p).sum(1)
        offset = origin - corners[:, 0]
        q = torch.linalg.cross(offset, first)
        u = (offset * p).sum(1) / det
        v = (ray * q).sum(1) / det
        distance = (second * q).sum(1) / det
        # The margin keeps a ray through a shared edge or vertex from slipping between triangles.
        hit = (det.abs() > 1e-9) & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5) & (distance > 0)
        if not hit.any():
            return None
        best = torch.where(hit, distance, -torch.inf).argmax()
    a, b, c = corners[best]
    normal = torch.linalg.cross(b - a, c - a)
    return torch.dot(normal, a - origin) / torch.dot(normal, direction)


def _skin_point_residuals(terms, joint_index, skin):
    """Return a function giving each skin_point term's distance in cm from its joint to its target."""
    faces = torch.as_tensor(skin.faces)
    surfaces = []
    for term in terms:
        members = _region_vertices(skin, [term["region"]], "skin_point")
        inside = torch.zeros(int(faces.max()) + 1, dtype=torch.bool)
        inside[members] = True
        surfaces.append(faces[inside[faces].all(1)])

    def residuals(positions, vertices):
        values = []
        for term, surface in zip(terms, surfaces):
            start, end = (positions[joint_index[name]] for name in term["segment"])
            along = torch.nn.functional.normalize(end - start, dim=0)
            side = torch.nn.functional.normalize(torch.tensor(term["side"], dtype=positions.dtype), dim=0)
            across = side - torch.dot(side, along) * along
            if not torch.linalg.norm(across) > 1e-3:
                raise ValueError(
                    f"skin_point side is parallel to the segment {term['segment']}, or the segment has no length")
            across = torch.nn.functional.normalize(across, dim=0)
            origin = start + term["fraction"] * (end - start)
            depth = _ray_hit(vertices[surface], origin, across)
            if depth is None:
                raise ValueError(
                    f"skin_point found no skin of {term['region']!r} to that side of segment {term['segment']}")
            target = origin + (depth + term["offset_cm"]) * across
            values.append(torch.linalg.norm(positions[joint_index[term["joint"]]] - target))
        return values

    return residuals


def _separation_loss(terms, joint_index):
    """Return a function giving the summed loss of all separation terms at once."""
    count, rows, fixed = len(joint_index), [], []
    for term in terms:
        row = [joint_index[name] for name in term["segment"]]
        if "other" in term:
            row += [joint_index[name] for name in term["other"]]
        else:
            row += [count + len(fixed), count + len(fixed) + 1]
            fixed += term["fixed"]
        rows.append(row)
    index = torch.tensor(rows).T
    least = torch.tensor([term["min_cm"] for term in terms], dtype=torch.float32)

    def loss(positions):
        points = positions
        if fixed:
            points = torch.cat([positions, torch.tensor(fixed, dtype=positions.dtype)])
        return (torch.relu(least - _segment_distance(*points[index])) ** 2).sum()

    return loss


def _expand_points(positions, joint_index, points):
    """Append derived points to ``positions`` in definition order.

    ``positions`` is a torch tensor of joint positions; the result is a
    cat of the joints and the derived points, in the same order used
    for the extended ``joint_index``. Each point is computed from the
    growing list, so a point may reference an earlier point.
    """
    if not points:
        return positions
    values = list(positions)
    for definition in points.values():
        if "segment" in definition:
            a, b = (values[joint_index[name]] for name in definition["segment"])
            values.append(a + definition["fraction"] * (b - a))
        else:
            origin = values[joint_index[definition["origin"]]]
            a, b, c = (values[joint_index[name]] for name in definition["plane"])
            normal = torch.linalg.cross(b - a, c - a)
            values.append(origin + definition["distance_cm"]
                          * normal / torch.linalg.norm(normal))
    return torch.stack(values)


def _term_contribution(term, positions, joint_index, free_values, free,
                       free_lo, free_hi, camera):
    """Return (loss contribution, residual in the term's own unit)."""
    if term["type"] == "image_point":
        pixel = project(camera, positions[joint_index[term["joint"]]])
        target = torch.tensor(term["pixel"], dtype=pixel.dtype)
        residual = torch.linalg.norm(pixel - target)
        return term.get("weight", 1.0) * (residual / term["sigma"]) ** 2, residual
    if term["type"] == "world_point":
        target = torch.tensor(term["position_cm"], dtype=positions.dtype)
        residual = torch.linalg.norm(positions[joint_index[term["joint"]]] - target)
        return (residual / term["sigma"]) ** 2, residual
    if term["type"] == "direction":
        a, b = (positions[joint_index[name]] for name in term["segment"])
        target = torch.tensor(term["direction"], dtype=positions.dtype)
        residual = torch.rad2deg(torch.atan2(
            torch.linalg.norm(torch.linalg.cross(b - a, target)), torch.dot(b - a, target)))
        return (residual / term["sigma_deg"]) ** 2, residual
    if term["type"] == "separation":
        a, b = (positions[joint_index[name]] for name in term["segment"])
        if "other" in term:
            c, e = (positions[joint_index[name]] for name in term["other"])
        else:
            c = torch.tensor(term["fixed"][0], dtype=positions.dtype)
            e = torch.tensor(term["fixed"][1], dtype=positions.dtype)
        distance = _segment_distance(a, b, c, e)
        residual = torch.relu(term["min_cm"] - distance)
        return residual ** 2, residual
    if term["type"] == "in_front":
        nearer = positions[joint_index[term["nearer"]]][2]
        farther = positions[joint_index[term["farther"]]][2]
        residual = torch.relu(term["margin_cm"] - (nearer - farther))
        return residual ** 2, residual
    if term["type"] == "rest":
        position = free.index(term["parameter"])
        if "value" in term:
            target = term["value"]
        else:
            target = torch.clamp(torch.zeros(()), free_lo[position], free_hi[position])
        scale = term.get("sigma", (free_hi[position] - free_lo[position]) / 4.0)
        residual = torch.abs(free_values[position] - target)
        weight = term.get("weight", 0.05)
        return weight * (residual / scale) ** 2, residual
    raise ValueError(f"unknown term type: {term['type']!r}")


def _term_within(term, residual, free, free_lo, free_hi):
    if term["type"] in ("image_point", "world_point", "skin_point"):
        return bool(residual <= term["sigma"])
    if term["type"] == "direction":
        return bool(residual <= term["sigma_deg"])
    if term["type"] in ("separation", "in_front"):
        return bool(residual <= 0.1)
    if term["type"] == "skin_clearance":
        return bool(residual <= term["max_depth_cm"] + 0.1)
    if term["type"] == "rest":
        index = free.index(term["parameter"])
        default = 0.25 * (float(free_hi[index]) - float(free_lo[index]))
        return bool(residual <= term.get("sigma", default))
    return False


def solve(fk, goal, limits, starts=4, steps=200, seed=0,
          joint_names=None, parameter_names=None, base=None, skin=None):
    """Solve a pose goal by multi-start bounded optimization.

    ``fk`` takes a torch tensor of the real body parameter values, in
    ``body_parameters(goal)`` order, and returns joint positions of
    shape (num_joints, 3). ``limits`` maps every free parameter name
    and every driven parameter name to a (lo, hi) pair; a driven
    parameter's limits narrow the coupled range, so the coupled value
    never drives it outside its limits. Every step is clamped,
    so parameters stay within their limits, ends included,
    throughout. ``base`` optionally supplies the first start by
    parameter name: a coupled name may be given directly, or its
    value is derived from the driven parameters present in ``base``,
    or, failing that, the middle of the (narrowed) range. ``skin``
    is the body's ``Skin``, needed only by the skin terms, and
    receives the same real body parameters as ``fk``.

    Returns a dict with the best ``parameters`` (real body parameters
    by name, in ``body_parameters`` order), the ``coupled`` values
    when the goal couples any, their ``loss``, the ``start_losses``
    of every start, the per-term ``terms`` residuals, the
    ``at_limit`` names (within 3% of a limit, coupled names included),
    and ``reached`` when every term is within tolerance.
    A rest term without a value prefers the rest pose (zero, or the nearest
    limit) and does not count.
    """
    if joint_names is None or parameter_names is None:
        raise ValueError("solve requires joint_names and parameter_names")
    validate_goal(goal, joint_names, parameter_names)
    free = list(goal["free"])
    coupled = goal.get("coupled") or {}
    points = goal.get("points") or {}
    body_names = body_parameters(goal)
    driven_names = {parameter for definition in coupled.values()
                    for parameter in definition["drives"]}
    for name in body_names:
        if name not in limits:
            if name in driven_names:
                continue
            raise ValueError(f"missing limit for parameter: {name!r}")
        lo_v, hi_v = limits[name]
        if not lo_v < hi_v:
            raise ValueError(f"limit for {name!r} must have lo < hi")
    joint_index = {name: i for i, name in enumerate(joint_names)}
    for i, name in enumerate(points):
        joint_index[name] = len(joint_names) + i
    camera = goal.get("camera")

    torch.manual_seed(seed)
    lo_list, hi_list = [], []
    for name in free:
        if name in coupled:
            lo_v, hi_v = coupled[name]["limits"]
            for parameter, share in coupled[name]["drives"].items():
                if parameter not in limits:
                    continue
                d_lo, d_hi = limits[parameter]
                if share > 0:
                    lo_v = max(lo_v, d_lo / share)
                    hi_v = min(hi_v, d_hi / share)
                else:
                    lo_v = max(lo_v, d_hi / share)
                    hi_v = min(hi_v, d_lo / share)
            if not lo_v < hi_v:
                raise ValueError(
                    f"coupled[{name!r}] limits leave no range once the "
                    f"driven parameters' limits are applied")
        else:
            lo_v, hi_v = limits[name]
        lo_list.append(float(lo_v))
        hi_list.append(float(hi_v))
    lo = torch.tensor(lo_list, dtype=torch.float32)
    hi = torch.tensor(hi_list, dtype=torch.float32)

    def expand(values):
        """Expand optimised free values into real body parameters."""
        by_name = {}
        for name, value in zip(free, values):
            if name in coupled:
                for parameter, share in coupled[name]["drives"].items():
                    by_name[parameter] = value * share
            else:
                by_name[name] = value
        return torch.stack([by_name[name] for name in body_names])

    def start_values(index):
        if index == 0 and base is not None:
            values = []
            for name in free:
                if name in base:
                    values.append(float(base[name]))
                elif name in coupled:
                    estimates = [float(base[parameter]) / share
                                 for parameter, share
                                 in coupled[name]["drives"].items()
                                 if parameter in base]
                    values.append(sum(estimates) / len(estimates)
                                  if estimates else 0.5 * (lo_list[free.index(name)]
                                                           + hi_list[free.index(name)]))
                else:
                    raise ValueError(f"base is missing free parameter: {name!r}")
            values = torch.tensor(values, dtype=torch.float32)
        elif index == 0:
            values = (lo + hi) / 2.0
        else:
            values = lo + (hi - lo) * (torch.rand(len(free)) * 0.7 + 0.15)
        return ((values - lo) / (hi - lo)).clamp(0.02, 0.98)

    def total_loss(x):
        body = expand(x)
        positions = _expand_points(fk(body), joint_index, points)
        vertices = skin.vertices(body) if skinned else None
        loss = torch.zeros((), dtype=x.dtype)
        if separation_loss is not None:
            loss = loss + separation_loss(positions)
        if skin_depths is not None:
            for term, depth in zip(clearances, skin_depths(vertices)):
                excess = torch.relu(depth - term["max_depth_cm"])
                # Mean squared depth weighted by depth: a small deep contact is not diluted by clear skin.
                loss = loss + term.get("weight", 4.0) * (excess ** 3).sum() / (excess.sum() + 1e-6)
        if point_residuals is not None:
            for term, residual in zip(skin_points, point_residuals(positions, vertices)):
                loss = loss + (residual / term["sigma"]) ** 2
        for term in others:
            contribution, _ = _term_contribution(
                term, positions, joint_index, x, free, lo, hi, camera)
            loss = loss + contribution
        return loss

    separations = [term for term in goal["terms"] if term["type"] == "separation"]
    clearances = [term for term in goal["terms"] if term["type"] == "skin_clearance"]
    skin_points = [term for term in goal["terms"] if term["type"] == "skin_point"]
    skinned = [term for term in goal["terms"] if term["type"] in SKIN_TERMS]
    others = [term for term in goal["terms"] if term["type"] not in ("separation", *SKIN_TERMS)]
    if skinned and skin is None:
        raise ValueError(f"{skinned[0]['type']} terms need the body's skin")
    skin_depths = _skin_depths(clearances, skin) if clearances else None
    point_residuals = _skin_point_residuals(skin_points, joint_index, skin) if skin_points else None
    separation_loss = _separation_loss(separations, joint_index) if separations else None

    def bounded(q):
        return torch.clamp(lo + (hi - lo) * q, lo, hi)

    best = None
    start_losses = []
    for start in range(starts):
        q = start_values(start).requires_grad_(True)
        optimizer = torch.optim.Adam([q], lr=0.02)
        loss = None
        for _ in range(steps):
            optimizer.zero_grad()
            loss = total_loss(bounded(q))
            loss.backward()
            optimizer.step()
            # Clamping reaches a limit exactly; a sigmoid's gradient fades out before it gets there.
            with torch.no_grad():
                q.clamp_(0.0, 1.0)
        with torch.no_grad():
            values = bounded(q)
            loss = total_loss(values)
        start_losses.append(float(loss))
        if best is None or float(loss) < best[0]:
            best = (float(loss), values.detach().clone())

    values = best[1]
    with torch.no_grad():
        body = expand(values)
        positions = _expand_points(fk(body), joint_index, points)
        vertices = skin.vertices(body) if skinned else None
        deepest = iter([float(depth.max()) for depth in skin_depths(vertices)] if skin_depths else [])
        distances = iter([float(value) for value in point_residuals(positions, vertices)] if point_residuals else [])
        term_reports = []
        for term in goal["terms"]:
            if term["type"] == "skin_clearance":
                residual = next(deepest)
            elif term["type"] == "skin_point":
                residual = next(distances)
            else:
                residual = float(_term_contribution(
                    term, positions, joint_index, values, free, lo, hi, camera)[1])
            report = {"type": term["type"], "residual": residual}
            if term["type"] in ("image_point", "world_point"):
                report["joint"] = term["joint"]
            elif term["type"] == "separation":
                report["segment"] = list(term["segment"])
                if "other" in term:
                    report["other"] = list(term["other"])
            elif term["type"] == "direction":
                report["segment"] = list(term["segment"])
            elif term["type"] == "skin_clearance":
                report["region"], report["other"] = term["region"], list(term["other"])
            elif term["type"] == "skin_point":
                report["joint"], report["region"] = term["joint"], term["region"]
            elif term["type"] == "in_front":
                report["nearer"] = term["nearer"]
                report["farther"] = term["farther"]
            elif term["type"] == "rest":
                report["parameter"] = term["parameter"]
            report["within"] = _term_within(term, residual, free, lo, hi)
            term_reports.append(report)

    at_limit = []
    for name, value in zip(free, values.tolist()):
        index = free.index(name)
        lo_v, hi_v = lo_list[index], hi_list[index]
        if min(value - lo_v, hi_v - value) < 0.03 * (hi_v - lo_v):
            at_limit.append(name)

    body_values = expand(values).detach().tolist()
    result = {
        "name": goal["name"],
        "parameters": {name: float(value) for name, value in zip(body_names, body_values)},
        "loss": best[0],
        "start_losses": start_losses,
        "terms": term_reports,
        "at_limit": at_limit,
        "reached": all(report["within"] for term, report in zip(goal["terms"], term_reports)
                       if term["type"] != "rest" or "value" in term),
    }
    if coupled:
        result["coupled"] = {name: float(value)
                             for name, value in zip(free, values.tolist())
                             if name in coupled}
    return result
