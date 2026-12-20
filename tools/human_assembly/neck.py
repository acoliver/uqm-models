from __future__ import annotations

import math

HEAD_GROUPS = {"head", "scalp", "helper-hair", "helper-l-eye", "helper-r-eye", "joint-head"}


def _perimeter_parameters(points):
    if len(points) < 3:
        raise ValueError("cyclic contours must contain at least three vertices")
    lengths = [math.dist(point, points[(index + 1) % len(points)])
               for index, point in enumerate(points)]
    perimeter = sum(lengths)
    if not math.isfinite(perimeter) or perimeter <= 1e-12:
        raise ValueError("cyclic contour perimeter must be finite and positive")
    result = [0.0]
    for length in lengths[:-1]:
        result.append(result[-1] + length / perimeter)
    return result


def _sample_contour(points, parameters, value):
    for index, start in enumerate(parameters):
        end = parameters[index + 1] if index + 1 < len(parameters) else 1.0
        if start <= value <= end:
            fraction = (value - start) / max(end - start, 1e-15)
            a, b = points[index], points[(index + 1) % len(points)]
            return tuple(x + (y - x) * fraction for x, y in zip(a, b))
    return tuple(points[0])


def align_cyclic_contours(reference, candidate):
    """Align candidate winding and phase to a reference using arc-length samples."""
    ref = [tuple(map(float, point)) for point in reference]
    source = [tuple(map(float, point)) for point in candidate]
    ref_params = _perimeter_parameters(ref)
    _perimeter_parameters(source)
    alternatives = []
    for reverse in (False, True):
        oriented = source if not reverse else list(reversed(source))
        for shift in range(len(oriented)):
            points = oriented[shift:] + oriented[:shift]
            params = _perimeter_parameters(points)
            samples = max(32, len(ref), len(points))
            cost = sum(sum((a - b) ** 2 for a, b in zip(
                _sample_contour(ref, ref_params, sample / samples),
                _sample_contour(points, params, sample / samples))) for sample in range(samples))
            alternatives.append((cost, reverse, shift, points))
    return min(alternatives, key=lambda item: item[:3])[3]



def sample_cyclic_contour(points, parameters, value):
    """Sample a closed polyline at a normalized perimeter position."""
    position = float(value)
    if not math.isfinite(position) or not 0.0 <= position <= 1.0:
        raise ValueError("cyclic contour position must be finite and in [0, 1]")
    if len(points) != len(parameters) or len(points) < 3:
        raise ValueError("cyclic contour points and parameters must have matching valid lengths")
    normalized = position % 1.0
    return _sample_contour(points, parameters, normalized)

def contour_arc_parameters(points):
    """Return normalized perimeter positions for a cyclic point sequence."""
    return _perimeter_parameters([tuple(map(float, point)) for point in points])


def zipper_triangles(first_indices, second_indices, first_parameters=None, second_parameters=None):
    """Triangulate cyclic contours by advancing their normalized perimeter positions."""
    first, second = list(first_indices), list(second_indices)
    for contour in (first, second):
        if len(contour) < 3:
            raise ValueError("zipper contours must contain at least three vertices")
        if len(set(contour)) != len(contour):
            raise ValueError("zipper contour indices must be unique")

    def validated_parameters(parameters, count):
        values = [index / count for index in range(count)] if parameters is None else list(parameters)
        if len(values) != count or any(not math.isfinite(float(value)) for value in values):
            raise ValueError("zipper arc parameters must be finite and match their contour")
        values = [float(value) for value in values]
        if values[0] != 0.0 or any(not 0.0 <= value < 1.0 for value in values):
            raise ValueError("zipper arc parameters must start at zero and remain in [0, 1)")
        if any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("zipper arc parameters must increase strictly")
        return values

    first_parameters = validated_parameters(first_parameters, len(first))
    second_parameters = validated_parameters(second_parameters, len(second))
    triangles = []
    i = j = 0
    while i < len(first) or j < len(second):
        next_a = first_parameters[i + 1] if i + 1 < len(first) else 1.0
        next_b = second_parameters[j + 1] if j + 1 < len(second) else 1.0
        current_a, current_b = first[i % len(first)], second[j % len(second)]
        if abs(next_a - next_b) <= 1e-12:
            following_a, following_b = first[(i + 1) % len(first)], second[(j + 1) % len(second)]
            triangles.extend(((current_a, following_a, following_b),
                              (current_a, following_b, current_b)))
            i += 1
            j += 1
        elif next_a < next_b:
            triangles.append((current_a, first[(i + 1) % len(first)], current_b))
            i += 1
        else:
            triangles.append((current_a, second[(j + 1) % len(second)], current_b))
            j += 1
    return triangles




def correspondence_gaps(source_coords, bridge_coords, source_indices, bridge_indices):
    """Return paired distances for explicitly corresponding seam vertices."""
    if len(source_indices) != len(bridge_indices):
        raise ValueError("source and bridge correspondences must have the same number of vertices")
    gaps = []
    for source_index, bridge_index in zip(source_indices, bridge_indices):
        if not 0 <= source_index < len(source_coords):
            raise IndexError(f"source correspondence index {source_index} is outside evaluated geometry")
        if not 0 <= bridge_index < len(bridge_coords):
            raise IndexError(f"bridge correspondence index {bridge_index} is outside evaluated geometry")
        source = source_coords[source_index]
        bridge = bridge_coords[bridge_index]
        gaps.append(math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(source, bridge))))
    return gaps
def smooth_transition(value: float) -> float:
    """Cubic smoothstep with a flat tangent at both ends."""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("transition fraction must be finite and between zero and one")
    return value * value * (3.0 - 2.0 * value)


def blend_vertex_weights(body: dict[str, float], face: dict[str, float], value: float) -> dict[str, float]:
    """Blend normalized body/head influences without discarding either rig side."""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("transition fraction must be finite and between zero and one")
    for weights in (body, face):
        if any(not math.isfinite(float(weight)) or float(weight) < 0.0 for weight in weights.values()):
            raise ValueError("weights must be finite non-negative values")
        if weights and sum(float(weight) for weight in weights.values()) <= 0.0:
            raise ValueError("non-empty weight maps must have positive total weight")
    body_total = sum(float(weight) for weight in body.values())
    face_total = sum(float(weight) for weight in face.values())
    body_scale = 1.0 / body_total if body_total else 0.0
    face_scale = 1.0 / face_total if face_total else 0.0
    blend = smooth_transition(value)
    result = {}
    for name, weight in body.items():
        result[name] = result.get(name, 0.0) + (1.0 - blend) * float(weight) * body_scale
    for name, weight in face.items():
        result[name] = result.get(name, 0.0) + blend * float(weight) * face_scale
    return {name: weight for name, weight in result.items() if weight > 1e-12}


def is_head_remnant_face(group_weights: dict[str, float], vertices, neck_center,
                         trim_z: float, radius: float = 0.18) -> bool:
    """Identify above-trim head geometry without classifying raised hands as skull.

    Mesh group names provide semantic evidence; the neck-centred radial bound
    prevents a globally horizontal trim from deleting unrelated raised limbs.
    """
    if not vertices:
        return False
    values = {name: float(weight) for name, weight in group_weights.items()}
    if any(not math.isfinite(weight) or weight < 0.0 for weight in values.values()):
        raise ValueError("vertex-group weights must be finite and non-negative")
    center = tuple(float(value) for value in neck_center)
    if len(center) != 3 or any(not math.isfinite(value) for value in center):
        raise ValueError("neck center must contain three finite coordinates")
    if not math.isfinite(float(trim_z)) or not math.isfinite(float(radius)) or radius <= 0.0:
        raise ValueError("trim height must be finite and radius must be positive")
    face_center = tuple(sum(float(point[axis]) for point in vertices) / len(vertices)
                        for axis in range(3))
    if face_center[2] <= trim_z:
        return False
    if math.hypot(face_center[0] - center[0], face_center[1] - center[1]) > radius:
        return False
    return values.get("head", 0.0) >= 0.15 or any(
        values.get(name, 0.0) >= 0.2 for name in HEAD_GROUPS - {"head"}
    )






































































def filter_visible_faces(faces, vertex_group_weights, mask_group="body", minimum_weight=0.5):
    """Keep faces explicitly selected by the MPFB skin mask, excluding helpers."""
    if not math.isfinite(float(minimum_weight)) or not 0.0 <= minimum_weight <= 1.0:
        raise ValueError("minimum mask weight must be finite and in [0, 1]")
    helper_names = {"JointCubes", "HelperGeometry"}

    def visible(index):
        weights = vertex_group_weights[index]
        if float(weights.get(mask_group, 0.0)) < minimum_weight:
            return False
        return not any(float(weight) >= minimum_weight and
                       (name in helper_names or name.startswith(("helper-", "joint-")))
                       for name, weight in weights.items())

    return [tuple(face) for face in faces if len(face) >= 3 and all(visible(i) for i in face)]


def clip_shape_keys_at_plane(shape_keys, polygons, axis, value):
    """Clip every shape-key coordinate set with one Basis-derived topology plane.

    Crossing edge interpolation parameters come from Basis and are reused by all
    keys, preserving vertex correspondence without adding a cap over the cut.
    """
    if not shape_keys or "Basis" not in shape_keys:
        raise ValueError("shape keys must include Basis")
    if axis not in (0, 1, 2) or not math.isfinite(float(value)):
        raise ValueError("clip plane must have a finite value and a 3D axis")
    basis = [tuple(map(float, point)) for point in shape_keys["Basis"]]
    if any(len(point) != 3 or not all(math.isfinite(v) for v in point) for point in basis):
        raise ValueError("shape-key coordinates must be finite three-vectors")
    if any(len(points) != len(basis) for points in shape_keys.values()):
        raise ValueError("all shape keys must have the same vertex count")
    if any(any(index < 0 or index >= len(basis) for index in polygon) for polygon in polygons):
        raise IndexError("polygon vertex index is outside shape-key coordinates")

    result = {name: [] for name in shape_keys}
    retained = {}
    crossing = {}

    def append_original(index):
        if index not in retained:
            retained[index] = len(result["Basis"])
            for name, points in shape_keys.items():
                result[name].append(tuple(map(float, points[index])))
        return retained[index]

    def append_crossing(first, second):
        edge = tuple(sorted((first, second)))
        if edge not in crossing:
            a, b = basis[edge[0]], basis[edge[1]]
            fraction = (float(value) - a[axis]) / (b[axis] - a[axis])
            crossing[edge] = len(result["Basis"])
            for name, points in shape_keys.items():
                p, q = points[edge[0]], points[edge[1]]
                key_fraction = fraction
                if abs(float(q[axis]) - float(p[axis])) > 1e-15:
                    key_fraction = (float(value) - float(p[axis])) / (float(q[axis]) - float(p[axis]))
                result[name].append(tuple(float(x) + key_fraction * (float(y) - float(x))
                                          for x, y in zip(p, q)))
        return crossing[edge]

    clipped_faces = []
    for polygon in polygons:
        output = []
        indices = list(polygon)
        for position, current in enumerate(indices):
            previous = indices[position - 1]
            current_inside = basis[current][axis] >= value
            previous_inside = basis[previous][axis] >= value
            if current_inside != previous_inside:
                output.append(append_crossing(previous, current))
            if current_inside:
                output.append(append_original(current))
        deduplicated = []
        for index in output:
            if not deduplicated or index != deduplicated[-1]:
                deduplicated.append(index)
        if len(deduplicated) > 2 and deduplicated[0] == deduplicated[-1]:
            deduplicated.pop()
        if len(set(deduplicated)) >= 3:
            clipped_faces.append(tuple(deduplicated))
    return result, clipped_faces


def edge_length_bounds(vertices, edges):
    """Return minimum and maximum finite edge lengths for a bridge mesh."""
    lengths = []
    for first, second in edges:
        if min(first, second) < 0 or max(first, second) >= len(vertices):
            raise IndexError("edge vertex index is outside geometry")
        length = math.dist(vertices[first], vertices[second])
        if not math.isfinite(length):
            raise ValueError("edge coordinates must be finite")
        lengths.append(length)
    if not lengths:
        raise ValueError("edge set must not be empty")
    return min(lengths), max(lengths)


def require_edge_length_bound(vertices, edges, maximum):
    """Reject bridge edges longer than the registered anatomical bound."""
    minimum_length, maximum_length = edge_length_bounds(vertices, edges)
    if not math.isfinite(float(maximum)) or maximum <= 0.0 or maximum_length > maximum:
        raise ValueError(f"bridge edge length {maximum_length:.6f} exceeds bound {maximum}")
    return minimum_length, maximum_length


def require_reasonable_scale(scale, minimum=0.65, maximum=1.45):
    """Reject anchor fits that would turn the head/body join into a stretch."""
    scale = float(scale)
    if not math.isfinite(scale) or not 0.0 < minimum <= maximum or not minimum <= scale <= maximum:
        raise ValueError(f"head registration scale {scale!r} is outside plausible bounds")
    return scale


def require_anchor_residuals(residuals, maximum):
    """Reject registrations whose named anatomical anchors exceed a distance bound."""
    maximum = float(maximum)
    values = {str(name): float(distance) for name, distance in residuals.items()}
    if not values or not math.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("landmark residual bound must be finite and positive")
    if any(not math.isfinite(distance) or distance < 0.0 or distance > maximum
           for distance in values.values()):
        raise ValueError(f"landmark residual exceeds {maximum} m: {values}")
    return values