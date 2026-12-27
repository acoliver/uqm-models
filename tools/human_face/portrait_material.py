"""Identity-relative procedural RGB shading for an existing human head surface."""

import numpy as np


def _unit(vector):
    length = np.linalg.norm(vector)
    if length <= 1e-9:
        raise ValueError("head landmarks do not define a stable local frame")
    return vector / length


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _joint_index(names, candidates):
    for candidate in candidates:
        if candidate in names:
            return names.index(candidate)
    return None


def _components(faces, selected):
    """Return connected face components for a candidate tagged surface patch."""
    selected = np.asarray(selected, dtype=bool)
    parents = np.arange(len(faces), dtype=np.int64)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for face_id in np.flatnonzero(selected):
        for vertex in faces[face_id]:
            previous = owners.setdefault(int(vertex), int(face_id))
            a, b = root(int(face_id)), root(previous)
            if a != b:
                parents[b] = a
    labels = np.full(len(faces), -1, dtype=np.int64)
    roots = {}
    for face_id in np.flatnonzero(selected):
        label = root(int(face_id))
        roots.setdefault(label, len(roots))
        labels[face_id] = roots[label]
    return labels


def prepare(vertices, faces, joints, names, config):
    """Prepare identity-relative landmarks and connected eye-surface candidates."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    joints = np.asarray(joints, dtype=np.float64)
    names = list(names)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be a finite N x 3 array in millimeters")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("faces must be a nonempty triangular array")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("face index is outside the surface")
    if joints.shape != (len(names), 3) or not np.isfinite(joints).all():
        raise ValueError("joint coordinates must match the named finite joint array")
    left = _joint_index(names, ("l_eye", "leftEye", "eye.L"))
    right = _joint_index(names, ("r_eye", "rightEye", "eye.R"))
    head = _joint_index(names, ("head", "Head", "c_head"))
    if left is None or right is None or head is None:
        raise ValueError("head, l_eye, and r_eye joints are required")
    eye_left, eye_right = joints[left], joints[right]
    eye_mid = (eye_left + eye_right) * 0.5
    x_axis = _unit(eye_left - eye_right)
    head_null = _joint_index(names, ("c_head_null", "head_null"))
    if head_null is not None:
        y_axis = _unit(joints[head_null] - joints[head])
    else:
        neck = _joint_index(names, ("c_neck", "neck"))
        y_axis = _unit(joints[head] - joints[neck]) if neck is not None else np.array([0.0, 1.0, 0.0])
    y_axis = _unit(y_axis - np.dot(y_axis, x_axis) * x_axis)
    z_axis = _unit(np.cross(x_axis, y_axis))
    spacing = float(np.linalg.norm(eye_right - eye_left))
    if spacing <= 1.0:
        raise ValueError("eye joints are too close to define facial scale")
    required_config = {"skin_rgb", "hair_rgb", "age_years", "stubble"}
    if not required_config.issubset(config):
        raise ValueError(f"config is missing required keys: {sorted(required_config - set(config))}")

    local_vertices = np.column_stack(((vertices - eye_mid) @ x_axis,
                                      (vertices - eye_mid) @ y_axis,
                                      (vertices - eye_mid) @ z_axis))
    eye_candidates = np.zeros(len(faces), dtype=bool)
    centers = np.stack((eye_left, eye_right))
    for center in centers:
        delta = vertices[faces].mean(axis=1) - center
        eye_candidates |= (np.linalg.norm(delta, axis=1) < spacing * 0.42)
    candidate_components = _components(faces, eye_candidates)
    eye_components = np.full(len(faces), -1, dtype=np.int64)
    candidate_ids = np.unique(candidate_components[candidate_components >= 0])
    face_centers = vertices[faces].mean(axis=1)
    component_centers = {
        component_id: face_centers[candidate_components == component_id].mean(axis=0)
        for component_id in candidate_ids
    }
    for eye_id, eye_center in enumerate(centers):
        nearby = [
            component_id for component_id, component_center in component_centers.items()
            if np.linalg.norm(component_center - eye_center) < spacing * 0.42
        ]
        if nearby:
            selected = min(
                nearby,
                key=lambda component_id: (
                    np.linalg.norm(component_centers[component_id] - eye_center),
                    -np.dot(component_centers[component_id] - eye_mid, z_axis),
                ),
            )
            eye_components[candidate_components == selected] = eye_id
    eye_surface_vertices = np.unique(faces[eye_components >= 0]) if np.any(eye_components >= 0) else np.empty(0, dtype=np.int64)
    return {
        "faces": faces,
        "face_count": len(faces),
        "eye_joint_indices": (left, right),
        "eye_components": eye_components,
        "eye_candidate_faces": eye_candidates,
        "eye_surface_vertices": eye_surface_vertices,
        "eye_mid": eye_mid,
        "head": joints[head],
        "axes": np.stack((x_axis, y_axis, z_axis)),
        "spacing": spacing,
        "config": dict(config),
    }


def shade(points, normals, face_ids, ao, state):
    """Return lit RGB float colors for samples on original triangles, without changing geometry."""
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    face_ids = np.asarray(face_ids, dtype=np.int64)
    ao = np.asarray(ao, dtype=np.float64)
    count = len(points)
    if (points.shape != (count, 3) or normals.shape != points.shape or
            face_ids.shape != (count,) or ao.shape != (count,)):
        raise ValueError("points, normals, face_ids, and ao must have matching sample counts")
    if count and (face_ids.min() < 0 or face_ids.max() >= state["face_count"]):
        raise ValueError("face id is outside the prepared topology")
    if not all(np.isfinite(value).all() for value in (points, normals, ao)):
        raise ValueError("shading inputs must be finite")
    cfg = state["config"]
    skin = np.asarray(cfg["skin_rgb"], dtype=np.float64)
    hair = np.asarray(cfg["hair_rgb"], dtype=np.float64)
    if skin.shape != (3,) or hair.shape != (3,):
        raise ValueError("skin_rgb and hair_rgb must each contain three channels")
    local = (points - state["eye_mid"]) @ state["axes"].T
    x, y, z = local.T
    scale = state["spacing"]
    ax, ay = np.abs(x) / scale, y / scale
    gaussian = lambda u, v, sx, sy: np.exp(-((u / sx) ** 2 + (v / sy) ** 2) * 0.5)

    # Body-surface illumination, shared with chest-rest/show.py's two broad lights.
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    nx, ny, nz = n.T
    sat = lambda value: np.maximum(value, 0.0)
    diffuse = 0.39 + 0.64 * sat(-0.54*nx + 0.64*ny + 0.54*nz) + 0.22 * sat(0.74*nx + 0.34*ny + 0.45*nz)
    color = np.broadcast_to(skin, (count, 3)).copy()
    color *= diffuse[:, None]
    color += (22 * sat(-0.33*nx + 0.44*ny + 0.84*nz) ** 19)[:, None]
    color += sat(-0.87*nx + 0.49*ny - 0.2*nz)[:, None] ** 3 * np.array([176., 76., 35.])
    color += sat(0.92*nx + 0.34*ny - 0.24*nz)[:, None] ** 4 * np.array([40., 56., 77.])

    # Eye color is restricted to the connected MHR surface patch around each eye joint.
    eye_surface = state["eye_components"][face_ids] >= 0
    front_surface = z > 0.035 * scale
    eye_offset = np.abs(ax - 0.5)
    eye_r = np.sqrt((eye_offset / .218) ** 2 + ((ay+.004-.055*(ax-.5)) / .068) ** 2)
    lid_envelope = np.abs(ay) < (0.11 - 0.045 * np.clip(eye_offset / 0.235, 0.0, 1.0))
    eye_mask = eye_surface & front_surface & (eye_offset < 0.24) & lid_envelope
    eye_rgb = np.asarray(cfg.get("eye_rgb", (110., 119., 124.)), dtype=float)
    pupil_rgb = np.asarray(cfg.get("pupil_rgb", (48., 41., 37.)), dtype=float)
    sclera_rgb = np.asarray(cfg.get("sclera_rgb", (174., 165., 151.)), dtype=float)
    sclera = eye_mask & (eye_r < 1.0)
    iris_radius = np.hypot(eye_offset, ay)
    iris = sclera & (iris_radius < .095)
    pupil = iris & (iris_radius < .043)
    iris_light = (0.57 - 0.18 * np.tanh(ay * 17)) * (1 - .65 * _smooth((iris_radius-.071)/.024))
    color[sclera] = color[sclera] * .27 + sclera_rgb * .56
    color[iris] = iris_light[iris, None] * eye_rgb
    color[pupil] = pupil_rgb * .57
    catch = iris & (np.hypot((ax-.5)*np.sign(x)+.033, ay-.032)<.016)
    color[catch] = [235, 222, 204]
    lid = eye_surface & front_surface & (eye_r >= 1.) & (eye_r < 1.16)
    color[lid] *= .72
    brow_line = .215 + .062 * np.exp(-((ax-.65)/.22)**2) - .14 * _smooth((ax-.68)/.27)
    brow = gaussian(ax-.50, ay-brow_line, .31, .045)
    stroke = np.sin(179*ax - 74*ay + 3*np.sin(37*ax))
    amount = brow * (.77+.12*stroke) * _smooth((z/scale+.02)/.30)
    color = color*(1-amount[:, None]) + hair * amount[:, None]
    mouth = gaussian(ax, ay+1.075, .31, .091)*_smooth((z/scale-.30)/.17)
    color *= 1 + mouth[:, None] * np.array([.05, -.11, -.02])
    age = float(cfg["age_years"])
    stubble_strength = float(cfg["stubble"]) * np.clip((age-18.0)/24.0, 0.0, 1.0)
    jaw = _smooth(((-y/scale - 0.52) / 0.27)) * np.exp(-((ax - 0.30) / 0.24) ** 2)
    stubble = np.clip(stubble_strength, 0.0, 1.0) * jaw * (0.5 + 0.5*np.sin(31*x + 17*y + 9*z))
    color *= (1.0 - stubble[:, None]*0.11)
    scalp = _smooth((ay - 0.88) / 0.22) * _smooth((1.0 - ax) / 0.40) * _smooth((z/scale + 0.1) / 0.5)
    scalp_strength = np.clip(cfg.get("scalp_strength", 0.), 0., 1.)
    strand = np.clip((np.sin(54.0 * x / scale + 2.7 * np.sin(7.0 * y / scale)) + 0.35) / 1.35, 0.0, 1.0)
    hair_tone = hair * (0.80 + 0.20 * strand[:, None]) + np.array([12., 9., 7.]) * strand[:, None]
    color = color * (1.0 - scalp[:, None]*scalp_strength) + hair_tone * (scalp[:, None]*scalp_strength)

    # Fade facial treatment into the existing skin tone at the lower jaw/neck boundary.
    neck_fade = 1.0 - _smooth((-y/scale - 1.74) / 0.53)
    color = skin * diffuse[:, None] + (color - skin * diffuse[:, None]) * neck_fade[:, None]
    return np.clip(color * np.clip(ao, 0.0, 1.0)[:, None], 0.0, 255.0).astype(np.float32)
