"""Reusable landmark fitting and pose utilities for editable human bodies.

Blender scene geometry uses metres with Z up. Camera projection accepts a
camera-fit point with X/Y in its image plane and Z as depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Camera:
    scale: float = 1.0
    center: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0
    pitch: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("camera scale must be finite and positive")
        if len(self.center) != 2 or not np.all(np.isfinite(self.center)):
            raise ValueError("camera center must contain two finite values")


@dataclass(frozen=True)
class LandmarkView:
    """One posed view: landmark values are measured segment lengths in metres.

    Each value is `(measurement, confidence)`; confidence zero marks an
    occluded or unusable measurement. `camera` and `pose_id` are independent
    per image and are retained in fit reports.
    """
    pose_id: str
    landmarks: Mapping[str, tuple[float, float]]
    camera: Camera | None = None

    def __post_init__(self):
        if not self.pose_id:
            raise ValueError("pose_id must not be empty")
        for name, pair in self.landmarks.items():
            if len(pair) != 2:
                raise ValueError(f"{name} must be (measurement, confidence)")
            value, confidence = map(float, pair)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} measurement must be finite and nonnegative")
            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"{name} confidence must be in [0, 1]")


@dataclass
class ProportionFit:
    lengths: dict[str, float]
    measurements: dict[str, dict[str, float | int]]
    views: list[dict]


def project_landmark(point, camera: Camera) -> np.ndarray:
    """Project a world point to orthographic image pixels using a yaw/pitch camera."""
    p = np.asarray(point, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("point must be a finite 3-vector")
    cy, sy = np.cos(camera.yaw), np.sin(camera.yaw)
    cp, sp = np.cos(camera.pitch), np.sin(camera.pitch)
    # Input points use camera-fit coordinates (X/Y image plane, Z depth).
    right = np.array([cy, 0.0, sy])
    up = np.array([0.0, cp, sp])
    return np.asarray(camera.center) + camera.scale * np.array([right @ p, up @ p])


@dataclass(frozen=True)
class ProjectedSegmentView:
    """Image-plane segment lengths in metres after per-view camera scaling.

    ``projected_fraction`` is optional calibrated 3D evidence (projected
    length / rest length); without it a measurement is only a lower bound.
    Held-out views are scored but never contribute to the shared fit.
    """
    pose_id: str
    landmarks: Mapping[str, tuple[float, float]]
    scale_px_per_m: float
    held_out: bool = False
    identity: str = "shared-template"
    projected_fraction: Mapping[str, float] | None = None
    scale_bounds_px_per_m: tuple[float, float] | None = None

    def __post_init__(self):
        if not self.pose_id or not self.identity:
            raise ValueError("pose_id and identity must not be empty")
        if not np.isfinite(self.scale_px_per_m) or self.scale_px_per_m <= 0:
            raise ValueError("scale_px_per_m must be finite and positive")
        for name, (pixels, confidence) in self.landmarks.items():
            if not np.isfinite(pixels) or pixels < 0:
                raise ValueError(f"{name} projected length must be finite and nonnegative")
            if not np.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"{name} confidence must be in [0, 1]")
        for name, fraction in (self.projected_fraction or {}).items():
            if not np.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError(f"{name} projected fraction must be in (0, 1]")
        if self.scale_bounds_px_per_m is not None:
            bounds = np.asarray(self.scale_bounds_px_per_m, dtype=float)
            if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] <= 0 or bounds[0] > bounds[1]:
                raise ValueError("camera scale bounds must be finite, positive, and ordered")


@dataclass
class ProjectedProportionFit:
    lengths: dict[str, float]
    measurements: dict[str, dict]
    held_out: list[dict]


def fit_projected_proportions(views, priors, relative_bounds=0.15, training_identity=None):
    """Fit bounded rest lengths without mistaking foreshortening for anatomy.

    Unknown-depth observations contribute only ``projected length <= rest
    length``. They cannot shorten a template prior. Calibrated pose fractions
    provide robust length samples, pooled by a confidence-weighted median.
    Held-out views and other identities are strictly excluded from training.
    """
    if not np.isfinite(relative_bounds) or not 0 <= relative_bounds < 1:
        raise ValueError("relative_bounds must be in [0, 1)")
    views = list(views)
    if not views:
        raise ValueError("at least one view is required")
    training_identity = training_identity or next((v.identity for v in views if not v.held_out), None)
    if training_identity is None:
        raise ValueError("at least one non-held-out identity view is required")
    lengths, summaries, held_out = {}, {}, []
    names = sorted(set(priors).union(*(v.landmarks.keys() for v in views)))
    for name in names:
        if name not in priors:
            continue
        prior = float(priors[name])
        if not np.isfinite(prior) or prior <= 0:
            raise ValueError(f"{name} prior must be finite and positive")
        low, high = prior * (1 - relative_bounds), prior * (1 + relative_bounds)
        samples, lower_bounds = [], []
        for view in views:
            if name not in view.landmarks:
                continue
            pixels, confidence = view.landmarks[name]
            fitted_scale = _view_scale(view, name, prior, optimize=not view.held_out)
            projected = float(pixels) / fitted_scale
            fraction = (view.projected_fraction or {}).get(name)
            if view.held_out:
                prediction = None if fraction is None else prior * fraction
                held_out.append({"pose_id": view.pose_id, "identity": view.identity,
                                 "training_identity": training_identity, "segment": name,
                                 "observed_projected_m": projected, "predicted_projected_m": prediction,
                                 "residual_m": None if prediction is None else prediction - projected,
                                 "used_for_fit": False, "depth_observable": fraction is not None})
                continue
            if view.identity != training_identity or confidence <= 0:
                continue
            if fraction is None:
                lower_bounds.append(projected)
            else:
                samples.append((projected / fraction, float(confidence)))
        if samples:
            values = np.asarray([value for value, _ in samples])
            weights = np.asarray([weight for _, weight in samples])
            order = np.argsort(values)
            cumulative = np.cumsum(weights[order])
            robust = float(values[order[np.searchsorted(cumulative, weights.sum() / 2)]])
            estimate = float(np.clip(robust, low, high))
            observable = True
        else:
            estimate, observable = prior, False
        lower = max(lower_bounds, default=0.0)
        if lower > high + 1e-9:
            raise ValueError(f"{name} projected lower bound {lower:.6f}m exceeds bounded template maximum {high:.6f}m")
        lengths[name] = max(estimate, lower)
        nuisance = []
        for view in views:
            if name not in view.landmarks or view.held_out or view.identity != training_identity:
                continue
            optimized_scale = _view_scale(view, name, lengths[name], optimize=True)
            projected = float(view.landmarks[name][0]) / optimized_scale
            fraction = min(1.0, projected / lengths[name])
            nuisance.append({"pose_id": view.pose_id, "camera_scale_px_per_m": view.scale_px_per_m,
                             "optimized_camera_scale_px_per_m": optimized_scale,
                             "scale_bound_active": (view.scale_bounds_px_per_m is not None and
                                                     optimized_scale in view.scale_bounds_px_per_m),
                             "projected_length_m": projected,
                             "orientation_to_image_plane_rad": float(np.arcsin(fraction)),
                             "absolute_depth_m": float(np.sqrt(max(0.0, lengths[name] ** 2 - projected ** 2))),
                             "depth_sign_ambiguous": True,
                             "method": "per-view weak-perspective nuisance fit; no anatomical length update"})
        summaries[name] = {"template_prior_m": prior, "bounds_m": [low, high],
                           "projected_lower_bound_m": lower, "depth_observable": observable,
                           "calibrated_pose_samples": len(samples), "estimate_m": lengths[name],
                           "identity_scope": training_identity, "view_nuisance_fits": nuisance}
    return ProjectedProportionFit(lengths, summaries, held_out)


def _view_scale(view, segment, rest_length, optimize):
    """Fit a bounded per-view scale only when metric 3D pose evidence exists."""
    bounds = view.scale_bounds_px_per_m
    fraction = (view.projected_fraction or {}).get(segment)
    if not optimize or bounds is None or fraction is None:
        return float(view.scale_px_per_m)
    target = float(view.landmarks[segment][0]) / (rest_length * fraction)
    return float(np.clip(target, bounds[0], bounds[1]))


def validate_pose_controls(controls, bone_names):
    """Validate named XYZ-radian controls against an available rig schema."""
    if not isinstance(controls, Mapping):
        raise ValueError("pose controls must be a mapping")
    for name, values in controls.items():
        if name not in bone_names:
            raise ValueError("unknown rig bone: " + name)
        if len(values) != 3 or not np.all(np.isfinite(values)):
            raise ValueError("pose control must contain three finite radians: " + name)
    return True


def fit_shared_proportions(views, regularization=0.05, priors=None) -> ProportionFit:
    """Confidence-weighted shared segment fit across independently posed views.

    Each visible measurement contributes its own confidence-weighted least
    squares observation. A weak Gaussian prior keeps low-evidence segments near
    generic human defaults; pose and camera descriptors remain per-view.
    """
    if not views:
        raise ValueError("at least one view is required")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")
    defaults = {"shoulder_elbow": .30, "elbow_wrist": .25, "hip_knee": .45, "knee_ankle": .43}
    if priors:
        defaults.update({k: float(v) for k, v in priors.items()})
    names = sorted(set(defaults).union(*(v.landmarks.keys() for v in views)))
    lengths, summaries = {}, {}
    for name in names:
        samples = [(float(v.landmarks[name][0]), float(v.landmarks[name][1]))
                   for v in views if name in v.landmarks and v.landmarks[name][1] > 0]
        prior = defaults.get(name, float(np.median([x for x, _ in samples])) if samples else .25)
        weights = np.asarray([c for _, c in samples], dtype=float)
        values = np.asarray([x for x, _ in samples], dtype=float)
        denom = float(weights.sum() + regularization)
        estimate = float((weights @ values + regularization * prior) / denom) if denom else prior
        lengths[name] = estimate
        summaries[name] = {"observations": len(samples), "effective_confidence": float(weights.sum()),
                           "weighted_mean": float(weights @ values / weights.sum()) if weights.sum() else prior,
                           "estimate": estimate, "prior": float(prior)}
    return ProportionFit(lengths, summaries,
                         [{"pose_id": v.pose_id, "camera": vars(v.camera) if v.camera else None,
                           "observed_landmarks": sorted(v.landmarks)} for v in views])


def rotate_point(point, axis, radians):
    """Apply an independent axis-angle rotation; the inverse is `-radians`."""
    p = np.asarray(point, dtype=float)
    a = np.asarray(axis, dtype=float)
    if p.shape != (3,) or a.shape != (3,) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(a)):
        raise ValueError("point and axis must be finite 3-vectors")
    norm = np.linalg.norm(a)
    if norm < 1e-12 or not np.isfinite(radians):
        raise ValueError("rotation axis must be nonzero and angle finite")
    a /= norm
    angle = float(radians)
    return p * np.cos(angle) + np.cross(a, p) * np.sin(angle) + a * (a @ p) * (1 - np.cos(angle))


def solve_two_bone(root, target, first_length, second_length, pole=None):
    """Analytic two-segment IK with a pole direction and strict reachable range.

    Returns `(elbow, endpoint)` without changing either segment length. Contact
    and penetration are intentionally outside this kinematic solve.
    """
    root = np.asarray(root, dtype=float)
    target = np.asarray(target, dtype=float)
    if root.shape != (3,) or target.shape != (3,) or not np.all(np.isfinite(root)) or not np.all(np.isfinite(target)):
        raise ValueError("root and target must be finite 3-vectors")
    l1, l2 = float(first_length), float(second_length)
    if not np.isfinite(l1 + l2) or l1 <= 0 or l2 <= 0:
        raise ValueError("segment lengths must be finite and positive")
    delta = target - root
    distance = float(np.linalg.norm(delta))
    if distance < 1e-10 or distance >= l1 + l2 or distance <= abs(l1 - l2):
        raise ValueError("target is outside the strict two-bone reach interval")
    direction = delta / distance
    pole_vector = np.asarray(pole if pole is not None else (0.0, 0.0, 1.0), dtype=float)
    if pole_vector.shape != (3,) or not np.all(np.isfinite(pole_vector)):
        raise ValueError("pole must be a finite 3-vector")
    bend = pole_vector - direction * float(pole_vector @ direction)
    bend_norm = float(np.linalg.norm(bend))
    if bend_norm < 1e-10:
        fallback = np.eye(3)[int(np.argmin(np.abs(direction)))]
        bend = fallback - direction * float(fallback @ direction)
        bend_norm = float(np.linalg.norm(bend))
    bend /= bend_norm
    along = (l1 * l1 - l2 * l2 + distance * distance) / (2.0 * distance)
    height = float(np.sqrt(max(0.0, l1 * l1 - along * along)))
    elbow = root + along * direction + height * bend
    return elbow, target.copy()


def solve_arm_observations(shoulder, observations, upper_length, forearm_length,
                           rest_elbow, rest_wrist, front="-Y",
                           near_camera_depth=-0.18, arm_depth_offset=0.0,
                           confidence_threshold=0.5):
    """Fit an arm chain from body-local landmarks and explicit depth priors.

    Coordinates are body-local metres (+Z up); the camera-facing direction is
    ``-Y``. Landmark components may be ``None`` when occluded. Such components
    use a per-call near-camera prior and retain supplied rest-pose geometry for
    bend direction. No character-specific landmarks or side assumptions are
    embedded in this solver.
    """
    if front not in ("-Y", "+Y"):
        raise ValueError('front must be "-Y" or "+Y"')
    if not np.isfinite(near_camera_depth) or not np.isfinite(arm_depth_offset):
        raise ValueError("depth priors must be finite")
    if not np.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    root = np.asarray(shoulder, dtype=float)
    rest_elbow = np.asarray(rest_elbow, dtype=float)
    rest_wrist = np.asarray(rest_wrist, dtype=float)
    for name, point in (("shoulder", root), ("rest_elbow", rest_elbow), ("rest_wrist", rest_wrist)):
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(name + " must be a finite 3-vector")
    if not isinstance(observations, Mapping):
        raise ValueError("observations must be a mapping")
    fitted, used_manual = {}, {}
    for name, rest in (("elbow", rest_elbow), ("wrist", rest_wrist)):
        record = observations.get(name, {})
        confidence = float(record.get("confidence", 0.0))
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(name + " confidence must be in [0, 1]")
        raw = record.get("point")
        if raw is not None and (not isinstance(raw, (list, tuple)) or len(raw) != 3):
            raise ValueError(name + " point must contain three coordinates")
        if confidence >= confidence_threshold and raw is None:
            raise ValueError(name + " point is required at or above confidence threshold")
        point = rest.copy()
        if raw is not None:
            for axis, value in enumerate(raw):
                if value is not None:
                    scalar = float(value)
                    if not np.isfinite(scalar):
                        raise ValueError(name + " point coordinates must be finite or null")
                    point[axis] = scalar
        if confidence < confidence_threshold or raw is None or raw[1] is None:
            point[1] = near_camera_depth + arm_depth_offset
        fitted[name] = point
        used_manual[name] = raw is not None
    target = fitted["wrist"]
    delta = target - root
    reach = float(np.linalg.norm(delta))
    upper_length, forearm_length = float(upper_length), float(forearm_length)
    if not np.isfinite(upper_length + forearm_length) or upper_length <= 0 or forearm_length <= 0:
        raise ValueError("segment lengths must be finite and positive")
    lower_reach = abs(upper_length - forearm_length) + 1e-7
    upper_reach = upper_length + forearm_length - 1e-7
    if reach < 1e-10:
        raise ValueError("wrist target coincides with shoulder")
    target = root + delta / reach * np.clip(reach, lower_reach, upper_reach)
    pole = fitted["elbow"] - root
    if np.linalg.norm(pole) < 1e-8:
        pole = np.asarray((0.0, 0.0, 1.0))
    elbow, wrist = solve_two_bone(root, target, upper_length, forearm_length, pole=pole)
    return {"shoulder": root.tolist(), "elbow": elbow.tolist(), "wrist": wrist.tolist(),
            "observations": {"elbow": fitted["elbow"].tolist(), "wrist": fitted["wrist"].tolist()},
            "used_manual_observation": used_manual,
            "depth_prior": {"front_axis": front, "near_camera_depth_m": float(near_camera_depth),
                            "arm_depth_offset_m": float(arm_depth_offset)}}


def _finite_vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError("%s must be a finite %d-vector" % (name, size))
    return vector


def torso_plane_point(uv, shoulders, hips):
    """Map torso-normalised image coordinates to the body-local front plane.

    ``u = (x - shoulder_mid_x) / shoulder_width`` increases toward +X and
    ``v = (shoulder_mid_z - z) / (shoulder_mid_z - hip_mid_z)`` increases
    downward, so detector landmarks normalised by their own shoulder and hip
    landmarks transfer to a rig without a metric camera. Returns ``[x, z]``.
    """
    u, v = _finite_vector(uv, 2, "uv")
    left, right = (_finite_vector(p, 3, "shoulder") for p in shoulders)
    hip_l, hip_r = (_finite_vector(p, 3, "hip") for p in hips)
    width = abs(left[0] - right[0])
    mid = (left + right) / 2
    height = mid[2] - (hip_l[2] + hip_r[2]) / 2
    if width < 1e-6:
        raise ValueError("shoulder width must be positive")
    if height < 1e-6:
        raise ValueError("shoulder-hip height must be positive (shoulders above hips)")
    return np.array([mid[0] + u * width, mid[2] - v * height])


def fit_arm_to_image_plane(shoulder, upper_length, forearm_length, elbow_xz, wrist_xz,
                           elbow_confidence=1.0, wrist_confidence=1.0, elbow_depth=None,
                           wrist_depth=None, depth_weight=0.05, front="-Y", iterations=300,
                           contacts=()):
    """Fit a rigid two-segment arm to front-view image-plane (x, z) joint targets.

    Minimises ``c_e |E_xz - e|^2 + c_w |W_xz - w|^2 + depth_weight * (depth
    prior residuals)^2`` with both segment lengths exact by construction.
    When the targets are farther apart than the forearm, the error is shared
    by confidence instead of clamping the wrist alone. Without a depth prior
    the joint starts on the ``front`` side of its parent (the unresolved
    single-view depth sign is chosen, not observed).

    ``contacts`` adds capsule rows for hand placement: each entry has a
    target segment ``head``/``tail``, ``standoff`` (limb radius plus palm
    half thickness), ``extension`` (distance past the wrist along the
    forearm, e.g. the palm centre) and ``weight``. Row value is
    ``sqrt(weight) * (distance(point, segment) - standoff)``.
    """
    if front not in ("-Y", "+Y"):
        raise ValueError('front must be "-Y" or "+Y"')
    root = _finite_vector(shoulder, 3, "shoulder")
    targets = {"elbow": _finite_vector(elbow_xz, 2, "elbow_xz"),
               "wrist": _finite_vector(wrist_xz, 2, "wrist_xz")}
    lengths = (float(upper_length), float(forearm_length))
    if not np.all(np.isfinite(lengths)) or min(lengths) <= 0:
        raise ValueError("segment lengths must be finite and positive")
    confidences = {"elbow": float(elbow_confidence), "wrist": float(wrist_confidence)}
    for name, value in confidences.items():
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(name + " confidence must be in [0, 1]")
    priors = {"elbow": elbow_depth, "wrist": wrist_depth}
    for name, value in priors.items():
        if value is not None and not np.isfinite(float(value)):
            raise ValueError(name + " depth prior must be finite")
    if not np.isfinite(depth_weight) or depth_weight < 0:
        raise ValueError("depth_weight must be finite and nonnegative")
    capsules = []
    for contact in contacts:
        head = _finite_vector(contact["head"], 3, "contact head")
        tail = _finite_vector(contact["tail"], 3, "contact tail")
        values = [float(contact.get(k, d)) for k, d in (("standoff", 0.0), ("extension", 0.0), ("weight", 1.0))]
        if not np.all(np.isfinite(values)) or min(values) < 0 or np.linalg.norm(tail - head) < 1e-9:
            raise ValueError("contact needs a nondegenerate segment and nonnegative standoff/extension/weight")
        capsules.append((head, tail, *values))
    side = -1.0 if front == "-Y" else 1.0

    def lift(parent, target, length, prior):
        planar = target - parent[[0, 2]]
        span = float(np.linalg.norm(planar))
        if span >= length:
            planar = planar * (length * (1 - 1e-6) / span)
            span = float(np.linalg.norm(planar))
        depth = np.sqrt(max(length * length - span * span, 0.0))
        options = (parent[1] + side * depth, parent[1] - side * depth)
        y = options[0] if prior is None else min(options, key=lambda d: abs(d - float(prior)))
        return np.array([parent[0] + planar[0], y, parent[2] + planar[1]])

    elbow0 = lift(root, targets["elbow"], lengths[0], priors["elbow"])
    wrist0 = lift(elbow0, targets["wrist"], lengths[1], priors["wrist"])
    params = np.concatenate([(elbow0 - root) / lengths[0], (wrist0 - elbow0) / lengths[1]])

    def joints(p):
        elbow = root + lengths[0] * p[:3] / np.linalg.norm(p[:3])
        return elbow, elbow + lengths[1] * p[3:] / np.linalg.norm(p[3:])

    def contact_terms(elbow, wrist):
        direction = (wrist - elbow) / lengths[1]
        return [(float(_segment_distance((wrist + extension * direction)[None], head, tail)[0]) - standoff, weight)
                for head, tail, standoff, extension, weight in capsules]

    def residuals(p):
        elbow, wrist = joints(p)
        rows = []
        for name, point in (("elbow", elbow), ("wrist", wrist)):
            rows.extend(np.sqrt(confidences[name]) * (point[[0, 2]] - targets[name]))
            if priors[name] is not None:
                rows.append(np.sqrt(depth_weight) * (point[1] - float(priors[name])))
        rows.extend(np.sqrt(weight) * value for value, weight in contact_terms(elbow, wrist))
        # Gauge rows keep the direction parameters near unit norm; geometry ignores them.
        rows.extend(1e-3 * (np.linalg.norm(p[i:i + 3]) - 1.0) for i in (0, 3))
        return np.asarray(rows)

    damping, current = 1e-3, residuals(params)
    converged = False
    for iteration in range(int(iterations)):
        jac = np.empty((len(current), 6))
        for k in range(6):
            step = np.zeros(6)
            step[k] = 1e-7
            jac[:, k] = (residuals(params + step) - residuals(params - step)) / 2e-7
        gradient = jac.T @ current
        normal = jac.T @ jac
        while True:
            delta = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            candidate = residuals(params + delta)
            if candidate @ candidate < current @ current:
                params, current = params + delta, candidate
                damping = max(damping / 3, 1e-12)
                break
            damping *= 4
            if damping > 1e12:
                break
        if np.linalg.norm(delta) < 1e-13 or damping > 1e12:
            converged = True
            break
    elbow, wrist = joints(params)
    return {"shoulder": root.tolist(), "elbow": elbow.tolist(), "wrist": wrist.tolist(),
            "targets_xz": {k: v.tolist() for k, v in targets.items()},
            "image_residuals_m": {"elbow": float(np.linalg.norm(elbow[[0, 2]] - targets["elbow"])),
                                  "wrist": float(np.linalg.norm(wrist[[0, 2]] - targets["wrist"]))},
            "depth_priors_m": {k: None if v is None else float(v) for k, v in priors.items()},
            "contact_residuals_m": [value for value, _ in contact_terms(elbow, wrist)],
            "confidence": confidences, "depth_weight": float(depth_weight),
            "converged": converged, "iterations": iteration + 1}


def twist_swing_alignment(normal, target, twist_axis, twist_limits=(-np.pi, np.pi), swing_limit=np.pi):
    """Turn ``normal`` toward ``target``: bounded twist about ``twist_axis``, then swing.

    The swing axis is always perpendicular to the twist axis (wrist flexion /
    deviation rather than extra axial roll). Returns the twist angle, swing
    axis and angle, the aligned normal and the remaining angular residual.
    Apply as ``rotate(rotate(n, axis, twist), swing_axis, swing)``.
    """
    n = _finite_vector(normal, 3, "normal")
    t = _finite_vector(target, 3, "target")
    k = _finite_vector(twist_axis, 3, "twist_axis")
    for name, value in (("normal", n), ("target", t), ("twist_axis", k)):
        if np.linalg.norm(value) < 1e-12:
            raise ValueError(name + " must be nonzero")
    n, t, k = n / np.linalg.norm(n), t / np.linalg.norm(t), k / np.linalg.norm(k)
    low, high = map(float, twist_limits)
    if not (np.isfinite(low) and np.isfinite(high) and low <= high) or not np.isfinite(swing_limit):
        raise ValueError("twist and swing limits must be finite and ordered")

    def best_angle(vector, goal, axis):
        a = vector - axis * (axis @ vector)
        b = goal - axis * (axis @ goal)
        if np.linalg.norm(a) < 1e-12 or np.linalg.norm(b) < 1e-12:
            return 0.0
        return float(np.arctan2(axis @ np.cross(a, b), a @ b))

    twist = float(np.clip(best_angle(n, t, k), low, high))
    twisted = rotate_point(n, k, twist) if twist else n
    axis = np.cross(twisted, t)
    axis -= k * (k @ axis)
    if np.linalg.norm(axis) < 1e-12:
        axis = twisted + t
        axis -= k * (k @ axis)
    if np.linalg.norm(axis) < 1e-12:
        axis = np.cross(k, twisted)
    axis /= np.linalg.norm(axis)
    swing = float(np.clip(best_angle(twisted, t, axis), -abs(swing_limit), abs(swing_limit)))
    aligned = rotate_point(twisted, axis, swing) if swing else twisted
    residual = float(np.arccos(np.clip(aligned @ t, -1.0, 1.0)))
    return {"twist": twist, "swing_axis": axis.tolist(), "swing": swing,
            "aligned_normal": aligned.tolist(), "residual_rad": residual}


def _segment_distance(points, head, tail):
    axis = tail - head
    t = np.clip((points - head) @ axis / max(float(axis @ axis), 1e-18), 0.0, 1.0)
    return np.linalg.norm(points - (head + t[..., None] * axis), axis=-1)


def swing_point_to_segment_surface(pivot, point, segment_head, segment_tail, standoff, swing_limit):
    """Rotate ``point`` about ``pivot`` until it sits ``standoff`` from a segment.

    Used to lay a palm centre (point) onto a limb modelled as a capsule
    (segment axis plus standoff = limb radius + palm half thickness) by
    bending the wrist (pivot). Picks the smallest rotation within
    ``swing_limit`` that minimises the surface error; reports the residual.
    """
    pivot = _finite_vector(pivot, 3, "pivot")
    point = _finite_vector(point, 3, "point")
    head = _finite_vector(segment_head, 3, "segment_head")
    tail = _finite_vector(segment_tail, 3, "segment_tail")
    if not np.isfinite(standoff) or standoff < 0:
        raise ValueError("standoff must be finite and nonnegative")
    if not np.isfinite(swing_limit) or swing_limit < 0:
        raise ValueError("swing_limit must be finite and nonnegative")
    lever = point - pivot
    radius = float(np.linalg.norm(lever))
    if radius < 1e-9 or np.linalg.norm(tail - head) < 1e-9:
        raise ValueError("point must differ from pivot and segment must be nondegenerate")
    d0 = lever / radius
    helper = np.eye(3)[int(np.argmin(np.abs(d0)))]
    e1 = np.cross(d0, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d0, e1)
    tie_break = 1e-4  # metres per radian: prefer the smaller swing among equal fits

    def search(theta_range, phi_range):
        theta, phi = np.meshgrid(theta_range, phi_range, indexing="ij")
        dirs = (np.cos(theta)[..., None] * d0 + np.sin(theta)[..., None] *
                (np.cos(phi)[..., None] * e1 + np.sin(phi)[..., None] * e2))
        error = np.abs(_segment_distance(pivot + radius * dirs, head, tail) - standoff)
        score = error + tie_break * theta
        index = np.unravel_index(int(np.argmin(score)), score.shape)
        return float(theta[index]), float(phi[index])

    limit = float(swing_limit)
    theta, phi = search(np.linspace(0.0, limit, 81), np.linspace(0.0, 2 * np.pi, 145)[:-1])
    for scale in (0.05, 0.005):
        span = max(limit, 1e-9) * scale
        theta, phi = search(np.clip(np.linspace(theta - span, theta + span, 41), 0.0, limit),
                            np.linspace(phi - 10 * span, phi + 10 * span, 41))
    direction = np.cos(theta) * d0 + np.sin(theta) * (np.cos(phi) * e1 + np.sin(phi) * e2)
    axis = np.cross(d0, direction)
    axis = e1 if np.linalg.norm(axis) < 1e-12 else axis / np.linalg.norm(axis)
    angle = float(np.arctan2(np.linalg.norm(np.cross(d0, direction)), d0 @ direction))
    moved = pivot + (rotate_point(lever, axis, angle) if angle > 0 else lever)
    distance = float(_segment_distance(moved[None], head, tail)[0])
    return {"point": moved.tolist(), "axis": axis.tolist(), "angle": angle,
            "surface_distance_m": distance, "surface_error_m": abs(distance - float(standoff))}


def deform_proportions(vertices, segments):
    """Apply smooth weighted axial rest-shape changes to a vertex array.

    Each segment supplies ``head``, ``tail``, ``target_length`` and one
    nonnegative weight per vertex. Overlapping fields are normalized, keeping
    a shared joint a single point in the deformed surface.
    """
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("vertices must be a finite Nx3 array")
    total = np.zeros_like(points)
    weight_sum = np.zeros(len(points), dtype=float)
    for index, segment in enumerate(segments):
        head = np.asarray(segment["head"], dtype=float)
        tail = np.asarray(segment["tail"], dtype=float)
        weights = np.asarray(segment["weights"], dtype=float)
        target_length = float(segment["target_length"])
        target_head = np.asarray(segment.get("target_head", head), dtype=float)
        target_tail = np.asarray(segment.get("target_tail", head + (tail - head) * target_length /
                                       max(float(np.linalg.norm(tail - head)), 1e-12)), dtype=float)
        axis = tail - head
        old_length = float(np.linalg.norm(axis))
        if head.shape != (3,) or tail.shape != (3,) or not np.all(np.isfinite(axis)) or old_length <= 1e-10:
            raise ValueError("segment %d requires distinct finite endpoints" % index)
        if not np.isfinite(target_length) or target_length <= 0 or weights.shape != (len(points),):
            raise ValueError("segment %d requires positive target length and one weight per vertex" % index)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("segment weights must be finite and nonnegative")
        if target_head.shape != (3,) or target_tail.shape != (3,) or not np.all(np.isfinite(target_head)) or not np.all(np.isfinite(target_tail)):
            raise ValueError("segment target endpoints must be finite 3-vectors")
        unit = axis / old_length
        axial_fraction = ((points - head) @ unit) / old_length
        mapped = target_head + (points - head) + np.outer(axial_fraction, (target_tail - target_head) - axis)
        displacement = mapped - points
        total += displacement * weights[:, None]
        weight_sum += weights
    result = points.copy()
    active = weight_sum > 1e-12
    result[active] += total[active] / weight_sum[active, None]
    return result


def fit_landmark_pose(shoulder, elbow, wrist, shoulder_confidence, elbow_confidence,
                      wrist_confidence, upper_length, forearm_length, prior_wrist=None,
                      prior_elbow=None, prior_shoulder=None, pole=None, camera=None, confidence_threshold=0.5):
    """Fit a length-preserving two-bone pose from landmarks in shared 3D space.

    Low-confidence elbow/wrist detections use explicit prior points and are
    identified in ``used_prior``. Coordinates must have a calibrated or stated
    metric interpretation; this function does not infer camera depth.

    """
    points = {"shoulder": np.asarray(shoulder, dtype=float), "elbow": np.asarray(elbow, dtype=float),
              "wrist": np.asarray(wrist, dtype=float)}
    original_points = {name: point.copy() for name, point in points.items()}
    confidences = {"shoulder": shoulder_confidence, "elbow": elbow_confidence, "wrist": wrist_confidence}
    for name, point in points.items():
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(name + " must be a finite 3-vector")
    for name, value in confidences.items():
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(name + " confidence must be in [0, 1]")
    used_prior = {"shoulder": False, "elbow": False, "wrist": False}
    for name, prior in (("shoulder", prior_shoulder), ("elbow", prior_elbow), ("wrist", prior_wrist)):
        if confidences[name] < confidence_threshold:
            if prior is None:
                raise ValueError("low-confidence %s requires an explicit prior" % name)
            point = np.asarray(prior, dtype=float)
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                raise ValueError(name + " prior must be a finite 3-vector")
            points[name] = point
            used_prior[name] = True
    root = points["shoulder"]
    target = points["wrist"]
    distance = float(np.linalg.norm(target - root))
    lower, upper = abs(upper_length - forearm_length), upper_length + forearm_length
    if lower <= 1e-10 or upper <= lower:
        raise ValueError("segment lengths must have a nondegenerate reach interval")
    if distance >= upper or distance <= lower:
        if distance <= 1e-12:
            raise ValueError("wrist target coincides with shoulder")
        target = root + (target - root) / distance * np.clip(distance, lower + 1e-8, upper - 1e-8)
    bend = points["elbow"] - root
    if np.linalg.norm(bend) < 1e-10:
        bend = np.asarray(pole if pole is not None else (0.0, 1.0, 0.0), dtype=float)
    elbow_fit, wrist_fit = solve_two_bone(root, target, upper_length, forearm_length, pole=bend)
    result = {"shoulder": root.tolist(), "elbow": elbow_fit.tolist(), "wrist": wrist_fit.tolist(),
              "confidence": {k: float(v) for k, v in confidences.items()}, "used_prior": used_prior,
              "observed_residuals_m": {"shoulder": float(np.linalg.norm(root - original_points["shoulder"])),
                                       "elbow": float(np.linalg.norm(elbow_fit - points["elbow"])),
                                       "wrist": float(np.linalg.norm(wrist_fit - points["wrist"]))}}
    if camera is not None:
        result["projection_px"] = {name: project_landmark(point, camera).tolist()
                                    for name, point in (("shoulder", root), ("elbow", elbow_fit), ("wrist", wrist_fit))}
    return result
