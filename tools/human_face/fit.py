"""Joint multi-view neutral-identity fitting with per-view pose/expression nuisance terms."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    """2D image measurements corresponding to model vertices in a known-yaw orthographic view."""

    vertex_ids: np.ndarray
    pixels: np.ndarray
    yaw: float = 0.0
    confidence: np.ndarray | None = None
    visible: np.ndarray | None = None
    scale: float | None = None
    translation: tuple[float, float] | None = None
    expression_basis: np.ndarray | None = None
    expression_prior: float = 1.0
    name: str = "view"
    view_weight: float = 1.0

    def arrays(self):
        ids = np.asarray(self.vertex_ids, dtype=np.int64)
        pixels = np.asarray(self.pixels, dtype=np.float64)
        if ids.ndim != 1 or pixels.shape != (len(ids), 2):
            raise ValueError("observation shapes must be (landmarks,) and (landmarks, 2)")
        confidence = np.ones(len(ids)) if self.confidence is None else np.asarray(self.confidence, dtype=float)
        visible = np.ones(len(ids), dtype=bool) if self.visible is None else np.asarray(self.visible, dtype=bool)
        if confidence.shape != ids.shape or visible.shape != ids.shape:
            raise ValueError("confidence and visibility must match landmark count")
        if np.any(~np.isfinite(pixels)) or np.any(~np.isfinite(confidence)) or np.any(confidence < 0):
            raise ValueError("pixels and confidence must be finite; confidence must be nonnegative")
        keep = visible & (confidence > 0)
        if not keep.any():
            raise ValueError("each view must contain visible landmarks with positive confidence")
        return ids[keep], pixels[keep], confidence[keep]


@dataclass(frozen=True)
class ViewScore:
    rmse: float
    landmark_count: int
    weighted_rmse: float


@dataclass
class FitResult:
    identity: np.ndarray
    view_expressions: list[np.ndarray]
    neutral_vertices: np.ndarray
    scales: list[float]
    translations: list[np.ndarray]
    weighted_landmark_rmse: float
    identity_regularization: float
    _base: np.ndarray
    _identity_basis: np.ndarray

    def score_view(self, observation: Observation) -> ViewScore:
        ids, target, confidence = observation.arrays()
        if ids.max(initial=-1) >= len(self.neutral_vertices) or ids.min(initial=0) < 0:
            raise ValueError("landmark vertex id is outside the model")
        neutral_geometry = self.neutral_vertices[ids]
        geometry = neutral_geometry.copy()
        basis = np.zeros((0, len(self._base), 3)) if observation.expression_basis is None else np.asarray(observation.expression_basis)
        if basis.ndim != 3 or basis.shape[1:] != self._base.shape:
            raise ValueError("expression basis shape must match the fitted model")
        scale = self.scales[-1] if observation.scale is None else observation.scale
        translation = self.translations[-1] if observation.translation is None else observation.translation
        expression = np.zeros(len(basis))
        for _ in range(4):
            scale, translation = _camera_fit(geometry, target, confidence, observation.yaw) if observation.scale is None or observation.translation is None else (scale, translation)
            if len(basis):
                projected_basis = np.stack([_project_basis(channel[ids], observation.yaw) for channel in basis], axis=-1)
                design = projected_basis.reshape(-1, len(basis)) * scale
                residual = (target - project_points(neutral_geometry, observation.yaw, scale, translation)).reshape(-1)
                weights = np.repeat(np.sqrt(confidence), 2)
                lhs = (design * weights[:, None]).T @ (design * weights[:, None]) + np.eye(len(basis)) * 0.5
                expression = np.linalg.solve(lhs, (design * weights[:, None]).T @ (residual * weights))
                geometry = self.neutral_vertices[ids] + np.tensordot(expression, basis[:, ids], axes=1)
        projected = project_points(geometry, observation.yaw, scale, translation)
        residual = np.linalg.norm(projected - target, axis=1)
        return ViewScore(float(np.sqrt(np.mean(residual ** 2))), len(ids),
                         float(np.sqrt(np.average(residual ** 2, weights=confidence))))


def project_points(points, yaw=0.0, scale=1.0, translation=(0.0, 0.0)):
    """Project world points in metres to image coordinates; +Y is rearward, +Z is up."""
    p = np.asarray(points, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    image_x = c * p[..., 0] + s * p[..., 1]
    image_y = -p[..., 2]
    return np.stack((image_x, image_y), axis=-1) * scale + np.asarray(translation)


def _project_basis(points, yaw):
    return project_points(points, yaw, scale=1.0, translation=(0.0, 0.0))


def _camera_fit(points, target, confidence, yaw):
    projected = _project_basis(points, yaw)
    source_mean = np.average(projected, axis=0, weights=confidence)
    target_mean = np.average(target, axis=0, weights=confidence)
    centered = projected - source_mean
    target_centered = target - target_mean
    scale = float(np.sum(confidence[:, None] * centered * target_centered) /
                  max(np.sum(confidence[:, None] * centered * centered), 1e-12))
    return max(scale, 1e-8), target_mean - scale * source_mean


def fit_identity(base_vertices, identity_basis, observations, identity_prior=1.0, iterations=10, huber_px=8.0,
                 max_identity_coefficient=3.0):
    """Fit one shared neutral identity and independent per-view expression coefficients.

    Camera yaw is per observation. Unknown orthographic scale/translation are initialized and re-estimated
    per view. Weighted robust least squares excludes invisible points, uses detector confidence, and keeps
    identity and expression coefficients near the model's standard-normal origin.
    """
    base = np.asarray(base_vertices, dtype=np.float64)
    basis = np.asarray(identity_basis, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 3 or basis.ndim != 3 or basis.shape[1:] != base.shape:
        raise ValueError("identity basis shape must be (components, vertices, 3) matching base shape")
    if not observations:
        raise ValueError("at least one observation is required")
    if identity_prior < 0 or iterations < 1 or huber_px <= 0 or max_identity_coefficient <= 0:
        raise ValueError("identity_prior, iterations, huber_px, and coefficient bound must be positive (prior may be zero)")
    if any(not np.isfinite(obs.view_weight) or obs.view_weight <= 0 for obs in observations):
        raise ValueError("view_weight must be finite and positive")
    d = len(basis)
    prepared = []
    exp_dims = []
    scales, translations = [], []
    for obs in observations:
        ids, pixels, confidence = obs.arrays()
        if ids.min() < 0 or ids.max() >= len(base):
            raise ValueError("landmark vertex id is outside the model")
        eb = np.zeros((0, len(base), 3)) if obs.expression_basis is None else np.asarray(obs.expression_basis, float)
        if eb.ndim != 3 or eb.shape[1:] != base.shape:
            raise ValueError("expression basis shape must be (channels, vertices, 3) matching base shape")
        prepared.append((obs, ids, pixels, confidence, eb))
        exp_dims.append(len(eb))
        model = base[ids] + np.tensordot(np.zeros(d), basis[:, ids], axes=1)
        scale, trans = _camera_fit(model, pixels, confidence, obs.yaw)
        scales.append(scale if obs.scale is None else float(obs.scale))
        translations.append(trans if obs.translation is None else np.asarray(obs.translation, float))
    offsets = np.cumsum([d] + exp_dims)
    nvars = d + sum(exp_dims)
    coeff = np.zeros(nvars)
    robust = [np.ones(len(item[1])) for item in prepared]
    for _ in range(iterations):
        blocks, targets, weights = [], [], []
        for vi, (obs, ids, pixels, confidence, eb) in enumerate(prepared):
            if obs.scale is None or obs.translation is None:
                shape = base[ids] + np.tensordot(coeff[:d], basis[:, ids], axes=1)
                if exp_dims[vi]:
                    es = coeff[offsets[vi]:offsets[vi + 1]]
                    shape += np.tensordot(es, eb[:, ids], axes=1)
                camera_scale, camera_trans = _camera_fit(shape, pixels, confidence, obs.yaw)
                if obs.scale is None:
                    scales[vi] = camera_scale
                if obs.translation is None:
                    translations[vi] = camera_trans
            scale, trans = scales[vi], translations[vi]
            target = (pixels - trans) / scale - _project_basis(base[ids], obs.yaw)
            mat = np.zeros((len(ids) * 2, nvars))
            for k in range(d):
                mat[:, k] = _project_basis(basis[k, ids], obs.yaw).reshape(-1)
            if exp_dims[vi]:
                for k in range(exp_dims[vi]):
                    mat[:, offsets[vi] + k] = _project_basis(eb[k, ids], obs.yaw).reshape(-1)
            blocks.append(mat)
            targets.append(target.reshape(-1))
            point_w = np.sqrt(confidence * robust[vi] * obs.view_weight) * scale
            weights.append(np.repeat(point_w, 2))
        matrix, target = np.vstack(blocks), np.concatenate(targets)
        weight = np.concatenate(weights)
        reg = np.zeros((nvars, nvars))
        reg[:d, :d] = np.eye(d) * identity_prior
        for vi, (_, _, _, _, _) in enumerate(prepared):
            start, end = offsets[vi], offsets[vi + 1]
            if end > start:
                reg[start:end, start:end] = np.eye(end - start) * prepared[vi][0].expression_prior
        if nvars:
            from scipy.optimize import lsq_linear

            weighted_matrix = matrix * weight[:, None]
            weighted_target = target * weight
            regularizer = np.diag(np.sqrt(np.diag(reg)))
            augmented_matrix = np.vstack((weighted_matrix, regularizer))
            augmented_target = np.concatenate((weighted_target, np.zeros(nvars)))
            lower = np.full(nvars, -np.inf)
            upper = np.full(nvars, np.inf)
            lower[:d] = -max_identity_coefficient
            upper[:d] = max_identity_coefficient
            solved = lsq_linear(augmented_matrix, augmented_target, bounds=(lower, upper),
                                tol=1e-10, max_iter=300, lsmr_tol="auto")
            if not solved.success and solved.status != 0:
                raise RuntimeError(f"bounded identity fit failed: {solved.message}")
            coeff = solved.x
        for vi, (obs, ids, pixels, confidence, eb) in enumerate(prepared):
            shape = base[ids] + np.tensordot(coeff[:d], basis[:, ids], axes=1)
            if exp_dims[vi]:
                shape += np.tensordot(coeff[offsets[vi]:offsets[vi + 1]], eb[:, ids], axes=1)
            residual = np.linalg.norm(project_points(shape, obs.yaw, scales[vi], translations[vi]) - pixels, axis=1)
            robust[vi] = np.minimum(1.0, huber_px / np.maximum(residual, 1e-12))
    identity = coeff[:d]
    neutral = base + np.tensordot(identity, basis, axes=1)
    squared, total = 0.0, 0.0
    expressions = []
    for vi, (obs, ids, pixels, confidence, eb) in enumerate(prepared):
        start, end = offsets[vi], offsets[vi + 1]
        expr = coeff[start:end].copy()
        expressions.append(expr)
        shape = neutral[ids]
        if len(eb):
            shape += np.tensordot(expr, eb[:, ids], axes=1)
        residual = np.linalg.norm(project_points(shape, obs.yaw, scales[vi], translations[vi]) - pixels, axis=1)
        squared += np.sum(confidence * residual ** 2)
        total += np.sum(confidence)
    return FitResult(identity, expressions, neutral, scales, translations,
                     float(np.sqrt(squared / total)), float(identity_prior * np.dot(identity, identity)), base, basis)
