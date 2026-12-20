"""Three-dimensional, proper-rotation similarity registration for anatomical anchors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimilarityTransform:
    rotation: np.ndarray
    scale: float
    translation: np.ndarray
    reflected: bool = False

    def apply(self, point):
        value = np.asarray(point, dtype=float)
        return self.scale * (self.rotation @ value) + self.translation


def fit_similarity(source: dict[str, tuple[float, float, float]],
                   target: dict[str, tuple[float, float, float]]) -> SimilarityTransform:
    """Fit a uniform-scale rigid transform; reflections are deliberately disallowed."""
    if set(source) != set(target) or len(source) < 3:
        raise ValueError("source and target must have the same landmark names (at least three)")
    names = sorted(source)
    x = np.asarray([source[name] for name in names], dtype=float)
    y = np.asarray([target[name] for name in names], dtype=float)
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("anchor coordinates must be finite three-vectors")
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_mean, y - y_mean
    source_rank = np.linalg.matrix_rank(xc, tol=1e-10)
    target_rank = np.linalg.matrix_rank(yc, tol=1e-10)
    if source_rank < 2 or target_rank < 2:
        raise ValueError(f"anchors must contain three non-collinear points; source={x.tolist()} target={y.tolist()}")
    u, _, vt = np.linalg.svd(xc.T @ yc)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    row_rotation = u @ correction @ vt
    rotation = row_rotation.T
    scale = float(np.sum((xc @ row_rotation) * yc) / np.sum(xc * xc))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("anchor registration produced an invalid scale")
    translation = y_mean - scale * (rotation @ x_mean)
    return SimilarityTransform(rotation, scale, translation, reflected=False)
