
"""Small pose-space RBF correctives, independent of Blender and character rigs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AngleDrivenCorrective:
    """Compact-support single-angle displacement field for a measured joint channel.

    The field is zero at and outside ``start_degrees``/``end_degrees`` and
    reaches full strength at ``peak_degrees``. Blender adapters can use the
    same interval for a native shape-key driver, avoiding extrapolated offsets.
    """

    start_degrees: float
    peak_degrees: float
    end_degrees: float
    displacement: np.ndarray

    def __post_init__(self):
        values = np.asarray((self.start_degrees, self.peak_degrees, self.end_degrees), dtype=float)
        displacement = np.asarray(self.displacement, dtype=float)
        if not np.all(np.isfinite(values)) or not values[0] < values[1] < values[2]:
            raise ValueError("angle range must be finite and strictly increasing")
        if displacement.ndim != 2 or displacement.shape[1] != 3 or not np.all(np.isfinite(displacement)):
            raise ValueError("displacement must be a finite (vertex_count, 3) array")
        object.__setattr__(self, "displacement", displacement.copy())

    def weight(self, angle_degrees: float) -> float:
        angle = float(angle_degrees)
        if not np.isfinite(angle):
            raise ValueError("joint angle must be finite")
        if angle <= self.start_degrees or angle >= self.end_degrees:
            return 0.0
        if angle <= self.peak_degrees:
            t = (angle - self.start_degrees) / (self.peak_degrees - self.start_degrees)
        else:
            t = (self.end_degrees - angle) / (self.end_degrees - self.peak_degrees)
        return float(t * t * (3.0 - 2.0 * t))

    def apply(self, vertices: np.ndarray, angle_degrees: float) -> np.ndarray:
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape != self.displacement.shape:
            raise ValueError("vertices and displacement must have identical shapes")
        return vertices + self.weight(angle_degrees) * self.displacement


@dataclass(frozen=True)
class PoseCorrective:
    """A Gaussian pose-space displacement field centered on a target joint pose.

    ``target`` and ``radii`` use explicitly chosen angular features, in degrees.
    The displacement is in the mesh coordinate space supplied to ``apply``.
    The field is exactly full strength at the target and smoothly releases away.
    """

    target: np.ndarray
    displacement: np.ndarray
    radii: np.ndarray

    def __post_init__(self):
        target = np.asarray(self.target, dtype=float)
        displacement = np.asarray(self.displacement, dtype=float)
        radii = np.asarray(self.radii, dtype=float)
        if target.ndim != 1 or radii.shape != target.shape:
            raise ValueError("target and radii must be same-length feature vectors")
        if displacement.ndim != 2 or displacement.shape[1] != 3:
            raise ValueError("displacement must have shape (vertex_count, 3)")
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(displacement)):
            raise ValueError("pose and displacement values must be finite")
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            raise ValueError("all feature radii must be finite and positive")
        object.__setattr__(self, "target", target.copy())
        object.__setattr__(self, "displacement", displacement.copy())
        object.__setattr__(self, "radii", radii.copy())

    def weight(self, pose: np.ndarray) -> float:
        pose = np.asarray(pose, dtype=float)
        if pose.shape != self.target.shape or not np.all(np.isfinite(pose)):
            raise ValueError("pose must be a finite feature vector matching target")
        distance = (pose - self.target) / self.radii
        return float(np.exp(-0.5 * np.dot(distance, distance)))

    def apply(self, vertices: np.ndarray, pose: np.ndarray) -> np.ndarray:
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape != self.displacement.shape:
            raise ValueError("vertices and displacement must have identical shapes")
        return vertices + self.weight(pose) * self.displacement



def capture_inverse_corrective(base_vertices, posed_sculpt, blended_transforms, *, condition_limit=1e8, tolerance=1e-8):
    """Recover rest-space sculpt deltas through per-vertex affine skin transforms.

    This is a generic affine/LBS primitive, not a Blender dual-quaternion inverse.
    It rejects non-finite, singular, ill-conditioned, or poorly reconstructing data.
    """
    base = np.asarray(base_vertices, dtype=np.float64)
    posed = np.asarray(posed_sculpt, dtype=np.float64)
    transforms = np.asarray(blended_transforms, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 3 or posed.shape != base.shape:
        raise ValueError("base and posed vertices must have identical (vertex_count, 3) shapes")
    if transforms.shape != (len(base), 4, 4):
        raise ValueError("blended transforms must have shape (vertex_count, 4, 4)")
    if not np.all(np.isfinite(base)) or not np.all(np.isfinite(posed)) or not np.all(np.isfinite(transforms)):
        raise ValueError("vertices and transforms must be finite")
    if not np.isfinite(condition_limit) or condition_limit <= 1:
        raise ValueError("condition_limit must be finite and greater than one")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not np.allclose(transforms[:, 3, :], (0.0, 0.0, 0.0, 1.0), atol=tolerance, rtol=0.0):
        raise ValueError("transforms must be affine homogeneous matrices")

    linear = transforms[:, :3, :3]
    singular_values = np.linalg.svd(linear, compute_uv=False)
    condition = singular_values[:, 0] / np.maximum(singular_values[:, -1], np.finfo(float).tiny)
    if np.any(singular_values[:, -1] <= np.finfo(float).eps) or np.any(condition > condition_limit):
        raise ValueError("skinning transform is singular or ill-conditioned")

    recovered = np.linalg.solve(linear, (posed - transforms[:, :3, 3])[..., None])[..., 0]
    reconstructed = np.einsum("nij,nj->ni", linear, recovered) + transforms[:, :3, 3]
    residual = np.linalg.norm(reconstructed - posed, axis=1)
    if np.any(residual > tolerance):
        raise ValueError("inverse corrective capture failed reconstruction tolerance")
    return recovered - base
