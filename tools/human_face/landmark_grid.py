"""Portable 2D similarity alignment for face landmarks."""

import numpy as np


def similarity(source, target):
    """Return the orientation-preserving similarity mapping two source anchors to target."""
    try:
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("anchors must be finite arrays with shape (2, 2)") from error
    if source.shape != (2, 2) or target.shape != (2, 2):
        raise ValueError("anchors must have shape (2, 2)")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("anchors must contain only finite values")

    source_vector = source[1] - source[0]
    target_vector = target[1] - target[0]
    source_length = np.hypot(source_vector[0], source_vector[1])
    target_length = np.hypot(target_vector[0], target_vector[1])
    if not np.isfinite(source_length) or not np.isfinite(target_length):
        raise ValueError("anchor spacing must be finite")
    if source_length == 0.0 or target_length == 0.0:
        raise ValueError("anchor pairs must be distinct")

    cosine = np.dot(source_vector, target_vector) / (source_length * target_length)
    sine = (source_vector[0] * target_vector[1] - source_vector[1] * target_vector[0]) / (
        source_length * target_length
    )
    scale = target_length / source_length
    linear = scale * np.array([[cosine, -sine], [sine, cosine]])
    matrix = np.eye(3, dtype=float)
    matrix[:2, :2] = linear
    matrix[:2, 2] = target[0] - linear @ source[0]
    if not np.isfinite(matrix).all():
        raise ValueError("anchors produce a non-finite transform")
    return matrix


def project(points, matrix):
    """Apply a 3x3 homogeneous transform to an Nx2 array of points."""
    try:
        points = np.asarray(points, dtype=float)
        matrix = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("points and matrix must be numeric arrays") from error
    if points.ndim != 2 or points.shape[1:] != (2,):
        raise ValueError("points must have shape (N, 2)")
    if matrix.shape != (3, 3):
        raise ValueError("matrix must have shape (3, 3)")
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        raise ValueError("points and matrix must contain only finite values")
    if not np.array_equal(matrix[2], [0.0, 0.0, 1.0]):
        raise ValueError("matrix must be an affine homogeneous transform")
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def compare(reference, candidate, anchors=(468, 473)):
    """Align candidate landmarks to reference and return per-landmark residuals."""
    try:
        reference = np.asarray(reference, dtype=float)
        candidate = np.asarray(candidate, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("landmarks must be numeric arrays") from error
    if reference.ndim != 2 or reference.shape[1:] != (2,):
        raise ValueError("reference must have shape (N, 2)")
    if candidate.shape != reference.shape:
        raise ValueError("candidate and reference must have the same shape")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("landmarks must contain only finite values")

    try:
        if len(anchors) != 2:
            raise ValueError("anchors must contain two distinct landmark indices")
        first, second = anchors
    except (TypeError, ValueError) as error:
        raise ValueError("anchors must contain two distinct landmark indices") from error
    if (
        isinstance(first, (bool, np.bool_))
        or isinstance(second, (bool, np.bool_))
        or not isinstance(first, (int, np.integer))
        or not isinstance(second, (int, np.integer))
        or first == second
        or first < 0
        or second < 0
        or first >= len(reference)
        or second >= len(reference)
    ):
        raise ValueError("anchors must be distinct valid landmark indices")

    matrix = similarity(candidate[[first, second]], reference[[first, second]])
    aligned = project(candidate, matrix)
    delta = aligned - reference
    distance = np.linalg.norm(delta, axis=1)
    eye_spacing = np.linalg.norm(reference[first] - reference[second])
    if not np.isfinite(distance).all() or not np.isfinite(eye_spacing) or eye_spacing == 0.0:
        raise ValueError("aligned distances and reference eye spacing must be finite and nonzero")
    return {
        "matrix": matrix,
        "aligned": aligned,
        "delta": delta,
        "distance": distance,
        "fraction": distance / eye_spacing,
    }
