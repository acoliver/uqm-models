"""Binocular gaze targeting and registered atlas iris reprojection."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ATLAS_CENTERS = np.array([[575., 447.], [868., 419.]])
ATLAS_SCALE = 4.55
IRIS_RADIUS_MM = 10.0


def _rotation_between(source: np.ndarray, target: np.ndarray) -> Rotation:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    dot = float(np.clip(source @ target, -1., 1.))
    cross = np.cross(source, target)
    if dot < -1. + 1e-12:
        return Rotation.from_rotvec(np.array([0., np.pi, 0.]))
    length = np.linalg.norm(cross)
    return Rotation.from_rotvec(cross * (np.arccos(dot) / max(length, 1e-12)))


def eye_rotations(centers: np.ndarray, head_rotation: np.ndarray,
                  viewer: np.ndarray, tracking: float = 1.0,
                  head_origin: np.ndarray | None = None) -> np.ndarray:
    """Aim each skull-local +Z ray at one finite world-space target."""
    centers = np.asarray(centers, dtype=np.float64)
    head_rotation = np.asarray(head_rotation, dtype=np.float64)
    viewer = np.asarray(viewer, dtype=np.float64)
    origin = np.zeros(3) if head_origin is None else np.asarray(head_origin, dtype=np.float64)
    if centers.shape != (2, 3) or head_rotation.shape != (3, 3) or viewer.shape != (3,) or origin.shape != (3,):
        raise ValueError("expected two eye centers, a 3x3 head rotation, and 3D viewer and origin")
    if not all(np.isfinite(value).all() for value in (centers, head_rotation, viewer, origin)):
        raise ValueError("gaze inputs must be finite")
    if not np.isfinite(tracking) or not 0. <= tracking <= 1.:
        raise ValueError("tracking must be finite and in [0, 1]")
    if not np.allclose(head_rotation.T @ head_rotation, np.eye(3), atol=1e-7, rtol=0) or np.linalg.det(head_rotation) <= 0:
        raise ValueError("head_rotation must be a proper rotation matrix")
    amount = float(tracking) ** 2 * (3. - 2. * float(tracking))
    result = np.empty((2, 3, 3), dtype=np.float64)
    for index, center in enumerate(centers):
        world_center = origin + head_rotation @ center
        direction = head_rotation.T @ (viewer - world_center)
        if np.linalg.norm(direction) <= 1e-12:
            raise ValueError("viewer must not coincide with an eye center")
        aimed = _rotation_between(np.array([0., 0., 1.]), direction)
        result[index] = Slerp([0., 1.], Rotation.concatenate([Rotation.identity(), aimed]))([amount])[0].as_matrix()
    return result


def native_eye_pose(oral, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return named native eye centers in skull coordinates and head world pose."""
    body, motion = oral._body(), oral._motion()
    names = np.asarray(body["names"]).astype(str).tolist()
    try:
        ids = [names.index("r_eye"), names.index("l_eye")]
        head = names.index("c_head")
    except ValueError as exc:
        raise ValueError("native rig is missing named eye or head joints") from exc
    absolute, _, origin = oral.head_transform(int(index))
    neutral_absolute, _, _ = oral.head_transform(0)
    atlas_rotation = absolute * neutral_absolute.inv()
    world_centers = np.asarray(motion["joints"][int(index), ids], dtype=np.float64)
    local_centers = atlas_rotation.inv().apply(world_centers - origin)
    return local_centers, atlas_rotation.as_matrix(), np.asarray(origin, dtype=np.float64)


def rotate_registered_iris(atlas: np.ndarray, neutral: np.ndarray,
                           turned: np.ndarray, blink: np.ndarray,
                           centers: np.ndarray = ATLAS_CENTERS,
                           scale: float = ATLAS_SCALE) -> np.ndarray:
    """Reproject registered spherical iris texels within measured lid apertures.

    Only the iris disk is blended. Registered skin, eyelids and highlights outside
    that disk remain sourced from the original atlas, and blink is eye-specific.
    """
    image = np.asarray(atlas)
    neutral, turned = np.asarray(neutral, float), np.asarray(turned, float)
    blink, centers = np.asarray(blink, float), np.asarray(centers, float)
    if image.ndim != 3 or image.shape[:2] != (1204, 1306) or image.shape[2] < 3:
        raise ValueError("registered portrait atlas must be 1306x1204 RGB(A)")
    if neutral.shape != (2, 3, 3) or turned.shape != neutral.shape or blink.shape != (2,) or centers.shape != (2, 2):
        raise ValueError("expected two eye rotations, blink weights and atlas centers")
    if not np.isfinite(neutral).all() or not np.isfinite(turned).all() or not np.isfinite(blink).all() or not np.isfinite(scale) or scale <= 0 or np.any((blink < 0) | (blink > 1)):
        raise ValueError("gaze, blink and scale inputs must be finite and in range")
    if np.allclose(neutral, turned, atol=1e-13, rtol=0) or np.all(blink == 1.):
        return image.copy()
    result = image.copy()
    height, width = image.shape[:2]
    for eye, (cx, cy) in enumerate(centers):
        delta = turned[eye] @ neutral[eye].T
        if np.allclose(delta, np.eye(3), atol=1e-13, rtol=0) or blink[eye] == 1.:
            continue
        radius_px = int(np.ceil(IRIS_RADIUS_MM * scale + 2))
        x0, x1 = max(0, int(cx) - radius_px), min(width, int(cx) + radius_px + 1)
        y0, y1 = max(0, int(cy) - radius_px), min(height, int(cy) + radius_px + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        x_mm = (xx - cx) / scale
        y_mm = (cy - yy) / scale
        r2 = x_mm*x_mm + y_mm*y_mm
        sphere_z = np.sqrt(np.maximum(IRIS_RADIUS_MM**2 - r2, 0.))
        points = np.stack((x_mm, y_mm, sphere_z), axis=-1)
        source = points @ delta
        source_x = cx + source[..., 0] * scale
        source_y = cy - source[..., 1] * scale
        sampled = cv2.remap(image[..., :3].astype(np.float32), source_x.astype(np.float32),
                            source_y.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        radial = np.clip((IRIS_RADIUS_MM - np.sqrt(r2)) * scale, 0., 1.)
        radial = radial * radial * (3. - 2. * radial)
        opening_mm = np.where(eye == 0, np.array([9., 25.]), np.array([9., 28.])) / scale
        aperture = (y_mm <= opening_mm[0]) & (y_mm >= -opening_mm[1])
        alpha = radial * aperture * (1. - blink[eye])
        original = image[y0:y1, x0:x1, :3].astype(np.float32)
        result[y0:y1, x0:x1, :3] = (original * (1. - alpha[..., None]) + sampled * alpha[..., None]).astype(image.dtype)
    return result
