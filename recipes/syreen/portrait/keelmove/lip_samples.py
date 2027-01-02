"""Local 3x supersampling for the rendered mouth region."""
from __future__ import annotations

import numpy as np


_SCALE = 3


def refine(image, projected, faces, attrs, labels, rgb, view, oral_face_count,
           yaw, gap, shade, raster, wide):
    """Supersample and replace the mouth ROI of an existing float RGB render."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.float32:
        raise ValueError("image must be an RGB float32 array")
    projected = np.asarray(projected)
    faces = np.asarray(faces)
    if projected.ndim != 2 or projected.shape[1] != 3 or len(projected) <= 2747:
        raise ValueError("projected must contain vertex 2747 and have shape (n, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (m, 3)")

    height, width = image.shape[:2]
    roi_width, roi_height = (88, 44) if wide else (264, 132)
    anchor_x, anchor_y = projected[2747, :2]
    left = int(np.floor(anchor_x - roi_width / 2.))
    top = int(np.floor(anchor_y - roi_height / 2.))
    right, bottom = left + roi_width, top + roi_height
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(width, right), min(height, bottom)
    if x0 >= x1 or y0 >= y1:
        return

    # raster() evaluates at (column + .5, row + .5); scaling boundaries by
    # three therefore places each high-resolution sample at its exact subpixel
    # center within the corresponding original pixel.
    high_projected = projected.astype(np.float64, copy=True)
    high_projected[:, 0] = (high_projected[:, 0] - x0) * _SCALE
    high_projected[:, 1] = (high_projected[:, 1] - y0) * _SCALE
    high_h, high_w = (y1 - y0) * _SCALE, (x1 - x0) * _SCALE
    _, face_ids, bary = raster(high_projected, faces, high_w, high_h)
    visible = face_ids >= 0
    high_rgb = np.repeat(np.repeat(image[y0:y1, x0:x1], _SCALE, axis=0),
                         _SCALE, axis=1)
    if visible.any():
        ids = face_ids[visible]
        values = np.einsum("ij,ijk->ik", bary[visible], np.asarray(attrs)[faces[ids]])
        colors = shade(values, np.asarray(labels)[ids], rgb, ids, view,
                       oral_face_count, yaw, gap)
        high_rgb[visible] = np.asarray(colors, dtype=np.float32)

    reduced = high_rgb.reshape(y1 - y0, _SCALE, x1 - x0, _SCALE, 3).mean(axis=(1, 3))
    # Fade only at the crop boundary so clipped geometry cannot create a hard
    # rectangular seam; the transparent/background samples already came from
    # the original render above.
    yy, xx = np.mgrid[y0:y1, x0:x1]
    edge_distance = np.minimum.reduce((xx - left, right - 1 - xx,
                                       yy - top, bottom - 1 - yy)).astype(np.float32)
    feather = np.clip(edge_distance / 2., 0., 1.)[..., None]
    target = image[y0:y1, x0:x1]
    target[:] = target * (1. - feather) + reduced * feather
