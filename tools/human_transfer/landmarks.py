"""MediaPipe face-mesh landmarks on orthographic front renders, mapped back to mesh vertices.

The same 468-point layout is detected on a render of the recipient head and of the donor face, giving
semantic vertex pairs without assuming shared topology (the approach of tools/ict_transfer.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IRIS = set(range(468, 478))
# Inner lip ring: on a closed mouth these project onto either lip, so a front pick is ambiguous.
INNER_LIPS = {78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95}
# Upper forehead and hairline points, unreliable on bald or textured scalps (tools/fit_face.py SKIP).
HAIRLINE = {10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 9, 108, 69, 104, 68, 71, 337, 299, 333,
            298, 301}
# Face-oval silhouette: a front pick at the outline lands on an ear, the scalp or the neck.
FACE_OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
             176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}
# Measurement points: upper/lower lid mid-points for each image-side eye, lip midline and mouth corners.
LID_PAIRS = ((159, 145), (386, 374))
LIP_MIDLINE = (0, 17)
MOUTH_CORNERS = (61, 291)


def pair_landmark_indices() -> list[int]:
    skip = IRIS | INNER_LIPS | HAIRLINE | FACE_OVAL
    return [i for i in range(468) if i not in skip]


@dataclass(frozen=True)
class OrthoCamera:
    """Front orthographic camera looking along +Y; Blender's ortho_scale spans the larger image side."""

    centre: tuple
    ortho_scale: float
    resolution: tuple

    def pixels_to_world_xz(self, px: np.ndarray):
        px = np.asarray(px, float)
        W, H = self.resolution
        size = self.ortho_scale / max(W, H)
        cx, _, cz = self.centre
        return cx + (px[:, 0] - W / 2) * size, cz - (px[:, 1] - H / 2) * size

    def to_json(self) -> dict:
        return {"centre": list(self.centre), "ortho_scale": self.ortho_scale, "resolution": list(self.resolution)}

    @classmethod
    def from_json(cls, data: dict) -> "OrthoCamera":
        return cls(tuple(data["centre"]), float(data["ortho_scale"]), tuple(data["resolution"]))


def pick_front_vertices(co, candidates, x, z, radius: float) -> np.ndarray:
    """For each (x, z) ray, the front-most (most -Y) candidate vertex within `radius`; -1 when none."""
    co = np.asarray(co, float)
    cand = np.asarray(candidates, np.int64)
    out = []
    for xi, zi in zip(np.atleast_1d(x), np.atleast_1d(z)):
        d2 = (co[cand, 0] - xi) ** 2 + (co[cand, 2] - zi) ** 2
        near = cand[d2 < radius * radius]
        out.append(int(near[np.argmin(co[near, 1])]) if len(near) else -1)
    return np.array(out, np.int64)


def detect_landmarks(image_path, detector_path) -> np.ndarray:
    """468+ landmark pixels (x, y) of the single face in an image."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(detector_path)),
                                           num_faces=1)
    with vision.FaceLandmarker.create_from_options(options) as det:
        img = mp.Image.create_from_file(str(image_path))
        res = det.detect(img)
    if not res.face_landmarks:
        raise RuntimeError(f"no face detected in {image_path}")
    return np.array([[p.x * img.width, p.y * img.height] for p in res.face_landmarks[0]])
