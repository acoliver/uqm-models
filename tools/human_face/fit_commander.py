"""Fit ICT neutral identity from Commander hero front plus an inferred profile image.

Requires the local tools/ict_head.py and a neutral ict_face render directory (verts.npz).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from human_face.fit import Observation, fit_identity


def ict_to_blender_space(points):
    """Convert ICT centimetres (+Y up, +Z toward viewer) to Blender metres (+Z up, -Y forward)."""
    points = np.asarray(points, dtype=float)
    if points.shape[-1] != 3:
        raise ValueError("ICT points must end in three coordinates")
    scaled = points * 0.01
    return np.stack((scaled[..., 0], -scaled[..., 2], scaled[..., 1]), axis=-1)

SKIP = set(range(468, 478)) | {10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 9, 108, 69, 104, 68, 71,
                                337, 299, 333, 298, 301, 162, 127, 389, 356, 234, 454, 93, 323}
MOUTH = {61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
         13, 82, 312, 311, 310, 415, 292, 409, 270, 269, 267, 0, 37, 39, 40, 185, 146, 61, 191, 78}


def vertex_mapping(template_dir, landmarks, model_dir=None):
    import ict_head

    rendered = np.load(Path(template_dir) / "verts.npz")
    width = height = 1024
    px = float(rendered["size"]) / width
    cx, cy, cz = rendered["ctr"]
    template_landmarks = np.asarray(landmarks, dtype=float)
    world_x = cx + (template_landmarks[:, 0] - width / 2) * px
    world_z = cz - (template_landmarks[:, 1] - height / 2) * px
    base = ict_head.load(model_dir)[0] if model_dir else ict_head.load()[0]
    face_start, face_end = ict_head.PARTS["face"]
    vertices = np.arange(face_start, face_end + 1)
    blender = ict_to_blender_space(base)
    mapped = np.full(len(template_landmarks), -1, dtype=int)
    for lm in range(468):
        d2 = (blender[vertices, 0] - world_x[lm]) ** 2 + (blender[vertices, 2] - world_z[lm]) ** 2
        near = vertices[d2 < 0.0025 ** 2]
        if len(near):
            mapped[lm] = near[np.argmin(blender[near, 1])]
    return mapped


def detect_landmarks(image_path, detector_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(detector_path)), num_faces=1)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        image = mp.Image.create_from_file(str(image_path))
        result = detector.detect(image)
    if not result.face_landmarks:
        raise ValueError(f"no face detected in {image_path}")
    return np.asarray([[p.x * image.width, p.y * image.height] for p in result.face_landmarks[0]])


def profile_contour_indices():
    """MediaPipe points on the facial outline; internal frontal features are never profile pairs."""
    return frozenset({10, 152, 234, 454, 58, 172, 136, 150, 149, 176, 148,
                      377, 400, 378, 379, 365, 397, 288, 361, 323})


def make_observation(name, image_path, mapping, yaw, expression_basis, detector_path, include_mouth=False):
    points = detect_landmarks(image_path, detector_path)
    keep = [i for i, vertex in enumerate(mapping) if vertex >= 0 and i not in SKIP and (include_mouth or i not in MOUTH)]
    return Observation(np.asarray(mapping)[keep], points[keep], yaw=yaw, confidence=np.ones(len(keep)),
                       expression_basis=expression_basis, expression_prior=3.0, name=name), len(keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, help="directory rendered by ict_face.py render none")
    parser.add_argument("--front", required=True, help="real front reference image")
    parser.add_argument("--front-yaw", type=float, default=0.0)
    parser.add_argument("--front-name", default="hero_front")
    parser.add_argument("--profile", help="optional side fitting reference")
    parser.add_argument("--profile-yaw", type=float, default=float(np.pi / 2))
    parser.add_argument("--profile-name", default="inferred_profile")
    parser.add_argument("--output", required=True)
    parser.add_argument("--identity-prior", type=float, default=1.0)
    parser.add_argument("--model-dir", required=True, help="explicit ICT FaceXModel assets directory")
    parser.add_argument("--detector", required=True, help="MediaPipe face_landmarker.task")
    args = parser.parse_args()
    import ict_head

    neutral, identity_basis = ict_head.load(args.model_dir)
    neutral = ict_to_blender_space(neutral)
    identity_basis = ict_to_blender_space(identity_basis)
    template_landmarks = detect_landmarks(Path(args.template) / "front.png", args.detector)
    mapping = vertex_mapping(args.template, template_landmarks, args.model_dir)
    expressions = ict_head.expressions(args.model_dir)
    names = ["mouthSmile_L", "mouthSmile_R", "jawOpen"]
    expression_basis = ict_to_blender_space(np.stack([expressions[name] for name in names]))
    front_all, front_count = make_observation(args.front_name, args.front, mapping, args.front_yaw, expression_basis,
                                              args.detector, include_mouth=False)
    ids, pixels, confidence = front_all.arrays()
    heldout_mask = np.arange(len(ids)) % 5 == 0
    front = Observation(ids[~heldout_mask], pixels[~heldout_mask], yaw=front_all.yaw,
                        confidence=confidence[~heldout_mask], expression_basis=expression_basis,
                        expression_prior=front_all.expression_prior, name=front_all.name)
    heldout = Observation(ids[heldout_mask], pixels[heldout_mask], yaw=front_all.yaw,
                          confidence=confidence[heldout_mask], expression_basis=expression_basis,
                          expression_prior=front_all.expression_prior, name=f"{front_all.name}_heldout")
    fit = fit_identity(neutral, identity_basis, [front], identity_prior=args.identity_prior,
                       iterations=12, huber_px=8.0, max_identity_coefficient=3.0)
    heldout_score = fit.score_view(heldout)
    profile_count = 0
    if args.profile:
        profile_points = detect_landmarks(args.profile, args.detector)
        profile_count = sum(index < len(profile_points) for index in profile_contour_indices())
    document = {"identity": fit.identity.tolist(), "identity_prior": args.identity_prior,
                "identity_coefficient_bound_standard_deviations": 3.0,
                "fit_method": "bounded robust real-front fit; profile is inferred contour-only holdout",
                "neutral_identity_shared": True,
                "view_expressions": {front.name: fit.view_expressions[0].tolist()},
                "camera": {front.name: {"yaw_radians": front.yaw, "scale_px_per_model_unit": fit.scales[0],
                                         "translation_px": fit.translations[0].tolist()}},
                "views": [front.name],
                "heldout": {"front_landmarks": heldout_score.__dict__,
                            "profile": {"name": args.profile_name if args.profile else None,
                                        "inferred": bool(args.profile), "contour_landmark_count": profile_count,
                                        "used_for_identity_fit": False,
                                        "reason": "profile landmark topology has no separately validated surface correspondence; no frontal bilateral mapping reused"}},
                "diagnostics": {"weighted_landmark_rmse_px": fit.weighted_landmark_rmse,
                                "identity_l2": float(np.linalg.norm(fit.identity)),
                                "identity_max_abs": float(np.max(np.abs(fit.identity))),
                                "front_landmark_count": int(np.sum(~heldout_mask)),
                                "front_heldout_landmark_count": int(np.sum(heldout_mask)),
                                "profile_landmark_count": profile_count,
                                "per_view_rmse_px": {f"{front.name}_heldout": heldout_score.weighted_rmse},
                                "mouth_landmarks_excluded_from_identity": True,
                                "mouth_landmark_confidence": 0.0,
                                "expression_channels": names,
                                "coefficient_bounds_saturated": int(np.sum(np.isclose(np.abs(fit.identity), 3.0, atol=1e-5)))}}
    Path(args.output).write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
