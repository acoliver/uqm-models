"""Command-line interface for fitting landmark JSON/NPZ against a morphable face model."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fit import Observation, fit_identity


def read_observations(path):
    data = json.loads(Path(path).read_text())
    result = []
    for view in data["views"]:
        confidence = np.asarray(view["confidence"], dtype=float) if "confidence" in view else None
        result.append(Observation(
            np.asarray(view["vertex_ids"], dtype=np.int64), np.asarray(view["pixels"], dtype=float),
            yaw=float(view.get("yaw", 0.0)), confidence=confidence,
            visible=np.asarray(view.get("visible", []), dtype=bool) if "visible" in view else None,
            scale=view.get("scale"), translation=tuple(view["translation"]) if "translation" in view else None,
            expression_basis=np.asarray(view["expression_basis"], dtype=float) if "expression_basis" in view else None,
            expression_prior=float(view.get("expression_prior", 1.0)), name=view.get("name", "view"),
            view_weight=float(view.get("view_weight", 1.0))))
    return result


def detected_view(image_path, vertex_map, task_path, yaw, visible=None, name="view"):
    """Detect normalized MediaPipe points, retaining only explicitly mapped model landmarks."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(task_path)), num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    image = mp.Image.create_from_file(str(image_path))
    result = detector.detect(image)
    detector.close()
    if not result.face_landmarks:
        raise ValueError(f"no face detected in {image_path}")
    points = result.face_landmarks[0]
    ids, pixels, confidence, visibility = [], [], [], []
    for index, model_id in enumerate(vertex_map):
        if model_id is None:
            continue
        landmark = points[index]
        ids.append(int(model_id))
        pixels.append([landmark.x * image.width, landmark.y * image.height])
        confidence.append(float(getattr(landmark, "presence", 1.0) or 0.0))
        visibility.append(True if visible is None else bool(visible[index]))
    return {"name": name, "yaw": yaw, "vertex_ids": ids, "pixels": pixels,
            "confidence": confidence, "visible": visibility,
            "image": str(image_path), "image_size": [image.width, image.height]}


def fit_command(args):
    model = np.load(args.model)
    base = model["neutral"]
    identity = model["ident"]
    observations = read_observations(args.observations)
    fit = fit_identity(base, identity, observations, identity_prior=args.identity_prior,
                       iterations=args.iterations, huber_px=args.huber_px,
                       max_identity_coefficient=args.max_identity_coefficient)
    output = {
        "format": "human-face-fit-v1", "identity": fit.identity.tolist(),
        "neutral_vertices": "derived from model neutral plus identity basis; not embedded",
        "view_expressions": {obs.name: values.tolist() for obs, values in zip(observations, fit.view_expressions)},
        "camera": {obs.name: {"yaw_radians": obs.yaw, "scale_px_per_model_unit": scale,
                               "translation_px": trans.tolist()} for obs, scale, trans in
                   zip(observations, fit.scales, fit.translations)},
        "weighted_landmark_rmse_px": fit.weighted_landmark_rmse,
        "identity_penalty": fit.identity_regularization,
        "landmark_counts": {obs.name: int(obs.arrays()[0].size) for obs in observations},
        "identity_prior": args.identity_prior,
        "identity_coefficient_bound_standard_deviations": args.max_identity_coefficient,
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": args.output, "weighted_landmark_rmse_px": fit.weighted_landmark_rmse,
                      "identity_l2": float(np.linalg.norm(fit.identity))}, indent=2))


def detect_command(args):
    vertex_map = json.loads(Path(args.vertex_map).read_text())
    if not isinstance(vertex_map, list) or len(vertex_map) > 478:
        raise ValueError("vertex map must be a list of at most 478 model vertex IDs or null entries")
    visible = json.loads(Path(args.visibility).read_text()) if args.visibility else None
    if visible is not None and len(visible) != len(vertex_map):
        raise ValueError("visibility list must match vertex map length")
    view = detected_view(args.image, vertex_map, args.task, args.yaw, visible, args.name)
    Path(args.output).write_text(json.dumps({"views": [view]}, indent=2) + "\n")
    print(f"wrote {len(view['vertex_ids'])} mapped landmarks from {args.image}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    detect = sub.add_parser("detect", help="extract image landmarks with a caller-supplied model vertex map")
    detect.add_argument("--image", required=True)
    detect.add_argument("--task", required=True, help="local MediaPipe face_landmarker.task path")
    detect.add_argument("--vertex-map", required=True, help="JSON list from detector landmark index to model vertex ID/null")
    detect.add_argument("--visibility", help="optional JSON boolean list for occlusion/manual review")
    detect.add_argument("--yaw", type=float, default=0.0, help="camera yaw in radians")
    detect.add_argument("--name", default="view")
    detect.add_argument("--output", required=True)
    detect.set_defaults(function=detect_command)
    fit = sub.add_parser("fit", help="fit shared identity from one or more landmark views")
    fit.add_argument("--model", required=True, help="NPZ with neutral (N,3), ident (D,N,3)")
    fit.add_argument("--observations", required=True, help="manual/detected landmark JSON")
    fit.add_argument("--output", required=True)
    fit.add_argument("--identity-prior", type=float, default=1.0)
    fit.add_argument("--max-identity-coefficient", type=float, default=3.0,
                     help="absolute bound in standard-normal ICT identity coefficient units")
    fit.add_argument("--iterations", type=int, default=10)
    fit.add_argument("--huber-px", type=float, default=8.0)
    fit.set_defaults(function=fit_command)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
