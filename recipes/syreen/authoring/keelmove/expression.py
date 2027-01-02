from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
MHR_REPO = Q.parents[1] / "human-lab/commander-mhr/runtime/repo"
PORT = Q / "port"
sys.path.insert(0, str(MHR_REPO))
sys.path.insert(0, str(PORT))
from mhr import FACE_EXPRESSION_NAMES
import native
import fit as studio_fit


def _evaluate_native(day: dict, controls: dict[str, float]):
    import torch

    model = native.model()
    names = tuple(model.character_torch.skeleton.joint_names)
    if not np.array_equal(np.asarray(names), day["names"]):
        raise ValueError("Saved day-rig joint ordering does not match native MHR")
    expressions = torch.zeros((1, model.get_num_face_expression_blendshapes()), dtype=torch.float32)
    for name, value in controls.items():
        expressions[0, FACE_EXPRESSION_NAMES.index(name)] = value
    identity = torch.as_tensor(day["identity"][None], dtype=torch.float32)
    params = torch.as_tensor(day["params"][None], dtype=torch.float32)
    saved_state = np.asarray(day["lilt_state"], dtype=np.float32)

    def use_saved_day_state(_module, _inputs, output):
        return torch.as_tensor(saved_state[None], dtype=output.dtype, device=output.device)

    hook = model.character_torch.skeleton.register_forward_hook(use_saved_day_state)
    try:
        with torch.no_grad():
            vertices, state = model(
                identity, params, expressions, apply_correctives=bool(day["pose_correctives"])
            )
    finally:
        hook.remove()
    return vertices[0].cpu().numpy(), state[0].cpu().numpy(), names


def _studio_pose(vertices, state, names):
    root = state[1, :3] * 10.0
    world = vertices * 10.0 - root
    return studio_fit.apply(world, state, names)


def _mean_displacement(vertices, rest, mask):
    distance = np.linalg.norm(vertices - rest, axis=1)
    return float(distance[mask].mean()) if np.any(mask) else 0.0


def evaluate(day: dict, controls: dict[str, float]) -> dict:
    """Evaluate named MHR facial expressions over the saved complete day-rig state."""
    unknown = set(controls) - set(FACE_EXPRESSION_NAMES)
    if unknown:
        raise ValueError(f"Unknown MHR face expression(s): {sorted(unknown)}")
    if any(not np.isfinite(value) or value < 0 or value > 1 for value in controls.values()):
        raise ValueError("MHR expression weights must be finite and in [0, 1]")

    native_vertices, state, names = _evaluate_native(day, controls)
    neutral_native, neutral_state, _ = _evaluate_native(day, {})
    posed = _studio_pose(native_vertices, state, names)
    neutral = _studio_pose(neutral_native, neutral_state, names)
    bed = np.load(Q / "daybreakfit/curve/day-bed.npz", allow_pickle=False)
    bed_residual = np.asarray(bed["v"], dtype=np.float64) - neutral
    posed = posed + bed_residual

    rest = np.asarray(bed["v"], dtype=np.float64)
    delta = posed - rest
    with np.load(PORT / "talana.npz", allow_pickle=False) as landmarks:
        labels = landmarks["labels"].astype(str)
        ids = landmarks["ids"]
        controls_map = landmarks["controls"]
        def region(*prefixes):
            rows = [i for i, label in enumerate(labels) if label.startswith(prefixes)]
            active = np.any(controls_map[rows] != 0, axis=0) if rows else np.zeros(len(ids), bool)
            mask = np.zeros(len(rest), bool)
            mask[ids[active]] = True
            return mask
        mouth = region("cupids_bow", "seam", "lower_roll", "lip_base", "corner_", "upper_lip_")
        lower_mouth = region("lower_roll", "lip_base", "chin", "menton", "chin_sides_")
        orbit = region("inner_", "outer_", "upper", "lower", "iris_")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(day["f"], dtype=np.int64)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                       shape=(len(rest), len(rest))).tocsr()
    graph = graph + graph.T
    component_count = int(connected_components(graph, directed=False, return_labels=False))
    support = rest[:, 1] <= -168.0
    result = {
        "v": posed.astype(np.float32),
        "state": state,
        "expression_names": FACE_EXPRESSION_NAMES,
        "supports_max_delta_mm": float(np.max(np.linalg.norm(delta[support], axis=1), initial=0.0)),
        "mouth_region_displacement_mm": _mean_displacement(posed, rest, mouth),
        "orbital_region_displacement_mm": _mean_displacement(posed, rest, orbit),
        "jaw_drop_mm": float(-np.mean(delta[lower_mouth, 1])) if np.any(lower_mouth) else 0.0,
        "surface_components": component_count,
        "separate_teeth_components": 0,
        "separate_oral_cavity_components": 0,
        "controls": dict(controls),
    }
    return result
