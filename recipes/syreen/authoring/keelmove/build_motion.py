from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
DAY_PATH = Q / "daybreakfit/curve/day-rig.npz"
OUT_PATH = HERE / "motion.npz"


def load_runtime():
    rig_dir = Q / "perch"
    old_cwd = Path.cwd()
    sys.path.insert(0, str(rig_dir))
    try:
        os.chdir(rig_dir)
        return importlib.import_module("perch")
    finally:
        os.chdir(old_cwd)


def smooth_controls():
    # The cue timing follows morning.vtt at 24 fps; the final return settles
    # after the last line rather than holding a pose at the clip boundary.
    keys = np.array([
        [0.00, 0.0, 0.0, 0.0],
        [0.45, 1.0, -0.4, 0.2],
        [1.20, 7.0, 1.2, -1.0],
        [1.90, 5.5, -1.0, 0.8],
        [2.12, 2.0, 0.0, 0.2],
        [2.28, 0.0, 0.0, 0.0],
        [2.75, -1.0, 1.0, -0.3],
        [3.25, 0.0, 0.0, 0.0],
        [4.20, 0.5, -0.8, 0.2],
        [4.72, -1.0, -2.6, 2.0],
        [5.20, -0.5, -1.0, 0.8],
        [5.55, 0.0, 0.0, 0.0],
        [6.12, 0.5, 1.2, -0.5],
        [6.50, 1.5, 2.0, -0.8],
        [6.90, 0.2, 0.5, -0.2],
        [7.25, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    times = np.arange(174, dtype=np.float64) / 24.0
    result = np.column_stack([np.interp(times, keys[:, 0], keys[:, axis]) for axis in range(1, 4)])
    result[0] = result[-1] = 0.0
    return result


def axis_rotation(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def qmul(a, b):
    av, aw = a[..., :3], a[..., 3:4]
    bv, bw = b[..., :3], b[..., 3:4]
    return np.concatenate((aw * bv + bw * av + np.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdims=True)), -1)


def branch(parents, root):
    mask = np.zeros(len(parents), dtype=bool)
    mask[root] = True
    for index in range(1, len(mask)):
        mask[index] |= mask[parents[index]]
    return mask


def rotate_branch(state, pivot, mask, axis, degrees):
    if degrees == 0:
        return
    rotation = axis_rotation(axis, degrees)
    origin = state[pivot, :3].copy()
    state[mask, :3] = (state[mask, :3] - origin) @ rotation.T + origin
    half = np.deg2rad(degrees) / 2
    vector = np.zeros(3, dtype=np.float32)
    vector["xyz".index(axis)] = np.sin(half)
    q = np.r_[vector, np.cos(half)].astype(np.float32)
    state[mask, 3:7] = qmul(np.broadcast_to(q, (int(mask.sum()), 4)), state[mask, 3:7])


def main():
    with np.load(DAY_PATH, allow_pickle=False) as archive:
        day = {key: archive[key].copy() for key in archive.files}
    runtime = load_runtime()
    import torch

    torch.set_num_threads(8)
    ids = {name: i for i, name in enumerate(day["names"].astype(str))}
    parents = np.asarray(runtime.parents, dtype=np.int64)
    neck, head = ids["c_neck"], ids["c_head"]
    neck_branch, head_branch = branch(parents, neck), branch(parents, head)
    skeleton = runtime.r.model.character_torch.skeleton
    identity = torch.as_tensor(day["identity"][None], dtype=torch.float32)
    params = torch.as_tensor(day["params"][None], dtype=torch.float32)
    expressions = torch.zeros((1, runtime.r.model.get_num_face_expression_blendshapes()))
    controls = smooth_controls()
    bed_v = np.load(Q / "daybreakfit/curve/day-bed.npz")["v"]
    raw_reference = np.load(Q / "daybreakfit/curve/day-raw.npz")["v"]
    seating_delta = bed_v - raw_reference
    vertices, joints, states = [], [], []

    for yaw, pitch, roll in controls:
        angles = (("y", yaw), ("x", pitch), ("z", roll))
        def post_fk(_module, _inputs, _state):
            articulated = np.broadcast_to(day["lilt_state"], (1, *day["lilt_state"].shape)).copy()[0]
            for axis, degrees in angles:
                rotate_branch(articulated, neck, neck_branch, axis, 0.68 * degrees)
                rotate_branch(articulated, head, head_branch, axis, 0.32 * degrees)
            return torch.as_tensor(articulated[None], dtype=_state.dtype, device=_state.device)

        hook = skeleton.register_forward_hook(post_fk)
        try:
            with torch.no_grad():
                posed_v, posed_state = runtime.r.model(identity, params, expressions, True)
        finally:
            hook.remove()
        state = posed_state[0].detach().cpu().numpy()
        origin = state[1, :3] * 10.0
        raw = posed_v[0].detach().cpu().numpy() * 10.0 - origin
        z = dict(day)
        z["v"] = raw.astype(day["v"].dtype, copy=False)
        z["joints"] = state[:, :3] * 10.0 - origin
        z["root_translation_mm"] = origin
        z["params"] = day["params"].copy()
        combined = runtime.combine(z, state)
        vertices.append(np.asarray(combined["v"] + seating_delta, dtype=np.float32))
        joints.append(np.asarray(z["joints"], dtype=np.float32))
        states.append(state.astype(np.float32))

    v = np.stack(vertices)
    j = np.stack(joints)
    state = np.stack(states)
    np.testing.assert_array_equal(v[0], bed_v)
    np.testing.assert_array_equal(v[-1], bed_v)
    np.testing.assert_array_equal(state[0], day["lilt_state"])
    np.testing.assert_array_equal(state[-1], day["lilt_state"])
    parent_ids = np.asarray(runtime.parents, dtype=np.int64)
    segment_lengths = np.linalg.norm(j[:, 1:] - j[:, parent_ids[1:]], axis=2)
    if float(np.max(np.abs(segment_lengths - segment_lengths[0]))) > 1e-3:
        raise AssertionError("native neck motion changed a rigid joint segment")
    baseline_pairs = set(map(tuple, runtime.pairs(bed_v)))
    for frame, posed in enumerate(v):
        new_pairs = set(map(tuple, runtime.pairs(posed))) - baseline_pairs
        if new_pairs:
            raise AssertionError(f"frame {frame} introduced triangle pairs: {sorted(new_pairs)[:4]}")
    if not np.isfinite(v).all() or not np.isfinite(j).all() or not np.isfinite(state).all():
        raise ValueError("native pose produced non-finite values")
    np.savez_compressed(OUT_PATH, v=v, joints=j, state=state, controls=controls.astype(np.float32))
    print(f"wrote {OUT_PATH}: v={v.shape}, joints={j.shape}, state={state.shape}, controls={controls.shape}")


if __name__ == "__main__":
    main()
