"""Solve and export accepted humanoid parameter clips."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import gltf


def validate_frame(report):
    """Reject solver/contact failures that make a frame unsafe to export."""
    if not isinstance(report, dict) or not {"contact", "crossings", "accepted"} <= report.keys():
        raise ValueError("clip frame report is missing required fields")
    if not isinstance(report["contact"], dict) or "settled" not in report["contact"]:
        raise ValueError("clip frame report is missing contact status")
    if not isinstance(report["crossings"], dict) or "after_contact" not in report["crossings"]:
        raise ValueError("clip frame report is missing crossing status")
    if not {"folded_faces", "solver_fault_faces"} <= report["contact"].keys():
        raise ValueError("clip frame report is missing geometry status")
    if not report["contact"]["settled"]:
        raise ValueError("clip contains an unsettled frame")
    if any(report["crossings"]["after_contact"].values()):
        raise ValueError("clip contains crossed geometry")
    if any(report["contact"].get(key, 0) for key in ("folded_faces", "solver_fault_faces")):
        raise ValueError("clip contains folded geometry")
    if not report["accepted"]:
        raise ValueError("clip contains a rejected frame")


def solve_goal(character, goal):
    """Return solved parameters or reject a goal that the body cannot reach."""
    report = character.solve(goal, contact=False)
    if not report["pose"]["reached"]:
        raise ValueError(f"pose goal {goal.get('name', '<unnamed>')!r} was not reached")
    return report["parameters"]


def _joint_state(character, parameters):
    body, torch = character.body, character.body._torch
    rig = body.model.character_torch
    with torch.no_grad():
        padding = torch.zeros(1, body.identity.size + body.model.get_num_face_expression_blendshapes())
        joints = rig.model_parameters_to_joint_parameters(torch.cat([body._parameters(character.controls, parameters), padding], dim=1))
        state = rig.joint_parameters_to_skeleton_state(joints)[0].numpy().astype(float)
    state[:, :3] /= 100
    return state


def _between(first, second):
    return {name: (first.get(name, 0) + second.get(name, 0)) / 2 for name in {**first, **second}}


def export_clip(character, parameter_frames, key_times, output_path, tolerance_m=None, max_keys=65):
    """Export solved keys and return error statistics over vertices, on keys and at interval midpoints.

    With a tolerance, every interval whose midpoint is off by more gets a key there, until all are within it.
    """
    if len(parameter_frames) < 2 or len(parameter_frames) != len(key_times):
        raise ValueError("parameter_frames and key_times must contain the same two or more keys")
    times = [float(time) for time in key_times]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("key_times must be finite and strictly increasing")
    if tolerance_m is not None and not tolerance_m > 0:
        raise ValueError("tolerance_m must be positive")
    frames = dict(zip(times, (dict(frame) for frame in parameter_frames)))
    bare = lambda params, offset=None: character.body.pose(params, character.controls, offset)
    # One limit for the whole clip: a limit worked out per pose switches on and off and makes the skin jump.
    held = character.muscles.clip_limit(
        character.muscle_sizes, [character.body.landmarks(bare(params)) for params in frames.values()],
        [lambda offset, params=params: bare(params, offset).vertices for params in frames.values()])
    skins, states = {}, {}

    def solve(time):
        if time not in skins:
            posed = character.pose(frames[time], contact=True, muscle_limit=held)
            validate_frame(posed.report)
            skins[time], states[time] = np.asarray(posed.vertices, float), _joint_state(character, frames[time])

    weights = np.asarray(character.body.weights, float)
    weights = weights / weights.sum(1, keepdims=True)
    parents = np.asarray(character.body.model.character_torch.skeleton.joint_parents).astype(int)
    while True:
        middles = [(a + b) / 2 for a, b in zip(times, times[1:])]
        for a, middle, b in zip(times, middles, times[1:]):
            frames.setdefault(middle, _between(frames[a], frames[b]))
        for time in times + middles:
            solve(time)
        omitted = gltf.write(output_path, character.body.faces, weights, parents, states[times[0]], skins[times[0]],
                             np.array(times), np.array([states[time] for time in times]),
                             np.array([skins[time] for time in times]),
                             joint_names=getattr(character.body, "joint_names", None))
        sample = gltf.read(output_path)
        errors = {time: np.linalg.norm(sample(time) - skins[time], axis=1) for time in times + middles}
        if tolerance_m is None or max(error.max() for error in errors.values()) <= tolerance_m:
            break
        missed = [time for time in middles if errors[time].max() > tolerance_m]
        if not missed or len(times) + len(missed) > max_keys:
            raise ValueError(f"clip cannot reach {1000 * tolerance_m:g} mm with at most {max_keys} keys")
        times = sorted(times + missed)

    def summary(chosen):
        values = np.concatenate([errors[time] for time in chosen])
        return {"largest_error_m": float(values.max()), "p95_error_m": float(np.percentile(values, 95))}

    return {"on_keys": summary(times), "between_keys": summary(middles), **summary(times + middles),
            "key_count": len(times), "key_times": times, "omitted_error_m": omitted}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("pose_goal")
    parser.add_argument("output")
    parser.add_argument("key_count", type=int, help="evenly spaced keys to start from")
    parser.add_argument("--tolerance-mm", type=float, default=2., help="add keys until the skin is this close")
    args = parser.parse_args(argv)
    from .character import Character
    from .mhr_body import MHRBody
    from .spec import load_spec
    spec, _ = load_spec(args.spec)
    body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
    with open(args.pose_goal, encoding="utf-8") as source:
        goal = json.load(source)
    muscle_table = Path(args.spec).with_name("muscles-humanoid.json")
    with muscle_table.open(encoding="utf-8") as source:
        character = Character(body, spec, json.load(source))
    parameters = solve_goal(character, goal)
    times = np.linspace(0, 1, args.key_count)
    frames = [{name: float(time) * value for name, value in parameters.items()} for time in times]
    print(json.dumps(export_clip(character, frames, times, args.output, args.tolerance_mm / 1000), indent=2))


if __name__ == "__main__":
    main()
