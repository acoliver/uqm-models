"""Pose and shape-key schedule of the motion demonstration (pure numpy; runs in the venv and in Blender).

Every bone keeps the rig's XYZ Euler schema. Poses are composed as quaternions along shortest arcs, then keyed as
Euler values on the branch compatible with the previous key, so Euler interpolation between neighbouring keys
never takes the long way round. Keys at neutral and fold states use the input action's Euler values exactly.
"""
from __future__ import annotations

import math

import numpy as np

from . import rotations as r
from .config import ArcVariant, MotionConfig

DIGIT_PREFIXES = ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_")


def smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _sub(u: float, start: float, end: float) -> float:
    return smoothstep((u - start) / max(end - start, 1e-9))


def side_of(bone: str) -> str | None:
    return bone[-1] if bone[-2:] in ("_l", "_r") else None


class MotionPlan:
    def __init__(self, neutral: dict, fold: dict, rest_rot: dict, cfg: MotionConfig, arc: ArcVariant):
        self.neutral = {b: tuple(float(x) for x in e) for b, e in neutral.items()}
        self.fold = {b: tuple(float(x) for x in e) for b, e in fold.items()}
        self.rest_rot = {b: np.asarray(m, float) for b, m in rest_rot.items()}
        self.cfg, self.arc = cfg, arc
        self.q0 = {b: r.quat_from_euler_xyz(e) for b, e in self.neutral.items()}
        self.qf = {b: r.quat_from_euler_xyz(e) for b, e in self.fold.items()}
        self.yaw_bones = {cfg.head_bone: 1.0 - cfg.neck_share, cfg.neck_bone: cfg.neck_share}
        self.role = {b: self._role(b) for b in self.neutral}

    # --- roles and progress ----------------------------------------------------------------------------
    def _role(self, bone: str) -> str:
        cfg = self.cfg
        if bone in cfg.upper_bones.values():
            return "upper"
        if bone in cfg.lower_bones.values():
            return "lower"
        if self.neutral[bone] != self.fold.get(bone, self.neutral[bone]):
            return "digit" if bone.startswith(DIGIT_PREFIXES) else "follow"
        return "static"

    def _side(self, bone: str) -> str:
        return side_of(bone) or "l"

    def progress(self, side: str, frame: float) -> float:
        """Path parameter u in [0, 1]: 0 neutral, 1 fold. Unfolding replays the fold-in path backwards."""
        a, b = self.cfg.fold_in[side]
        c, d = self.cfg.unfold[side]
        if frame <= a or frame >= d:
            return 0.0
        if frame < b:
            return (frame - a) / (b - a)
        if frame <= c:
            return 1.0
        return 1.0 - (frame - c) / (d - c)

    # --- pose ----------------------------------------------------------------------------------------------
    def path_quat(self, bone: str, u: float) -> np.ndarray:
        role, arc = self.role[bone], self.arc
        q0, qf = self.q0[bone], self.qf.get(bone, self.q0[bone])
        if role == "static" or u <= 0.0:
            return q0
        if u >= 1.0:
            return qf
        bump = math.sin(math.pi * u)
        if role == "upper":
            q = r.slerp(q0, qf, smoothstep(u))
            sign = 1.0 if self._side(bone) == "l" else -1.0
            world = r.quat_mul(r.quat_from_axis_angle((0, 1, 0), -sign * math.radians(arc.outward_deg) * bump),
                               r.quat_from_axis_angle((1, 0, 0), -math.radians(arc.lift_deg) * bump))
            return r.premultiply_world(q, self.rest_rot[bone], world)
        if role == "lower":
            rel = r.quat_mul(r.quat_conj(q0), qf)
            swing, twist = r.swing_twist(rel, self.cfg.twist_axis)
            ang = r.quat_angle(swing, r.IDENTITY)
            if ang > 1e-9:
                axis = swing[1:] / np.linalg.norm(swing[1:]) * (1.0 if swing[0] >= 0 else -1.0)
                sw = r.quat_from_axis_angle(axis, ang * _sub(u, 0.0, arc.flex_end)
                                            + math.radians(arc.extra_flex_deg) * bump)
            else:
                sw = r.IDENTITY
            tw = r.slerp(r.IDENTITY, twist, _sub(u, arc.twist_start, 1.0))
            return r.normalize(r.quat_mul(q0, r.quat_mul(sw, tw)))
        if role == "digit":
            return r.slerp(q0, qf, _sub(u, arc.digit_start, 1.0))
        return r.slerp(q0, qf, smoothstep(u))

    def head_yaw_deg(self, frame: float) -> float:
        keys = self.cfg.yaw_keys
        if not keys or frame <= keys[0][0] or frame >= keys[-1][0]:
            return 0.0
        for (f0, y0), (f1, y1) in zip(keys, keys[1:]):
            if f0 <= frame <= f1:
                return y0 + (y1 - y0) * smoothstep((frame - f0) / (f1 - f0))
        return 0.0

    def pose_quat(self, bone: str, frame: float) -> np.ndarray:
        q = self.path_quat(bone, self.progress(self._side(bone), frame))
        share = self.yaw_bones.get(bone)
        if share:
            yaw = math.radians(self.head_yaw_deg(frame)) * share
            if yaw:
                q = r.normalize(r.quat_mul(q, r.quat_from_axis_angle(self.cfg.twist_axis, yaw)))
        return q

    def _exact(self, bone: str, frame: int):
        if bone in self.yaw_bones and self.head_yaw_deg(frame) != 0.0:
            return None
        if self.role[bone] == "static":
            return self.neutral[bone]
        u = self.progress(self._side(bone), frame)
        return self.neutral[bone] if u == 0.0 else self.fold[bone] if u == 1.0 else None

    # --- keys ------------------------------------------------------------------------------------------------
    def key_frames(self, bone: str) -> list:
        cfg, arc = self.cfg, self.arc
        frames = {cfg.frame_start, cfg.frame_end, *cfg.fold_hold}
        role, side = self.role[bone], self._side(bone)
        if role != "static":
            us = {"upper": (0, .25, .5, .75, 1), "lower": (0, .25, .5, .75, 1), "follow": (0, .5, 1),
                  "digit": (0, arc.digit_start, (1 + arc.digit_start) / 2, 1)}[role]
            for w in (cfg.fold_in[side], cfg.unfold[side]):
                for u in us:
                    frames.add(int(round(w[0] + u * (w[1] - w[0]))))
        if bone in self.yaw_bones and self.yaw_bones[bone]:
            frames.update(f for f, _ in cfg.yaw_keys)
        return sorted(frames)

    def euler_at(self, bone: str, frame: int, compat) -> tuple:
        exact = self._exact(bone, frame)
        if exact is not None:
            return exact
        return tuple(r.euler_xyz_from_quat(self.pose_quat(bone, frame), compat=compat))

    def bone_keys(self, bone: str, frames=None) -> list:
        out, prev = [], self.neutral[bone]
        for f in sorted(frames or self.key_frames(bone)):
            e = self.euler_at(bone, f, prev)
            out.append((f, e))
            prev = e
        return out

    def shape_keys(self) -> dict:
        cfg = self.cfg
        sched = dict(cfg.blink_schedule())
        for name, keys in cfg.speech_schedule().items():
            sched[name] = sorted(sched.get(name, []) + keys)
        out = {}
        for name, keys in sched.items():
            d = {}
            for f, v in keys:  # overlapping events (e.g. a single-eye and a both-eye blink) keep the larger value
                d[f] = max(d.get(f, 0.0), float(v))
            d.setdefault(cfg.frame_start, 0.0)
            d.setdefault(cfg.frame_end, 0.0)
            out[name] = sorted(d.items())
        return out

    def sweep_frames(self, side: str, below: float = 0.85) -> list:
        """Frames where the arm is moving and has covered less than `below` of its path (hand not yet arrived)."""
        cfg = self.cfg
        return [f for f in range(cfg.frame_start, cfg.frame_end + 1) if 0.0 < self.progress(side, f) < below]

    def phase(self, frame: int) -> str:
        cfg = self.cfg
        start_in = min(w[0] for w in cfg.fold_in.values())
        end_in = max(w[1] for w in cfg.fold_in.values())
        start_out = min(w[0] for w in cfg.unfold.values())
        end_out = max(w[1] for w in cfg.unfold.values())
        if frame <= start_in or frame >= end_out:
            return "neutral"
        if frame < end_in:
            return "fold in"
        if frame <= cfg.fold_hold[1]:
            return "fold hold"
        if frame < start_out:
            return "expression"
        return "unfold"


def next_key_frame(deviation_deg: dict, keyed, tol_deg: float):
    """Worst frame whose interpolated rotation deviates from the plan by more than tol_deg and has no key yet."""
    cand = [(d, f) for f, d in deviation_deg.items() if d > tol_deg and f not in keyed]
    return max(cand)[1] if cand else None
