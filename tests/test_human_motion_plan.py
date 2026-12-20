"""Motion plan: neutral -> fold arc, expressive hold, unfold; configuration contract."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_motion import rotations as r  # noqa: E402
from human_motion.config import ArcVariant, MotionConfig, load_config  # noqa: E402
from human_motion.plan import MotionPlan, next_key_frame  # noqa: E402

FOLD = {
    "upperarm_l": (0.5827, 0.2017, -0.6509), "lowerarm_l": (0.3339, 0.2188, -1.1555),
    "upperarm_r": (0.4384, -0.1640, 0.7068), "lowerarm_r": (0.2447, 0.0668, 1.5323),
    "index_01_l": (0.30, 0.0, 0.0), "index_01_r": (0.45, 0.0, 0.0),
    "head": (0.0, 0.0, 0.0), "neck_01": (0.0, 0.0, 0.0), "spine_01": (0.0, 0.0, 0.0),
}
NEUTRAL = {b: (0.0, 0.0, 0.0) for b in FOLD}


def _rest_from_dir(d, roll=0.0):
    y = np.asarray(d, float) / np.linalg.norm(d)
    x = np.cross(y, (0, -1.0, 0))
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    m = np.stack([x, y, z], axis=1)
    return m


REST = {
    "upperarm_l": _rest_from_dir((0.205, 0.0, -0.233)), "upperarm_r": _rest_from_dir((-0.205, 0.0, -0.233)),
    "lowerarm_l": _rest_from_dir((0.129, -0.182, -0.123)), "lowerarm_r": _rest_from_dir((-0.129, -0.182, -0.123)),
    "index_01_l": np.eye(3), "index_01_r": np.eye(3), "head": np.eye(3), "neck_01": np.eye(3), "spine_01": np.eye(3),
}


def _plan(cfg=None, arc=None):
    cfg = cfg or MotionConfig()
    return MotionPlan(NEUTRAL, FOLD, REST, cfg, arc or cfg.arc_candidates[0])


def test_every_bone_is_keyed_at_start_and_end_and_endpoints_are_exact():
    p = _plan()
    cfg = p.cfg
    for bone in FOLD:
        keys = p.bone_keys(bone)
        frames = [f for f, _ in keys]
        assert frames[0] == cfg.frame_start and frames[-1] == cfg.frame_end
        assert frames == sorted(set(frames))
        values = dict(keys)
        assert values[cfg.frame_start] == NEUTRAL[bone] and values[cfg.frame_end] == NEUTRAL[bone]
        for f in cfg.fold_hold:
            assert values[f] == FOLD[bone] or bone in ("head", "neck_01")


def test_pose_is_neutral_at_ends_and_exactly_the_input_fold_at_the_fold_frame():
    p = _plan()
    for bone in FOLD:
        q0 = r.quat_from_euler_xyz(NEUTRAL[bone])
        qf = r.quat_from_euler_xyz(FOLD[bone])
        assert r.quat_angle(p.pose_quat(bone, p.cfg.frame_start), q0) < 1e-9
        assert r.quat_angle(p.pose_quat(bone, p.cfg.frame_end), q0) < 1e-9
        assert r.quat_angle(p.pose_quat(bone, p.cfg.fold_frame), qf) < 1e-9


def test_consecutive_keys_are_short_rotations_without_euler_wraps():
    p = _plan()
    for bone in FOLD:
        keys = p.bone_keys(bone)
        for (f0, e0), (f1, e1) in zip(keys, keys[1:]):
            assert r.quat_angle(r.quat_from_euler_xyz(e0), r.quat_from_euler_xyz(e1)) < math.radians(90)
            assert max(abs(a - b) for a, b in zip(e0, e1)) < math.pi


def _elbow(p, side, frame):
    bone = "upperarm_" + side
    return REST[bone] @ r.quat_to_matrix(p.pose_quat(bone, frame)) @ np.array([0, 0.31, 0])


def test_arc_lifts_the_elbow_forward_and_out_compared_with_direct_slerp():
    cfg = MotionConfig()
    arc = p_arc = cfg.arc_candidates[0]
    assert p_arc.lift_deg > 0 and p_arc.outward_deg > 0
    p = _plan(cfg, arc)
    direct = _plan(cfg, ArcVariant(name="direct"))
    for side, sign in (("l", 1.0), ("r", -1.0)):
        a, b = cfg.fold_in[side]
        mid = (a + b) // 2
        e_arc, e_dir = _elbow(p, side, mid), _elbow(direct, side, mid)
        assert e_arc[1] < e_dir[1] - 0.01  # forward is -Y
        assert sign * e_arc[0] > sign * e_dir[0]  # outward, away from the torso


def test_direct_variant_follows_the_slerp_path():
    cfg = MotionConfig()
    p = _plan(cfg, ArcVariant(name="direct"))
    a, b = cfg.fold_in["l"]
    q0, q1 = r.quat_from_euler_xyz(NEUTRAL["upperarm_l"]), r.quat_from_euler_xyz(FOLD["upperarm_l"])
    for f in range(a, b + 1):
        assert r.arc_deviation(p.pose_quat("upperarm_l", f), q0, q1) < 1e-3


def test_elbow_flexion_leads_forearm_twist():
    cfg = MotionConfig()
    p = _plan(cfg)
    axis = np.array([0.0, 1.0, 0.0])
    qf = r.quat_from_euler_xyz(FOLD["lowerarm_l"])
    sw_f, tw_f = r.swing_twist(qf, axis)
    a, b = cfg.fold_in["l"]
    q = p.pose_quat("lowerarm_l", a + (b - a) * 2 // 5)
    sw, tw = r.swing_twist(q, axis)
    swing_frac = r.quat_angle(sw, np.array([1.0, 0, 0, 0])) / r.quat_angle(sw_f, np.array([1.0, 0, 0, 0]))
    twist_frac = abs(r.twist_angle(q, axis)) / max(abs(r.twist_angle(qf, axis)), 1e-9)
    assert swing_frac > twist_frac + 0.1


def test_right_arm_folds_under_before_left_arm_and_left_leaves_first():
    cfg = MotionConfig()
    assert cfg.fold_in["r"][0] < cfg.fold_in["l"][0] and cfg.fold_in["r"][1] < cfg.fold_in["l"][1]
    assert cfg.unfold["l"][0] < cfg.unfold["r"][0]
    p = _plan(cfg)
    f = cfg.fold_in["r"][1]
    assert r.quat_angle(p.pose_quat("upperarm_r", f), r.quat_from_euler_xyz(FOLD["upperarm_r"])) < 1e-9
    assert r.quat_angle(p.pose_quat("upperarm_l", f), r.quat_from_euler_xyz(FOLD["upperarm_l"])) > 0.01


def test_head_yaw_is_split_with_the_neck_and_zero_at_fold_and_ends():
    cfg = MotionConfig()
    p = _plan(cfg)
    for f in (cfg.frame_start, cfg.fold_frame, cfg.frame_end):
        assert p.head_yaw_deg(f) == 0.0
    yaws = [p.head_yaw_deg(f) for f in range(cfg.frame_start, cfg.frame_end + 1)]
    assert max(yaws) > 10 and min(yaws) < -5 and max(abs(y) for y in yaws) <= 35
    f = max(range(cfg.frame_start, cfg.frame_end + 1), key=p.head_yaw_deg)
    total = math.radians(p.head_yaw_deg(f))
    neck = r.quat_angle(p.pose_quat("neck_01", f), np.array([1.0, 0, 0, 0]))
    head = r.quat_angle(p.pose_quat("head", f), np.array([1.0, 0, 0, 0]))
    assert math.isclose(neck, cfg.neck_share * total, rel_tol=1e-6)
    assert math.isclose(head, (1 - cfg.neck_share) * total, rel_tol=1e-6)


def test_blinks_are_individual_and_speech_keys_are_mild():
    cfg = MotionConfig()
    p = _plan(cfg)
    sk = p.shape_keys()
    left, right = dict(sk["eyeBlink_L"]), dict(sk["eyeBlink_R"])
    frames = sorted(set(left) | set(right))
    val = lambda d, f: d.get(f, 0.0)  # noqa: E731
    assert any(val(left, f) == 1.0 and val(right, f) == 0.0 for f in frames)
    assert any(val(right, f) == 1.0 and val(left, f) == 0.0 for f in frames)
    speech = [k for k in sk if not k.startswith("eyeBlink")]
    assert "jawOpen" in speech
    for name, keys in sk.items():
        d = dict(keys)
        for f in (cfg.frame_start, cfg.fold_frame, cfg.frame_end):
            assert d.get(f, 0.0) == 0.0, (name, f)
        if name in speech:
            assert max(v for _, v in keys) <= cfg.speech_max
        assert all(0.0 <= v <= 1.0 for _, v in keys)


def test_phase_labels_cover_the_loop():
    p = _plan()
    labels = {p.phase(f) for f in range(p.cfg.frame_start, p.cfg.frame_end + 1)}
    assert {"neutral", "fold in", "fold hold", "unfold"} <= labels
    assert p.phase(p.cfg.fold_frame) == "fold hold"


def test_sweep_frames_are_moving_frames_before_the_hand_arrives():
    cfg = MotionConfig()
    p = _plan(cfg)
    frames = p.sweep_frames("r", below=0.85)
    a, b = cfg.fold_in["r"]
    c, d = cfg.unfold["r"]
    assert frames and all(a < f < b or c < f < d for f in frames)
    assert all(0.0 < p.progress("r", f) < 0.85 for f in frames)
    assert a + 1 in frames and b - 1 not in frames


def test_next_key_frame_picks_worst_unkeyed_frame_over_tolerance():
    dev = {10: 1.0, 11: 4.0, 12: 5.0, 13: 2.0}
    assert next_key_frame(dev, keyed={12}, tol_deg=3.0) == 11
    assert next_key_frame(dev, keyed={11, 12}, tol_deg=3.0) is None
    assert next_key_frame({1: 0.5}, keyed=set(), tol_deg=3.0) is None


def test_config_defaults_validate_and_json_overrides(tmp_path):
    cfg = MotionConfig()
    assert cfg.frame_start < cfg.fold_in["r"][0] and cfg.fold_hold[0] <= cfg.fold_frame <= cfg.fold_hold[1]
    assert cfg.arc_candidates and all(isinstance(a, ArcVariant) for a in cfg.arc_candidates)
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"neck_share": 0.5, "arc_candidates": [{"name": "x", "lift_deg": 5.0}]}))
    c2 = load_config(path)
    assert c2.neck_share == 0.5 and c2.arc_candidates[0].lift_deg == 5.0 and c2.arc_candidates[0].name == "x"
    assert load_config(None) == MotionConfig()


@pytest.mark.parametrize("bad, match", [
    ({"bogus": 1}, "unknown"),
    ({"speech_max": 0.9}, "mild"),
    ({"fold_frame": 60}, "fold_frame"),
    ({"blinks": [[48, "L"]]}, "fold"),
    ({"yaw_keys": [[60, 0.0], [70, 50.0], [80, 0.0]]}, "yaw"),
    ({"speech": [[70, {"jawOpen": 0.6}]]}, "speech"),
    ({"arc_candidates": [{"name": "y", "nope": 1}]}, "unknown"),
    ({"fold_in": {"l": [16, 60], "r": [8, 38]}}, "fold_in"),
])
def test_config_rejects_invalid_values(tmp_path, bad, match):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=match):
        load_config(path)
