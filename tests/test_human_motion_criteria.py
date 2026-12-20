"""Region labels (same rules as scratch/human-lab/fold-fit/evaluate.py) and pass/fail rules of the motion audit."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_motion import criteria as c  # noqa: E402
from human_motion.regions import pair_kind, polygon_regions, region_of  # noqa: E402


@pytest.mark.parametrize("bone, region", [
    ("hand_l", "hand_l"), ("index_02_r", "hand_r"), ("thumb_01_l", "hand_l"), ("pinky_03_r", "hand_r"),
    ("lowerarm_l", "lowerarm_l"), ("upperarm_r", "upperarm_r"), ("clavicle_l", "torso"), ("head", "torso"),
    ("neck_01", "torso"), ("spine_03", "torso"), ("thigh_l", "leg"), ("calf_r", "leg"), ("foot_l", "leg"),
    ("ball_r", "leg"), ("pelvis", "torso"),
])
def test_region_of_matches_fold_fit_evaluate(bone, region):
    assert region_of(bone) == region


@pytest.mark.parametrize("a, b, kind", [
    ("hand_l", "torso", "nonadjacent"), ("lowerarm_r", "torso", "nonadjacent"), ("hand_r", "lowerarm_l", "nonadjacent"),
    ("hand_l", "hand_r", "nonadjacent"), ("upperarm_l", "torso", "adjacent"), ("lowerarm_l", "upperarm_l", "adjacent"),
    ("hand_r", "lowerarm_r", "adjacent"), ("torso", "torso", "skip"), ("leg", "torso", "skip"),
    ("hand_l", "upperarm_r", "nonadjacent"),
])
def test_pair_kind_matches_fold_fit_evaluate(a, b, kind):
    assert pair_kind(a, b) == kind
    assert pair_kind(b, a) == kind


def test_polygon_region_is_the_majority_vertex_label_with_sorted_ties():
    vreg = np.array(["torso", "hand_l", "hand_l", "torso"], dtype=object)
    assert list(polygon_regions(vreg, [(0, 1, 2), (0, 3, 1), (0, 1)])) == ["hand_l", "torso", "hand_l"]


def test_new_crossings_are_counts_above_the_input_baseline_per_pair():
    base = {"hand_r|lowerarm_l": 21}
    assert c.new_crossings({"hand_r|lowerarm_l": 21}, base) == {}
    assert c.new_crossings({"hand_r|lowerarm_l": 25, "hand_l|torso": 3}, base) == {"hand_r|lowerarm_l": 4,
                                                                                    "hand_l|torso": 3}


def test_arc_verdict_reports_frames_worst_and_passes_only_without_new_crossings():
    base = {"hand_r|lowerarm_l": 21}
    per = {10: {}, 11: {"hand_l|torso": 2}, 12: {"hand_r|lowerarm_l": 30}, 48: {"hand_r|lowerarm_l": 21}}
    v = c.arc_verdict(per, base)
    assert not v["passed"] and v["frames_with_new"] == [11, 12] and v["worst_frame"] == 12
    assert v["worst_new"] == 9 and v["new_total"] == 11 and v["max_total"] == 30
    assert v["by_pair_max_new"] == {"hand_l|torso": 2, "hand_r|lowerarm_l": 9}
    assert c.arc_verdict({1: {}, 2: {"hand_r|lowerarm_l": 21}}, base)["passed"]
    with pytest.raises(ValueError):
        c.arc_verdict({}, base)


def test_select_candidate_takes_first_clean_else_least_new():
    res = [{"name": "a", "new_total": 5, "frames_with_new": [3]}, {"name": "b", "new_total": 0, "frames_with_new": []},
           {"name": "c", "new_total": 0, "frames_with_new": []}]
    assert c.select_candidate(res) == 1
    res2 = [{"name": "a", "new_total": 5, "frames_with_new": [3]}, {"name": "b", "new_total": 2, "frames_with_new": [4]}]
    assert c.select_candidate(res2) == 1
    with pytest.raises(ValueError):
        c.select_candidate([])


def test_neck_verdict_counts_tears_and_flips_against_input_baseline():
    per = {1: {"tears": 0, "flipped": 0, "max_stretch": 1.0}, 60: {"tears": 0, "flipped": 0, "max_stretch": 1.3}}
    v = c.neck_verdict(per, baseline_tears=0, baseline_flipped=0)
    assert v["passed"] and math.isclose(v["max_stretch"], 1.3) and v["worst_frame"] == 60
    per[70] = {"tears": 2, "flipped": 0, "max_stretch": 2.4}
    v = c.neck_verdict(per, baseline_tears=0, baseline_flipped=0)
    assert not v["passed"] and v["frames_with_new_tears"] == [70]


def test_face_frame_rules_blink_isolation_and_pose_key_interaction():
    mapping = {"eyeBlink_L": "a", "eyeBlink_R": "b"}
    ok = {"frame": 60, "keys": {"eyeBlink_L": 1.0, "eyeBlink_R": 0.0, "jawOpen": 0.2},
          "closure": {"a": 0.8, "b": 0.02}, "part_crossings": 2300, "rest_part_crossings": 2300,
          "rigid_residual_mm": 0.01}
    assert c.face_frame_failures(ok, mapping) == []
    bad = dict(ok, closure={"a": 0.4, "b": 0.3}, part_crossings=2310, rigid_residual_mm=2.0)
    fails = c.face_frame_failures(bad, mapping)
    assert any("does not close" in f for f in fails)
    assert any("other eye" in f for f in fails)
    assert any("pose adds" in f for f in fails)
    assert any("rigid" in f for f in fails)
    speech = {"frame": 70, "keys": {"eyeBlink_L": 0.0, "eyeBlink_R": 0.0, "jawOpen": 0.3},
              "closure": {"a": 0.25, "b": 0.0}, "part_crossings": 3, "rest_part_crossings": 3,
              "rigid_residual_mm": 0.0}
    assert any("eye a" in f for f in c.face_frame_failures(speech, mapping))


def test_reopen_verdict_uses_raw_unrounded_errors():
    v = c.reopen_verdict({"start": 0.0, "fold": 1.4e-5}, tol_m=1e-5)
    assert not v["passed"] and v["failing"] == ["fold"] and v["errors_m"]["fold"] == 1.4e-5
    assert c.reopen_verdict({"start": 0.0, "fold": 2e-7, "loop_end": 0.0}, tol_m=1e-5)["passed"]


def test_editable_verdict_requires_all_expected_controls_to_move_and_be_free():
    keys = [{"name": f"k{i}", "moved_mm": 1.0, "driven": False, "muted": False, "slider_max": 1.0} for i in range(53)]
    assert c.editable_verdict(keys, expected=53)["passed"]
    keys[5]["moved_mm"] = 0.0
    keys[7]["driven"] = True
    v = c.editable_verdict(keys, expected=53)
    assert not v["passed"] and v["inert"] == ["k5"] and v["locked"] == ["k7"]
    assert not c.editable_verdict(keys[:52], expected=53)["passed"]


def test_aggregate_fails_on_missing_or_failing_sections():
    sections = {"a": {"passed": True}, "b": {"passed": True}}
    assert c.aggregate(sections, required=("a", "b"))["passed"]
    v = c.aggregate(sections, required=("a", "b", "c"))
    assert not v["passed"] and v["missing"] == ["c"]
    v = c.aggregate({"a": {"passed": True}, "b": {"passed": False}}, required=("a", "b"))
    assert not v["passed"] and v["failed"] == ["b"]
