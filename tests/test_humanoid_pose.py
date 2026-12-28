"""Tests for the general humanoid pose solver.

The solver takes any differentiable forward-kinematics callable plus
parameter names, limits and joint names. These tests build synthetic
two-link chains in the test itself; no external asset or body model is
involved.
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.set_num_threads(1)

from tools.humanoid.character import Character
from tools.humanoid.pose import (
    Skin,
    load_goal,
    project,
    solve,
    validate_goal,
)


PARAMS = ["shoulder_angle", "elbow_bend"]
JOINTS = ["shoulder", "elbow", "wrist"]
LIMITS = {"shoulder_angle": (-1.5, 1.5), "elbow_bend": (-0.5, 2.0)}


def chain_fk(upper=30.0, fore=25.5):
    """Two-link planar chain hanging from the shoulder at the origin.

    Angles are measured from straight down. Returns a differentiable
    callable taking the two free parameters and returning joint
    positions as a torch tensor of shape (3, 3).
    """

    def fk(x):
        a1, a2 = x[0], x[1]
        elbow = torch.stack([upper * torch.sin(a1), -upper * torch.cos(a1),
                             torch.zeros_like(a1)])
        wrist = elbow + fore * torch.stack(
            [torch.sin(a1 + a2), -torch.cos(a1 + a2), torch.zeros_like(a1)])
        return torch.stack([torch.zeros(3), elbow, wrist])

    return fk


def wrist_at(upper, fore, a1, a2):
    elbow = (upper * math.sin(a1), -upper * math.cos(a1), 0.0)
    return (elbow[0] + fore * math.sin(a1 + a2),
            elbow[1] - fore * math.cos(a1 + a2), 0.0)


def goal(terms, free=None, **extra):
    data = {
        "schema": "humanoid-pose.v1",
        "name": "test-pose",
        "free": list(free if free is not None else PARAMS),
        "terms": terms,
    }
    data.update(extra)
    return data


def world(joint, position, sigma=1.0, **extra):
    term = {"type": "world_point", "joint": joint,
            "position_cm": list(position), "sigma": sigma}
    term.update(extra)
    return term


class TestSolve(unittest.TestCase):
    def test_reachable_point_is_reached_within_tolerance(self):
        target = wrist_at(30.0, 25.5, 0.6, 0.9)
        result = solve(chain_fk(), goal([world("wrist", target, sigma=1.0)]),
                       LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        self.assertEqual(len(result["terms"]), 1)
        self.assertLessEqual(result["terms"][0]["residual"], 1.0)
        self.assertTrue(result["terms"][0]["within"])
        self.assertEqual(len(result["start_losses"]), 3)
        self.assertEqual(set(result["parameters"]), set(PARAMS))

    def test_unreachable_point_is_reported_unreached_with_residual(self):
        result = solve(chain_fk(), goal([world("wrist", (200.0, 0.0, 0.0),
                                               sigma=1.0)]),
                       LIMITS, starts=2, steps=120, seed=3,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertFalse(result["reached"])
        self.assertGreater(result["terms"][0]["residual"], 100.0)
        self.assertFalse(result["terms"][0]["within"])

    def test_limits_are_never_violated(self):
        target = wrist_at(30.0, 25.5, 0.6, 0.9)
        result = solve(chain_fk(), goal([world("wrist", target, sigma=0.5)]),
                       LIMITS, starts=3, steps=200, seed=11,
                       joint_names=JOINTS, parameter_names=PARAMS)
        for name, value in result["parameters"].items():
            lo, hi = LIMITS[name]
            self.assertGreater(value, lo, name)
            self.assertLess(value, hi, name)

    def test_segment_lengths_are_unchanged_by_solving(self):
        target = wrist_at(30.0, 25.5, -0.7, 1.4)
        fk = chain_fk()
        result = solve(fk, goal([world("wrist", target, sigma=1.0)]),
                       LIMITS, starts=3, steps=200, seed=5,
                       joint_names=JOINTS, parameter_names=PARAMS)
        x = torch.tensor([result["parameters"][p] for p in PARAMS])
        with torch.no_grad():
            positions = fk(x)
        upper = float(torch.linalg.norm(positions[1] - positions[0]))
        fore = float(torch.linalg.norm(positions[2] - positions[1]))
        self.assertAlmostEqual(upper, 30.0, places=5)
        self.assertAlmostEqual(fore, 25.5, places=5)

    def test_same_seed_gives_same_result(self):
        target = wrist_at(30.0, 25.5, 0.6, 0.9)
        data = goal([world("wrist", target, sigma=1.0)])
        first = solve(chain_fk(), data, LIMITS, starts=3, steps=150, seed=42,
                      joint_names=JOINTS, parameter_names=PARAMS)
        second = solve(chain_fk(), data, LIMITS, starts=3, steps=150, seed=42,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertEqual(first["parameters"], second["parameters"])
        self.assertEqual(first["start_losses"], second["start_losses"])
        self.assertEqual(first["loss"], second["loss"])

    def test_at_limit_lists_parameters_within_three_percent(self):
        # A rest term with a target outside the limits pulls hard against
        # the upper bound; the parameter must sit within 3% of it.
        data = goal([{"type": "rest", "parameter": "elbow_bend",
                      "value": 2.0, "weight": 1.0, "sigma": 0.01}])
        result = solve(chain_fk(), data, LIMITS, starts=2, steps=400, seed=1,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertIn("elbow_bend", result["at_limit"])
        self.assertLessEqual(result["parameters"]["elbow_bend"], 2.0)

    def test_rest_pulls_toward_given_value(self):
        data = goal([
            {"type": "rest", "parameter": "shoulder_angle", "value": 0.7,
             "weight": 1.0, "sigma": 0.1},
            {"type": "rest", "parameter": "elbow_bend", "value": 0.4,
             "weight": 1.0, "sigma": 0.1},
        ])
        result = solve(chain_fk(), data, LIMITS, starts=2, steps=200, seed=2,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertAlmostEqual(result["parameters"]["shoulder_angle"], 0.7,
                               delta=0.05)
        self.assertAlmostEqual(result["parameters"]["elbow_bend"], 0.4,
                               delta=0.05)
        self.assertTrue(result["reached"], result)

    def test_rest_without_value_pulls_to_the_rest_pose(self):
        data = goal([{"type": "rest", "parameter": name, "weight": 1.0, "sigma": 0.1}
                     for name in PARAMS])
        for elbow_limits, expected in (((-0.5, 2.0), 0.0), ((0.0, 2.8), 0.0), ((0.3, 2.0), 0.3)):
            limits = dict(LIMITS, elbow_bend=elbow_limits)
            result = solve(chain_fk(), data, limits, starts=2, steps=400, seed=2,
                           joint_names=JOINTS, parameter_names=PARAMS)
            self.assertAlmostEqual(result["parameters"]["shoulder_angle"], 0.0, delta=0.05)
            self.assertAlmostEqual(result["parameters"]["elbow_bend"], expected, delta=0.05)

    def test_weak_rest_preference_reaches_a_rest_pose_that_is_a_limit(self):
        # A straight knee is both the rest pose and the end of its range.
        limits = dict(LIMITS, elbow_bend=(0.0, 2.8))
        data = goal([{"type": "direction", "segment": ["shoulder", "elbow"],
                      "direction": [math.sin(0.5), -math.cos(0.5), 0.0], "sigma_deg": 3.0},
                     {"type": "rest", "parameter": "elbow_bend", "weight": 0.05}])
        for seed in range(4):
            result = solve(chain_fk(), data, limits, starts=2, steps=200, seed=seed,
                           joint_names=JOINTS, parameter_names=PARAMS)
            self.assertLess(math.degrees(result["parameters"]["elbow_bend"]), 0.5, seed)
            self.assertGreaterEqual(result["parameters"]["elbow_bend"], 0.0)

    def test_rest_preference_does_not_decide_whether_a_goal_is_reached(self):
        target = wrist_at(30.0, 25.5, 1.3, 0.1)
        data = goal([world("wrist", target, sigma=1.0),
                     {"type": "rest", "parameter": "shoulder_angle", "weight": 0.05}])
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["terms"][0]["within"])
        self.assertFalse(result["terms"][1]["within"])
        self.assertTrue(result["reached"], result)

    def test_missed_rest_value_leaves_the_goal_unreached(self):
        data = goal([{"type": "rest", "parameter": "elbow_bend", "value": 3.0,
                      "weight": 1.0, "sigma": 0.1}])
        result = solve(chain_fk(), data, LIMITS, starts=2, steps=200, seed=2,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertFalse(result["reached"])

    def test_direction_goal_gives_the_same_pose_on_different_proportions(self):
        def aim(angle):
            return [2 * math.sin(angle), -2 * math.cos(angle), 0.0]
        data = goal([
            {"type": "direction", "segment": ["shoulder", "elbow"], "direction": aim(0.6), "sigma_deg": 2.0},
            {"type": "direction", "segment": ["elbow", "wrist"], "direction": aim(1.5), "sigma_deg": 2.0},
        ])
        for upper, fore in ((30.0, 25.5), (18.0, 24.0)):
            result = solve(chain_fk(upper, fore), data, LIMITS, starts=3, steps=300, seed=7,
                           joint_names=JOINTS, parameter_names=PARAMS)
            self.assertTrue(result["reached"], result)
            self.assertAlmostEqual(result["parameters"]["shoulder_angle"], 0.6, delta=0.04)
            self.assertAlmostEqual(result["parameters"]["elbow_bend"], 0.9, delta=0.08)

    def test_direction_residual_is_in_degrees(self):
        data = goal([{"type": "direction", "segment": ["shoulder", "elbow"],
                      "direction": [0.0, 0.0, 1.0], "sigma_deg": 2.0}])
        result = solve(chain_fk(), data, LIMITS, starts=1, steps=20, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertAlmostEqual(result["terms"][0]["residual"], 90.0, delta=0.01)
        self.assertFalse(result["reached"])

    def test_zero_direction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "direction"):
            validate_goal(goal([{"type": "direction", "segment": ["shoulder", "elbow"],
                                 "direction": [0.0, 0.0, 0.0], "sigma_deg": 2.0}]), JOINTS, PARAMS)


class TestSeparationAndInFront(unittest.TestCase):
    def _two_arms_fk(self, upper=30.0, fore=25.5):
        def fk(x):
            joints = []
            for shoulder_x, a1, a2 in ((-15.0, x[0], x[1]),
                                       (15.0, x[2], x[3])):
                shoulder = torch.tensor([shoulder_x, 140.0, 0.0])
                elbow = shoulder + torch.stack(
                    [upper * torch.sin(a1), -upper * torch.cos(a1),
                     torch.zeros_like(a1)])
                wrist = elbow + fore * torch.stack(
                    [torch.sin(a1 + a2), -torch.cos(a1 + a2),
                     torch.zeros_like(a1)])
                joints += [shoulder, elbow, wrist]
            return torch.stack(joints)

        return fk

    def test_separation_holds_crossing_segments_apart(self):
        params = ["l_shoulder", "l_elbow", "r_shoulder", "r_elbow"]
        joints = ["l_shoulder", "l_elbow", "l_wrist",
                  "r_shoulder", "r_elbow", "r_wrist"]
        limits = {p: (-1.5, 1.5) if "shoulder" in p else (-2.0, 2.0)
                  for p in params}
        # Rest targets fold both forearms across the midline.
        terms = [
            {"type": "rest", "parameter": "l_shoulder", "value": 0.6,
             "weight": 1.0},
            {"type": "rest", "parameter": "l_elbow", "value": -1.8,
             "weight": 1.0},
            {"type": "rest", "parameter": "r_shoulder", "value": -0.6,
             "weight": 1.0},
            {"type": "rest", "parameter": "r_elbow", "value": 1.8,
             "weight": 1.0},
            {"type": "separation", "segment": ["l_elbow", "l_wrist"],
             "other": ["r_elbow", "r_wrist"], "min_cm": 10.0},
        ]
        fk = self._two_arms_fk()
        result = solve(fk, goal(terms, free=params), limits,
                       starts=2, steps=250, seed=4,
                       joint_names=joints, parameter_names=params)
        x = torch.tensor([result["parameters"][p] for p in params])
        with torch.no_grad():
            positions = fk(x)
        index = {name: i for i, name in enumerate(joints)}
        a, b = positions[index["l_elbow"]], positions[index["l_wrist"]]
        c, d = positions[index["r_elbow"]], positions[index["r_wrist"]]
        self.assertGreaterEqual(_true_segment_distance(a, b, c, d), 9.0)
        sep = [t for t in result["terms"] if t["type"] == "separation"][0]
        self.assertLessEqual(sep["residual"], 1.0)

    def test_separation_against_fixed_segment(self):
        params = ["shoulder_angle", "elbow_bend"]
        terms = [
            {"type": "rest", "parameter": "shoulder_angle", "value": 0.0,
             "weight": 1.0},
            {"type": "rest", "parameter": "elbow_bend", "value": 0.0,
             "weight": 1.0},
            {"type": "separation", "segment": ["elbow", "wrist"],
             "fixed": [[-5.0, -40.0, 0.0], [-5.0, -60.0, 0.0]],
             "min_cm": 5.0},
        ]
        result = solve(chain_fk(), goal(terms), LIMITS, starts=2, steps=200,
                       seed=6, joint_names=JOINTS, parameter_names=PARAMS)
        sep = [t for t in result["terms"] if t["type"] == "separation"][0]
        self.assertLessEqual(sep["residual"], 0.5)

    def test_in_front_orders_two_joints(self):
        def fk(x):
            a1, a2 = x[0], x[1]
            elbow = torch.stack([30.0 * torch.sin(a1), -30.0 * torch.cos(a1),
                                 torch.zeros_like(a1)])
            wrist = elbow + 25.5 * torch.stack(
                [torch.sin(a1) * torch.cos(a2),
                 -torch.cos(a1) * torch.cos(a2), torch.sin(a2)])
            return torch.stack([torch.zeros(3), elbow, wrist])

        terms = [
            {"type": "rest", "parameter": "shoulder_angle", "value": 0.0,
             "weight": 1.0},
            {"type": "in_front", "nearer": "wrist", "farther": "elbow",
             "margin_cm": 10.0},
        ]
        result = solve(fk, goal(terms), LIMITS, starts=2, steps=250, seed=8,
                       joint_names=JOINTS, parameter_names=PARAMS)
        x = torch.tensor([result["parameters"][p] for p in PARAMS])
        with torch.no_grad():
            positions = fk(x)
        self.assertGreaterEqual(float(positions[2][2] - positions[1][2]), 9.5)
        term = [t for t in result["terms"] if t["type"] == "in_front"][0]
        self.assertLessEqual(term["residual"], 0.5)


class TestSegmentDistance(unittest.TestCase):
    def test_reads_the_true_distance_at_any_angle_and_length(self):
        from tools.humanoid.pose import _segment_distance

        for angle in (0.0, 0.5236, 1.5708):
            for length in (8.0, 25.0):
                for gap in (3.0, 8.0):
                    with self.subTest(angle=angle, length=length, gap=gap):
                        half = length / 2
                        a = torch.tensor([-half, 0.0, 0.0], requires_grad=True)
                        b = torch.tensor([half, 0.0, 0.0])
                        d = torch.tensor([math.cos(angle), math.sin(angle), 0.0]) * half
                        up = torch.tensor([0.0, 0.0, gap])
                        distance = _segment_distance(a, b, up - d, up + d)
                        self.assertAlmostEqual(distance.item(), gap, delta=0.25)
                        distance.backward()
                        self.assertTrue(torch.isfinite(a.grad).all())


class TestBatchedSegmentDistance(unittest.TestCase):
    def test_a_stack_of_segments_matches_one_at_a_time(self):
        from tools.humanoid.pose import _segment_distance

        points = 20 * torch.rand(4, 7, 3, generator=torch.Generator().manual_seed(1))
        each = torch.stack([_segment_distance(*points[:, i]) for i in range(7)])
        torch.testing.assert_close(_segment_distance(*points), each)


def _true_segment_distance(a, b, c, d):
    """Exact minimum distance between two segments, for test checks."""
    import numpy as np

    def closest(p1, q1, p2, q2):
        d1, d2, r = q1 - p1, q2 - p2, p1 - p2
        a_, e = d1 @ d1, d2 @ d2
        f = d2 @ r
        if a_ <= 1e-12 and e <= 1e-12:
            return float(np.linalg.norm(r))
        if a_ <= 1e-12:
            s = 0.0
            t = min(1.0, max(0.0, f / e))
        else:
            c_ = d1 @ r
            if e <= 1e-12:
                t = 0.0
                s = min(1.0, max(0.0, -c_ / a_))
            else:
                b_ = d1 @ d2
                den = a_ * e - b_ * b_
                s = min(1.0, max(0.0, (b_ * f - c_ * e) / den)) if den > 1e-12 else 0.0
                t = (b_ * s + f) / e
                if t < 0.0:
                    t = 0.0
                    s = min(1.0, max(0.0, -c_ / a_))
                elif t > 1.0:
                    t = 1.0
                    s = min(1.0, max(0.0, (b_ - c_) / a_))
        return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t)))

    return closest(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                   np.asarray(c, dtype=float), np.asarray(d, dtype=float))


def ball(radius=5.0, rings=16, columns=24):
    """Closed sphere with outward winding, in cm."""
    points = [[0.0, radius, 0.0]]
    for i in range(1, rings):
        polar = math.pi * i / rings
        for j in range(columns):
            turn = 2 * math.pi * j / columns
            points.append([radius * math.sin(polar) * math.sin(turn), radius * math.cos(polar),
                           radius * math.sin(polar) * math.cos(turn)])
    points.append([0.0, -radius, 0.0])
    at = lambda i, j: 1 + (i - 1) * columns + j % columns
    faces = []
    for j in range(columns):
        faces.append([0, at(1, j), at(1, j + 1)])
        faces.append([len(points) - 1, at(rings - 1, j + 1), at(rings - 1, j)])
        for i in range(1, rings - 1):
            faces.append([at(i, j), at(i + 1, j), at(i + 1, j + 1)])
            faces.append([at(i, j), at(i + 1, j + 1), at(i, j + 1)])
    return torch.tensor(points), torch.tensor(faces)


class TestSkinClearance(unittest.TestCase):
    """One ball is fixed at the origin; the free parameter slides another along x."""

    TERM = {"type": "skin_clearance", "region": "moving", "other": ["fixed"], "max_depth_cm": 0.2}

    def run_solve(self, target, terms=()):
        points, faces = ball()
        n = len(points)
        along = torch.tensor([1.0, 0.0, 0.0])
        skin = Skin(lambda x: torch.cat([points, points + x[0] * along]), torch.cat([faces, faces + n]),
                    {"fixed": torch.arange(2 * n) < n, "moving": torch.arange(2 * n) >= n})
        return solve(lambda x: (x[0] * along)[None], goal([world("hand", (target, 0, 0)), *terms], free=["slide"]),
                     {"slide": (0.0, 30.0)}, starts=1, steps=300, joint_names=["hand"], parameter_names=["slide"],
                     base={"slide": 8.0}, skin=skin)

    def test_overlap_is_pushed_out_and_the_missed_target_is_reported(self):
        self.assertLess(self.run_solve(7.0)["parameters"]["slide"], 7.2)
        result = self.run_solve(7.0, [self.TERM])
        self.assertGreater(result["parameters"]["slide"], 8.5)
        report = result["terms"][1]
        self.assertEqual((report["region"], report["other"]), ("moving", ["fixed"]))
        self.assertAlmostEqual(report["residual"], 10 - result["parameters"]["slide"], delta=0.2)
        self.assertFalse(result["reached"])

    def test_separate_skins_do_not_pull_or_push(self):
        result = self.run_solve(14.0, [self.TERM])
        self.assertAlmostEqual(result["parameters"]["slide"], 14.0, delta=0.05)
        self.assertEqual(result["terms"][1]["residual"], 0.0)
        self.assertTrue(result["reached"])

    def test_neighbouring_regions_of_one_surface_do_not_read_as_overlap(self):
        points, faces = ball()
        upper = points[:, 1] > 0.1
        skin = Skin(lambda x: points + x[0], faces, {"moving": upper, "fixed": ~upper})
        result = solve(lambda x: x[0].expand(1, 3), goal([world("hand", (1, 1, 1)), self.TERM], free=["slide"]),
                       {"slide": (0.0, 2.0)}, starts=1, steps=5, joint_names=["hand"], parameter_names=["slide"],
                       base={"slide": 1.0}, skin=skin)
        self.assertEqual(result["terms"][1]["residual"], 0.0)

    def test_missing_skin_and_unknown_region_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "skin"):
            solve(chain_fk(), goal([self.TERM]), LIMITS, joint_names=JOINTS, parameter_names=PARAMS)
        with self.assertRaisesRegex(ValueError, "tail"):
            self.run_solve(14.0, [{**self.TERM, "region": "tail"}])


LEG_JOINTS = ["l_hip", "l_knee", "r_hip", "r_knee", "l_hand", "r_hand"]
LEG_LIMITS = {"hip_bend": (-0.6, 0.6), "swell": (-0.5, 0.5),
              "l_x": (-30.0, 30.0), "l_y": (-20.0, 40.0), "l_z": (0.0, 60.0),
              "r_x": (-30.0, 30.0), "r_y": (-20.0, 40.0), "r_z": (0.0, 60.0)}
LEG_PARAMS = list(LEG_LIMITS)
HAND = ["l_x", "l_y", "l_z"]


def tube(x, length, hip_radius, knee_radius, rings=12, columns=24):
    """Skin around a segment from (x, 0, 0) along z, tapering from hip to knee, wound outward, with a column on top."""
    points, faces = [], []
    for i in range(rings + 1):
        radius = hip_radius + (knee_radius - hip_radius) * i / rings
        for j in range(columns):
            turn = 2 * math.pi * j / columns
            points.append([x + radius * math.sin(turn), radius * math.cos(turn), length * i / rings])
    at = lambda i, j: i * columns + j % columns
    for i in range(rings):
        for j in range(columns):
            faces.append([at(i, j), at(i + 1, j + 1), at(i, j + 1)])
            faces.append([at(i, j), at(i + 1, j), at(i + 1, j + 1)])
    return torch.tensor(points), torch.tensor(faces)


class Legs:
    """Two thighs along z, 20 cm apart, and two freely placed hands.

    "hip_bend" lifts both legs, "swell" thickens the skin without moving any joint, and a
    "sleeve" region lies 5 cm outside the left thigh.
    """

    def __init__(self, length=40.0, hip_radius=9.0, knee_radius=6.0, **held):
        self.length, self.hip_radius, self.knee_radius = length, hip_radius, knee_radius
        self.held = {name: 0.0 for name in LEG_PARAMS}
        self.held.update(held)
        parts = [tube(10.0, length, hip_radius, knee_radius), tube(-10.0, length, hip_radius, knee_radius),
                 tube(10.0, length, hip_radius + 5.0, knee_radius + 5.0)]
        count = len(parts[0][0])
        self.rest = torch.cat([points for points, _ in parts])
        self.axis = torch.tensor([10.0, -10.0, 10.0]).repeat_interleave(count)
        self.faces = torch.cat([faces + n * count for n, (_, faces) in enumerate(parts)])
        part = torch.arange(3).repeat_interleave(count)
        self.regions = {name: part == n for n, name in enumerate(("l_thigh", "r_thigh", "sleeve"))}

    def _values(self, free, x):
        return {**{name: torch.tensor(float(value)) for name, value in self.held.items()},
                **dict(zip(free, x))}

    @staticmethod
    def _lift(points, bend):
        x, y, z = points.unbind(-1)
        return torch.stack([x, y * torch.cos(bend) + z * torch.sin(bend),
                            z * torch.cos(bend) - y * torch.sin(bend)], -1)

    def joints(self, free):
        def positions(x):
            values = self._values(free, x)
            legs = torch.tensor([[10.0, 0, 0], [10.0, 0, self.length],
                                 [-10.0, 0, 0], [-10.0, 0, self.length]])
            hands = [torch.stack([values[f"{side}_{axis}"] for axis in "xyz"]) for side in "lr"]
            return torch.cat([self._lift(legs, values["hip_bend"]), torch.stack(hands)])

        return positions

    def skin(self, free):
        def vertices(x):
            values = self._values(free, x)
            axis = torch.stack([self.axis, torch.zeros_like(self.axis), self.rest[:, 2]], -1)
            points = axis + (self.rest - axis) * (1 + values["swell"])
            return self._lift(points, values["hip_bend"])

        return Skin(vertices, self.faces, self.regions)

    def target(self, fraction=0.72, offset=1.8, bend=0.0, swell=0.0):
        """Where a top-side skin_point on the left thigh lies, worked out by hand."""
        radius = (self.hip_radius + (self.knee_radius - self.hip_radius) * fraction) * (1 + swell)
        along = fraction * self.length
        up = radius + offset
        return (10.0, along * math.sin(bend) + up * math.cos(bend), along * math.cos(bend) - up * math.sin(bend))

    def solve(self, terms, free=HAND, skin=True, **extra):
        return solve(self.joints(free), goal(terms, free=free, **extra), LEG_LIMITS, starts=1, steps=400,
                     joint_names=LEG_JOINTS, parameter_names=LEG_PARAMS,
                     skin=self.skin(free) if skin else None)


def held_hand(position):
    return dict(zip(HAND, position))


def hand(result, side="l"):
    return tuple(result["parameters"][f"{side}_{axis}"] for axis in "xyz")


SKIN_POINT = {"type": "skin_point", "joint": "l_hand", "region": "l_thigh", "segment": ["l_hip", "l_knee"],
              "fraction": 0.72, "side": [0, 1, 0], "offset_cm": 1.8, "sigma": 1.0}


class TestSkinPoint(unittest.TestCase):
    def assertNear(self, got, expected, delta=0.05):
        self.assertLess(math.dist(got, expected), delta, (got, expected))

    def test_joint_rests_the_offset_above_the_skin_and_is_reported(self):
        legs = Legs()
        result = legs.solve([SKIN_POINT])
        self.assertNear(hand(result), (10.0, 6.84 + 1.8, 28.8))
        report = result["terms"][0]
        self.assertEqual(set(report), {"type", "joint", "region", "residual", "within"})
        self.assertEqual((report["type"], report["joint"], report["region"], report["within"]),
                         ("skin_point", "l_hand", "l_thigh", True))
        self.assertLess(report["residual"], 0.05)
        self.assertTrue(result["reached"])

    def test_same_goal_rests_on_thicker_and_longer_thighs(self):
        for legs, height, along in ((Legs(hip_radius=13.0, knee_radius=8.0), 9.4, 28.8),
                                    (Legs(length=50.0), 6.84, 36.0)):
            with self.subTest(length=legs.length, radius=legs.hip_radius):
                result = legs.solve([SKIN_POINT])
                self.assertNear(hand(result), (10.0, height + 1.8, along))
                self.assertTrue(result["reached"])

    def test_offset_and_fraction_move_the_target(self):
        legs = Legs()
        result = legs.solve([{**SKIN_POINT, "fraction": 0.25, "offset_cm": 4.0}])
        self.assertNear(hand(result), (10.0, 8.25 + 4.0, 10.0))

    def test_only_the_named_region_counts(self):
        legs = Legs()
        result = legs.solve([{**SKIN_POINT, "region": "sleeve"}])
        self.assertNear(hand(result), (10.0, 11.84 + 1.8, 28.8))

    def test_residual_is_the_distance_to_the_target(self):
        legs = Legs()
        x, y, z = legs.target()
        legs = Legs(**held_hand((x + 3.0, y, z)))
        result = legs.solve([SKIN_POINT], free=["hip_bend"])
        self.assertAlmostEqual(result["terms"][0]["residual"], 3.0, delta=0.05)
        self.assertFalse(result["terms"][0]["within"])
        self.assertFalse(result["reached"])

    def test_target_follows_the_posed_leg(self):
        legs = Legs()
        lifted = {"type": "direction", "segment": ["l_hip", "l_knee"],
                  "direction": [0, math.sin(0.3), math.cos(0.3)], "sigma_deg": 1.0}
        result = legs.solve([SKIN_POINT, lifted], free=["hip_bend", *HAND])
        self.assertAlmostEqual(result["parameters"]["hip_bend"], 0.3, delta=0.01)
        self.assertNear(hand(result), legs.target(bend=0.3), delta=0.1)
        self.assertTrue(result["reached"])

    def test_leg_moves_to_meet_a_held_joint(self):
        legs = Legs(**held_hand(Legs().target(bend=0.3)))
        result = legs.solve([SKIN_POINT], free=["hip_bend"])
        self.assertAlmostEqual(result["parameters"]["hip_bend"], 0.3, delta=0.01)
        self.assertTrue(result["reached"])

    def test_skin_moves_to_meet_a_held_joint(self):
        legs = Legs(**held_hand(Legs().target(swell=0.2)))
        result = legs.solve([SKIN_POINT], free=["swell"])
        self.assertAlmostEqual(result["parameters"]["swell"], 0.2, delta=0.01)
        self.assertTrue(result["reached"])

    def test_joint_and_segment_may_be_derived_points(self):
        legs = Legs()
        points = {"palm": {"segment": ["l_hip", "l_hand"], "fraction": 0.5},
                  "upper": {"segment": ["l_hip", "l_knee"], "fraction": 0.25},
                  "lower": {"segment": ["l_hip", "l_knee"], "fraction": 0.75}}
        result = legs.solve([{**SKIN_POINT, "joint": "palm", "segment": ["upper", "lower"],
                              "fraction": 0.94}], points=points)
        palm = [hip + 0.5 * (at - hip) for hip, at in zip((10.0, 0.0, 0.0), hand(result))]
        self.assertNear(palm, legs.target(), delta=0.1)

    def test_mirrored_sides_give_mirrored_results(self):
        right = {**SKIN_POINT, "joint": "r_hand", "region": "r_thigh", "segment": ["r_hip", "r_knee"],
                 "side": [-0.5, 1, 0]}
        result = Legs().solve([{**SKIN_POINT, "side": [0.5, 1, 0]}, right],
                              free=[*HAND, "r_x", "r_y", "r_z"])
        (lx, ly, lz), (rx, ry, rz) = hand(result), hand(result, "r")
        self.assertGreater(lx, 13.0)
        self.assertNear((-rx, ry, rz), (lx, ly, lz))
        self.assertTrue(result["reached"])

    def test_works_beside_a_skin_clearance_term(self):
        clearance = {"type": "skin_clearance", "region": "l_thigh", "other": ["r_thigh"], "max_depth_cm": 0.0}
        result = Legs().solve([SKIN_POINT, clearance])
        self.assertEqual([report["type"] for report in result["terms"]], ["skin_point", "skin_clearance"])
        self.assertEqual(result["terms"][1]["residual"], 0.0)
        self.assertTrue(result["reached"])

    def test_goals_without_it_never_read_the_skin(self):
        def unread(x):
            raise AssertionError("skin read by a goal without skin terms")

        target = wrist_at(30.0, 25.5, 0.6, 0.9)
        skin = Skin(unread, torch.tensor([[0, 1, 2]]), {})
        runs = [solve(chain_fk(), goal([world("wrist", target)]), LIMITS, seed=7, joint_names=JOINTS,
                      parameter_names=PARAMS, skin=given) for given in (None, skin)]
        self.assertEqual(runs[0], runs[1])

    def test_bad_terms_are_rejected(self):
        cases = (
            ({"joint": "tail"}, "unknown joint: 'tail'"),
            ({"segment": ["l_hip", "tail"]}, "unknown joint: 'tail'"),
            ({"segment": ["l_hip"]}, "segment must be"),
            ({"segment": "l_hip"}, "segment must be"),
            ({"segment": ["l_hip", "l_hip"]}, "segment ends must differ"),
            ({"fraction": -0.1}, "fraction must be from 0 to 1"),
            ({"fraction": 1.1}, "fraction must be from 0 to 1"),
            ({"side": [0, 0, 0]}, "side must not be zero"),
            ({"side": [0, 1]}, "side must be a list of 3"),
            ({"sigma": 0.0}, "sigma must be positive"),
            ({"sigma": -1.0}, "sigma must be positive"),
            ({"offset_cm": "close"}, "offset_cm must be a finite number"),
            ({"weight": 2.0}, "unknown field: weight"),
        )
        for change, message in cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                validate_goal(goal([{**SKIN_POINT, **change}], free=HAND), LEG_JOINTS, LEG_PARAMS)
        for key in set(SKIN_POINT) - {"type"}:
            term = {name: value for name, value in SKIN_POINT.items() if name != key}
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, f"missing field: {key}"):
                validate_goal(goal([term], free=HAND), LEG_JOINTS, LEG_PARAMS)

    def test_missing_skin_and_unknown_region_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "skin_point terms need the body's skin"):
            Legs().solve([SKIN_POINT], skin=False)
        with self.assertRaisesRegex(ValueError, "unknown region: 'tail'"):
            Legs().solve([{**SKIN_POINT, "region": "tail"}])

    def test_side_along_the_segment_is_rejected(self):
        for side in ([0, 0, 1], [0, 0, -2]):
            with self.subTest(side=side), self.assertRaisesRegex(ValueError, "side is parallel"):
                Legs().solve([{**SKIN_POINT, "side": side}])

    def test_direction_with_no_skin_of_the_region_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no skin"):
            Legs().solve([{**SKIN_POINT, "segment": ["r_hip", "r_knee"]}])

    def test_character_builds_a_skin_for_a_goal_with_only_skin_point_terms(self):
        spec = {"schema": "humanoid-spec.v1", "name": "legs", "girths_cm": {}, "segments_cm": {}}
        character = Character(LegsBody(Legs()), spec, {"reference_stature_m": 0.2, "muscles": []})
        report = character.solve(goal([SKIN_POINT], free=HAND), starts=1, steps=400)
        self.assertTrue(report["pose"]["reached"], report["pose"]["terms"])
        self.assertEqual(report["pose"]["terms"][0]["type"], "skin_point")
        self.assertNear([report["parameters"][name] for name in HAND], Legs().target())


class LegsBody:
    """``Legs`` behind the body interface that ``Character`` uses; metres outside the solver maps."""

    joint_names = LEG_JOINTS
    parameter_names = LEG_PARAMS

    def __init__(self, legs):
        self.legs = legs
        self.faces = legs.faces.numpy()
        shares = legs.regions.values()
        self.weights = np.stack([share.numpy() for share in shares]
                                + [np.zeros(len(legs.rest))] * 3, axis=1).astype(float)

    def fit_proportions(self, spec):
        return {"controls": {}, "fitted": {}, "unsupported": []}

    def shape_space(self, spec, controls):
        return []

    def pose(self, parameters, controls=None, rest_offset=None):
        free = list(parameters)
        x = torch.tensor([float(parameters[name]) for name in free])
        vertices = self.legs.skin(free).vertices(x).numpy() / 100
        if rest_offset is not None:
            vertices = vertices + rest_offset
        return SimpleNamespace(vertices=vertices, positions=self.legs.joints(free)(x).numpy() / 100,
                               rotations=np.broadcast_to(np.eye(3), (len(LEG_JOINTS), 3, 3)))

    def landmarks(self, posed):
        return {name: (position, np.eye(3)) for name, position in zip(LEG_JOINTS, posed.positions)}

    def region_weights(self):
        return {name: share.numpy().astype(float) for name, share in self.legs.regions.items()}

    def girth_stations(self, posed):
        return {}

    def joint_function(self, free, controls=None):
        return self.legs.joints(free)

    def skin_function(self, free, controls=None, rest_offset=None):
        return self.legs.skin(free).vertices

    def limits(self):
        return LEG_LIMITS


class TestProjection(unittest.TestCase):
    def test_projection_matches_hand_computed_pixel(self):
        camera = {"focal_px": 1000.0, "cx": 500.0, "cy": 200.0,
                  "distance_cm": 240.0, "height_cm": 100.0}
        # z = 240 - 40 = 200; u = 500 + 1000*24/200 = 620;
        # v = 200 - 1000*(130 - 100)/200 = 50.
        u, v = project(camera, torch.tensor([24.0, 130.0, 40.0]))
        self.assertAlmostEqual(float(u), 620.0)
        self.assertAlmostEqual(float(v), 50.0)

    def test_image_point_solve_reaches_pixel(self):
        camera = {"focal_px": 1000.0, "cx": 500.0, "cy": 200.0,
                  "distance_cm": 240.0, "height_cm": 100.0}
        position = wrist_at(30.0, 25.5, 0.6, 0.9)
        # Hand-computed projection of the known pose, z = 240 - 0 = 240.
        u = 500.0 + 1000.0 * position[0] / 240.0
        v = 200.0 - 1000.0 * (position[1] - 100.0) / 240.0
        terms = [{"type": "image_point", "joint": "wrist",
                  "pixel": [u, v], "sigma": 2.0}]
        result = solve(chain_fk(), goal(terms, camera=camera), LIMITS,
                       starts=3, steps=200, seed=9,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        self.assertLessEqual(result["terms"][0]["residual"], 2.0)


class TestValidation(unittest.TestCase):
    def test_valid_goal_passes(self):
        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        self.assertEqual(validate_goal(data, JOINTS, PARAMS)["name"],
                         "test-pose")

    def test_bad_goals_are_rejected_with_useful_errors(self):
        cases = {}

        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        data["schema"] = "other.v1"; cases["wrong schema"] = data

        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        data["surprise"] = 1; cases["unknown top field"] = data

        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        data["free"] = ["nope"]; cases["unknown free parameter"] = data

        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        data["free"] = ["shoulder_angle", "shoulder_angle"]
        cases["duplicate free parameter"] = data

        cases["unknown joint"] = goal([world("ankle", (1.0, 2.0, 3.0))])

        cases["missing sigma"] = goal(
            [{"type": "world_point", "joint": "wrist",
              "position_cm": [1.0, 2.0, 3.0]}])

        cases["unknown term type"] = goal(
            [{"type": "teleport", "joint": "wrist"}])

        cases["unknown term field"] = goal(
            [{"type": "world_point", "joint": "wrist",
              "position_cm": [1.0, 2.0, 3.0], "sigma": 1.0, "extra": 1}])

        cases["image point without camera"] = goal(
            [{"type": "image_point", "joint": "wrist",
              "pixel": [10.0, 20.0], "sigma": 2.0}])

        cases["rest on unknown parameter"] = goal(
            [{"type": "rest", "parameter": "hip"}])

        cases["separation with both forms"] = goal(
            [{"type": "separation", "segment": ["elbow", "wrist"],
              "other": ["shoulder", "elbow"],
              "fixed": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
              "min_cm": 5.0}])

        cases["short position"] = goal([world("wrist", (1.0, 2.0))])

        cases["free but no terms"] = goal([])

        for label, bad in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as caught:
                    validate_goal(copy.deepcopy(bad), JOINTS, PARAMS)
                self.assertTrue(str(caught.exception), label)

    def test_load_goal_reads_json_file(self):
        data = goal([world("wrist", (1.0, 2.0, 3.0))])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            loaded = load_goal(path, JOINTS, PARAMS)
        self.assertEqual(loaded["name"], "test-pose")


class TestSecondSkeleton(unittest.TestCase):
    def test_different_proportions_solve_same_goal_file_type(self):
        # Shorter upper arm and forearm than the first chain, same goal
        # shape: a world_point goal written once, solved on both.
        target = wrist_at(20.0, 15.0, 0.5, 1.0)
        data = goal([world("wrist", target, sigma=1.0)])
        limits = {"shoulder_angle": (-1.5, 1.5), "elbow_bend": (-0.5, 2.0)}
        result = solve(chain_fk(upper=20.0, fore=15.0), data, limits,
                       starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        x = torch.tensor([result["parameters"][p] for p in PARAMS])
        with torch.no_grad():
            positions = chain_fk(upper=20.0, fore=15.0)(x)
        self.assertAlmostEqual(
            float(torch.linalg.norm(positions[1] - positions[0])), 20.0,
            places=5)
        self.assertAlmostEqual(
            float(torch.linalg.norm(positions[2] - positions[1])), 15.0,
            places=5)


def _chain3_fk(upper=30.0, fore=25.5, third=20.0):
    """Three-link chain: shoulder -> elbow -> wrist -> tip, in the y-z plane of rotation.

    Angles are from straight down; the third angle is measured relative to
    the forearm direction, so the tip's z offset comes from the third
    link. Positions: (x, y, z) with z only from the third link.
    """

    def fk(x):
        a1, a2, a3 = x[0], x[1], x[2]
        elbow = torch.stack([upper * torch.sin(a1), -upper * torch.cos(a1),
                             torch.zeros_like(a1)])
        wrist = elbow + fore * torch.stack(
            [torch.sin(a1 + a2), -torch.cos(a1 + a2), torch.zeros_like(a1)])
        tip = wrist + third * torch.stack(
            [torch.sin(a1 + a2 + a3) * torch.cos(a3),
             -torch.cos(a1 + a2 + a3) * torch.cos(a3),
             torch.sin(a3)])
        return torch.stack([torch.zeros(3), elbow, wrist, tip])

    return fk


def _tip_at(upper, fore, third, a1, a2, a3):
    elbow = (upper * math.sin(a1), -upper * math.cos(a1), 0.0)
    wrist = (elbow[0] + fore * math.sin(a1 + a2),
             elbow[1] - fore * math.cos(a1 + a2), 0.0)
    return (wrist[0] + third * math.sin(a1 + a2 + a3) * math.cos(a3),
            wrist[1] - third * math.cos(a1 + a2 + a3) * math.cos(a3),
            third * math.sin(a3))


PARAMS3 = ["shoulder_angle", "elbow_bend", "wrist_bend"]
JOINTS3 = ["shoulder", "elbow", "wrist", "tip"]
LIMITS3 = {"shoulder_angle": (-1.5, 1.5), "elbow_bend": (-0.5, 2.0),
           "wrist_bend": (-1.0, 1.0)}


class TestDerivedPoints(unittest.TestCase):
    """Derived points are computed from joint positions at solve time."""

    def _mid_fk(self, x):
        positions = chain_fk()(x)
        mid = positions[1] + 0.5 * (positions[2] - positions[1])
        return torch.cat([positions, mid[None]])

    def test_segment_point_matches_hand_computed_position(self):
        # At shoulder 0.6, elbow 0.9 the elbow and wrist are known, so the
        # midpoint is hand-computable. A zero-step solve leaves the
        # parameters at the base, so the reported residual must be zero.
        elbow = (30.0 * math.sin(0.6), -30.0 * math.cos(0.6), 0.0)
        wrist = wrist_at(30.0, 25.5, 0.6, 0.9)
        mid_target = tuple(0.5 * (e + w) for e, w in zip(elbow, wrist))
        data = goal([world("mid", mid_target, sigma=1.0)],
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        result = solve(chain_fk(), data, LIMITS, starts=1, steps=0, seed=1,
                       joint_names=JOINTS, parameter_names=PARAMS,
                       base={"shoulder_angle": 0.6, "elbow_bend": 0.9})
        self.assertLessEqual(result["terms"][0]["residual"], 1e-5)
        # The same point, reached by optimisation from random starts.
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        self.assertLessEqual(result["terms"][0]["residual"], 1.0)

    def test_plane_point_matches_hand_computed_position(self):
        # Plane through shoulder (0,0,0), elbow (0,-30,0), wrist (0,-55.5,0)
        # has normal cross(elbow-shoulder, wrist-shoulder) = (0,0,0) here,
        # so use a non-degenerate plane from a three-link pose.
        # Instead: plane through shoulder, elbow, tip with a3 = 0.5.
        a1, a2, a3 = 0.3, 0.7, 0.5
        positions = _tip_at(30.0, 25.5, 20.0, a1, a2, a3)
        shoulder = (0.0, 0.0, 0.0)
        elbow = (30.0 * math.sin(a1), -30.0 * math.cos(a1), 0.0)
        normal = (
            (elbow[1] - shoulder[1]) * (positions[2] - shoulder[2])
            - (elbow[2] - shoulder[2]) * (positions[1] - shoulder[1]),
            (elbow[2] - shoulder[2]) * (positions[0] - shoulder[0])
            - (elbow[0] - shoulder[0]) * (positions[2] - shoulder[2]),
            (elbow[0] - shoulder[0]) * (positions[1] - shoulder[1])
            - (elbow[1] - shoulder[1]) * (positions[0] - shoulder[0]),
        )
        length = math.sqrt(sum(c * c for c in normal))
        unit = tuple(c / length for c in normal)
        expected = tuple(p + 4.0 * u for p, u in zip(shoulder, unit))
        data = goal([world("offset", expected, sigma=1.0)], free=PARAMS3,
                    points={"offset": {"origin": "shoulder",
                                       "plane": ["shoulder", "elbow", "tip"],
                                       "distance_cm": 4.0}})
        result = solve(_chain3_fk(), data, LIMITS3, starts=3, steps=250, seed=7,
                       joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertTrue(result["reached"], result)
        self.assertLessEqual(result["terms"][0]["residual"], 1.0)

    def test_plane_point_with_negative_distance_mirrors(self):
        # Same plane as the positive case but distance -4.0: the point
        # must land on the opposite side of the origin.
        a1, a2, a3 = 0.3, 0.7, 0.5
        positions = _tip_at(30.0, 25.5, 20.0, a1, a2, a3)
        shoulder = (0.0, 0.0, 0.0)
        elbow = (30.0 * math.sin(a1), -30.0 * math.cos(a1), 0.0)
        normal = (
            (elbow[1] - shoulder[1]) * (positions[2] - shoulder[2])
            - (elbow[2] - shoulder[2]) * (positions[1] - shoulder[1]),
            (elbow[2] - shoulder[2]) * (positions[0] - shoulder[0])
            - (elbow[0] - shoulder[0]) * (positions[2] - shoulder[2]),
            (elbow[0] - shoulder[0]) * (positions[1] - shoulder[1])
            - (elbow[1] - shoulder[1]) * (positions[0] - shoulder[0]),
        )
        length = math.sqrt(sum(c * c for c in normal))
        unit = tuple(c / length for c in normal)
        expected = tuple(p - 4.0 * u for p, u in zip(shoulder, unit))
        data = goal([world("offset", expected, sigma=1.0)], free=PARAMS3,
                    points={"offset": {"origin": "shoulder",
                                       "plane": ["shoulder", "elbow", "tip"],
                                       "distance_cm": -4.0}})
        result = solve(_chain3_fk(), data, LIMITS3, starts=3, steps=250, seed=7,
                       joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertTrue(result["reached"], result)
        self.assertLessEqual(result["terms"][0]["residual"], 1.0)

    def test_point_defined_from_an_earlier_point(self):
        # quarter is a quarter along elbow->wrist; half is midway from
        # elbow to quarter.
        elbow = (30.0 * math.sin(0.6), -30.0 * math.cos(0.6), 0.0)
        wrist = wrist_at(30.0, 25.5, 0.6, 0.9)
        quarter = tuple(e + 0.25 * (w - e) for e, w in zip(elbow, wrist))
        half = tuple(e + 0.5 * (q - e) for e, q in zip(elbow, quarter))
        data = goal([world("half", half, sigma=1.0)],
                    points={"quarter": {"segment": ["elbow", "wrist"], "fraction": 0.25},
                            "half": {"segment": ["elbow", "quarter"], "fraction": 0.5}})
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)

    def test_point_used_in_image_point_term(self):
        camera = {"focal_px": 1000.0, "cx": 500.0, "cy": 200.0,
                  "distance_cm": 240.0, "height_cm": 100.0}
        elbow = (30.0 * math.sin(0.6), -30.0 * math.cos(0.6), 0.0)
        wrist = wrist_at(30.0, 25.5, 0.6, 0.9)
        mid = tuple(0.5 * (e + w) for e, w in zip(elbow, wrist))
        u = 500.0 + 1000.0 * mid[0] / 240.0
        v = 200.0 - 1000.0 * (mid[1] - 100.0) / 240.0
        terms = [{"type": "image_point", "joint": "mid",
                  "pixel": [u, v], "sigma": 2.0}]
        data = goal(terms, camera=camera,
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=9,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        self.assertLessEqual(result["terms"][0]["residual"], 2.0)

    def test_point_used_in_separation_and_in_front_terms(self):
        # separation between a derived point pair and a fixed segment, and
        # in_front on a derived point.
        data = goal([
            {"type": "separation", "segment": ["mid", "wrist"],
             "fixed": [[-5.0, -40.0, 0.0], [-5.0, -60.0, 0.0]],
             "min_cm": 5.0},
            {"type": "in_front", "nearer": "mid", "farther": "elbow",
             "margin_cm": 0.0},
        ], points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        # Validate only: in_front on a planar chain cannot be satisfied
        # (both z are 0), but the point must be accepted in both terms.
        validate_goal(data, JOINTS, PARAMS)

    def test_point_in_separation_and_in_front_is_solved(self):
        def fk(x):
            a1, a2, a3 = x[0], x[1], x[2]
            elbow = torch.stack([30.0 * torch.sin(a1), -30.0 * torch.cos(a1),
                                 torch.zeros_like(a1)])
            wrist = elbow + 25.5 * torch.stack(
                [torch.sin(a1 + a2), -torch.cos(a1 + a2), torch.zeros_like(a1)])
            tip = wrist + 20.0 * torch.stack(
                [torch.sin(a1 + a2 + a3) * torch.cos(a3),
                 -torch.cos(a1 + a2 + a3) * torch.cos(a3),
                 torch.sin(a3)])
            return torch.stack([torch.zeros(3), elbow, wrist, tip])

        data = goal([
            {"type": "in_front", "nearer": "tip", "farther": "mid",
             "margin_cm": 5.0},
            {"type": "rest", "parameter": "shoulder_angle", "value": 0.0,
             "weight": 1.0},
        ], free=PARAMS3, points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        result = solve(fk, data, LIMITS3, starts=2, steps=250, seed=8,
                       joint_names=JOINTS3, parameter_names=PARAMS3)
        term = [t for t in result["terms"] if t["type"] == "in_front"][0]
        self.assertLessEqual(term["residual"], 0.5)

    def test_gradients_flow_through_a_derived_point(self):
        # A world_point goal on a derived point is reached, proving the
        # gradient flows through the point formula.
        elbow = (30.0 * math.sin(0.6), -30.0 * math.cos(0.6), 0.0)
        wrist = wrist_at(30.0, 25.5, 0.6, 0.9)
        mid = tuple(0.5 * (e + w) for e, w in zip(elbow, wrist))
        data = goal([world("mid", mid, sigma=1.0)],
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertTrue(result["reached"], result)
        self.assertAlmostEqual(result["parameters"]["shoulder_angle"], 0.6, delta=0.05)
        self.assertAlmostEqual(result["parameters"]["elbow_bend"], 0.9, delta=0.05)


class TestCoupledParameters(unittest.TestCase):
    GRIP_LIMITS = {"shoulder_angle": (-1.5, 1.5), "elbow_bend": (-0.5, 2.0),
                   "wrist_bend": (-1.0, 1.0)}

    def _goal(self, **extra):
        # The tip target uses wrist_bend 0.5 and elbow_bend 0.7, which
        # are not both reachable from one grip value (shares 1.0 and
        # 0.5 would need grip 0.7 and 1.0). Use a reachable target:
        # elbow 0.8 and wrist 0.4 both come from grip 0.8.
        data = goal([world("tip", _tip_at(30.0, 25.5, 20.0, 0.3, 0.8, 0.4),
                           sigma=1.0)],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        data.update(extra)
        return data

    def test_coupled_value_drives_several_parameters(self):
        from tools.humanoid.pose import body_parameters
        data = self._goal()
        self.assertEqual(body_parameters(data), ["shoulder_angle", "elbow_bend", "wrist_bend"])
        result = solve(_chain3_fk(), data, self.GRIP_LIMITS, starts=3, steps=250,
                       seed=7, joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertTrue(result["reached"], result)
        self.assertEqual(set(result["parameters"]), set(PARAMS3))
        self.assertEqual(set(result["coupled"]), {"grip"})
        self.assertAlmostEqual(
            result["parameters"]["elbow_bend"], result["coupled"]["grip"], delta=1e-6)
        self.assertAlmostEqual(
            result["parameters"]["wrist_bend"], 0.5 * result["coupled"]["grip"], delta=1e-6)

    def test_body_parameters_order(self):
        from tools.humanoid.pose import body_parameters
        # A goal where a driven parameter is also listed in free is
        # invalid; body_parameters only needs the coupled structure, so
        # use a valid goal: free names that are not coupled, in order,
        # followed by driven parameters in definition order.
        data = goal([world("tip", (0.0, 0.0, 0.0))],
                    free=["grip", "shoulder_angle"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        self.assertEqual(body_parameters(data),
                         ["shoulder_angle", "elbow_bend", "wrist_bend"])
        plain = goal([world("wrist", (0.0, 0.0, 0.0))])
        self.assertEqual(body_parameters(plain), plain["free"])

    def test_limits_narrowed_by_driven_parameter(self):
        # A driven parameter's caller limits narrow the coupled range:
        # elbow_bend limit (-0.2, 0.8) with share 1.0 narrows grip to
        # (-0.2, 0.8), inside the coupled limits (-0.5, 1.5).
        limits = dict(self.GRIP_LIMITS, elbow_bend=(-0.2, 0.8))
        data = self._goal()
        result = solve(_chain3_fk(), data, limits, starts=3, steps=200,
                       seed=7, joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertGreater(result["coupled"]["grip"], -0.2)
        self.assertLessEqual(result["coupled"]["grip"], 0.8 + 1e-6)
        self.assertGreater(result["parameters"]["elbow_bend"], -0.2)
        self.assertLessEqual(result["parameters"]["elbow_bend"], 0.8 + 1e-6)

    def test_narrowing_with_no_room_raises(self):
        # elbow_bend limit (0.5, 0.6) with share 1.0 and grip limits
        # (-0.5, 1.5) leaves room, but wrist_bend limit (1.0, 2.0) with
        # share 0.5 requires grip in (2.0, 4.0): nothing remains.
        limits = dict(self.GRIP_LIMITS, wrist_bend=(1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "coupled"):
            solve(_chain3_fk(), self._goal(), limits, starts=1, steps=5,
                  joint_names=JOINTS3, parameter_names=PARAMS3)

    def test_result_contains_real_parameters_only(self):
        from tools.humanoid.pose import body_parameters
        result = solve(_chain3_fk(), self._goal(), self.GRIP_LIMITS,
                       starts=3, steps=250, seed=7,
                       joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertEqual(list(result["parameters"]), body_parameters(self._goal()))
        self.assertNotIn("grip", result["parameters"])
        self.assertIn("grip", result["coupled"])

    def test_base_value_derived_from_driven_parameters(self):
        # base gives elbow_bend = 0.6 and wrist_bend = 0.3; both imply
        # grip = 0.6, so the first start should be at grip 0.6.
        data = goal([{"type": "rest", "parameter": "grip", "value": 0.6,
                      "weight": 1.0, "sigma": 0.1}],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        result = solve(_chain3_fk(), data, self.GRIP_LIMITS, starts=1, steps=400,
                       seed=2, joint_names=JOINTS3, parameter_names=PARAMS3,
                       base={"elbow_bend": 0.6, "wrist_bend": 0.3,
                             "shoulder_angle": 0.0})
        self.assertAlmostEqual(result["coupled"]["grip"], 0.6, delta=0.05)

    def test_rest_term_on_coupled_value(self):
        data = goal([{"type": "rest", "parameter": "grip", "value": 0.8,
                      "weight": 1.0, "sigma": 0.1}],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        result = solve(_chain3_fk(), data, self.GRIP_LIMITS, starts=2, steps=300,
                       seed=2, joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertAlmostEqual(result["coupled"]["grip"], 0.8, delta=0.05)
        self.assertAlmostEqual(result["parameters"]["elbow_bend"], 0.8, delta=0.05)
        self.assertAlmostEqual(result["parameters"]["wrist_bend"], 0.4, delta=0.05)

    def test_at_limit_may_name_coupled_value(self):
        data = goal([{"type": "rest", "parameter": "grip", "value": 5.0,
                      "weight": 1.0, "sigma": 0.01}],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        result = solve(_chain3_fk(), data, self.GRIP_LIMITS, starts=2, steps=400,
                       seed=1, joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertIn("grip", result["at_limit"])
        self.assertLessEqual(result["coupled"]["grip"], 1.5)

    def test_skin_receives_real_body_parameters(self):
        seen = []

        def vertices(x):
            seen.append(tuple(float(v.detach()) for v in x))
            return x[0].expand(len(points), 3) + points

        points, faces = ball()
        skin = Skin(vertices, faces, {"moving": torch.ones(len(points), dtype=torch.bool)})
        data = goal([{"type": "skin_clearance", "region": "moving",
                      "other": ["moving"], "max_depth_cm": 0.2}],
                    free=["grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        result = solve(lambda x: x[0].expand(1, 3), data,
                       {"elbow_bend": (-0.5, 2.0), "wrist_bend": (-1.0, 1.0)},
                       starts=1, steps=5, joint_names=["hand"],
                       parameter_names=["elbow_bend", "wrist_bend"],
                       skin=skin)
        self.assertTrue(seen)
        self.assertTrue(all(len(row) == 2 for row in seen))
        self.assertEqual(list(result["parameters"]), ["elbow_bend", "wrist_bend"])


class TestPointsAndCoupledValidation(unittest.TestCase):
    def _bad(self, data, pattern, joint_names=JOINTS, parameter_names=PARAMS):
        with self.assertRaisesRegex(ValueError, pattern):
            validate_goal(copy.deepcopy(data), joint_names, parameter_names)

    def test_point_name_equal_to_joint_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"wrist": {"segment": ["elbow", "wrist"], "fraction": 0.5}})
        self._bad(data, "points")

    def test_point_unknown_reference_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"mid": {"segment": ["elbow", "ankle"], "fraction": 0.5}})
        self._bad(data, "points")

    def test_point_forward_reference_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"half": {"segment": ["elbow", "quarter"], "fraction": 0.5},
                            "quarter": {"segment": ["elbow", "wrist"], "fraction": 0.25}})
        self._bad(data, "points")

    def test_point_fraction_out_of_range_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 1.5}})
        self._bad(data, "points")

    def test_point_zero_distance_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"offset": {"origin": "shoulder",
                                       "plane": ["shoulder", "elbow", "wrist"],
                                       "distance_cm": 0.0}})
        self._bad(data, "points")

    def test_point_unknown_field_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5,
                                    "extra": 1}})
        self._bad(data, "points")

    def test_point_wrong_kind_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    points={"mid": {"fraction": 0.5}})
        self._bad(data, "points")

    def test_term_unknown_point_rejected(self):
        data = goal([world("mid", (0.0, 0.0, 0.0))])
        self._bad(data, "mid")

    def test_coupled_name_not_in_free_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0}}})
        self._bad(data, "coupled")

    def test_coupled_driven_also_free_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "elbow_bend", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0}}})
        self._bad(data, "coupled")

    def test_coupled_driven_in_free_rejected(self):
        # Same rule, named from the driven side: a driven parameter that
        # is listed in free must be rejected even when free is otherwise
        # valid.
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "elbow_bend", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0}}})
        with self.assertRaisesRegex(ValueError, "coupled"):
            validate_goal(copy.deepcopy(data), JOINTS, PARAMS)

    def test_coupled_driven_unknown_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"hip": 1.0}}})
        self._bad(data, "coupled")

    def test_coupled_driven_twice_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip1", "grip2"],
                    coupled={"grip1": {"limits": [-0.5, 1.5],
                                       "drives": {"elbow_bend": 1.0}},
                             "grip2": {"limits": [-0.5, 1.5],
                                       "drives": {"elbow_bend": 0.5}}})
        self._bad(data, "coupled")

    def test_coupled_zero_share_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 0.0}}})
        self._bad(data, "coupled")

    def test_coupled_bad_limits_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [1.5, -0.5],
                                      "drives": {"elbow_bend": 1.0}}})
        self._bad(data, "coupled")

    def test_coupled_empty_drives_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5], "drives": {}}})
        self._bad(data, "coupled")

    def test_coupled_unknown_field_rejected(self):
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "grip"],
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0},
                                      "extra": 1}})
        self._bad(data, "coupled")

    def test_coupled_name_equal_to_parameter_rejected(self):
        # A coupled name must not collide with a real parameter name:
        # "elbow_bend" is already a parameter, so it cannot be a coupled
        # alias that also drives parameters.
        data = goal([world("wrist", (0.0, 0.0, 0.0))],
                    free=["shoulder_angle", "elbow_bend"],
                    coupled={"elbow_bend": {"limits": [-0.5, 1.5],
                                            "drives": {"elbow_bend": 1.0}}})
        self._bad(data, "coupled")

    def test_input_goal_not_mutated(self):
        data = goal([world("tip", _tip_at(30.0, 25.5, 20.0, 0.3, 0.7, 0.5))],
                    free=["shoulder_angle", "grip"],
                    points={"mid": {"segment": ["elbow", "wrist"], "fraction": 0.5}},
                    coupled={"grip": {"limits": [-0.5, 1.5],
                                      "drives": {"elbow_bend": 1.0,
                                                 "wrist_bend": 0.5}}})
        snapshot = copy.deepcopy(data)
        solve(_chain3_fk(), data, {"shoulder_angle": (-1.5, 1.5),
                                   "elbow_bend": (-0.5, 2.0),
                                   "wrist_bend": (-1.0, 1.0)},
              starts=2, steps=50, seed=3,
              joint_names=JOINTS3, parameter_names=PARAMS3)
        self.assertEqual(data, snapshot)

    def test_plain_goal_recovers_the_known_pose(self):
        target = wrist_at(30.0, 25.5, 0.6, 0.9)
        data = goal([world("wrist", target, sigma=1.0)])
        result = solve(chain_fk(), data, LIMITS, starts=3, steps=200, seed=7,
                       joint_names=JOINTS, parameter_names=PARAMS)
        self.assertEqual(set(result["parameters"]), set(PARAMS))
        self.assertAlmostEqual(result["parameters"]["shoulder_angle"], 0.6, delta=1e-4)
        self.assertAlmostEqual(result["parameters"]["elbow_bend"], 0.9, delta=1e-4)
        self.assertLess(result["loss"], 1e-6)
        self.assertEqual(len(result["start_losses"]), 3)
        self.assertNotIn("coupled", result)



class TestPoseRecipes(unittest.TestCase):
    def test_hanging_arms_match_the_turnaround(self):
        # Silhouette midlines in commander_body/turnaround.png, front and back views.
        measured = {"uparm": 32.0, "lowarm": 30.0}
        folder = Path(__file__).resolve().parents[1] / "recipes/people/poses"
        for name in ("neutral", "knee-flexion"):
            goal = json.loads((folder / f"{name}.json").read_text())
            arms = [t for t in goal["terms"] if t["type"] == "direction" and t["segment"][0][2:] in measured]
            self.assertEqual(len(arms), 4, name)
            for term in arms:
                side, bone = term["segment"][0].split("_")
                x, y, _ = term["direction"]
                angle = math.degrees(math.atan2(x if side == "l" else -x, -y))
                self.assertAlmostEqual(angle, measured[bone], delta=1.0, msg=(name, term))

    def test_stride_swings_one_arm_forward_and_one_back_beside_the_body(self):
        # The turnaround shows him standing, so it does not set the arms of a walk.
        goal = json.loads((Path(__file__).resolve().parents[1] / "recipes/people/poses/stride.json").read_text())
        swing = {}
        for term in goal["terms"]:
            if term["type"] == "direction" and term["segment"][0][2:] == "uparm":
                side = term["segment"][0][0]
                x, y, z = term["direction"]
                self.assertLess(math.degrees(math.atan2(x if side == "l" else -x, -y)), 20.0, term)
                swing[side] = math.degrees(math.atan2(z, -y))
        self.assertEqual(set(swing), {"l", "r"})
        self.assertLess(min(swing.values()), -10.0, swing)
        self.assertGreater(max(swing.values()), 10.0, swing)


if __name__ == "__main__":
    unittest.main()
