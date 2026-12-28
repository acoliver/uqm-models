from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.test_humanoid_contact import hinged_skin, hinged_tube
from tests.test_humanoid_mhr_body import TRUNK_JOINTS, tapered_trunk
from tools.humanoid import contact as contact_layer, fit as fit_layer
from tools.humanoid.character import Character
from tools.humanoid.fit import ShapePart
from tools.humanoid.measure import trunk_cut
from tools.humanoid.muscle import girth
from tools.humanoid.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]


class SyntheticBody:
    joint_names = ["root", "tip"]
    parameter_names = ["bend"]
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    weights = np.array([[1., 0.], [1., 0.], [0., 1.]])

    def __init__(self):
        self.calls = []
        self.vertices = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]])
        self.solve_controls = None
        self.skin_controls = None

    fits = 0

    def fit_proportions(self, spec):
        self.fits += 1
        return {"controls": {"fit": 0.25}, "fitted": {
            "stature": {"target_cm": 10., "achieved_cm": 9., "residual_cm": -1.},
            "upper_arm": {"target_cm": 2., "achieved_cm": 2.1, "residual_cm": .1}},
            "unsupported": ["foot"]}

    def pose(self, parameters, controls=None, rest_offset=None):
        self.calls.append((copy.deepcopy(parameters), copy.deepcopy(controls), rest_offset))
        vertices = self.vertices.copy()
        vertices[:, 0] += float(parameters.get("bend", 0)) / 100
        if rest_offset is not None:
            vertices += rest_offset
        positions = np.array([[0., 0., 0.], [float(parameters.get("bend", 0)), 10., 0.]])
        rotations = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
        return type("Pose", (), {"vertices": vertices, "positions": positions, "rotations": rotations})()

    def landmarks(self, posed):
        return {"root": (posed.positions[0] / 100, np.eye(3)),
                "tip": (posed.positions[1] / 100, np.eye(3))}

    def region_weights(self):
        return {"part_a": np.array([1., 1., 0.]), "part_b": np.array([0., 0., 1.])}

    def joint_function(self, free, pose=None, controls=None):
        import torch
        self.solve_controls = copy.deepcopy(controls)
        self.solve_parameters = list(free)
        return lambda x: torch.stack([torch.zeros(3), torch.stack([x[0], x[0] * 0 + 10., x[0] * 0])])

    def skin_function(self, free, pose=None, controls=None, rest_offset=None):
        import torch
        self.skin_controls = copy.deepcopy(controls)
        self.skin_parameters = list(free)
        return lambda x: torch.tensor(self.vertices * 100, dtype=x.dtype) + x.sum() * 0

    def limits(self):
        return {"bend": (-1., 1.)}

    def girth_stations(self, posed):
        return {}

    def shape_space(self, spec, controls):
        self.shape_controls = copy.deepcopy(controls)
        return []


class CrossingBody(SyntheticBody):
    """Three triangles: the first two cross at rest, and "bend" 1 brings the third through the first."""
    def __init__(self, third_region=0):
        super().__init__()
        upright = np.array([[0., 0., -.05], [0., 0., .05], [.01, -.01, .05]])
        self.vertices = np.vstack([[[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]], upright + [.02, .02, 0.],
                                   upright + [.06, .02, 1.]])
        self.faces = np.arange(9).reshape(3, 3)
        self.weights = np.repeat(np.eye(2)[[0, 1, third_region]], 3, axis=0)

    def region_weights(self):
        return {"part_a": self.weights[:, 0], "part_b": self.weights[:, 1]}

    def pose(self, parameters, controls=None, rest_offset=None):
        posed = super().pose({}, controls, rest_offset)
        posed.vertices[6:, 2] -= parameters.get("bend", 0.)
        return posed


class HingeBody(SyntheticBody):
    """One tube that folds at its middle; "bend" is in degrees."""
    def __init__(self):
        super().__init__()
        self.vertices, self.faces = hinged_tube()
        upper = (self.vertices[:, 2] > 0).astype(float)
        self.weights = np.c_[1 - upper, upper]

    def region_weights(self):
        return {"part_a": self.weights[:, 0], "part_b": self.weights[:, 1]}

    def pose(self, parameters, controls=None, rest_offset=None):
        posed = super().pose({}, controls, rest_offset)
        posed.vertices = hinged_skin(posed.vertices, np.radians(parameters.get("bend", 0.)))
        return posed


class TubeBody(SyntheticBody):
    """Two upright tubes of 5 cm radius, one per side, each a region with a tape station at mid height."""
    def __init__(self):
        super().__init__()
        angle = np.arange(24) * 2 * np.pi / 24
        ring = np.stack([np.cos(angle), np.zeros(24), np.sin(angle)], axis=1)
        self.radial = np.vstack([ring] * 4)
        self.vertices = self.radial * .05
        self.vertices[24:48, 1] += .2
        self.vertices[72:, 1] += .2
        self.vertices[48:, 0] += .5
        i, j = np.arange(24), (np.arange(24) + 1) % 24
        side = np.vstack([np.c_[i, j, i + 24], np.c_[j, j + 24, i + 24]])
        self.faces = np.vstack([side, side + 48]).astype(np.int64)
        self.weights = np.repeat(np.eye(2), 48, axis=0)

    def region_weights(self):
        return {"l_arm": self.weights[:, 0], "r_arm": self.weights[:, 1]}

    def girth_stations(self, posed):
        up = np.array([0., 1., 0.])
        return {name: {"center": np.array([x, y, 0.]), "normal": up, "region": name[:2] + "arm", "minimum_weight": .5}
                for name, x, y in (("l_biceps", 0., .1), ("r_biceps", .5, .1), ("l_wrist", 0., .01), ("r_wrist", .5, .01))}


class TrunkBody(SyntheticBody):
    """The tapered trunk with its arm tubes."""
    def __init__(self):
        super().__init__()
        self.vertices, self.faces, self.regions = tapered_trunk()
        self.weights = np.c_[self.regions["torso"], 1 - self.regions["torso"]]

    def region_weights(self):
        return self.regions


class TubeMuscles:
    """One muscle per side that thickens its whole tube, plus one with no station."""
    def __init__(self, body):
        self.body = body
        self.muscles = {name: SimpleNamespace(data={"stations": stations, "size_bounds_cm": [0., 8.]}) for name, stations in
                        (("l_biceps", ["l_biceps"]), ("r_biceps", ["r_biceps"]), ("trapezius", ["upper_back"]))}
        self.landmarks_rest = {}

    def offsets(self, sizes, landmarks=None):
        grow = self.body.weights @ np.array([sizes.get("l_biceps", 0.), sizes.get("r_biceps", 0.)]) / 100
        return self.body.radial * grow[:, None]

    followers = frozenset()

    def follow(self, sizes):
        return dict(sizes)

    def posed_offsets(self, sizes, landmarks, pose_vertices):
        return self.offsets(sizes, landmarks)


class ShoulderMuscles:
    """Per side, a biceps that sizes the upper arm and two deltoid heads under the shoulder joint.

    Only the thickest muscle shows at a vertex, as with outlines, and half of the biceps reaches the shoulder.
    """
    followers = frozenset()

    def __init__(self, body):
        arms = np.stack([body.regions["l_upper_arm"], body.regions["r_upper_arm"]])
        height = body.vertices[:, 1]
        self.outward = np.zeros_like(body.vertices)
        for arm, centre in zip(arms, (.25, -.25)):
            self.outward += arm[:, None] * np.c_[body.vertices[:, 0] - centre, 0 * height, body.vertices[:, 2]] / .04
        self.fields, self.muscles = {}, {}
        for arm, side in zip(arms, "lr"):
            for name, station, field in (("biceps", side + "_biceps", np.where(height < 1.4, 1., .5)),
                                         ("deltoid_anterior", "deltoid_reach", 1. * (height >= 1.4)),
                                         ("deltoid_lateral", "deltoid_reach", 1. * (height >= 1.4))):
                self.fields[side + "_" + name] = arm * field
                self.muscles[side + "_" + name] = SimpleNamespace(data={"stations": [station], "size_bounds_cm": [0., 6.]})
        self.landmarks_rest = {name: (np.array(position), np.eye(3)) for name, position in TRUNK_JOINTS.items()}

    def follow(self, sizes):
        return dict(sizes)

    def offsets(self, sizes, landmarks=None):
        thickness = np.max([sizes.get(name, 0.) * field for name, field in self.fields.items()], axis=0) / 100
        return self.outward * thickness[:, None]


class UnevenShoulderBody(TrunkBody):
    """The trunk with a right arm a little thicker than the left, and a tape station round each upper arm."""
    def __init__(self):
        super().__init__()
        right = self.regions["r_upper_arm"] > .5
        self.vertices[right, 0] = -.25 + 1.01 * (self.vertices[right, 0] + .25)
        self.vertices[right, 2] *= 1.01

    def girth_stations(self, posed):
        return {side + "_biceps": {"center": np.array([x, 1.2, 0.]), "normal": np.array([0., 1., 0.]),
                                   "region": side + "_upper_arm", "minimum_weight": .5}
                for side, x in (("l", .25), ("r", -.25))}


def fitted_shoulders():
    """A fit whose arm girth error is far larger than its reach error, as on the shipped bodies."""
    body = UnevenShoulderBody()
    spec = {**SPEC, "girths_cm": {"biceps": {"value": 37.7, "low": 36, "high": 39, "source": "inferred"}},
            "breadths_cm": {"deltoid_reach": {"value": 11.2, "low": 10, "high": 12, "source": "inferred"}}}
    with patch("tools.humanoid.character.bind", return_value=ShoulderMuscles(body)):
        return Character(body, spec, TABLE)


SPEC = {"schema": "humanoid-spec.v1", "name": "test", "stature_cm": {"value": 10, "low": 9, "high": 11, "source": "observed"}, "sex": "x", "segments_cm": {}, "girths_cm": {}, "references": []}
TABLE = {"reference_stature_m": .1, "muscles": []}
GOAL = {"schema": "humanoid-pose.v1", "name": "goal", "free": ["bend"], "terms": [{"type": "world_point", "joint": "tip", "position_cm": [0, 10, 0], "sigma": .1}, {"type": "skin_clearance", "region": "part_a", "other": ["part_b"], "max_depth_cm": 1.0}]}


class TestCharacter(unittest.TestCase):
    def setUp(self):
        self.body = SyntheticBody()
        self.character = Character(self.body, SPEC, TABLE)

    def test_fits_and_reuses_controls_in_solve_and_pose_without_mutating_inputs(self):
        spec, goal = copy.deepcopy(SPEC), copy.deepcopy(GOAL)
        body = SyntheticBody()
        character = Character(body, spec, TABLE)
        solved = character.solve(goal, starts=1, steps=2)
        character.pose(solved["parameters"])
        self.assertEqual(body.solve_controls, {"fit": .25})
        self.assertEqual(body.skin_controls, {"fit": .25})
        self.assertEqual(body.calls[-1][1], {"fit": .25})
        self.assertEqual(spec, SPEC)
        self.assertEqual(goal, GOAL)

    def test_pose_passes_rest_space_metre_offset_to_body_and_keeps_solver_units_in_cm(self):
        posed = self.character.pose({"bend": 75.0})
        self.assertEqual(self.body.calls[-1][1], {"fit": .25})
        self.assertEqual(self.body.calls[-1][2].shape, self.body.vertices.shape)
        self.assertAlmostEqual(float(posed.positions[1, 0]), 75.0)
        self.assertAlmostEqual(float(posed.vertices[1, 0]), .85)

    def test_shapes_start_on_the_fitted_proportions_and_a_body_without_any_reports_none(self):
        self.assertEqual(self.body.shape_controls, {"fit": .25})
        self.assertEqual(self.character.pose({}).report["measurements"]["identity"], [])

    def test_coupled_goal_gives_the_body_its_driven_parameters(self):
        goal = {**copy.deepcopy(GOAL), "free": ["curl"],
                "coupled": {"curl": {"limits": [-1., 1.], "drives": {"bend": .5}}}}
        report = self.character.solve(goal, starts=1, steps=2)
        self.assertEqual(self.body.solve_parameters, ["bend"])
        self.assertEqual(self.body.skin_parameters, ["bend"])
        self.assertEqual(set(report["parameters"]), {"bend"})

    def test_solver_report_keeps_term_residuals_and_parameter_limits(self):
        report = self.character.solve(GOAL, starts=1, steps=2)
        self.assertIn("terms", report["pose"])
        self.assertIn("reached", report["pose"])
        self.assertIn("at_limit", report["pose"])

    def test_rest_crossings_are_excluded(self):
        body = CrossingBody()
        character = Character(body, SPEC, TABLE)
        self.assertEqual(set(character._rest_crossings), {(0, 1)})
        report = character.pose({}).report
        self.assertEqual(report["crossings"], {"before_contact": {}, "after_contact": {}})
        self.assertTrue(report["accepted"])

    def test_new_crossing_rejects_pose_and_names_its_regions(self):
        for region, key in ((0, "part_a|part_a"), (1, "part_a|part_b")):
            with self.subTest(key):
                report = Character(CrossingBody(region), SPEC, TABLE).pose({"bend": 1.}).report
                self.assertEqual(report["crossings"]["after_contact"], {key: 1})
                self.assertFalse(report["accepted"])

    def test_unreached_goal_and_unsettled_contact_and_remaining_crossings_reject(self):
        self.assertFalse(self.character.pose({}, pose_report={"reached": False}).report["accepted"])
        with patch("tools.humanoid.character.contact_layer.resolve_bend",
                   return_value=(self.body.vertices.copy(), {"settled": False})):
            self.assertFalse(self.character.pose({}, contact=True).report["accepted"])
        body = CrossingBody()
        with patch("tools.humanoid.character.contact_layer.resolve_bend",
                   return_value=(body.pose({"bend": 1.}).vertices, {"settled": True})):
            crossing = Character(body, SPEC, TABLE).pose({"bend": 1.}, contact=True).report
        self.assertFalse(crossing["accepted"])

    def test_faces_that_contact_folds_or_turns_over_reject(self):
        clean = {"settled": True, "folded_faces": 0, "solver_fault_faces": 0, "skinned_turned_faces_left": 2}
        for fault, accepted in (({}, True), ({"folded_faces": 1}, False), ({"solver_fault_faces": 1}, False)):
            with self.subTest(fault), patch("tools.humanoid.character.contact_layer.resolve_bend",
                                            return_value=(self.body.vertices.copy(), {**clean, **fault})):
                self.assertEqual(self.character.pose({}, contact=True).report["accepted"], accepted)


class TestCreaseContact(unittest.TestCase):
    def setUp(self):
        self.body = HingeBody()
        self.character = Character(self.body, SPEC, TABLE)

    def test_contact_clears_a_folded_crease_and_accepts_the_pose(self):
        plain = self.character.pose({"bend": 75.})
        self.assertGreater(sum(plain.report["crossings"]["after_contact"].values()), 0)
        self.assertFalse(plain.report["accepted"])
        solved = self.character.pose({"bend": 75.}, contact=True)
        self.assertGreater(sum(solved.report["crossings"]["before_contact"].values()), 0)
        self.assertEqual(solved.report["crossings"]["after_contact"], {})
        self.assertTrue(solved.report["contact"]["settled"])
        self.assertTrue(solved.report["accepted"])
        far = np.abs(self.body.vertices[:, 2]) > .75
        np.testing.assert_array_equal(solved.vertices[far], plain.vertices[far])
        self.assertGreater(solved.report["contact"]["max_displacement_m"], 0.)
        for key in ("p95_displacement_m", "inverted_faces_away_from_crease", "volume_change", "new_crossing_pairs"):
            self.assertIn(key, solved.report["contact"])

    def test_open_pose_is_left_exactly_alone(self):
        plain = self.character.pose({"bend": 10.})
        solved = self.character.pose({"bend": 10.}, contact=True)
        np.testing.assert_array_equal(solved.vertices, plain.vertices)
        self.assertTrue(solved.report["accepted"])


class TestGirths(unittest.TestCase):
    def character(self, breadths=None, **girths):
        body = TubeBody()
        spec = {**SPEC, "girths_cm": {name: {"value": v, "low": v - 1, "high": v + 1, "source": "observed"}
                                      for name, v in girths.items()}}
        if breadths:
            spec["breadths_cm"] = breadths
        with patch("tools.humanoid.character.bind", return_value=TubeMuscles(body)):
            return Character(body, spec, TABLE)

    def test_measures_spec_girths_on_both_sides(self):
        girths = self.character(wrist=40).pose({}).report["measurements"]["girths"]
        self.assertEqual(set(girths), {"l_wrist", "r_wrist"})
        for row in girths.values():
            self.assertAlmostEqual(row["achieved_cm"], 2 * np.pi * 5, delta=.2)
            self.assertEqual(row["target_cm"], 40)
            self.assertFalse(row["within"])

    def test_fit_reaches_girths_that_muscles_can_change(self):
        character = self.character(biceps=40)
        for name, row in character.pose({}).report["measurements"]["girths"].items():
            self.assertAlmostEqual(row["achieved_cm"], 40, delta=.01, msg=name)
            self.assertTrue(row["within"], name)
            self.assertTrue(row["muscles"], name)

    def test_girth_without_a_muscle_is_measured_but_not_fitted(self):
        character = self.character(biceps=40, wrist=17)
        self.assertEqual(character.muscle_sizes["trapezius"], 0.)
        row = character.pose({}).report["measurements"]["girths"]["l_wrist"]
        self.assertFalse(row["muscles"])
        self.assertFalse(row["within"])

    def test_girth_without_a_station_is_reported_unsupported(self):
        measurements = self.character(calf=41).pose({}).report["measurements"]
        self.assertEqual(measurements["unsupported_girths"], ["calf"])
        self.assertEqual(measurements["girths"], {})


    def test_breadths_are_reported_and_fitted_with_girths(self):
        character = self.character(breadths={"back_width": {"value": 39.6, "low": 37.4, "high": 41., "source": "inferred"}},
                                   biceps=40)
        measurements = character.pose({}).report["measurements"]
        self.assertIn("back_width", measurements["breadths"])
        row = measurements["breadths"]["back_width"]
        self.assertEqual(row["target_cm"], 39.6)
        self.assertAlmostEqual(row["residual_cm"], row["achieved_cm"] - row["target_cm"])
        self.assertIn("within", row)

    def test_back_width_is_the_trunk_without_the_arms_at_065_of_the_way_to_the_shoulders(self):
        landmarks = {name: (np.array(position), np.eye(3)) for name, position in TRUNK_JOINTS.items()}
        muscles = SimpleNamespace(muscles={}, followers=frozenset(), follow=dict, landmarks_rest=landmarks,
                                  offsets=lambda sizes, landmarks=None: 0.)
        spec = {**SPEC, "breadths_cm": {"back_width": {"value": 34.5, "low": 33, "high": 36, "source": "inferred"}}}
        with patch("tools.humanoid.character.bind", return_value=muscles):
            character = Character(TrunkBody(), spec, TABLE)
        self.assertAlmostEqual(character.breadths["back_width"]["achieved_cm"], 34.5, places=6)

    def test_specs_without_breadths_report_none(self):
        character = self.character(biceps=40)
        self.assertEqual(character.girths["l_biceps"]["target_cm"], 40)
        self.assertEqual(character.breadths, {})

    def test_spec_muscle_sizes_are_applied_to_both_sides_and_kept_by_the_fit(self):
        body = TubeBody()
        spec = {**SPEC, "girths_cm": {"biceps": {"value": 45, "low": 44, "high": 46, "source": "observed"}},
                "muscle_sizes_cm": {"biceps": {"value": 1.3, "low": 0.5, "high": 2.5, "source": "inferred"}}}
        with patch("tools.humanoid.character.bind", return_value=TubeMuscles(body)):
            character = Character(body, spec, TABLE)
        self.assertEqual(character.muscle_sizes["l_biceps"], 1.3)
        self.assertEqual(character.muscle_sizes["r_biceps"], 1.3)
        self.assertEqual(character.conflicts, ["girths_cm.l_biceps", "girths_cm.r_biceps"])

    def test_sizes_passed_in_stay_as_given(self):
        body = TubeBody()
        spec = {**SPEC, "girths_cm": {"biceps": {"value": 45, "low": 44, "high": 46, "source": "observed"}}}
        with patch("tools.humanoid.character.bind", return_value=TubeMuscles(body)):
            character = Character(body, spec, TABLE, muscle_sizes={"trapezius": 1.5, "l_biceps": .2})
        self.assertEqual((character.muscle_sizes["trapezius"], character.muscle_sizes["l_biceps"]), (1.5, .2))
        self.assertTrue(character.girths["r_biceps"]["within"])

    def test_spec_muscle_sizes_reject_unknown_names(self):
        body = TubeBody()
        spec = {**SPEC, "muscle_sizes_cm": {"unknown_muscle": {"value": 1.0, "low": 0.5, "high": 2.0, "source": "inferred"}}}
        with patch("tools.humanoid.character.bind", return_value=TubeMuscles(body)):
            with self.assertRaises(KeyError):
                Character(body, spec, TABLE)


class TestBreadthFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.character = fitted_shoulders()

    def test_a_small_muscle_that_a_neighbour_could_hide_still_reaches_its_breadth(self):
        for side in "lr":
            with self.subTest(side):
                self.assertAlmostEqual(self.character.breadths[side + "_deltoid_reach"]["achieved_cm"], 11.2, delta=.1)
                self.assertAlmostEqual(self.character.girths[side + "_biceps"]["achieved_cm"], 37.7, delta=.3)
                for head in ("anterior", "lateral"):
                    self.assertGreater(self.character.muscle_sizes[side + "_deltoid_" + head], .5)

    def test_left_and_right_muscles_get_the_same_size(self):
        sizes = self.character.muscle_sizes
        for name in ("biceps", "deltoid_anterior", "deltoid_lateral"):
            with self.subTest(name):
                self.assertEqual(sizes["l_" + name], sizes["r_" + name])

    def test_a_fit_gives_the_same_sizes_under_every_hash_seed(self):
        script = ("import json; from tests.test_humanoid_character import fitted_shoulders; "
                  "print(json.dumps(fitted_shoulders().muscle_sizes))")
        runs = {}
        for seed in range(4):
            environment = {**os.environ, "PYTHONHASHSEED": str(seed), "OMP_NUM_THREADS": "1"}
            done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=environment,
                                  capture_output=True, text=True, check=True)
            runs[seed] = json.loads(done.stdout.splitlines()[-1])
        for seed, sizes in runs.items():
            with self.subTest(seed=seed):
                self.assertEqual(sizes, runs[0])


class JointBody(TrunkBody):
    """The tapered trunk with one shape that widens and deepens it, and stature that the shape disturbs."""
    def __init__(self):
        super().__init__()
        self.identity = np.zeros(1)
        self.base = self.vertices.copy()

    def shape_space(self, spec, controls):
        self.identity[:] = 0
        return [ShapePart(np.array([0]), np.zeros(1), 3., 1.4, lambda section, name: True)]

    def fit_proportions(self, spec):
        return {"controls": {"height": 1 / (1 + .01 * float(self.identity[0]))}, "fitted": {}, "unsupported": []}

    def pose(self, parameters, controls=None, rest_offset=None):
        vertices = self.base.copy()
        torso = self.regions["torso"] > .5
        vertices[torso] *= [1 + .05 * self.identity[0], 1, 1 + .05 * self.identity[0]]
        vertices[:, 1] *= (1 + .01 * self.identity[0]) * (controls or {}).get("height", 1.)
        if rest_offset is not None:
            vertices = vertices + rest_offset
        positions = np.array(list(TRUNK_JOINTS.values()))
        return SimpleNamespace(vertices=vertices, positions=positions, rotations=np.broadcast_to(np.eye(3), (4, 3, 3)))

    def landmarks(self, posed):
        return {name: (position, np.eye(3)) for name, position in zip(TRUNK_JOINTS, posed.positions)}

    def girth_stations(self, posed):
        def station(x, y, region):
            return {"center": np.array([x, y, 0.]), "normal": np.array([0., 1., 0.]), "region": region,
                    "minimum_weight": .5}
        return {"chest": station(0., 1.375, "torso"), "bust": station(0., 1.36, "torso"),
                "l_biceps": station(.25, 1.2, "l_upper_arm"), "r_biceps": station(-.25, 1.2, "r_upper_arm")}

    def trunk_width(self, posed):
        faces = self.faces
        edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        cut = trunk_cut(posed.vertices, edges, self.regions["torso"], self.landmarks(posed), .55)
        return {"ribs": float(100 * np.ptp(cut[:, 0]))}


class JointMuscles:
    """A pectoral that stands out of the front of the chest, a back muscle no girth can tell from it, and a biceps."""
    followers = frozenset()

    def __init__(self, vertices, regions, marks):
        self.landmarks_rest = marks
        height = np.clip(1 - np.abs(vertices[:, 1] - 1.375) / .07, 0, 1)
        front, back = (np.clip(sign * vertices[:, 2] / .08, 0, 1) for sign in (1, -1))
        torso = regions["torso"]
        self.fields, self.muscles = {}, {}
        for side, sign, centre in (("l", 1, .25), ("r", -1, -.25)):
            half = (sign * vertices[:, 0] > 0) * torso * height
            arm = regions[side + "_upper_arm"]
            outward = np.c_[vertices[:, 0] - centre, np.zeros(len(vertices)), vertices[:, 2]] / .04
            for name, field, region, stations in (
                    ("pectoral", np.c_[0 * front, 0 * front, half * front], "torso", ["chest"]),
                    ("rear", np.c_[0 * back, 0 * back, -half * back], "torso", []),
                    ("biceps", outward * arm[:, None], side + "_upper_arm", [side + "_biceps"])):
                self.fields[side + "_" + name] = field
                self.muscles[side + "_" + name] = SimpleNamespace(
                    data={"stations": stations, "size_bounds_cm": [0., 4. if region == "torso" else 6.]},
                    region=region, regions=(region,))

    def follow(self, sizes):
        return dict(sizes)

    def offsets(self, sizes, landmarks=None):
        return sum(sizes.get(name, 0.) * field for name, field in self.fields.items()) / 100

    def posed_offsets(self, sizes, landmarks, pose_vertices):
        return self.offsets(sizes)


def target(value, half):
    return {"value": value, "low": value - half, "high": value + half, "source": "inferred"}


def joint_character(girths, sex="x", stature=178, table=TABLE, body=None, **sections):
    spec = {**SPEC, "sex": sex, "stature_cm": target(stature, 4), "girths_cm": girths, **sections}
    build = lambda vertices, faces, regions, marks, table: JointMuscles(vertices, regions, marks)
    with patch("tools.humanoid.character.bind", side_effect=build):
        return Character(body or JointBody(), spec, table)


def joint_measures(shape, sizes):
    """What a JointBody of known shape and muscle sizes measures."""
    body = JointBody()
    body.identity[0] = shape
    posed = body.pose({}, body.fit_proportions(SPEC)["controls"])
    muscles = JointMuscles(posed.vertices, body.regions, body.landmarks(posed))
    grown = SimpleNamespace(vertices=posed.vertices + muscles.offsets(sizes), positions=posed.positions,
                            rotations=posed.rotations)
    stations = body.girth_stations(grown)
    cuts = {name: girth(grown.vertices, body.faces, stations[name], body.regions[stations[name]["region"]])
            for name in ("chest", "l_biceps")}
    return {**cuts, "width": body.trunk_width(grown)["ribs"]}


class TestJointFit(unittest.TestCase):
    def test_recovers_a_known_trunk_size_and_muscle_sizes(self):
        sizes = {side + "_" + name: value for side in "lr" for name, value in
                 (("pectoral", 1.6), ("rear", 1.0), ("biceps", 1.5))}
        truth = joint_measures(-1.2, sizes)
        character = joint_character({"chest": target(truth["chest"], .2), "biceps": target(truth["l_biceps"], .2)},
                                    trunk_width_cm={"ribs": target(truth["width"], .2)},
                                    muscle_sizes_cm={"rear": target(1.0, .1)})
        self.assertAlmostEqual(character.body.identity[0], -1.2, delta=.05)
        for name, value in sizes.items():
            self.assertAlmostEqual(character.muscle_sizes[name], value, delta=.1, msg=name)

    def test_chest_target_moves_the_pectoral_in_proportion(self):
        base = joint_measures(-1., {})["chest"]
        pectoral = [joint_character({"chest": target(base + extra, 5), "biceps": target(34, 2)}, sex="male")
                    .muscle_sizes["l_pectoral"] for extra in (2, 4, 6, 8)]
        steps = np.diff(pectoral)
        self.assertGreater(steps.min(), .02, pectoral)
        self.assertLess(steps.max(), 2 * steps.mean() + .05, pectoral)

    def test_strong_limbs_give_larger_trunk_muscles_for_the_same_trunk_targets(self):
        chest = {"chest": target(joint_measures(-1., {})["chest"] + 4, 5)}
        weak, strong = (joint_character({**chest, "biceps": target(value, 1)}, sex="male") for value in (29, 40))
        for name in ("l_pectoral", "l_rear"):
            self.assertGreater(strong.muscle_sizes[name], weak.muscle_sizes[name] + .2, name)
        self.assertGreater(strong.muscularity, weak.muscularity + .1)

    def test_only_muscles_without_a_breadth_target_lean_towards_the_muscularity(self):
        muscle = lambda region, *stations: SimpleNamespace(
            data={"chart": "trunk", "stations": list(stations), "size_bounds_cm": [0., 4.]}, region=region)
        layer = SimpleNamespace(followers=frozenset(), follow=dict, muscles={
            "l_biceps": muscle("l_upper_arm", "l_biceps"), "l_back": muscle("torso", "back_width"),
            "l_chest": muscle("torso", "chest"), "l_belly": muscle("torso")})
        figure = SimpleNamespace(muscles=layer, stations={"l_biceps": {"region": "l_upper_arm"}, "chest": {"region": "torso"}})
        row = lambda section, name: fit_layer._Row(section, name, 40., 38., 42., 1.)
        girths = [row("girths", "l_biceps"), row("girths", "chest")]
        # A chest girth cannot tell ribcage from muscle, so it does not free the chest muscle.
        for rows, leaning in ((girths, {"l_back", "l_chest", "l_belly"}),
                              (girths + [row("breadths", "back_width")], {"l_chest", "l_belly"})):
            with self.subTest(leaning=sorted(leaning)):
                muscles = fit_layer._Muscles(figure, rows, {})
                self.assertEqual(set(muscles.names), set(layer.muscles))
                self.assertEqual(set(muscles.spreads) - {"l_biceps"}, leaning)

    def test_stature_sets_how_much_of_a_chest_is_bare_trunk(self):
        girths = {"chest": target(105, 5), "biceps": target(34, 2)}
        short, tall = (joint_character(girths, sex="male", stature=stature) for stature in (162, 192))
        self.assertGreater(tall.bare_trunk["chest_girth"]["achieved_cm"],
                           short.bare_trunk["chest_girth"]["achieved_cm"] + 1.)
        self.assertLess(tall.muscle_sizes["l_pectoral"], short.muscle_sizes["l_pectoral"])
        self.assertGreater(tall.bare_trunk["chest_girth"]["prior_cm"], short.bare_trunk["chest_girth"]["prior_cm"])

    def test_given_sizes_stay_and_the_shape_makes_room_for_them(self):
        girths = {"chest": target(joint_measures(0., {})["chest"], .5)}
        free = joint_character(girths)
        given = joint_character(girths, muscle_sizes_cm={"pectoral": target(3., .1)})
        self.assertEqual((given.muscle_sizes["l_pectoral"], given.muscle_sizes["r_pectoral"]), (3., 3.))
        self.assertLess(given.body.identity[0], free.body.identity[0] - .1)
        self.assertTrue(given.girths["chest"]["within"], given.girths["chest"])

    def test_report_names_sizes_on_bounds_and_targets_that_cannot_be_met(self):
        character = joint_character({"biceps": target(90, 1)})
        report = character.pose({}).report["measurements"]
        row = report["girths"]["l_biceps"]
        self.assertGreater(abs(row["residual_cm"]), 20)
        self.assertAlmostEqual(row["residual_cm"], row["achieved_cm"] - row["target_cm"])
        self.assertEqual(report["on_bounds"]["l_biceps"], "upper")
        self.assertEqual(report["on_bounds"]["r_biceps"], "upper")
        self.assertEqual(report["conflicts"], ["girths_cm.l_biceps", "girths_cm.r_biceps"])
        self.assertEqual(report["muscularity"], character.muscularity)
        self.assertEqual(report["bare_trunk"], {})

    def test_report_keeps_target_rows_for_the_trunk_and_the_bare_trunk(self):
        character = joint_character({"biceps": target(34, 2)}, sex="female",
                                    trunk_width_cm={"ribs": target(30, 1)})
        report = character.pose({}).report["measurements"]
        row = report["trunk_width"]["ribs"]
        self.assertEqual(set(row), {"target_cm", "achieved_cm", "residual_cm", "within"})
        self.assertTrue(row["within"], row)
        self.assertEqual(set(report["bare_trunk"]), {"chest_girth", "chest_depth"})
        for name, bare in report["bare_trunk"].items():
            self.assertEqual(set(bare), {"achieved_cm", "prior_cm", "sd_cm"}, name)

    def test_proportions_are_fitted_to_the_final_shape(self):
        target_width = joint_measures(-2., {})["width"]
        character = joint_character({}, trunk_width_cm={"ribs": target(target_width, .2)})
        self.assertAlmostEqual(character.body.identity[0], -2., delta=.1)
        self.assertAlmostEqual(character.controls["height"], 1 / (1 + .01 * character.body.identity[0]), delta=2e-3)


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestMHRCharacter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        cls.body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        cls.spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        cls.table = json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text())
        cls.goal = json.loads((ROOT / "recipes/people/poses/neutral.json").read_text())

    def test_real_neutral_pose_reports_all_layers_without_contact_solve(self):
        character = Character(self.body, self.spec, self.table)
        result = character.solve(self.goal, starts=4, steps=200)
        self.assertIn("accepted", result)
        self.assertIn("stature", result["measurements"])
        self.assertTrue(result["pose"]["terms"])
        posed = character.pose(result["parameters"], pose_report={

            "reached": result["pose"]["reached"],
            "terms": result["pose"]["terms"],
            "at_limit": result["pose"]["at_limit"]})
        self.assertEqual(posed.vertices.shape, (len(self.body.weights), 3))
        print("REAL_NEUTRAL_REPORT=" + json.dumps(result, sort_keys=True))

    def test_commander_fitted_neck_is_within_target_range(self):
        character = Character(self.body, self.spec, self.table)
        neck = character.girths["neck"]
        self.assertGreaterEqual(neck["achieved_cm"], 41.0)
        self.assertLessEqual(neck["achieved_cm"], 47.0)
        self.assertEqual(set(character.breadths), {"back_width", "chest_depth", "l_deltoid_reach", "r_deltoid_reach"})
        for name, row in character.breadths.items():
            target_name = name[2:] if name.startswith(("l_", "r_")) else name
            target = self.spec["breadths_cm"][target_name]
            self.assertEqual(row["target_cm"], target["value"])
            self.assertAlmostEqual(row["residual_cm"], row["achieved_cm"] - row["target_cm"])
            self.assertEqual(row["within"], target["low"] <= row["achieved_cm"] <= target["high"])
        for name in ("sternocleidomastoid", "splenius_capitis", "pectoralis_major",
                     "latissimus_dorsi", "deltoid_anterior", "deltoid_lateral", "deltoid_posterior"):
            self.assertLessEqual(abs(character.muscle_sizes["l_" + name] - character.muscle_sizes["r_" + name]), .02, name)
        ratio = next(m for m in self.table["outline_muscles"] if m["name"] == "trapezius")["follows"]["ratio"]
        for side in "lr":
            self.assertAlmostEqual(character.muscle_sizes[side + "_trapezius"],
                                   ratio * character.muscle_sizes[side + "_pectoralis_major"], msg=side)

    def test_deltoid_reach_is_cut_at_the_shoulder_joint(self):
        character = Character(self.body, self.spec, self.table)
        heads = [f"{side}_deltoid_{head}" for side in "lr" for head in ("anterior", "lateral", "posterior")]
        bare = character._measure_breadths(character.rest_vertices)
        grown = character._measure_breadths(character.rest_vertices + character.muscles.offsets(dict.fromkeys(heads, 2.)))
        for name in ("l_deltoid_reach", "r_deltoid_reach"):
            side, sign = name[0], 1 if name[0] == "l" else -1
            joint = character.muscles.landmarks_rest[side + "_shoulder"][0]
            regions = self.body.region_weights()
            share = np.maximum(regions["torso"], regions[side + "_upper_arm"])
            vertices = character.rest_vertices
            out, up = sign * (vertices[:, 0] - joint[0]), vertices[:, 1] - joint[1]
            crossing = [(i, j) for i, j in character._girth_edges if up[i] * up[j] < 0]
            at_joint = max(np.interp(0., *zip(*sorted(((up[i], out[i]), (up[j], out[j]))))) for i, j in crossing
                           if np.interp(0., *zip(*sorted(((up[i], share[i]), (up[j], share[j]))))) > .5)
            self.assertAlmostEqual(bare[name], 100 * at_joint, delta=.01, msg=name)
            # The arm bulges further out just below the joint, which would hide the deltoid.
            band = 100 * out[(share > .5) & (np.abs(up) < .04)].max()
            self.assertGreater(band - bare[name], 1., name)
            self.assertGreater(grown[name] - bare[name], 1.3, name)

    def test_latissimus_widens_the_chest_and_leaves_the_waist(self):
        from tools.humanoid.muscle import girth
        character = Character(self.body, self.spec, self.table)
        grown = character.rest_vertices + character.muscles.offsets({"l_latissimus_dorsi": 2., "r_latissimus_dorsi": 2.})
        change = {}
        for name in ("waist", "chest"):
            station = character._stations[name]
            before, after = (girth(v, self.body.faces, station, self.body.region_weights()[station["region"]])
                             for v in (character.rest_vertices, grown))
            change[name] = after - before
        self.assertLess(change["waist"], .5)
        self.assertGreater(change["chest"], 3.)
        self.assertEqual(character.muscles.inverted_face_count(grown), 0)

    def test_deltoid_heads_share_growth_and_reach_meets_target(self):
        character = Character(self.body, self.spec, self.table)
        heads = ("anterior", "lateral", "posterior")
        for side in ("l", "r"):
            sizes = [character.muscle_sizes[f"{side}_deltoid_{head}"] for head in heads]
            self.assertGreater(min(sizes), 0.15, f"{side} deltoid heads {sizes}")
            self.assertLessEqual(max(sizes) / max(min(sizes), 1e-9), 2.0, f"{side} deltoid heads {sizes}")
            bounds = [character.muscles.muscles[f"{side}_deltoid_{head}"].data["size_bounds_cm"][1]
                      for head in heads]
            self.assertAlmostEqual(max(sizes) - min(sizes), 0.0, delta=0.35, msg=f"{side} {sizes} bounds {bounds}")
        for side in ("l", "r"):
            row = character.breadths[side + "_deltoid_reach"]
            self.assertTrue(row["within"], row)
        self.assertLessEqual(abs(character.muscle_sizes["l_deltoid_lateral"] - character.muscle_sizes["r_deltoid_lateral"]), .02)

    def test_explicit_trunk_sizes_applied_and_preserved_by_fit(self):
        character = Character(self.body, self.spec, self.table)
        expected = self.spec.get("muscle_sizes_cm", {})
        self.assertTrue(expected, "Commander spec should carry explicit trunk muscle sizes")
        for name, row in expected.items():
            self.assertAlmostEqual(character.muscle_sizes["l_" + name], row["value"], msg=name)
            self.assertAlmostEqual(character.muscle_sizes["r_" + name], row["value"], msg=name)
        for name, row in expected.items():
            self.assertAlmostEqual(character.muscle_sizes["l_" + name], row["value"], msg=name)
            self.assertAlmostEqual(character.muscle_sizes["r_" + name], row["value"], msg=name)
            self.assertLessEqual(abs(character.muscle_sizes["l_" + name] - character.muscle_sizes["r_" + name]), .02, name)

    def test_waist_fit_leaves_room_for_explicit_trunk_muscles(self):
        for sizes in (self.spec["muscle_sizes_cm"], {}):
            spec = {**self.spec, "muscle_sizes_cm": sizes}
            row = Character(self.body, spec, self.table).girths["waist"]
            self.assertLessEqual(abs(row["residual_cm"]), 1.0, (sorted(sizes), row))

    def test_trunk_muscles_form_columns_and_waist_and_chest_stay_in_range(self):
        character = Character(self.body, self.spec, self.table)
        for name in ("waist", "chest"):
            row = character.girths[name]
            target = self.spec["girths_cm"][name]
            self.assertGreaterEqual(row["achieved_cm"], target["low"], row)
            self.assertLessEqual(row["achieved_cm"], target["high"], row)
        torso = self.body.region_weights()["torso"] > 0.5
        front = torso & (character.rest_vertices[:, 2] > 0.05)
        back = torso & (character.rest_vertices[:, 2] < -0.05)
        rectus = character.muscles.offsets({"l_rectus_abdominis": 2.0, "r_rectus_abdominis": 2.0})
        erector = character.muscles.offsets({"l_erector_spinae": 2.0, "r_erector_spinae": 2.0})
        for mask, displacement, axis, sign, name in (
                (front, rectus, 2, 1.0, "rectus"),
                (back, erector, 2, -1.0, "erector")):
            midline = mask & (np.abs(character.rest_vertices[:, 0]) < 0.02)
            off = mask & (np.abs(character.rest_vertices[:, 0]) > 0.06)
            outward = sign * displacement[:, axis]
            self.assertGreater(float(outward[off].max()), float(outward[midline].max()), name)
            self.assertGreater(float(outward[off].max()), 0.005, name)
        self.assertEqual(character.muscles.inverted_face_count(
            character.rest_vertices + character.muscles.offsets(character.muscle_sizes)), 0)

    def test_commander_neck_growth_is_distributed_without_border_step(self):
        from tools.humanoid.muscle import girth
        character = Character(self.body, self.spec, self.table)
        neck_weight = self.body.region_weights()["neck"]
        neck_ids = np.flatnonzero(neck_weight > .1)
        landmarks = self.body.landmarks(self.body.pose({}, character.controls))
        neck_origin = landmarks["neck"][0]
        axis = landmarks["head"][0] - neck_origin
        axis /= np.linalg.norm(axis)
        levels = np.quantile((character.rest_vertices[neck_ids] - neck_origin) @ axis, [.12, .5, .88])
        stations = {name: {"center": neck_origin + level * axis, "normal": axis,
                           "region": "neck", "minimum_weight": .1}
                    for name, level in zip(("base", "middle", "top"), levels)}
        before = {name: girth(character.rest_vertices, self.body.faces, station, neck_weight,
                              edges=character._girth_edges) for name, station in stations.items()}
        moved = character.rest_vertices + character.muscles.offsets(character.muscle_sizes)
        growth = {name: girth(moved, self.body.faces, station, neck_weight,
                              edges=character._girth_edges) - before[name]
                  for name, station in stations.items()}
        measured_station = self.body.girth_stations(self.body.pose({}, character.controls))["neck"]
        measured_before = girth(character.rest_vertices, self.body.faces, measured_station, neck_weight,
                                edges=character._girth_edges)
        measured_growth = girth(moved, self.body.faces, measured_station, neck_weight,
                                edges=character._girth_edges) - measured_before
        self.assertTrue(all(value > 0 for value in growth.values()), growth)
        self.assertGreater(measured_growth, 0.)
        self.assertLessEqual(max(growth.values()), 1.5 * measured_growth, {**growth, "measured": measured_growth})
        torso_weight = self.body.region_weights()["torso"]
        edges = character.muscles._edges
        border = ((neck_weight[edges[:, 0]] > .1) & (torso_weight[edges[:, 1]] > .1)) | \
                 ((neck_weight[edges[:, 1]] > .1) & (torso_weight[edges[:, 0]] > .1))
        offset = character.muscles.offsets(character.muscle_sizes)
        jumps = np.linalg.norm(offset[edges[border, 0]] - offset[edges[border, 1]], axis=1)
        self.assertLess(float(np.max(jumps)), .01)

@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestMHRMuscleRelief(unittest.TestCase):
    """Both shipped bodies, and a slim one sized by a chest girth, fitted once, with their outlined trunk muscles."""

    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        table = json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text())
        cls.table = table
        specs = {name: load_spec(ROOT / f"recipes/people/{name}-humanoid.json")[0] for name in ("commander", "syreen")}
        # The Syreen's figure comes from the body shapes, so a chest girth keeps a slim body's chest muscles under test.
        chested = copy.deepcopy(specs["syreen"])
        for name in ("bust", "underbust"):
            chested["girths_cm"].pop(name, None)
        chested["girths_cm"]["chest"] = {"value": 88, "low": 83, "high": 94, "source": "inferred"}
        specs["syreen_chest"] = chested
        cls.fitted = {}
        for name, spec in specs.items():
            # Each character keeps its own body: fitting changes the identity shapes it holds.
            body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
            character = Character(body, spec, table)
            cls.fitted[name] = character

    def test_girths_and_breadths_are_inside_the_spec_ranges(self):
        for name, character in self.fitted.items():
            for kind, rows in (("girth", character.girths), ("breadth", character.breadths)):
                for measure, row in rows.items():
                    with self.subTest(name, **{kind: measure}):
                        self.assertTrue(row["within"], row)

    def test_fitted_commander_has_the_trunk_shape_its_spec_asks_for(self):
        character = self.fitted["commander"]
        bare = character.body.pose({}, character.controls)
        # The spec describes the visible body, so the muscles count.
        posed = SimpleNamespace(vertices=bare.vertices + character.muscles.offsets(character.muscle_sizes),
                                positions=bare.positions, rotations=bare.rotations)
        for section, read in (("trunk_front", character.body.trunk_front), ("trunk_width", character.body.trunk_width),
                              ("trunk_depth", character.body.trunk_depth)):
            values = read(posed)
            for name, target in character.spec[section + "_cm"].items():
                with self.subTest(section, name=name):
                    self.assertTrue(target["low"] <= values[name] <= target["high"], values[name])

    def test_outlined_muscles_of_a_muscular_body_have_a_size(self):
        for muscle in self.table["outline_muscles"]:
            for side in "lr":
                with self.subTest(muscle=side + "_" + muscle["name"]):
                    self.assertGreater(self.fitted["commander"].muscle_sizes[side + "_" + muscle["name"]], .05)

    def test_a_chest_girth_does_not_put_muscle_on_a_slim_body(self):
        # Slim limbs say the body carries little muscle, so its ribcage has to supply the chest girth.
        slim, strong = self.fitted["syreen_chest"], self.fitted["commander"]
        self.assertTrue(slim.girths["chest"]["within"], slim.girths["chest"])
        self.assertLess(slim.muscularity, strong.muscularity / 2)
        for muscle in ("pectoralis_major", "trapezius", "scapular"):
            with self.subTest(muscle=muscle):
                self.assertLess(slim.muscle_sizes["l_" + muscle], strong.muscle_sizes["l_" + muscle] / 4)

    def test_body_shapes_stay_inside_their_limit(self):
        from tools.humanoid import mhr_body
        for name, character in self.fitted.items():
            with self.subTest(name):
                self.assertLessEqual(np.abs(character.identity).max(), mhr_body.IDENTITY_LIMIT + 1e-9)

    def test_a_thick_neck_comes_from_muscle_and_not_from_the_head_shapes(self):
        self.assertFalse(np.any(self.fitted["commander"].identity[20:40]))

    def test_a_spec_without_trunk_shape_targets_reports_none(self):
        self.assertEqual({section: rows for section, rows in self.fitted["syreen"].trunk.items() if rows}, {})

    def test_both_sides_get_the_same_sizes(self):
        for name, character in self.fitted.items():
            for muscle, size in character.muscle_sizes.items():
                if muscle.startswith("l_"):
                    with self.subTest(name, muscle=muscle[2:]):
                        self.assertAlmostEqual(size, character.muscle_sizes["r_" + muscle[2:]], delta=.05)

    def test_following_muscles_keep_their_ratio_to_the_leader(self):
        character = self.fitted["syreen_chest"]
        before = dict(character.muscle_sizes)
        for muscle in self.table["outline_muscles"]:
            if "follows" in muscle:
                for side in "lr":
                    self.assertAlmostEqual(
                        character.muscle_sizes[side + "_" + muscle["name"]],
                        muscle["follows"]["ratio"] * character.muscle_sizes[side + "_" + muscle["follows"]["muscle"]])
        self.assertAlmostEqual(character.muscle_sizes["l_pectoralis_major"], before["l_pectoralis_major"], delta=.1)

    def test_muscles_leave_no_sharp_crease_in_the_armpits_at_rest(self):
        # Contact starts to resist a bend at 60 degrees, or at the rest angle where that is larger. A crease that the
        # muscles build into the rest skin therefore stays folded once the arm comes down.
        for name, character in self.fitted.items():
            regions, hinges = character.body.region_weights(), contact_layer._hinges(character.body.faces)
            arm = np.maximum(regions["l_upper_arm"], regions["r_upper_arm"])
            pit = (regions["torso"][hinges].mean(axis=1) > .15) & (arm[hinges].mean(axis=1) > .15)
            bare, grown = (np.degrees(np.abs(contact_layer._dihedral(vertices, hinges[pit])[0])) for vertices in (
                character.rest_vertices, character.rest_vertices + character.muscles.offsets(character.muscle_sizes)))
            with self.subTest(name):
                self.assertGreater(pit.sum(), 20)
                self.assertEqual(int(np.count_nonzero((grown > 60) & (bare <= 60))), 0, round(float(grown.max()), 1))

    def test_no_face_turns_inside_out_at_rest_or_with_the_arms_moved(self):
        for name, character in self.fitted.items():
            body = character.body
            moved = character.rest_vertices + character.muscles.offsets(character.muscle_sizes)
            with self.subTest(name, pose="rest"):
                self.assertEqual(character.muscles.inverted_face_count(moved), 0)
            for angle in (-1., 1.):
                parameters = {"l_uparm_rz": angle, "r_uparm_rz": angle}
                base = body.pose(parameters, character.controls).vertices[body.faces]
                posed = character.pose(parameters).vertices[body.faces]
                before = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
                after = np.cross(posed[:, 1] - posed[:, 0], posed[:, 2] - posed[:, 0])
                with self.subTest(name, pose=angle):
                    self.assertEqual(int(np.count_nonzero(np.einsum("ij,ij->i", before, after) <= 0)), 0)


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestMHRFemaleFigure(unittest.TestCase):
    """The Syreen's bust and underbust come from the body shapes, without chest muscle."""

    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        cls.body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        cls.spec, _ = load_spec(ROOT / "recipes/people/syreen-humanoid.json")
        cls.character = Character(cls.body, cls.spec, json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text()))

    def trunk_skin(self, fraction):
        """Fitted trunk skin, muscles included, at a fraction from hip to shoulder joint height; in metres."""
        vertices = self.character.rest_vertices + self.character.muscles.offsets(self.character.muscle_sizes)
        marks = self.character.muscles.landmarks_rest
        hips, shoulders = ((marks["l_" + name][0][1] + marks["r_" + name][0][1]) / 2 for name in ("hip", "shoulder"))
        height = hips + fraction * (shoulders - hips)
        torso, faces = self.body.region_weights()["torso"], self.body.faces
        start, end = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).T
        rise = vertices[:, 1] - height
        cut = rise[start] * rise[end] < 0
        i, j = start[cut], end[cut]
        along = rise[i] / (rise[i] - rise[j])
        skin = vertices[i] + (vertices[j] - vertices[i]) * along[:, None]
        return skin[torso[i] * (1 - along) + torso[j] * along > .5]

    def test_bust_underbust_waist_and_hips_are_within_range(self):
        for name in ("bust", "underbust", "waist", "hips"):
            with self.subTest(name):
                row = self.character.girths[name]
                self.assertTrue(row["within"], row)
        for name in ("bust", "underbust"):
            self.assertFalse(self.character.girths[name]["muscles"], name)

    def test_no_chest_muscle_builds_the_figure(self):
        for side in "lr":
            self.assertLess(self.character.muscle_sizes[side + "_pectoralis_major"], .5, side)

    def test_the_breast_stands_ahead_of_the_ribs_below_it(self):
        # A chest girth of 88 cm, met with chest muscle on the same body, gave 0.72 cm.
        projection = 100 * (self.trunk_skin(.72)[:, 2].max() - self.trunk_skin(.60)[:, 2].max())
        self.assertGreater(projection, 1.5)

    def test_left_and_right_are_equal(self):
        skin = self.trunk_skin(.72)
        self.assertAlmostEqual(100 * skin[skin[:, 0] > 0, 2].max(), 100 * skin[skin[:, 0] < 0, 2].max(), delta=.1)
        for muscle, size in self.character.muscle_sizes.items():
            if muscle.startswith("l_"):
                self.assertAlmostEqual(size, self.character.muscle_sizes["r_" + muscle[2:]], delta=.05, msg=muscle[2:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
