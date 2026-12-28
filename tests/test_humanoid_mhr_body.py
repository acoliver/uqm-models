"""Tests for the MHR adapter used by the general humanoid layers.

The model tests need local MHR files: set MHR_REPO and MHR_ASSETS to run them.
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.humanoid import mhr_body
from tools.humanoid import pose as pose_solver
from tools.humanoid.contact import crossing_pairs, new_crossing_pairs, resolve_bend
from tools.humanoid.measure import level_cut
from tools.humanoid.muscle import bind, girth
from tools.humanoid.spec import GIRTH_FIELDS, load_spec

ROOT = Path(__file__).resolve().parents[1]
REPO, ASSETS = os.environ.get("MHR_REPO"), os.environ.get("MHR_ASSETS")


class TestFitLengths(unittest.TestCase):
    def test_solves_coupled_linear_controls(self):
        matrix = np.array([[10.0, 0.0], [2.0, 5.0]])
        measure = lambda x: np.array([25.0, 170.0]) + matrix @ x
        x = mhr_body.solve_controls(measure, np.array([31.0, 178.0]), np.full(2, -2.0), np.full(2, 2.0))
        np.testing.assert_allclose(measure(x), [31.0, 178.0], atol=1e-6)

    def test_stays_inside_bounds_when_target_is_unreachable(self):
        x = mhr_body.solve_controls(lambda x: 25.0 + 10.0 * x, np.array([80.0]), np.array([-1.0]), np.array([1.0]))
        self.assertAlmostEqual(x[0], 1.0, places=5)


# Joint positions for the tapered trunk, in metres.
TRUNK_JOINTS = {"l_hip": (0.09, 1.0, 0.0), "r_hip": (-0.09, 1.0, 0.0),
                "l_shoulder": (0.19, 1.5, 0.0), "r_shoulder": (-0.19, 1.5, 0.0)}


def tapered_trunk():
    """A trunk with an upper arm tube beside it on each side: vertices, faces and region weights.

    Between TRUNK_JOINTS the trunk widens from 28 to 38 cm, and at 0.8 of that height its midline is 26 cm deep.
    Away from the midline its skin lies further forward and back.
    """
    angle = np.arange(64) * 2 * np.pi / 64
    heights = 0.893 + 0.02 * np.arange(36)  # no ring lies on a measured height
    vertices, faces = [], []
    for centre, half_width, half_depth in ((0.0, lambda y: 0.14 + 0.1 * (y - 1.0), lambda y: 0.11 + 0.05 * (y - 1.0)),
                                           (0.25, lambda y: 0.04, lambda y: 0.04), (-0.25, lambda y: 0.04, lambda y: 0.04)):
        first = sum(len(ring) for ring in vertices)
        for y in heights:
            x, z = half_width(y) * np.cos(angle), half_depth(y) * np.sin(angle)
            if centre == 0:
                z = np.where(np.abs(x) > 0.04, 1.3 * z, z)
            vertices.append(np.c_[centre + x, np.full(64, y), z])
        for k in range(len(heights) - 1):
            i = first + 64 * k + np.arange(64)
            j = first + 64 * k + (np.arange(64) + 1) % 64
            faces.extend(np.c_[i, j, i + 64])
            faces.extend(np.c_[j, j + 64, i + 64])
    ring = 64 * len(heights)
    part = lambda index: np.repeat(np.arange(3) == index, ring).astype(float)
    return (np.vstack(vertices), np.array(faces),
            {"torso": part(0), "l_upper_arm": part(1), "r_upper_arm": part(2)})


# The Syreen's identity fit girths in centimetres.
BEFORE_TRUNK_SHAPE = {"waist": 67.31539, "hips": 94.95156, "neck": 32.18763, "wrist": 15.57807}


class TaperedTrunk(mhr_body.MHRBody):
    """The adapter's mesh measurements on a known shape, without model files."""
    def __init__(self):
        self.vertices, self.faces, self.regions = tapered_trunk()

    def posed(self, shift=(0.0, 0.0, 0.0)):
        positions = np.array(list(TRUNK_JOINTS.values())) + shift
        return mhr_body.PosedBody(self.vertices + shift, positions, np.broadcast_to(np.eye(3), (4, 3, 3)))

    def landmarks(self, posed):
        return {name: (position, rotation) for name, position, rotation in
                zip(TRUNK_JOINTS, posed.positions, posed.rotations)}

    def region_weights(self):
        return self.regions


class TestTrunkMeasurements(unittest.TestCase):
    def test_level_cut_keeps_crossings_whose_interpolated_torso_weight_is_over_half(self):
        vertices = np.array([[0.0, -1.0, 0.0], [4.0, 3.0, 8.0], [10.0, -3.0, 0.0], [14.0, 1.0, 8.0]])
        edges = np.array([[0, 1], [2, 3]])
        weight = np.array([1.0, 0.0, 1.0, 0.0])
        # The first edge crosses a quarter of the way along, at weight 0.75; the second at weight 0.25.
        np.testing.assert_allclose(level_cut(vertices, edges, weight, 0.0), [[1.0, 0.0, 2.0]])

    def test_width_leaves_out_the_arms_at_each_height(self):
        body = TaperedTrunk()
        width = body.trunk_width(body.posed())
        self.assertEqual(set(width), {"lower_belly", "belly", "waist", "ribs"})
        for name, expected in (("lower_belly", 29.5), ("belly", 31.0), ("waist", 32.0), ("ribs", 33.5)):
            self.assertAlmostEqual(width[name], expected, places=6, msg=name)

    def test_depth_is_read_near_the_midline(self):
        body = TaperedTrunk()
        depth = body.trunk_depth(body.posed())
        self.assertEqual(set(depth), {"waist", "chest"})
        self.assertAlmostEqual(depth["chest"], 26.0, places=6)
        self.assertAlmostEqual(depth["waist"], 24.0, places=6)

    def test_moving_the_body_leaves_width_and_depth(self):
        body = TaperedTrunk()
        here, there = body.posed(), body.posed((0.2, 0.3, -0.4))
        for read in (body.trunk_width, body.trunk_depth):
            for name, value in read(there).items():
                self.assertAlmostEqual(value, read(here)[name], places=6, msg=name)


@unittest.skipUnless(REPO and ASSETS, "set MHR_REPO and MHR_ASSETS")
class TestMHRBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = mhr_body.MHRBody(REPO, ASSETS)

    def solve_recipe(self, name):
        goal = json.loads((ROOT / f"recipes/people/poses/{name}.json").read_text())
        free = pose_solver.body_parameters(goal)
        skin = None
        if any(term["type"] in pose_solver.SKIN_TERMS for term in goal["terms"]):
            skin = pose_solver.Skin(self.body.skin_function(free), self.body.faces, self.body.region_weights())
        return pose_solver.solve(
            self.body.joint_function(free), goal, self.body.limits(), starts=2, steps=200, seed=0,
            joint_names=self.body.joint_names, parameter_names=self.body.parameter_names, skin=skin)

    def test_neutral_is_in_metres_with_one_weight_row_per_vertex(self):
        posed = self.body.pose({})
        self.assertAlmostEqual(np.ptp(posed.vertices[:, 1]), 1.727, places=2)
        self.assertEqual(self.body.weights.shape, (len(posed.vertices), len(self.body.joint_names)))
        np.testing.assert_allclose(self.body.weights.sum(axis=1), 1.0, atol=1e-3)
        eye = np.einsum("nij,nkj->nik", posed.rotations, posed.rotations)
        np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-4)

    def test_zero_rest_offset_matches_native_model(self):
        pose = {"l_elbow_bend": 1.2, "r_uparm_ry": 0.3}
        native = self.body.native_vertices(pose)
        np.testing.assert_allclose(self.body.pose(pose).vertices, native, atol=1e-6)

    def test_rest_offset_moves_with_the_limb(self):
        # MHR skins the forearm to its twist helpers; l_lowarm itself has no weight.
        forearm = self.body.weights[:, self.body.joint_names.index("l_lowarm_twist2_proc")].argmax()
        offset = np.zeros((len(self.body.weights), 3))
        offset[forearm] = [0.0, 0.01, 0.0]  # the elbow turns about z in the rest frame
        pose = {"l_elbow_bend": 1.2}
        moved = self.body.pose(pose, rest_offset=offset).vertices - self.body.pose(pose).vertices
        self.assertAlmostEqual(np.linalg.norm(moved[forearm]), 0.01, places=3)
        self.assertGreater(np.linalg.norm(moved[forearm] - offset[forearm]), 0.002)
        moved[forearm] = 0
        self.assertEqual(np.abs(moved).max(), 0.0)

    def test_landmark_frames_are_body_aligned_and_mirrored_at_rest(self):
        marks = self.body.landmarks(self.body.pose({}))
        for name, (_, rotation) in marks.items():
            np.testing.assert_allclose(rotation, np.eye(3), atol=1e-4, err_msg=name)
        for name in ("scapula", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            np.testing.assert_allclose(marks[f"l_{name}"][0] * [-1, 1, 1], marks[f"r_{name}"][0], atol=1e-3)

    def test_landmark_frames_follow_their_own_bone(self):
        marks = self.body.landmarks(self.body.pose({"l_elbow_bend": 1.2}))
        angle = lambda name: np.arccos(np.clip((np.trace(marks[name][1]) - 1) / 2, -1, 1))
        self.assertAlmostEqual(angle("l_elbow"), 1.2, places=3)
        self.assertAlmostEqual(angle("l_shoulder"), 0.0, places=2)
        self.assertAlmostEqual(angle("r_elbow"), 0.0, places=2)

    def test_scapula_rides_the_clavicle_and_ignores_the_humerus(self):
        rest = self.body.landmarks(self.body.pose({}))["l_scapula"]
        raised = self.body.landmarks(self.body.pose({"l_uparm_ry": 0.5}))["l_scapula"]
        shrugged = self.body.landmarks(self.body.pose({"l_clavicle_rz": 0.2}))["l_scapula"]
        np.testing.assert_allclose(raised[1], rest[1], atol=1e-4)
        self.assertGreater(np.linalg.norm(shrugged[0] - rest[0]), 0.01)
        self.assertGreater(np.abs(shrugged[1] - rest[1]).max(), 0.05)

    def test_region_weights_partition_the_skin_and_mirror(self):
        regions = self.body.region_weights()
        sides = ("upper_arm", "forearm", "hand", "thigh", "calf", "foot")
        self.assertEqual(set(regions), {"torso", "neck", "head"} | {f"{s}_{n}" for s in "lr" for n in sides})
        np.testing.assert_allclose(sum(regions.values()), 1.0, atol=1e-3)
        for name in sides:
            left, right = regions[f"l_{name}"].sum(), regions[f"r_{name}"].sum()
            self.assertGreater(left, 50, name)
            self.assertAlmostEqual(left / right, 1.0, delta=0.05, msg=name)

    def test_region_weights_sit_between_their_joints(self):
        posed, regions = self.body.pose({}), self.body.region_weights()
        marks = self.body.landmarks(posed)
        for region, start, end in (("l_upper_arm", "l_shoulder", "l_elbow"), ("l_forearm", "l_elbow", "l_wrist"),
                                   ("r_thigh", "r_hip", "r_knee"), ("r_calf", "r_knee", "r_ankle")):
            a, b = marks[start][0], marks[end][0]
            centre = np.average(posed.vertices, axis=0, weights=regions[region])
            along = (centre - a) @ (b - a) / ((b - a) @ (b - a))
            self.assertTrue(0.2 < along < 0.8, f"{region} centre at {along:.2f} of its segment")

    def test_muscle_recipe_names_only_landmarks_and_regions_the_body_has(self):
        table = json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text())
        marks, regions = self.body.landmarks(self.body.pose({})), self.body.region_weights()
        sided = lambda name, known: name in known or {f"l_{name}", f"r_{name}"} <= set(known)
        for muscle in table["muscles"]:
            for attachment in (muscle["origin"], *muscle.get("via", []), muscle["insertion"]):
                names = attachment["bone"] if attachment["kind"] == "limb" else [attachment["landmark"]]
                for name in names:
                    self.assertTrue(sided(name, marks), f"{muscle['name']}: {name}")
            self.assertTrue(sided(muscle["region"], regions), f"{muscle['name']}: {muscle['region']}")

    def test_each_muscle_moves_the_skin_over_its_own_body_part(self):
        table = json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text())
        posed, regions = self.body.pose({}), self.body.region_weights()
        layer = bind(posed.vertices, self.body.faces, regions, self.body.landmarks(posed), table)
        rest = layer.offsets({})
        for name, expected in (("l_biceps", {"l_upper_arm"}), ("l_triceps", {"l_upper_arm"}),
                               ("r_brachioradialis", {"r_forearm"}), ("r_forearm_flexors", {"r_forearm"}),
                               ("l_pectoralis_major", {"torso"}), ("r_latissimus_dorsi", {"torso"}),
                               ("l_trapezius", {"torso", "neck"}), ("l_quadriceps", {"l_thigh"}),
                               ("r_gastrocnemius", {"r_calf"})):
            with self.subTest(muscle=name):
                size = layer.muscles[name].data["size_bounds_cm"][1]
                moved = np.linalg.norm(layer.offsets({name: size}) - rest, axis=1)
                self.assertGreater(moved.max(), 0.002)
                inside = sum((moved * regions[region]).sum() for region in expected)
                self.assertGreater(inside / moved.sum(), 0.7)

    def test_standing_recipes_are_upright_on_flat_feet(self):
        # MHR's rest pose leans: its head is over 10 cm ahead of the ankles. In the side view of
        # commander_body/turnaround.png the line from ankle to head tilts 0.7 degrees, about 2 cm.
        def middle(posed, joint):
            return np.mean([posed.positions[self.body.joint_names.index(f"{side}_{joint}")] for side in "lr"], axis=0)

        def drop(posed):
            return 100 * (middle(posed, "foot") - middle(posed, "ball"))[1]

        rest = self.body.pose({})
        for name in ("neutral", "elbow-flexion", "reach-forward", "overhead"):
            with self.subTest(name):
                solved = self.solve_recipe(name)
                self.assertTrue(solved["reached"], solved["terms"])
                posed = self.body.pose(solved["parameters"])
                head = posed.positions[self.body.joint_names.index("c_head")]
                self.assertAlmostEqual(100 * (head - middle(posed, "foot"))[2], 2.0, delta=2.0)
                for side in "lr":
                    self.assertLess(np.degrees(solved["parameters"][f"{side}_knee_bend"]), 3.0)
                self.assertAlmostEqual(drop(posed), drop(rest), delta=0.5)

    def test_arm_recipes_keep_the_upper_arms_out_of_the_torso(self):
        regions = self.body.region_weights()
        names = list(regions)
        share = np.stack([regions[name][self.body.faces].sum(axis=1) for name in names])
        label = np.array(names)[share.argmax(axis=0)]
        rest = {tuple(pair) for pair in np.asarray(crossing_pairs(self.body.pose({}).vertices, self.body.faces)).reshape(-1, 2).tolist()}
        for name in ("elbow-flexion", "reach-forward"):
            with self.subTest(name):
                solved = self.solve_recipe(name)
                self.assertTrue(solved["reached"], solved["terms"])
                posed = self.body.pose(solved["parameters"])
                found = [tuple(sorted(label[list(pair)]))
                         for pair in np.asarray(crossing_pairs(posed.vertices, self.body.faces)).reshape(-1, 2).tolist()
                         if tuple(pair) not in rest]
                for side in "lr":
                    self.assertEqual(found.count((f"{side}_upper_arm", "torso")), 0, side)

    def test_seated_arms_rest_against_the_trunk_and_are_not_buried_in_it(self):
        # Hands on the thighs press the arms to the ribs, so this pose is judged on the skin after contact.
        # Contact also clears arms swung further into the ribs. Only the movement it needs tells them apart:
        # its 95th percentile is 7.7 mm for this pose, and 22, 35 and 59 mm with the arms 5, 10 and 20 degrees further in.
        solved = self.solve_recipe("sit")
        self.assertTrue(solved["reached"], solved["terms"])
        rest = np.asarray(self.body.pose({}).vertices, dtype=float)
        at_rest = {tuple(sorted(pair)) for pair in np.asarray(crossing_pairs(rest, self.body.faces)).reshape(-1, 2).tolist()}
        skin = lambda part: np.asarray(
            self.body.pose({name: part * value for name, value in solved["parameters"].items()}).vertices, dtype=float)
        moved, report = resolve_bend(rest, skin, self.body.faces, np.ones(len(rest)), substeps=24)
        self.assertTrue(report["settled"], report)
        self.assertEqual((report["folded_faces"], report["solver_fault_faces"]), (0, 0), report)
        pairs, _ = new_crossing_pairs(rest, moved, self.body.faces, at_rest)
        self.assertEqual(len(pairs), 0)
        self.assertLess(1000 * np.percentile(np.linalg.norm(moved - skin(1.), axis=1), 95), 12.)

    def test_stride_swings_each_arm_against_its_leg(self):
        solved = self.solve_recipe("stride")
        self.assertTrue(solved["reached"], solved["terms"])
        joints = self.body.pose(solved["parameters"]).positions
        ahead = lambda joint: float(np.subtract(*(joints[self.body.joint_names.index(f"{side}_{joint}")] for side in "lr"))[2])
        self.assertGreater(abs(ahead("foot")), 0.3)
        self.assertGreater(abs(ahead("wrist")), 0.2)
        self.assertLess(ahead("foot") * ahead("wrist"), 0)

    def test_seated_thighs_stay_out_of_the_torso_and_each_other(self):
        regions = self.body.region_weights()
        names = list(regions)
        share = np.stack([regions[name][self.body.faces].sum(axis=1) for name in names])
        label = np.array(names)[share.argmax(axis=0)]
        rest = {tuple(pair) for pair in np.asarray(crossing_pairs(self.body.pose({}).vertices, self.body.faces)).reshape(-1, 2).tolist()}
        solved = self.solve_recipe("sit")
        self.assertTrue(solved["reached"], solved["terms"])
        posed = self.body.pose(solved["parameters"])
        found = [tuple(sorted(label[list(pair)]))
                 for pair in np.asarray(crossing_pairs(posed.vertices, self.body.faces)).reshape(-1, 2).tolist()
                 if tuple(pair) not in rest]
        counts = {pair: found.count(pair) for pair in (("l_thigh", "torso"), ("r_thigh", "torso"), ("l_thigh", "r_thigh"))}
        self.assertEqual(sum(counts.values()), 0, counts)

    def test_lowered_arms_do_not_shrug_the_shoulders(self):
        # With 4 cm of shrug the shoulder line sat up to 2.7 cm above commander_body/turnaround.png.
        def rise(posed):
            at = lambda joint: posed.positions[self.body.joint_names.index(joint)]
            up = at("c_neck") - at("c_spine3")
            up = up / np.linalg.norm(up)
            return [100 * float((at(f"{side}_uparm") - at("c_spine3")) @ up) for side in "lr"]

        rest = rise(self.body.pose({}))
        for name in ("neutral", "knee-flexion", "stride", "elbow-flexion", "sit"):
            with self.subTest(name):
                solved = self.solve_recipe(name)
                self.assertTrue(solved["reached"], solved["terms"])
                np.testing.assert_allclose(rise(self.body.pose(solved["parameters"])), rest, atol=1.0)

    def test_leg_recipes_keep_the_standing_trunk(self):
        # The turnaround's trunk tilts back; MHR's root-to-neck line leans forward at rest.
        def trunk(name):
            solved = self.solve_recipe(name)
            self.assertTrue(solved["reached"], solved["terms"])
            joints = self.body.pose(solved["parameters"]).positions
            line = joints[self.body.joint_names.index("c_neck")] - joints[self.body.joint_names.index("root")]
            return np.degrees(np.arctan2(line[2], line[1]))

        standing = trunk("neutral")
        for name in ("stride", "knee-flexion", "sit"):
            with self.subTest(name):
                self.assertAlmostEqual(trunk(name), standing, delta=2.0)

    def test_joint_function_matches_the_posed_body_and_is_differentiable(self):
        import torch

        controls, pose = {"scale_uparms": 0.3}, {"l_clavicle_rz": 0.1}
        joints = self.body.joint_function(["l_elbow_bend", "r_uparm_rz"], pose, controls)
        x = torch.tensor([0.8, 0.4], requires_grad=True)
        positions = joints(x)
        posed = self.body.pose({**pose, "l_elbow_bend": 0.8, "r_uparm_rz": 0.4}, controls)
        np.testing.assert_allclose(positions.detach().numpy() / 100, posed.positions, atol=1e-5)
        positions[self.body.joint_names.index("l_wrist"), 1].backward()
        self.assertGreater(abs(float(x.grad[0])), 1.0)
        self.assertEqual(float(x.grad[1]), 0.0)

    def test_skin_function_matches_the_posed_body_and_is_differentiable(self):
        import torch

        controls, pose = {"scale_uparms": 0.3}, {"l_clavicle_rz": 0.1}
        offset = np.full((len(self.body.weights), 3), 0.002)
        skin = self.body.skin_function(["l_elbow_bend", "r_uparm_rz"], pose, controls, offset)
        x = torch.tensor([0.8, 0.4], requires_grad=True)
        vertices = skin(x)
        posed = self.body.pose({**pose, "l_elbow_bend": 0.8, "r_uparm_rz": 0.4}, controls, offset)
        np.testing.assert_allclose(vertices.detach().numpy() / 100, posed.vertices, atol=1e-5)
        hand = self.body.weights[:, self.body.joint_names.index("l_wrist")].argmax()
        vertices[hand, 1].backward()
        self.assertGreater(abs(float(x.grad[0])), 1.0)
        self.assertAlmostEqual(float(x.grad[1]), 0.0, places=5)

    def test_positive_wrist_controls_are_flexion_and_radial_deviation(self):
        at = lambda posed, name: posed.positions[self.body.joint_names.index(name)]
        rest = self.body.pose({})
        for side in "lr":
            tip = f"{side}_middle3"
            move = lambda name: at(self.body.pose({f"{side}_{name}": 0.3}), tip) - at(rest, tip)
            curl, flexed, deviated = move("middle1_rz"), move("wrist_rz"), move("wrist_ry")
            thumb = at(rest, f"{side}_index1") - at(rest, f"{side}_pinky1")
            cosine = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            self.assertGreater(cosine(flexed, curl), 0.9)
            self.assertGreater(cosine(deviated, thumb), 0.8)

    def test_limits_keep_wrists_in_the_human_range_and_other_joints_as_shipped(self):
        limits = self.body.limits()
        for side in "lr":
            np.testing.assert_allclose(np.degrees(limits[f"{side}_wrist_rz"]), (-60, 54), atol=1e-3)
            np.testing.assert_allclose(np.degrees(limits[f"{side}_wrist_ry"]), (-40, 17), atol=1e-3)
            np.testing.assert_allclose(limits[f"{side}_middle1_rz"], (-0.78, 1.57), atol=0.01)
        # MHR locks some parameters by shipping equal bounds; none may be inverted.
        self.assertEqual([name for name, (low, high) in limits.items() if low > high], [])
        for path in sorted((ROOT / "recipes/people/poses").glob("*.json")):
            goal = json.loads(path.read_text())
            # A coupled control has its own limits in the goal; the joints it drives keep the body's.
            for name in pose_solver.body_parameters(goal):
                self.assertLess(limits[name][0], limits[name][1], f"{path.name}: {name}")
            for name, control in goal.get("coupled", {}).items():
                self.assertLess(control["limits"][0], control["limits"][1], f"{path.name}: {name}")

    def test_girth_stations_cover_the_spec_and_mirror(self):
        posed = self.body.pose({})
        stations, regions = self.body.girth_stations(posed), self.body.region_weights()
        got = {name: girth(posed.vertices, self.body.faces, s, regions[s["region"]]) for name, s in stations.items()}
        for name in GIRTH_FIELDS:
            if name in stations:
                continue
            self.assertGreater(got["l_" + name], 5, name)
            self.assertAlmostEqual(got["l_" + name], got["r_" + name], delta=0.02 * got["r_" + name], msg=name)
        self.assertTrue({"neck", "chest", "waist", "hips"} <= set(stations))

    def test_neck_station_measures_the_neck_on_short_and_tall_bodies(self):
        self.addCleanup(self.body.identity.__setitem__, slice(None), self.body.identity.copy())
        self.body.identity[:] = 0
        weight = self.body.region_weights()["neck"]
        for stature, lengths in ((152, (26, 23, 37, 34)), (178, (31, 25.5, 43.6, 43.8)), (196, (36, 31, 50, 49))):
            spec = {"stature_cm": {"value": stature, "low": stature - 5, "high": stature + 5, "source": "prior"},
                    "segments_cm": {name: {"value": value, "low": value - 1, "high": value + 1, "source": "prior"}
                                    for name, value in zip(("upper_arm", "forearm", "thigh", "shank"), lengths)}}
            posed = self.body.pose({}, self.body.fit_proportions(spec)["controls"])
            station = self.body.girth_stations(posed)["neck"]
            axis = station["normal"] / np.linalg.norm(station["normal"])
            near = [girth(posed.vertices, self.body.faces, {**station, "center": station["center"] + step * axis}, weight)
                    for step in np.arange(-0.02, 0.021, 0.005)]
            here = girth(posed.vertices, self.body.faces, station, weight)
            with self.subTest(stature=stature):
                # A tape sits at the narrow part; lower cuts run into the shoulders.
                self.assertLess(here, 1.04 * min(near))

    def test_chest_station_leaves_out_the_arms(self):
        posed = self.body.pose({})
        station = self.body.girth_stations(posed)["chest"]
        weight = self.body.region_weights()["torso"]
        chest = girth(posed.vertices, self.body.faces, station, weight)
        with_arms = girth(posed.vertices, self.body.faces, {**station, "minimum_weight": 0.05}, weight)
        self.assertLess(chest, with_arms - 5)

    def test_bust_and_underbust_stations_sit_at_their_heights_and_leave_out_the_arms(self):
        posed = self.body.pose({})
        stations, regions = self.body.girth_stations(posed), self.body.region_weights()
        marks = self.body.landmarks(posed)
        hips = (marks["l_hip"][0] + marks["r_hip"][0]) / 2
        shoulders = (marks["l_shoulder"][0] + marks["r_shoulder"][0]) / 2
        arms = regions["torso"] + regions["l_upper_arm"] + regions["r_upper_arm"]
        for name, fraction in (("bust", 0.72), ("underbust", 0.60)):
            with self.subTest(name):
                station = stations[name]
                np.testing.assert_allclose(station["center"], hips + fraction * (shoulders - hips))
                np.testing.assert_allclose(station["normal"], [0.0, 1.0, 0.0])
                self.assertEqual((station["region"], station["minimum_weight"]),
                                 ("torso", stations["chest"]["minimum_weight"]))
                trunk = girth(posed.vertices, self.body.faces, station, regions["torso"])
                self.assertLess(trunk, girth(posed.vertices, self.body.faces, station, arms) - 5)

    def test_wrist_station_closes_across_the_hand_boundary(self):
        posed = self.body.pose({})
        station = self.body.girth_stations(posed)["r_wrist"]
        regions = self.body.region_weights()
        whole = girth(posed.vertices, self.body.faces, {**station, "minimum_weight": 0.5},
                      regions["r_forearm"] + regions["r_hand"])
        self.assertAlmostEqual(girth(posed.vertices, self.body.faces, station, regions[station["region"]]), whole, delta=0.2)

    def test_trunk_front_is_measured_from_the_hip_line(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        controls = self.body.fit_proportions(spec)["controls"]
        posed = self.body.pose({}, controls)
        front = self.body.trunk_front(posed)
        self.assertEqual(set(front), {"lower_belly", "belly", "waist", "ribs", "chest"})
        moved = mock.Mock(vertices=posed.vertices + [0.0, 0.0, 0.3], positions=posed.positions + [0.0, 0.0, 0.3],
                          rotations=posed.rotations)
        for name, value in self.body.trunk_front(moved).items():
            self.assertAlmostEqual(value, front[name], places=4)

    def test_trunk_width_and_depth_of_the_real_body_do_not_move_with_it(self):
        posed = self.body.pose({})
        moved = mock.Mock(vertices=posed.vertices + [0.2, 0.0, 0.3], positions=posed.positions + [0.2, 0.0, 0.3],
                          rotations=posed.rotations)
        for read in (self.body.trunk_width, self.body.trunk_depth):
            here = read(posed)
            for name, value in read(moved).items():
                self.assertAlmostEqual(value, here[name], places=4, msg=name)

    def test_landmarks_do_not_pose_the_body_again(self):
        posed = self.body.pose({"l_elbow_bend": 1.2})
        first = self.body.landmarks(posed)
        with mock.patch.object(self.body, "pose", side_effect=AssertionError("posed again")):
            again = self.body.landmarks(posed)
        rest = self.body.pose({}).rotations
        for name, (at, turn) in mhr_body.LANDMARKS.items():
            index = self.body.joint_names.index(turn)
            np.testing.assert_allclose(again[name][1], posed.rotations[index] @ rest[index].T, atol=1e-12)
            np.testing.assert_array_equal(again[name][0], first[name][0])

    def test_unknown_parameter_is_rejected(self):
        with self.assertRaisesRegex(KeyError, "elbow_typo"):
            self.body.pose({"elbow_typo": 1.0})

    def test_fits_commander_segments_and_reports_what_it_cannot_set(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        report = self.body.fit_proportions(spec)
        for name in ("stature", "upper_arm", "forearm", "thigh", "shank"):
            self.assertLess(abs(report["fitted"][name]["residual_cm"]), 0.1, name)
        self.assertIn("shoulder_breadth", report["unsupported"])
        joints = dict(zip(self.body.joint_names, self.body.pose({}, report["controls"]).positions))
        self.assertAlmostEqual(np.linalg.norm(joints["l_lowarm"] - joints["l_uparm"]), 0.288, places=3)

    def test_shoulder_height_is_fitted_without_changing_the_other_lengths(self):
        for stature, height in ((178, 141.0), (152, 122.0), (196, 158.0)):
            with self.subTest(stature=stature):
                spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
                scale = stature / spec["stature_cm"]["value"]
                spec["stature_cm"]["value"] = stature
                for segment in spec["segments_cm"].values():
                    segment["value"] *= scale
                spec["segments_cm"]["shoulder_height"] = {
                    "value": height, "low": height - 2, "high": height + 2, "source": "inferred"}
                report = self.body.fit_proportions(spec)
                for name in ("stature", "shoulder_height", "upper_arm", "forearm", "thigh", "shank"):
                    self.assertLess(abs(report["fitted"][name]["residual_cm"]), 0.1, name)
                self.assertNotIn("shoulder_height", report["unsupported"])
                posed = self.body.pose({}, report["controls"])
                floor = posed.vertices[:, 1].min()
                for side in "lr":
                    joint = posed.positions[self.body.joint_names.index(side + "_uparm")]
                    self.assertAlmostEqual(100 * (joint[1] - floor), height, delta=0.1)

    def test_shoulder_spacing_is_fitted_between_joint_centres(self):
        for stature, spacing in ((178, 38.7), (152, 31.0), (196, 44.0)):
            with self.subTest(stature=stature):
                spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
                scale = stature / spec["stature_cm"]["value"]
                spec["stature_cm"]["value"] = stature
                for segment in spec["segments_cm"].values():
                    segment["value"] *= scale
                spec["segments_cm"]["shoulder_spacing"] = {
                    "value": spacing, "low": spacing - 2, "high": spacing + 2, "source": "inferred"}
                report = self.body.fit_proportions(spec)
                self.assertNotIn("shoulder_spacing", report["unsupported"])
                self.assertIn("shoulder_breadth", report["unsupported"])
                for name, row in report["fitted"].items():
                    self.assertLess(abs(row["residual_cm"]), 0.1, name)
                joints = dict(zip(self.body.joint_names, self.body.pose({}, report["controls"]).positions))
                self.assertAlmostEqual(100 * np.linalg.norm(joints["l_uparm"] - joints["r_uparm"]), spacing, delta=0.1)

    def test_shoulder_spacing_is_left_alone_when_the_spec_omits_it(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        spec["segments_cm"].pop("shoulder_spacing", None)
        report = self.body.fit_proportions(spec)
        self.assertNotIn("shoulder_spacing", report["fitted"])
        self.assertNotIn("scale_shoulder_width", report["controls"])

    def test_shoulder_height_is_left_alone_when_the_spec_omits_it(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        spec["segments_cm"].pop("shoulder_height", None)
        report = self.body.fit_proportions(spec)
        self.assertNotIn("shoulder_height", report["fitted"])
        self.assertNotIn("scale_neck_length", report["controls"])


if __name__ == "__main__":
    unittest.main()
