"""Limb and hip muscles drawn as outlines: where they lie, how they meet the skin, and how they follow a bend."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import cKDTree

from tests.test_humanoid_muscle import standing_body
from tools.humanoid.muscle import bind, girth

RECIPE = Path(__file__).parents[1] / "recipes/people/muscles-humanoid.json"
BONES = {"upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist"), "thigh": ("hip", "knee"), "calf": ("knee", "ankle")}
# muscle: (limb, middle of its side in degrees; 0 front, 90 outer side, 180 back, 270 inner side)
SIDES = {"biceps": ("upper_arm", 0), "triceps": ("upper_arm", 180), "brachioradialis": ("forearm", 75),
         "forearm_flexors": ("forearm", 330), "forearm_extensors": ("forearm", 160), "quadriceps": ("thigh", 15),
         "hamstrings": ("thigh", 180), "gastrocnemius": ("calf", 185), "tibialis_anterior": ("calf", 40)}
# Clearly muscular sizes in cm.
SIZES = {"biceps": 2.5, "triceps": 2.4, "brachioradialis": 1.4, "forearm_flexors": 2., "forearm_extensors": 1.8,
         "quadriceps": 1.9, "hamstrings": 2., "gastrocnemius": 2.1, "tibialis_anterior": 1.7, "gluteus_maximus": 3.}


class TestLimbOutlines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Five millimetres is the edge length of the fine render mesh, which the crease limit was read on.
        cls.vertices, cls.faces, cls.regions, cls.landmarks = standing_body(.005)
        cls.layer = bind(cls.vertices, cls.faces, cls.regions, cls.landmarks, json.loads(RECIPE.read_text()))

    def grown(self, *names, landmarks=None):
        sizes = {side + name: SIZES[name] for name in names for side in ("l_", "r_")}
        return 100 * np.linalg.norm(self.layer.offsets(sizes, landmarks), axis=1)

    def around(self, limb):
        """Skin of the left limb away from its ends, and its angle round the bone."""
        start, end = (self.landmarks["l_" + joint][0] for joint in BONES[limb])
        along = (start[1] - self.vertices[:, 1]) / (start[1] - end[1])
        skin = np.flatnonzero((self.regions["l_" + limb] > 0) & (along > .1) & (along < .9))
        away = self.vertices[skin] - start
        return skin, np.degrees(np.arctan2(away[:, 0], away[:, 2])) % 360

    def test_each_muscle_covers_its_side_and_leaves_the_opposite_side_bare(self):
        for name, (limb, middle) in SIDES.items():
            with self.subTest(name):
                skin, angle = self.around(limb)
                grown = self.grown(name)[skin]
                off = np.abs((angle - middle + 180) % 360 - 180)
                self.assertGreater(grown[off < 30].max(), .8 * SIZES[name])
                self.assertLess(grown[off > 140].max(), .05)

    def test_the_inner_face_of_the_shin_has_no_muscle(self):
        skin, angle = self.around("calf")
        grown = self.grown("gastrocnemius", "tibialis_anterior")[skin]
        self.assertLess(grown[(angle > 300) & (angle < 335)].max(), .15)

    def test_the_glute_stays_on_the_buttock(self):
        grown = self.grown("gluteus_maximus")
        self.assertGreater(grown[self.vertices[:, 2] < -.06].max(), .8 * SIZES["gluteus_maximus"])
        self.assertLess(grown[self.vertices[:, 2] > 0].max(), .05)

    def test_left_and_right_mirror(self):
        mirror = cKDTree(self.vertices).query(self.vertices * [-1, 1, 1])[1]
        grown = self.grown(*SIZES)
        self.assertLess(np.abs(grown - grown[mirror]).max(), .05)

    def test_no_hard_line_on_any_limb(self):
        """Eleven degrees read as a line on the calf in renders and seven as a soft shadow."""
        sizes = {side + name: size for name, size in SIZES.items() for side in ("l_", "r_")}
        sides = np.sort(np.concatenate((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]])), axis=1)
        order = np.lexsort(sides.T[::-1])
        sides, owner = sides[order], np.tile(np.arange(len(self.faces)), 3)[order]
        pair = np.flatnonzero((sides[1:] == sides[:-1]).all(1))

        def turns(skin):
            a, b, c = (skin[self.faces[:, k]] for k in range(3))
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
            return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[owner[pair]], n[owner[pair + 1]]), -1, 1)))

        added = turns(self.vertices + self.layer.offsets(sizes)) - turns(self.vertices)
        for limb in BONES:
            with self.subTest(limb):
                skin = np.zeros(len(self.vertices), dtype=bool)
                skin[self.around(limb)[0]] = True
                self.assertLess(np.percentile(added[skin[sides[pair]].all(1)], 99.5), 10.)

    def test_a_bending_elbow_thickens_the_biceps_and_thins_the_triceps_smoothly(self):
        peaks = {"biceps": [], "triceps": []}
        elbow, wrist = (self.landmarks["l_" + joint][0] for joint in ("elbow", "wrist"))
        for degrees in range(0, 131, 10):
            angle = np.radians(-degrees)
            turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
            bent = {**self.landmarks, "l_elbow": (elbow, turn), "l_wrist": (elbow + turn @ (wrist - elbow), turn)}
            for name, row in peaks.items():
                row.append(self.grown(name, landmarks=bent)[self.vertices[:, 0] > 0].max())
        self.assertGreater(peaks["biceps"][-1], 1.05 * peaks["biceps"][0])
        self.assertLess(peaks["triceps"][-1], .98 * peaks["triceps"][0])
        for row in peaks.values():
            self.assertLess(np.abs(np.diff(row)).max(), .25)

    def test_a_limb_tape_is_met_by_the_muscles_of_its_own_side(self):
        elbow, shoulder = (self.landmarks["l_" + joint][0] for joint in ("elbow", "shoulder"))
        station = {"center": shoulder + .6 * (elbow - shoulder), "normal": [0, 1, 0], "region": "l_upper_arm"}
        bare = girth(self.vertices, self.faces, station, self.regions["l_upper_arm"])
        fit = self.layer.fit_sizes({"l_biceps": bare + 4}, {"l_biceps": station})
        self.assertAlmostEqual(fit["stations"]["l_biceps"]["residual_cm"], 0, delta=.2)
        self.assertEqual({name for name, size in fit["sizes"].items() if size > .01}, {"l_biceps", "l_triceps"})

    def test_a_body_with_every_muscle_can_be_posed(self):
        sizes = dict.fromkeys(self.layer.muscles, 1.)
        np.testing.assert_allclose(self.layer.offsets(sizes, self.landmarks), self.layer.offsets(sizes), atol=1e-6)

    def test_no_face_turns_over(self):
        sizes = {side + name: size for name, size in SIZES.items() for side in ("l_", "r_")}
        self.assertEqual(self.layer.inverted_face_count(self.vertices + self.layer.offsets(sizes)), 0)


if __name__ == "__main__":
    unittest.main()
