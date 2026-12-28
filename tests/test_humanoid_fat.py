"""Body fat: estimated from the fitted skin, and laid over the muscles so that their relief softens."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import cKDTree

from tests.test_humanoid_muscle import standing_body
from tools.humanoid import priors
from tools.humanoid.muscle import bind

ROOT = Path(__file__).parents[1]
RECIPE = ROOT / "recipes/people/muscles-humanoid.json"
SIZES = {side + name: size for side in ("l_", "r_") for name, size in
         (("rectus_abdominis", 1.2), ("external_oblique", 1.), ("biceps", 2.5), ("triceps", 2.4), ("gastrocnemius", 2.))}
COVER = {"torso": 2.8, "upper_arm": 1.2, "forearm": 1.2, "thigh": 1.2, "calf": .8}


class TestFatEstimate(unittest.TestCase):
    def test_navy_formula_gives_published_scale_values(self):
        # One ANSUR II man and one set of female girths, worked out by hand from Hodgdon and Beckett 1984.
        self.assertAlmostEqual(priors.body_fat("male", 175.5, neck=40.7, navel=103., waist=99., hips=105.6), 27.4, delta=.1)
        self.assertAlmostEqual(priors.body_fat("female", 172., neck=32., navel=80., waist=67., hips=101.), 24.6, delta=.1)

    def test_girths_outside_the_formula_give_no_estimate(self):
        self.assertIsNone(priors.body_fat("male", 178., neck=80., navel=79., waist=79., hips=100.))
        self.assertIsNone(priors.body_fat(None, 178., neck=40., navel=90., waist=85., hips=100.))

    def test_thickness_matches_the_medians_it_was_derived_from(self):
        self.assertAlmostEqual(priors.fat_thickness("male", 16.6)["torso"], 1.39, delta=.1)
        self.assertAlmostEqual(priors.fat_thickness("female", 31.7)["torso"], 2.82, delta=.15)

    def test_a_lean_body_has_no_cover_and_limbs_have_less_than_the_belly(self):
        self.assertEqual(max(priors.fat_thickness("male", 6.4).values()), 0)
        for sex in ("male", "female"):
            thin, thick = priors.fat_thickness(sex, 25.), priors.fat_thickness(sex, 35.)
            for region in ("upper_arm", "forearm", "thigh", "calf"):
                self.assertLess(thin[region], thin["torso"])
                self.assertLess(thin[region], thick[region])


class TestFatCover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vertices, cls.faces, cls.regions, cls.landmarks = standing_body(.01)
        recipe = json.loads(RECIPE.read_text())
        cls.bare = bind(cls.vertices, cls.faces, cls.regions, cls.landmarks, recipe)
        cls.covered = bind(cls.vertices, cls.faces, cls.regions, cls.landmarks, recipe)
        cls.covered.cover(COVER)
        cls.before, cls.after = (100 * np.linalg.norm(layer.offsets(SIZES), axis=1) for layer in (cls.bare, cls.covered))

    def test_relief_down_the_belly_softens(self):
        line = np.flatnonzero((np.abs(self.vertices[:, 0] - .045) < .007) & (self.vertices[:, 2] > 0)
                              & (self.vertices[:, 1] > 1.) & (self.vertices[:, 1] < 1.3) & (self.regions["torso"] > 0))
        height = self.vertices[line, 1]
        relief = lambda grown: max(np.ptp(grown[line][np.abs(height - h) < .03]) for h in height)
        self.assertGreater(relief(self.before), .4)
        self.assertLess(relief(self.after), .5 * relief(self.before))

    def test_muscle_volume_is_kept(self):
        a, b, c = (self.vertices[self.faces[:, k]] for k in range(3))
        area = np.zeros(len(self.vertices))
        for k in range(3):
            np.add.at(area, self.faces[:, k], np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6)
        self.assertAlmostEqual((area * self.after).sum() / (area * self.before).sum(), 1, delta=.1)

    def test_no_cover_changes_nothing(self):
        layer = bind(self.vertices, self.faces, self.regions, self.landmarks, json.loads(RECIPE.read_text()))
        layer.cover(dict.fromkeys(COVER, 0.))
        np.testing.assert_array_equal(layer.offsets(SIZES), self.bare.offsets(SIZES))

    def test_left_and_right_mirror(self):
        mirror = cKDTree(self.vertices).query(self.vertices * [-1, 1, 1])[1]
        self.assertLess(np.abs(self.after - self.after[mirror]).max(), .05)

    def test_no_face_turns_over(self):
        self.assertEqual(self.covered.inverted_face_count(self.vertices + self.covered.offsets(SIZES)), 0)


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestFittedFat(unittest.TestCase):
    def character(self, name):
        from tools.humanoid.character import Character
        from tools.humanoid.mhr_body import MHRBody
        from tools.humanoid.spec import load_spec
        spec, _ = load_spec(ROOT / f"recipes/people/{name}-humanoid.json")
        return Character(MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"]), spec, json.loads(RECIPE.read_text()))

    def relief_kept(self, character):
        """Share of the trunk's muscle relief left under the fat: growth differences across mesh edges, 95th percentile."""
        layer, edges = character.muscles, character._girth_edges
        trunk = (character.body.region_weights()["torso"][edges] > .9).all(axis=1)
        def relief():
            grown = np.linalg.norm(layer.offsets(character.muscle_sizes), axis=1)
            return np.percentile(np.abs(np.diff(grown[edges[trunk]], axis=1)), 95)
        covered = relief()
        layer.cover({})
        bare = relief()
        layer.cover(character.fat_cover)
        return covered / bare

    def test_a_heavy_body_is_covered_and_keeps_its_girths(self):
        character = self.character("test-build")
        # 27.4 percent from the navel girth in his ANSUR record, which his spec leaves out; 3.5 is the formula's error.
        self.assertAlmostEqual(character.body_fat, 27.4, delta=3.5)
        self.assertGreater(character.fat_cover["torso"], 2.)
        self.assertLess(self.relief_kept(character), .7)
        for name in ("neck", "chest", "hips", "l_calf"):
            self.assertTrue(character.girths[name]["within"], (name, character.girths[name]))

    def test_a_lean_body_keeps_its_relief(self):
        character = self.character("commander")
        self.assertGreater(self.relief_kept(character), .9)


if __name__ == "__main__":
    unittest.main()
