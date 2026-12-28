"""A spec may carry fitted head shapes; the identity fit keeps them and only departs from them to slim a neck."""
import copy
import json
import os
import unittest
from pathlib import Path

import numpy as np

from tools.humanoid.character import Character
from tools.humanoid.spec import load_spec, validate_spec

ROOT = Path(__file__).resolve().parents[1]
FACE = [round(0.1 * (k % 7) - 0.3, 2) for k in range(20)]


def commander(**sections):
    data = json.loads((ROOT / "recipes/people/commander-humanoid.json").read_text())
    data.update(copy.deepcopy(sections))
    return data


class TestHeadShapeSpec(unittest.TestCase):
    def test_accepts_twenty_values_with_a_source(self):
        report = validate_spec(commander(head_shapes={"values": FACE, "source": "inferred"}))
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["head_shapes"]["values"], FACE)

    def test_rejects_bad_sections(self):
        for bad in ([], {"values": FACE}, {"values": FACE[:19], "source": "inferred"},
                    {"values": FACE[:19] + ["x"], "source": "inferred"},
                    {"values": FACE[:19] + [float("nan")], "source": "inferred"},
                    {"values": FACE[:19] + [3.5], "source": "inferred"},
                    {"values": FACE, "source": "guess"}, {"values": FACE, "source": "inferred", "extra": 1}):
            errors = validate_spec(commander(head_shapes=bad))["errors"]
            self.assertTrue(any(error.startswith("head_shapes") for error in errors), (bad, errors))


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "needs the MHR runtime")
class TestHeadShapeFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        cls.body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        cls.table = json.loads((ROOT / "recipes/people/muscles-humanoid.json").read_text())
        cls.fits = {}

    def fit(self, name, face):
        """Spec, girth report and identity of one fitted character; each is fitted once."""
        key = (name, face is not None)
        if key not in self.fits:
            spec, _ = load_spec(ROOT / f"recipes/people/{name}-humanoid.json")
            if face is not None:
                spec["head_shapes"] = {"values": face, "source": "inferred"}
            character = Character(self.body, spec, self.table)
            self.fits[key] = spec, character.girths, np.array(character.identity)
        return self.fits[key]

    def test_face_is_kept_when_the_neck_needs_no_slimming(self):
        _, _, identity = self.fit("commander", FACE)
        np.testing.assert_allclose(identity[20:40], FACE, atol=1e-9)

    def test_face_leaves_the_other_shapes_alone(self):
        _, _, plain = self.fit("commander", None)
        _, _, faced = self.fit("commander", FACE)
        np.testing.assert_allclose(faced[:20], plain[:20], atol=0.02)
        np.testing.assert_allclose(faced[40:], plain[40:], atol=0.02)

    def test_face_leaves_the_muscles_alone(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        plain = Character(self.body, spec, self.table)
        spec["head_shapes"] = {"values": FACE, "source": "inferred"}
        faced = Character(self.body, spec, self.table)
        self.assertEqual(faced.muscle_sizes, plain.muscle_sizes)
        self.assertEqual(faced.muscularity, plain.muscularity)

    def test_a_wrist_target_leaves_the_trunk_shape_alone(self):
        # A neck target may move the trunk: neck girth is evidence of how muscular the whole body is.
        spec, _ = load_spec(ROOT / "recipes/people/syreen-humanoid.json")
        Character(self.body, spec, self.table)
        trunk = self.body.identity[:20].copy()
        del spec["girths_cm"]["wrist"]
        Character(self.body, spec, self.table)
        np.testing.assert_allclose(self.body.identity[:20], trunk, atol=1e-3)

    def test_slim_neck_is_reached_near_the_given_face(self):
        spec, report, faced = self.fit("syreen", FACE)
        _, _, plain = self.fit("syreen", None)
        row, target = report["neck"], spec["girths_cm"]["neck"]
        self.assertTrue(target["low"] <= row["achieved_cm"] <= target["high"], row)
        self.assertLess(np.linalg.norm(faced[20:40] - FACE), np.linalg.norm(plain[20:40] - FACE))

    def test_face_is_kept_without_any_girth_target(self):
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        for section in ("girths_cm", "breadths_cm", "trunk_front_cm", "trunk_width_cm", "trunk_depth_cm"):
            spec.pop(section, None)
        spec["head_shapes"] = {"values": FACE, "source": "inferred"}
        Character(self.body, spec, self.table)
        np.testing.assert_allclose(self.body.identity[20:40], FACE, atol=1e-9)
        self.assertFalse(self.body.identity[:20].any())


if __name__ == "__main__":
    unittest.main()
