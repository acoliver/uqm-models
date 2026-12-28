"""Tests for the general humanoid character spec and measurement layer.

The spec layer must work for any humanoid: no body-model import or
character-specific assumption may leak into tools/humanoid.
"""
from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path

import numpy as np

from tools.humanoid import load_spec, validate_spec
from tools.humanoid.measure import (
    ellipse_girth,
    length_interval,
    perpendicular_width,
    segment_length,
    silhouette_mask,
)


ROOT = Path(__file__).parents[1]
COMMANDER_SPEC = ROOT / "recipes" / "people" / "commander-humanoid.json"


def measurement(value, low, high, source="inferred"):
    return {"value": value, "low": low, "high": high, "source": source}


def base_spec(stature=170.0):
    return {
        "schema": "humanoid-spec.v1",
        "name": "test-humanoid",
        "stature_cm": measurement(stature, stature - 2, stature + 2, source="prior"),
        "sex": "female",
        "segments_cm": {},
        "girths_cm": {},
        "references": [],
    }


class TestSpecValidation(unittest.TestCase):
    def test_rejected_arm_ratio_triggers_warning(self):
        spec = base_spec()
        spec["segments_cm"] = {
            "upper_arm": measurement(25.00, 23.0, 27.0),
            "forearm": measurement(32.00, 30.0, 34.0),
        }
        report = validate_spec(spec)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(
            any("forearm" in w and "upper_arm" in w for w in report["warnings"]),
            report["warnings"],
        )
        self.assertEqual(report["accepted_warnings"], [])

    def test_arm_ratio_range_is_the_surveyed_one(self):
        for forearm, warns in ((25.5, True), (31.0, False), (32.6, False), (35.0, True)):
            with self.subTest(forearm=forearm):
                spec = base_spec()
                spec["segments_cm"] = {"upper_arm": measurement(31.0, 29.0, 33.0),
                                       "forearm": measurement(forearm, forearm - 2, forearm + 2)}
                self.assertEqual(any("forearm/upper_arm" in w for w in validate_spec(spec)["warnings"]), warns)

    def test_shank_thigh_ratio_outside_range_warns(self):
        spec = base_spec()
        spec["segments_cm"] = {
            "thigh": measurement(45.0, 43.0, 47.0),
            "shank": measurement(30.0, 28.0, 32.0),
        }
        report = validate_spec(spec)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(
            any("shank" in w and "thigh" in w for w in report["warnings"]),
            report["warnings"],
        )

    def test_commander_spec_loads_without_ratio_warning(self):
        spec, report = load_spec(COMMANDER_SPEC)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(spec["schema"], "humanoid-spec.v1")
        self.assertEqual(spec["name"], "commander")
        self.assertEqual(spec["stature_cm"]["value"], 178)
        self.assertEqual(spec["stature_cm"]["source"], "prior")
        self.assertEqual(spec["sex"], "male")
        self.assertEqual(spec["segments_cm"]["upper_arm"]["value"], 28.8)
        self.assertEqual(spec["segments_cm"]["upper_arm"]["source"], "prior")
        self.assertEqual(spec["segments_cm"]["forearm"]["value"], 29.1)
        self.assertEqual(spec["girths_cm"]["waist"]["value"], 80)
        self.assertEqual(spec["girths_cm"]["neck"]["value"], 44)
        for name in ("chest", "hips", "thigh", "calf"):
            girth = spec["girths_cm"][name]
            self.assertEqual(girth["source"], "inferred")
            self.assertLess(girth["low"], girth["value"])
            self.assertLess(girth["value"], girth["high"])
        self.assertEqual(spec["segments_cm"]["shoulder_breadth"]["source"], "prior")
        self.assertEqual(spec["segments_cm"]["shoulder_height"],
                         {"value": 143, "low": 141, "high": 145, "source": "inferred"})
        self.assertEqual(spec["segments_cm"]["shoulder_spacing"],
                         {"value": 38.7, "low": 34.3, "high": 43.1, "source": "inferred"})
        self.assertEqual(set(spec["breadths_cm"]), {"back_width", "chest_depth", "deltoid_reach"})
        for name, row in spec["breadths_cm"].items():
            self.assertEqual(row["source"], "inferred", name)
        self.assertEqual(
            [ref["image"] for ref in spec["references"]],
            [
                "characters/races/commander/hero_shirtless.png",
                "characters/races/commander/hero.png",
                "characters/races/commander_body/turnaround.png",
            ],
        )
        for ref in spec["references"]:
            self.assertFalse(Path(ref["image"]).is_absolute())
            self.assertIn("view", ref)
            self.assertIn("role", ref)
        # Prior-filled segments exist; segments without a fraction stay missing.
        self.assertEqual(spec["segments_cm"]["hand"]["source"], "prior")
        self.assertIn("foot", report["missing"])
        self.assertNotIn("shoulder_breadth", report["missing"])
        self.assertIn("head_height", report["missing"])

    def test_prior_filling_at_two_statures(self):
        for stature, expected in (
            (160.0, {"upper_arm": 25.92, "forearm": 25.76, "hand": 17.28,
                     "thigh": 39.20, "shank": 39.36}),
            (190.0, {"upper_arm": 30.78, "forearm": 30.59, "hand": 20.52,
                     "thigh": 46.55, "shank": 46.74}),
        ):
            with self.subTest(stature=stature):
                report = validate_spec(base_spec(stature=stature))
                self.assertTrue(report["valid"], report["errors"])
                self.assertEqual(report["warnings"], [])
                for name, value in expected.items():
                    filled = report["filled"][name]
                    self.assertEqual(filled["source"], "prior")
                    self.assertAlmostEqual(filled["value"], value)
                    self.assertLessEqual(filled["low"], filled["value"])
                    self.assertLessEqual(filled["value"], filled["high"])
                self.assertEqual(
                    set(report["missing"]),
                    {"foot", "shoulder_breadth", "shoulder_height", "shoulder_spacing", "hip_breadth", "torso", "neck", "head_height"},
                )

    def test_explicit_segment_is_not_overwritten_by_prior(self):
        spec = base_spec(stature=160.0)
        spec["segments_cm"]["upper_arm"] = measurement(31.0, 29.0, 33.0, source="observed")
        report = validate_spec(spec)
        self.assertEqual(report["spec"]["segments_cm"]["upper_arm"]["value"], 31.0)
        self.assertNotIn("upper_arm", report["filled"])

    def test_breadths_are_optional_and_validated(self):
        self.assertTrue(validate_spec(base_spec())["valid"])
        spec = base_spec()
        spec["breadths_cm"] = {"back_width": measurement(39.0, 37.0, 41.0),
                               "chest_depth": measurement(28.0, 25.0, 31.0),
                               "deltoid_reach": measurement(7.0, 6.0, 8.0)}
        report = validate_spec(spec)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["breadths_cm"], spec["breadths_cm"])

    def test_muscle_sizes_are_optional_and_validated(self):
        self.assertTrue(validate_spec(base_spec())["valid"])
        spec = base_spec()
        spec["muscle_sizes_cm"] = {
            "rectus_abdominis": measurement(0.8, 0.3, 1.4),
            "external_oblique": measurement(0.7, 0.3, 1.3),
            "erector_spinae": measurement(0.9, 0.4, 1.5),
        }
        report = validate_spec(spec)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["muscle_sizes_cm"], spec["muscle_sizes_cm"])

    def test_bad_muscle_sizes_are_errors(self):
        cases = [
            ({"biceps": measurement(1.0, 0.5, 2.0)}, "unknown muscle size: biceps"),
            ({"rectus_abdominis": measurement(0.8, 0.9, 1.4)}, "muscle_sizes_cm.rectus_abdominis.low"),
            ({"rectus_abdominis": measurement(1.6, 0.3, 1.4)}, "muscle_sizes_cm.rectus_abdominis.value"),
            ({"rectus_abdominis": measurement(0.8, 0.3, 1.4, source="guessed")}, "muscle_sizes_cm.rectus_abdominis.source"),
            ({"rectus_abdominis": measurement(0.0, 0.3, 1.4)}, "muscle_sizes_cm.rectus_abdominis.value"),
            ([], "muscle_sizes_cm must be an object"),
        ]
        for value, message in cases:
            with self.subTest(message=message):
                spec = base_spec()
                spec["muscle_sizes_cm"] = value
                report = validate_spec(spec)
                self.assertFalse(report["valid"])
                self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_bad_breadths_are_errors(self):
        for value, message in (({"wingspan": measurement(39.0, 37.0, 41.0)}, "unknown breadth: wingspan"),
                               ({"back_width": measurement(39.0, 40.0, 41.0)}, "breadths_cm.back_width.low"),
                               ([], "breadths_cm must be an object")):
            with self.subTest(message=message):
                spec = base_spec()
                spec["breadths_cm"] = value
                report = validate_spec(spec)
                self.assertFalse(report["valid"])
                self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_trunk_front_is_optional_and_may_lie_behind_the_hip_line(self):
        self.assertTrue(validate_spec(base_spec())["valid"])
        spec = base_spec()
        spec["trunk_front_cm"] = {"lower_belly": measurement(0.4, -1.6, 2.4),
                                  "belly": measurement(-0.9, -2.9, 1.1),
                                  "waist": measurement(0.0, -2.0, 2.0),
                                  "ribs": measurement(-0.9, -2.9, -0.1),
                                  "chest": measurement(2.8, 1.8, 3.8)}
        report = validate_spec(spec)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["trunk_front_cm"], spec["trunk_front_cm"])

    def test_bad_trunk_fronts_are_errors(self):
        for value, message in (({"collar": measurement(0.0, -2.0, 2.0)}, "unknown trunk front: collar"),
                               ({"belly": measurement(-0.9, -0.5, 1.1)}, "trunk_front_cm.belly.low"),
                               ({"belly": measurement(1.5, -2.9, 1.1)}, "trunk_front_cm.belly.value"),
                               ({"belly": measurement(-0.9, -2.9, 1.1, source="guessed")}, "trunk_front_cm.belly.source"),
                               ({"belly": measurement(float("nan"), -2.9, 1.1)}, "trunk_front_cm.belly.value"),
                               ([], "trunk_front_cm must be an object")):
            with self.subTest(message=message):
                spec = base_spec()
                spec["trunk_front_cm"] = value
                report = validate_spec(spec)
                self.assertFalse(report["valid"])
                self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_trunk_width_and_depth_are_optional(self):
        self.assertTrue(validate_spec(base_spec())["valid"])
        spec = base_spec()
        spec["trunk_width_cm"] = {name: measurement(30.0, 28.5, 31.5)
                                  for name in ("lower_belly", "belly", "waist", "ribs")}
        spec["trunk_depth_cm"] = {"chest": measurement(23.5, 22.5, 24.5), "waist": measurement(20.6, 19.6, 21.6)}
        report = validate_spec(spec)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["trunk_width_cm"], spec["trunk_width_cm"])
        self.assertEqual(report["spec"]["trunk_depth_cm"], spec["trunk_depth_cm"])

    def test_bad_trunk_widths_and_depths_are_errors(self):
        for section, noun, unknown, name in (("trunk_width_cm", "trunk width", "chest", "belly"),
                                             ("trunk_depth_cm", "trunk depth", "belly", "waist")):
            for value, message in (({unknown: measurement(30.0, 28.0, 32.0)}, f"unknown {noun}: {unknown}"),
                                   ({name: measurement(0.0, -1.0, 1.0)}, f"{section}.{name}.value must be finite and positive"),
                                   ({name: measurement(30.0, 31.0, 32.0)}, f"{section}.{name}.low"),
                                   ({name: measurement(33.0, 28.0, 32.0)}, f"{section}.{name}.value"),
                                   ({name: measurement(30.0, 28.0, 32.0, source="guessed")}, f"{section}.{name}.source"),
                                   ({name: measurement(float("nan"), 28.0, 32.0)}, f"{section}.{name}.value"),
                                   ({name: 30.0}, f"{section}.{name} must be an object"),
                                   ([], f"{section} must be an object")):
                with self.subTest(message=message):
                    spec = base_spec()
                    spec[section] = value
                    report = validate_spec(spec)
                    self.assertFalse(report["valid"])
                    self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_bust_and_underbust_are_girths(self):
        spec = base_spec()
        spec["girths_cm"] = {"bust": measurement(90.0, 86.0, 94.0), "underbust": measurement(75.0, 71.0, 79.0)}
        report = validate_spec(spec)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["spec"]["girths_cm"], spec["girths_cm"])

    def test_bad_bust_and_underbust_are_errors(self):
        chest, bust, underbust = measurement(88.0, 83.0, 94.0), measurement(90.0, 86.0, 94.0), measurement(75.0, 71.0, 79.0)
        together = "bust and girths_cm.underbust must be given together"
        for girths, message in (({"chest": chest, "bust": bust, "underbust": underbust}, "chest or bust, not both"),
                                ({"bust": bust}, together),
                                ({"underbust": underbust}, together),
                                ({"chest": chest, "underbust": underbust}, together),
                                ({"bust": underbust, "underbust": underbust}, "bust must exceed girths_cm.underbust"),
                                ({"bust": underbust, "underbust": bust}, "bust must exceed girths_cm.underbust"),
                                ({"bust": 90.0, "underbust": underbust}, "girths_cm.bust must be an object")):
            with self.subTest(girths=girths):
                spec = base_spec()
                spec["girths_cm"] = girths
                report = validate_spec(spec)
                self.assertFalse(report["valid"])
                self.assertTrue(any(message in error for error in report["errors"]), report["errors"])

    def test_validate_spec_does_not_mutate_input(self):
        spec = base_spec()
        snapshot = copy.deepcopy(spec)
        validate_spec(spec)
        self.assertEqual(spec, snapshot)

    def test_stylized_spec_marks_ratio_warnings_accepted(self):
        spec = base_spec()
        spec["segments_cm"] = {
            "upper_arm": measurement(25.00, 23.0, 27.0),
            "forearm": measurement(32.00, 30.0, 34.0),
        }
        spec["stylized"] = True
        spec["stylized_reason"] = "alien humanoid with unusually long forearms"
        report = validate_spec(spec)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["warnings"])
        self.assertEqual(report["accepted_warnings"], report["warnings"])

    def test_stylized_without_reason_is_an_error(self):
        spec = base_spec()
        spec["stylized"] = True
        report = validate_spec(spec)
        self.assertFalse(report["valid"])
        self.assertTrue(any("stylized" in e for e in report["errors"]), report["errors"])

    def test_bad_inputs_are_errors(self):
        cases = {}

        spec = base_spec(); spec["schema"] = "other.v1"; cases["wrong schema"] = spec
        spec = base_spec(); del spec["name"]; cases["missing name"] = spec
        spec = base_spec(); spec["surprise"] = 1; cases["unknown top field"] = spec
        spec = base_spec(); spec["stature_cm"]["value"] = 0; cases["non-positive stature"] = spec
        spec = base_spec(); spec["stature_cm"]["value"] = -10; cases["negative stature"] = spec
        spec = base_spec(); spec["stature_cm"]["value"] = math.inf; cases["infinite value"] = spec
        spec = base_spec(); spec["stature_cm"]["value"] = math.nan; cases["nan value"] = spec
        spec = base_spec(); spec["stature_cm"]["value"] = True; cases["bool value"] = spec
        spec = base_spec(); spec["stature_cm"]["low"] = 200; cases["low above value"] = spec
        spec = base_spec(); spec["stature_cm"]["high"] = 100; cases["value above high"] = spec
        spec = base_spec(); spec["stature_cm"]["source"] = "guessed"; cases["unknown source"] = spec
        spec = base_spec(); del spec["stature_cm"]["low"]; cases["missing low"] = spec
        spec = base_spec(); spec["stature_cm"]["unit"] = "cm"; cases["unknown measurement key"] = spec
        spec = base_spec(); spec["segments_cm"]["elbow"] = measurement(10.0, 9.0, 11.0)
        cases["unknown segment"] = spec
        spec = base_spec(); spec["girths_cm"]["ankle2"] = measurement(10.0, 9.0, 11.0)
        cases["unknown girth"] = spec
        spec = base_spec()
        spec["references"] = [{"image": "/abs/path.png", "view": "front", "role": "posed"}]
        cases["absolute reference path"] = spec
        spec = base_spec()
        spec["references"] = [{"image": "rel.png", "view": "front"}]
        cases["reference missing role"] = spec
        spec = base_spec()
        spec["references"] = [{"image": "rel.png", "view": "front", "role": "posed", "extra": 1}]
        cases["unknown reference key"] = spec
        spec = base_spec(); spec["segments_cm"] = []; cases["segments not a dict"] = spec

        for label, bad in cases.items():
            with self.subTest(label=label):
                report = validate_spec(bad)
                self.assertFalse(report["valid"], label)
                self.assertTrue(report["errors"], label)


class TestMeasure(unittest.TestCase):
    def _figure(self, shape=(60, 60), rows=slice(10, 50), cols=slice(20, 40)):
        image = np.full(shape, 255, dtype=np.uint8)
        image[rows, cols] = 30
        return image

    def test_silhouette_mask_finds_dark_figure_on_white(self):
        mask = silhouette_mask(self._figure(), 200)
        self.assertEqual(mask.shape, (60, 60))
        self.assertEqual(int(mask.sum()), 40 * 20)
        self.assertTrue(mask[10, 20])
        self.assertFalse(mask[0, 0])

    def test_silhouette_mask_respects_threshold(self):
        image = np.full((10, 10), 255, dtype=np.uint8)
        image[2:4, 2:4] = 150
        self.assertEqual(int(silhouette_mask(image, 200).sum()), 4)
        self.assertEqual(int(silhouette_mask(image, 100).sum()), 0)

    def test_segment_length_known_values(self):
        self.assertAlmostEqual(segment_length((0, 0), (3, 4), 0.5), 2.5)
        self.assertAlmostEqual(segment_length((20, 10), (20, 50), 0.5), 20.0)

    def test_perpendicular_width_known_rectangle(self):
        mask = silhouette_mask(self._figure(), 200)
        # Figure is 20 px wide; direction along the figure axis (vertical).
        self.assertAlmostEqual(perpendicular_width(mask, (30, 30), (0, 1), 0.5), 10.0)
        # Direction along x gives the 40 px height.
        self.assertAlmostEqual(perpendicular_width(mask, (30, 30), (1, 0), 0.5), 20.0)

    def test_perpendicular_width_at_image_border_is_safe(self):
        # Figure touches the left border (columns 0..29).
        mask = silhouette_mask(self._figure(cols=slice(0, 30)), 200)
        self.assertAlmostEqual(perpendicular_width(mask, (15, 30), (0, 1), 0.5), 15.0)

    def test_perpendicular_width_outside_mask_is_zero(self):
        mask = silhouette_mask(self._figure(), 200)
        self.assertEqual(perpendicular_width(mask, (5, 5), (0, 1), 0.5), 0.0)

    def test_ellipse_girth_circle(self):
        self.assertAlmostEqual(ellipse_girth(20.0, 20.0), 20.0 * math.pi, places=9)

    def test_ellipse_girth_ellipse(self):
        # Ramanujan for semi-axes 10 and 5: pi * (45 - sqrt(35 * 25)).
        expected = math.pi * (45.0 - math.sqrt(35.0 * 25.0))
        self.assertAlmostEqual(ellipse_girth(20.0, 10.0), expected, places=9)

    def test_length_interval_zero_sigma_is_exact(self):
        interval = length_interval((0, 0), (3, 4), 0.0, 0.5, seed=1)
        self.assertEqual(interval, {"p5": 2.5, "p50": 2.5, "p95": 2.5})

    def test_length_interval_spread_and_deterministic(self):
        first = length_interval((0, 0), (40, 0), 2.0, 0.5, seed=42)
        second = length_interval((0, 0), (40, 0), 2.0, 0.5, seed=42)
        self.assertEqual(first, second)
        self.assertLess(first["p5"], first["p50"])
        self.assertLess(first["p50"], first["p95"])
        self.assertAlmostEqual(first["p50"], 20.0, delta=1.0)

    def test_measure_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            segment_length((0, 0), (1, 1), 0.0)
        with self.assertRaises(ValueError):
            segment_length((0, 0), (math.inf, 1), 1.0)
        with self.assertRaises(ValueError):
            perpendicular_width(np.ones((5, 5), dtype=bool), (2, 2), (0, 0), 1.0)
        with self.assertRaises(ValueError):
            ellipse_girth(0.0, 10.0)
        with self.assertRaises(ValueError):
            length_interval((0, 0), (1, 1), -1.0, 1.0, seed=1)


if __name__ == "__main__":
    unittest.main()
