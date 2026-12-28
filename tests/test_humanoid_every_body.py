"""Every shipped body spec through every shared pose, with one code path and one set of limits.

Specs and poses are found by file name, so a new body is tested without editing this file.
Set HUMANOID_SUITE_OUT to a folder to keep the posed meshes and reports for review.
"""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from tools.humanoid.character import Character
from tools.humanoid.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]
PEOPLE = ROOT / "recipes/people"
SPECS = sorted(path for path in PEOPLE.glob("*-humanoid.json")
               if json.loads(path.read_text()).get("schema") == "humanoid-spec.v1")
# A goal with a camera reproduces one picture of one character, so it is not a shared pose.
POSES = [path for path in sorted((PEOPLE / "poses").glob("*.json")) if "camera" not in json.loads(path.read_text())]


class TestSuiteCoverage(unittest.TestCase):
    def test_there_are_several_bodies_and_poses(self):
        self.assertGreaterEqual(len(SPECS), 3, [path.name for path in SPECS])
        self.assertGreaterEqual(len(POSES), 7, [path.name for path in POSES])


# Targets a body is known to miss. The fit has to report each one, and any other miss fails.
# test-build is a survey record that nothing was tuned on; its ankles come out .07 cm under their range.
KNOWN_MISSES = {"test-build": {"girths_cm.l_ankle", "girths_cm.r_ankle"}}


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestEveryBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        table = json.loads((PEOPLE / "muscles-humanoid.json").read_text())
        cls.characters = {}
        for path in SPECS:
            spec, _ = load_spec(path)
            # Fitting changes the identity a body holds, so each spec gets its own.
            body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
            cls.characters[spec["name"]] = Character(body, spec, table)

    def test_every_measurement_is_in_range_or_a_known_miss(self):
        for name, character in self.characters.items():
            sections = {"girths_cm": character.girths, "breadths_cm": character.breadths,
                        **{section + "_cm": rows for section, rows in character.trunk.items()}}
            missed = {f"{section}.{measure}" for section, rows in sections.items()
                      for measure, row in rows.items() if not row["within"]}
            with self.subTest(name):
                self.assertEqual(missed, KNOWN_MISSES.get(name, set()))
                self.assertEqual(set(character.conflicts), missed)

    def test_every_body_reaches_every_pose_cleanly(self):
        out = os.environ.get("HUMANOID_SUITE_OUT")
        for name, character in self.characters.items():
            for path in POSES:
                solved = character.solve(json.loads(path.read_text()), starts=2, steps=200)
                posed = character.pose(solved["parameters"], contact=True, pose_report=solved["pose"])
                report = posed.report
                faults = {"reached": report["pose"]["reached"], "crossings": report["crossings"]["after_contact"],
                          **{key: report["contact"].get(key) for key in
                             ("settled", "folded_faces", "solver_fault_faces", "max_displacement_m")}}
                if out:
                    stem = Path(out) / f"{name}_{path.stem}"
                    np.savez_compressed(f"{stem}.npz", vertices=posed.vertices, faces=character.body.faces)
                    Path(f"{stem}.json").write_text(json.dumps(
                        {**report, "parameters": solved["parameters"]}, indent=1, default=float))
                with self.subTest(name, pose=path.stem):
                    self.assertTrue(report["accepted"], faults)


if __name__ == "__main__":
    unittest.main(verbosity=2)
