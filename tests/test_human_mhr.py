"""Behavioral tests for the portable, offline MHR comparison entry point."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from tools.human_mhr import compare


RECIPE = Path(__file__).parents[1] / "recipes/people/commander-mhr.json"


class TestHumanMHR(unittest.TestCase):
    def test_recipe_pins_resources_and_separates_evidence_categories(self):
        recipe = json.loads(RECIPE.read_text())

        self.assertEqual(recipe["upstream"]["revision"], "eaa6b64da221e15cded4d0141bd85870beb5969d")
        self.assertEqual(recipe["assets"]["rig.npz"]["sha256"], "58edb549bda280c0f42a991b5d7f623cf5193c95afc524b252bf0c546de276b7")
        self.assertEqual(recipe["assets"]["lod1.npz"]["sha256"], "c49cbd7cb05938c9c650b8f52a267769b23eb3a901c4eba272a66336eedebef4")
        self.assertEqual(recipe["lod"], 1)
        self.assertEqual(recipe["coordinate_system"]["handedness"], "right")
        self.assertTrue(recipe["targets"]["observed_reference_features"])
        self.assertTrue(recipe["targets"]["inferred_guides"])
        self.assertTrue(recipe["targets"]["previous_generated_diagnostics"])
        self.assertIn("hero_shirtless.png", recipe["targets"]["shirtless_source"]["path"])
        encoded = RECIPE.read_text()
        self.assertNotIn("/home/", encoded)
        self.assertNotIn("scratch/", encoded)

    def test_resource_validation_requires_explicit_existing_repo_and_pinned_assets(self):
        with self.subTest("matching resources"):
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as temporary:
                tmp_path = Path(temporary)
                repo = tmp_path / "repo"
                assets = tmp_path / "assets"
                (repo / "mhr").mkdir(parents=True)
                (repo / "mhr" / "__init__.py").write_text("")
                assets.mkdir()
                file_contents = {"rig.npz": b"rig", "lod1.npz": b"lod"}
                for name, contents in file_contents.items():
                    (assets / name).write_bytes(contents)
                recipe = {"assets": {name: {"sha256": hashlib.sha256(contents).hexdigest()}
                                     for name, contents in file_contents.items()}}
                recipe_path = tmp_path / "recipe.json"
                recipe_path.write_text(json.dumps(recipe))

                resolved = compare.validate_resources(repo, assets, recipe_path)
                self.assertEqual(resolved, {"repo": repo.resolve(), "assets": assets.resolve()})

                (assets / "lod1.npz").write_bytes(b"unexpected")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch.*lod1.npz"):
                    compare.validate_resources(repo, assets, recipe_path)

    def test_summary_reports_native_topology_identity_pose_and_corrective_metrics(self):
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        neutral = np.zeros((1, 3, 3), dtype=np.float32)
        bent_off = np.ones((1, 3, 3), dtype=np.float32)
        bent_on = bent_off + np.array([[[0.0, 0.0, 0.25]]], dtype=np.float32)
        identity = np.zeros((1, 45), dtype=np.float32)

        report = compare.summarize_results(
            faces=faces,
            identity=identity,
            outputs={
                "neutral_on": (neutral, np.zeros((1, 1, 3), dtype=np.float32), 0.1),
                "neutral_off": (neutral, np.zeros((1, 1, 3), dtype=np.float32), 0.2),
                "bent_on": (bent_on, np.zeros((1, 1, 3), dtype=np.float32), 0.3),
                "bent_off": (bent_off, np.zeros((1, 1, 3), dtype=np.float32), 0.4),
            },
            joint_names=["root"],
        )

        self.assertEqual(report["identity"]["parameter_count"], 45)
        self.assertEqual(report["identity"]["nonzero_parameter_count"], 0)
        self.assertEqual(report["topology"], {"vertices": 3, "faces": 1, "joints": 1})
        self.assertAlmostEqual(report["measurements"]["bent_corrective_max_abs_cm"], 0.25)
        self.assertAlmostEqual(report["measurements"]["bent_corrective_mean_abs_cm"], 0.25 / 3)
        self.assertAlmostEqual(report["measurements"]["bent_pose_max_abs_cm"], 1.25)
        self.assertEqual(report["timings_seconds"], {
            "neutral_on": 0.1, "neutral_off": 0.2, "bent_on": 0.3, "bent_off": 0.4,
        })

    def test_cli_requires_external_resource_arguments(self):
        with self.assertRaises(SystemExit) as error:
            compare.main([])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
