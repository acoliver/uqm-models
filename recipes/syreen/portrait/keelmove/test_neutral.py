import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from keelmove import neutral, oral
from opal.skin import skin_render


class NeutralMouthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uv, _ = skin_render.still.face_map()

    def test_coupled_halfspaces_require_global_convergence(self):
        # The second projection moves x below the first constraint's bound.
        constraints = [
            (np.asarray(((0,),)), np.asarray(((1.0,),)), np.asarray((1.0,))),
            (np.asarray(((0, 1),)), np.asarray(((-1.0, 1.0),)), np.asarray((1.0,))),
        ]
        projected = neutral._project_halfspaces(np.zeros(2), constraints)
        values = np.asarray([np.dot(coefficients[0], projected[indices[0]])
                             for indices, coefficients, _ in constraints])
        limits = np.asarray([limit[0] for _, _, limit in constraints])
        self.assertTrue(np.all(values >= limits - 1e-8), (values, limits))
        self.assertGreater(np.linalg.norm(projected), 1.0)

        feasible = np.asarray((1.0, 2.0))
        unchanged = neutral._project_halfspaces(feasible.copy(), constraints)
        np.testing.assert_array_equal(unchanged, feasible)

    def test_default_removes_corner_bias_and_smirk_is_opt_in(self):
        reference = oral._head_local("003", 0)[0]
        corrected = neutral.correct(reference, self.uv, reference)
        smirk = neutral.correct(reference, self.uv, reference, smirk=1.0)

        old_bias = neutral.corner_bias(reference, self.uv)
        new_bias = neutral.corner_bias(corrected, self.uv)
        self.assertGreater(abs(old_bias), 0.5)
        self.assertLessEqual(abs(new_bias), 0.35)
        np.testing.assert_allclose(neutral.correct(reference, self.uv, reference), corrected,
                                   atol=0, rtol=0)
        self.assertGreater(abs(neutral.corner_bias(smirk, self.uv)), abs(new_bias) + 0.3)

    def test_oral_api_exposes_the_old_smirk_as_an_opt_in_control(self):
        neutral_body = oral.corrected_body("003", 0)
        smirk_body = oral.corrected_body("003", 0, smirk=1.0)
        np.testing.assert_allclose(neutral_body, oral.geometry("003", 0)["v"][:len(neutral_body)],
                                   atol=5e-5, rtol=0)
        self.assertGreater(float(np.max(np.linalg.norm(smirk_body - neutral_body, axis=1))), 0.5)

    def test_field_is_registered_and_confined_to_lip_atlas_region(self):
        reference = oral._head_local("040", 0)[0]
        delta = neutral.correction(reference, self.uv)
        changed = np.linalg.norm(delta, axis=1) > 1e-8
        lip_uv = ((self.uv[:, 0] >= 610) & (self.uv[:, 0] <= 935) &
                  (self.uv[:, 1] >= 655) & (self.uv[:, 1] <= 865))
        self.assertGreater(np.count_nonzero(changed), 4)
        self.assertTrue(np.all(lip_uv[changed]))
        self.assertTrue(np.all(delta[~changed] == 0.0))

    def test_fixed_neutral_field_preserves_native_speech_deltas(self):
        closed = oral._head_local("003", 16)[0]
        opened = oral._head_local("003", 14)[0]
        reference = oral._head_local("003", 0)[0]
        original_delta = opened - closed
        corrected_delta = (neutral.correct(opened, self.uv, reference) -
                           neutral.correct(closed, self.uv, reference))
        np.testing.assert_allclose(corrected_delta, original_delta, atol=1e-6, rtol=0)

    def test_actual_geometry_uses_corrected_local_pose_and_preserves_exterior(self):
        for key, frame in (("003", 0), ("003", 14), ("003", 16),
                           ("040", 3), ("040", 29), ("040", 113)):
            raw = oral._study(key)["v"][frame]
            local = oral._head_local(key, frame)[0]
            reference = oral._head_local(key, 0)[0]
            absolute, _, _ = oral.head_transform(int(oral._study(key)["indices"][frame]))
            bind = oral._body()["studio_rest_head_state"]
            corrected_local = oral._safe_lip_pose(
                local, neutral.correct(local, self.uv, reference), oral._study(key)["weights"][frame, 0], 0.0)
            world_delta = (absolute * Rotation.from_quat(bind[3:7]).inv()).apply(
                corrected_local - local)
            actual = oral.geometry(key, frame)["v"][:len(raw)]
            np.testing.assert_allclose(actual, raw + world_delta, atol=2e-4, rtol=0)
            exterior = ((self.uv[:, 0] < 610) | (self.uv[:, 0] > 935) |
                        (self.uv[:, 1] < 655) | (self.uv[:, 1] > 865))
            np.testing.assert_array_equal(actual[exterior], raw[exterior])

    def test_native_neutral_seam_relaxes_right_and_preserves_left(self):
        reference = oral._head_local("040", 0)[0]
        corrected = neutral.correct(reference, self.uv, reference)
        left, raised_right = 3690, 697
        self.assertLess(reference[left, 0], 0.0)
        self.assertGreater(reference[raised_right, 0], 0.0)
        self.assertGreater(reference[raised_right, 1] - reference[left, 1], 1.6)
        self.assertLessEqual(corrected[raised_right, 1] - corrected[left, 1], 0.55)
        self.assertLessEqual(abs(neutral.corner_bias(corrected, self.uv)), 0.35)
        self.assertLess(abs(corrected[left, 1] - reference[left, 1]), 0.12)

    def test_right_arc_relaxes_in_eye_relative_front_and_quarter_projections(self):
        reference = oral._head_local("040", 0)[0]
        corrected = neutral.correct(reference, self.uv, reference)
        for yaw in (0.0, 35.0):
            camera = skin_render.still.camera(oral._body(), "portrait", yaw)[1]
            source = reference @ camera[:3] + camera[3]
            result = corrected @ camera[:3] + camera[3]
            right = source[697, :2] - source[2747, :2]
            right_after = result[697, :2] - result[2747, :2]
            self.assertGreater(float(right_after[1]), float(right[1]) + 0.25)
            pixels_per_mm = float(np.linalg.norm(camera[1, :2]))
            projected_vertex_delta = result[697, :2] - source[697, :2]
            displacement_mm = float(np.linalg.norm(projected_vertex_delta)) / pixels_per_mm
            self.assertGreaterEqual(displacement_mm, 1.3)

    def test_geometry_constrained_field_preserves_original_face_orientation(self):
        faces = oral.body_faces()
        for key in ("003", "040"):
            study = oral._study(key)
            for frame, native in enumerate(study["v"]):
                new_body = oral.corrected_body(key, frame)
                source = native.astype(np.float64, copy=False)
                corrected = new_body.astype(np.float64, copy=False)
                source_triangles = source[faces]
                corrected_triangles = corrected[faces]
                source_normal = np.cross(source_triangles[:, 1] - source_triangles[:, 0],
                                         source_triangles[:, 2] - source_triangles[:, 0])
                new_normal = np.cross(corrected_triangles[:, 1] - corrected_triangles[:, 0],
                                      corrected_triangles[:, 2] - corrected_triangles[:, 0])
                signed_area = np.einsum("ij,ij->i", source_normal, new_normal)
                original_area = np.einsum("ij,ij->i", source_normal, source_normal)
                ratio = signed_area / original_area
                self.assertTrue(np.all(ratio >= 0.15),
                                (key, frame, float(np.min(ratio))))

    def test_registered_field_preserves_smirk_and_exterior(self):
        reference = oral._head_local("040", 0)[0]
        base = neutral.correct(reference, self.uv, reference)
        smirk = neutral.correct(reference, self.uv, reference, smirk=1.0)
        self.assertTrue(np.all(smirk == reference))
        exterior = ((self.uv[:, 0] < 610) | (self.uv[:, 0] > 935) |
                    (self.uv[:, 1] < 655) | (self.uv[:, 1] > 865))
        np.testing.assert_array_equal(base[exterior], reference[exterior])

    def test_balance_study_historical_results_match_native_geometry(self):
        study = Path(__file__).resolve().parent / "expression-study" / "balance"
        import json

        with (study / "results.json").open(encoding="utf-8") as source:
            results = json.load(source)
        self.assertEqual(results["normal_constraints"]["native_states"], 211)
        self.assertGreaterEqual(results["normal_constraints"]["minimum_signed_area_ratio"],
                                results["normal_constraints"]["required_minimum_signed_area_ratio"])
        self.assertAlmostEqual(results["left_seam_change_mm"], 0.0, places=10)


if __name__ == "__main__":
    unittest.main()
