import unittest

import numpy as np

from keelmove import oral
from opal.skin import skin_render


class OralIntegrationTests(unittest.TestCase):
    def test_speech_lip_field_is_jaw_conditioned_balanced_and_local(self):
        neutral = oral._head_local("040", 0)[0]
        opened = oral._head_local("040", 3)[0]
        closed_delta = oral._speech_lip_delta(neutral, 0.0)
        open_delta = oral._speech_lip_delta(opened, oral._head_local("040", 3)[2])
        smirk_delta = oral._speech_lip_delta(opened, oral._head_local("040", 3)[2], smirk=1.0)

        np.testing.assert_array_equal(closed_delta, np.zeros_like(neutral))
        np.testing.assert_array_equal(smirk_delta, np.zeros_like(opened))
        self.assertEqual(open_delta.shape, neutral.shape)
        self.assertTrue(np.isfinite(open_delta).all())
        self.assertGreater(open_delta[3318, 1], 0.0)
        self.assertGreater(open_delta[3319, 1], 0.0)
        self.assertLess(abs(open_delta[3318, 1] - open_delta[3319, 1]), 0.5)
        self.assertLess(np.linalg.norm(open_delta[3318]), 3.0)
        self.assertLess(np.linalg.norm(open_delta[3319]), 3.0)
        self.assertEqual(float(np.linalg.norm(open_delta[0])), 0.0)

    def test_speech_field_is_zero_at_registered_closures_and_neutral(self):
        for key, frame in (("003", 0), ("003", 16), ("003", 17),
                           ("040", 0), ("040", 29), ("040", 161)):
            local, _, jaw = oral._head_local(key, frame)
            delta = oral._speech_lip_delta(local, jaw)
            np.testing.assert_array_equal(delta, np.zeros_like(local), (key, frame, jaw))

    def test_geometry_preserves_body_and_has_connected_recessed_opening(self):
        result = oral.geometry("040", 3)
        with np.load(oral.ROOT / "keelmove/expression-study/delivery/040.npz", allow_pickle=False) as study:
            body = study["v"][3]
        vertices, faces = result["v"], result["f"]
        np.testing.assert_allclose(vertices[:len(body)], oral.corrected_body("040", 3), atol=3e-5, rtol=0)
        uv, _ = skin_render.still.face_map()
        exterior = ((uv[:, 0] < 610) | (uv[:, 0] > 935) |
                    (uv[:, 1] < 655) | (uv[:, 1] > 865))
        np.testing.assert_array_equal(vertices[:len(body)][exterior], body[exterior])
        self.assertEqual(faces.ndim, 2)
        self.assertEqual(faces.shape[1], 3)
        self.assertTrue(np.all((faces >= 0) & (faces < len(vertices))))
        self.assertEqual(result["part"].shape, (len(faces),))
        self.assertEqual(result["rgb"].shape, (len(faces), 3))
        self.assertEqual(result["rgb"].dtype, np.uint8)
        self.assertTrue(set(np.unique(result["part"])).issuperset(range(8)))
        cavity_faces = faces[result["part"] == 1]
        self.assertGreater(len(cavity_faces), 0)
        edges = np.sort(np.concatenate((cavity_faces[:, [0, 1]], cavity_faces[:, [1, 2]], cavity_faces[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts <= 2))
        self.assertTrue(np.any(counts == 1))
        self.assertTrue(np.all(np.ptp(vertices[cavity_faces, 2], axis=1) < 8.0))

    def test_body_and_lip_seam_are_unchanged_for_closed_and_open_keys(self):
        for key, frame in (("040", 0), ("040", 3), ("003", 16)):
            result = oral.geometry(key, frame)
            with np.load(oral.ROOT / f"keelmove/expression-study/delivery/{key}.npz", allow_pickle=False) as study:
                body = study["v"][frame]
                source_faces = oral.body_faces()
            np.testing.assert_allclose(result["v"][:len(body)], oral.corrected_body(key, frame),
                                       atol=3e-5, rtol=0)
            uv, _ = skin_render.still.face_map()
            exterior = ((uv[:, 0] < 610) | (uv[:, 0] > 935) |
                        (uv[:, 1] < 655) | (uv[:, 1] > 865))
            np.testing.assert_array_equal(result["v"][:len(body)][exterior], body[exterior])
            source_set = {tuple(sorted(face)) for face in source_faces}
            body_result = result["f"][result["part"] == 0]
            self.assertTrue(all(tuple(sorted(face)) in source_set for face in body_result))

    def test_dental_arch_is_rigidly_placed_and_reuses_source_parts(self):
        result = oral.geometry("040", 3)
        mask = result["part"] >= 2
        teeth = result["v"][np.unique(result["f"][mask])]
        self.assertGreater(len(teeth), 100)
        self.assertLess(np.ptp(teeth[:, 0]), 80)
        lip = result['v'][3318]
        self.assertLess(np.linalg.norm(teeth-lip,axis=1).min(),15)
        indices = np.unique(result['f'][result['part']==3])
        ref = oral.geometry('040',29)['v'][indices]
        dist = lambda v: np.linalg.norm(v-v.mean(axis=0,dtype=float),axis=1)
        np.testing.assert_allclose(dist(ref),dist(result['v'][indices]),atol=.0001)
        self.assertEqual(set(np.unique(result["part"][mask])), set(range(2, 8)))
        self.assertEqual(oral.geometry("040", 0)["part"].max(), 7)

    def test_registered_landmark_gap_tracks_closure_continuously_in_head_space(self):
        gaps = [oral.landmark_gap(key, frame) for key, frame in
                (("003", 0), ("003", 10), ("003", 14), ("003", 16),
                 ("040", 3), ("040", 29), ("040", 113))]
        self.assertTrue(np.isfinite(gaps).all())
        self.assertGreater(gaps[2], gaps[1])
        self.assertGreater(gaps[4], gaps[5])
        self.assertEqual((gaps[0], gaps[3]), (0., 0.))
        self.assertAlmostEqual(gaps[1], .28, delta=.02)
        self.assertGreaterEqual(min(gaps), 0.)

    def test_teeth_visibility_and_closed_material_atlas(self):
        closed = oral.geometry("040", 0)
        opened = oral.geometry("040", 3)
        self.assertFalse(oral.teeth_visible(closed, yaw=0.0))
        self.assertTrue(oral.teeth_visible(opened, yaw=0.0))
        source = np.full((1204, 1306, 4), 0.8, dtype=np.float32)
        source[..., 3] = 1.0
        texture = oral.texture(source)
        self.assertEqual(texture.shape, source.shape)
        self.assertEqual(texture.dtype, source.dtype)
        self.assertFalse(np.array_equal(texture[681:839, 635:911, :3], source[681:839, 635:911, :3]))

    def test_contact_tail_is_remapped_smoothly_without_color_overshoot(self):
        from estuary.material import closed_atlas

        source = skin_render.portrait_texture().astype(np.float32)
        baseline = closed_atlas(source)
        remapped = oral.texture(source)
        unit_source = np.ones((1204, 1306, 4), dtype=np.float32)
        unit_baseline = closed_atlas(unit_source)[681:839, 635:954, :3]
        unit_remapped = oral.texture(unit_source)[681:839, 635:954, :3]
        trace = np.argmin(unit_baseline.mean(axis=2), axis=0)
        actual_trace = np.argmin(unit_remapped.mean(axis=2), axis=0)
        for atlas_u in range(885, 902):
            i = atlas_u - 635
            self.assertGreaterEqual(actual_trace[i] - trace[i], 0)
            self.assertLessEqual(actual_trace[i] - trace[i], 14)
        self.assertGreaterEqual(actual_trace[900 - 635] - trace[900 - 635], 10)
        self.assertLessEqual(actual_trace[900 - 635] - trace[900 - 635], 13)
        drop = actual_trace - trace
        self.assertGreater(drop[900 - 635], drop[885 - 635])
        self.assertLess(abs(int(drop[901 - 635]) - int(drop[900 - 635])), 3)
        self.assertLessEqual(abs(int(drop[953 - 635])), 2)
        self.assertLess(np.max(np.abs(np.diff(drop[885 - 635:902 - 635]))), 2)

        unit = oral.texture(unit_source)
        self.assertTrue(np.isfinite(unit).all())
        self.assertGreaterEqual(float(unit.min()), 0.)
        self.assertLessEqual(float(unit.max()), 1.)
        np.testing.assert_array_equal(unit_remapped[:, 953 - 635], unit_baseline[:, 953 - 635])
        opened_unit = oral.opening_texture(unit, 4.)
        self.assertLessEqual(float(opened_unit[..., :3].max()), 1.)
        opened = oral.opening_texture(remapped, 4.)
        for channel in range(3):
            low, high = float(source[..., channel].min()), float(source[..., channel].max())
            self.assertGreaterEqual(float(opened[..., channel].min()), low - 1e-6)
            self.assertLessEqual(float(opened[..., channel].max()), high + 1e-6)

        np.testing.assert_array_equal(remapped[681:839, 635:850], baseline[681:839, 635:850])
        exterior = np.ones(source.shape[:2], dtype=bool)
        exterior[681:839, 635:954] = False
        np.testing.assert_array_equal(remapped[exterior], baseline[exterior])


if __name__ == "__main__":
    unittest.main()
