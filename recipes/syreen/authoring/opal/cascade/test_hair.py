import unittest

import numpy as np

from opal.cascade.hair import build_hair, draw


class CascadeHairTests(unittest.TestCase):
    def test_sculpted_locks_use_daybreak_scalp_and_stay_off_face(self):
        hair = build_hair(fibers_per_lock=120)
        self.assertEqual(hair['points'].shape[0], hair['colors'].shape[0])
        self.assertGreaterEqual(hair['points'].shape[1], 24)
        self.assertTrue(np.isfinite(hair['points']).all())
        self.assertGreater(np.count_nonzero(hair['orange']), 0)
        self.assertLess(np.count_nonzero(hair['orange']), len(hair['orange']) // 10)
        self.assertGreater(len(hair['scalp_ids']), 0)
        self.assertLessEqual(int(hair['scalp_ids'].max()), 7036)
        self.assertGreater(np.ptp(hair['points'][:, -1, 0]), 250)
        from opal.cascade.hair import _scalp
        scalp, ids = _scalp()
        lookup = {int(vertex_id): point for vertex_id, point in zip(ids, scalp)}
        expected_roots = np.stack([lookup[int(vertex_id)] for vertex_id in hair['scalp_ids']]).astype(np.float32)
        np.testing.assert_array_equal(hair['points'][:, 0], expected_roots)

    def test_default_build_has_thousands_of_fibers_on_each_sculpted_lock(self):
        hair = build_hair()
        self.assertEqual(len(hair['points']), 8 * 2200)
        self.assertEqual(hair['points'].shape[1:], (42, 3))

    def test_draw_returns_rgb_only_and_respects_nan_background_depth(self):
        rgb = np.zeros((12, 12, 3), dtype=np.uint8)
        depth = np.full((12, 12), np.nan, dtype=np.float32)
        cam = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [0., 0., 0.]])
        strand = np.array([[[1., 1., 2.], [9., 9., 2.]]], dtype=np.float32)
        result = draw(rgb, depth, cam, strands=strand,
                      colors=np.array([[180, 20, 10]], dtype=np.uint8))
        self.assertEqual(result.shape, rgb.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(int(result[5, 5, 0]), 0)
        np.testing.assert_array_equal(rgb, np.zeros_like(rgb))

    def test_nearer_hair_occludes_face_and_far_hair_does_not(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.ones((8, 8), dtype=np.float32) * 4
        cam = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [0., 0., 0.]])
        near = np.array([[[1., 1., 6.], [7., 7., 6.]]], dtype=np.float32)
        far = near.copy(); far[:, :, 2] = 3
        colors = np.array([[90, 80, 70]], dtype=np.uint8)
        np.testing.assert_array_equal(draw(rgb, depth, cam, far, colors), rgb)
        self.assertTrue(np.any(draw(rgb, depth, cam, near, colors) != rgb))


if __name__ == '__main__':
    unittest.main()
