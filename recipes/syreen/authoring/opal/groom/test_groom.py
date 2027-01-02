import unittest

import numpy as np

from groom import draw, load_groom


class GroomContractTests(unittest.TestCase):
    def test_draw_composites_nearer_strand_without_mutating_inputs(self):
        rgb = np.zeros((9, 9, 3), dtype=np.uint8)
        depth = np.zeros((9, 9), dtype=np.float32)
        camera = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [4.0, 4.0, 0.0],
        ])
        before_rgb, before_depth = rgb.copy(), depth.copy()
        strands = np.array([
            [[0, 0, 1], [8, 8, 1]],
            [[0, 8, 4], [8, 0, 4]],
        ], dtype=np.float32)
        colors = np.array([[20, 30, 40], [180, 90, 35]], dtype=np.uint8)
        result, z = draw(rgb, depth, camera, strands=strands, colors=colors, radius=0)
        self.assertIsNot(result, rgb)
        self.assertIsNot(z, depth)
        self.assertTrue(np.array_equal(rgb, before_rgb))
        self.assertTrue(np.array_equal(depth, before_depth))
        np.testing.assert_array_equal(result[4, 4], colors[1])
        self.assertEqual(float(z[4, 4]), 4.0)

    def test_draw_validates_shape_and_depth_contract(self):
        camera = np.zeros((4, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            draw(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((3, 4)), camera,
                 strands=np.zeros((0, 2, 3), dtype=np.float32),
                 colors=np.zeros((0, 3), dtype=np.uint8))

    def test_loaded_groom_has_dense_fine_3d_strands_and_streak_mask(self):
        hair = load_groom()
        self.assertGreaterEqual(hair["points"].shape[0], 20000)
        self.assertEqual(hair["points"].shape[1:], (30, 3))
        self.assertEqual(hair["points"].dtype, np.float32)
        self.assertTrue(np.isfinite(hair["points"]).all())
        self.assertGreater(np.count_nonzero(hair["orange"]), 0)
        self.assertTrue(np.all(hair["width"] > 0))


if __name__ == "__main__":
    unittest.main()
