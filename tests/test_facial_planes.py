import unittest

import numpy as np


class FacialPlanes(unittest.TestCase):
    def test_auricle_field_is_symmetric_local_and_validated(self):
        from human_face.auricle import field

        points = np.array([
            [70.0, 1608.0, 18.0], [-70.0, 1608.0, 18.0],
            [0.0, 1608.0, 18.0], [70.0, 1700.0, 18.0],
        ])
        active, delta = field(points)
        self.assertEqual(active.shape, (4,))
        self.assertTrue(active[0] and active[1])
        np.testing.assert_allclose(delta[0, 0], -delta[1, 0])
        np.testing.assert_allclose(delta[0, 1:], delta[1, 1:])
        np.testing.assert_array_equal(delta[2:], 0.0)
        with self.assertRaises(ValueError):
            field(np.zeros((2, 2)))

    def test_apply_preserves_metadata_and_fits_both_carriage_poses(self):
        from human_face.facial_planes import apply

        rest = np.array([
            [0.0, 1608.0, 18.0], [70.0, 1608.0, 18.0],
            [-70.0, 1608.0, 18.0], [30.0, 1598.0, 112.0],
            [45.0, 1580.0, -20.0], [20.0, 1520.0, 0.0],
        ])
        faces = np.array([[0, 1, 3], [0, 3, 2], [2, 4, 5]], dtype=np.int64)
        source = {
            "faces": faces,
            "neutral_mm": rest.copy(),
            "trial_mm": rest + np.array([0.0, 0.1, 0.0]),
            "marker": np.array(["preserved"]),
        }
        tags = np.array(["T", "T", "T"])
        result = apply(source, rest, tags)
        self.assertEqual(set(result), set(source))
        np.testing.assert_array_equal(result["faces"], source["faces"])
        np.testing.assert_array_equal(result["marker"], source["marker"])
        for key in ("neutral_mm", "trial_mm"):
            self.assertEqual(result[key].shape, source[key].shape)
            self.assertTrue(np.isfinite(result[key]).all())
            self.assertFalse(np.array_equal(result[key], source[key]))

    def test_apply_rejects_invalid_mesh_inputs(self):
        from human_face.facial_planes import apply

        points = np.zeros((3, 3))
        carriage = {"faces": np.array([[0, 1, 2]]), "neutral_mm": points,
                    "trial_mm": points.copy()}
        with self.assertRaises(ValueError):
            apply(carriage, points, np.array(["T", "T"]))
        with self.assertRaises(ValueError):
            apply({**carriage, "trial_mm": np.zeros((2, 3))}, points, np.array(["T"]))

    def test_cheek_breadth_is_lateral_and_preserves_the_lower_chin(self):
        from dataclasses import replace
        from human_face import facial_planes as fp
        p = np.array([[65.,1587.,59.], [-65.,1587.,59.], [60.,1570.,71.],
                      [62.,1554.,60.], [32.,1625.,120.], [72.,1600.,25.],
                      [15.,1554.,146.], [65.,1587.,59.]])
        allowed = np.arange(len(p)) != 7
        old, a = fp.cage(p, fp.COMMANDER, allowed)
        new, b = fp.cage(p, replace(fp.COMMANDER, cheek_breadth=3.), allowed)
        np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(a[3:], b[3:])
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
        self.assertGreater(b[0,0]-a[0,0], 2.5)
        self.assertGreater(b[2,0]-a[2,0], 1.)
        self.assertAlmostEqual(b[0,0], -b[1,0])


if __name__ == "__main__":
    unittest.main()
