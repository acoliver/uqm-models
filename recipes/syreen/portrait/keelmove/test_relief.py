import unittest

import numpy as np

from keelmove import oral, portrait


class PortraitReliefTests(unittest.TestCase):
    def test_relief_is_limited_to_registered_head_and_ignores_zero_normals(self):
        renderer = portrait._renderer()
        coordinates = renderer["face_coordinates"](renderer["body"])
        head_ids = portrait.s.still.head()["ids"]
        head_y = coordinates[head_ids, 1]
        lower, upper = float(head_y.min()), float(head_y.max())

        points = np.array([
            [0., 45., 110.],
            [30., (lower + upper) * .5, 110.],
            [-30., (lower + upper) * .5, 110.],
            [0., lower + 12., 110.],
        ])
        normals = np.array([
            [-.65, 0., .76],
            [.65, 0., .76],
            [-.65, 0., .76],
            [0., 0., 0.],
        ])
        base = np.full((len(points), 3), [92., 108., 129.])

        lit = portrait.portrait_relief(points, normals, base, yaw=0.)

        np.testing.assert_array_equal(lit[0], base[0])
        self.assertGreater(float(np.max(np.abs(lit[1] - base[1]))), 1.)
        self.assertGreater(float(np.max(np.abs(lit[2] - base[2]))), 1.)
        np.testing.assert_array_equal(lit[3], base[3])

    def test_relief_uses_current_normals_and_preserves_base_color(self):
        points = np.array([[0., 1610., 110.], [30., 1600., 110.],
                           [-30., 1600., 110.], [0., 1600., 50.]])
        normals = np.array([[0., 0., 1.], [.65, 0., .76], [-.65, 0., .76],
                            [0., 0., 1.]])
        base = np.full((4, 3), [92., 108., 129.])
        original = base.copy()

        lit = portrait.portrait_relief(points, normals, base, yaw=0.)

        self.assertEqual(lit.shape, base.shape)
        self.assertTrue(np.isfinite(lit).all())
        np.testing.assert_array_equal(base, original)
        self.assertGreater(lit[2, 0] - lit[1, 0], 3.)
        self.assertGreater(lit[0, 0], base[0, 0])
        np.testing.assert_array_equal(lit[3], base[3])

    def test_relief_tracks_turn_and_fades_outside_registered_front(self):
        points = np.array([[-30., 1600., 110.], [30., 1600., 110.]])
        normals = np.array([[-.65, 0., .76], [.65, 0., .76]])
        base = np.full((2, 3), [88., 102., 123.])
        front = portrait.portrait_relief(points, normals, base, yaw=0.)
        turned = portrait.portrait_relief(points, normals, base, yaw=-35.)
        profile = portrait.portrait_relief(points, normals, base, yaw=-82.)

        self.assertGreater(np.max(np.abs(front - turned)), .5)
        np.testing.assert_array_equal(profile, base)

    def test_lighting_keeps_keyed_geometry_and_expression_dependent_normals(self):
        neutral = portrait._scene("003", 0)
        speech = portrait._scene("040", 3)
        source_neutral = oral.geometry("003", 0)
        source_speech = oral.geometry("040", 3)

        np.testing.assert_array_equal(neutral[0][:len(source_neutral["v"])],
                                      source_neutral["v"])
        np.testing.assert_array_equal(speech[0][:len(source_speech["v"])],
                                      source_speech["v"])
        self.assertFalse(np.allclose(neutral[4][:, :3], speech[4][:, :3]))

    def test_neutral_open_speech_and_turn_renders_are_valid_and_dynamic(self):
        neutral = portrait.render("003", 0, yaw=0.)
        open_front = portrait.render("040", 3, yaw=0.)
        open_turn = portrait.render("040", 3, yaw=-35.)

        for image in (neutral, open_front, open_turn):
            self.assertEqual(image.shape, (1200, 1200, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue(np.isfinite(image).all())
            self.assertGreater(np.ptp(image), 10)
        self.assertFalse(np.array_equal(neutral, open_front))
        self.assertFalse(np.array_equal(open_front, open_turn))


if __name__ == "__main__":
    unittest.main()
