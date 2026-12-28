import unittest


import numpy as np

from human_face.lock_readback import measure


class LockReadbackTests(unittest.TestCase):
    shape = (305, 263)

    @classmethod
    def setUpClass(cls):
        y, x = np.mgrid[: cls.shape[0], : cls.shape[1]]
        cls.mask = (x - 131) ** 2 / 125**2 + (y - 152) ** 2 / 105**2 < 1
        cls.smooth = np.full((*cls.shape, 3), 128.0)
        cls.smooth[..., 0] += 22 * np.sin(x / 35) * cls.mask
        cls.fine = cls.smooth.copy()
        cls.fine[..., 0] += 18 * np.sin(x * 1.55) * cls.mask
        cls.waves = cls.smooth.copy()
        cls.waves[..., 0] += 16 * np.sin(x / 5.2) * cls.mask
        cls.comb = cls.smooth.copy()
        cls.comb[..., 0] += 18 * np.sin(x / 2.8) * cls.mask
        rng = np.random.default_rng(7321)
        cls.noise = cls.smooth.copy()
        cls.noise[..., 0] += 18 * rng.normal(size=cls.shape) * cls.mask

    def test_scale_metrics_distinguish_smooth_fine_and_grouped_waves(self):
        smooth = measure(self.smooth, self.mask)
        fine = measure(self.fine, self.mask)
        waves = measure(self.waves, self.mask)
        self.assertGreater(fine["fine_rms"], smooth["fine_rms"] * 2)
        self.assertGreater(waves["lock_rms"], smooth["lock_rms"] * 2)
        self.assertGreater(waves["lock_rms"], waves["fine_rms"])
        self.assertGreater(waves["mass_rms"], smooth["mass_rms"])

    def test_orientation_metrics_distinguish_comb_from_noise(self):
        comb = measure(self.comb, self.mask)
        noise = measure(self.noise, self.mask)
        self.assertGreater(comb["coherence"], 0.7)
        self.assertGreater(noise["diversity_deg"], comb["diversity_deg"] + 15)

    def test_pixels_outside_mask_do_not_affect_readback(self):
        changed = self.fine.copy()
        changed[~self.mask] = np.array([255, 0, 255])
        baseline = measure(self.fine, self.mask)
        result = measure(changed, self.mask)
        for key in baseline:
            self.assertAlmostEqual(result[key], baseline[key], places=8)

    def test_flat_and_invalid_inputs_return_finite_json_scalars(self):
        flat = measure(self.smooth * 0 + 128, self.mask)
        self.assertTrue(all(np.isfinite(v) for v in flat.values()))
        self.assertTrue(all(type(v) is float for v in flat.values()))
        self.assertEqual(flat["fine_rms"], 0.0)
        self.assertEqual(flat["lock_rms"], 0.0)
        self.assertEqual(flat["mass_rms"], 0.0)
        with self.assertRaises(ValueError):
            measure(self.smooth[..., :2], self.mask)
        with self.assertRaises(ValueError):
            measure(self.smooth, np.ones((10, 10), dtype=bool))
        with self.assertRaises(ValueError):
            measure(self.smooth, np.zeros(self.shape, dtype=bool))


class Contour(unittest.TestCase):
    def test_upper_contour_separates_shelf_and_flyaway(self):
        from human_face.lock_readback import crest
        mask = np.zeros((25, 20), bool)
        mask[7:15, 2:12] = True
        mask[2, 4] = True
        mask[11:17, 12:18] = True
        y = crest(mask, 3)
        np.testing.assert_array_equal(y[2:12], 7)
        np.testing.assert_array_equal(y[12:18], 11)
        self.assertTrue(np.isnan(y[0]))

    def test_invalid_dimensions(self):
        from human_face.lock_readback import measure
        for a in (np.ones((1, 6, 3)), np.ones((5, 4, 3), complex)):
            with self.assertRaises(ValueError):
                measure(a, np.ones(a.shape[:2], bool))
