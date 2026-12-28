import unittest
import numpy as np


class LockFlow(unittest.TestCase):
    def sample(self):
        from human_face import lock_flow as lf
        rng = np.random.default_rng(77)
        p = np.repeat(np.array(lf.COMMANDER, float)[:, 0], 50, axis=0)
        p += rng.normal(size=p.shape)
        p[0] = [0., 1600., -55.]
        q = np.repeat(p[:, None], 30, axis=1)
        q[:, :, 1] += np.linspace(0., 18., 30)
        return q

    def test_lock_moves_body_but_not_roots_or_nape(self):
        q = self.sample()
        from human_face import lock_flow as lf
        paths = lf.comb(q, lf.COMMANDER)
        np.testing.assert_array_equal(paths[:, 0], q[:, 0])
        np.testing.assert_array_equal(paths[0], q[0])
        self.assertGreater(np.linalg.norm(paths[:, 15]-q[:, 15], axis=1).mean(), 9.)
        self.assertLess(np.linalg.norm(np.diff(paths, axis=1), axis=2).max(), 12.)
        np.testing.assert_array_equal(lf.comb(q[::-1], lf.COMMANDER)[::-1], paths)

    def test_intra_lock_coherence_and_inter_lock_turns(self):
        q = self.sample()
        from human_face import lock_flow as lf
        p = lf.comb(q, lf.COMMANDER)
        d = p[:, 20]-p[:, 14]
        d /= np.maximum(.001, np.linalg.norm(d, axis=1)[:, None])
        means = d.reshape(-1, 50, 3).mean(1)
        self.assertGreater(np.median(np.linalg.norm(means, axis=1)), .85)
        self.assertGreater(np.ptp(means[:, 0]), .95)

    def test_light_uses_tangent_and_preserves_unrelated_fibers(self):
        q = self.sample()
        from human_face import lock_flow as lf
        p = lf.comb(q, lf.COMMANDER)
        rgb = np.full_like(p, 26.)
        a = lf.light(p, p, rgb, lf.COMMANDER)
        np.testing.assert_array_equal(rgb, 26.)
        np.testing.assert_array_equal(a[0], rgb[0])
        self.assertGreater(np.std(a[..., 0]), 7.)
        self.assertTrue(np.isfinite(a).all())
        turned = p[:, :, [2, 1, 0]]
        self.assertGreater(abs(lf.light(turned, p, rgb, lf.COMMANDER)-a).mean(), 1.)

    def test_independent_descending_locks_keep_their_hook(self):
        from human_face import lock_flow as lf
        q = self.sample()
        q[:, :, 1] -= np.linspace(0., 50., 30)
        np.testing.assert_array_equal(lf.comb(q, lf.COMMANDER), q)

    def test_no_extra_group_glint_on_low_fringe(self):
        q = self.sample()
        from human_face import lock_flow as lf
        q[:, -3:, 1] = 1672.
        rgb = np.full_like(q, 25.)
        np.testing.assert_array_equal(lf.light(q,q,rgb,lf.COMMANDER)[:, -3:], rgb[:, -3:])
