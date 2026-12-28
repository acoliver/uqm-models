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

    def test_return_has_clear_drop_and_tucks_in_at_the_temple(self):
        from human_face import lock_flow as lf
        # The ends should tuck back rather than run horizontally out of the brow.
        p = np.asarray(lf.COMMANDER[:5])
        self.assertGreater(p[2, 0, 1] - p[2, 3, 1], 10.)
        self.assertTrue(np.all(p[:, 3, 2] < 117.))
        self.assertLess(p[2, 2, 1], p[2, 3, 1] - 9.)

    def test_cross_light_breaks_up_across_the_shaft(self):
        from human_face import lock_flow as lf
        # Even on a parallel bundle, adjacent subgroups should peak at
        # different stations, without relying on arbitrary strand indices.
        p = self.sample()[1:50]
        p[:, :, 0] = p[:, :1, 0] - np.linspace(0., 25., 30)
        c = np.full_like(p, 30.)
        out = lf.light(p, p, c, lf.COMMANDER)
        self.assertGreater(np.median(np.ptp(out[:, 11:, 0],axis=1)), 12.)
        np.testing.assert_array_equal(lf.light(p[::-1], p[::-1], c, lf.COMMANDER)[::-1], out)

    def test_short_side_sweeps_out_before_returning_behind_temple(self):
        from human_face import lock_flow as lf
        roots = np.asarray(lf.COMMANDER[-1][0], float)
        p = np.tile(roots, (30, 1)) + np.linspace(0., 1., 30)[:, None]*[14., 6., -41.]
        curve = lf.comb(p[None], lf.COMMANDER)[0]
        # Cross the temple with an exterior arc, clear of the convex scalp.
        self.assertGreater(curve[14, 2], roots[2]-4.)
        self.assertGreater(curve[-1, 0], 70.)
        self.assertLess(curve[14, 1], roots[1]+6.)

    def test_split_wave_varies_depth_within_the_lock(self):
        from human_face import lock_flow as lf
        q = self.sample()[300:350]
        q[:, :, 1] = 1700.  # isolate depth modulation on one level
        q[:, :, 2] = 114.
        mid = lf.comb(q, lf.COMMANDER)[:, 14]
        self.assertGreater(np.std(mid[:, 2]-q[:, 0, 2]), 1.1)

    def test_descending_fringe_gathers_and_bends_without_losing_roots(self):
        from human_face import lock_flow as lf
        x = np.linspace(-11., -6., 20)
        t = np.linspace(0., 1., 30)[None, :]
        p = np.zeros((len(x), 30, 3))
        p[:, :, 0] = x[:, None]*(1.+t) - 34.*t
        p[:, :, 1] = 1697. - 28.*t
        p[:, :, 2] = 115. + 15.*t
        q = lf.comb(p, lf.COMMANDER)
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        self.assertLess(q[:, -1, 0].std(), .65*p[:, -1, 0].std())
        self.assertGreater(q[:, -7, 0].mean()-p[:, -7, 0].mean(), 3.)
        self.assertLess(q[:, -1, 0].mean()-q[:, -5, 0].mean(), -8.)
        p[:, :, 0] *= -1.
        np.testing.assert_array_equal(lf.comb(p, lf.COMMANDER), p)

    def test_return_sits_inside_the_forward_roll(self):
        from human_face import lock_flow as lf
        t = np.linspace(0., 1., 30)
        q = np.stack((-8.-42.*t, 1698.-29.*t, 115.+21.*t), axis=-1)[None]
        p = lf.comb(q, lf.COMMANDER)
        self.assertLess(p[0, -1, 2], 130.)
        self.assertLess(p[0, -5:, 2].max(), 132.)
