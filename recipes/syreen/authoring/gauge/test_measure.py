import unittest
import numpy as np

class SharedPlane(unittest.TestCase):
    def test_samples(self):
        import measure
        for folder in ('bend','keel/atlas','lean'):
            with np.load(folder+'/posed.npz') as a:
                result = measure.measure(a)
                low = result['low_xyz_dy_id']
                self.assertEqual(low['global'][4], a['v'][:,1].argmin())
                self.assertEqual(low['hip'][3], 0)
                for name, (x,y,z,d,i) in low.items():
                    np.testing.assert_allclose([x,y,z],a['v'][i],atol=.00051)
                    self.assertAlmostEqual(d,y-low['hip'][1],delta=.0011)
                    if name in ('ribs','flank'):
                        self.assertEqual(measure.VT[i],'torso')
                self.assertLess(result['max_length_error_mm'],.01)

    def test_boundary(self):
        import measure
        a = dict(np.load('bend/posed.npz'))
        f = a['f']; mask = measure.PATCH['ribs']
        i = np.intersect1d(f[mask],f[~mask])[0]
        a['v'][i,1] = -500
        self.assertEqual(measure.lows(a['v'])['ribs'][4],i)
        a['v'][measure.VT=='l_hand',1] = -600
        self.assertEqual(measure.lows(a['v'])['flank'][4],i)

if __name__ == '__main__':
    unittest.main()
