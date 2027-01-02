import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / 'human-lab'
S = LAB / 'pose-system/repair/model-study'


def native(pose='neutral'):
    root = LAB / 'commander-mhr/guarded'
    with np.load(root/'neutral.npz') as rest, np.load(root/f'{pose}.npz') as data, \
            np.load(S/'pymomentum/bounded/bounded.npz') as model:
        return dict(v=data['on'].astype(float)*10, rest=rest['on'].astype(float)*10,
                    f=data['faces'], names=model['joint_names'],
                    joints=data['joints_on'].astype(float)*10,
                    rest_joints=rest['joints_on'].astype(float)*10)


class Checks(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0,0,0], [4,0,0], [0,4,0], [1,1,-1], [1,1,1], [1,5,1]], float)
        self.f = np.arange(6).reshape(2,3)

    def test_strict_once(self):
        import diagnose as d
        for f in (self.f, self.f[::-1,::-1]):
            self.assertEqual(d.crossings(self.v, f).tolist(), [[0,1]])
        self.assertEqual(d.contact(self.v, self.f, [0], [1], [[0,1]], 2)['gap_mm'], 0)

    def test_incident_and_grazing(self):
        import diagnose as d
        self.assertEqual(len(d.crossings(self.v, np.array([[0,1,2],[3,4,0]]))), 0)
        for z in (0., 1e-8):
            self.v[3,2] = z
            self.assertEqual(len(d.crossings(self.v,self.f)), 0)
            row = d.contact(self.v,self.f,[0],[1],[],2)
            self.assertAlmostEqual(row['gap_mm'], z, places=12)
            self.assertEqual(row['a_to_b']['inside'], 0)
            self.assertEqual(row['b_to_a']['inside'], 0)

    def test_edge_interior_minimum(self):
        import diagnose as d
        v = np.array([[-5,0,0],[5,0,0],[0,0,-4],[0,-4,1],[0,4,1],[0,0,8]],float)
        row = d.contact(v,self.f,[0],[1],[],1)
        self.assertAlmostEqual(row['gap_mm'], 1.)
        self.assertEqual(row['a_to_b']['near'], 0)
        self.assertEqual(row['b_to_a']['near'], 0)

    def test_buried_without_crossing(self):
        import diagnose as d
        v = np.array([[-2,-2,-2], [2,-2,-2], [2,2,-2], [-2,2,-2],
                      [-2,-2,2], [2,-2,2], [2,2,2], [-2,2,2],
                      [0,0,0], [.2,0,0], [0,.1,0]],float)
        f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7],[8,9,10]])
        r = d.contact(v,f,[12],range(12),[],2)
        self.assertEqual(r['a_to_b']['inside'],3)
        self.assertAlmostEqual(r['a_to_b']['depth_mm'],2)
        self.assertEqual(r['b_to_a']['inside'],0)
        self.assertAlmostEqual(r['gap_mm'],1.8)
        v[8:,2] += 4
        r = d.contact(v,f,[12],range(12),[],2)
        self.assertEqual(r['a_to_b']['inside'],0)
        self.assertEqual(r['a_to_b']['near'],3)

    def test_edge_ratios_unique_and_inclusive(self):
        import diagnose as d
        v = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],float)
        f = np.array([[0,1,2],[2,1,3]])
        for scale,bad in [(.5,0),(1.5,0),(.49,5),(1.51,5)]:
            r = d.strain(v*scale,v,f,np.array(['a']*4))
            self.assertEqual((r['edges'],r['bad']),(5,bad))
            self.assertEqual(sum(r['by_region'].values()),bad)

    def test_bend_and_length(self):
        import diagnose as d
        x = native()
        i = [x['names'].tolist().index('l_'+k) for k in ['upleg','lowleg','foot']]
        x['joints'][i] = [[0,0,0],[0,5,0],[4,5,0]]
        x['rest_joints'][i] = [[0,0,0],[0,5,0],[0,10,0]]
        r = d.limbs(x['names'],x['joints'],x['rest_joints'])
        self.assertEqual(r['l_knee']['bend_deg'],90.)
        self.assertEqual(r['l_knee']['rest_bend_deg'],0.)
        self.assertEqual(r['l_knee']['delta_mm'],[0,-1])
        self.assertAlmostEqual(r['r_elbow']['length_mm'][1],320.,places=3)

    def test_native_neutral_cli(self):
        import diagnose as d
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            src, out = Path(tmp)/'test.npz', Path(tmp)/'report.json'
            np.savez(src, **native())
            d.main([str(src), '-o', str(out)])
            report = json.loads(out.read_text())
        self.assertEqual(report['crossings']['total'],103)
        self.assertEqual(report['strain']['bad'],0)
        rows = report['contacts']
        for key in ('l_thigh:r_thigh','l_shin:r_shin','l_thigh:r_shin','l_shin:r_thigh',
                    'l_upperarm:torso','r_upperarm:torso','l_forearm:torso','r_hand:torso'):
            row = rows[key]
            self.assertGreater(row['gap_mm'],0,key)
            self.assertEqual(row['a_to_b']['inside']+row['b_to_a']['inside'],0,key)
        self.assertGreater(rows['l_upperarm:torso']['excluded_faces'][0],0)

    def test_native_fold_and_archived_corrected(self):
        import diagnose as d
        x = native('fold')
        result = d.diagnose(**x)
        hits = result['crossings']
        self.assertEqual(hits['total'],230)
        self.assertEqual(sum(hits['by_region'].values()),230)
        self.assertEqual(sum(result['faces_by_region'].values()),36874)
        self.assertEqual(hits['rest_total'],103)
        self.assertGreater(hits['new'],0)
        with np.load(S/'coupled/evaluated.npz') as data:
            self.assertEqual(len(d.crossings(data['corrected_mm'][0],x['f'])),21)

    def test_invalid_data(self):
        import diagnose as d
        for field in ('v','f','names','rest_joints'):
            x = native()
            if field=='v': x[field][0,0] = np.nan
            if field=='f': x[field][2] = x[field][1]
            if field=='names': x[field][1] = x[field][0]
            if field=='rest_joints': x[field] = x[field][:-1]
            with self.assertRaises(ValueError, msg=field):
                d.diagnose(**x)


if __name__ == '__main__':
    unittest.main(verbosity=2)
