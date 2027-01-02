"""Acceptance tests for the fitted static pose and the signed clearance kernel."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'ik'))
import solve
import diagnose
import surfaces


class Seat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = solve.Rig()
        with np.load(HERE.parent/'ik/fitted/posed.npz') as old:
            cls.old = dict(old)
        with np.load(HERE/'posed.npz') as data:
            cls.z = dict(data)
        z = cls.z
        cls.v, cls.f = z['v'].astype(float), z['f']
        cls.j = dict(zip(z['names'],z['joints']))
        cls.ft = diagnose.tags(cls.f,len(cls.v))[1]

    def test_clearance(self):
        from fit import closest
        tri = np.array([[[0.,0,0],[3.,0,0],[0,3.,0]]]*3)
        p = np.array([[1.,1,.4],[1,1,-.7],[2,2,1]])
        q, d = closest(p,tri)
        np.testing.assert_allclose(d,[.4,-.7,np.sqrt(1.5)])
        np.testing.assert_allclose(q[-1],[1.5,1.5,0])

    def test_archive_native(self):
        z, old, rig = self.z,self.old,self.rig
        self.assertEqual(z.keys(),old.keys())
        for k in z:
            self.assertEqual((z[k].dtype,z[k].shape),(old[k].dtype,old[k].shape))
            if k not in ('params','v','joints'):
                np.testing.assert_array_equal(z[k],old[k])
        changed = z['parameter_names'][z['params']!=old['params']]
        for side in 'rl':
            self.assertIn(side+'_upleg_rz',changed)
        for name in changed:
            self.assertTrue(name[2:].startswith(('upleg','lowleg','knee','foot','ball')))
        free = rig.free
        self.assertTrue(((z['params'][free]>=rig.lo[free]) & (z['params'][free]<=rig.hi[free])).all())
        v,j,root = rig.native(z['params'],z['identity'],True)
        for a,b in zip((v,j,root),(z['v'],z['joints'],z['root_translation_mm'])):
            np.testing.assert_array_equal(a,b)
        for n,a,b in zip(z['names'],j,old['joints']):
            if diagnose.region(n).endswith(('arm','hand','torso','head_neck')):
                np.testing.assert_array_equal(a,b,err_msg=n)

    def test_patches(self):
        v,f,j = self.v,self.f,self.j
        for name,src,dst in [('thigh','r_thigh',['l_thigh']),('shin','r_shin',['l_shin']),
                             ('ankle','r_foot',['l_shin','l_foot'])]:
            with self.subTest(name=name):
                ids = np.unique(f[self.ft==src])
                if name=='ankle':
                    ids = ids[np.linalg.norm(v[ids]-j['r_foot'],axis=1)<83]
                if name=='shin':
                    ids = ids[np.linalg.norm(v[ids]-j['r_foot'],axis=1)>145]
                t = v[f[np.isin(self.ft,dst)]]
                d,_ = surfaces._nearest(v[ids],t,t.min(1),t.max(1))
                self.assertGreaterEqual(sum(d<=2),3, f'{name} min {min(d)}')

    def test_checks_and_view(self):
        checks = json.loads((HERE/'checks.json').read_text())
        self.assertEqual(checks['crossings']['new'],0)
        for key,row in checks['contacts'].items():
            if ':r_' in key:
                for side in ('a_to_b','b_to_a'):
                    self.assertEqual(row[side]['inside'],0)
        for side in 'rl':
            self.assertTrue(30<checks['limbs'][side+'_knee']['bend_deg']<95)
            self.assertLess(self.j[side+'_ball'][1],self.j[side+'_foot'][1])
        self.assertGreater(self.j['r_foot'][1],self.j['l_foot'][1])
        with Image.open(HERE/'preview.png') as im:
            self.assertEqual((im.mode,im.size),('RGB',(1895,830)))

    def test_reference_knee_registration(self):
        knee = solve.project(self.j['r_lowleg'][None],np.r_[self.z['scale'],self.z['offset']])[0]
        self.assertLess(np.linalg.norm(knee-[790,570]),45)


if __name__=='__main__':
    unittest.main()
