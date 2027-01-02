"""Contract and integration tests on the real offline LOD1 rig."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from numpy.linalg import norm
from PIL import Image

HERE = Path(__file__).resolve().parent


def unit(a):
    return a / norm(a)


class Pose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        cls.out = cls.folder / 'base'

    def pose(self):
        import solve
        if not self.out.exists():
            solve.main(['--out', str(self.out)])
        with np.load(self.out/'posed.npz') as z:
            return dict(z)

    def test_schema_controls_and_rest(self):
        z = self.pose()
        with np.load(HERE.parent/'body/posed.npz') as old:
            self.assertEqual(z.keys(), set(old.files))
            for k in z:
                self.assertEqual((z[k].shape,z[k].dtype), (old[k].shape,old[k].dtype))
            for k in ('names','parameter_names','f'):
                np.testing.assert_array_equal(z[k], old[k])
        with np.load(HERE.parents[2]/'human-lab/commander-mhr/runtime/assets/rig.npz') as rig:
            p = z['params'][rig['limit_parameter_index']]
            self.assertTrue(((p >= rig['limit_min']) & (p <= rig['limit_max'])).all())
        self.assertTrue(z['pose_correctives'])
        self.assertFalse(z['identity'].any())
        j = dict(zip(z['names'], z['rest_joints']))
        np.testing.assert_allclose(j['root'], 0, atol=.001)
        self.assertGreater(j['c_head'][1], 550)
        self.assertGreater(j['l_eye'][0], 0)
        self.assertGreater(j['r_eye'][2], j['c_head'][2])
        for s in 'rl':
            self.assertLess(j[s+'_foot'][1], -700)
        with Image.open(self.out/'preview.png') as im:
            self.assertEqual((im.size,im.mode), ((1895,830),'RGB'))
            self.assertGreater(np.asarray(im).std(), 7)

    def test_ik_landmarks_and_depth(self):
        z = self.pose()
        j = dict(zip(z['names'], z['joints']))
        uv = {k:p[:2]*[1,-1]*z['scale']+z['offset'] for k,p in j.items()}
        for k,x,y,tol in [('r_lowleg',790,562,16), ('r_uparm',1350,337,65),
                          ('l_uparm',1670,431,65), ('r_lowarm',1145,524,55),
                          ('l_lowarm',1715,630,55), ('r_wrist',1240,640,35),
                          ('l_wrist',1510,633,35), ('r_middle_null',1350,731,28),
                          ('l_middle_null',1400,720,28)]:
            self.assertLess(norm(uv[k]-[x,y]), tol, k)
        eyes = (uv['l_eye']+uv['r_eye'])/2
        self.assertLess(norm(eyes-[1545,214]), 35)
        self.assertGreater(unit(j['l_eye']-j['r_eye'])[0], .965)
        self.assertGreater(unit(j['r_eye_null']-j['r_eye'])[2], .93)
        self.assertGreater(j['r_lowleg'][2]-j['l_lowleg'][2], 110)
        self.assertGreater(j['r_lowleg'][2]-j['r_upleg'][2], 120)
        for s,sign in [('r',1),('l',-1)]:
            def a(name): return j[s+'_'+name]
            self.assertLess(a('foot')[0], a('lowleg')[0]-180)
            self.assertLess(a('lowleg')[0], a('upleg')[0]-140)
            bend = unit(a('lowleg')-a('upleg')) @ unit(a('foot')-a('lowleg'))
            self.assertTrue(-.15 < bend < .97)
            palm = unit(np.cross(a('index1')-a('pinky1'), a('middle1')-a('wrist')))*sign
            self.assertLess(palm[1], -.65)
            self.assertGreater(a('wrist')[2], a('lowarm')[2]+60)
            self.assertGreater(a('middle_null')[2], a('wrist')[2]+38)
            for d in ('index','middle','ring','pinky','thumb'):
                self.assertLess(a(d+'_null')[1], a('wrist')[1]+5)

    def test_replay_and_batched_fk(self):
        import solve
        z = self.pose()
        rig = solve.Rig()
        params = z['params']
        rng = np.random.default_rng(124)
        poses = np.clip(params + rng.normal(0,.05,(4,204)),rig.lo,rig.hi)
        batch = rig.fk(poses)
        for p, xyz in zip(poses,batch):
            _,j,_ = rig.native(p,z['identity'],True)
            np.testing.assert_allclose(xyz,j,atol=.002)
        for p,flag,vkey,jkey in [(params,True,'v','joints'),(np.zeros(204),False,'rest','rest_joints')]:
            v,j,root = rig.native(p,z['identity'],flag)
            np.testing.assert_allclose(v,z[vkey],atol=.001)
            np.testing.assert_allclose(j,z[jkey],atol=.001)
            if flag:
                np.testing.assert_allclose(root,z['root_translation_mm'])

    def test_stencil(self):
        import solve
        x = np.array([0.,.5,1.,.0000001])
        def f(a):
            self.assertTrue(((a>=0)&(a<=1)).all())
            return a*a
        jac = solve.jacobian(f,x,np.zeros_like(x),np.ones_like(x))
        np.testing.assert_allclose(jac, np.diag(2*x), atol=.0001)

    def test_collision_and_articulation_report(self):
        self.pose()
        report = json.loads((self.out/'report.json').read_text())
        self.assertGreaterEqual(len(report['stages']),2)
        for name in ('root_rx','root_ry','root_rz','spine_bend0','spine_bend1','neck_lean','head_lean',
                     'r_clavicle_ry','l_clavicle_rz','l_pinky3_rz','r_thumb0_ry','r_knee_bend','l_foot_bend'):
            self.assertIn(name,report['free'])
        for k,n in report['checks']['crossings']['by_region'].items():
            a,b=k.split(':')
            if {a[0],b[0]} == {'l','r'} or ('torso' in (a,b) and ('forearm' in k or 'hand' in k)):
                self.assertEqual(n,0,k)
        self.assertIn('l_thigh:r_thigh',report['checks']['contacts'])

    def test_identity_and_custom_camera(self):
        import solve
        base=self.pose()
        identity = np.linspace(-.09,.09,45,dtype=np.float32)
        path = self.folder/'input.npy'
        np.save(path,identity)
        out = self.folder/'custom'
        solve.main(['--identity',str(path),'--out',str(out),'--scale','1.0','--offset','1030','499'])
        with np.load(out/'posed.npz') as z:
            np.testing.assert_array_equal(z['identity'],identity)
            np.testing.assert_array_equal(z['offset'],[1030,499])
            self.assertEqual(float(z['scale']),1.)
            self.assertGreater(norm(z['rest']-base['rest']),1.)
        self.assertFalse(self.pose()['identity'].any())
        with self.assertRaises(FileExistsError):
            solve.main(['--out',str(out)])

    def test_reject_bad_inputs(self):
        import solve
        path = self.folder/'bad.npy'
        for bad in (np.zeros(44),np.zeros((1,45)),np.full(45,np.nan)):
            np.save(path,bad)
            with self.assertRaises(ValueError):
                solve.load_identity(path)
        for args in (['--scale','0'],['--offset','nan','0'],['--out',str(HERE.parent/'escape')]):
            with self.assertRaises(ValueError):
                solve.main(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
