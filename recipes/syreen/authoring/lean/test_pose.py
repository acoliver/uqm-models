import unittest,sys,numpy as np
sys.path.insert(0,'../seat')
import fit,solve,diagnose
b=dict(np.load('../shoal/posed.npz'))
class Pose(unittest.TestCase):
 def setUp(self):self.z=dict(np.load('posed.npz'))
 def test_native(self):
  z=self.z;r=solve.Rig();p=z['params'];self.assertEqual(z.keys(),b.keys())
  for k in b:
   self.assertEqual((z[k].shape,z[k].dtype),(b[k].shape,b[k].dtype))
   if k not in ('v','params','joints','root_translation_mm','offset'):np.testing.assert_array_equal(z[k],b[k])
  np.testing.assert_array_equal(p[50:],b['params'][50:]);assert ((p>=r.lo)&(p<=r.hi)).all()
  for k,a in zip(('v','joints','root_translation_mm'),r.native(p,z['identity'],True)):np.testing.assert_array_equal(z[k],a)
  patches=fit.patches(fit.Fit(r,z),z['v'],z['joints']);assert len(patches)==3 and min(a['opposing'] for a in patches.values())>=3
 def test_crossings(self):
  def pairs(z):return set(map(tuple,diagnose.crossings(z['v'],z['f'])))
  assert pairs(self.z)<=pairs(b)
 def test_roll(self):
  z=self.z;j=dict(zip(z['names'],z['joints']));a=j['r_uparm'];d=a-j['l_uparm'];assert a[1]>180 and a[2]<165 and d[1]>150 and d[2]<120
  assert j['r_lowarm'][1]>j['l_lowarm'][1]+55
  assert solve.unit(sum(j[s+'_eye_null']-j[s+'_eye'] for s in 'rl'))[2]>.99
  for s in 'rl':assert np.linalg.norm(j[s+'_wrist']-b['joints'][list(z['names']).index(s+'_wrist')])<65
 def test_rest(self):
  from pose import gap
  assert 0<gap(self.z)<5
if __name__=='__main__':unittest.main()
