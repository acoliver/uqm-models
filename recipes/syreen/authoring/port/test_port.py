import unittest
import numpy as np
from PIL import Image


class TestPort(unittest.TestCase):
    def test_native(self):
        import native
        v,f,s,n = native.evaluate()
        a = np.load('talana.npz')
        np.testing.assert_allclose(v[a['ids']],a['rest'],atol=.001)
        self.assertEqual(len(np.unique(a['ids'])),len(a['ids']))
        np.testing.assert_array_equal(a['ids'][a['faces']], f[np.isin(f,a['ids']).all(1)])
        self.assertTrue(150 < np.ptp(a['rest'][:,1]) < 310)

    def test_fit(self):
        a=np.load('talana.npz')
        self.assertGreater(len(a['targets']),32)
        np.testing.assert_allclose(a['targets'][:2],[[575.5,447.5],[868.5,419.5]])
        p=(a['controls'] @ a['fitted']) @ a['camera'][:3] + a['camera'][3]
        errors=np.linalg.norm(p[:,:2]-a['targets'],axis=1)
        self.assertLess(errors[:2].max(),1.)
        self.assertLess(np.sqrt(np.mean(errors**2)),6.)
        delta=np.linalg.norm(a['fitted']-a['rest'],axis=1)
        self.assertTrue(3 < delta.max() < 26)
        self.assertEqual(delta[a['rest'][:,1]<a['rest'][:,1].min()+5].max(),0)
        f=a['faces']
        def raw(v):
            i,j,k=v[f].transpose(1,0,2)
            return np.cross(j-i,k-i)
        self.assertFalse(((raw(a['rest'])*raw(a['fitted'])).sum(1)<0).any())

    def test_local_transfer(self):
        import native, fit
        v,_,s,n=native.evaluate()
        a=np.load('talana.npz')
        np.testing.assert_allclose(fit.apply(v,s,n)[a['ids']],a['fitted'],atol=.001)
        b,_,t,m=native.evaluate(changes={'head_lean':.15},identity0=.8)
        out=fit.apply(b,t,m)
        self.assertFalse(np.array_equal(b,v))
        keep=np.ones(len(b),bool); keep[a['ids']]=False
        np.testing.assert_array_equal(out[keep],b[keep])
        np.testing.assert_allclose((out-b)[a['ids']]@fit.frame(t,m),a['local_delta'],atol=.001)

    def test_visibility(self):
        from render import raster
        tri=np.array([[0.,0.,2.],[5.,0.,3.],[0.,5.,2.]])
        v=np.vstack([tri,tri-[0,0,2]])
        z,idx,bary=raster(v,np.arange(6).reshape(2,3),6,6)
        self.assertEqual(idx[1,1],0)
        self.assertEqual(idx[5,5],-1)
        self.assertAlmostEqual(z[1,1],2.3,places=5)
        np.testing.assert_allclose(bary[1,1],[.4,.3,.3],atol=1e-6)

    def test_previews(self):
        ref=np.asarray(Image.open('../../obsidian/ember/release/tide.png').convert('RGB'),float)
        rgb=np.asarray(Image.open('bald.png').convert('RGB'),float)
        matte=np.asarray(Image.open('matte.png').convert('RGB'),float)
        self.assertEqual(rgb.shape,ref.shape); self.assertEqual(rgb.shape,matte.shape)
        for x,y in [(575,447),(868,419)]:
            box=np.s_[y-20:y+20,x-60:x+60]
            self.assertLess(np.abs(rgb[box]-ref[box]).mean(),6)
            self.assertGreater(np.abs(rgb[box]-matte[box]).mean(),15)
        self.assertFalse(((rgb[:,:,0]>150)&(rgb[:,:,0]>rgb[:,:,2]*1.35)).any())

if __name__=='__main__': unittest.main()
