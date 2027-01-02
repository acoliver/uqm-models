import numpy as np
import unittest
class Perch(unittest.TestCase):
 def test_zero(self):
    import perch as m
    p=m.source['params'];z=m.evaluate(p,0)[0]
    for k in ('v','joints'):np.testing.assert_allclose(z[k],m.source[k],atol=.002)
 def test_pose(self):
    z=dict(np.load('posed.npz'));import perch as m
    r=m.r;p=z['params'];assert ((p>=r.lo)&(p<=r.hi)).all()
    assert np.array_equal(p[50:],m.source['params'][50:])
    fresh,state=m.evaluate(p,float(z['thoracic_deg']))
    for k in fresh:np.testing.assert_array_equal(fresh[k],z[k])
    j=dict(zip(z['names'],z['joints']));v=z['v'];a=m.parents[1:]
    length=lambda x:np.linalg.norm(x[1:]-x[a],axis=1)
    err=max(abs(length(z['joints'])-length(z['rest_joints'])))
    for n in 'c_spine2 c_spine3 c_head r_uparm l_uparm r_lowarm l_lowarm r_wrist l_wrist'.split():print(n,j[n])
    d=j['r_uparm']-j['l_uparm'];h=[v[i,1].min() for i in m.contacts];g=m.solve.unit(sum(j[s+'_eye_null']-j[s+'_eye'] for s in 'lr'))
    print('slope depth gaze bottoms global length error',np.degrees(np.arctan2(d[1],-d[0])),d[2],g,h,v[:,1].min(),err)
    assert err<.01 and abs(d[2])<80 and g[2]>.995 and max(abs(np.array(h)+175))<4
    assert j['c_head'][1]>=170 and j['l_uparm'][1]>25 and j['r_uparm'][0]<380
    assert not m.pairs(v)-m.pairs(z['rest'])
 def test_combined(self):
    c=dict(np.load('combined.npz'));import perch as m
    z=dict(np.load('posed.npz'));a=m.combine(z,m.evaluate(z['params'],float(z['thoracic_deg']))[1])
    for k in a:np.testing.assert_array_equal(c[k],a[k])
    assert not m.pairs(c['v'])-m.pairs(c['rest'])
if __name__=='__main__':unittest.main()
