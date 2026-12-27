import unittest
import numpy as np
from human_face import orbit_material as material


class OrbitMaterial(unittest.TestCase):
    def test_signed_iris_and_fixed_nose(self):
        p = np.array([[-53.,1625.,101.],[-48.,1625.,110.],[-41.,1625.,120.],[0.,1625.,141.]])
        uv = material.anatomical_eye_uv(p, 90)
        np.testing.assert_allclose(uv[:3,0], [80,86,96], atol=1.5)
        reflected = material.anatomical_eye_uv(p * [-1,1,1], -90)
        np.testing.assert_allclose(uv[:,0]+reflected[:,0], 263.)
        np.testing.assert_array_equal(uv[3], material.register(p)[3])
        np.testing.assert_array_equal(material.anatomical_eye_uv(p,32),material.register(p))

    def test_no_frontal_texture_on_back(self):
        p = np.array([[-67.,1590.,-21.],[8.,1560.,-67.]])
        n = np.tile([0.,0.,1.],(2,1))
        def detail(p):
            return (np.zeros(len(p)),)*5
        sh = material.Portrait(detail, None, None, None, None)
        np.testing.assert_array_equal(sh.shade(p,n,np.ones(2),None,180),sh.surface(p,n,np.ones(2)))
