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

    def test_original_transfer_softens_brow_and_eye_lines_locally(self):
        p = np.array([[32.,1640.,112.],[32.,1637.,112.],[32.,1625.,112.],
                      [32.,1613.,112.],[70.,1600.,75.],[100.,1400.,20.]])
        n = np.tile([0.,0.,1.],(len(p),1))
        depth = np.full((1400, 1000), 1.e6)
        def detail(points):
            return (np.zeros(len(points)),)*5
        def sample(image, uv):
            return np.tile(np.asarray(image, dtype=float), (len(uv), 1))
        reference = np.array([118., 75., 54.])
        low = np.array([105., 68., 50.])
        sh = material.Portrait(detail, lambda *args: np.zeros(len(args[0])), sample,
                               reference, low)
        result = sh.shade(p,n,np.ones(len(p)),depth)
        baseline = sh.surface(p,n,np.ones(len(p)))
        brow_delta = np.linalg.norm(result[0]-baseline[0])
        crease_delta = np.linalg.norm(result[1]-baseline[1])
        trough_delta = np.linalg.norm(result[3]-baseline[3])
        self.assertLess(brow_delta, 12.)
        self.assertLess(crease_delta, 1.5)
        self.assertLess(trough_delta, 1.0)
        np.testing.assert_array_equal(result[5:], baseline[5:])

    def test_fitted_ear_diffuse_moderation_is_local_and_modest(self):
        p = np.array([[0.,1600.,105.],[0.,1600.,105.],
                      [0.,1450.,90.],[0.,1450.,90.]])
        n = np.array([[0.,0.,1.],[0.,0.,-1.],
                      [0.,0.,1.],[0.,0.,1.]])
        def detail(points):
            return (np.zeros(len(points)),)*5
        legacy = material.Portrait(detail, None, None, None, None)
        from human_face import pinna
        fitted = material.Portrait(detail, None, None, None, None, ear=pinna.DEFAULT)
        legacy_rgb = legacy.surface(p,n,np.ones(len(p)))
        fitted_rgb = fitted.surface(p,n,np.ones(len(p)))
        legacy_face_range = np.max(np.abs(legacy_rgb[0]-legacy_rgb[1]))
        fitted_face_range = np.max(np.abs(fitted_rgb[0]-fitted_rgb[1]))
        body_range = np.max(np.abs(fitted_rgb[2]-fitted_rgb[3]))
        self.assertGreater(legacy_face_range, 0.)
        self.assertLess(fitted_face_range, legacy_face_range)
        self.assertGreater(fitted_face_range, legacy_face_range * .7)
        self.assertEqual(body_range, 0.)
        np.testing.assert_array_equal(legacy_rgb[2:], fitted_rgb[2:])

    def test_texture_residual_keeps_full_unpainted_response(self):
        p = np.array([[32.,1640.,112.],[55.,1625.,112.]])
        n = np.tile([0.,0.,1.],(len(p),1))
        depth = np.zeros((1400,1000))
        def detail(points):
            return (np.zeros(len(points)),)*5
        residual = np.array([10.,-6.,4.])
        def sample(image, uv):
            color = np.asarray(image,dtype=float)
            return np.tile(color,(len(uv),1))
        low = np.array([100.,90.,80.])
        zero = material.Portrait(detail,lambda *args:np.zeros(len(args[0])),sample,
                                 low,low)
        full = material.Portrait(detail,lambda *args:np.zeros(len(args[0])),sample,
                                 low+residual,low)
        base = zero.shade(p,n,np.ones(len(p)),depth)
        result = full.shade(p,n,np.ones(len(p)),depth)
        restored = np.linalg.norm(result[0]-base[0]) / np.linalg.norm(residual)
        self.assertGreater(restored,1.2)
        self.assertLess(np.linalg.norm(result[1]-base[1]),
                        np.linalg.norm(result[0]-base[0]))
