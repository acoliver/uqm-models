import unittest
import numpy as np
from human_face import facial_planes, pinna, cervical, hair_border


class PortraitFit(unittest.TestCase):
    def test_lobule_drops_below_insertion(self):
        v = np.array([[68.,1578.,31.], [77.,1578.,28.]])
        d = pinna.field(v)[1]
        self.assertGreater(d[0,1]-d[1,1], 4.)

    def test_profile_cartilage_uses_rotated_normal(self):
        p = np.array([[-77.,1610.,18.]])
        base = np.full_like(p,120.)
        n = np.array([[0.,0.,1.]])
        self.assertFalse(np.array_equal(pinna.shade(p,n,base,yaw=90),base))
        np.testing.assert_array_equal(pinna.shade(p,n,base,yaw=-90),base)

    def test_combined_scope(self):
        v = np.array([[54.,1528.,18.],[53.,1540.,75.],[0.,1540.,128.],[32.,1625.,124.],[68.,1578.,31.]])
        m,d = facial_planes.cage(v,facial_planes.COMMANDER,np.array([1,1,1,1,0],bool),ear=pinna.DEFAULT,neck=cervical.COMMANDER)
        np.testing.assert_array_equal(m,[1,1,0,0,0]); self.assertGreater(d[0,0],2); self.assertLess(d[1,0],-2)
        np.testing.assert_array_equal(d[~m],0.)

    def test_neck_field_replaces_legacy_insertion_without_stack(self):
        v = np.array([[57., 1516., 25.], [-57., 1516., 25.]])
        allowed = np.ones(len(v), dtype=bool)
        _, legacy = facial_planes.cage(v, facial_planes.COMMANDER, allowed)
        _, combined = facial_planes.cage(
            v, facial_planes.COMMANDER, allowed, neck=cervical.COMMANDER)
        neck_active, neck_delta = cervical.field(v, cervical.COMMANDER)
        self.assertTrue(np.all(neck_active))
        np.testing.assert_allclose(combined, neck_delta, atol=1e-10)
        self.assertGreater(legacy[0, 0], 1.0)
        self.assertLess(legacy[1, 0], -1.0)
        self.assertGreater(np.linalg.norm(legacy - combined), 1.0)

    def test_guides_descend_to_helix(self):
        p=np.broadcast_to([73.,1650.,21.],(2,30,3)).copy(); p[1,:,0]*=-1
        b={'points':p.copy()}; hair_border.flow(b,pinna.rim_height)
        np.testing.assert_array_equal(b['points'][:,0],p[:,0]); self.assertLess(b['points'][:,-1,1].max(),1641.)
