import unittest
import numpy as np

class HeadForm(unittest.TestCase):
    def setUp(self):
        from human_face.head_form import HeadFrame, Shape
        self.Shape = Shape
        self.frame = HeadFrame.from_landmarks
        self.landmarks = np.array([[-.5,0,0],[.5,0,0],[0,1,0.]])
        self.points = np.array([[0,-2,.4],[0,-2.25,-.32],[1,-1.12,-.6],[.87,-.47,.01],[0,-4,0],[0,1,0.]])

    def test_identity_and_remote(self):
        f = self.frame(*self.landmarks)
        np.testing.assert_array_equal(f.apply(self.points,self.Shape()), self.points)
        np.testing.assert_array_equal(f.apply(self.points,self.Shape(chin_lift=.18))[-2:], self.points[-2:])

    def test_bidirectional(self):
        f = self.frame(*self.landmarks)
        for direction in (-1,1):
            for field,i,axis in [('chin_lift',0,1),('chin_depth',0,2),('throat_depth',1,2),('jaw_width',2,0),('cheek_width',3,0)]:
                v=f.apply(self.points,self.Shape(**{field:direction*.06}))
                self.assertGreater(direction*(v-self.points)[i,axis],.008,field)

    def test_similarity_and_permutation(self):
        r=np.array([[0.,0,1],[1,0,0],[0,1,0]])
        transform=lambda x:x@r*55+[40,-5,1]
        cfg=self.Shape(chin_depth=.05,jaw_lift=.1,neck_width=-.09,brow_depth=.02)
        v=self.frame(*self.landmarks).apply(self.points,cfg)
        w=self.frame(*transform(self.landmarks)).apply(transform(self.points[::-1]),cfg)
        np.testing.assert_allclose(w,transform(v[::-1]),atol=1e-11)

    def test_invalid(self):
        with self.assertRaises(ValueError):self.frame(*np.zeros((3,3)))
        with self.assertRaises(ValueError):self.frame(*np.eye(3)*np.nan)
        for value in (1.,np.nan,np.inf):
            with self.assertRaises(ValueError):self.Shape(chin_depth=value)
