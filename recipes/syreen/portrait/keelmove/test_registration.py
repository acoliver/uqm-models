import unittest
import numpy as np
from keelmove import oral
from opal.skin import skin_render as s

class Registration(unittest.TestCase):
    def test_pose_and_jaw(self):
        for key,i in [('003',9),('040',3),('040',29),('003',21)]:
            with np.load(oral.ROOT / f'keelmove/expression-study/delivery/{key}.npz', allow_pickle=False) as track:
                g=oral.geometry(key,i)
                uv,_=s.still.face_map()
                local,_,_=oral._head_local(key,i)
                reference,_,_=oral._head_local(key,0)
                absolute,_,_=oral.head_transform(int(oral._study(key)['indices'][i]))
                bind=oral._body()['studio_rest_head_state']
                from keelmove import neutral
                corrected_local=oral._safe_lip_pose(local,neutral.correct(local,uv,reference),track['weights'][i,0],0.0)
                expected=track['v'][i]+(absolute*__import__('scipy').spatial.transform.Rotation.from_quat(bind[3:7]).inv()).apply(
                    corrected_local-local)
                np.testing.assert_allclose(g['v'][:18439],expected,atol=2e-4,rtol=0)
                exterior=(uv[:,0]<610)|(uv[:,0]>935)|(uv[:,1]<655)|(uv[:,1]>865)
                np.testing.assert_array_equal(g['v'][:18439][exterior],track['v'][i][exterior])
                self.assertAlmostEqual(g['aperture'],track['weights'][i,0])

    def test_rim_weld_and_arch_location(self):
        g=oral.geometry('040',3)
        f=g['f'][g['part']<2]
        edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
        self.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
        teeth=g['v'][np.unique(g['f'][g['part']==3])]
        self.assertLess(np.linalg.norm(teeth-g['v'][3318],axis=1).min(),15)

    def test_depth(self):
        for key,i,want in [('040',3,True),('003',14,True),('003',16,False),('040',0,False)]:
            g=oral.geometry(key,i)
            c=s.still.camera(s.model(),'portrait',0)[1]
            p=g['v']@c[:3]+c[3];p[:,:2]+=np.array([200,110])-p[2747,:2]
            _,t,_=s.raster(p,g['f'],400,220)
            count=(g['part'][t[t>=0]]==3).sum()
            self.assertTrue(count>60 if want else count==0,(key,i,count))

    @staticmethod
    def _upper_coverage(key, frame):
        g=oral.geometry(key,frame)
        camera=s.still.camera(s.model(),'portrait',0)[1]
        projected=g['v']@camera[:3]+camera[3]
        anchor=projected[2747,:2].copy()
        seam=(projected[3318,0]+projected[3319,0])/2
        scale=4
        projected[:,:2]=(projected[:,:2]-anchor)*scale+np.array([840,520])
        seam_x=int(round((seam-anchor[0])*scale+840))
        _,tri,_=s.raster(projected,g['f'],1680,1040)
        pixels=np.indices(tri.shape)[1]
        visible=g['part'][tri.clip(min=0)]==3
        visible &= tri>=0
        return (int(np.count_nonzero(visible & (pixels<seam_x))),
                int(np.count_nonzero(visible & (pixels>=seam_x))))

    def test_upper_incisors_cover_both_sides_of_neutral_seam_at_peaks(self):
        for key,frame in [('003',14),('040',3)]:
            left,right=self._upper_coverage(key,frame)
            self.assertGreater(left,0,(key,frame,left,right))
            self.assertGreater(right,0,(key,frame,left,right))
            self.assertGreater(min(left,right)/max(left,right),0.25,
                               (key,frame,left,right))

    def test_registered_dental_assembly_is_rigid_and_smirk_endpoint_is_original(self):
        base=oral.dental_registration(0.0)
        end=oral.dental_registration(1.0)
        self.assertAlmostEqual(np.linalg.det(base[0].as_matrix()),1.0,places=10)
        self.assertAlmostEqual(float(base[0].magnitude()),0.0,places=10)
        self.assertAlmostEqual(float(end[0].as_euler('xyz',degrees=True)[2]),2.2,places=10)
        np.testing.assert_allclose(end[1],[3.0,1552.8,131.0],atol=1e-12,rtol=0)
        uv,_=s.still.face_map()
        reference=oral._head_local('040',0)[0]
        from keelmove import neutral
        shift=neutral.correction(reference,uv)[[3318,3319],1].mean()
        np.testing.assert_allclose(base[1]-end[1],[0.0,shift,0.0],atol=1e-10,rtol=0)
        points=np.array([[-20.,0.,130.],[20.,0.,130.],[0.,20.,130.]])
        moved=base[0].apply(points-__import__('commander.station.dental',fromlist=['MOUTH_CENTER']).MOUTH_CENTER)+base[1]
        np.testing.assert_allclose(np.linalg.norm(moved[0]-moved[1]),40.0,atol=1e-10,rtol=0)

    def test_registration_moves_all_arch_and_tongue_vertices_rigidly_after_hinge_pose(self):
        from commander.station.dental import MOUTH_CENTER
        for smirk in (0.0,1.0):
            key,frame='040',3
            study=oral._study(key)
            jaw=float(study['weights'][frame,0])
            dental=oral._dental()
            posed,faces,_=dental.pose(min(1.,jaw*8./(.262*11.4)),
                                      float(study['weights'][frame,3]),
                                      float(study['weights'][frame,1]))
            used=np.unique(faces.ravel())
            rotation,translation=oral.dental_registration(smirk)
            registered=rotation.apply(posed[used]-MOUTH_CENTER)+translation
            absolute,_,origin=oral.head_transform(int(study['indices'][frame]))
            bind=oral._body()['studio_rest_head_state']
            transform=absolute*__import__('scipy').spatial.transform.Rotation.from_quat(bind[3:7]).inv()
            expected=transform.apply(registered-bind[:3]*10.0)+origin
            actual=oral.geometry(key,frame,smirk)['v'][-len(used):]
            np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=0)

    def test_closed_states_keep_teeth_hidden_with_registered_arches(self):
        for key,frame in [('003',0),('003',16),('040',0)]:
            self.assertFalse(oral.teeth_visible(oral.geometry(key,frame),0.0),(key,frame))

    def test_oral_shading_keeps_original_studio_uv(self):
        from keelmove import portrait
        _,_,_,_,attrs,_=portrait._scene('003',10)
        uv,weight=s.still.face_map()
        np.testing.assert_array_equal(attrs[:len(uv),9:12],np.c_[uv,weight].astype('f'))

    def test_review_crop_includes_eyes_and_mouth(self):
        from syreen.authoring.keelmove import perform
        a=np.zeros((642,1458,3),'B');a[170,1170]=255;a[220,1170]=255
        self.assertEqual(np.asarray(perform._face_crop(a)).sum(),1530)
