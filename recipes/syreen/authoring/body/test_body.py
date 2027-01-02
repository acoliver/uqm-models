import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

class NativeBodyContract(unittest.TestCase):
    def test_export_has_native_mesh_controls_and_camera(self):
        data = np.load(HERE / 'posed.npz', allow_pickle=False)
        self.assertTrue({'v', 'rest', 'f', 'joints', 'names', 'rest_joints', 'params', 'identity', 'scale', 'offset'} <= set(data.files))
        self.assertEqual(data['v'].shape, data['rest'].shape)
        self.assertEqual(data['v'].ndim, 2)
        self.assertEqual(data['v'].shape[1], 3)
        self.assertEqual(data['f'].shape[1], 3)
        self.assertEqual(data['joints'].shape, data['rest_joints'].shape)
        self.assertEqual(data['names'].dtype.kind, 'U')
        self.assertEqual(data['params'].shape, (204,))
        self.assertEqual(data['identity'].shape, (45,))
        self.assertTrue(np.isfinite(data['v']).all())
        self.assertGreater(float(data['scale']), 0)
        self.assertTrue(bool(data['pose_correctives']))
        rig = np.load(HERE.parents[3] / 'scratch/human-lab/commander-mhr/runtime/assets/rig.npz', allow_pickle=False)
        for idx, low, high in zip(rig['limit_parameter_index'], rig['limit_min'], rig['limit_max'], strict=True):
            self.assertGreaterEqual(float(data['params'][idx]), float(low) - 1e-5)
            self.assertLessEqual(float(data['params'][idx]), float(high) + 1e-5)

    def test_pose_is_native_joint_deformation_not_vertex_warp(self):
        data = np.load(HERE / 'posed.npz', allow_pickle=False)
        self.assertEqual(data['f'].shape[0], 36874)
        self.assertEqual(data['v'].shape[0], 18439)
        self.assertGreater(float(np.linalg.norm(data['v'] - data['rest'])), 10.0)
        self.assertTrue(np.isfinite(data['joints']).all())

    def test_reference_and_reproducible_builder_are_recorded(self):
        self.assertTrue((HERE / 'build.py').is_file())
        self.assertTrue((HERE / 'notes.md').is_file())
        self.assertTrue((HERE / 'preview.png').is_file())

if __name__ == '__main__':
    unittest.main()
