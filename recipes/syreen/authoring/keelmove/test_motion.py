import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "motion.npz"


class MotionArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = np.load(ROOT / "daybreakfit/curve/day-bed.npz")
        cls.motion = np.load(OUT)

    def test_archive_schema_and_exact_neutral_replay(self):
        self.assertEqual(self.motion["v"].shape, (174, 18439, 3))
        self.assertEqual(self.motion["joints"].shape, (174, 127, 3))
        self.assertEqual(self.motion["state"].shape, (174, 127, 8))
        self.assertEqual(self.motion["controls"].shape, (174, 3))
        np.testing.assert_array_equal(self.motion["v"][0], self.day["v"])
        np.testing.assert_array_equal(self.motion["v"][-1], self.day["v"])
        np.testing.assert_array_equal(self.motion["state"][0], self.day["lilt_state"])
        np.testing.assert_array_equal(self.motion["state"][-1], self.day["lilt_state"])
        np.testing.assert_array_equal(self.motion["controls"][[0, -1]], np.zeros((2, 3)))

    def test_only_neck_head_region_moves_and_joint_segments_are_rigid(self):
        names = self.day["names"].astype(str)
        joint = {name: i for i, name in enumerate(names)}
        self.assertGreater(float(np.max(np.abs(self.motion["controls"]))), 1.0)
        self.assertGreater(float(np.max(np.linalg.norm(self.motion["v"] - self.motion["v"][0], axis=2))), 1.0)
        self.assertGreater(float(np.max(np.linalg.norm(self.motion["joints"][:, joint["c_head"]] - self.motion["joints"][0, joint["c_head"]], axis=1))), 1.0)
        self.assertEqual(float(np.max(np.linalg.norm(self.motion["joints"][:, joint["l_uparm"]] - self.motion["joints"][0, joint["l_uparm"]], axis=1))), 0.0)
        self.assertEqual(float(np.max(np.linalg.norm(self.motion["joints"][:, joint["l_upleg"]] - self.motion["joints"][0, joint["l_upleg"]], axis=1))), 0.0)
        frames = self.motion["joints"]
        self.assertTrue(np.isfinite(frames).all())


if __name__ == "__main__":
    unittest.main()
