import unittest
import numpy as np
from human_face.speech import gestures

class Coverage(unittest.TestCase):
    def test_sustained_unaligned_voice(self):
        power = np.r_[np.zeros(5), np.linspace(.3, 1, 13), np.zeros(12)]
        a = gestures([], power, bridge_gaps=True)
        self.assertGreater(a[15, 0], a[8, 0])
        self.assertGreater(a[8, 0], .06)
        self.assertLessEqual(a.max(), .36)
        self.assertFalse(a[:5].any() or a[18:].any() or a[:, 1:].any())

    def test_protect_phones_and_brief_noise(self):
        for name in ('P', 'M', 'B', 'AA', 'SIL'):
            p = [(name, 0, .8)]
            np.testing.assert_equal(gestures(p, np.ones(18), bridge_gaps=True),
                                    gestures(p, np.ones(18)))
        self.assertFalse(gestures([], [0, 1, 1, 0], bridge_gaps=True).any())
