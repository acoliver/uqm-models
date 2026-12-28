import unittest
import numpy as np
from human_face.landmark_report import measures, page, manual_pairs


class ReportTests(unittest.TestCase):
    def test_units(self):
        p = np.zeros((478, 2))
        p[468], p[473] = (0, 0), (100, 0)
        p[13, 1], p[61, 1], p[291, 1] = 20, 16, 18
        p[145, 1], p[374, 1] = 7, 9
        p[152, 1] = 120
        m = measures(p)
        self.assertEqual(m['Mouth corner lift'], 3)
        self.assertEqual(m['Mean lid opening'], 8)
        self.assertEqual(m['Eye line to chin'], 120)
        q = p @ np.array([[0, -1], [1, 0]]) + [10, 4]
        for k, v in measures(q).items():
            self.assertAlmostEqual(m[k], v)

    def test_safe_page(self):
        html = page({'candidateName': '</script><script>bad()'})
        self.assertNotIn('</script><script>bad()', html)
        self.assertNotIn('__LANDMARK_DATA__', html)
        self.assertIn('canvas', html)
        with self.assertRaises(ValueError):
            page({'a': [float('nan')]})

    def test_manual_alignment(self):
        mat = np.diag([.5, .5, 1])
        points = manual_pairs({'Ear': [[10, 16], [22, 28]]}, mat)
        self.assertEqual(points, [{'label':'Ear', 'a':[10,16], 'b':[11,14]}])
        with self.assertRaises(ValueError):
            manual_pairs({'Ear': [[1, 2], [3, np.inf]]}, mat)
