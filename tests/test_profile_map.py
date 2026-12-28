import copy
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from human_face.profile_map import profile, alignment
from human_face.landmark_report import page


class ProfileMapTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(sizes=[[120, 130], [80, 80]], anchors=['eye', 'lip'],
                         points={'eye': [80, 30, 40, 15], 'lip': [80, 80, 40, 40],
                                 'rim': [30, 30, 12, 20], 'tip': [30, 70, 17, 39]},
                         uncertain=['tip'], outline=[['rim', 'tip']], structure=[['eye', 'rim']],
                         measures=[['Height', 'rim', 'tip', 'y']], views={'ear': [10, 10, 60, 80]},
                         step=10)

    def test_ear_is_held_out(self):
        fit = alignment(self.spec)
        np.testing.assert_allclose(fit['delta'], [[0, 0], [0, 0], [-6, 10], [4, 8]])
        variant = copy.deepcopy(self.spec)
        variant['points']['tip'][2] += 10
        np.testing.assert_array_equal(fit['matrix'], alignment(variant)['matrix'])

    def test_data_and_template(self):
        data = profile(Image.new('RGB', (120, 130)), Image.new('RGB', (80, 80)), self.spec, 'Test')
        self.assertEqual(data['profile']['uncertain'], [3])
        self.assertEqual(data['features'], [(2, 3)])
        self.assertEqual(data['metrics'], [dict(label='Height', a=40, b=38)])
        self.assertEqual(data['profile']['views']['full'], [0, 0, 120, 130])
        html = page(data)
        self.assertIn('AI-inferred', html)
        self.assertNotIn('__LANDMARK_DATA__', html)

    def test_bad_inputs(self):
        for edit in [dict(anchors=['eye', 'eye']), dict(uncertain=['unknown']),
                     dict(outline=[['rim', 'unknown']]), dict(sizes=[[40, 30], [80, 80]]),
                     dict(views={'ear': [-1, 30, 50, 40]}), dict(step=0),
                     dict(measures=[['width', 'rim', 'tip', 'bad']])]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                profile(Image.new('RGB', (120, 130)), Image.new('RGB', (80, 80)), self.spec | edit, 'Test')

    def test_commander_marks(self):
        path = Path(__file__).resolve().parents[1] / 'docs/commander-review/cypress-profile.json'
        spec = json.loads(path.read_text())
        fit = alignment(spec)
        self.assertTrue(np.allclose(fit['delta'][[list(spec['points']).index(k) for k in spec['anchors']]], 0))
        self.assertGreaterEqual(len(spec['points']), 60)
        self.assertEqual(set(spec['views']), {'ear', 'hair', 'face', 'neck'})
        self.assertGreater(len(spec['uncertain']), 0)
        for k in ('Helix peak', 'Lobe tip', 'Lower insertion', 'Nape', 'Jaw angle', 'Crown'):
            self.assertIn(k, spec['points'])
