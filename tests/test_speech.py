import numpy as np, unittest
from human_face.speech import gestures

class Gestures(unittest.TestCase):
    def test_closures(self):
        for phone in 'MPB':
            g=gestures([('AA',0,.21),(phone,.21,.245),('IY',.245,.48)],np.ones(17),24)
            self.assertEqual(g[5,0],0.)
            self.assertGreater(g[2,0],g[8,0])
            self.assertGreater(g[8,2],g[2,2])
            self.assertEqual(g[-1].max(),0.)

    def test_rounding_tongue_and_contact(self):
        g=gestures([('UW',0,.2),('L',.2,.4),('V',.4,.6)],np.ones(20),24)
        self.assertGreater(g[2,1],.8)
        self.assertGreater(g[7,3],.75)
        self.assertGreater(g[12,4],.8)
        self.assertTrue(np.all((g>=0)&(g<=1)))

    def test_invalid_and_silent(self):
        for source in [[('AA',.2,.1)],[('AA',0,np.nan)]]:
            with self.assertRaises(ValueError): gestures(source,np.ones(8),24)
        self.assertFalse(gestures([('AA',0,.3)],np.zeros(15),24).any())
        self.assertFalse(gestures([('SIL',0,.3)],np.ones(15),24).any())
