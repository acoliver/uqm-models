import unittest
from pathlib import Path


VIEWER = Path(__file__).resolve().parents[1] / 'tools/human_face/landmark_view.html'


class LandmarkRegionViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = VIEWER.read_text()

    def test_frontal_regions_use_registered_landmarks_and_keep_presets(self):
        script = self.html.split('<script>', 1)[1].split('</script>', 1)[0]
        self.assertIn("['eyes',468,2.55,1.15]", script)
        self.assertIn("['mouth',13,1.9,1.6]", script)
        self.assertIn("['hair',10,3.4,2]", script)
        self.assertIn('brows: {points:', script)
        self.assertIn('cheeks: {points:', script)
        self.assertIn('chin: {points:', script)
        self.assertIn('const xs=points.map(i=>a[i][0])', script)
        self.assertIn('const pad=ipd*padX', script)

    def test_region_buttons_are_hash_deep_links_for_both_view_types(self):
        script = self.html.split('<script>', 1)[1].split('</script>', 1)[0]
        self.assertIn("location.hash.slice(1)", script)
        self.assertIn("window.addEventListener('hashchange'", script)
        self.assertIn("location.hash=region", script)
        self.assertIn("Object.assign(views,profile.views)", script)
        self.assertIn("Object.hasOwn(views,key)).map", script)
        self.assertIn("location.hash!=='#'+region", script)

    def test_color_mode_only_grayscales_base_images(self):
        script = self.html.split('<script>', 1)[1].split('</script>', 1)[0]
        self.assertIn('colorToggle', self.html)
        self.assertIn('ctx.filter', script)
        self.assertIn("grayscale(1)", script)
        self.assertIn('ctx.filter=\'none\'', script)

    def test_clean_comparison_suppresses_overlays_without_changing_controls(self):
        script = self.html.split('<script>', 1)[1].split('</script>', 1)[0]
        self.assertIn('cleanToggle', self.html)
        self.assertIn('cleanComparison', script)
        self.assertIn("if (!cleanComparison && enabled('grid'))", script)
        self.assertIn('if (!cleanComparison) landmarks(ctx,i,unit)', script)
        self.assertIn('if (!cleanComparison && overlay)', script)
        self.assertIn('cleanComparison', script[script.index('function update()'):])


if __name__ == '__main__':
    unittest.main()
