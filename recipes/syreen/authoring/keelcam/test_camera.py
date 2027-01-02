import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


class FixedCameraContract(unittest.TestCase):
    def test_camera_is_row_vector_orthographic_for_sprite_frame(self):
        camera = json.loads((ROOT / "camera.json").read_text())
        matrix = np.asarray(camera["matrix"], dtype=float)
        self.assertEqual(matrix.shape, (4, 3))
        self.assertEqual(camera["projection"], "orthographic")
        self.assertEqual(camera["frame_px"], [972, 428])
        points = np.array([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
        projected = points @ matrix
        self.assertEqual(projected.shape, (2, 3))
        self.assertAlmostEqual(projected[1, 0] - projected[0, 0], matrix[0, 0])
        self.assertAlmostEqual(projected[1, 1] - projected[0, 1], matrix[0, 1])
        self.assertAlmostEqual(projected[1, 2] - projected[0, 2], matrix[0, 2])

    def test_comparison_is_delivered_at_sprite_resolution(self):
        with Image.open(ROOT / "comparison.png") as image:
            self.assertEqual(image.size, (972, 428))

    def test_contact_report_uses_actual_mesh_and_records_limitations(self):
        report = json.loads((ROOT / "verification.json").read_text())
        self.assertEqual(report["bed_support"]["bed_plane_y_mm"], -170.75)
        self.assertGreater(report["bed_support"]["vertex_count_within_2mm"], 0)
        self.assertEqual(report["crossings"]["new"], 0)
        self.assertIn("l_shin:r_foot", report["leg_contacts"])
        self.assertTrue(report["limitations"])


if __name__ == "__main__":
    unittest.main()
