import unittest

import numpy as np

from human_face.portrait_material import prepare, shade


class PortraitMaterial(unittest.TestCase):
    def setUp(self):
        self.names = ["l_eye", "r_eye", "head", "c_neck"]
        self.joints = np.array([
            [-10.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 12.0, 0.0],
            [0.0, 2.0, 0.0],
        ])
        # Eye patches are separate triangles near each eye. The last triangle is
        # outside both candidate regions and remains untagged.
        self.vertices = np.array([
            [-10.0, 0.0, -1.0], [-9.0, 0.0, -1.0], [-10.0, 1.0, -1.0],
            [10.0, 0.0, -1.0], [9.0, 0.0, -1.0], [10.0, 1.0, -1.0],
            [0.0, 12.0, 0.0], [1.0, 12.0, 0.0], [0.0, 13.0, 0.0],
        ])
        self.faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        self.config = {
            "skin_rgb": (160.0, 110.0, 85.0),
            "hair_rgb": (45.0, 30.0, 25.0),
            "age_years": 30,
            "stubble": 0.0,
        }
        self.state = prepare(self.vertices, self.faces, self.joints, self.names, self.config)

    def test_prepare_builds_local_frame_and_eye_components(self):
        np.testing.assert_allclose(self.state["eye_mid"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(self.state["spacing"], 20.0)
        np.testing.assert_array_equal(self.state["eye_candidate_faces"], [True, True, False])
        np.testing.assert_array_equal(self.state["eye_components"], [0, 1, -1])
        np.testing.assert_array_equal(self.state["eye_surface_vertices"], [0, 1, 2, 3, 4, 5])

    def test_disconnected_overlapping_eye_surface_does_not_receive_iris_color(self):
        vertices = np.vstack((self.vertices, [
            [-10.0, 0.0, 2.0], [-9.0, 0.0, 2.0], [-10.0, 1.0, 2.0],
        ]))
        faces = np.vstack((self.faces, [9, 10, 11]))
        state = prepare(vertices, faces, self.joints, self.names, self.config)

        np.testing.assert_array_equal(state["eye_components"], [0, 1, -1, -1])
        point = [-10.0, 0.0, -4.0]
        normal = [[0.0, 0.0, -1.0]]
        eye_color = shade([point], normal, [0], [1.0], state)[0]
        disconnected_color = shade([point], normal, [3], [1.0], state)[0]
        self.assertFalse(np.allclose(eye_color, disconnected_color))

    def test_shade_eye_patch_and_ao(self):
        # The eye midpoint is x=+/-0.5 in the local frame, and local +z is
        # the front of this synthetic face.
        points = np.array([[-10.0, 0.0, -4.0], [0.0, 0.0, -4.0]])
        normals = np.tile([0.0, 0.0, -1.0], (2, 1))
        colors = shade(points, normals, [0, 2], [1.0, 0.5], self.state)
        self.assertEqual(colors.dtype, np.float32)
        self.assertTrue(np.isfinite(colors).all())
        self.assertTrue(np.all((colors >= 0.0) & (colors <= 255.0)))
        self.assertFalse(np.allclose(colors[0], colors[1]))
        # AO is applied after shading, so halving it halves the un-clipped RGB.
        unoccluded = shade(points[:1], normals[:1], [2], [1.0], self.state)[0]
        half_occluded = shade(points[:1], normals[:1], [2], [0.5], self.state)[0]
        np.testing.assert_allclose(half_occluded, unoccluded * 0.5, atol=1e-5)

    def test_prepare_rejects_invalid_surface_and_landmarks(self):
        with self.assertRaises(ValueError):
            prepare(self.vertices, np.array([[0, 1, 99]]), self.joints, self.names, self.config)
        with self.assertRaises(ValueError):
            prepare(self.vertices, self.faces, self.joints[:3], self.names, self.config)
        with self.assertRaises(ValueError):
            prepare(self.vertices, self.faces, self.joints, ["head", "neck", "left"], self.config)

    def test_shade_rejects_invalid_samples_and_face_ids(self):
        with self.assertRaises(ValueError):
            shade([[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], [3], [1.0], self.state)
        with self.assertRaises(ValueError):
            shade([[0.0, 0.0]], [[0.0, 0.0, 1.0]], [0], [1.0], self.state)
        with self.assertRaises(ValueError):
            shade([[0.0, 0.0, np.nan]], [[0.0, 0.0, 1.0]], [0], [1.0], self.state)


if __name__ == "__main__":
    unittest.main()
