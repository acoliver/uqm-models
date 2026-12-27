"""Regression tests for strand contacts with triangle surfaces."""

import unittest

import numpy as np

from human_face import strand_mesh


class StrandContactTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([
            [-2., -2., 0.], [2., -2., 0.], [0., 2., 0.],
        ])
        self.faces = np.array([[0, 1, 2]], dtype=np.int64)
        self.ids = np.array([0])
        self.bc = np.array([[0.25, 0.25, 0.5]])

    @staticmethod
    def strand(root, following):
        points = np.zeros((1, 30, 3), dtype=np.float32)
        points[0, 0] = root
        points[0, 1] = following
        points[0, 2:] = following
        return points

    def collide(self, points):
        return strand_mesh.collision_mask(points, self.ids, self.bc,
                                          self.vertices, self.faces)

    def test_coplanar_segment_overlap_is_collision(self):
        points = self.strand([0., 0., 0.], [1., 0., 0.])
        np.testing.assert_array_equal(self.collide(points), [True])

    def test_non_root_segment_start_contact_is_collision(self):
        lower = np.array([-3., -3., -1.])
        dims = np.array([7, 7, 3], dtype=np.int32)
        offsets, entries = strand_mesh._build_grid(
            self.vertices, self.faces, lower, 1.0, dims)
        start = np.array([0., 0., 0.])
        end = np.array([0., 0., 1.])

        self.assertTrue(strand_mesh._segment_hits(
            start, end, self.vertices, self.faces, offsets, entries,
            lower, 1.0, dims, False))
        self.assertFalse(strand_mesh._segment_hits(
            start, end, self.vertices, self.faces, offsets, entries,
            lower, 1.0, dims, True))

    def test_grid_edge_contact_is_collision(self):
        points = np.zeros((1, 30, 3), dtype=np.float32)
        points[0, 0] = [0., 2., 0.]
        points[0, 1] = [0., 2., 1.]
        points[0, 2] = [0., 0., 1.]
        points[0, 3] = [0., 0., -1.]
        points[0, 4:] = [0., 0., -1.]
        self.bc[0] = [0., 0., 1.]
        np.testing.assert_array_equal(self.collide(points), [True])

    def test_root_only_outward_contact_is_permitted_but_inward_is_rejected(self):
        outward = self.strand([0., 0., 0.], [0., 0., 1.])
        inward = self.strand([0., 0., 0.], [0., 0., -1.])
        np.testing.assert_array_equal(self.collide(outward), [False])
        np.testing.assert_array_equal(self.collide(inward), [True])

    def test_grazing_triangle_for_nonzero_distance_is_collision(self):
        points = np.zeros((1, 30, 3), dtype=np.float32)
        points[0, 0] = [0., 0., 1.]
        points[0, 1] = [3., 0., 1.]
        points[0, 2] = [1., 0., 0.]
        points[0, 3] = [1., 0., 1.]
        points[0, 4:] = [1., 0., 1.]
        np.testing.assert_array_equal(self.collide(points), [True])

    def test_nonfinite_points_are_rejected(self):
        for value in (np.nan, np.inf):
            points = np.full((1, 30, 3), value, dtype=np.float32)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonfinite"):
                self.collide(points)

    def test_invalid_barycentric_coordinates_are_rejected(self):
        points = self.strand([0., 0., 0.], [0., 0., 1.])
        for bc in ([0.5, 0.5, 0.5], [-0.1, 0.6, 0.5], [np.nan, 0.0, 1.0]):
            with self.subTest(bc=bc), self.assertRaisesRegex(ValueError, "barycentric"):
                strand_mesh.collision_mask(points, self.ids, np.array([bc]),
                                           self.vertices, self.faces)

    def test_invalid_face_indices_are_rejected(self):
        points = self.strand([0., 0., 0.], [0., 0., 1.])
        for bad_faces in (np.array([[0.0, 1.5, 2.0]]),
                          np.array([[0.0, np.nan, 2.0]]),
                          np.array([[0, len(self.vertices), 2]])):
            with self.subTest(faces=bad_faces), self.assertRaisesRegex(ValueError, "triangle index"):
                strand_mesh.collision_mask(points, self.ids, self.bc,
                                           self.vertices, bad_faces)

    def test_malformed_attachment_indices_are_rejected_before_integer_cast(self):
        points = self.strand([0., 0., 0.], [0., 0., 1.])
        for bad_ids in (np.array([0.5]), np.array([np.nan])):
            with self.subTest(ids=bad_ids), self.assertRaisesRegex(ValueError, "triangle index"):
                strand_mesh.collision_mask(points, bad_ids, self.bc,
                                           self.vertices, self.faces)

    def test_mixed_batch_only_blocks_returning_strands(self):
        path = self.strand([0.,0.,0.], [0.,0.,2.])
        paths = np.repeat(path, 256, axis=0)
        paths[::2, -1, 2] = -1.
        hit = strand_mesh.collision_mask(paths, self.ids.repeat(256),
            self.bc.repeat(256, axis=0), self.vertices, self.faces)
        np.testing.assert_array_equal(hit, np.arange(256) % 2 == 0)


if __name__ == "__main__":
    unittest.main()
