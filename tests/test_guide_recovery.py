import unittest

import numpy as np

from human_face import strand_mesh, swept_hair


class GuideRecoveryTests(unittest.TestCase):
    @staticmethod
    def plane_paths():
        vertices = np.array([
            [-4.0, -2.0, 0.0], [4.0, -2.0, 0.0],
            [4.0, 2.0, 0.0], [-4.0, 2.0, 0.0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        points = np.zeros((4, 30, 3), dtype=np.float32)
        heights = np.linspace(0.0, 1.0, 30)
        points[:, :, 2] = heights
        # One unchanged safe path, two crossed guides, and one path whose
        # preserved pre-comb geometry and guided result are both invalid.
        guided = points.copy()
        guided[1, 8:18, 2] -= 1.5
        guided[2, 7:19, 2] -= 4.0
        points[3, 8:18, 2] -= 1.5
        guided[3, 8:18, 2] -= 1.5
        ids = np.array([0, 0, 0, 0], dtype=np.int64)
        bc = np.array([[0.5, 0.25, 0.25], [0.375, 0.25, 0.375],
                       [0.25, 0.375, 0.375], [0.375, 0.25, 0.375]])
        roots = np.einsum("ij,ijk->ik", bc, vertices[faces[ids]])
        points[:, 0] = roots
        guided[:, 0] = roots
        return vertices, faces, points, guided, ids, bc

    def test_retries_only_crossed_guides_and_rejects_invalid_original(self):
        vertices, faces, original, guided, ids, bc = self.plane_paths()
        crossed = strand_mesh.collision_mask(guided, ids, bc, vertices, faces)
        np.testing.assert_array_equal(crossed, [False, True, True, True])

        recovered, rejected = swept_hair._recover_guided_collisions(
            guided, original, ids, bc, vertices, faces
        )

        np.testing.assert_array_equal(rejected, [False, False, False, True])
        # Safe paths are byte-for-byte preserved; the failed original is not
        # silently repaired by shortening or trimming its strand.
        np.testing.assert_array_equal(recovered[0], guided[0])
        self.assertFalse(strand_mesh.collision_mask(
            recovered[:3], ids[:3], bc[:3], vertices, faces
        ).any())
        np.testing.assert_array_equal(recovered[3], guided[3])
        np.testing.assert_array_equal(recovered[:, 0], guided[:, 0])
        self.assertFalse(np.array_equal(recovered[1], guided[1]))
        self.assertFalse(np.array_equal(recovered[2], guided[2]))

    def test_recovery_is_deterministic_and_uses_complete_paths(self):
        vertices, faces, original, guided, ids, bc = self.plane_paths()
        first = swept_hair._recover_guided_collisions(
            guided, original, ids, bc, vertices, faces
        )
        second = swept_hair._recover_guided_collisions(
            guided, original, ids, bc, vertices, faces
        )
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[0].shape, guided.shape)
        np.testing.assert_array_equal(first[0][0], guided[0])

    def test_root_is_exact_barycentric_mesh_point(self):
        vertices, faces, original, guided, ids, bc = self.plane_paths()
        recovered, _ = swept_hair._recover_guided_collisions(
            guided, original, ids, bc, vertices, faces
        )
        roots = np.einsum("ij,ijk->ik", bc, vertices[faces[ids]])
        np.testing.assert_array_equal(recovered[:, 0], roots.astype(np.float32))


if __name__ == "__main__":
    unittest.main()
