import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from keelmove import oral, portrait


ROOT = Path(__file__).resolve().parent


class PortraitStudyTests(unittest.TestCase):
    def test_keyed_render_inputs_preserve_study_vertices_and_recompute_normals(self):
        for study, frame in (("003", 10), ("040", 51)):
            with np.load(ROOT / "expression-study" / "delivery" / f"{study}.npz", allow_pickle=False) as source:
                mesh = portrait.keyed_mesh(source, frame)
                np.testing.assert_array_equal(mesh.vertices, source["v"][frame])
                self.assertEqual(mesh.normals.shape, mesh.vertices.shape)
                self.assertTrue(np.isfinite(mesh.normals).all())
                np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1., atol=1e-5)

    def test_head_relative_yaw_uses_joint_delta_and_leaves_input_unchanged(self):
        vertices = np.array([[4., 5., 6.], [0., 0., 1.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2]])
        joints = np.zeros((3, 3))
        names = np.array(["c_head", "c_neck", "root"])
        joints[0] = [4., 5., 6.]
        original = vertices.copy()
        front = portrait.yaw_mesh(vertices, faces, joints, names, 0.)
        quarter = portrait.yaw_mesh(vertices, faces, joints, names, 35.)
        np.testing.assert_array_equal(front.vertices, vertices)
        np.testing.assert_array_equal(vertices, original)
        self.assertFalse(np.allclose(quarter.vertices, vertices))
        np.testing.assert_allclose(quarter.vertices[0], [4., 5., 6.], atol=1e-6)

    def test_oral_geometry_is_the_pose_source_and_keeps_component_materials(self):
        mesh = oral.geometry("040", 29)
        source = oral._study("040")
        np.testing.assert_allclose(mesh["v"][:len(source["v"][29])],
                                   oral.corrected_body("040", 29), atol=5e-5, rtol=0)
        uv, _ = portrait.s.still.face_map()
        exterior = ((uv[:, 0] < 610) | (uv[:, 0] > 935) |
                    (uv[:, 1] < 655) | (uv[:, 1] > 865))
        np.testing.assert_array_equal(mesh["v"][:len(source["v"][29])][exterior],
                                      source["v"][29][exterior])
        self.assertEqual(mesh["part"].shape, (len(mesh["f"]),))
        self.assertEqual(mesh["rgb"].shape, (len(mesh["f"]), 3))
        self.assertTrue(set(np.unique(mesh["part"])) >= {0, 1, 2, 3, 4, 5, 6, 7})

    def test_scene_binds_oral_contact_coordinates_in_head_local_space(self):
        vertices, _, _, _, attrs, oral_face_count = portrait._scene("040", 3)
        study_index = int(oral._study("040")["indices"][3])
        absolute, _, origin = oral.head_transform(study_index)
        body_count = len(oral._body()["v"])
        oral_vertices = vertices[body_count:len(oral.geometry("040", 3)["v"])]
        expected = absolute.inv().apply(oral_vertices - origin)
        np.testing.assert_allclose(attrs[body_count:body_count + len(oral_vertices), 9:12], expected, atol=4e-4)
        self.assertGreater(oral_face_count, 0)

    def test_body_studio_shading_uses_legacy_offset_but_daylight_keeps_port_coordinates(self):
        values = np.zeros((1, 12), dtype=np.float32)
        values[0, 6:9] = [23., 45., 67.]
        values[0, 11] = .4
        shade_result = np.array([[100., 110., 120.]], dtype=np.float32)
        with (
            patch.object(portrait.s.still, "shade", return_value=shade_result) as shade,
            patch.object(portrait.s.daylight, "apply", side_effect=lambda points, *args: shade_result) as daylight,
        ):
            result = portrait._shade_pixels(values, np.array([0]), np.zeros((1, 3)),
                                            np.array([0]), np.array([0., 0., 1.]), 1, 0.)
        self.assertEqual(shade.call_args.args[0][0, 6], 1000.)
        self.assertEqual(values[0, 6], 23.)
        np.testing.assert_array_equal(daylight.call_args.args[0], [[23., 45., 67.]])
        np.testing.assert_array_equal(result, shade_result)

    def test_dental_contact_shadow_inverts_the_registered_rigid_transform(self):
        from scipy.spatial.transform import Rotation

        registration, translation = oral.dental_registration(0.0)
        bind = oral._body()['studio_rest_head_state']
        expected = np.array([[-18., -8., -13.], [0., 0., 0.], [21., 7., 12.]])
        registered = registration.apply(expected) + translation
        values = np.zeros((len(expected), 12), dtype=np.float32)
        values[:, :3] = [0., 0., 1.]
        values[:, 9:12] = Rotation.from_quat(bind[3:7]).inv().apply(registered - bind[:3] * 10.)
        observed = []

        def capture(points, gap):
            observed.append(points.copy())
            return np.ones(len(points), dtype=np.float32)

        with patch.object(portrait, "contact_occlusion", side_effect=capture):
            portrait._shade_pixels(values, np.full(len(values), 2), np.zeros((len(values), 3)),
                                   np.arange(len(values)), np.array([0., 0., 1.]),
                                   len(values), 0., gap=1.)
        self.assertEqual(len(observed), 1)
        np.testing.assert_allclose(observed[0], expected, atol=3e-5, rtol=0)

    def test_dental_contact_shadow_uses_registered_arch_for_turned_heads(self):
        from scipy.spatial.transform import Rotation

        bind = oral._body()['studio_rest_head_state']
        for key, frame in (("003", 14), ("040", 3)):
            with self.subTest(key=key, frame=frame):
                mesh = oral.geometry(key, frame)
                dental_faces = np.flatnonzero(np.isin(mesh["part"], (2, 3, 4, 5, 6, 7)))
                vertex_ids = np.unique(mesh["f"][dental_faces].ravel())
                study_index = int(oral._study(key)["indices"][frame])
                absolute, _, origin = oral.head_transform(study_index)
                local = absolute.inv().apply(mesh["v"][vertex_ids] - origin)
                registered = Rotation.from_quat(bind[3:7]).apply(local) + bind[:3] * 10.
                registration, translation = oral.dental_registration(0.0)
                expected = registration.inv().apply(registered - translation)
                values = np.zeros((len(vertex_ids), 12), dtype=np.float32)
                values[:, :3] = [0., 0., 1.]
                values[:, 9:12] = local
                observed = []

                def capture(points, gap):
                    observed.append(points.copy())
                    return np.ones(len(points), dtype=np.float32)

                with patch.object(portrait, "contact_occlusion", side_effect=capture):
                    portrait._shade_pixels(values, np.full(len(values), 2),
                                           np.zeros((len(values), 3)), np.arange(len(values)),
                                           np.array([0., 0., 1.]), len(values), 0., gap=1.)
                self.assertEqual(len(observed), 1)
                np.testing.assert_allclose(observed[0], expected, atol=5e-4, rtol=0)
                legacy = Rotation.from_euler("z", -2.2, degrees=True).apply(
                    registered - [3., 1552.8, 131.])
                self.assertGreater(float(np.max(np.linalg.norm(legacy - expected, axis=1))), 1.)

    def test_oral_material_shading_keeps_ivory_teeth_and_soft_local_contact(self):
        values = np.zeros((4, 12), dtype=np.float32)
        values[:, :3] = [0., 0., 1.]
        values[:, 9:12] = [[3., 1540., 131.], [3., 1553., 131.], [3., 1552., 131.], [3., 1547., 130.]]
        from scipy.spatial.transform import Rotation
        bind = oral._body()['studio_rest_head_state']
        values[:, 9:12] = Rotation.from_quat(bind[3:7]).inv().apply(values[:, 9:12] - bind[:3]*10.)
        labels = np.array([1, 1, 3, 5])
        rgb = np.zeros((4, 3), dtype=np.uint8)
        rgb[2] = [226, 211, 177]
        rgb[3] = [219, 201, 166]
        with patch("opal.ensemble.view.fabric") as fabric:
            colors = portrait._shade_pixels(values, labels, rgb, np.arange(4),
                                            np.array([0., 0., 1.]), 4, 0., gap=7.)
        self.assertFalse(fabric.called)
        self.assertGreater(colors[2].mean(), 100.)
        self.assertGreater(colors[3].mean(), 100.)
        self.assertGreater(colors[2, 0], colors[2, 1])
        self.assertFalse(np.array_equal(colors[0], colors[1]))

    def test_contact_occlusion_is_graded_by_real_gap_and_side_distance(self):
        points = np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.],
                           [10., 0., 5.], [10., 0., 10.]])
        closed = portrait.contact_occlusion(points, gap=1.)
        open_pose = portrait.contact_occlusion(points, gap=18.)
        self.assertTrue(np.all((closed >= 0.) & (closed <= 1.)))
        self.assertTrue(np.all(np.diff(closed[:3]) > 0.))
        self.assertLess(closed[1], closed[3])
        self.assertLess(closed[3], closed[4])
        self.assertTrue(np.all(open_pose < closed))
        self.assertGreater(closed[0] - open_pose[0], .1)

    def test_open_atlas_blend_preserves_closed_edit_only_when_opening(self):
        source = np.full((1204, 1306, 4), .8, dtype=np.float32)
        source[..., 3] = 1.
        closed = oral.texture(source)
        partial = oral.opening_texture(closed, 2.)
        opened = oral.opening_texture(closed, 7.)
        np.testing.assert_array_equal(oral.opening_texture(closed, 0.), closed)
        np.testing.assert_array_equal(opened[..., 3], closed[..., 3])
        np.testing.assert_array_equal(opened[:680], closed[:680])
        self.assertLess(closed[751,773,0], partial[751,773,0])
        self.assertLess(partial[751,773,0], opened[751,773,0])
        # A black dental-free texture must never recover painted enamel.
        np.testing.assert_array_equal(oral.opening_texture(np.zeros_like(closed), 7.), 0.)

    def test_registered_renderer_returns_requested_rgb_frames(self):
        for wide, shape in ((False, (1200, 1200, 3)), (True, (856, 1944, 3))):
            image = portrait.render("040", 29, yaw=0., wide=wide)
            self.assertEqual(image.shape, shape)
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue(np.isfinite(image).all())
            self.assertGreater(np.ptp(image), 10)


if __name__ == "__main__":
    unittest.main()
