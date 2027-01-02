import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from keelmove import fixation, oral


class FixationTests(unittest.TestCase):
    def test_fixed_world_target_is_intersected_by_both_transformed_eye_rays(self):
        centers = np.array([[-32.2, 0.0, 0.0], [32.2, 0.0, 0.0]])
        head = Rotation.from_euler("y", 7.14, degrees=True).as_matrix()
        origin = np.array([0.0, 18.0, -40.0])
        target = np.array([70.0, 18.0, 400.0])
        eyes = fixation.eye_rotations(centers, head, target, head_origin=origin)
        for center, eye in zip(centers, eyes):
            eye_world = origin + head @ center
            ray = head @ eye @ np.array([0.0, 0.0, 1.0])
            along = np.dot(target - eye_world, ray)
            self.assertGreater(along, 0.)
            self.assertLess(np.linalg.norm(eye_world + along * ray - target), 1e-8)

    def test_texture_rotation_is_uv_local_blink_faded_and_identity_at_neutral(self):
        atlas = np.zeros((1204, 1306, 3), dtype=np.float32)
        atlas[447, 575] = [10, 20, 30]
        atlas[419, 868] = [40, 50, 60]
        atlas[447, 584] = [255, 0, 0]
        neutral = np.repeat(np.eye(3)[None], 2, axis=0)
        turned = np.repeat(Rotation.from_euler("y", 12, degrees=True).as_matrix()[None], 2, axis=0)
        out = fixation.rotate_registered_iris(atlas, neutral, neutral, np.zeros(2))
        np.testing.assert_array_equal(out, atlas)
        closed = fixation.rotate_registered_iris(atlas, neutral, turned, np.ones(2))
        np.testing.assert_array_equal(closed, atlas)
        moved = fixation.rotate_registered_iris(atlas, neutral, turned, np.zeros(2))
        self.assertGreater(np.max(np.abs(moved - atlas)), 0.)
        red_before = np.unravel_index(np.argmax(atlas[..., 0]), atlas[..., 0].shape)
        red_after = np.unravel_index(np.argmax(moved[..., 0]), moved[..., 0].shape)
        self.assertNotEqual(red_before, red_after)
        outside = np.ones(atlas.shape[:2], dtype=bool)
        yy, xx = np.ogrid[:1204, :1306]
        for center in fixation.ATLAS_CENTERS:
            outside &= (xx - center[0])**2 + (yy - center[1])**2 > (fixation.IRIS_RADIUS_MM * fixation.ATLAS_SCALE + 2)**2
        np.testing.assert_array_equal(moved[outside], atlas[outside])

    def test_real_recordings_produce_per_eye_gaze_and_blink_fades(self):
        asymmetric_blink = False
        for key, frames in (("003", (0, 14)), ("040", (29, 50, 51, 52, 113))):
            study = oral._study(key)
            neutral_centers, neutral_head, neutral_origin = fixation.native_eye_pose(
                oral, int(study["indices"][0]))
            target = neutral_origin + neutral_head @ neutral_centers.mean(axis=0) + np.array([0., 0., 1200.])
            for frame in frames:
                index = int(study["indices"][frame])
                centers, head_rotation, origin = fixation.native_eye_pose(oral, index)
                gaze = fixation.eye_rotations(centers, head_rotation, target, head_origin=origin)
                for center, eye in zip(centers, gaze):
                    ray = head_rotation @ eye @ np.array([0., 0., 1.])
                    point = origin + head_rotation @ center
                    delta = target - point
                    self.assertLess(np.linalg.norm(np.cross(ray, delta)), 1e-7 * np.linalg.norm(delta))
                blink = study["weights"][frame, [study["names"].tolist().index("eyesClosed_R"), study["names"].tolist().index("eyesClosed_L")]]
                self.assertTrue(np.all((blink >= 0.) & (blink <= 1.)))
                asymmetric_blink |= bool(blink[0] != blink[1])
        self.assertTrue(asymmetric_blink)


    def test_native_pose_uses_world_aligned_neutral_atlas_basis(self):
        study = oral._study("040")
        centers, basis, origin = fixation.native_eye_pose(oral, int(study["indices"][0]))
        np.testing.assert_allclose(basis, np.eye(3), atol=2e-5, rtol=0)
        self.assertTrue(np.isfinite(centers).all())
        self.assertEqual(origin.shape, (3,))

    def test_040_yaw_reprojects_iris_horizontally_in_atlas(self):
        study = oral._study("040")
        centers0, basis0, origin0 = fixation.native_eye_pose(oral, int(study["indices"][0]))
        centers1, basis1, origin1 = fixation.native_eye_pose(oral, int(study["indices"][29]))
        target = origin0 + basis0 @ centers0.mean(axis=0) + np.array([0., 0., 1200.])
        gaze0 = fixation.eye_rotations(centers0, basis0, target, head_origin=origin0)
        gaze1 = fixation.eye_rotations(centers1, basis1, target, head_origin=origin1)
        dot = np.zeros((1204, 1306, 3), dtype=np.float32)
        cx, cy = (575, 447)
        dot[cy, cx] = (255., 0., 0.)
        turned = fixation.rotate_registered_iris(dot, gaze0, gaze1, np.zeros(2))
        yy, xx = np.mgrid[:1204, :1306]
        red = turned[..., 0]
        selected = ((xx - cx)**2 + (yy - cy)**2 < 45**2) & (red > 1.)
        self.assertGreater(int(selected.sum()), 0)
        x_shift = float(np.average(xx[selected] - cx, weights=red[selected]))
        y_shift = float(np.average(yy[selected] - cy, weights=red[selected]))
        self.assertLess(x_shift, -5.0)
        self.assertLess(abs(y_shift), 1.5)

    def test_all_040_frames_keep_both_eye_rays_on_one_fixed_target(self):
        for key in ("003", "040"):
            study = oral._study(key)
            centers0, basis0, origin0 = fixation.native_eye_pose(oral, int(study["indices"][0]))
            target = origin0 + basis0 @ centers0.mean(axis=0) + np.array([0., 0., 1200.])
            for index in study["indices"]:
                centers, basis, origin = fixation.native_eye_pose(oral, int(index))
                eyes = fixation.eye_rotations(centers, basis, target, head_origin=origin)
                for center, eye in zip(centers, eyes):
                    ray = basis @ eye @ np.array([0., 0., 1.])
                    delta = target - (origin + basis @ center)
                    self.assertLess(np.linalg.norm(np.cross(ray, delta)), 1e-7 * np.linalg.norm(delta))


if __name__ == "__main__":
    unittest.main()
