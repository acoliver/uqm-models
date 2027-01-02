"""Integration checks for the fitted portrait garment and inset controls."""
import unittest

import numpy as np

import gauge_ids as measure
from keelmove import oral, portrait
from keelmove.inset import fitted

TOP = -170.75


def _covered(points, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    result = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 256):
        p = points[start:start + 256, None, :]
        cross = np.stack(((b[:, 0]-a[:, 0])*(p[..., 1]-a[:, 1]) -
                          (b[:, 1]-a[:, 1])*(p[..., 0]-a[:, 0]),
                          (c[:, 0]-b[:, 0])*(p[..., 1]-b[:, 1]) -
                          (c[:, 1]-b[:, 1])*(p[..., 0]-b[:, 0]),
                          (a[:, 0]-c[:, 0])*(p[..., 1]-c[:, 1]) -
                          (a[:, 1]-c[:, 1])*(p[..., 0]-c[:, 0])), axis=-1)
        result[start:start + len(p)] = (np.all(cross >= -1e-3, axis=-1) |
                                         np.all(cross <= 1e-3, axis=-1)).any(axis=1)
    return result


class EnsembleIntegrationTests(unittest.TestCase):
    def test_renderer_uses_fitted_regalia_and_inset_panel(self):
        renderer = portrait._renderer()
        source = np.load(portrait.ROOT / "keelmove/regalia/fitted.npz", allow_pickle=False)
        try:
            self.assertEqual(len(renderer["garment_v"]), len(source["v"]))
            np.testing.assert_array_equal(renderer["garment_v"], source["v"])
            np.testing.assert_array_equal(renderer["garment_f"], source["f"])
        finally:
            source.close()
        panel = fitted.build()
        self.assertEqual(set(panel), {"v", "f", "rgb", "metal"})
        self.assertIn("panel", portrait._draw_panel.__code__.co_varnames)

    def test_both_studies_have_separate_control_contact_and_complete_support(self):
        mesh = fitted.build()
        vertices, faces = mesh["v"], mesh["f"]
        top_triangles = vertices[faces]
        top_triangles = top_triangles[np.all(np.isclose(top_triangles[:, :, 1], TOP, atol=1e-5), axis=1)][:, :, [0, 2]]
        studies = [oral._study(key) for key in ("003", "040")]
        contacts = {}
        for side in ("l", "r"):
            ids = measure.IDS[f"{side}_hand"]
            gathered = []
            for study in studies:
                posed = study["v"][:, ids]
                exact = np.isclose(posed[:, :, 1], TOP, atol=1e-5)
                gathered.append(posed[:, :, [0, 2]][exact])
            contacts[side] = np.unique(np.concatenate(gathered), axis=0)
            self.assertTrue(_covered(contacts[side], top_triangles).all(), side)
        elbow = []
        for study in studies:
            posed = study["v"][:, measure.IDS["l_elbow"]]
            exact = np.isclose(posed[:, :, 1], TOP, atol=1e-5)
            elbow.append(posed[:, :, [0, 2]][exact])
        elbow = np.unique(np.concatenate(elbow), axis=0)
        self.assertGreater(len(elbow), 0)
        self.assertTrue(_covered(elbow, top_triangles).all(), "left elbow support")
        # The right palm owns the red control; the left palm owns the gold control.
        for side, center, palette in (("r", (315., 566.), ((100, 20, 31), (173, 49, 53), (222, 94, 80))),
                                      ("l", (435., 449.), ((116, 79, 39), (151, 190, 188), (233, 219, 188)))):
            target = np.asarray(center)
            near = contacts[side][np.linalg.norm(contacts[side] - target, axis=1) < 32.]
            self.assertGreater(len(near), 0, f"{side} has no assigned control contact")
            color_vertices = np.any(np.all(mesh["rgb"][:, None, :] == np.asarray(palette)[None, :, :], axis=2), axis=1)
            tile_faces = np.all(color_vertices[faces], axis=1)
            tile = vertices[faces[tile_faces]][:, :, [0, 2]]
            self.assertTrue(_covered(near, tile).all(), f"{side} control contact misses its colored key")
        self.assertLessEqual(float(vertices[:, 1].max()), TOP + 1e-5)


if __name__ == "__main__":
    unittest.main()
