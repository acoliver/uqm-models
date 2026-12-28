"""Behavioral tests for body-independent humanoid self-contact."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

if importlib.util.find_spec("ipctk") is None:
    sys.path.insert(0, "tmp/crease/site")

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from tools.humanoid import contact as contact_layer
from tools.humanoid.contact import crossing_pairs, penetration, regions, resolve, resolve_bend


def capsule(center=(0.0, 0.0, 0.0), radius=0.5, height=2.0, sections=12):
    mesh = trimesh.creation.capsule(height=height, radius=radius, count=[sections, sections])
    mesh.apply_translation(center)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)


def pair_body(gap=0.82, radius=0.5):
    a, fa = capsule((-gap / 2, 0, 0), radius)
    b, fb = capsule((gap / 2, 0, 0), radius)
    return np.vstack([a, b]), np.vstack([fa, fb + len(a)]), np.r_[np.zeros(len(a), int), np.ones(len(b), int)]


def hinged_tube():
    rings, sides = 17, 12
    stations = np.linspace(-1.0, 1.0, rings)
    vertices = np.asarray([[0.22 * np.cos(q), 0.22 * np.sin(q), z]
                           for z in stations for q in np.arange(sides) * 2 * np.pi / sides])
    faces = []
    for r in range(rings - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
    faces.extend((0, k + 1, k) for k in range(1, sides - 1))
    end = (rings - 1) * sides
    faces.extend((end, end + k, end + k + 1) for k in range(1, sides - 1))
    return vertices, np.asarray(faces, dtype=np.int64)


def hinged_skin(rest, angle):
    target = rest.copy()
    moving = rest[:, 2] > 0
    rotation = Rotation.from_euler("y", angle).as_matrix()
    target[moving] = rest[moving] @ rotation.T
    return target


def signed_volume(vertices, faces):
    triangles = vertices[faces]
    return np.einsum("ij,ij->i", triangles[:, 0],
                      np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6


def face_normals(vertices, faces):
    normal = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)


def folded_faces(rest, out, faces):
    """Faces turned more than a right angle against a neighbour they were not turned against at rest."""
    beside = {}
    for index, face in enumerate(faces.tolist()):
        for k in range(3):
            beside.setdefault(frozenset((face[k], face[(k + 1) % 3])), []).append(index)
    before, after = face_normals(rest, faces), face_normals(out, faces)
    return {face for pair in beside.values() if len(pair) == 2 for face in pair
            if after[pair[0]] @ after[pair[1]] < -1e-6 <= before[pair[0]] @ before[pair[1]]}


def creased_sheet(columns=9, rows=5, spacing=0.12):
    """A flat strip of skin creased along its middle column; the two sides never touch."""
    rest = np.asarray([[spacing * (c - columns // 2), spacing * r, 0.0]
                       for c in range(columns) for r in range(rows)])
    faces = []
    for c in range(columns - 1):
        for r in range(rows - 1):
            a, b = c * rows + r, (c + 1) * rows + r
            faces.extend(((a, b, a + 1), (b, b + 1, a + 1)))

    def skin(fraction):
        turned = rest @ Rotation.from_euler("y", fraction * np.radians(120)).as_matrix().T
        return np.where((rest[:, 0] > 0)[:, None], turned, rest)

    return rest, np.asarray(faces, dtype=np.int64), skin


def folded_pair(degrees):
    """Two faces sharing an edge, one swung ``degrees`` about it; they cross nothing."""
    rest = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0.0]])

    def skin(fraction):
        posed = rest.copy()
        posed[3] = Rotation.from_euler("x", -fraction * np.radians(degrees)).apply(rest[3])
        return posed

    return rest, np.array([[0, 1, 2], [1, 0, 3]]), skin


def turned_from_carried(rest, posed, faces, share, degrees):
    """Faces facing against their rest normal once it is carried by the hinge's own turn.

    ``share`` says how far each vertex follows the hinge, so this reference never comes from a skinned mesh.
    """
    turns = Rotation.from_euler("y", (share[faces].mean(axis=1) * np.radians(degrees))[:, None]).as_matrix()
    carried = np.einsum("fij,fj->fi", turns, face_normals(rest, faces))
    return set(np.flatnonzero(np.einsum("ij,ij->i", carried, face_normals(posed, faces)) <= 0).tolist())


def rigid_share(rest):
    return (rest[:, 2] > 0).astype(float)


def smooth_share(rest):
    return np.clip(rest[:, 2] / 0.3 + 0.5, 0, 1)


def smooth_hinge(degrees, rings=41, sides=24):
    """A capped tube whose bend is spread over a short length, as skin weights spread a joint."""
    rest = np.asarray([[0.22 * np.cos(q), 0.22 * np.sin(q), z]
                       for z in np.linspace(-1, 1, rings) for q in np.arange(sides) * 2 * np.pi / sides])
    faces = []
    for r in range(rings - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
    faces.extend((0, k + 1, k) for k in range(1, sides - 1))
    end = (rings - 1) * sides
    faces.extend((end, end + k, end + k + 1) for k in range(1, sides - 1))
    share = np.clip(rest[:, 2] / 0.3 + 0.5, 0, 1)[:, None]

    def skin(fraction):
        turned = rest @ Rotation.from_euler("y", fraction * np.radians(degrees)).as_matrix().T
        return rest + share * (turned - rest)

    return rest, np.asarray(faces, dtype=np.int64), skin


class TestHumanoidContact(unittest.TestCase):
    def assert_no_turned_faces(self, rest, faces, target, out, share, degrees, report):
        """A solver fault was upright in the skinned target and is turned afterwards; the rest must be unfolded."""
        before = turned_from_carried(rest, target, faces, share, degrees)
        after = turned_from_carried(rest, out, faces, share, degrees)
        self.assertEqual(after - before, set(), ("solver faults", report))
        self.assertEqual(after & before, set(), ("left turned from the skinned target", report))
        self.assertEqual(report["solver_fault_faces"], 0, report)
        self.assertEqual(report["skinned_turned_faces_left"], 0, report)

    def assert_bend_without_folds(self, rest, faces, skin, volume_limit, far_from, share, degrees, filled=None):
        target = skin(1.0)
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assert_no_turned_faces(rest, faces, target, out, share, degrees, report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)
        self.assertEqual(len(folded_faces(rest, out, faces)), 0, report)
        self.assertEqual(report["folded_faces"], 0)
        far = np.abs(rest[:, 2]) > far_from
        self.assertTrue(far.any())
        np.testing.assert_array_equal(out[far], target[far])
        self.assertLess(abs(signed_volume(out, faces) / (filled or signed_volume(target, faces)) - 1), volume_limit)

    def test_bend_contact_leaves_no_folded_faces_at_a_sharp_hinge(self):
        rest, faces = hinged_tube()
        self.assert_bend_without_folds(rest, faces, lambda f: hinged_skin(rest, f * np.radians(75)), 0.02, 0.75,
                                       rigid_share(rest), 75)

    def test_bend_contact_leaves_no_folded_faces_at_a_smooth_right_angle(self):
        rest, faces, skin = smooth_hinge(90)
        self.assert_bend_without_folds(rest, faces, skin, 0.02, 0.75, smooth_share(rest), 90)

    def test_bend_contact_leaves_no_folded_faces_at_a_deep_smooth_bend(self):
        rest, faces, skin = smooth_hinge(110)
        self.assert_bend_without_folds(rest, faces, skin, 0.05, 0.75, smooth_share(rest), 110)

    def test_bend_contact_leaves_no_folded_faces_on_a_coarse_deep_bend(self):
        # Faces as long as the bend is wide, as the skin of an armpit or groin is on a body mesh.
        # The target's signed volume counts the overlap twice. Sampled winding numbers put the space it really
        # fills at 0.2591 of its 0.2730.
        rest, faces, skin = smooth_hinge(130, 17, 12)
        self.assert_bend_without_folds(rest, faces, skin, 0.02, 0.75, smooth_share(rest), 130, filled=0.2591)

    def test_bend_contact_also_unfolds_a_crease_that_touches_nothing(self):
        # A knee can crease with no skin meeting there while the armpits of the same pose do collide.
        tube, tube_faces = hinged_tube()
        sheet, sheet_faces, sheet_skin = creased_sheet()
        away = np.array([10.0, 0.0, 0.0])
        rest = np.vstack([tube, sheet + away])
        faces = np.vstack([tube_faces, sheet_faces + len(tube)])
        skin = lambda fraction: np.vstack([hinged_skin(tube, fraction * np.radians(75)), sheet_skin(fraction) + away])
        self.assertEqual(len(crossing_pairs(sheet_skin(1.0), sheet_faces)), 0)
        self.assertTrue(folded_faces(sheet, sheet_skin(1.0), sheet_faces))
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(folded_faces(rest, out, faces), set(), report)
        self.assertEqual(report["folded_faces"], 0, report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)

    def test_bend_turns_no_face_over_at_a_nearly_closed_hinge(self):
        rest, faces = hinged_tube()
        skin = lambda fraction: hinged_skin(rest, fraction * np.radians(150))
        target = skin(1.0)
        self.assertTrue(turned_from_carried(rest, target, faces, rigid_share(rest), 150))
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assert_no_turned_faces(rest, faces, target, out, rigid_share(rest), 150, report)

    def test_bend_reports_skinned_turned_faces_apart_from_solver_faults(self):
        # Rigid skin cannot be unfolded: what the skinned target turned over is reported as its own.
        rest, faces = hinged_tube()
        skin = lambda fraction: hinged_skin(rest, fraction * np.radians(150))
        _, report = resolve_bend(rest, skin, faces, np.zeros(len(rest)))
        turned = turned_from_carried(rest, skin(1.0), faces, rigid_share(rest), 150)
        self.assertTrue(turned)
        self.assertEqual(report["skinned_turned_faces_left"], len(turned), report)
        self.assertEqual(report["solver_fault_faces"], 0, report)

    def test_bend_contact_opens_a_fold_that_crosses_nothing(self):
        # Two faces just past a right angle: no pair can cross, so only the fold asks for a solve.
        rest, faces, skin = folded_pair(100)
        target = skin(1.0)
        self.assertEqual(len(crossing_pairs(target, faces)), 0)
        self.assertEqual(len(folded_faces(rest, target, faces)), 2)
        out, report = resolve_bend(rest, skin, faces, np.ones(4), substeps=4)
        self.assertTrue(report["settled"], report)
        self.assertEqual(folded_faces(rest, out, faces), set(), report)
        self.assertEqual(report["folded_faces"], 0, report)
        # Edges stop resisting at 60 degrees, so nothing needs to move further than a corner one unit
        # from the edge does in swinging the remaining 40.
        self.assertLess(np.linalg.norm(out - target, axis=1).max(), 2 * np.sin(np.radians(20)), report)
        _, report = resolve_bend(target, lambda f: target.copy(), faces, np.ones(4), substeps=4)
        self.assertEqual(report["folded_faces"], 0)

    def test_bend_reports_a_fold_it_cannot_open(self):
        # A fold is not a crossing, so rigid skin that folds has to be counted separately.
        rest, faces, skin = folded_pair(100)
        out, report = resolve_bend(rest, skin, faces, np.zeros(4), substeps=4)
        np.testing.assert_array_equal(out, skin(1.0))
        self.assertEqual(report["new_crossing_pairs"], 0)
        self.assertEqual(report["folded_faces"], 2)
        self.assertFalse(report["settled"], report)

    def test_bend_contact_unfolds_a_lone_crease_that_touches_nothing(self):
        rest, faces, skin = creased_sheet()
        target = skin(1.0)
        self.assertEqual(len(crossing_pairs(target, faces)), 0)
        self.assertTrue(folded_faces(rest, target, faces))
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(folded_faces(rest, out, faces), set(), report)
        self.assertEqual(report["folded_faces"], 0, report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)
        # The strip's ends are far enough from the crease to stay exactly where the skin put them.
        far = np.abs(rest[:, 0]) > 0.4
        self.assertTrue(far.any())
        np.testing.assert_array_equal(out[far], target[far])

    def test_bend_contact_opens_a_crease_folded_before_anything_crosses(self):
        # The crossing decides where the solve starts, so it can start with another crease already folded.
        tube, tube_faces = hinged_tube()
        sheet, sheet_faces, sheet_skin = creased_sheet()
        away = np.array([10.0, 0.0, 0.0])
        rest = np.vstack([tube, sheet + away])
        faces = np.vstack([tube_faces, sheet_faces + len(tube)])
        skin = lambda fraction: np.vstack([hinged_skin(tube, fraction * np.radians(75)),
                                           sheet_skin(min(2 * fraction, 1.0)) + away])
        self.assertEqual(len(crossing_pairs(skin(0.5), faces)), 0)
        self.assertTrue(folded_faces(rest, skin(0.5), faces))
        self.assertGreater(len(crossing_pairs(skin(1.0), faces)), 0)
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(folded_faces(rest, out, faces), set(), report)
        self.assertEqual(report["folded_faces"], 0, report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)

    def test_bend_counts_folded_faces_of_an_unsolvable_bend(self):
        rest, faces = hinged_tube()
        out, report = resolve_bend(rest, lambda f: hinged_skin(rest, f * np.radians(150)), faces, np.zeros(len(rest)))
        self.assertFalse(report["settled"])
        self.assertGreater(report["folded_faces"], 0)
        self.assertEqual(report["folded_faces"], len(folded_faces(rest, out, faces)))

    def test_bend_contact_separates_self_crossing_hinge_and_preserves_far_skin(self):
        rest, faces = hinged_tube()
        skin = lambda fraction: hinged_skin(rest, fraction * np.radians(75))
        target = skin(1.0)
        self.assertGreater(len(crossing_pairs(target, faces)), 0)
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)
        self.assertEqual(report["new_crossing_pairs"], 0)
        far = np.abs(rest[:, 2]) > 0.75
        np.testing.assert_array_equal(out[far], target[far])
        self.assertEqual(report["inverted_faces_away_from_crease"], 0)
        self.assert_no_turned_faces(rest, faces, target, out, rigid_share(rest), 75, report)
        self.assertLess(abs(signed_volume(out, faces) / signed_volume(target, faces) - 1), 0.02)

    def test_bend_contact_separates_a_nearly_closed_hinge(self):
        # At 150 degrees the overlap reaches the rings at 0.875, so no far skin can stay put, and the
        # target's signed volume counts the overlap twice. Sampled winding numbers put the space it
        # really fills at 0.2357 of its 0.2735.
        rest, faces = hinged_tube()
        out, report = resolve_bend(rest, lambda fraction: hinged_skin(rest, fraction * np.radians(150)), faces,
                                   np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)
        self.assertEqual(report["inverted_faces_away_from_crease"], 0)
        self.assertLess(abs(signed_volume(out, faces) / 0.2357 - 1), 0.05)

    def test_bend_leaves_skin_that_already_crosses_at_rest_alone(self):
        # Two overlapping tetrahedra far from the hinge slide apart and back, so new pairs of
        # already crossing faces appear on the way. The barrier cannot act on them, and solving
        # there only pushes apart close neighbours, here two small tetrahedra 2 mm from each other.
        tube, tube_faces = hinged_tube()
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        sides = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        first = corners + [8, 0, 0]
        second = corners + [8.2, 0.15, 0.1]
        close = np.vstack((0.1 * corners + [8, 0, -0.15], 0.1 * corners * [-1, 1, 1] + [7.998, 0, -0.15]))
        faces = np.vstack((tube_faces, sides + len(tube), sides + len(tube) + 4,
                           sides + len(tube) + 8, sides[:, ::-1] + len(tube) + 12))

        def skin(fraction):
            slide = np.sin(np.pi * fraction) * np.array([0.35, -0.3, 0.25]) if 0 < fraction < 1 else 0
            return np.vstack((hinged_skin(tube, fraction * np.radians(75)), first, second + slide, close))

        rest = skin(0.0)
        known = {tuple(pair) for pair in crossing_pairs(rest, faces).tolist()}
        self.assertTrue(known)
        midway = {tuple(pair) for pair in crossing_pairs(skin(0.5), faces).tolist()} - known
        self.assertTrue(any(min(pair) >= len(tube_faces) for pair in midway))
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertGreater(report["crossings_before"], 0)
        self.assertEqual(report["new_crossing_pairs"], 0)
        np.testing.assert_array_equal(out[len(tube):], skin(1.0)[len(tube):])

    def test_bend_ignores_a_grazing_pair_carried_rigidly(self):
        # Skin that almost touches at rest flips between touching and crossing from rounding alone
        # when it is carried rigidly, as MHR's lips are. A push of a tenth of a millimetre is real.
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        sides = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        faces = np.vstack((sides, sides + 4))
        rest = np.vstack((corners, corners + [0.2, 0.2, -1 - 1e-8]))
        self.assertEqual(len(crossing_pairs(rest, faces)), 0)

        def skin(push):
            def at(fraction):
                angle = 0.4 * fraction
                turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
                moved = rest.copy()
                moved[4:, 2] += push * fraction
                return moved @ turn.T
            return at

        self.assertGreater(len(crossing_pairs(skin(1e-7)(1.0), faces)), 0)
        out, report = resolve_bend(rest, skin(1e-7), faces, np.ones(8), substeps=4)
        self.assertEqual(report["new_crossing_pairs"], 0, report)
        self.assertTrue(report["settled"], report)
        np.testing.assert_array_equal(out, skin(1e-7)(1.0))
        _, pushed = resolve_bend(rest, skin(1e-4), faces, np.ones(8), substeps=4)
        self.assertGreater(pushed["crossings_before"], 0)

    def test_new_crossing_pairs_skip_rest_pairs_and_rigid_rounding(self):
        # Callers that accept or reject a pose must count crossings the way the bend solve does.
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        sides = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        faces = np.vstack((sides, sides + 4))
        turn = Rotation.from_euler("x", 0.4).as_matrix().T
        grazing = np.vstack((corners, corners + [0.2, 0.2, -1 - 1e-8]))
        carried = grazing + np.repeat([[0, 0, 0], [0, 0, 1e-7]], 4, axis=0)
        self.assertGreater(len(crossing_pairs(carried @ turn, faces)), 0)
        self.assertEqual(contact_layer.new_crossing_pairs(grazing, carried @ turn, faces)[0], [])
        self.assertGreater(contact_layer.new_crossing_pairs(grazing, carried @ turn, faces)[1], 0)
        pushed = grazing + np.repeat([[0, 0, 0], [0, 0, 1e-4]], 4, axis=0)
        self.assertGreater(len(contact_layer.new_crossing_pairs(grazing, pushed @ turn, faces)[0]), 0)
        overlapping = np.vstack((corners, corners + [0.2, 0.15, 0.1]))
        self.assertGreater(len(crossing_pairs(overlapping, faces)), 0)
        self.assertEqual(contact_layer.new_crossing_pairs(overlapping, overlapping, faces), ([], 0))

    def test_bend_contact_settles_on_a_dense_smoothly_skinned_hinge(self):
        # Stopping a step early discards its progress: with 80 iterations per step this gave up after 643,
        # though one slow step was all it needed.
        rings, sides = 41, 24
        rest = np.asarray([[0.22 * np.cos(q), 0.22 * np.sin(q), z]
                           for z in np.linspace(-1, 1, rings) for q in np.arange(sides) * 2 * np.pi / sides])
        faces = []
        for r in range(rings - 1):
            for k in range(sides):
                a, b = r * sides + k, r * sides + (k + 1) % sides
                faces.extend(((a, b, a + sides), (b, b + sides, a + sides)))
        faces.extend((0, k + 1, k) for k in range(1, sides - 1))
        end = (rings - 1) * sides
        faces.extend((end, end + k, end + k + 1) for k in range(1, sides - 1))
        faces = np.asarray(faces, dtype=np.int64)
        share = np.clip(rest[:, 2] / 0.3 + 0.5, 0, 1)[:, None]

        def skin(fraction):
            turned = rest @ Rotation.from_euler("y", fraction * np.radians(110)).as_matrix().T
            return rest + share * (turned - rest)

        self.assertGreater(len(crossing_pairs(skin(1.0), faces)), 0)
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        self.assertTrue(report["settled"], report)
        self.assertEqual(len(crossing_pairs(out, faces)), 0, report)

    def test_bend_without_contact_is_unchanged(self):
        rest, faces = hinged_tube()
        skin = lambda fraction: hinged_skin(rest, fraction * np.radians(25))
        out, report = resolve_bend(rest, skin, faces, np.ones(len(rest)))
        np.testing.assert_array_equal(out, skin(1.0))
        self.assertEqual(report["new_crossing_pairs"], 0)
        self.assertTrue(report["settled"])

    def test_bend_requires_ipctk_when_contact_is_needed(self):
        import builtins
        from unittest import mock
        real_import = builtins.__import__
        rest, faces = hinged_tube()

        def without_ipctk(name, *args, **kwargs):
            if name == "ipctk":
                raise ModuleNotFoundError("No module named 'ipctk'")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=without_ipctk):
            with self.assertRaisesRegex(ImportError, "ipctk.*contact"):
                resolve_bend(rest, lambda f: hinged_skin(rest, f * np.radians(150)), faces,
                             np.ones(len(rest)))

    def test_bend_solver_is_mirror_symmetric(self):
        rest, faces = hinged_tube()
        softness = np.ones(len(rest))
        skin = lambda fraction: hinged_skin(rest, fraction * np.radians(150))
        left, _ = resolve_bend(rest, skin, faces, softness)
        mirror = np.diag([-1.0, 1.0, 1.0])
        mirrored_faces = faces[:, [0, 2, 1]]
        right, _ = resolve_bend(rest @ mirror, lambda fraction: skin(fraction) @ mirror,
                                mirrored_faces, softness)
        np.testing.assert_allclose(right, left @ mirror, atol=1e-7)

    def test_bend_solver_reports_unseparable_contact_as_unsettled(self):
        rest, faces = hinged_tube()
        out, report = resolve_bend(rest, lambda fraction: hinged_skin(rest, fraction * np.radians(150)), faces,
                                   np.zeros(len(rest)))
        self.assertFalse(report["settled"])
        self.assertEqual(report["new_crossing_pairs"], len(crossing_pairs(out, faces)))

    @unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "MHR runtime is not configured")
    def test_mhr_knee_and_elbow_bends_have_no_new_crossings(self):
        from tools.humanoid.character import Character
        from tools.humanoid.mhr_body import MHRBody
        from tools.humanoid.spec import load_spec

        body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        spec, _ = load_spec("recipes/people/commander-humanoid.json")
        table = json.loads(Path("recipes/people/muscles-humanoid.json").read_text())
        controls = Character(body, spec, table).controls
        rest = np.asarray(body.pose({}, controls).vertices, dtype=float)
        faces = np.asarray(body.faces, dtype=np.int64)
        cases = (("knee-100", {"l_knee_bend": np.radians(100)}),
                 ("knee-120", {"l_knee_bend": np.radians(120)}),
                 ("elbow-76", {"l_elbow_bend": np.radians(76)}))
        baseline = {tuple(pair) for pair in crossing_pairs(rest, faces).tolist()}
        for name, pose in cases:
            out, report = resolve_bend(
                rest, lambda fraction: body.pose({joint: fraction * angle for joint, angle in pose.items()}, controls).vertices,
                faces, np.ones(len(rest)), substeps=8, max_iterations=20)
            pairs = {tuple(pair) for pair in crossing_pairs(out, faces).tolist()} - baseline
            self.assertEqual(len(pairs), 0, (name, report))
            self.assertEqual(report["new_crossing_pairs"], len(pairs))

    def test_regions_follow_dominant_joint_and_label_faces(self):
        weights = np.array([[0.8, 0.2], [0.1, 0.9], [0.6, 0.4], [0.2, 0.8]])
        labels, face_labels = regions(weights, ["l_shoulder", "l_elbow"], {
            "l_shoulder": "upper arm", "l_elbow": "forearm"}, np.array([[0, 1, 2], [1, 2, 3]]))
        np.testing.assert_array_equal(labels, ["upper arm", "forearm", "upper arm", "forearm"])
        np.testing.assert_array_equal(face_labels, ["upper arm", "forearm"])

    def test_crossing_pairs_matches_brute_force_and_ignores_adjacent_faces(self):
        rng = np.random.default_rng(37)
        vertices = rng.normal(size=(18, 3))
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])
        actual = crossing_pairs(vertices, faces)
        brute = crossing_pairs(vertices, faces, method="brute")
        self.assertEqual(set(map(tuple, actual)), set(map(tuple, brute)))
        self.assertNotIn((0, 1), set(map(tuple, actual)))

    def test_penetration_matches_trimesh_signed_distance(self):
        v, f = capsule(radius=1.0, height=2.0, sections=16)
        points = np.array([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.0, 0.0, 1.8]])
        vertices = np.vstack([v, points])
        vl = np.r_[np.full(len(v), "target"), np.full(len(points), "probe")]
        d, _, n, excluded = penetration(vertices, f, vl, np.full(len(f), "target"), "probe", "target")
        mesh = trimesh.Trimesh(v, f, process=False)
        _, distance, _ = trimesh.proximity.closest_point_naive(mesh, points)
        np.testing.assert_allclose(np.abs(d), distance, atol=2e-3)
        self.assertLess(d[0], 0.0)
        self.assertGreater(d[1], 0.0)
        self.assertFalse(excluded.any())
        self.assertEqual(n.shape, (3, 3))

    def solve(self, vertices, faces, labels, softness=None, fixed=None, cap=0.2, pairs=((0, 1),)):
        return resolve(vertices, faces, labels, pairs,
                       np.ones(len(vertices)) if softness is None else softness,
                       np.zeros(len(vertices), bool) if fixed is None else fixed,
                       max_depth_m=cap)

    def test_local_capsule_contact_resolves_and_preserves_far_side_and_volume(self):
        v, f, labels = pair_body()
        out, r = self.solve(v, f, labels, cap=0.15)
        self.assertIn("final_residual_m", r)
        self.assertTrue(r["settled"], r)
        self.assertLess(r["final_residual_m"], 1e-6)
        self.assertTrue(r["converged"], r)
        self.assertEqual(sum(r["crossings_after"].values()), 0)
        displacement = np.linalg.norm(out-v, axis=1)
        peak = displacement.max()
        for side in (0, 1):
            far = (labels == side) & ((v[:, 0] < -0.7) if side == 0 else (v[:, 0] > 0.7))
            self.assertLess(displacement[far].max(initial=0), peak * 0.05)
            self.assertLess(abs(r["volume_change"][side]), 0.01)
        self.assertLessEqual(peak, 0.15 + 1e-12)

    def test_labels_from_regions_can_be_resolved(self):
        v, f, side = pair_body()
        labels = regions(np.eye(2)[side], ["a", "b"], {"a": "arm", "b": "torso"})
        out, report = self.solve(v, f, labels, cap=0.15, pairs=(("arm", "torso"),))
        self.assertTrue(report["converged"], report)
        self.assertEqual(set(report["volume_change"]), {"arm", "torso"})
        np.testing.assert_array_equal(out, self.solve(v, f, side, cap=0.15)[0])

    def test_rigid_side_stays_and_soft_side_takes_dent(self):
        v, f, labels = pair_body()
        softness = np.where(labels == 0, 0.0, 1.0)
        out, _ = self.solve(v, f, labels, softness=softness)
        np.testing.assert_array_equal(out[labels == 0], v[labels == 0])
        self.assertGreater(np.max(np.linalg.norm(out[labels == 1]-v[labels == 1], axis=1)), 1e-5)

    def test_fixed_vertices_are_bit_identical(self):
        v, f, labels = pair_body()
        fixed = np.zeros(len(v), bool); fixed[labels == 0] = True
        fixed[np.flatnonzero(labels == 1)[::3]] = True
        out, _ = self.solve(v, f, labels, fixed=fixed)
        np.testing.assert_array_equal(out[fixed], v[fixed])

    def test_separated_bodies_return_input_exactly(self):
        v, f, labels = pair_body(gap=1.2)
        out, report = self.solve(v, f, labels)
        np.testing.assert_array_equal(out, v)
        self.assertTrue(report["converged"])

    def test_penetration_above_cap_reports_remaining_depth(self):
        v, f, labels = pair_body(gap=0.2)
        out, report = self.solve(v, f, labels, cap=0.01)
        self.assertFalse(report["converged"])
        self.assertGreater(report["deepest_remaining_penetration_m"], 0.01)
        self.assertLessEqual(np.linalg.norm(out-v, axis=1).max(), 0.01 + 1e-10)

    def test_report_distinguishes_settled_from_iteration_limit(self):
        v, f, labels = pair_body(gap=0.2)
        _, report = self.solve(v, f, labels, cap=0.01)
        self.assertIn("iterations", report)
        self.assertIn("final_change_m", report)
        self.assertIn("settled", report)
        self.assertFalse(report["settled"])
        self.assertFalse(report["converged"])
        self.assertGreater(report["final_change_m"], 0.0)

    def test_cap_limited_nonprogress_stops_early(self):
        v, f, labels = pair_body(gap=0.2)
        _, report = self.solve(v, f, labels, cap=0.01)
        self.assertTrue(report["cap_limited"])
        self.assertLess(report["iterations"], 40)
        self.assertFalse(report["converged"])

    def test_arbitrary_rotation_equivariance(self):
        v, f, labels = pair_body()
        rot = Rotation.from_rotvec([0.31, -0.47, 0.22]).as_matrix()
        out, _ = self.solve(v, f, labels)
        rotated, _ = self.solve(v @ rot.T, f, labels)
        np.testing.assert_allclose(rotated, out @ rot.T, atol=2e-6)

    def test_displacement_is_continuous_as_overlap_grows(self):
        outputs = []
        for gap in np.linspace(0.88, 0.80, 5):
            v, f, labels = pair_body(gap=float(gap))
            out, _ = self.solve(v, f, labels)
            outputs.append(np.linalg.norm(out-v, axis=1).max())
        self.assertTrue(np.all(np.diff(outputs) >= -1e-8))
        self.assertLess(np.max(np.diff(outputs)), 0.05)

    def test_bent_regions_keep_shared_seam_connected(self):
        stations = np.linspace(-1.0, 1.0, 17)
        centers = np.column_stack((0.22 * np.maximum(stations, 0.0) ** 2, np.zeros_like(stations), stations))
        angles = np.arctan(0.44 * np.maximum(stations, 0.0))
        vertices = []
        for center, angle in zip(centers, angles):
            normal = np.array([np.cos(angle), 0.0, -np.sin(angle)])
            for theta in np.linspace(0, 2*np.pi, 12, endpoint=False):
                vertices.append(center + 0.18 * (np.cos(theta)*normal + np.sin(theta)*np.array([0.0, 1.0, 0.0])))
        vertices = np.asarray(vertices)
        faces = []
        for ring in range(len(stations)-1):
            for k in range(12):
                a, b = ring*12+k, ring*12+(k+1)%12
                c, d = (ring+1)*12+k, (ring+1)*12+(k+1)%12
                faces.extend(([a, b, c], [b, d, c]))
        faces.extend(([0, k+1, k] for k in range(1, 11)))
        end = (len(stations)-1)*12
        faces.extend(([end, end+k, end+k+1] for k in range(1, 11)))
        faces = np.asarray(faces, dtype=np.int64)
        labels = np.repeat((np.arange(len(stations)) >= 8).astype(int), 12)
        seam = np.arange(7*12, 8*12)
        out, report = self.solve(vertices, faces, labels, cap=0.1, pairs=((0, 1),))
        seam_motion = np.linalg.norm(out[seam]-vertices[seam], axis=1)
        self.assertLess(seam_motion.max(initial=0), 0.01)
        lengths = np.linalg.norm(out[faces[:, 0]]-out[faces[:, 1]], axis=1)
        original_lengths = np.linalg.norm(vertices[faces[:, 0]]-vertices[faces[:, 1]], axis=1)
        seam_faces = np.any(np.isin(faces, seam), axis=1)
        ratios = lengths[seam_faces]/original_lengths[seam_faces]
        self.assertLess(np.max(np.abs(ratios-1)), 0.05)
        self.assertIn("edge_stretch_range", report)

    def test_sharp_bend_settles_and_reports_crossings_beside_the_seam(self):
        rings, sides, blend = 25, 12, 0.1
        s = np.linspace(-1, 1, rings)
        turn = np.radians(140) * np.clip((s + blend) / (2 * blend), 0, 1)
        step, mid = np.diff(s), (turn[1:] + turn[:-1]) / 2
        centers = np.vstack([np.zeros(3), np.cumsum(np.c_[np.sin(mid) * step, 0 * step, np.cos(mid) * step], axis=0)])
        q = np.arange(sides) * 2 * np.pi / sides
        vertices = np.vstack([c + 0.18 * (np.cos(q)[:, None] * [np.cos(t), 0, -np.sin(t)] + np.sin(q)[:, None] * [0, 1.0, 0])
                              for c, t in zip(centers, turn)])
        faces = []
        for r in range(rings - 1):
            for k in range(sides):
                a, b = r * sides + k, r * sides + (k + 1) % sides
                faces += [[a, b, a + sides], [b, b + sides, a + sides]]
        last = (rings - 1) * sides
        faces += [[0, k + 1, k] for k in range(1, sides - 1)] + [[last, last + k, last + k + 1] for k in range(1, sides - 1)]
        labels = np.repeat((np.arange(rings) >= rings // 2).astype(int), sides)
        _, report = self.solve(vertices, np.array(faces), labels, cap=0.1)
        self.assertTrue(report["settled"], report)
        self.assertLess(sum(report["crossings_after"].values()), sum(report["crossings_before"].values()))
        # What is left sits in the crease itself, and is reported there instead of being hidden.
        self.assertGreater(sum(report["crossings_after"].values()), 0)
        self.assertEqual(report["crossings_beside_seam_after"], report["crossings_after"])
        self.assertFalse(report["converged"])

    def test_crossing_depth_is_the_smaller_overhang(self):
        import importlib
        contact = importlib.import_module("tools.humanoid.contact")
        flat = [[-1., -1, 0], [1, -1, 0], [0, 1, 0]]
        for low in (0.002, 0.03):
            upright = [[-.1, 0, -low], [.1, 0, -low], [0, 0, .5]]
            vertices, faces = np.array(flat + upright), np.array([[0, 1, 2], [3, 4, 5]])
            pairs = contact.crossing_pairs(vertices, faces)
            self.assertEqual(len(pairs), 1)
            np.testing.assert_allclose(contact.crossing_depths(vertices, faces, pairs), [low], atol=1e-12)
            np.testing.assert_allclose(contact.crossing_depths(vertices, faces, [(1, 0)]), [low], atol=1e-12)

    def test_crossing_depth_of_no_pairs_is_empty(self):
        import importlib
        contact = importlib.import_module("tools.humanoid.contact")
        self.assertEqual(contact.crossing_depths(np.eye(3), np.array([[0, 1, 2]]), []).shape, (0,))

    def test_crossing_edges_are_detected_without_inside_vertices(self):
        def bar(along, across, lift):
            """Square bar with a ridge up and a ridge down, and no vertex near its middle."""
            rings = [np.asarray(along) * s + 0.2 * (np.cos(q) * np.asarray(across) + np.sin(q) * np.array([0, 0, 1.0]))
                     for s in (-1.0, -0.6, -0.25, 0.25, 0.6, 1.0) for q in np.arange(4) * np.pi / 2]
            quads = [(4*r+k, 4*r+(k+1) % 4, 4*r+4+(k+1) % 4, 4*r+4+k) for r in range(5) for k in range(4)]
            f = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))] + [(0, 2, 1), (0, 3, 2), (20, 21, 22), (20, 22, 23)]
            mesh = trimesh.Trimesh(np.array(rings) + [0, 0, lift], f, process=False)
            mesh.fix_normals()
            self.assertGreater(mesh.volume, 0.1)
            return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)

        a, fa = bar((1.0, 0, 0), (0, 1.0, 0), 0.0)
        b, fb = bar((0, 1.0, 0), (1.0, 0, 0), 0.36)
        vertices = np.vstack((a, b))
        faces = np.vstack((fa, fb+len(a)))
        labels = np.r_[np.zeros(len(a), int), np.ones(len(b), int)]
        face_labels = np.r_[np.zeros(len(fa), int), np.ones(len(fb), int)]
        for side, other in ((0, 1), (1, 0)):
            self.assertGreater(penetration(vertices, faces, labels, face_labels, side, other)[0].min(), 0.0)
        crossings = crossing_pairs(vertices, faces)
        self.assertTrue(any(i < len(fa) <= j for i, j in crossings))
        out, report = self.solve(vertices, faces, labels, cap=0.2)
        self.assertLess(sum(report["crossings_after"].values()), sum(report["crossings_before"].values()))
        self.assertGreater(np.linalg.norm(out-vertices), 0.0)


if __name__ == "__main__":
    unittest.main()
