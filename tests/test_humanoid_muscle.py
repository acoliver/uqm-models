"""Behavioral coverage for a body-independent, region-bound muscle layer."""
from __future__ import annotations

import copy
import json
import os
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tools.humanoid.muscle import bind, girth

ROOT = Path(__file__).parents[1]
RECIPE = ROOT / "recipes/people/muscles-humanoid.json"


def synthetic_body(scale=1.0):
    """Torso capsule and two articulated arm capsules with front/back vertices."""
    vertices, faces, regions = [], [], {}
    groups = {"torso": [], "neck": [], "l_upper_arm": [], "l_forearm": [], "r_upper_arm": [], "r_forearm": [],
              "l_thigh": [], "r_thigh": [], "l_calf": [], "r_calf": []}
    def capsule(name, center_x, y0, y1, radius, region):
        start = len(vertices)
        for y in np.linspace(y0, y1, 13):
            for angle in np.linspace(0, 2*np.pi, 24, endpoint=False):
                direction = -1 if region.startswith("r_") else 1
                vertices.append([center_x + direction*radius*np.cos(angle), y,
                                 radius*np.sin(angle)])
                groups[region].append(len(vertices)-1)
        for ring in range(12):
            for col in range(24):
                a = start + ring*24 + col
                b = start + ring*24 + (col+1)%24
                if region.startswith("r_"):
                    faces.extend([[a, b, b+24], [a, b+24, a+24]])
                else:
                    faces.extend([[a, b+24, b], [a, a+24, b+24]])
    capsule("torso", 0, .45*scale, 1.45*scale, .24*scale, "torso")
    capsule("neck", 0, 1.40*scale, 1.62*scale, .075*scale, "neck")
    for side, x in (("l", .42), ("r", -.42)):
        capsule(side+"upper", x*scale, .72*scale, 1.32*scale, .105*scale,
                side+"_upper_arm")
        capsule(side+"fore", x*scale, .20*scale, .72*scale, .085*scale,
                side+"_forearm")
        capsule(side+"thigh", x*scale, .25*scale, .62*scale, .12*scale, side+"_thigh")
        capsule(side+"calf", x*scale, .05*scale, .25*scale, .075*scale, side+"_calf")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    region_weights = {name: np.zeros(len(vertices)) for name in groups}
    for name in ("l_forearm", "r_forearm", "l_thigh", "r_thigh", "l_calf", "r_calf"):
        region_weights[name] = np.zeros(len(vertices))
    for name, indices in groups.items():
        region_weights[name][indices] = 1.0
    landmarks = {"pelvis": (np.array([0,.65,0])*scale, np.eye(3)),
                 "lumbar": (np.array([0,.85,0])*scale, np.eye(3)),
                 "thorax": (np.array([0,1.2,0])*scale, np.eye(3)),
                 "neck": (np.array([0,1.45,0])*scale, np.eye(3)),
                 "head": (np.array([0,1.65,0])*scale, np.eye(3))}
    for side, x in (("l", .42), ("r", -.42)):
        for name, y in (("clavicle",1.32),("scapula",1.25),("shoulder",1.25),
                        ("elbow",.72),("wrist",.20),("hip",.62),
                        ("knee",.25),("ankle",.05),("ball",0)):
            landmark_x = 0.0 if name == "clavicle" else x
            landmarks[f"{side}_{name}"] = (np.array([landmark_x,y,0])*scale, np.eye(3))
    stations = {
        "l_biceps": {"center": [.42*scale,1.0*scale,0], "normal": [0,1,0], "region":"l_upper_arm"},
        "r_biceps": {"center": [-.42*scale,1.0*scale,0], "normal": [0,1,0], "region":"r_upper_arm"},
        "waist": {"center": [0,.85*scale,0], "normal": [0,1,0], "region":"torso"},
        "chest": {"center": [0,1.2*scale,0], "normal": [0,1,0], "region":"torso"},
    }
    return vertices, faces, region_weights, landmarks, stations


def path_muscles(layer):
    """Muscles bound along attachment paths; the others are outlines on the skin."""
    return {name: muscle for name, muscle in layer.muscles.items() if "origin" in muscle.data}


OUTLINED = ("pectoralis_major", "deltoid_anterior", "deltoid_lateral", "deltoid_posterior", "rectus_abdominis",
            "external_oblique", "latissimus_dorsi", "trapezius", "erector_spinae", "scapular")


def standing_body(spacing):
    """A finely meshed standing figure, mirrored left to right, with vertices about ``spacing`` metres apart."""
    vertices, faces, groups = [], [], {}

    def tube(region, center_x, low, high, profile, columns):
        rows = int(round((high - low) / spacing)) + 1
        start = len(vertices)
        for y in np.linspace(low, high, rows):
            half_width, half_depth = profile(y)
            for angle in np.arange(columns) * 2 * np.pi / columns:
                groups.setdefault(region(y), []).append(len(vertices))
                vertices.append([center_x + half_width * np.sin(angle), y, half_depth * np.cos(angle)])
        for row in range(rows - 1):
            for column in range(columns):
                a = start + row * columns + column
                b = start + row * columns + (column + 1) % columns
                faces.extend([[a, b, b + columns], [a, b + columns, a + columns]])

    def columns(circumference):
        return 4 * int(round(circumference / spacing / 4))

    def trunk(y):
        taper = np.clip((y - 1.48) / .08, 0, 1)
        return .17 - .11 * taper, .12 - .06 * taper

    tube(lambda y: "torso" if y <= 1.53 else "neck", 0., .85, 1.70, trunk, columns(.92))
    for side, sign in (("l", 1), ("r", -1)):
        tube(lambda y: side + "_upper_arm", sign * .235, 1.11, 1.47, lambda y: (.05, .05), columns(.31))
        tube(lambda y: side + "_forearm", sign * .235, .83, 1.15, lambda y: (.04, .04), columns(.25))
        tube(lambda y: side + "_thigh", sign * .09, .46, .95, lambda y: (.07, .07), columns(.44))
        tube(lambda y: side + "_calf", sign * .09, 0., .50, lambda y: (.05, .05), columns(.31))
    regions = {name: np.zeros(len(vertices)) for name in groups}
    for name, indices in groups.items():
        regions[name][indices] = 1.
    heights = {"pelvis": .95, "lumbar": 1.08, "thorax": 1.30, "neck": 1.55, "head": 1.70}
    landmarks = {name: (np.array([0., y, 0.]), np.eye(3)) for name, y in heights.items()}
    for side, sign in (("l", 1), ("r", -1)):
        for name, x, y in (("clavicle", .0, 1.46), ("scapula", .1, 1.38), ("shoulder", .235, 1.43),
                           ("elbow", .235, 1.13), ("wrist", .235, .85), ("hip", .09, .93), ("knee", .09, .48),
                           ("ankle", .09, .06), ("ball", .09, 0.)):
            landmarks[f"{side}_{name}"] = (np.array([sign * x, y, 0.]), np.eye(3))
    return np.asarray(vertices), np.asarray(faces, dtype=np.int64), regions, landmarks


class TrunkProbe:
    """Thickness in cm on the front or back of the standing figure, at metres across and share of the trunk up."""

    def __init__(self, vertices, regions, thickness, facing):
        skin = (regions["torso"] > .5) & (facing * vertices[:, 2] > .02)
        self.tree = cKDTree(vertices[skin, :2])
        self.values = thickness[skin]

    def __call__(self, across, up):
        across, up = np.broadcast_arrays(np.atleast_1d(across), np.atleast_1d(up))
        distance, index = self.tree.query(np.c_[across, .93 + up * .5], k=3)
        weight = 1 / np.maximum(distance, 1e-6)
        return (self.values[index] * weight).sum(1) / weight.sum(1)


def groove_depths(profile, reach):
    """How far each point lies below the lower of the highest points within ``reach`` samples on each side."""
    return np.array([min(profile[i - reach:i].max(), profile[i + 1:i + 1 + reach].max()) - profile[i]
                     for i in range(reach, len(profile) - reach)])


def grooves(profile, depth):
    """Indices of local minima that lie at least ``depth`` below the highest point on each side."""
    return [i for i in range(1, len(profile) - 1)
            if profile[i] <= profile[i - 1] and profile[i] < profile[i + 1]
            and min(profile[:i].max(), profile[i + 1:].max()) - profile[i] >= depth]


class TestOutlineMuscles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = json.loads(RECIPE.read_text())
        cls.vertices, cls.faces, cls.regions, cls.landmarks = standing_body(.008)
        cls.layer = bind(cls.vertices, cls.faces, cls.regions, cls.landmarks, cls.recipe)

    def thickness(self, sizes, layer=None):
        """Growth in cm per vertex for sizes given by muscle name, applied to both sides."""
        layer = layer or self.layer
        offsets = layer.offsets({f"{side}_{name}": value for name, value in sizes.items() for side in "lr"})
        return 100 * np.linalg.norm(offsets, axis=1)

    def probe(self, sizes, facing=1):
        return TrunkProbe(self.vertices, self.regions, self.thickness(sizes), facing)

    def test_trunk_and_deltoid_muscles_bind_on_both_sides_with_their_stations_and_bounds(self):
        stations = {"pectoralis_major": ["chest"], "latissimus_dorsi": ["back_width"],
                    "deltoid_anterior": ["deltoid_reach"], "deltoid_lateral": ["deltoid_reach"],
                    "deltoid_posterior": ["deltoid_reach"], "rectus_abdominis": [], "external_oblique": [],
                    "erector_spinae": [], "scapular": [], "trapezius": ["upper_back"]}
        for name in OUTLINED:
            for side in "lr":
                with self.subTest(side + "_" + name):
                    muscle = self.layer.muscles[side + "_" + name]
                    self.assertEqual(muscle.data["stations"], stations[name])
                    self.assertGreater(muscle.data["size_bounds_cm"][1], 3.)
                    self.assertNotIn("origin", muscle.data)

    def test_each_muscle_peaks_at_its_size(self):
        for name in OUTLINED:
            for side in "lr":
                with self.subTest(side + "_" + name):
                    peak = 100 * np.linalg.norm(self.layer.offsets({side + "_" + name: 1.5}), axis=1).max()
                    self.assertAlmostEqual(peak, 1.5, delta=.08)

    def test_thickness_is_mirrored(self):
        thickness = self.thickness(dict.fromkeys(OUTLINED, 2.))
        distance, mirror = cKDTree(self.vertices).query(self.vertices * [-1, 1, 1])
        self.assertLess(distance.max(), 1e-6)
        self.assertGreater(thickness.max(), 1.9)
        self.assertLess(np.abs(thickness - thickness[mirror]).max(), .05)

    def test_midline_is_a_groove_between_the_rectus_columns_and_between_the_erector_columns(self):
        for name, size, facing, heights in (("rectus_abdominis", 1.2, 1, (.71, .59, .47)),
                                            ("erector_spinae", 2., -1, (.2, .3, .4))):
            probe = self.probe({name: size}, facing)
            for up in heights:
                with self.subTest(name, up=up):
                    middle = probe(0., up)[0]
                    for side in (1, -1):
                        column = probe(side * np.linspace(.025, .08, 12), up).max()
                        self.assertLess(middle, column - .25)

    def test_trapezius_slopes_from_the_side_of_the_neck_and_leaves_the_throat(self):
        grown = 100 * np.linalg.norm(self.layer.offsets({"l_trapezius": 2., "r_trapezius": 2.}), axis=1)
        hip, shoulder = (self.landmarks["l_" + joint][0][1] for joint in ("hip", "shoulder"))
        up = (self.vertices[:, 1] - hip) / (shoulder - hip)
        around = np.degrees(np.arctan2(np.abs(self.vertices[:, 0]), self.vertices[:, 2]))
        level = (np.abs(up - 1.1) < .03) & (self.regions["torso"] + self.regions["neck"] > .5)
        for side in (1, -1):
            with self.subTest(side=side):
                here = level & (side * self.vertices[:, 0] > 0)
                self.assertGreater(grown[here & (np.abs(around - 90) < 6)].mean(), .4)
        self.assertLess(grown[level & (around < 45)].max(), .1)

    def test_abdominal_panels_are_separated_by_grooves(self):
        probe = self.probe({"rectus_abdominis": 1.2})
        for across in (.045, -.045):
            with self.subTest(across=across):
                profile = probe(across, np.linspace(.2, .76, 140))
                self.assertGreaterEqual(len(grooves(profile, .25)), 3, np.round(profile, 1).tolist())

    def deepest_groove(self, layer):
        thickness = self.thickness(dict.fromkeys(OUTLINED, 2.5), layer)
        deepest = 0.
        for facing in (1, -1):
            probe = TrunkProbe(self.vertices, self.regions, thickness, facing)
            across = np.linspace(-.12, .12, 49)
            up = np.linspace(.08, 1., 93)
            for height in np.linspace(.15, .95, 33):
                deepest = max(deepest, groove_depths(probe(across, height), 6).max())
            for x in np.linspace(-.12, .12, 25):
                deepest = max(deepest, groove_depths(probe(x, up), 6).max())
        return deepest

    def test_no_narrow_groove_is_deeper_than_the_recipe_limit(self):
        unlimited = copy.deepcopy(self.recipe)
        unlimited["groove_depth_cm"] = 99.
        layer = bind(self.vertices, self.faces, self.regions, self.landmarks, unlimited)
        self.assertGreater(self.deepest_groove(layer), 1.3, "the outlines alone should cut deeper than the limit")
        self.assertLessEqual(self.deepest_groove(self.layer), self.recipe["groove_depth_cm"] + .15)

    def test_a_coarser_mesh_gets_close_to_the_same_thickness(self):
        vertices, faces, regions, landmarks = standing_body(.016)
        coarse = bind(vertices, faces, regions, landmarks, self.recipe)
        sizes = dict.fromkeys(OUTLINED, 2.)
        fine = self.thickness(sizes)[cKDTree(self.vertices).query(vertices)[1]]
        rough = self.thickness(sizes, coarse)
        covered = np.maximum(fine, rough) > .2
        self.assertGreater(np.count_nonzero(covered), 200)
        difference = np.abs(fine - rough)[covered]
        self.assertLess(difference.mean(), .15)
        self.assertLess(np.quantile(difference, .99), .6)

    def test_heads_and_sheets_move_the_side_of_the_body_they_cover(self):
        def center(name):
            moved = np.linalg.norm(self.layer.offsets({name: 1.}), axis=1)
            return moved @ self.vertices / moved.sum()

        for side, sign in (("l", 1), ("r", -1)):
            with self.subTest(side):
                self.assertGreater(center(side + "_pectoralis_major")[2], .05)
                self.assertLess(center(side + "_latissimus_dorsi")[2], -.02)
                self.assertGreater(center(side + "_deltoid_anterior")[2], .02)
                self.assertLess(center(side + "_deltoid_posterior")[2], -.02)
                self.assertGreater(sign * center(side + "_deltoid_lateral")[0], .26)

    def test_muscles_that_no_target_sizes_follow_their_leader(self):
        sizes = {"l_pectoralis_major": 4., "r_pectoralis_major": 3., "l_trapezius": 1.}
        followed = self.layer.follow(sizes)
        ratio = {m["name"]: m["follows"]["ratio"] for m in self.recipe["outline_muscles"] if "follows" in m}
        self.assertEqual(set(ratio), {"trapezius", "scapular"})
        self.assertEqual(followed["l_trapezius"], 1.)
        self.assertAlmostEqual(followed["r_trapezius"], 3. * ratio["trapezius"])
        self.assertAlmostEqual(followed["l_scapular"], 4. * ratio["scapular"])
        self.assertEqual(followed["l_pectoralis_major"], 4.)
        self.assertEqual(set(followed) - set(sizes), {"r_trapezius", "l_scapular", "r_scapular"})
        self.assertEqual(sizes, {"l_pectoralis_major": 4., "r_pectoralis_major": 3., "l_trapezius": 1.})

    def test_girth_fit_counts_following_muscles_and_keeps_given_sizes(self):
        stations = {"chest": {"center": [0, 1.30, 0], "normal": [0, 1, 0], "region": "torso"}}
        bare = girth(self.vertices, self.faces, stations["chest"], self.regions["torso"])
        given = {"l_rectus_abdominis": .3, "r_rectus_abdominis": .3}
        fit = self.layer.fit_sizes({"chest": bare + 2}, stations, given=given)
        sizes = fit["sizes"]
        self.assertEqual(sizes["l_rectus_abdominis"], .3)
        self.assertGreater(sizes["l_trapezius"], 0.)
        grown = self.vertices + self.layer.offsets(sizes)
        achieved = girth(grown, self.faces, stations["chest"], self.regions["torso"])
        self.assertAlmostEqual(fit["stations"]["chest"]["achieved_cm"], achieved, delta=1e-6)
        self.assertAlmostEqual(achieved, bare + 2, delta=.2)


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"), "set MHR_REPO and MHR_ASSETS")
class TestMHRLevelsOfDetail(unittest.TestCase):
    """The girth fit uses LOD 1 and renders use LOD 0, so one recipe has to shape both alike."""

    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        repo = Path(os.environ["MHR_REPO"])
        mapping = np.load(repo / "tools/mhr_LOD_conversion/lod1_to_lod0_mapping.npz")
        fine_faces = np.load(repo / "web-viewer/data/lod_topology.npz")["lod0_faces"].astype(np.int64)
        corners = body.faces[mapping["triangle_ids"]]

        def to_fine(values):
            return np.einsum("ij,ij...->i...", mapping["baryc_coords"], np.asarray(values)[corners])

        recipe = json.loads(RECIPE.read_text())
        posed = body.pose({})
        landmarks, regions = body.landmarks(posed), body.region_weights()
        coarse = bind(posed.vertices, body.faces, regions, landmarks, recipe)
        fine = bind(to_fine(posed.vertices), fine_faces, {k: to_fine(v) for k, v in regions.items()}, landmarks, recipe)
        sizes = {f"{side}_{name}": 2. for name in OUTLINED for side in "lr"}
        cls.coarse_growth = to_fine(100 * np.linalg.norm(coarse.offsets(sizes), axis=1))
        cls.fine_growth = 100 * np.linalg.norm(fine.offsets(sizes), axis=1)
        cls.fine = fine
        cls.sizes = sizes

    def test_both_levels_get_close_thickness(self):
        covered = np.maximum(self.coarse_growth, self.fine_growth) > .2
        self.assertGreater(np.count_nonzero(covered), 5000)
        difference = np.abs(self.coarse_growth - self.fine_growth)[covered]
        self.assertLess(difference.mean(), .15, difference.mean())
        self.assertLess(np.quantile(difference, .99), .6, np.quantile(difference, .99))

    def test_fine_mesh_takes_large_sizes_without_inverted_faces(self):
        self.assertGreater(self.fine_growth.max(), 1.9)
        self.assertEqual(self.fine.inverted_face_count(self.fine.vertices + self.fine.offsets(self.sizes)), 0)


class TestHumanoidMuscle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipe = json.loads(RECIPE.read_text())

    def layer(self, scale=1.0):
        vertices, faces, regions, landmarks, stations = synthetic_body(scale)
        return bind(vertices, faces, regions, landmarks, self.recipe), vertices, faces, regions, landmarks, stations

    def test_zero_size_at_rest_has_exactly_zero_offsets(self):
        layer, vertices, *_ = self.layer()
        offsets = layer.offsets({"l_biceps": 0.0, "r_biceps": 0.0})
        np.testing.assert_array_equal(offsets, np.zeros_like(vertices))

    def test_real_elbow_rotation_changes_biceps_and_triceps_paths_oppositely(self):
        layer, _, _, _, rest, _ = self.layer()
        base = layer.path_lengths(rest)
        bent = dict(rest)
        angle = np.deg2rad(-100)
        rotation = np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
        for side in ("l", "r"):
            bent[f"{side}_elbow"] = (rest[f"{side}_elbow"][0], rotation)
            p = rest[f"{side}_wrist"][0] - rest[f"{side}_elbow"][0]
            bent[f"{side}_wrist"] = (rest[f"{side}_elbow"][0] + rotation @ p, rotation)
        changed = layer.path_lengths(bent)
        self.assertLess(changed["l_biceps"], base["l_biceps"])
        self.assertGreater(changed["l_triceps"], base["l_triceps"])

    def test_constant_volume_before_radius_clamp(self):
        layer, *_ = self.layer()
        result = layer.volume_ratio("l_biceps", length_ratio=.72)
        self.assertAlmostEqual(result, 1.0, places=7)

    def test_biceps_growth_is_region_local_and_spares_torso_girth(self):
        layer, vertices, _, regions, landmarks, stations = self.layer()
        base_waist, base_chest = girth(vertices, layer.faces, stations["waist"], regions["torso"]), girth(vertices, layer.faces, stations["chest"], regions["torso"])
        fit = layer.fit_sizes({"l_biceps": girth(vertices, layer.faces, stations["l_biceps"], regions["l_upper_arm"])+4}, stations)
        offsets = layer.offsets(fit["sizes"], landmarks)
        torso = regions["torso"] > 0
        self.assertLess(np.max(np.linalg.norm(offsets[torso], axis=1)), .0001)
        self.assertLess(abs(girth(vertices+offsets,layer.faces,stations["waist"],regions["torso"])-base_waist),.1)
        self.assertLess(abs(girth(vertices+offsets,layer.faces,stations["chest"],regions["torso"])-base_chest),.1)

    def test_left_and_right_muscle_offsets_mirror(self):
        layer, vertices, *_ = self.layer()
        left, right = layer.offsets({"l_biceps": .3}), layer.offsets({"r_biceps": .3})
        _, _, _, regions, _, _ = self.layer()
        li, ri = np.flatnonzero(regions["l_upper_arm"]), np.flatnonzero(regions["r_upper_arm"])
        np.testing.assert_allclose(left[li,0], -right[ri,0], atol=1e-9)
        np.testing.assert_allclose(left[li,1:], right[ri,1:], atol=1e-9)

    def test_flex_offsets_are_continuous_through_130_degrees(self):
        layer, _, _, _, landmarks, _ = self.layer()
        frames=[]
        for degrees in np.linspace(0,130,27):
            posed=dict(landmarks); a=np.deg2rad(degrees)
            rot=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
            posed["l_elbow"]=(landmarks["l_elbow"][0],rot)
            delta=landmarks["l_wrist"][0]-landmarks["l_elbow"][0]
            posed["l_wrist"]=(landmarks["l_elbow"][0]+rot@delta,rot)
            frames.append(layer.offsets({"l_biceps":.4,"l_triceps":.4},posed))
        steps=[np.max(np.linalg.norm(b-a,axis=1)) for a,b in zip(frames,frames[1:])]
        self.assertLess(max(steps),.03)

    def test_moderate_size_does_not_invert_faces(self):
        layer, vertices, faces, *_ = self.layer()
        displaced=vertices+layer.offsets({"l_biceps":.25,"l_triceps":.25})
        self.assertEqual(layer.inverted_face_count(displaced),0)

    def test_unreachable_target_reports_signed_residual(self):
        layer, *_=self.layer()
        report=layer.fit_sizes({"l_biceps":1000},{"l_biceps":{"center":[.42,1,0],"normal":[0,1,0],"region":"l_upper_arm"}})
        row=report["stations"]["l_biceps"]
        self.assertGreater(abs(row["residual_cm"]),100)
        self.assertAlmostEqual(row["residual_cm"],row["achieved_cm"]-row["target_cm"])

    def test_same_table_binds_different_body_proportions(self):
        for scale in (.76,1.31):
            layer,*_=self.layer(scale)
            self.assertTrue(np.isfinite(layer.path_lengths(layer.landmarks_rest)["l_biceps"]))

    def test_shipped_table_uses_only_supported_landmarks(self):
        allowed={"pelvis","lumbar","thorax","neck","head","clavicle","scapula","shoulder","elbow","wrist","hip","knee","ankle","ball"}
        allowed|={f"{s}_{n}" for s in ("l","r") for n in ("clavicle","scapula","shoulder","elbow","wrist","hip","knee","ankle","ball")}
        used=set()
        for muscle in self.recipe["muscles"]:
            for item in [muscle["origin"],*muscle.get("via",[]),muscle["insertion"]]:
                used.update(item["bone"] if item["kind"] == "limb" else [item["landmark"]])
        self.assertTrue(used <= allowed, sorted(used-allowed))

    def test_shipped_biceps_moves_front_and_triceps_moves_back_skin(self):
        layer, vertices, _, regions, _, _=self.layer()
        b=layer.offsets({"l_biceps":.5})
        t=layer.offsets({"l_triceps":.5})
        front=(regions["l_upper_arm"]>0)&(vertices[:,2]>0)
        back=(regions["l_upper_arm"]>0)&(vertices[:,2]<0)
        self.assertGreater(np.max(b[front,2]),0)
        self.assertLess(np.min(t[back,2]),0)

    def test_bind_field_is_pose_independent(self):
        layer, _, _, _, rest, _ = self.layer()
        muscle = layer.muscles["l_biceps"]
        base = layer._field(muscle, rest)[0]
        posed = dict(rest)
        posed["l_elbow"] = (rest["l_elbow"][0], np.array([[1,0,0],[0,0,-1],[0,1,0]]))
        np.testing.assert_array_equal(layer._field(muscle, posed)[0], base)

    def test_uniformly_scaled_body_and_size_scale_the_field(self):
        base, vertices, *_ = self.layer(1.0)
        scale = 1.31
        larger, scaled_vertices, *_ = self.layer(scale)
        displacement = base.offsets({"l_biceps": .4, "l_triceps": .3})
        scaled_displacement = larger.offsets({"l_biceps": .4 * scale, "l_triceps": .3 * scale})
        np.testing.assert_allclose(scaled_vertices, vertices * scale, atol=1e-12)
        np.testing.assert_allclose(scaled_displacement, displacement * scale, atol=2e-8)

    def test_limb_field_is_invariant_to_body_frame_orientation(self):
        layer, vertices, faces, regions, landmarks, _ = self.layer()
        angle = np.deg2rad(45)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                             [-np.sin(angle), 0, np.cos(angle)]])
        turned_vertices = vertices @ rotation.T
        turned_landmarks = {name: (position @ rotation.T, rotation @ frame)
                            for name, (position, frame) in landmarks.items()}
        turned = bind(turned_vertices, faces, regions, turned_landmarks, self.recipe)
        original = layer.offsets({"l_biceps": .6})
        transformed = turned.offsets({"l_biceps": .6})
        np.testing.assert_allclose(transformed, original @ rotation.T, atol=2e-8)

    def test_finely_meshed_limb_has_bounded_neighbour_displacement(self):
        layer, vertices, faces, _, _, _ = self.layer()
        displacement = layer.offsets({"l_biceps": 1.0})
        # Surface-neighbour slope is at most 0.35 of the peak displacement per cm.
        edges = np.unique(np.sort(np.concatenate((faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]])), axis=1), axis=0)
        delta = np.linalg.norm(displacement[edges[:,0]]-displacement[edges[:,1]], axis=1)
        distance = np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]], axis=1)
        peak = np.max(np.linalg.norm(displacement, axis=1))
        limb_edges = (np.linalg.norm(vertices[edges[:,0],:]-vertices[edges[:,1],:],axis=1) > 0)
        self.assertLessEqual(float(np.max(delta[limb_edges]/distance[limb_edges])), .35*peak/.01)

    def test_field_is_continuous_at_a_via_point(self):
        # An outline's border is narrower than the capsule body's edges, so this needs a finer mesh.
        vertices, faces, regions, landmarks = standing_body(.008)
        layer = bind(vertices, faces, regions, landmarks, self.recipe)
        muscle = layer.muscles["l_biceps"]
        field, _ = layer._field(muscle, layer.landmarks_rest)
        elbow = layer.landmarks_rest["l_elbow"][0]
        near = np.flatnonzero(np.linalg.norm(vertices-elbow,axis=1) < .15)
        edges = np.unique(np.sort(np.concatenate((layer.faces[:,[0,1]],layer.faces[:,[1,2]],layer.faces[:,[2,0]])),axis=1),axis=0)
        near_edges = edges[np.isin(edges[:,0],near)&np.isin(edges[:,1],near)]
        self.assertGreater(len(near_edges), 0)
        self.assertLess(float(np.max(np.abs(field[near_edges[:,0]]-field[near_edges[:,1]]))), .4)

    def test_forearm_insertions_end_at_wrist_and_gastrocnemius_starts_at_back_knee(self):
        table = {m["name"]: m for m in self.recipe["outline_muscles"]}
        for name in ("forearm_flexors", "forearm_extensors"):
            insertion = table[name]["insertion"]
            self.assertEqual(insertion["kind"], "limb")
            self.assertEqual(insertion["bone"], ["elbow", "wrist"])
            self.assertEqual(insertion["fraction"], 1.0)
        gastro = table["gastrocnemius"]["origin"]
        self.assertEqual(gastro["bone"], ["knee", "ankle"])
        self.assertAlmostEqual(abs(gastro["angle_degrees"]), 180)

    def test_paths_are_bounded_by_spanned_bone_lengths(self):
        layer, _, _, _, landmarks, _ = self.layer()
        lengths = layer.path_lengths(landmarks)
        for name, muscle in path_muscles(layer).items():
            items = [muscle.data["origin"], *muscle.data.get("via", []), muscle.data["insertion"]]
            limb_bones = [item["bone"] for item in items if item["kind"] == "limb"]
            if len(limb_bones) == len(items) and all(bone == limb_bones[0] for bone in limb_bones):
                a, b = limb_bones[0]
                limit = np.linalg.norm(landmarks[a][0] - landmarks[b][0])
                self.assertLessEqual(lengths[name], limit, name)

    def test_trunk_muscles_bind_bilaterally_and_shape_the_trunk(self):
        layer, vertices, _, regions, landmarks, stations = self.layer()
        names = [name for name in layer.muscles if name.endswith(("_rectus_abdominis", "_external_oblique", "_erector_spinae"))]
        self.assertEqual(len(names), 6)
        for base in ("rectus_abdominis", "external_oblique", "erector_spinae"):
            self.assertIn("l_" + base, layer.muscles)
            self.assertIn("r_" + base, layer.muscles)
            self.assertEqual(layer.muscles["l_" + base].data["region"], "torso")
            self.assertEqual(layer.muscles["r_" + base].data["region"], "torso")
            self.assertEqual(layer.muscles["l_" + base].data["stations"], [])
            displacement = layer.offsets({"l_" + base: 1.0, "r_" + base: 1.0})
            self.assertGreater(float(np.max(np.linalg.norm(displacement[regions["torso"] > 0], axis=1))), 1e-5, base)
            self.assertEqual(layer.inverted_face_count(vertices + displacement), 0, base)
        # The front columns: displacement along +z peaks off the midline and falls at it.
        rectus = layer.offsets({"l_rectus_abdominis": 1.0, "r_rectus_abdominis": 1.0})
        front = (regions["torso"] > 0) & (vertices[:, 2] > 0.1)
        self.assertGreater(np.max(rectus[front, 2]), 0)
        midline = front & (np.abs(vertices[:, 0]) < 0.03)
        off_midline = front & (np.abs(vertices[:, 0]) > 0.08)
        self.assertGreater(np.max(rectus[off_midline, 2]), np.max(rectus[midline, 2]))
        # The back columns: displacement along -z peaks off the midline.
        erector = layer.offsets({"l_erector_spinae": 1.0, "r_erector_spinae": 1.0})
        back = (regions["torso"] > 0) & (vertices[:, 2] < -0.1)
        midline_back = back & (np.abs(vertices[:, 0]) < 0.03)
        off_midline_back = back & (np.abs(vertices[:, 0]) > 0.08)
        self.assertGreater(np.max(-erector[off_midline_back, 2]), np.max(-erector[midline_back, 2]))

    def bind_with_clavicles_forward(self, forward):
        """Move both clavicle joints forward by metres; the torso skin is .24 m from its axis."""
        vertices, faces, regions, landmarks, _ = synthetic_body()
        for side in "lr":
            position, rotation = landmarks[side + "_clavicle"]
            landmarks[side + "_clavicle"] = (position + [0., 0., forward], rotation)
        return bind(vertices, faces, regions, landmarks, self.recipe), landmarks

    def test_joint_outside_a_slim_torso_still_binds_inside_it(self):
        layer, landmarks = self.bind_with_clavicles_forward(.245)
        for side in "lr":
            end = layer._points(layer.muscles[side + "_sternocleidomastoid"].data, landmarks)[-1]
            self.assertLess(np.hypot(end[0], end[2]), .24)
            self.assertGreater(end[2], .2)

    def test_joint_inside_the_torso_keeps_its_direct_ray(self):
        layer, landmarks = self.bind_with_clavicles_forward(.1)
        end = layer._points(layer.muscles["l_sternocleidomastoid"].data, landmarks)[-1]
        direction = np.array([.35, .94]) / np.hypot(.35, .94)
        start = np.array([0., .1])
        along = start @ direction
        reach = np.sqrt(along ** 2 - start @ start + .24 ** 2) - along
        x, z = start + .55 * reach * direction
        np.testing.assert_allclose(end, [x, 1.32, z], atol=2e-3)

    def test_right_attachments_mirror_the_left(self):
        vertices, faces, regions, landmarks, _ = synthetic_body()
        layer = bind(vertices, faces, regions, landmarks, self.recipe)
        for name in sorted(name[2:] for name in path_muscles(layer) if name.startswith("l_")):
            left, right = (np.asarray(layer._points(layer.muscles[side + name].data, landmarks)) for side in ("l_", "r_"))
            np.testing.assert_allclose(right, left * [-1, 1, 1], atol=2e-3, err_msg=name)

    def test_torso_muscles_move_torso_skin(self):
        layer, vertices, _, regions, _, _ = self.layer()
        torso = regions["torso"] > 0
        for name in ("latissimus_dorsi", "trapezius", "pectoralis_major"):
            displacement = layer.offsets({"l_"+name: 1.0})
            self.assertGreater(float(np.max(np.linalg.norm(displacement[torso],axis=1))), 1e-5, name)

    def test_neck_muscles_attach_move_neck_and_spare_limb_and_waist_girths(self):
        layer, vertices, _, regions, landmarks, stations = self.layer()
        points = {name: layer._points(layer.muscles["l_" + name].data, landmarks)
                  for name in ("sternocleidomastoid", "splenius_capitis")}
        head = landmarks["head"][0]
        neck = landmarks["neck"][0]
        clavicle = landmarks["l_clavicle"][0]
        thorax = landmarks["thorax"][0]
        scm_start, scm_end = points["sternocleidomastoid"]
        splenius_start, splenius_end = points["splenius_capitis"]
        self.assertGreater(scm_start[0] - head[0], 0.02)
        self.assertLess(scm_start[1] - head[1], 0)
        self.assertLess(scm_start[2] - head[2], 0)
        self.assertLess(np.linalg.norm(scm_end - clavicle), .15)
        self.assertLess(splenius_start[2] - head[2], 0)
        self.assertLess(splenius_end[1], neck[1])
        self.assertLess(np.linalg.norm(splenius_end - thorax), .3)
        right_scm = layer._points(layer.muscles["r_sternocleidomastoid"].data, landmarks)
        right_splenius = layer._points(layer.muscles["r_splenius_capitis"].data, landmarks)
        for left, right in zip(points["sternocleidomastoid"], right_scm):
            np.testing.assert_allclose(left * [-1, 1, 1], right, atol=1e-8)
        for left, right in zip(points["splenius_capitis"], right_splenius):
            np.testing.assert_allclose(left * [-1, 1, 1], right, atol=1e-8)
        sizes = {"l_sternocleidomastoid": 1., "r_sternocleidomastoid": 1.,
                 "l_splenius_capitis": 1., "r_splenius_capitis": 1.}
        displacement = layer.offsets(sizes, landmarks)
        self.assertGreater(np.max(np.linalg.norm(displacement[regions["neck"] > 0], axis=1)), 1e-5)
        for station_name, region_name in (("l_biceps", "l_upper_arm"), ("r_biceps", "r_upper_arm"), ("waist", "torso")):
            before = girth(vertices, layer.faces, stations[station_name], regions[region_name])
            after = girth(vertices + displacement, layer.faces, stations[station_name], regions[region_name])
            self.assertLessEqual(abs(after - before), .01, station_name)

    def test_neck_muscles_thicken_the_whole_neck_evenly(self):
        layer, vertices, _, regions, landmarks, _ = self.layer()
        origin, head = landmarks["neck"][0], landmarks["head"][0]
        length = np.linalg.norm(head - origin)
        height = (vertices - origin) @ (head - origin) / length ** 2
        skin = regions["neck"] > .5
        sizes = {f"{side}_{name}": 1. for side in "lr" for name in ("sternocleidomastoid", "splenius_capitis")}
        thickness = np.linalg.norm(layer.offsets(sizes), axis=1)
        levels = np.unique(np.round(height[skin & (height > .2) & (height < .95)], 6))
        self.assertGreaterEqual(len(levels), 3)
        mean = np.array([thickness[skin & (np.abs(height - level) < 1e-5)].mean() for level in levels])
        self.assertGreater(mean.min(), .3 * mean.max(), dict(zip(levels, mean)))

    def test_arm_insertions_are_on_the_required_body_frame_surfaces(self):
        layer, _, _, _, landmarks, _ = self.layer()
        for side in ("l", "r"):
            elbow, forearm_end = (landmarks[side + "_" + name][0] for name in ("elbow", "wrist"))
            biceps = layer._points(layer.muscles[side + "_biceps"].data, landmarks)[-1]
            forearm_axis = forearm_end - elbow
            forearm_axis /= np.linalg.norm(forearm_axis)
            forearm_front = landmarks[side + "_elbow"][1] @ [0., 0., 1.]
            forearm_front -= forearm_axis * np.dot(forearm_front, forearm_axis)
            forearm_front /= np.linalg.norm(forearm_front)
            lateral = np.cross(forearm_front, forearm_axis)
            if side == "r":
                lateral *= -1
            self.assertLess(np.dot(biceps - (elbow + .22 * (forearm_end - elbow)), lateral), 0)

    def test_attachment_table_uses_pose_independent_surface_coordinates(self):
        for muscle in self.recipe["muscles"]:
            for attachment in (muscle["origin"], *muscle.get("via", []), muscle["insertion"]):
                self.assertIn("kind", attachment)
                if attachment["kind"] == "limb":
                    self.assertEqual(len(attachment["bone"]), 2)
                    self.assertGreaterEqual(attachment["fraction"], 0)
                    self.assertLessEqual(attachment["fraction"], 1)
                    self.assertIn("angle_degrees", attachment)
                    self.assertGreaterEqual(attachment["depth"], 0)
                    self.assertLess(attachment["depth"], 1)
                elif attachment["kind"] == "torso":
                    self.assertEqual(len(attachment["direction"]), 3)
                    self.assertGreaterEqual(attachment["depth"], 0)
                    self.assertLess(attachment["depth"], 1)
                else:
                    self.assertEqual(attachment["kind"], "landmark")
                    self.assertEqual(attachment["landmark"], "head")
                    self.assertEqual(len(attachment["offset_reference_m"]), 3)

    def test_elbow_sweep_at_fitted_sizes_has_no_inverted_faces(self):
        layer, _, _, _, rest, _ = self.layer()
        for degrees in np.linspace(0,130,14):
            posed = dict(rest)
            angle = np.deg2rad(degrees)
            rotation = np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
            posed["l_elbow"] = (rest["l_elbow"][0], rotation)
            delta = rest["l_wrist"][0] - rest["l_elbow"][0]
            posed["l_wrist"] = (rest["l_elbow"][0] + rotation @ delta, rotation)
            displaced = layer.vertices + layer.offsets({"l_biceps": 4.1, "l_triceps": 2.0, "l_brachialis": 1.5}, posed)
            self.assertEqual(layer.inverted_face_count(displaced), 0, degrees)

    def test_elbow_bend_does_not_change_unrelated_region_peaks(self):
        layer, _, _, regions, rest, _ = self.layer()
        bent = dict(rest)
        angle = np.deg2rad(-110)
        rotation = np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
        bent["l_elbow"] = (rest["l_elbow"][0], rotation)
        delta = rest["l_wrist"][0] - rest["l_elbow"][0]
        bent["l_wrist"] = (rest["l_elbow"][0] + rotation @ delta, rotation)
        sizes = {name: 1.0 for name in layer.muscles}
        base, moved = layer.offsets(sizes, rest), layer.offsets(sizes, bent)
        for region in ("r_upper_arm", "torso", "l_thigh", "r_thigh", "l_calf", "r_calf"):
            selected = regions[region] > 0
            peak = lambda offsets: np.max(np.linalg.norm(offsets[selected], axis=1)) * 100
            self.assertAlmostEqual(peak(moved), peak(base), delta=.01, msg=region)

    def test_unsafe_face_at_one_limb_does_not_attenuate_the_other_limb(self):
        layer, _, _, regions, _, _ = self.layer()
        safe = layer.offsets({"l_biceps": 1.0, "r_biceps": 1.0})
        unsafe = layer.offsets({"l_biceps": 8.0, "r_biceps": 1.0})
        right = regions["r_upper_arm"] > 0
        np.testing.assert_allclose(unsafe[right], safe[right], atol=1e-10)

    def test_biceps_and_triceps_paths_follow_elbow_flexion(self):
        layer, _, _, _, rest, _ = self.layer()
        biceps, triceps, peaks = [], [], []
        for degrees in np.linspace(0, 130, 14):
            posed = dict(rest)
            angle = np.deg2rad(-degrees)
            rotation = np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
            posed["l_elbow"] = (rest["l_elbow"][0], rotation)
            delta = rest["l_wrist"][0] - rest["l_elbow"][0]
            posed["l_wrist"] = (rest["l_elbow"][0] + rotation @ delta, rotation)
            lengths = layer.path_lengths(posed)
            biceps.append(lengths["l_biceps"])
            triceps.append(lengths["l_triceps"])
            peaks.append(np.max(np.linalg.norm(layer.offsets({"l_biceps": 1.0}, posed), axis=1)))
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(biceps, biceps[1:])))
        self.assertGreater(triceps[-1], triceps[0])
        self.assertGreaterEqual(min(peaks), peaks[0] - 1e-8)

    def test_arm_displacement_is_invariant_in_limb_frame_across_orientations(self):
        layer, vertices, faces, regions, landmarks, _ = self.layer()
        base = layer.offsets({"l_biceps": .6})
        selected = (regions["l_upper_arm"] > 0) | (regions["l_forearm"] > 0)
        center = landmarks["l_shoulder"][0]
        upper = regions["l_upper_arm"] > 0
        for degrees in (0, 45, 90):
            angle = np.deg2rad(degrees)
            rotation = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
            turned_vertices = vertices.copy()
            turned_vertices[selected] = center + (vertices[selected] - center) @ rotation.T
            turned_landmarks = dict(landmarks)
            for name in ("l_shoulder", "l_elbow", "l_wrist"):
                position, frame = landmarks[name]
                turned_landmarks[name] = (center + rotation @ (position-center), rotation @ frame)
            turned = bind(turned_vertices, faces, regions, turned_landmarks, self.recipe)
            moved = turned.offsets({"l_biceps": .6})
            np.testing.assert_allclose(moved[upper] @ rotation, base[upper], atol=2e-8)

    def test_recipe_paths_have_no_repeated_neighbours(self):
        layer, _, _, _, landmarks, _ = self.layer()
        for name, muscle in path_muscles(layer).items():
            points = layer._points(muscle.data, landmarks)
            for a, b in zip(points, points[1:]):
                self.assertGreater(np.linalg.norm(b-a), 1e-6, name)

    def test_neighbouring_muscle_fields_are_bounded_without_additive_inflation(self):
        layer, *_ = self.layer()
        combined = layer.offsets({"l_biceps": 1.0, "l_brachialis": 1.0})
        individual = max(np.max(np.linalg.norm(layer.offsets({"l_biceps": 1.0}), axis=1)),
                         np.max(np.linalg.norm(layer.offsets({"l_brachialis": 1.0}), axis=1)))
        self.assertLessEqual(float(np.max(np.linalg.norm(combined, axis=1))), 1.25 * individual)

    def test_muscle_belly_tapers_to_tendon_ends(self):
        layer, vertices, *_ = self.layer()
        field, _ = layer._field(layer.muscles["l_biceps"])
        points = layer._points(layer.muscles["l_biceps"].data, layer.landmarks_rest)
        for endpoint in (points[0], points[-1]):
            nearest = np.argmin(np.linalg.norm(vertices-endpoint, axis=1))
            self.assertLess(float(field[nearest]), 0.05)

    @unittest.skipUnless(__import__("os").environ.get("MHR_REPO") and __import__("os").environ.get("MHR_ASSETS"),
                         "set MHR_REPO and MHR_ASSETS")
    def test_mhr_fitted_elbow_sweep_has_no_inverted_faces(self):
        import os
        from tools.humanoid.mhr_body import MHRBody
        from tools.humanoid.character import Character
        from tools.humanoid.spec import load_spec
        body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        spec, _ = load_spec(ROOT / "recipes/people/commander-humanoid.json")
        character = Character(body, spec, self.recipe)
        character.muscle_sizes.update({"l_biceps": 4.1, "l_triceps": 2.0, "l_brachialis": 1.5})
        for degrees in np.linspace(0, 115, 24):
            parameters = {"l_elbow_bend": np.deg2rad(degrees)}
            moved = character.pose(parameters).vertices
            base_tri = body.pose(parameters, character.controls).vertices[body.faces]
            moved_tri = moved[body.faces]
            base_normals = np.cross(base_tri[:, 1]-base_tri[:, 0], base_tri[:, 2]-base_tri[:, 0])
            moved_normals = np.cross(moved_tri[:, 1]-moved_tri[:, 0], moved_tri[:, 2]-moved_tri[:, 0])
            bad = np.flatnonzero(np.einsum("ij,ij->i", base_normals, moved_normals) <= 0)
            self.assertEqual(len(bad), 0, (degrees, bad.tolist()))


    @unittest.skipUnless(__import__("os").environ.get("MHR_REPO") and __import__("os").environ.get("MHR_ASSETS"),
                         "set MHR_REPO and MHR_ASSETS")
    def test_mhr_paths_stay_inside_and_one_centimetre_is_normalized(self):
        import os
        from tools.humanoid.mhr_body import MHRBody
        body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        posed = body.pose({})
        marks = body.landmarks(posed)
        layer = bind(posed.vertices, body.faces, body.region_weights(), marks, self.recipe)
        triangles = posed.vertices[body.faces]

        def inside(point):
            a, b, c = (triangles[:, i] - point for i in range(3))
            la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
            numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
            denominator = la*lb*lc + (a*b).sum(1)*lc + (b*c).sum(1)*la + (c*a).sum(1)*lb
            return abs(np.arctan2(numerator, denominator).sum() / (2*np.pi)) > .5

        lengths = layer.path_lengths(marks)
        for name, muscle in path_muscles(layer).items():
            points = layer._points(muscle.data, marks)
            self.assertTrue(all(inside(point) for point in points), f"{name}: path attachment outside fitted skin")
            attachments = [muscle.data["origin"], *muscle.data.get("via", []), muscle.data["insertion"]]
            limb_bones = [item["bone"] for item in attachments if item["kind"] == "limb"]
            if len(limb_bones) == len(attachments) and all(bone == limb_bones[0] for bone in limb_bones):
                a, b = limb_bones[0]
                bone_length = np.linalg.norm(marks[b][0] - marks[a][0])
                self.assertLessEqual(lengths[name], bone_length, name)
        for name in layer.muscles:
            peak_cm = 100 * np.max(np.linalg.norm(layer.offsets({name: 1.0}), axis=1))
            self.assertGreaterEqual(peak_cm, .8, name)
            self.assertLessEqual(peak_cm, 1.2, name)

    @unittest.skipUnless(__import__("os").environ.get("MHR_REPO") and __import__("os").environ.get("MHR_ASSETS"),
                         "set MHR_REPO and MHR_ASSETS")
    def test_mhr_arm_insertions_and_neck_paths_follow_body_frame_anatomy(self):
        import os
        from tools.humanoid.mhr_body import MHRBody
        body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        posed = body.pose({})
        marks = body.landmarks(posed)
        layer = bind(posed.vertices, body.faces, body.region_weights(), marks, self.recipe)
        for side in ("l", "r"):
            elbow, wrist = (marks[side + "_" + name][0] for name in ("elbow", "wrist"))
            forearm_axis = wrist - elbow
            forearm_axis /= np.linalg.norm(forearm_axis)
            forearm_front = marks[side + "_elbow"][1] @ [0., 0., 1.]
            forearm_front -= forearm_axis * np.dot(forearm_front, forearm_axis)
            forearm_front /= np.linalg.norm(forearm_front)
            inner = np.cross(forearm_front, forearm_axis)
            if side == "r":
                inner *= -1
            biceps = layer._points(layer.muscles[side + "_biceps"].data, marks)[-1]
            self.assertLess(np.dot(biceps - (elbow + .22 * (wrist - elbow)), inner), 0, side)
        neck_weights = body.region_weights()["neck"]
        neck_skin = neck_weights > .1
        head_y = marks["head"][0][1]
        neck_y = marks["neck"][0][1]
        for side in ("l", "r"):
            scm = layer._points(layer.muscles[side + "_sternocleidomastoid"].data, marks)
            splenius = layer._points(layer.muscles[side + "_splenius_capitis"].data, marks)
            head = marks["head"][0]
            thorax = marks["thorax"][0]
            away = np.array([1. if side == "l" else -1., 0., 0.])
            for name, points in (("sternocleidomastoid", scm), ("splenius_capitis", splenius)):
                points = np.asarray(points)
                upper = points[0]
                self.assertGreater(upper[1] - neck_y, .6 * (head_y - neck_y), (side, name, upper))
                self.assertGreater(np.min(points @ away), 0, (side, name, points))
                for axis in (1, 2):
                    self.assertLess(np.min(points[:, axis]), np.max(posed.vertices[neck_skin, axis]))
                    self.assertGreater(np.max(points[:, axis]), np.min(posed.vertices[neck_skin, axis]))
                displacement = layer.offsets({side + "_" + name: 1.})
                peak_cm = 100 * np.max(np.linalg.norm(displacement[neck_skin], axis=1))
                self.assertGreaterEqual(peak_cm, .8, (side, name, peak_cm))
                self.assertLessEqual(peak_cm, 1.2, (side, name, peak_cm))
            self.assertGreater(np.dot(scm[0] - head, away), 0)
            self.assertLess(scm[0][1], head[1])
            self.assertLess(scm[0][2], head[2])
            self.assertLess(np.linalg.norm(scm[-1] - marks[side + "_clavicle"][0]), .15)
            self.assertLess(splenius[0][2], head[2])
            self.assertLess(np.linalg.norm(splenius[-1] - thorax), .3)
            mirror = "r" if side == "l" else "l"
            for name, points in (("sternocleidomastoid", scm), ("splenius_capitis", splenius)):
                points = np.asarray(points)
                opposite = layer._points(layer.muscles[mirror + "_" + name].data, marks)
                np.testing.assert_allclose(points * [-1, 1, 1], opposite, atol=1e-7)
                displacement = layer.offsets({side + "_" + name: 1.})
                for station_name, station in body.girth_stations(posed).items():
                    if station_name != "waist" and not station_name.startswith(("l_", "r_")):
                        continue
                    before = girth(posed.vertices, body.faces, station,
                                   body.region_weights()[station["region"]])
                    after = girth(posed.vertices + displacement, body.faces, station,
                                  body.region_weights()[station["region"]])
                    self.assertLess(abs(after - before), .01, (side, name, station_name))



if __name__ == "__main__":
    unittest.main()
