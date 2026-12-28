"""MHR as a body for the general humanoid layers.

Converts MHR's centimetres to metres, exposes dense skin weights and joint
frames, and adds a rest-space offset (muscle size and flex) before skinning so
the offset follows the skeleton. Torch and MHR load only when a body is built.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from .fit import ShapePart
from .measure import trunk_cut
from .muscle import girth

POSE_PARAMETERS = 204

# Spec segment: (start joint, end joint, MHR control). Lengths are between joint centres.
SEGMENTS = {
    "upper_arm": ("r_uparm", "r_lowarm", "scale_uparms"),
    "forearm": ("r_lowarm", "r_wrist", "scale_lowarms"),
    "thigh": ("r_upleg", "r_lowleg", "scale_uplegs"),
    "shank": ("r_lowleg", "r_foot", "scale_lowlegs"),
    "shoulder_spacing": ("r_uparm", "l_uparm", "scale_shoulder_width"),
}
# Landmark: (joint giving the position, joint giving the rotation).
# MHR has no scapula joint, so the scapula sits at the shoulder and turns with the clavicle.
LANDMARKS = {"pelvis": ("root", "root"), "lumbar": ("c_spine1", "c_spine1"), "thorax": ("c_spine3", "c_spine3"),
             "neck": ("c_neck", "c_neck"), "head": ("c_head", "c_head")}
for _side in ("l", "r"):
    for _name, _position, _rotation in (
            ("clavicle", "clavicle", "clavicle"), ("scapula", "uparm", "clavicle"), ("shoulder", "uparm", "uparm"),
            ("elbow", "lowarm", "lowarm"), ("wrist", "wrist", "wrist"), ("hip", "upleg", "upleg"),
            ("knee", "lowleg", "lowleg"), ("ankle", "foot", "foot"), ("ball", "ball", "ball")):
        LANDMARKS[f"{_side}_{_name}"] = (f"{_side}_{_position}", f"{_side}_{_rotation}")

# Skin region: joint-name stems. MHR skins limbs to twist helpers, so stems match those too.
LIMB_REGIONS = {
    "upper_arm": ("uparm",), "forearm": ("lowarm",),
    "hand": ("wrist", "thumb", "index", "middle", "ring", "pinky"),
    "thigh": ("upleg",), "calf": ("lowleg",),
    "foot": ("foot", "talocrural", "subtalar", "transversetarsal", "ball"),
}
AXIAL_REGIONS = {"torso": ("root", "c_spine", "l_clavicle", "r_clavicle"), "neck": ("c_neck",),
                 "head": ("c_head", "c_jaw")}

# Tape stations. Trunk: fraction of the way from the hip centre to the shoulder centre, cut level.
TRUNK_STATIONS = {"hips": 0.0, "waist": 0.40, "underbust": 0.60, "bust": 0.72, "chest": 0.75}
NECK_STATION = 0.7  # from neck to head joint; halfway cuts the shoulder slope on a short body
# Limb: (start landmark, end landmark, fraction, region), cut square to the bone.
LIMB_STATIONS = {
    "biceps": ("shoulder", "elbow", 0.6, "upper_arm"), "forearm": ("elbow", "wrist", 0.25, "forearm"),
    "wrist": ("elbow", "wrist", 0.97, "forearm"), "thigh": ("hip", "knee", 0.35, "thigh"),
    "calf": ("knee", "ankle", 0.3, "calf"), "ankle": ("knee", "ankle", 0.9, "calf"),
}
# Least region share a cut may pass through. The chest, bust and underbust cuts must stop at the arms;
# the wrist and ankle cuts run into skin that mostly belongs to the hand and foot.
STATION_WEIGHTS = {"chest": 0.5, "bust": 0.5, "underbust": 0.5, "wrist": 0.001, "ankle": 0.001}

# Girths set mostly by bone and trunk shape, so the identity may move for them; muscles make the others.
# Each part of the identity answers only what it shapes: body shapes barely move the neck, and forcing
# them to reach a neck or wrist target distorts the trunk.
IDENTITY_PARTS = {"body": (slice(0, 20), ("waist", "hips", "ankle", "underbust", "bust", "chest")),
                  "head": (slice(20, 40), ("neck",)),
                  "hands": (slice(40, 45), ("wrist",))}
# Breadths that are the trunk's own; a reach belongs to the deltoid.
IDENTITY_BREADTHS = ("back_width", "chest_depth")
# Heights as fractions from hip to shoulder joints. Girths leave the trunk free to lean forward and to trade
# width for depth; these do not.
TRUNK_WIDTH = {"lower_belly": 0.15, "belly": 0.30, "waist": 0.40, "ribs": 0.55}
TRUNK_DEPTH = {"waist": 0.40, "chest": 0.80}
TRUNK_FRONT = {**TRUNK_WIDTH, **TRUNK_DEPTH}
MIDLINE_REACH = 0.015  # metres to each side of the midline where trunk depth is read
IDENTITY_LIMIT = 3.0
IDENTITY_PRIOR_SD = 1 / 0.7

STATURE_CONTROL = "scale_spine_length"
# The spine raises shoulders and head together, the neck only the head, so the pair sets stature and shoulder height.
SHOULDER_HEIGHT_CONTROL = "scale_neck_length"
CONTROL_LIMIT = 2.0
# Daily-task wrist range in degrees, Ryu et al. (docs/humanoid-research.md). MHR ships wider limits.
# Positive rz is flexion and positive ry is radial deviation on both hands.
WRIST_RANGE = {"wrist_rz": (-60.0, 54.0), "wrist_ry": (-40.0, 17.0)}


@dataclass(frozen=True)
class PosedBody:
    vertices: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray


def solve_controls(measure, target, low, high, iterations=4, step=0.05):
    """Bounded Gauss-Newton solve for controls whose measurements reach target."""
    x = np.zeros(len(target))
    for _ in range(iterations):
        here = np.asarray(measure(x), dtype=float)
        jacobian = np.column_stack([
            (np.asarray(measure(x + step * unit), dtype=float) - here) / step for unit in np.eye(len(x))
        ])
        x = x + lsq_linear(jacobian, target - here, bounds=(low - x - 1e-9, high - x + 1e-9)).x
    return np.clip(x, low, high)


def _matrices(quaternions):
    x, y, z, w = (quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)).T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def joint_region(name):
    """Skin region for an MHR joint, or None when the joint belongs to none."""
    for region, stems in AXIAL_REGIONS.items():
        if name.startswith(stems):
            return region
    if name[:2] in ("l_", "r_"):
        for region, stems in LIMB_REGIONS.items():
            if name[2:].startswith(stems):
                return name[:2] + region
    return None


class MHRBody:
    def __init__(self, repo, assets, identity=None):
        sys.path.insert(0, str(Path(repo).resolve()))
        import torch
        from mhr import MHR

        self._torch = torch
        # Small tensors: on a loaded machine extra threads made a step over 20 times slower.
        torch.set_num_threads(1)
        self.model = MHR.from_files(folder=str(assets), device=torch.device("cpu"), lod=1,
                                    wants_pose_correctives=True)
        character = self.model.character_torch
        self.joint_names = list(character.skeleton.joint_names)
        self.parameter_names = list(character.parameter_transform.parameter_names)[:POSE_PARAMETERS]
        self.faces = self.model.faces.numpy().astype(np.int64)
        skin = character.linear_blend_skinning
        self.weights = np.zeros((skin.num_vertices, len(self.joint_names)))
        rows = np.arange(skin.num_vertices)[:, None]
        np.add.at(self.weights, (rows, skin.skin_indices.numpy()), skin.skin_weights.numpy())
        self.assets = Path(assets)
        self.identity = np.zeros(self.model.get_num_identity_blendshapes())
        if identity is not None:
            self.identity[:] = identity
        self._rest_rotations = None
        self._regions = None

    def _parameters(self, *groups):
        values = self._torch.zeros(1, POSE_PARAMETERS)
        for group in groups:
            for name, value in (group or {}).items():
                if name not in self.parameter_names:
                    raise KeyError(f"unknown MHR parameter: {name}")
                values[0, self.parameter_names.index(name)] = float(value)
        return values

    def _coefficients(self):
        return self._torch.tensor(self.identity[None], dtype=self._torch.float32)

    def native_vertices(self, pose, controls=None):
        """Vertices in metres straight from MHR's own forward pass."""
        with self._torch.no_grad():
            vertices, _ = self.model(self._coefficients(), self._parameters(controls, pose), None)
        return vertices[0].numpy().astype(float) / 100

    def pose(self, pose, controls=None, rest_offset=None):
        """Pose the body. rest_offset is in metres, in MHR's rest frame."""
        torch, character = self._torch, self.model.character_torch
        with torch.no_grad():
            parameters = self._parameters(controls, pose)
            face = torch.zeros(1, self.model.get_num_face_expression_blendshapes())
            rest = character.blend_shape.forward(torch.cat([self._coefficients(), face], dim=1))
            padding = torch.zeros(1, self.identity.size + face.shape[1])
            joints = character.model_parameters_to_joint_parameters(torch.cat([parameters, padding], dim=1))
            state = character.joint_parameters_to_skeleton_state(joints)
            rest = rest + self.model.pose_correctives_model.forward(joint_parameters=joints)
            if rest_offset is not None:
                rest = rest + torch.tensor(np.asarray(rest_offset)[None] * 100, dtype=rest.dtype)
            vertices = character.skin_points(skel_state=state, rest_vertex_positions=rest)
        state = state[0].numpy().astype(float)
        return PosedBody(vertices[0].numpy().astype(float) / 100, state[:, :3] / 100, _matrices(state[:, 3:7]))

    def joint_function(self, free, pose=None, controls=None):
        """Differentiable map from free pose parameters to joint positions in cm, for the pose solver."""
        torch, character = self._torch, self.model.character_torch
        base = self._parameters(controls, pose)
        column = torch.tensor([self.parameter_names.index(name) for name in free])
        row = torch.zeros(len(free), dtype=torch.long)
        padding = torch.zeros(1, self.identity.size + self.model.get_num_face_expression_blendshapes())

        def positions(x):
            parameters = torch.cat([base.index_put((row, column), x), padding], dim=1)
            joints = character.model_parameters_to_joint_parameters(parameters)
            return character.joint_parameters_to_skeleton_state(joints)[0, :, :3]

        return positions

    def skin_function(self, free, pose=None, controls=None, rest_offset=None):
        """Differentiable map from free pose parameters to skin vertices in cm. rest_offset is in metres."""
        torch, character = self._torch, self.model.character_torch
        base = self._parameters(controls, pose)
        column = torch.tensor([self.parameter_names.index(name) for name in free])
        row = torch.zeros(len(free), dtype=torch.long)
        face = torch.zeros(1, self.model.get_num_face_expression_blendshapes())
        padding = torch.zeros(1, self.identity.size + face.shape[1])
        with torch.no_grad():
            rest = character.blend_shape.forward(torch.cat([self._coefficients(), face], dim=1))
            if rest_offset is not None:
                rest = rest + torch.tensor(np.asarray(rest_offset)[None] * 100, dtype=rest.dtype)

        def vertices(x):
            parameters = torch.cat([base.index_put((row, column), x), padding], dim=1)
            joints = character.model_parameters_to_joint_parameters(parameters)
            # Correctives move skin far less than the joints do, so their gradient is left out for speed.
            with torch.no_grad():
                corrective = self.model.pose_correctives_model.forward(joint_parameters=joints)
            state = character.joint_parameters_to_skeleton_state(joints)
            return character.skin_points(skel_state=state, rest_vertex_positions=rest + corrective)[0]

        return vertices

    def limits(self):
        """Radian bounds by parameter: MHR's own, narrowed to the human range at the wrists."""
        rig = np.load(self.assets / "rig.npz")
        bounds = {}

        def narrow(name, low, high):
            old = bounds.get(name, (-np.inf, np.inf))
            bounds[name] = (max(old[0], float(low)), min(old[1], float(high)))

        for index, low, high in zip(rig["limit_parameter_index"], rig["limit_min"], rig["limit_max"]):
            if index < len(self.parameter_names):
                narrow(self.parameter_names[int(index)], low, high)
        for side in "lr":
            for name, degrees in WRIST_RANGE.items():
                narrow(f"{side}_{name}", *np.radians(degrees))
        return bounds

    def landmarks(self, posed):
        """Anatomical frames by name: position in metres and rotation from the rest pose.

        Every frame is body-aligned at rest (x to the character's left, y up,
        z forward), so attachment offsets do not depend on MHR's bone axes.
        """
        # Identity and proportions leave the rest rotations alone, so one rest pose serves every call.
        if self._rest_rotations is None:
            self._rest_rotations = self.pose({}).rotations
        rest = self._rest_rotations
        index = self.joint_names.index
        return {name: (posed.positions[index(at)], posed.rotations[index(turn)] @ rest[index(turn)].T)
                for name, (at, turn) in LANDMARKS.items()}

    def region_weights(self):
        """Per-vertex share of each anatomical skin region; shares sum to one."""
        if self._regions is not None:
            return self._regions
        regions = {}
        for column, name in zip(self.weights.T, self.joint_names):
            if not column.any():
                continue
            region = joint_region(name)
            if region is None:
                raise ValueError(f"joint carries skin but has no region: {name}")
            regions[region] = regions.get(region, 0) + column
        self._regions = regions
        return regions

    def girth_stations(self, posed):
        """Tape-measure planes by spec girth name, in metres; limb stations carry an l_ or r_ prefix."""
        at = {name: position for name, (position, _) in self.landmarks(posed).items()}
        hips = (at["l_hip"] + at["r_hip"]) / 2
        shoulders = (at["l_shoulder"] + at["r_shoulder"]) / 2

        def station(name, center, normal, region):
            return {"center": center, "normal": normal, "region": region,
                    "minimum_weight": STATION_WEIGHTS.get(name, 0.05)}

        stations = {name: station(name, hips + fraction * (shoulders - hips), np.array([0.0, 1.0, 0.0]), "torso")
                    for name, fraction in TRUNK_STATIONS.items()}
        stations["neck"] = station("neck", at["neck"] + NECK_STATION * (at["head"] - at["neck"]),
                                   at["head"] - at["neck"], "neck")
        for side in ("l_", "r_"):
            for name, (start, end, fraction, region) in LIMB_STATIONS.items():
                bone = at[side + end] - at[side + start]
                stations[side + name] = station(name, at[side + start] + fraction * bone, bone, side + region)
        return stations

    def _trunk_cuts(self, posed, heights):
        """Level cuts through the trunk without the arms, by height name."""
        torso = self.region_weights()["torso"]
        patch = self.faces[(torso[self.faces] > 0.5).any(axis=1)]
        edges = np.concatenate((patch[:, [0, 1]], patch[:, [1, 2]], patch[:, [2, 0]]))
        landmarks = self.landmarks(posed)
        return {name: trunk_cut(posed.vertices, edges, torso, landmarks, fraction)
                for name, fraction in heights.items()}

    def trunk_front(self, posed):
        """How far the front of the trunk lies ahead of its front at hip height, in centimetres, by height name."""
        cuts = self._trunk_cuts(posed, {"hips": 0.0, **TRUNK_FRONT})
        hip_front = cuts.pop("hips")[:, 2].max()
        return {name: float(100 * (cut[:, 2].max() - hip_front)) for name, cut in cuts.items()}

    def trunk_width(self, posed):
        """How wide the trunk is without the arms, in centimetres, by height name."""
        return {name: float(100 * np.ptp(cut[:, 0])) for name, cut in self._trunk_cuts(posed, TRUNK_WIDTH).items()}

    def trunk_depth(self, posed):
        """How deep the trunk is near its midline, from front to back, in centimetres, by height name."""
        landmarks = self.landmarks(posed)
        middle = (landmarks["l_hip"][0][0] + landmarks["r_hip"][0][0]) / 2
        return {name: float(100 * np.ptp(cut[np.abs(cut[:, 0] - middle) < MIDLINE_REACH, 2]))
                for name, cut in self._trunk_cuts(posed, TRUNK_DEPTH).items()}

    def shape_space(self, spec, controls, held=None):
        """Put the identity at its start for a spec and return the parts that a fit may move.

        The head shapes only slim a neck, because neck muscle thickens it. They start from the spec's face,
        and a neck that needs slimming departs from that face as little as it can. ``held`` is an identity that is
        already fitted: only its head may still move.
        """
        self.identity[:] = 0 if held is None else held
        if "head_shapes" in spec:
            self.identity[IDENTITY_PARTS["head"][0]] = spec["head_shapes"]["values"]
        labels = ["body", "hands"] if held is None else []
        neck = spec.get("girths_cm", {}).get("neck")
        if neck:
            posed = self.pose({}, controls)
            here = girth(posed.vertices, self.faces, self.girth_stations(posed)["neck"], self.region_weights()["neck"])
            if here > neck["value"]:
                labels.append("head")

        def answers(label, girths):
            def answer(section, name):
                if section == "girths":
                    return name in girths
                if label != "body":
                    return False
                return name in IDENTITY_BREADTHS if section == "breadths" else True
            return answer

        parts = []
        for label in labels:
            part, girths = IDENTITY_PARTS[label]
            indices = np.arange(len(self.identity))[part]
            parts.append(ShapePart(indices, self.identity[indices].copy(), IDENTITY_LIMIT, IDENTITY_PRIOR_SD,
                                   answers(label, girths)))
        return parts

    def fit_proportions(self, spec):
        """Set segment lengths and stature from a completed spec, reporting every residual."""
        segments = spec["segments_cm"]
        names = [name for name in SEGMENTS if name in segments]
        controls = [SEGMENTS[name][2] for name in names] + [STATURE_CONTROL]
        heights = ["shoulder_height"] if "shoulder_height" in segments else []
        controls += [SHOULDER_HEIGHT_CONTROL] * len(heights)
        target = np.array([segments[name]["value"] for name in names] + [spec["stature_cm"]["value"]]
                          + [segments[name]["value"] for name in heights], dtype=float)

        def measure(x):
            posed = self.pose({}, dict(zip(controls, x)))
            at = lambda joint: posed.positions[self.joint_names.index(joint)]
            lengths = [np.linalg.norm(at(SEGMENTS[n][1]) - at(SEGMENTS[n][0])) for n in names]
            shoulder = (at("l_uparm")[1] + at("r_uparm")[1]) / 2 - posed.vertices[:, 1].min()
            return 100 * np.array(lengths + [np.ptp(posed.vertices[:, 1])] + [shoulder] * len(heights))

        limit = np.full(len(controls), CONTROL_LIMIT)
        x = solve_controls(measure, target, -limit, limit)
        achieved = measure(x)
        return {
            "controls": dict(zip(controls, x.tolist())),
            "fitted": {name: {"target_cm": float(want), "achieved_cm": float(got), "residual_cm": float(got - want)}
                       for name, want, got in zip(names + ["stature"] + heights, target, achieved)},
            "unsupported": sorted(set(segments) - set(SEGMENTS) - set(heights)),
        }
