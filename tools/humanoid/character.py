"""Join a body adapter, a completed character spec, and bound muscles."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import contact as contact_layer, pose as pose_solver
from .fit import fit
from .muscle import bind


@dataclass(frozen=True)
class CharacterPose:
    """A posed mesh in metres and its plain-data integration report."""
    vertices: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    report: dict


class Character:
    """Fit and pose one body through the shared humanoid layer interfaces.

    Building a character shapes the body and sizes its muscles to the spec in one fit (``fit``). The spec's
    ``muscle_sizes_cm`` and the optional ``muscle_sizes`` mapping, both in centimetres, stay as given.
    """

    def __init__(self, body, spec, muscle_table, muscle_sizes=None):
        self.body = body
        self.spec = spec
        given = {side + "_" + name: float(row["value"])
                 for name, row in spec.get("muscle_sizes_cm", {}).items() for side in ("l", "r")}
        given.update({name: float(value) for name, value in (muscle_sizes or {}).items()})
        fitted = fit(body, spec, muscle_table, bind, given)
        figure = self._figure = fitted.figure
        self.proportions, self.controls = figure.proportions, figure.controls
        self.identity = np.asarray(getattr(body, "identity", ()), dtype=float).tolist()
        self.muscles, self.muscle_sizes = figure.muscles, fitted.sizes
        self.rest_vertices = figure.vertices
        self._stations, self._girth_edges = figure.stations, figure.edges
        self.girths, self.breadths, self.trunk = fitted.girths, fitted.breadths, fitted.trunk
        self.bare_trunk, self.muscularity = fitted.bare_trunk, fitted.muscularity
        self.on_bounds, self.conflicts = fitted.on_bounds, fitted.conflicts
        self.body_fat, self.fat_cover = fitted.body_fat, fitted.fat_cover
        self._rest_crossings = {}
        _, self._face_labels = self._region_labels()
        self._rest_crossings = self._crossing_counts(self.rest_vertices, ())

    def _measure_breadths(self, vertices=None):
        vertices = self.rest_vertices + self.muscles.offsets(self.muscle_sizes) if vertices is None else vertices
        return self._figure.breadths(vertices)

    def _region_labels(self):
        weights = np.asarray(self.body.weights, dtype=float)
        names = list(self.body.joint_names)
        regions = self.body.region_weights()
        keys = list(regions)
        best = (weights.T @ np.stack([regions[key] for key in keys], axis=1)).argmax(axis=1)
        groups = {name: keys[index] for name, index in zip(names, best)}
        return contact_layer.regions(weights, names, groups, self.body.faces)

    @staticmethod
    def _pair_key(pair):
        return tuple(sorted(pair, key=str))

    def _crossing_counts(self, vertices, pairs):
        allowed = {self._pair_key(pair) for pair in pairs}
        crossings = {}
        for first, second in contact_layer.crossing_pairs(vertices, self.body.faces):
            faces = tuple(sorted((int(first), int(second))))
            regions = self._pair_key((self._face_labels[faces[0]], self._face_labels[faces[1]]))
            if not allowed or regions in allowed:
                crossings[faces] = regions
        return crossings

    @staticmethod
    def _new_crossings(crossings, rest):
        counts = Counter(regions for faces, regions in crossings.items() if faces not in rest)
        return {f"{first}|{second}": count
                for (first, second), count in sorted(counts.items(), key=lambda item: str(item[0]))}

    def solve(self, goal, contact=False, starts=4, steps=200, seed=0, base=None):
        """Solve a pose goal in centimetres and return its combined plain-data report."""
        free = pose_solver.body_parameters(goal)
        controls = dict(self.controls)
        rest_pose = self.body.pose({}, controls)
        rest_landmarks = self.body.landmarks(rest_pose)
        rest_offset = self.muscles.posed_offsets(
            self.muscle_sizes, rest_landmarks,
            lambda value: self.body.pose({}, controls, value).vertices)
        skin = None
        if any(term["type"] in pose_solver.SKIN_TERMS for term in goal["terms"]):
            skin = pose_solver.Skin(
                self.body.skin_function(free, controls=controls, rest_offset=rest_offset),
                self.body.faces, self.body.region_weights())
        result = pose_solver.solve(
            self.body.joint_function(free, controls=controls), goal, self.body.limits(),
            starts=starts, steps=steps, seed=seed, joint_names=self.body.joint_names,
            parameter_names=self.body.parameter_names, base=base, skin=skin)
        posed = self.pose(result["parameters"], contact=contact, pose_report=result)
        report = dict(posed.report)
        report.update({key: result[key] for key in ("name", "parameters", "loss", "start_losses")})
        return report

    def _skinned(self, parameters, muscle_limit=None):
        landmarks = self.body.landmarks(self.body.pose(parameters, self.controls))
        held = {} if muscle_limit is None else {"limit": muscle_limit}
        offset = self.muscles.posed_offsets(
            self.muscle_sizes, landmarks,
            lambda value: self.body.pose(parameters, self.controls, value).vertices, **held)
        return self.body.pose(parameters, self.controls, offset)

    def _new_pairs(self, rest, vertices):
        # The baseline is the body without muscles, so a crossing the muscles cause at rest still counts.
        pairs, _ = contact_layer.new_crossing_pairs(rest, vertices, self.body.faces, set(self._rest_crossings))
        return self._new_crossings({(a, b): self._pair_key((self._face_labels[a], self._face_labels[b]))
                                    for a, b in pairs}, {})

    def pose(self, parameters, contact=False, pose_report=None, muscle_limit=None):
        """Pose with centimetre solver parameters; ``contact`` bends the skin from rest and separates its creases."""
        posed = self._skinned(parameters, muscle_limit)
        rest = np.asarray(self._skinned({}, muscle_limit).vertices, dtype=float)
        new_before = self._new_pairs(rest, posed.vertices)
        contact_report = {"settled": True}
        vertices = posed.vertices
        if contact:
            path = {}

            def skin(fraction):
                if fraction not in path:
                    part = {name: fraction * value for name, value in parameters.items()}
                    path[fraction] = np.asarray(self._skinned(part, muscle_limit).vertices, dtype=float)
                return path[fraction]

            vertices, contact_report = contact_layer.resolve_bend(
                rest, skin, self.body.faces, np.ones(len(rest)), substeps=24)
        new_after = self._new_pairs(rest, vertices)
        reached = bool(pose_report.get("reached", True)) if pose_report else True
        report = {
            "measurements": {
                "segments": {name: value for name, value in self.proportions["fitted"].items()
                             if name != "stature"},
                "stature": self.proportions["fitted"].get("stature"),
                "unsupported": list(self.proportions["unsupported"]),
                "identity": self.identity,
                "girths": {name: dict(row) for name, row in self.girths.items()},
                "breadths": {name: dict(row) for name, row in self.breadths.items()},
                **{section: {name: dict(row) for name, row in rows.items()} for section, rows in self.trunk.items()},
                "bare_trunk": {name: dict(row) for name, row in self.bare_trunk.items()},
                "muscularity": self.muscularity,
                "body_fat_percent": self.body_fat,
                "fat_cover_cm": dict(self.fat_cover),
                "on_bounds": dict(self.on_bounds),
                "conflicts": list(self.conflicts),
                "unsupported_girths": sorted(name for name in self.spec.get("girths_cm", {})
                                             if not {name, "l_" + name, "r_" + name} & set(self._stations)),
            },
            "muscle_sizes_cm": dict(self.muscle_sizes),
            "pose": {
                "terms": list(pose_report.get("terms", [])) if pose_report else [],
                "reached": reached,
                "at_limit": list(pose_report.get("at_limit", [])) if pose_report else [],
            },
            "crossings": {"before_contact": new_before, "after_contact": new_after},
            "contact": dict(contact_report),
        }
        report["accepted"] = self._accepted(
            {"reached": reached}, report["contact"], new_after,
            needed=bool(contact))
        return CharacterPose(vertices, posed.positions, posed.rotations, report)

    @staticmethod
    def _accepted(pose_report, contact_report, crossings, needed=True):
        # Faces the skinned pose had already turned over are reported, but only the solver's own faults reject.
        sound = contact_report["settled"] and not any(
            contact_report.get(fault, 0) for fault in ("folded_faces", "solver_fault_faces"))
        return bool(pose_report.get("reached", False) and (sound or not needed)
                    and not any(count > 0 for count in crossings.values()))
