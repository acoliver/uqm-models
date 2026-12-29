"""Evaluate the packaged numeric oral model without loading research code."""

from pathlib import Path

import numpy as np


MOUTH_CENTER = np.array((0.0, 1554.0, 150.0), dtype=np.float64)


class Dental:
    def __init__(self, data=Path(__file__).with_name("assets") / "oral.npz"):
        with np.load(data, allow_pickle=False) as archive:
            model = {name: archive[name] for name in ("lower", "upper", "faces", "part", "label", "fields", "free")}
        self.lower = model["lower"]
        self.upper = model["upper"]
        self.faces = model["faces"].astype(np.int32)
        self.part = model["part"]
        self.label = model["label"]
        self.fields = model["fields"]
        self.free = model["free"].astype(np.int32)
        self._source_vertices = np.vstack((np.zeros((22477, 3)), self.lower * 10.0))
        self._source_vertices[19324:22477] = self.upper * 10.0
        visible = np.isin(self.part, (2, 3, 4, 5, 6, 7))
        self.faces = np.ascontiguousarray(self.faces[visible])
        self._face_parts = self.part[visible].copy()
        self._lower_assembly_ids = np.unique(model["faces"][np.isin(self.part, (4, 5, 6, 7))])
        self.tongue_vertex_ids = self.free
        self._hinge = np.array((0.0, 9.0, 37.0))
        self._origin, self._translation = self._place_arches()
        palette = {2: (151, 91, 87), 3: (226, 211, 177), 4: (145, 84, 80),
                   5: (219, 201, 166), 6: (166, 75, 80), 7: (119, 59, 62)}
        self._colors = np.asarray([palette[int(part)] for part in self._face_parts], dtype=np.uint8)

    def _place_arches(self):
        points = self._source_vertices.copy()
        central = np.isin(self.label[19324:22477], (6, 7, 8, 9))
        bottom = float(np.min(self.upper[central, 1] * 10.0))
        translation = MOUTH_CENTER.copy()
        translation[1] += -2.0 - bottom
        translation[2] -= float(np.max(self.upper[central, 2] * 10.0))
        points += translation
        return points, translation

    def pose(self, opening, tip, advance):
        values = np.asarray((opening, tip, advance), dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError("opening, tip, and advance must be finite values in [0, 1]")
        opening, tip, advance = map(float, values)
        vertices = self._origin.copy()
        lever = 82.0 - self._hinge[2]
        angle = np.arcsin(11.4 / lever) * opening
        lower = self._lower_assembly_ids
        pivot = self._translation + self._hinge
        delta = vertices[lower] - pivot
        c, s = np.cos(angle), np.sin(angle)
        vertices[lower, 1] = pivot[1] + delta[:, 1] * c - delta[:, 2] * s
        vertices[lower, 2] = pivot[2] + delta[:, 1] * s + delta[:, 2] * c
        if tip or advance:
            deformation = tip * self.fields[2] + advance * self.fields[3]
            dy, dz = deformation[:, 1] * 10.0, deformation[:, 2] * 10.0
            vertices[self.free, 1] += dy * c - dz * s
            vertices[self.free, 2] += dy * s + dz * c
        return np.ascontiguousarray(vertices), self.faces, self._colors
