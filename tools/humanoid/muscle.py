"""Body-independent muscles as region-limited rest-space displacements.

Neck and limb muscles are paths between attachments. Trunk and deltoid muscles
are outlines on the skin, drawn in a chart made from body landmarks:

* ``trunk``: points are [t, v]. t runs round the trunk from the front midline (0)
  to the back midline (1); v runs from hip height (0) to shoulder height (1).
* ``upper_arm``: points are [degrees, f]. Degrees run round the arm (0 front,
  90 outward, 180 back); f runs from the shoulder joint (0) to the elbow (1).

A third point entry names the border of the edge that starts there: ``soft`` (an
origin on bone, which fades) or ``lower`` and ``medial``, which set their own width.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull, cKDTree


LIMB_REGIONS = {"upper_arm", "forearm", "thigh", "calf"}


@dataclass(frozen=True)
class _Muscle:
    data: dict
    rest_length: float
    region: str
    # Every skin region that changes with this muscle's size, including through muscles that follow it.
    regions: tuple


LIMB_STATIONS = {"biceps", "upper_arm", "forearm", "thigh", "calf", "hip", "deltoid"}
LIMB_BONES = {"upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist"),
              "thigh": ("hip", "knee"), "calf": ("knee", "ankle")}


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3 - 2 * value)


class _Neighbourhoods:
    """The skin within a distance of each vertex, to filter fields independently of mesh density."""

    def __init__(self, owner, other, distance, count, areas):
        self.owner, self.other, self.distance, self.count, self.areas = owner, other, distance, count, areas
        self.starts = np.searchsorted(owner, np.arange(count))

    @classmethod
    def build(cls, vertices, normals, areas, radius):
        found = cKDTree(vertices).query_ball_point(vertices, radius, return_sorted=False)
        owner = np.repeat(np.arange(len(vertices)), [len(row) for row in found])
        other = np.concatenate([np.asarray(row, dtype=np.int64) for row in found])
        # Skin across a fold (armpit, neck) is close in space but faces another way.
        keep = (np.einsum("ij,ij->i", normals[owner], normals[other]) > 0) | (owner == other)
        owner, other = owner[keep], other[keep]
        return cls(owner, other, np.linalg.norm(vertices[owner] - vertices[other], axis=1), len(vertices), areas)

    def within(self, radius):
        keep = (self.distance <= radius) | (self.owner == self.other)
        return _Neighbourhoods(self.owner[keep], self.other[keep], self.distance[keep], self.count, self.areas)

    def mean_filter(self, sigma):
        """A Gaussian mean over the skin, as a sparse matrix."""
        near = self.within(2 * sigma)
        weight = np.exp(-.5 * (near.distance / sigma) ** 2) * self.areas[near.other]
        matrix = csr_matrix((weight, (near.owner, near.other)), shape=(self.count, self.count))
        total = np.asarray(matrix.sum(axis=1)).ravel()
        return csr_matrix(matrix.multiply(1 / np.maximum(total, 1e-30)[:, None]))


class _GrooveLines:
    """Straight runs of skin through each vertex, split into its two sides, to find narrow valleys.

    A disc-shaped closing misses the depth of a valley whose rims keep rising or
    fade along it, so each line is searched by itself.
    """

    def __init__(self, near, vertices, normals, half_width, directions=8):
        # Directions start from body up, so mirrored skin gets mirrored lines.
        up = np.where(np.abs(normals[:, 1:2]) < .9, [0., 1., 0.], [0., 0., 1.])
        first = up - np.einsum("ij,ij->i", up, normals)[:, None] * normals
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        second = np.cross(normals, first)
        step = vertices[near.other] - vertices[near.owner]
        u = np.einsum("ij,ij->i", step, first[near.owner])
        w = np.einsum("ij,ij->i", step, second[near.owner])
        own = near.owner == near.other
        self.lines = []
        for angle in np.arange(directions) * np.pi / directions:
            along = u * np.cos(angle) + w * np.sin(angle)
            on_line = np.abs(w * np.cos(angle) - u * np.sin(angle)) <= half_width
            sides = []
            for sign in (1, -1):
                keep = own | (on_line & (sign * along > 0))
                sides.append((near.other[keep], np.searchsorted(near.owner[keep], np.arange(near.count))))
            self.lines.append(sides)

    def rim(self, values):
        """The highest level that stands on both sides of each vertex along one line."""
        rim = values.copy()
        for sides in self.lines:
            ahead, behind = (np.maximum.reduceat(values[other], starts) for other, starts in sides)
            np.maximum(rim, np.minimum(ahead, behind), out=rim)
        return rim


class _TrunkChart:
    """Round-and-up coordinates on the trunk, in metres, mirrored left to right."""

    def __init__(self, vertices, torso, marks):
        self.hip = (marks["l_hip"][1] + marks["r_hip"][1]) / 2
        self.height = (marks["l_shoulder"][1] + marks["r_shoulder"][1]) / 2 - self.hip
        middle_x = (marks["l_hip"][0] + marks["r_hip"][0]) / 2
        x = vertices[:, 0] - middle_x
        # The axis runs midway between the front and back skin near the midline.
        middle = (np.abs(x) < .12 * abs(marks["l_shoulder"][0] - middle_x)) & (torso > .5)
        edges = self.hip + self.height * np.linspace(-.1, 1.3, 21)
        heights, depths = [], []
        for low, high in zip(edges, edges[1:]):
            z = vertices[middle & (vertices[:, 1] >= low) & (vertices[:, 1] < high), 2]
            if len(z):
                heights.append((low + high) / 2)
                depths.append((z.min() + z.max()) / 2)
        depths = np.convolve(np.pad(depths, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        depth = vertices[:, 2] - np.interp(vertices[:, 1], heights, depths)
        band = ((torso > .9) & (vertices[:, 1] > self.hip + .35 * self.height)
                & (vertices[:, 1] < self.hip + .8 * self.height))
        self.radius = float(np.median(np.hypot(x[band], depth[band])))
        self.x = x
        self.distance = np.hypot(x, depth)
        self.points = np.c_[np.abs(np.arctan2(x, depth)) * self.radius, vertices[:, 1]]

    def outline(self, point):
        around, up = point
        return np.array([around * np.pi * self.radius, self.hip + up * self.height])


class _LimbChart:
    """Round-and-along coordinates on one limb bone, in metres."""

    def __init__(self, vertices, share, landmarks, side, bone):
        start, rotation = landmarks[side + "_" + bone[0]]
        start = np.asarray(start, float)
        end = np.asarray(landmarks[side + "_" + bone[1]][0], float)
        self.length = float(np.linalg.norm(end - start))
        axis = (end - start) / self.length
        front = np.asarray(rotation, float) @ [0., 0., 1.]
        front -= axis * np.dot(front, axis)
        front /= np.linalg.norm(front)
        outward = np.cross(front, axis) * (1 if side == "l" else -1)
        offset = vertices - start
        along = offset @ axis
        radial = offset - along[:, None] * axis
        self.distance = np.linalg.norm(radial, axis=1)
        arm = (share > .7) & (along > .3 * self.length) & (along < .7 * self.length)
        self.radius = float(np.median(self.distance[arm]))
        # The seam runs down the inner side of the limb, so no outline may cross it.
        angle = (np.degrees(np.arctan2(radial @ outward, radial @ front)) + 90) % 360 - 90
        self.points = np.c_[np.radians(angle) * self.radius, along]

    def outline(self, point):
        degrees, fraction = point
        return np.array([np.radians(degrees) * self.radius, fraction * self.length])


def _edge_distances(points, polygon):
    """Distance from each point to each polygon edge, and whether the point is inside."""
    distances = np.empty((len(polygon), len(points)))
    inside = np.zeros(len(points), dtype=bool)
    for i, (a, b) in enumerate(zip(polygon, np.roll(polygon, -1, axis=0))):
        edge = b - a
        t = np.clip((points - a) @ edge / max(edge @ edge, 1e-12), 0, 1)
        distances[i] = np.linalg.norm(points - a - t[:, None] * edge, axis=1)
        if a[1] != b[1]:
            crosses = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
            inside ^= crosses & (points[:, 0] < a[0] + (points[:, 1] - a[1]) * edge[0] / edge[1])
    return distances, inside


def _rise(distance, border, soft=False):
    """0 on the outline, 1 one border inside.

    A defined edge has a sharp foot and a round shoulder, so neighbours meet in a
    crease. A soft edge also leaves the skin tangentially.
    """
    x = np.clip(distance / border, 0, 1)
    return _smoothstep(x) if soft else 1 - (1 - x) ** 2


class BoundMuscles:
    def __init__(self, vertices, faces, region_weights, landmarks_rest, table):
        self.vertices = np.asarray(vertices, dtype=float).copy()
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("vertices and faces must be Nx3 and Mx3 arrays")
        self.region_weights = {k: np.asarray(v, dtype=float) for k, v in region_weights.items()}
        if any(w.shape != (len(self.vertices),) for w in self.region_weights.values()):
            raise ValueError("each region weight must have one value per vertex")
        self.landmarks_rest = landmarks_rest
        self.stature_scale = float(np.ptp(self.vertices[:, 1]) / table["reference_stature_m"])
        self.muscles = {}
        for source in table["muscles"]:
            template = copy.deepcopy(source)
            template["rest_radius"] *= self.stature_scale
            copies = [template]
            if template.get("side") == "bilateral":
                copies = []
                for prefix in ("l", "r"):
                    data = copy.deepcopy(template)
                    data["name"] = prefix + "_" + template["name"]
                    data["region"] = prefix + "_" + data["region"] if data["region"] in LIMB_REGIONS else data["region"]
                    data["stations"] = [prefix + "_" + x if x in LIMB_STATIONS else x for x in data["stations"]]
                    attachments = [data["origin"], *data.get("via", []), data["insertion"]]
                    for attachment in attachments:
                        if attachment["kind"] == "limb":
                            attachment["bone"] = [self._side_name(x, prefix) for x in attachment["bone"]]
                        elif attachment.get("landmark") in {"clavicle", "scapula", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ball"}:
                            attachment["landmark"] = self._side_name(attachment["landmark"], prefix)
                    if prefix == "r":
                        for attachment in attachments:
                            if attachment["kind"] == "torso":
                                attachment["direction"][0] *= -1
                            elif attachment["kind"] == "landmark":
                                attachment["offset_reference_m"][0] *= -1
                    copies.append(data)
            for data in copies:
                region = data["region"]
                if region not in self.region_weights:
                    raise KeyError(f"missing skin region {region!r}")
                for attachment in [data["origin"], *data.get("via", []), data["insertion"]]:
                    try:
                        self._resolve_attachment(attachment, region, landmarks_rest)
                    except ValueError as error:
                        raise ValueError(f"{data['name']} attachment {attachment}: {error}") from error
                points = self._points(data, landmarks_rest)
                length = self._length(points)
                self.muscles[data["name"]] = _Muscle(data, length, region, (region,))
        self._edges = np.unique(np.sort(np.concatenate((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]])), axis=1), axis=0)
        degree = np.bincount(self._edges.ravel(), minlength=len(self.vertices))
        self._neighbour_offsets = np.r_[0, np.cumsum(degree)]
        self._neighbours = np.empty(int(degree.sum()), dtype=np.int64)
        cursor = self._neighbour_offsets[:-1].copy()
        for a, b in self._edges:
            self._neighbours[cursor[a]] = b; cursor[a] += 1
            self._neighbours[cursor[b]] = a; cursor[b] += 1
        self._rest_normals = self._normals()
        self._bound_fields = {name: self._calculate_field(muscle, landmarks_rest) for name, muscle in self.muscles.items()}
        self._cover = None
        self._follows = {}
        self._domain = np.empty(0, dtype=np.int64)
        if table.get("outline_muscles"):
            self._bind_outlines(table)

    def cover(self, thickness_cm):
        """Lay fat of a thickness by region over the muscles: it spreads their growth over that distance."""
        reach = np.zeros(len(self.vertices))
        for name, weight in self.region_weights.items():
            region = name[2:] if name[:2] in ("l_", "r_") else name
            reach += weight * thickness_cm.get(region, 0.) / 100
        skin = np.flatnonzero(reach > 1e-4)
        if not len(skin):
            self._cover = None
            return
        found = cKDTree(self.vertices).query_ball_point(self.vertices[skin], 2 * reach[skin], return_sorted=False)
        owner = np.repeat(np.arange(len(skin)), [len(row) for row in found])
        other = np.concatenate([np.asarray(row, dtype=np.int64) for row in found])
        # Skin across a fold is close in space but faces another way.
        normals = self._rest_normals
        keep = (np.einsum("ij,ij->i", normals[skin[owner]], normals[other]) > 0) | (skin[owner] == other)
        owner, other = owner[keep], other[keep]
        areas = np.zeros(len(self.vertices))
        a, b, c = (self.vertices[self.faces[:, corner]] for corner in range(3))
        for corner in range(3):
            np.add.at(areas, self.faces[:, corner], np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6)
        distance = np.linalg.norm(self.vertices[skin[owner]] - self.vertices[other], axis=1)
        weight = np.exp(-.5 * (distance / reach[skin[owner]]) ** 2) * areas[other]
        spread = csr_matrix((weight, (owner, other)), shape=(len(skin), len(self.vertices)))
        total = np.asarray(spread.sum(axis=1)).ravel()
        self._cover = skin, csr_matrix(spread.multiply(1 / np.maximum(total, 1e-30)[:, None]))

    def _outline_copies(self, table):
        for source in table["outline_muscles"]:
            for side in ("l", "r"):
                data = copy.deepcopy(source)
                data["name"] = side + "_" + source["name"]
                if data["region"] in LIMB_REGIONS:
                    data["region"] = side + "_" + data["region"]
                data["regions"] = [side + "_" + name if name in LIMB_REGIONS else name for name in source["regions"]]
                data["stations"] = [side + "_" + name if name in LIMB_STATIONS else name for name in source["stations"]]
                attachments = ([data["origin"], *data.get("via", []), data["insertion"]]
                               if "origin" in data else [])
                for attachment in attachments:
                    if attachment["kind"] == "limb":
                        attachment["bone"] = [self._side_name(name, side) for name in attachment["bone"]]
                    elif attachment.get("landmark") in {"clavicle", "scapula", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "ball"}:
                        attachment["landmark"] = self._side_name(attachment["landmark"], side)
                for name in data["regions"]:
                    if name not in self.region_weights and name != "neck":
                        raise KeyError(f"missing skin region {name!r}")
                yield side, data

    def _bind_outlines(self, table):
        """Turn every outline into a rest field with a peak of one."""
        count = len(self.vertices)
        muscles = list(self._outline_copies(table))
        for _, data in muscles:
            if "origin" in data:
                for attachment in [data["origin"], *data.get("via", []), data["insertion"]]:
                    self._resolve_attachment(attachment, data["region"], self.landmarks_rest)
        share = {data["name"]: sum(self.region_weights.get(name, np.zeros(count)) for name in data["regions"])
                 for _, data in muscles}
        domain = self._domain = np.flatnonzero(np.max(list(share.values()), axis=0) > .01)
        scale = self.stature_scale / 100
        areas = np.zeros(count)
        tri = self.vertices[self.faces]
        face_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 6
        for corner in range(3):
            np.add.at(areas, self.faces[:, corner], face_area)
        widest = max(table["groove_reach_cm"], 2 * table["share_smoothing_cm"], 2 * table["normal_smoothing_cm"],
                     *(2 * data["round_cm"] for _, data in muscles)) * scale
        near = _Neighbourhoods.build(self.vertices[domain], self._rest_normals[domain], areas[domain], widest)

        normals = near.mean_filter(table["normal_smoothing_cm"] * scale) @ self._rest_normals[domain]
        self._outline_normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        self._smoothing = near.mean_filter(table["thickness_smoothing_cm"] * scale)

        # Charts use body axes, so a turned body binds the same way.
        body_frame = np.asarray(self.landmarks_rest["pelvis"][1], float)
        upright = self.vertices @ body_frame
        marks = {name: np.asarray(position, float) @ body_frame
                 for name, (position, _) in self.landmarks_rest.items()}
        self._groove_depth = table["groove_depth_cm"] * scale
        self._grooves = _GrooveLines(near.within(table["groove_reach_cm"] * scale), upright[domain],
                                     self._outline_normals @ body_frame, table["groove_line_cm"] * scale / 2)
        torso = sum(self.region_weights.get(name, np.zeros(count)) for name in ("torso", "neck"))
        trunk = _TrunkChart(upright, torso, marks)
        used = {data["chart"] for _, data in muscles} & set(LIMB_BONES)
        charts = {(side, name): _LimbChart(self.vertices, self.region_weights[f"{side}_{name}"], self.landmarks_rest,
                                           side, LIMB_BONES[name]) for side in ("l", "r") for name in used}

        # Skin weights are noisy round the armpit, which would leave ragged outlines.
        share_filter = near.mean_filter(table["share_smoothing_cm"] * scale)
        shapes = {}
        for side, data in muscles:
            # A thick muscle that stops within a short band of skin creases the armpit at rest.
            gate = _smoothstep((share_filter @ share[data["name"]][domain] - .35) / .65)
            if data["chart"] == "trunk":
                chart = trunk
                gate = gate * ((trunk.x[domain] >= -1e-9) if side == "l" else (trunk.x[domain] <= 1e-9))
                # Between the legs the skin is so near the trunk axis that its angle means nothing.
                thigh = self.region_weights.get(side + "_thigh", np.zeros(count))[domain]
                gate = gate * (1 - thigh * (1 - _smoothstep((trunk.distance[domain] / trunk.radius - .35) / .25)))
            else:
                chart = charts[side, data["chart"]]
                # Skin beyond the bone's ends lines up with its chart too, but lies far from the bone.
                gate = gate * (1 - _smoothstep((chart.distance[domain] - 1.7 * chart.radius) / (.5 * chart.radius)))
            covered = np.flatnonzero(gate > 0)
            pieces = []
            signed = np.full(len(domain), -1.)
            signed[covered] = -np.inf
            for outline in data["outlines"]:
                polygon = np.array([chart.outline(point[:2]) for point in outline])
                kinds = [point[2] if len(point) > 2 else None for point in outline]
                borders = np.array([data.get(f"{kind}_border_cm", data["border_cm"]) for kind in kinds]) * scale
                distances, inside = _edge_distances(chart.points[domain[covered]], polygon)
                signed[covered] = np.maximum(signed[covered], np.where(inside, distances.min(0), -distances.min(0)))
                pieces.append((distances, inside, borders, [kind == "soft" for kind in kinds]))
            shapes[data["name"]] = (side, data, gate, covered, signed, pieces)

        height = (upright[domain, 1] - trunk.hip) / trunk.height
        for name, (side, data, gate, covered, _, pieces) in shapes.items():
            crown = data.get("crown", .25)
            best = np.zeros(len(covered))
            for (distances, inside, borders, soft), weight in zip(
                    pieces, data.get("outline_scales", [1.] * len(pieces))):
                if not inside.any():
                    continue
                profile = np.min([_rise(*edge) for edge in zip(distances, borders, soft)], axis=0)
                # A gentle dome over the whole outline keeps a wide muscle from reading as a flat plate.
                nearest = distances.min(0)
                dome = 1 - crown + crown * _smoothstep(nearest / max(nearest[inside].max(), 1e-9))
                best = np.maximum(best, np.where(inside, weight * profile * dome, 0))
            if "thickness_by_height" in data:
                best *= np.interp(height[covered], *zip(*data["thickness_by_height"]))
            for other in data.get("yields_to", []):
                _, _, other_gate, _, other_signed, _ = shapes[f"{side}_{other}"]
                clear = _rise(np.maximum(-other_signed[covered], 0), data["border_cm"] * scale)
                # Fade the cut with the other muscle's gate, or its edge would be jagged.
                best = np.minimum(best, 1 - other_gate[covered] * (1 - clear))
            field = np.zeros(len(domain))
            field[covered] = best * gate[covered]
            field = near.mean_filter(data["round_cm"] * scale) @ field
            peak = float(field.max())
            full = np.zeros(count)
            if peak > 1e-3:
                full[domain] = field / peak
            self._bound_fields[name] = (full, self._rest_normals)
            length = self._length(self._points(data, self.landmarks_rest)) if "origin" in data else 0.
            self.muscles[name] = _Muscle(data, length, data["region"], tuple(data["regions"]))
            if "follows" in data:
                self._follows[name] = (f"{side}_{data['follows']['muscle']}", float(data["follows"]["ratio"]))
        for follower, (leader, _) in self._follows.items():
            led = self.muscles[leader]
            regions = tuple(dict.fromkeys(led.regions + self.muscles[follower].regions))
            self.muscles[leader] = _Muscle(led.data, led.rest_length, led.region, regions)

    @property
    def followers(self):
        """Muscles that take their size from another when none is given."""
        return frozenset(self._follows)

    def follow(self, sizes):
        """The sizes with every following muscle that has none added from its leader's."""
        result = dict(sizes)
        for name, (leader, ratio) in self._follows.items():
            if name not in result and leader in result:
                result[name] = ratio * result[leader]
        return result

    def _outline_thickness(self, sizes, landmarks=None):
        """Metres of growth on the outline domain: the thickest muscle, with narrow grooves held shallow."""
        thickness = np.zeros(len(self._domain))
        for name, muscle in self.muscles.items():
            size = float(sizes.get(name, 0.0)) / 100.0
            if size and "chart" in muscle.data:
                if landmarks is None or "origin" not in muscle.data:
                    ratio = 1.
                else:
                    length = self._length(self._points(muscle.data, landmarks))
                    ratio = length / max(muscle.rest_length, 1e-12)
                low, high = muscle.data.get("radius_scale", [.65, 1.8])
                scale = float(np.clip(np.sqrt(1. / max(ratio, 1e-12)), low, high))
                np.maximum(thickness, size * scale * self._bound_fields[name][0][self._domain], out=thickness)
        if not thickness.any():
            return thickness
        # The skin may sit only so far below the rims of a narrow valley.
        return self._smoothing @ np.maximum(thickness, self._grooves.rim(thickness) - self._groove_depth)

    @staticmethod
    def _side_name(name, prefix):
        if name.startswith(("l_", "r_")):
            name = name[2:]
        return prefix + "_" + name

    def _surface_distance(self, center, direction, region):
        direction = np.asarray(direction, float)
        direction /= max(np.linalg.norm(direction), 1e-12)
        scores = self.region_weights[region]
        if region == "torso" and "neck" in self.region_weights:
            scores = np.maximum(scores, self.region_weights["neck"])
        mask = scores[self.faces].mean(axis=1) > .03
        triangles = self.vertices[self.faces[mask]]
        if not len(triangles):
            raise ValueError(f"skin region {region!r} has no complete faces")
        e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        h = np.cross(np.broadcast_to(direction, e2.shape), e2)
        det = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(det) > 1e-12
        inv = np.zeros_like(det); inv[valid] = 1 / det[valid]
        s = np.asarray(center) - triangles[:, 0]
        u = np.einsum("ij,ij->i", s, h) * inv
        q = np.cross(s, e1)
        v = np.einsum("ij,j->i", q, direction) * inv
        distance = np.einsum("ij,ij->i", e2, q) * inv
        hits = distance[(valid) & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (distance > 1e-8)]
        if not len(hits):
            raise ValueError(f"no outward {region!r} skin ray from attachment at {np.asarray(center).tolist()} along {direction.tolist()}")
        return float(hits.min())

    def _under_skin(self, center, region):
        """Return a point just under the skin nearest to a joint that lies outside a slim body."""
        scores = self.region_weights[region]
        if region == "torso" and "neck" in self.region_weights:
            scores = np.maximum(scores, self.region_weights["neck"])
        candidates = np.flatnonzero(scores > .03)
        nearest = candidates[np.argmin(np.linalg.norm(self.vertices[candidates] - center, axis=1))]
        return self.vertices[nearest] - self._normals()[nearest] * .01 * self.stature_scale

    def _resolve_attachment(self, item, muscle_region, landmarks):
        """Bind skin coordinates; limb angle zero is projected frame-forward (+Z), positive toward anatomical left."""
        if item["kind"] == "limb":
            start, end = item["bone"]
            p0, r0 = landmarks[start]
            p1 = np.asarray(landmarks[end][0], float)
            p0, r0 = np.asarray(p0, float), np.asarray(r0, float)
            axis = p1 - p0
            length = np.linalg.norm(axis)
            if length < 1e-10:
                raise ValueError(f"degenerate attachment bone {start!r} to {end!r}")
            axis /= length
            front = r0 @ np.array([0., 0., 1.])
            front -= axis * np.dot(front, axis)
            if np.linalg.norm(front) < 1e-8:
                front = r0 @ np.array([0., 1., 0.]); front -= axis * np.dot(front, axis)
            front /= np.linalg.norm(front)
            lateral = np.cross(front, axis)
            if start.startswith("r_"):
                lateral *= -1
            angle = np.deg2rad(float(item["angle_degrees"]))
            direction = np.cos(angle) * front + np.sin(angle) * lateral
            center = p0 + float(item["fraction"]) * length * axis
            region_name = item.get("skin_region", muscle_region)
            region = self._side_name(region_name, start[:1]) if region_name in {"upper_arm", "forearm", "thigh", "calf"} else region_name
            skin_distance = self._surface_distance(center, direction, region)
            world = center + direction * skin_distance * float(item["depth"])
            frame = start
            carrier_position, carrier_rotation = landmarks[frame]
            item["_frame"] = frame
            item["_local"] = (np.asarray(carrier_rotation, float).T @ (world - np.asarray(carrier_position, float))).tolist()
        elif item["kind"] == "landmark":
            frame = item["landmark"]
            if frame not in landmarks:
                raise ValueError(f"unknown landmark {frame!r}")
            item["_frame"] = frame
            item["_local"] = (np.asarray(item["offset_reference_m"], float) * self.stature_scale).tolist()
        elif item["kind"] == "torso":
            frame = item["landmark"]
            p0, r0 = landmarks[frame]
            p0, r0 = np.asarray(p0, float), np.asarray(r0, float)
            direction = r0 @ np.asarray(item["direction"], float)
            direction /= max(np.linalg.norm(direction), 1e-12)
            skin_region = item.get("skin_region", "torso")
            if skin_region in {"upper_arm", "forearm", "thigh", "calf"}:
                skin_region = self._side_name(skin_region, frame[:1])
            start = p0
            try:
                skin_distance = self._surface_distance(start, direction, skin_region)
            except ValueError:
                # A slim body can leave the joint outside its skin, so the ray never meets the surface.
                start = self._under_skin(p0, skin_region)
                skin_distance = self._surface_distance(start, direction, skin_region)
            world = start + direction * skin_distance * float(item["depth"])
            item["_frame"] = frame
            item["_local"] = (r0.T @ (world - p0)).tolist()
        else:
            raise ValueError(f"unknown attachment kind {item.get('kind')!r}")

    @staticmethod
    def _attachment(item, landmarks):
        position, rotation = landmarks[item["_frame"]]
        return np.asarray(position, float) + np.asarray(rotation, float) @ np.asarray(item["_local"], float)

    def _points(self, data, landmarks):
        return [self._attachment(a, landmarks) for a in [data["origin"], *data.get("via", []), data["insertion"]]]

    @staticmethod
    def _length(points):
        return float(sum(np.linalg.norm(b - a) for a, b in zip(points, points[1:])))

    def path_lengths(self, landmarks):
        return {name: self._length(self._points(m.data, landmarks))
                for name, m in self.muscles.items() if "origin" in m.data}

    def _normals(self):
        result = np.zeros_like(self.vertices)
        tri = self.vertices[self.faces]
        face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for c in range(3): np.add.at(result, self.faces[:, c], face)
        lengths = np.linalg.norm(result, axis=1); nz = lengths > 1e-15
        result[nz] /= lengths[nz, None]
        return result

    def _height_profile(self, profile, landmarks):
        """Rise and fall along the neck axis, in neck lengths: 0 at the neck landmark, 1 at the head landmark."""
        origin, axis = landmarks["neck"][0], landmarks["head"][0] - landmarks["neck"][0]
        height = (self.vertices - origin) @ axis / (axis @ axis)
        (low, full), (fade, end) = profile["rise"], profile["fall"]
        return _smoothstep((height - low) / (full - low)) * (1 - _smoothstep((height - fade) / (end - fade)))

    def _calculate_field(self, muscle, landmarks):
        data = muscle.data; points = self._points(data, landmarks)
        lengths = np.asarray([np.linalg.norm(b-a) for a,b in zip(points, points[1:])])
        total = float(lengths.sum()); distances=[]; positions=[]; closest_points=[]; cumulative=0.
        for a,b,length in zip(points, points[1:], lengths):
            if length < 1e-12: continue
            axis=(b-a)/length; t=np.clip((self.vertices-a)@axis,0,length); closest=a+t[:,None]*axis
            distances.append(np.linalg.norm(self.vertices-closest,axis=1)); positions.append((cumulative+t)/max(total,1e-12)); closest_points.append(closest); cumulative += length
        distances=np.asarray(distances); positions=np.asarray(positions); closest_points=np.asarray(closest_points)
        temperature=max(float(np.ptp(self.vertices[:,1]))*.012,1e-5)
        weights=np.exp(-(distances-distances.min(axis=0))/temperature); weights/=np.maximum(weights.sum(axis=0),1e-15)
        distance=np.sum(weights*distances,axis=0); along=np.sum(weights*positions,axis=0)
        width=max(float(data["rest_radius"])*4.5,temperature*2)
        skin_weight = self.region_weights[muscle.region]
        if "height_profile" in data:
            # A path-based belly leaves a ring where the neck widens into the shoulders, so shape by height instead.
            longitudinal = self._height_profile(data["height_profile"], landmarks)
            skin_weight = sum(self.region_weights[name] for name in ("neck", "torso", "head") if name in self.region_weights)
        else:
            belly=data["belly"]; longitudinal=np.exp(-.5*((along-belly["position"])/belly["extent"])**2)
            longitudinal*=_smoothstep(np.minimum(along,1.-along)/.24)
        field=longitudinal*np.exp(-.5*(distance/width)**2)*np.clip(skin_weight,0,1)
        # The bound field and its surface normals are both rest-space data.
        return field, self._rest_normals

    def _field(self, muscle, landmarks=None):
        return self._bound_fields[muscle.data["name"]]

    def _raw_offsets(self, sizes, landmarks=None):
        normals = self._rest_normals
        contributions = []
        for name, muscle in self.muscles.items():
            if "chart" in muscle.data:
                continue
            size = float(sizes.get(name, 0.0)) / 100.0
            field, _ = self._field(muscle, landmarks)
            peak = float(np.max(field))
            if landmarks is None:
                current_length = muscle.rest_length
            else:
                current_length = self._length(self._points(muscle.data, landmarks))
            ratio = current_length / max(muscle.rest_length, 1e-12)
            lower, upper = muscle.data["radius_scale"]
            thickness_scale = float(np.clip(np.sqrt(1.0 / max(ratio, 1e-12)), lower, upper))
            if size and peak > 1e-12:
                contributions.append((field / peak * size * thickness_scale)[:, None] * normals)
        total = np.zeros_like(self.vertices)
        if contributions:
            stack = np.asarray(contributions)
            total = np.sum(stack, axis=0)
            if len(contributions) > 1:
                total *= .65
            largest = np.max(np.linalg.norm(stack, axis=2), axis=0)
            magnitude = np.linalg.norm(total, axis=1)
            total *= np.minimum(1.0, 1.2 * largest / np.maximum(magnitude, 1e-12))[:, None]
        thickness = self._outline_thickness(sizes, landmarks) if len(self._domain) else np.empty(0)
        if thickness.any():
            # Outlines and paths meet at the neck, arm and hip: the thicker of the two shows, never their sum.
            normals = self._outline_normals
            along = np.maximum(np.einsum("ij,ij->i", total[self._domain], normals), 0)
            total[self._domain] += np.maximum(thickness - along, 0)[:, None] * normals
        if self._cover is not None:
            skin, spread = self._cover
            total[skin] = spread @ total
        return total

    def offsets(self, sizes, landmarks=None):
        return self.limit_face_inversions(self._raw_offsets(sizes, landmarks))

    def limit_face_inversions(self, displacement, surface_vertices=None, safety_displacement=None):
        vertices = self.vertices if surface_vertices is None else np.asarray(surface_vertices, dtype=float)
        base = vertices[self.faces]
        before = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
        factors = np.ones(len(self.vertices))
        safety_displacement = displacement if safety_displacement is None else np.asarray(safety_displacement, dtype=float)
        if surface_vertices is not None and safety_displacement is displacement:
            safety_displacement = displacement.copy()
            degree = np.diff(self._neighbour_offsets)
            owner = np.repeat(np.arange(len(self.vertices)), degree)
            rest_edges = self.vertices[self._neighbours] - self.vertices[owner]
            posed_edges = vertices[self._neighbours] - vertices[owner]
            products = np.zeros((len(self.vertices), 3, 3))
            np.add.at(products, owner, rest_edges[:, :, None] * posed_edges[:, None, :])
            valid = np.flatnonzero(degree >= 3)
            left, _, right = np.linalg.svd(products[valid])
            rotations = np.swapaxes(right, 1, 2) @ np.swapaxes(left, 1, 2)
            reflected = np.linalg.det(rotations) < 0
            right[reflected, -1, :] *= -1
            rotations[reflected] = np.swapaxes(right[reflected], 1, 2) @ np.swapaxes(left[reflected], 1, 2)
            safety_displacement[valid] = np.einsum("nij,nj->ni", rotations, displacement[valid])

        def invalid_faces(values):
            moved = (vertices + values[:, None] * safety_displacement)[self.faces]
            after = np.cross(moved[:, 1] - moved[:, 0], moved[:, 2] - moved[:, 0])
            alignment = np.einsum("ij,ij->i", before, after)
            margin = .2 * np.einsum("ij,ij->i", before, before)
            return np.flatnonzero(alignment <= margin)

        for _ in range(10):
            invalid = invalid_faces(factors)
            if not len(invalid):
                break
            for face_index in invalid:
                ids = self.faces[face_index]
                current = factors[ids].copy()
                # Only this face's corners, as plain numbers: a fit runs this search hundreds of thousands of times.
                corners = vertices[ids].tolist()
                pushes = (current[:, None] * safety_displacement[ids]).tolist()
                nx, ny, nz = before[face_index].tolist()
                margin = .2 * (nx * nx + ny * ny + nz * nz)
                low, high = 0.0, 1.0
                for _ in range(18):
                    middle = (low + high) * .5
                    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (
                        [p + middle * d for p, d in zip(point, push)] for point, push in zip(corners, pushes))
                    ux, uy, uz, vx, vy, vz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
                    if nx * (uy * vz - uz * vy) + ny * (uz * vx - ux * vz) + nz * (ux * vy - uy * vx) > margin:
                        low = middle
                    else:
                        high = middle
                factors[ids] *= low * .98
            degree = np.diff(self._neighbour_offsets)
            owner = np.repeat(np.arange(len(self.vertices)), degree)
            neighbour_mean = np.zeros_like(factors)
            np.add.at(neighbour_mean, owner, factors[self._neighbours])
            factors = .5 * factors + .5 * neighbour_mean / np.maximum(degree, 1)
        for _ in range(60):
            invalid = invalid_faces(factors)
            if not len(invalid):
                break
            for face_index in invalid:
                ids = self.faces[face_index]
                factors[ids] *= .5
        return displacement * factors[:, None]

    def clip_limit(self, sizes, frames, pose_vertices):
        """Return the most restrictive per-vertex share allowed by any clip frame."""
        limit = np.ones(len(self.vertices))
        for landmarks, vertices_at_offset in zip(frames, pose_vertices):
            raw = self._raw_offsets(sizes, landmarks)
            if not np.any(raw):
                continue
            held = self.posed_offsets(sizes, landmarks, vertices_at_offset)
            magnitude = np.linalg.norm(raw, axis=1)
            share = np.divide(np.linalg.norm(held, axis=1), magnitude,
                              out=np.ones_like(magnitude), where=magnitude > 1e-12)
            limit = np.minimum(limit, np.clip(share, 0, 1))
        return limit

    def posed_offsets(self, sizes, landmarks, pose_vertices, limit=None):
        """Limit muscle offsets against the pose produced by applying them."""
        if limit is None:
            offset = self.offsets(sizes, landmarks)
        else:
            limit = np.asarray(limit, dtype=float)
            if limit.shape != (len(self.vertices),) or not np.isfinite(limit).all() or ((limit < 0) | (limit > 1)).any():
                raise ValueError("muscle limit must contain one share in 0..1 per vertex")
            offset = self._raw_offsets(sizes, landmarks) * limit[:, None]
        if not np.any(offset) or limit is not None:
            return offset
        base = np.asarray(pose_vertices(np.zeros_like(self.vertices)), dtype=float)
        for _ in range(12):
            moved = np.asarray(pose_vertices(offset), dtype=float)
            offset = self.limit_face_inversions(offset, base, moved - base)
        for _ in range(24):
            moved = np.asarray(pose_vertices(offset), dtype=float)
            triangles = base[self.faces]
            moved_triangles = moved[self.faces]
            before = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            after = np.cross(moved_triangles[:, 1] - moved_triangles[:, 0], moved_triangles[:, 2] - moved_triangles[:, 0])
            invalid = np.flatnonzero(np.einsum("ij,ij->i", before, after) <= 0)
            if not len(invalid):
                break
            offset[np.unique(self.faces[invalid])] *= 0.5
        return offset

    def volume_ratio(self, name, length_ratio=1.):
        return float(length_ratio*np.clip(np.sqrt(1/max(float(length_ratio),1e-12)), *self.muscles[name].data["radius_scale"])**2)

    def fit_sizes(self, targets_cm, stations, given=None):
        """Size the muscles that drive the stations; ``given`` sizes count towards each girth and stay as they are."""
        station_names = list(targets_cm)
        given = dict(given or {})
        candidates = [name for name, muscle in self.muscles.items()
                      if set(muscle.data["stations"]) & set(station_names)
                      and name not in given and name not in self.followers]
        if not candidates:
            raise ValueError("no muscles affect requested stations")

        def measure(sizes):
            moved = self.vertices + self.offsets(self.follow({**given, **dict(zip(candidates, sizes))}))
            return np.array([
                girth(moved, self.faces, stations[name],
                      self.region_weights[stations[name]["region"]], edges=self._edges)
                for name in station_names
            ])

        # A trunk girth cannot tell left from right, so mirrored muscles are held equal.
        pairs = [(i, candidates.index("r_" + name[2:])) for i, name in enumerate(candidates)
                 if name.startswith("l_") and "r_" + name[2:] in candidates]
        sparsity = np.array([
            [name in self.muscles[candidate].data["stations"]
             or stations[name]["region"] in self.muscles[candidate].regions
             for candidate in candidates]
            for name in station_names
        ] + [[i in pair for i in range(len(candidates))] for pair in pairs], dtype=bool)
        target = np.array([targets_cm[name] for name in station_names], dtype=float)
        upper = np.array([self.muscles[name].data["size_bounds_cm"][1]
                          for name in candidates], dtype=float)
        initial = np.minimum(upper * .05, np.maximum(upper * 1e-5, 1e-6))
        solved = least_squares(
            lambda sizes: np.r_[measure(sizes) - target, [1000. * (sizes[l] - sizes[r]) for l, r in pairs]],
            initial,
            bounds=(np.zeros(len(candidates)), upper),
            jac_sparsity=csr_matrix(sparsity),
            max_nfev=80,
        )
        achieved = measure(solved.x)
        return {
            "sizes": self.follow({**given, **dict(zip(candidates, solved.x.tolist()))}),
            "stations": {
                name: {"target_cm": float(value), "achieved_cm": float(actual),
                       "residual_cm": float(actual - value)}
                for name, value, actual in zip(station_names, target, achieved)
            },
        }

    def inverted_face_count(self, vertices):
        a=self.vertices[self.faces]; b=np.asarray(vertices)[self.faces]
        na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]); nb=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
        return int(np.count_nonzero(np.einsum("ij,ij->i",na,nb)<=0))


def bind(vertices, faces, region_weights, landmarks_rest, table):
    return BoundMuscles(vertices, faces, region_weights, landmarks_rest, table)


def girth(vertices, faces, station, region_weight, edges=None):
    vertices=np.asarray(vertices,float); faces=np.asarray(faces,np.int64)
    center=np.asarray(station["center"],float); normal=np.asarray(station["normal"],float); normal/=np.linalg.norm(normal)
    weights=np.asarray(region_weight,float)
    if edges is None:
        edges=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    h=(vertices-center)@normal; i,j=edges.T; h0,h1=h[i],h[j]
    cross=(((h0<=0)&(h1>=0))|((h1<=0)&(h0>=0)))&(np.abs(h0-h1)>1e-12)
    i,j,h0,h1=i[cross],j[cross],h0[cross],h1[cross]; t=h0/(h0-h1)
    w=weights[i]*(1-t)+weights[j]*t; keep=w>float(station.get("minimum_weight",.05))
    p=vertices[i]+(vertices[j]-vertices[i])*t[:,None]-center; p-=(p@normal)[:,None]*normal; p=p[keep]
    if len(p)<3:return 0.
    basis=np.eye(3)[np.argmin(np.abs(normal))]; u=np.cross(normal,basis); u/=np.linalg.norm(u); v=np.cross(normal,u)
    return float(ConvexHull(np.c_[p@u,p@v],qhull_options="QJ").area*100)
