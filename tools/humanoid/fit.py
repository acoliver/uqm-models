"""One bounded least-squares fit of a body's shapes and muscle sizes to a spec, measured on the rest pose.

Every target counts in quarters of its own low-high interval. Shapes stay near their start, the bare trunk near the
size its stature suggests, and muscles that no tape measures near the muscularity the limbs and neck show
(``priors``). A spec target sees the skin with its muscles, so shape and muscle are solved together.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
from scipy.optimize import lsq_linear

from . import priors
from .measure import level_cut, trunk_cut
from .muscle import girth
from .spec import BREADTH_FIELDS

# Fraction from hip to shoulder joints where the latissimus is widest and a front view shows the trunk
# clear of the arms.
BACK_WIDTH_HEIGHT = 0.65
# Where a tape crosses the navel, as ANSUR and the US Navy formula for men have it.
NAVEL_HEIGHT = 0.30
TRUNK_SECTIONS = ("trunk_front", "trunk_width", "trunk_depth")
SHAPE_STEP = 0.25
SIZE_STEP_CM = 0.1
# Muscles that share one breadth are otherwise undetermined, so they grow evenly relative to their bounds.
SHARED_BREADTH_WEIGHT = 20.0
START_SIZE = 0.1  # of the upper bound; from near zero the thick muscles grow first and hide the thin ones
MAX_STEPS = 40
SMALL_STEP = 0.01  # of the largest first step


@dataclass(frozen=True)
class ShapePart:
    """Some of a body's identity entries, and which measurements may move them."""
    indices: np.ndarray
    start: np.ndarray
    limit: float
    prior_sd: float
    answers: object  # (section, target name without side) -> bool


@dataclass(frozen=True)
class _Row:
    section: str
    name: str
    value: float
    low: float
    high: float
    weight: float

    @property
    def base(self):
        return self.name[2:] if self.name.startswith(("l_", "r_")) else self.name


class Figure:
    """A body at rest with its current shapes, fitted proportions and bound muscles."""

    def __init__(self, body, spec, muscle_table, bind, cuts=None):
        self.body = body
        self.proportions = body.fit_proportions(spec)
        self.controls = dict(self.proportions["controls"])
        self.rest = body.pose({}, self.controls)
        self.vertices = np.asarray(self.rest.vertices, dtype=float).copy()
        self.regions = body.region_weights()
        self.muscles = bind(self.rest.vertices, body.faces, self.regions, body.landmarks(self.rest), muscle_table)
        self.stations = body.girth_stations(self.rest)
        self.cuts = self._cuts() if cuts is None else cuts
        self.edges = self.cuts[None][1]

    def _cuts(self):
        """Faces and edges for each region, and under None for the whole mesh. Shapes leave them unchanged."""
        # A cut only counts where its region has weight, so the region's own faces give the same girth faster.
        patches = {name: self.body.faces[(weight[self.body.faces] > 0).any(axis=1)]
                   for name, weight in self.regions.items()}
        patches[None] = self.body.faces
        return {name: (patch, self._edges(patch)) for name, patch in patches.items()}

    @staticmethod
    def _edges(faces):
        return np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)

    def offsets(self, sizes):
        return self.muscles.offsets(sizes)

    def girth(self, vertices, station):
        region = station["region"]
        faces, edges = self.cuts[region]
        return girth(vertices, faces, station, self.regions[region], edges=edges)

    def depth(self, vertices, height):
        """Front-to-back extent of the torso within 2.5 cm of a height."""
        torso = self.regions["torso"] > .5
        mask = torso & (np.abs(vertices[:, 1] - height) <= .025)
        if np.count_nonzero(mask) < 3:
            ids = np.flatnonzero(torso)
            mask = ids[np.argsort(np.abs(vertices[ids, 1] - height))[:32]]
        return float(np.ptp(vertices[mask, 2]) * 100)

    def breadths(self, vertices):
        weights = self.regions
        if "torso" not in weights or not all(side + "_upper_arm" in weights for side in ("l", "r")):
            return {}
        landmarks = self.muscles.landmarks_rest
        if not all(side + "_" + joint in landmarks for side in ("l", "r") for joint in ("hip", "shoulder")):
            return {}
        shoulders = (landmarks["l_shoulder"][0] + landmarks["r_shoulder"][0]) / 2
        chest_y = self.stations.get("chest", {"center": shoulders})["center"][1]
        across = trunk_cut(vertices, self.edges, weights["torso"], landmarks, BACK_WIDTH_HEIGHT)[:, 0]
        result = {"back_width": float(np.ptp(across) * 100) if len(across) else 0.,
                  "chest_depth": self.depth(vertices, chest_y)}
        # Cut at the joint height: the arm bulges further out below it, which would hide the deltoid.
        for side in ("l", "r"):
            shoulder = landmarks[side + "_shoulder"][0]
            region = np.maximum(weights["torso"], weights[side + "_upper_arm"])
            across = level_cut(vertices, self.edges, region, shoulder[1])[:, 0]
            outward = across - shoulder[0] if side == "l" else shoulder[0] - across
            result[side + "_deltoid_reach"] = float(outward.max() * 100) if len(outward) else 0.
        return result

    def measure(self, rows, bare, offsets):
        """Each row's value on a posed bare body with muscle offsets added; bare-trunk rows leave them out."""
        vertices = np.asarray(bare.vertices, dtype=float)
        skin = vertices + offsets
        # Shapes move the joints, so a perturbed body places its own tapes.
        stations = self.stations if bare is self.rest else self.body.girth_stations(bare)
        read, breadths = {}, None
        values = np.zeros(len(rows))
        for i, row in enumerate(rows):
            if row.section == "girths":
                values[i] = self.girth(skin, stations[row.name])
            elif row.section == "breadths":
                breadths = self.breadths(skin) if breadths is None else breadths
                values[i] = breadths.get(row.name, 0.)
            elif row.section == "bare_trunk":
                station = stations[row.name.split("@")[1]]
                values[i] = (self.girth(vertices, station) if row.base.startswith("chest_girth")
                             else self.depth(vertices, station["center"][1]))
            else:
                if row.section not in read:
                    posed = SimpleNamespace(vertices=skin, positions=bare.positions, rotations=bare.rotations)
                    read[row.section] = getattr(self.body, row.section)(posed)
                values[i] = read[row.section][row.name]
        return values

    def reach(self, row):
        """Which vertices a row's value depends on."""
        if row.section == "girths":
            return self.regions[self.stations[row.name]["region"]] > 0
        if row.section == "bare_trunk":
            return np.zeros(len(self.vertices), dtype=bool)
        if "torso" not in self.regions:
            # Such a body has no breadths to measure; the row is only reported.
            return np.zeros(len(self.vertices), dtype=bool)
        weight = self.regions["torso"]
        if row.name.endswith("deltoid_reach"):
            weight = weight + self.regions[row.name[:2] + "upper_arm"]
        return weight > 0


def _target_rows(figure, spec):
    """The spec targets this body can measure."""
    found = []
    for name, target in spec.get("girths_cm", {}).items():
        stations = [station for station in (name, "l_" + name, "r_" + name) if station in figure.stations]
        found.extend(("girths", station, target, len(stations)) for station in stations)
    for name, target in spec.get("breadths_cm", {}).items():
        names = ["l_" + name, "r_" + name] if name == "deltoid_reach" else [name]
        found.extend(("breadths", each, target, len(names)) for each in names)
    for section in TRUNK_SECTIONS:
        targets = spec.get(section + "_cm", {})
        if targets and hasattr(figure.body, section):
            available = getattr(figure.body, section)(figure.rest)
            found.extend((section, name, target, 1) for name, target in targets.items() if name in available)
    # A pair of sides shares one spec target, so the two rows together count once.
    return [_Row(section, name, float(target["value"]), float(target["low"]), float(target["high"]),
                 4 / max(target["high"] - target["low"], 1e-3) / np.sqrt(sides))
            for section, name, target, sides in found]


def _bare_rows(figure, spec):
    station = priors.BARE_TRUNK_STATION.get(spec.get("sex"))
    if station not in figure.stations or "torso" not in figure.regions:
        return []
    expected = priors.bare_trunk(spec["sex"], float(spec["stature_cm"]["value"]))
    return [_Row("bare_trunk", f"{name}@{station}", value, value - 2 * sd, value + 2 * sd, 1 / sd)
            for name, (value, sd) in expected.items()]


class _Muscles:
    """Which muscle sizes are unknown, how mirrored pairs share them, and what holds them near the muscularity."""

    def __init__(self, figure, rows, given):
        layer = figure.muscles
        muscles = layer.muscles
        girths = {row.name for row in rows if row.section == "girths"}
        breadths = {row.base for row in rows if row.section == "breadths"}
        self.layer, self.given = layer, given
        # Limb and neck tapes show muscularity; the trunk and shoulder muscles lean towards it, except where a
        # breadth measures them: the lean would only hold them short of their own target.
        limbs = {name for name in girths if figure.stations[name]["region"] != "torso"}
        self.evidence, leaning, driving = [], [], []
        for name, muscle in muscles.items():
            if name in given or name in layer.followers:
                continue
            stations = set(muscle.data["stations"])
            if stations & limbs:
                self.evidence.append(name)
            elif stations & breadths:
                driving.append(name)
            elif rows and ("chart" in muscle.data or getattr(muscle, "region", None) == "torso"):
                leaning.append(name)
            elif stations & girths:
                driving.append(name)
        unknown = set(self.evidence + leaning + driving)
        # A trunk girth cannot tell left from right, so mirrored muscles share one size.
        self.names = [name for name in muscles if name in unknown
                      and not (name.startswith("r_") and "l_" + name[2:] in unknown)]
        self.columns = {name: i for i, name in enumerate(self.names)}
        self.owner = {name: self.columns.get(name, self.columns.get("l_" + name[2:])) for name in unknown}
        self.upper = np.array([muscles[name].data["size_bounds_cm"][1] for name in self.names], dtype=float)
        # The bound only limits the search; a muscle that no tape measures names the size a fully muscular body has.
        self.reference = np.array([muscles[name].data.get("reference_size_cm", muscles[name].data["size_bounds_cm"][1])
                                   for name in self.names], dtype=float)
        self.spreads = {}
        for name in self.names:
            if name in self.evidence:
                self.spreads[name] = priors.LIMB_MUSCLE_SPREAD
            elif name in leaning:
                self.spreads[name] = priors.TRUNK_MUSCLE_SPREAD
        self.groups = []
        for station in BREADTH_FIELDS:
            for side in ("l_", "r_"):
                members = [i for i, name in enumerate(self.names)
                           if name.startswith(side) and station in muscles[name].data["stations"]]
                self.groups.extend((members[0], other) for other in members[1:])

    def sizes(self, values):
        known = {name: float(values[i]) for name, i in self.owner.items()}
        return self.layer.follow({**self.given, **known})

    def prior_rows(self, values, muscularity, free_muscularity):
        """Residuals and their derivatives with respect to the sizes and the muscularity."""
        count = len(self.names)
        residuals, jacobian = [], []
        for name, spread in self.spreads.items():
            i = self.columns[name]
            row = np.zeros(count + 1)
            row[i] = 1 / (self.reference[i] * spread)
            row[count] = -1 / spread if free_muscularity else 0.
            residuals.append((values[i] / self.reference[i] - muscularity) / spread)
            jacobian.append(row)
        for first, other in self.groups:
            row = np.zeros(count + 1)
            row[first] = SHARED_BREADTH_WEIGHT / self.upper[first]
            row[other] = -SHARED_BREADTH_WEIGHT / self.upper[other]
            residuals.append(row[:count] @ values)
            jacobian.append(row)
        return np.array(residuals), np.array(jacobian).reshape(len(residuals), count + 1)


@dataclass(frozen=True)
class _Point:
    shapes: np.ndarray
    sizes: np.ndarray
    muscularity: float
    figure: Figure
    values: np.ndarray
    residuals: np.ndarray

    @property
    def cost(self):
        return float(self.residuals @ self.residuals)


class _Problem:
    def __init__(self, body, spec, muscle_table, bind, given, held=None):
        self.body, self.spec, self.table, self.bind = body, spec, muscle_table, bind
        controls = body.fit_proportions(spec)["controls"]
        self.parts = body.shape_space(spec, controls) if held is None else body.shape_space(spec, controls, held)
        self.indices = np.concatenate([part.indices for part in self.parts]) if self.parts else np.empty(0, dtype=int)
        self.shape_start = np.concatenate([part.start for part in self.parts]) if self.parts else np.empty(0)
        self.shape_limit = np.concatenate([np.full(len(p.indices), p.limit) for p in self.parts] or [np.empty(0)])
        self.shape_weight = np.concatenate([np.full(len(p.indices), 1 / p.prior_sd) for p in self.parts]
                                           or [np.empty(0)])
        self.figure = Figure(body, spec, muscle_table, bind)
        unknown = set(given) - set(self.figure.muscles.muscles)
        if unknown:
            raise KeyError(f"unknown muscle sizes: {sorted(unknown)}")
        self.targets = _target_rows(self.figure, spec)
        self.bare = _bare_rows(self.figure, spec)
        self.rows = self.targets + (self.bare if self.targets else [])
        self.muscles = _Muscles(self.figure, self.targets, given)
        self.free_muscularity = bool(self.muscles.evidence)

    def point(self, shapes, sizes, muscularity, figure):
        values = figure.measure(self.rows, figure.rest, figure.offsets(self.muscles.sizes(sizes)))
        target = np.array([row.value for row in self.rows])
        weight = np.array([row.weight for row in self.rows])
        prior, _ = self.muscles.prior_rows(sizes, muscularity, self.free_muscularity)
        residuals = np.r_[(values - target) * weight, (shapes - self.shape_start) * self.shape_weight, prior]
        return _Point(shapes, sizes, muscularity, figure, values, residuals)

    def jacobian(self, point):
        """The full derivative, and the one that lets each shape part see only the rows it answers."""
        figure, rows = point.figure, self.rows
        weight = np.array([row.weight for row in rows])
        shapes, sizes = len(point.shapes), len(point.sizes)
        data = np.zeros((len(rows), shapes + sizes + 1))
        answers = np.ones_like(data, dtype=bool)
        offsets = figure.offsets(self.muscles.sizes(point.sizes))

        column = 0
        identity = self.body.identity if self.parts else None
        for part in self.parts:
            allowed = [part.answers(row.section, row.base.split("@")[0]) for row in rows]
            # Muscles make up for what a shape does to any tape, so those derivatives are needed too.
            used = [i for i, row in enumerate(rows) if allowed[i] or row.section == "girths"]
            for index in part.indices:
                here = identity[index]
                step = SHAPE_STEP if here + SHAPE_STEP <= part.limit else -SHAPE_STEP
                identity[index] = here + step
                moved = figure.measure([rows[i] for i in used], self.body.pose({}, figure.controls), offsets)
                identity[index] = here
                data[used, column] = (moved - point.values[used]) / step
                answers[:, column] = allowed
                column += 1

        reach = np.array([figure.reach(row) for row in rows])
        for i in range(sizes):
            step = SIZE_STEP_CM if point.sizes[i] + SIZE_STEP_CM <= self.muscles.upper[i] else -SIZE_STEP_CM
            values = point.sizes.copy()
            values[i] += step
            grown = figure.offsets(self.muscles.sizes(values))
            changed = (np.abs(grown - offsets) > 1e-7).any(axis=1)
            used = np.flatnonzero((reach & changed).any(axis=1))
            if len(used):
                moved = figure.measure([rows[k] for k in used], figure.rest, grown)
                data[used, shapes + i] = (moved - point.values[used]) / step

        _, prior = self.muscles.prior_rows(point.sizes, point.muscularity, self.free_muscularity)
        own = np.zeros((shapes, data.shape[1]))
        own[:, :shapes] = np.diag(self.shape_weight)
        fixed = np.vstack([own, np.c_[np.zeros((len(prior), shapes)), prior]])
        full = np.vstack([data * weight[:, None], fixed])
        return full, np.vstack([data * weight[:, None] * answers, fixed])

    def solve(self):
        shapes, sizes = self.shape_start.copy(), self.muscles.upper * START_SIZE
        point = self.point(shapes, sizes, START_SIZE if self.free_muscularity else 0., self.figure)
        if not self.targets or not (len(shapes) or len(sizes)):
            return point
        lower = np.r_[-self.shape_limit, np.zeros(len(sizes)), 0.]
        upper = np.r_[self.shape_limit, self.muscles.upper, 1. if self.free_muscularity else 0.]
        # The largest first step in each unknown, and the scale that damps it.
        box = np.r_[np.full(len(shapes), 1.0), self.muscles.upper * .25, .5]
        radius, derivative = 1.0, None
        for _ in range(MAX_STEPS):
            if derivative is None:
                derivative = self.jacobian(point)
            full, masked = derivative
            at = np.r_[point.shapes, point.sizes, point.muscularity]
            low = np.maximum(lower - at, -radius * box)
            high = np.minimum(upper - at, radius * box)
            damping = np.diag(1e-2 / box)
            step = _bounded(np.vstack([masked, damping]), np.r_[-point.residuals, np.zeros(len(at))], low, high)
            # With the shape step fixed, size the muscles for everything that step really does.
            count = len(shapes)
            left = point.residuals + full[:, :count] @ step[:count]
            step[count:] = _bounded(np.vstack([full[:, count:], damping[count:, count:]]),
                                    np.r_[-left, np.zeros(len(at) - count)], low[count:], high[count:])
            if np.abs(step / box).max() < SMALL_STEP:
                break
            trial = self.trial(point, np.clip(at + step, lower, upper))
            if trial.cost < point.cost:
                gain = point.cost - trial.cost
                point, derivative = trial, None
                # A small gain only means convergence when the trust region did not cut the step short.
                if gain < 1e-3 * point.cost + 1e-8 and np.abs(step / box).max() < .9 * radius:
                    break
                radius = min(1.0, radius * 2)
            else:
                self.restore(point)
                radius *= .3
                if radius < SMALL_STEP:
                    break
        self.restore(point)
        return point

    def restore(self, point):
        if self.parts:
            self.body.identity[self.indices] = point.shapes

    def trial(self, point, values):
        count, size = len(point.shapes), len(point.sizes)
        shapes, sizes, muscularity = values[:count], values[count:count + size], float(values[-1])
        figure = point.figure
        if count and np.abs(shapes - point.shapes).max() > 1e-4:
            self.body.identity[self.indices] = shapes
            # Shapes shift stature and joints, so proportions are fitted and muscles bound again.
            figure = Figure(self.body, self.spec, self.table, self.bind, figure.cuts)
        else:
            shapes = point.shapes
        return self.point(shapes, sizes, muscularity, figure)


def _bounded(matrix, wanted, low, high):
    return np.clip(lsq_linear(matrix, wanted, bounds=(low - 1e-12, high + 1e-12)).x, low, high)


@dataclass(frozen=True)
class Fit:
    figure: Figure
    sizes: dict
    muscularity: float
    girths: dict
    breadths: dict
    trunk: dict
    bare_trunk: dict
    on_bounds: dict
    conflicts: list
    body_fat: float | None = None
    fat_cover: dict = field(default_factory=dict)


def fit(body, spec, muscle_table, bind, given):
    """Shape ``body`` and size its muscles to ``spec``; ``given`` sizes count towards every target and stay.

    A face is set on the finished body. Fitted together, the two have several nearly equal answers, and a new face
    then moves the trunk by millimetres.

    Fat is estimated from the fitted skin. It spreads the muscles' growth, which changes the girths, so a body with
    fat is fitted again under it.
    """
    plain_spec = {name: value for name, value in spec.items() if name != "head_shapes"}
    start = np.array(getattr(body, "identity", ()), dtype=float)
    plain = _fit_once(body, plain_spec, muscle_table, bind, given)
    percent = _body_fat(plain, spec)
    cover = {} if percent is None else priors.fat_thickness(spec["sex"], percent)
    if max(cover.values(), default=0.) > 0:
        bare_bind = bind

        def covered(*parts):
            layer = bare_bind(*parts)
            layer.cover(cover)
            return layer

        bind = covered
        body.identity[:] = start
        plain = _fit_once(body, plain_spec, muscle_table, bind, given)
    plain = replace(plain, body_fat=percent, fat_cover=cover)
    if "head_shapes" not in spec:
        return plain
    faced = _fit_once(body, spec, muscle_table, bind, plain.sizes, held=body.identity.copy())
    # Every size is given in the second fit, so only the first one can say how muscular the body is.
    return replace(faced, muscularity=plain.muscularity, body_fat=percent, fat_cover=cover,
                   on_bounds=dict(sorted({**plain.on_bounds, **faced.on_bounds}.items())))


def _body_fat(fitted, spec):
    """Percent fat read from the fitted skin, or None for a body without the tapes the formula needs."""
    figure = fitted.figure
    marks = getattr(figure.muscles, "landmarks_rest", None) or {}
    if (not {"neck", "waist", "hips"} <= set(figure.stations)
            or not all(side + joint in marks for side in ("l_", "r_") for joint in ("hip", "shoulder"))):
        return None
    hips, shoulders = ((np.asarray(marks["l_" + joint][0]) + np.asarray(marks["r_" + joint][0])) / 2
                       for joint in ("hip", "shoulder"))
    tapes = {name: figure.stations[name] for name in ("neck", "waist", "hips")}
    tapes["navel"] = {**tapes["waist"], "center": hips + NAVEL_HEIGHT * (shoulders - hips)}
    skin = figure.vertices + figure.offsets(fitted.sizes)
    return priors.body_fat(spec.get("sex"), spec["stature_cm"]["value"],
                           **{name: figure.girth(skin, tape) for name, tape in tapes.items()})


def _fit_once(body, spec, muscle_table, bind, given, held=None):
    problem = _Problem(body, spec, muscle_table, bind, given, held)
    point = problem.solve()
    figure, muscles = point.figure, problem.muscles
    found = muscles.sizes(point.sizes)
    sizes = {name: float(found.get(name, 0.)) for name in figure.muscles.muscles}

    # Bare-trunk rows are reported even where there is no target to fit.
    bare_values = figure.measure(problem.bare, figure.rest, 0.)
    bare_trunk = {row.name.split("@")[0]: {"achieved_cm": float(value), "prior_cm": row.value,
                                           "sd_cm": 1 / row.weight}
                  for row, value in zip(problem.bare, bare_values)}

    driven = {station for muscle in figure.muscles.muscles.values() for station in muscle.data["stations"]}
    girths, breadths, trunk, conflicts = {}, {}, {section: {} for section in TRUNK_SECTIONS}, []
    for row, value in zip(problem.targets, point.values):
        report = {"target_cm": row.value, "achieved_cm": float(value), "residual_cm": float(value - row.value),
                  "within": bool(row.low <= value <= row.high)}
        if row.section == "girths":
            girths[row.name] = {**report, "muscles": row.name in driven}
        elif row.section == "breadths":
            breadths[row.name] = report
        else:
            trunk[row.section][row.name] = report
        if not report["within"]:
            conflicts.append(f"{row.section}_cm.{row.name}")

    on_bounds = {}
    for name, i in muscles.owner.items():
        if point.sizes[i] <= 1e-3:
            on_bounds[name] = "lower"
        elif point.sizes[i] >= muscles.upper[i] - 1e-3:
            on_bounds[name] = "upper"
    for index, value, limit in zip(problem.indices, point.shapes, problem.shape_limit):
        if abs(value) >= limit - 1e-3:
            on_bounds[f"identity[{index}]"] = "upper" if value > 0 else "lower"

    return Fit(figure, sizes, point.muscularity, girths, breadths, trunk, bare_trunk,
               dict(sorted(on_bounds.items())), sorted(conflicts))
