"""Scene contract and numeric settings for human_transfer, with optional JSON overrides."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class WarpSettings:
    sigmas: tuple = (0.04, 0.025, 0.015, 0.01, 0.007, 0.005)  # kernel widths (m), wide to narrow
    iterations: int = 6  # steps per kernel width
    max_lipschitz: float = 0.3  # < 1 keeps every step injective; 0.3 also keeps thin lip corners apart
    lipschitz_margin: float = 1.2  # sampled Jacobian norms are inflated by this before scaling
    reg: float = 1e-3
    data_weight: float = 1.0
    landmark_weight: float = 1.0
    rim_weight: float = 10.0  # eyelid and lip margins follow the donor margins by arc length
    anchor_weight: float = 10.0
    anchor_radius: float = 0.03  # fixed vertices this close to the free region pin the warp to zero
    cell_factor: float = 0.5  # controls are merged on a grid of cell_factor * sigma
    distance_factor: float = 1.5  # correspondences up to distance_factor * sigma ...
    min_distance: float = 0.004  # ... but never fewer than this (m)
    min_normal_dot: float = 0.5


@dataclass(frozen=True)
class TransferSettings:
    max_distance: float = 0.003
    min_normal_dot: float = 0.3


@dataclass(frozen=True)
class TransferConfig:
    body_mesh: str = "Human.body"
    rig: str = "Human.rig"
    skin_group: str = "body"  # recipient vertices outside this group are helpers and are deleted
    fit_groups: tuple = ("head",)  # skin influenced by these groups may move; everything else stays exact
    part_group: str = "head"  # donor eyes/teeth/gums ride this deform group
    protect_groups: tuple = ("ears",)  # recipient anatomy that does not seek the donor surface
    eye_helper_groups: tuple = ("helper-l-eye", "helper-r-eye")  # occluders for visibility and detection
    candidate_min_weight: float = 0.99  # only skin fully on the fit groups seeks the donor surface
    face_mesh: str = "ICT.head"
    donor_fit_range: tuple = (0, 9408)  # inclusive donor vertex range used as the shape target (ICT "face")
    donor_mouth_interior_range: tuple = (11248, 13293)  # inclusive donor range behind the lips (ICT "socket")
    face_depth: float = 0.045  # donor target ends this far behind the eyes (m)
    landmark_radius: float = 0.006
    landmark_reject_distance: float = 0.012  # landmark pairs farther apart after alignment are dropped
    render_resolution: int = 640
    head_yaw_degrees: float = 30.0
    warp: WarpSettings = field(default_factory=WarpSettings)
    transfer: TransferSettings = field(default_factory=TransferSettings)

    def to_json(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (WarpSettings, TransferSettings)):
                v = {g.name: _plain(getattr(v, g.name)) for g in fields(v)}
            out[f.name] = _plain(v)
        return out


TUPLE_KEYS = ("fit_groups", "donor_fit_range", "donor_mouth_interior_range", "protect_groups",
              "eye_helper_groups")


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    return v


def _check_fraction(name, v, lo=-1.0, hi=1.0):
    if not (isinstance(v, (int, float)) and lo <= v <= hi):
        raise ValueError(f"{name} must be within [{lo}, {hi}]")


def _positive(name, v):
    if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be a positive number")


def _merge(obj, data: dict, label: str):
    unknown = set(data) - {f.name for f in fields(obj)}
    if unknown:
        raise ValueError(f"unknown {label} keys: {sorted(unknown)}")
    return replace(obj, **data)


def _range(name, r):
    if not (len(r) == 2 and all(isinstance(x, int) for x in r) and 0 <= r[0] < r[1]):
        raise ValueError(f"{name} must be two increasing vertex indices")


def validate(cfg: TransferConfig) -> TransferConfig:
    w = cfg.warp
    if not w.sigmas or any(not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0 for s in w.sigmas):
        raise ValueError("warp sigmas must be positive kernel widths")
    if not (isinstance(w.iterations, int) and w.iterations >= 1):
        raise ValueError("warp iterations must be a positive integer")
    if not (0 < w.max_lipschitz < 1):
        raise ValueError("warp max_lipschitz must be in (0, 1) to keep each step injective")
    if w.lipschitz_margin < 1:
        raise ValueError("warp lipschitz_margin must be at least 1")
    for name in ("reg", "data_weight", "landmark_weight", "rim_weight", "anchor_weight", "anchor_radius",
                 "cell_factor", "distance_factor", "min_distance"):
        _positive(f"warp.{name}", getattr(w, name))
    _check_fraction("warp.min_normal_dot", w.min_normal_dot)
    _positive("transfer.max_distance", cfg.transfer.max_distance)
    _check_fraction("transfer.min_normal_dot", cfg.transfer.min_normal_dot)
    _range("donor_fit_range", cfg.donor_fit_range)
    _range("donor_mouth_interior_range", cfg.donor_mouth_interior_range)
    for name in ("landmark_radius", "landmark_reject_distance", "face_depth"):
        _positive(name, getattr(cfg, name))
    _check_fraction("candidate_min_weight", cfg.candidate_min_weight, 0.0, 1.0)
    if not (isinstance(cfg.render_resolution, int) and cfg.render_resolution >= 128):
        raise ValueError("render_resolution must be an integer >= 128")
    if not cfg.fit_groups:
        raise ValueError("fit_groups must name at least one deform group")
    return cfg


def load_config(path: Path | None) -> TransferConfig:
    cfg = TransferConfig()
    if path is None:
        return cfg
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    data = dict(data)
    warp = data.pop("warp", None)
    transfer = data.pop("transfer", None)
    for key in TUPLE_KEYS:
        if key in data:
            data[key] = tuple(data[key])
    cfg = _merge(cfg, data, "config")
    if warp is not None:
        warp = dict(warp)
        if "sigmas" in warp:
            warp["sigmas"] = tuple(warp["sigmas"])
        cfg = replace(cfg, warp=_merge(cfg.warp, warp, "warp"))
    if transfer is not None:
        cfg = replace(cfg, transfer=_merge(cfg.transfer, dict(transfer), "transfer"))
    return validate(cfg)
