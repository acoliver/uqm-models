"""Timeline, arc variants and validation thresholds for human_motion, with optional JSON overrides.

Frames are scene frames at `fps`. The default loop (168 frames, 7 s): neutral hold, right arm folds under,
left arm folds over it, an exact fold hold (frame `fold_frame` equals the input's fitted fold), an expressive
section (head yaw split with the neck, individual blinks, mild speech keys, a slight smile), then the arms unfold
in reverse order back to neutral. Frame `frame_end` equals `frame_start`, so a preview renders
frame_start .. frame_end - 1 and loops without a repeated frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ArcVariant:
    """Shape of the fold-in path; folding out replays it backwards in time.

    lift_deg / outward_deg: peak extra swing of the upper arm about the shoulder (armature X: elbow forward,
    armature Y: elbow away from the torso), applied as sin(pi*u) so both ends stay exact.
    extra_flex_deg: peak extra elbow flexion along the fold's own lower-arm swing direction, also sin(pi*u).
    flex_end: fraction of the window by which elbow flexion (lower-arm swing) is complete.
    twist_start: fraction of the window before forearm twist (lower-arm rotation about its own Y axis) begins.
    digit_start: fraction of the window before finger curls begin.
    """
    name: str = "arc"
    lift_deg: float = 0.0
    outward_deg: float = 0.0
    extra_flex_deg: float = 0.0
    flex_end: float = 1.0
    twist_start: float = 0.0
    digit_start: float = 0.0


# Pre-registered order; the first variant adding no crossings over the input baseline is kept. "raise-fold" lifts
# the elbows forward while the elbow flexes and the forearm twist follows late. A negative extra_flex_deg opens the
# elbow mid-path so the hand sweeps further in front of the body (lower) and reaches the chest last.
DEFAULT_ARCS = (
    ArcVariant("raise-fold", lift_deg=30.0, outward_deg=12.0, extra_flex_deg=0.0, flex_end=1.0,
               twist_start=0.3, digit_start=0.5),
    ArcVariant("front-sweep", lift_deg=25.0, outward_deg=12.0, extra_flex_deg=-10.0, flex_end=1.0,
               twist_start=0.3, digit_start=0.5),
    ArcVariant("high-sweep", lift_deg=35.0, outward_deg=15.0, extra_flex_deg=-15.0, flex_end=1.0,
               twist_start=0.3, digit_start=0.5),
    ArcVariant("wide-sweep", lift_deg=25.0, outward_deg=25.0, extra_flex_deg=-10.0, flex_end=1.0,
               twist_start=0.3, digit_start=0.5),
    ArcVariant("lift-only", lift_deg=20.0, outward_deg=12.0, twist_start=0.3, digit_start=0.45),
)

DEFAULT_SPEECH = (
    (54, {}),
    (58, {"jawOpen": 0.22, "browInnerUp_L": 0.15, "browInnerUp_R": 0.15}),
    (61, {"jawOpen": 0.05, "mouthClose": 0.10}),
    (65, {"jawOpen": 0.26, "mouthFunnel": 0.30, "browInnerUp_L": 0.25, "browInnerUp_R": 0.25}),
    (69, {"jawOpen": 0.08, "mouthPress_L": 0.15, "mouthPress_R": 0.15}),
    (73, {"jawOpen": 0.24, "mouthStretch_L": 0.15, "mouthStretch_R": 0.15}),
    (77, {"jawOpen": 0.04, "mouthClose": 0.12}),
    (86, {"jawOpen": 0.20, "mouthFunnel": 0.18}),
    (90, {"jawOpen": 0.08}),
    (94, {"jawOpen": 0.25, "browInnerUp_L": 0.15, "browInnerUp_R": 0.15}),
    (99, {"jawOpen": 0.02}),
    (104, {"mouthSmile_L": 0.32, "mouthSmile_R": 0.30, "cheekSquint_L": 0.15, "cheekSquint_R": 0.15}),
    (116, {"mouthSmile_L": 0.32, "mouthSmile_R": 0.30, "cheekSquint_L": 0.15, "cheekSquint_R": 0.15}),
    (122, {}),
)


@dataclass(frozen=True)
class MotionConfig:
    body_mesh: str = "Human.body"
    rig: str = "Human.rig"
    input_neutral_frame: int = 1
    input_fold_frame: int = 2
    fps: int = 24
    frame_start: int = 1
    frame_end: int = 168
    fold_in: dict = field(default_factory=lambda: {"r": (8, 38), "l": (16, 44)})
    fold_hold: tuple = (44, 52)
    fold_frame: int = 48
    unfold: dict = field(default_factory=lambda: {"l": (124, 150), "r": (130, 158)})
    upper_bones: dict = field(default_factory=lambda: {"l": "upperarm_l", "r": "upperarm_r"})
    lower_bones: dict = field(default_factory=lambda: {"l": "lowerarm_l", "r": "lowerarm_r"})
    twist_axis: tuple = (0.0, 1.0, 0.0)
    head_bone: str = "head"
    neck_bone: str = "neck_01"
    neck_share: float = 0.35
    yaw_keys: tuple = ((52, 0.0), (64, 20.0), (78, 20.0), (92, -14.0), (106, -14.0), (120, 0.0))
    blink_keys: dict = field(default_factory=lambda: {"L": "eyeBlink_L", "R": "eyeBlink_R"})
    blinks: tuple = ((60, "L"), (82, "R"), (110, "LR"))
    speech: tuple = DEFAULT_SPEECH
    speech_max: float = 0.4
    arc_candidates: tuple = DEFAULT_ARCS
    path_tolerance_deg: float = 2.0
    max_step_deg: float = 12.0
    densify_max_keys: int = 24
    reopen_tolerance_m: float = 1e-5
    tear_stretch: float = 2.0
    tear_compress: float = 0.5
    neck_min_weight: float = 0.05
    elbow_flexion_range: tuple = (0.0, 2.3)
    forearm_twist_range: tuple = (-1.0, 1.0)
    panel_size: int = 432
    sheet_height: int = 640

    def to_json(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "arc_candidates":
                v = [{g.name: getattr(a, g.name) for g in fields(a)} for a in v]
            elif f.name == "speech":
                v = [[fr, dict(k)] for fr, k in v]
            out[f.name] = _plain(v)
        return out

    def blink_schedule(self) -> dict:
        """eyeBlink key name -> [(frame, value)]: close over 2 frames, hold 1, open over 3."""
        out = {name: [] for name in self.blink_keys.values()}
        for peak, sides in self.blinks:
            for s in sides:
                out[self.blink_keys[s]] += [(peak - 2, 0.0), (peak, 1.0), (peak + 1, 1.0), (peak + 4, 0.0)]
        return {k: sorted(v) for k, v in out.items() if v}

    def speech_schedule(self) -> dict:
        names = sorted({k for _, d in self.speech for k in d})
        return {n: [(fr, float(d.get(n, 0.0))) for fr, d in self.speech] for n in names}


def _plain(v):
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def _window(name, w):
    if not (len(w) == 2 and all(isinstance(x, int) for x in w) and w[0] < w[1]):
        raise ValueError(f"{name} must be an increasing [start, end] frame pair")


def validate(cfg: MotionConfig) -> MotionConfig:
    if not cfg.frame_start < cfg.frame_end:
        raise ValueError("frame_start must precede frame_end")
    _window("fold_hold", cfg.fold_hold)
    if not cfg.fold_hold[0] <= cfg.fold_frame <= cfg.fold_hold[1]:
        raise ValueError("fold_frame must lie inside fold_hold")
    for side in ("l", "r"):
        for label, w in (("fold_in", cfg.fold_in.get(side)), ("unfold", cfg.unfold.get(side))):
            if w is None:
                raise ValueError(f"{label} needs a window for side {side}")
            _window(f"{label}.{side}", w)
        if not (cfg.frame_start < cfg.fold_in[side][0] and cfg.fold_in[side][1] <= cfg.fold_hold[0]):
            raise ValueError(f"fold_in.{side} must start after frame_start and end by fold_hold start")
        if not (cfg.fold_hold[1] <= cfg.unfold[side][0] and cfg.unfold[side][1] < cfg.frame_end):
            raise ValueError(f"unfold.{side} must start after fold_hold and end before frame_end")
    if not 0.0 <= cfg.neck_share < 1.0:
        raise ValueError("neck_share must be in [0, 1)")
    quiet = (cfg.frame_start, cfg.fold_frame, cfg.frame_end)
    frames = [f for f, _ in cfg.yaw_keys]
    if frames != sorted(frames) or any(abs(d) > 35.0 for _, d in cfg.yaw_keys):
        raise ValueError("yaw_keys must be in frame order with |yaw| <= 35 degrees")
    if cfg.yaw_keys and (cfg.yaw_keys[0][1] != 0.0 or cfg.yaw_keys[-1][1] != 0.0):
        raise ValueError("yaw_keys must start and end at 0 degrees")
    if cfg.yaw_keys and any(cfg.yaw_keys[0][0] < q < cfg.yaw_keys[-1][0] for q in quiet):
        raise ValueError("yaw_keys may not span the start, fold or end frame")
    for peak, sides in cfg.blinks:
        if not sides or any(s not in cfg.blink_keys for s in sides):
            raise ValueError(f"blink sides must be drawn from {sorted(cfg.blink_keys)}")
        if any(peak - 2 <= q <= peak + 4 for q in quiet):
            raise ValueError("blinks may not overlap the start, fold or end frame")
    if not 0 < cfg.speech_max <= 0.5:
        raise ValueError("speech_max must keep speech keys mild (0 < speech_max <= 0.5)")
    sp = [f for f, _ in cfg.speech]
    if sp != sorted(sp):
        raise ValueError("speech keys must be in frame order")
    for f, d in cfg.speech:
        if any(not (0.0 <= v <= cfg.speech_max) for v in d.values()):
            raise ValueError(f"speech value at frame {f} exceeds speech_max {cfg.speech_max}")
    if cfg.speech and (cfg.speech[0][1] or cfg.speech[-1][1]):
        raise ValueError("speech must start and end with an empty (all-zero) key")
    if cfg.speech and any(cfg.speech[0][0] < q < cfg.speech[-1][0] for q in quiet):
        raise ValueError("speech keys may not span the start, fold or end frame")
    if not cfg.arc_candidates:
        raise ValueError("arc_candidates needs at least one variant")
    for a in cfg.arc_candidates:
        if not (0 < a.flex_end <= 1 and 0 <= a.twist_start < 1 and 0 <= a.digit_start < 1):
            raise ValueError(f"arc {a.name}: flex_end in (0,1], twist_start and digit_start in [0,1)")
    for name in ("path_tolerance_deg", "max_step_deg", "reopen_tolerance_m", "tear_stretch"):
        v = getattr(cfg, name)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be positive")
    return cfg


def _arc(d: dict) -> ArcVariant:
    unknown = set(d) - {f.name for f in fields(ArcVariant)}
    if unknown:
        raise ValueError(f"unknown arc keys: {sorted(unknown)}")
    return ArcVariant(**d)


def from_dict(data: dict) -> MotionConfig:
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    data = dict(data)
    unknown = set(data) - {f.name for f in fields(MotionConfig)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if "arc_candidates" in data:
        data["arc_candidates"] = tuple(_arc(a) for a in data["arc_candidates"])
    if "speech" in data:
        data["speech"] = tuple((int(f), dict(d)) for f, d in data["speech"])
    for key in ("yaw_keys", "blinks"):
        if key in data:
            data[key] = tuple(tuple(x) for x in data[key])
    for key in ("fold_hold", "twist_axis", "elbow_flexion_range", "forearm_twist_range"):
        if key in data:
            data[key] = tuple(data[key])
    for key in ("fold_in", "unfold"):
        if key in data:
            data[key] = {k: tuple(v) for k, v in data[key].items()}
    return validate(replace(MotionConfig(), **data))


def load_config(path: Path | None) -> MotionConfig:
    if path is None:
        return MotionConfig()
    return from_dict(json.loads(Path(path).read_text()))
