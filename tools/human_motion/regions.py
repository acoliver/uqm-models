"""Anatomical region labels and crossing-pair classes, the same rules as scratch/human-lab/fold-fit/evaluate.py.

A vertex takes the region of its largest deform weight; a polygon takes the majority of its vertices' regions
(ties resolve to the alphabetically first label, as numpy.unique orders them). Crossings between regions joined
at a joint (torso-upperarm, upperarm-lowerarm, lowerarm-hand on one side) are diagnostic only; every other pair
except torso-torso and anything with the legs is a non-adjacent crossing.
"""
from __future__ import annotations

import numpy as np

HAND = ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_")
ADJACENT = frozenset(frozenset(p) for s in ("l", "r") for p in (("torso", "upperarm_" + s),
                                                                  ("upperarm_" + s, "lowerarm_" + s),
                                                                  ("lowerarm_" + s, "hand_" + s)))
ARM_REGIONS = ("hand_l", "hand_r", "lowerarm_l", "lowerarm_r", "torso", "upperarm_l", "upperarm_r")


def region_of(bone: str) -> str:
    side = bone[-1] if bone[-2:] in ("_l", "_r") else ""
    if bone.startswith(HAND):
        return "hand_" + side
    if bone.startswith("lowerarm"):
        return "lowerarm_" + side
    if bone.startswith("upperarm"):
        return "upperarm_" + side
    if bone.startswith(("thigh", "calf", "foot", "ball")):
        return "leg"
    return "torso"


def pair_kind(a: str, b: str) -> str:
    if "leg" in (a, b) or a == b == "torso":
        return "skip"
    return "adjacent" if frozenset((a, b)) in ADJACENT else "nonadjacent"


def pair_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def polygon_regions(vertex_regions, polys) -> np.ndarray:
    vreg = np.asarray(vertex_regions, dtype=object)
    out = []
    for p in polys:
        labels, counts = np.unique(vreg[list(p)], return_counts=True)
        out.append(labels[np.argmax(counts)])
    return np.asarray(out, dtype=object)
