"""Pure pose schedule and quaternion continuity helpers for assembly animation."""
from __future__ import annotations

import math


def pose_schedule() -> dict[int, str]:
    """Return the 48-frame neutral, fitted-reference hold, and release schedule."""
    return {frame: ("neutral" if frame <= 10 else
                    "reference" if 17 <= frame <= 23 else "release")
            for frame in range(1, 49)}


def shortest_quaternion(reference, candidate):
    """Normalize candidate and choose the equivalent sign nearest reference."""
    values = tuple(float(value) for value in (*reference, *candidate))
    if len(values) != 8 or not all(math.isfinite(value) for value in values):
        raise ValueError("quaternions must be finite non-zero values")
    ref, quat = values[:4], values[4:]
    ref_length = math.sqrt(sum(value * value for value in ref))
    length = math.sqrt(sum(value * value for value in quat))
    if ref_length <= 1e-12 or length <= 1e-12:
        raise ValueError("quaternions must be finite non-zero values")
    ref = tuple(value / ref_length for value in ref)
    quat = tuple(value / length for value in quat)
    if sum(a * b for a, b in zip(ref, quat)) < 0.0:
        quat = tuple(-value for value in quat)
    return quat
