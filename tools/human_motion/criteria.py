"""Pass/fail rules for the reopened motion audit (pure functions; used inside Blender and by the tests).

Thresholds:
- crossings: a frame fails when any region pair has more non-adjacent crossing triangle pairs than the larger of
  the input's neutral and fold counts for that pair (the input's own fold defect is the baseline, not a licence
  to add more anywhere else);
- neck: an edge tears when its length ratio to the neutral pose is >= tear_stretch or <= tear_compress; a frame
  fails with more tears or folded triangles than the input fold;
- blinks reuse human_transfer.criteria: the keyed eye closes by >= 60 % and the other eye by <= 15 %;
- reopen: start, fold and loop-end skin must match the input's evaluated frames within reopen_tolerance_m (raw
  maximum absolute coordinate error, never rounded).
"""
from __future__ import annotations

BLINK_MIN_CLOSURE = 0.6
OTHER_EYE_MAX_CLOSURE = 0.15
KEY_ON = 0.95
KEY_OFF = 0.05
RIGID_TOLERANCE_MM = 0.1  # head-local skin fully weighted to the head bone must match the rest key shape


def new_crossings(counts: dict, baseline: dict) -> dict:
    out = {}
    for pair, n in counts.items():
        extra = int(n) - int(baseline.get(pair, 0))
        if extra > 0:
            out[pair] = extra
    return out


def arc_verdict(per_frame: dict, baseline: dict) -> dict:
    if not per_frame:
        raise ValueError("no frames were measured")
    frames_with_new, worst, by_pair, new_total, max_total = [], (0, None), {}, 0, 0
    for f in sorted(per_frame):
        counts = per_frame[f]
        new = new_crossings(counts, baseline)
        max_total = max(max_total, sum(counts.values()))
        if new:
            frames_with_new.append(f)
            s = sum(new.values())
            new_total += s
            if s > worst[0]:
                worst = (s, f)
            for p, n in new.items():
                by_pair[p] = max(by_pair.get(p, 0), n)
    return {"passed": not frames_with_new, "frames": len(per_frame), "frames_with_new": frames_with_new,
            "worst_frame": worst[1], "worst_new": worst[0], "new_total": new_total, "max_total": max_total,
            "by_pair_max_new": dict(sorted(by_pair.items())), "baseline": dict(baseline)}


def select_candidate(results: list) -> int:
    """First candidate (pre-registered order) with no frame adding crossings, else the one adding the fewest."""
    if not results:
        raise ValueError("no arc candidates were evaluated")
    for i, res in enumerate(results):
        if not res["frames_with_new"]:
            return i
    return min(range(len(results)), key=lambda i: (results[i]["new_total"], i))


def neck_verdict(per_frame: dict, baseline_tears: int, baseline_flipped: int) -> dict:
    if not per_frame:
        raise ValueError("no frames were measured")
    bad = [f for f in sorted(per_frame)
           if per_frame[f]["tears"] > baseline_tears or per_frame[f]["flipped"] > baseline_flipped]
    worst = max(per_frame, key=lambda f: per_frame[f]["max_stretch"])
    return {"passed": not bad, "frames_with_new_tears": bad, "worst_frame": worst,
            "max_stretch": per_frame[worst]["max_stretch"],
            "max_tears": max(v["tears"] for v in per_frame.values()),
            "max_flipped": max(v["flipped"] for v in per_frame.values()),
            "baseline_tears": baseline_tears, "baseline_flipped": baseline_flipped}


def face_frame_failures(m: dict, blink_side: dict) -> list:
    """Rules for one evaluated frame: keyed blinks close their eye, unkeyed eyes stay open, the rigid head carries
    the key shapes unchanged (head-local posed skin equals the same key values at rest), and the pose adds no
    eye/teeth crossings through visible skin beyond those of the same key values at rest."""
    fails = []
    keys, closure = m["keys"], m["closure"]
    for key, eye in blink_side.items():
        v = keys.get(key, 0.0)
        other = next(e for e in closure if e != eye)
        other_key = next((k for k, e in blink_side.items() if e == other), None)
        if v >= KEY_ON and closure[eye] < BLINK_MIN_CLOSURE:
            fails.append(f"frame {m['frame']}: {key}={v:.2f} does not close eye {eye} ({closure[eye]:.2f})")
        if v >= KEY_ON and keys.get(other_key, 0.0) <= KEY_OFF and closure[other] > OTHER_EYE_MAX_CLOSURE:
            fails.append(f"frame {m['frame']}: {key} also closes the other eye {other} ({closure[other]:.2f})")
    for eye in closure:
        key = next((k for k, e in blink_side.items() if e == eye), None)
        if keys.get(key, 0.0) <= KEY_OFF and closure[eye] > OTHER_EYE_MAX_CLOSURE:
            fails.append(f"frame {m['frame']}: eye {eye} closes {closure[eye]:.2f} without its blink key")
    if m["part_crossings"] > m["rest_part_crossings"]:
        fails.append(f"frame {m['frame']}: pose adds visible eye/teeth crossings ({m['part_crossings']} posed vs "
                     f"{m['rest_part_crossings']} for the same keys at rest)")
    if not m["rigid_residual_mm"] <= RIGID_TOLERANCE_MM:
        fails.append(f"frame {m['frame']}: rigid head skin departs {m['rigid_residual_mm']:.3f} mm from the same "
                     f"keys at rest")
    return fails


def reopen_verdict(errors_m: dict, tol_m: float) -> dict:
    failing = sorted(k for k, v in errors_m.items() if not v <= tol_m)
    return {"passed": not failing and bool(errors_m), "errors_m": dict(errors_m), "tolerance_m": tol_m,
            "failing": failing}


def editable_verdict(controls: list, expected: int) -> dict:
    inert = [c["name"] for c in controls if not c["moved_mm"] > 0.0]
    locked = [c["name"] for c in controls if c.get("driven") or c.get("muted") or c.get("slider_max", 1.0) < 1.0]
    return {"passed": len(controls) == expected and not inert and not locked, "count": len(controls),
            "expected": expected, "inert": inert, "locked": locked}


def aggregate(sections: dict, required) -> dict:
    missing = [k for k in required if k not in sections or sections[k] is None]
    failed = [k for k, v in sections.items() if v is not None and not v.get("passed")]
    return {"passed": not missing and not failed, "missing": missing, "failed": failed,
            "sections": {k: bool(v and v.get("passed")) for k, v in sections.items()}}
