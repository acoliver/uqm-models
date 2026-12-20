"""Pass/fail rules for measured expression motion (pure functions; used by the Blender audit)."""
from __future__ import annotations

BLINK_MIN_CLOSURE = 0.6  # lid gap shrinks by at least this fraction
BLINK_MAX_VISIBLE = 0.3  # closing eye keeps at most this fraction of its neutral visible eyeball
OTHER_EYE_MIN_VISIBLE = 0.8  # the other eye keeps at least this fraction
OTHER_EYE_MAX_CLOSURE = 0.15
ISOLATION_TOLERANCE_MM = 0.5  # recipient region motion may exceed the donor's own by at most this


def blink_verdict(closure: dict, visible: dict, neutral_visible: dict) -> dict:
    side = max(closure, key=closure.get)
    other = next(k for k in closure if k != side)
    vis = visible[side] / max(neutral_visible[side], 1e-9)
    other_vis = visible[other] / max(neutral_visible[other], 1e-9)
    passed = (closure[side] >= BLINK_MIN_CLOSURE and vis <= BLINK_MAX_VISIBLE
              and abs(closure[other]) <= OTHER_EYE_MAX_CLOSURE and other_vis >= OTHER_EYE_MIN_VISIBLE)
    return {"passed": bool(passed), "side": side, "closure": closure[side], "other_closure": closure[other],
            "visible_vs_neutral": vis, "other_visible_vs_neutral": other_vis}


def isolation_verdict(recipient_mm: float, donor_mm: float) -> dict:
    return {"passed": bool(recipient_mm <= donor_mm + ISOLATION_TOLERANCE_MM), "recipient_mm": recipient_mm,
            "donor_mm": donor_mm, "tolerance_mm": ISOLATION_TOLERANCE_MM}


def aperture_mm(co, upper, lower) -> float:
    """Mean vertical gap (mm) between an opening's upper and lower margin paths over the middle third of
    its width. Uses the visible margins, so a blink that drapes the lid over the eye reads near zero."""
    import numpy as np

    co = np.asarray(co, float)
    U, L = co[np.asarray(upper)], co[np.asarray(lower)]
    lo, hi = max(U[:, 0].min(), L[:, 0].min()), min(U[:, 0].max(), L[:, 0].max())
    xs = np.linspace(lo, hi, 7)[2:5]
    zu = np.interp(xs, *zip(*sorted(zip(U[:, 0], U[:, 2]))))
    zl = np.interp(xs, *zip(*sorted(zip(L[:, 0], L[:, 2]))))
    return float((zu - zl).mean() * 1000)
