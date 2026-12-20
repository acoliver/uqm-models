"""Pass/fail rules the reopened-scene audit applies to measured expression motion."""
import sys
from pathlib import Path

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_transfer.criteria import blink_verdict, isolation_verdict  # noqa: E402


def test_blink_needs_lid_closure_and_hidden_eyeball_on_one_side_only():
    ok = blink_verdict(closure={"a": 0.85, "b": 0.01}, visible={"a": 0.05, "b": 0.6},
                       neutral_visible={"a": 0.62, "b": 0.6})
    assert ok["passed"] and ok["side"] == "a"
    weak = blink_verdict(closure={"a": 0.4, "b": 0.0}, visible={"a": 0.05, "b": 0.6},
                         neutral_visible={"a": 0.62, "b": 0.6})
    assert not weak["passed"]
    still_visible = blink_verdict(closure={"a": 0.9, "b": 0.0}, visible={"a": 0.4, "b": 0.6},
                                  neutral_visible={"a": 0.62, "b": 0.6})
    assert not still_visible["passed"]
    both = blink_verdict(closure={"a": 0.9, "b": 0.5}, visible={"a": 0.0, "b": 0.3},
                         neutral_visible={"a": 0.62, "b": 0.6})
    assert not both["passed"]


def test_isolation_is_judged_against_the_donor_own_motion_in_that_region():
    # the donor's own jawOpen moves its eye region 0.96 mm: matching that is faithful, not leakage
    assert isolation_verdict(recipient_mm=1.0, donor_mm=0.96)["passed"]
    assert not isolation_verdict(recipient_mm=2.0, donor_mm=0.96)["passed"]
    assert isolation_verdict(recipient_mm=0.3, donor_mm=0.0)["passed"]
    assert not isolation_verdict(recipient_mm=0.8, donor_mm=0.0)["passed"]


def test_aperture_is_the_mean_vertical_gap_between_upper_and_lower_paths_mid_opening():
    import numpy as np

    from human_transfer.criteria import aperture_mm

    x = np.linspace(-0.015, 0.015, 9)
    upper = np.column_stack([x, np.zeros(9), 0.004 * (1 - (x / 0.015) ** 2)])
    lower = np.column_stack([x[::-1], np.zeros(9), -0.004 * (1 - (x[::-1] / 0.015) ** 2)])
    co = np.vstack([upper, lower])
    up, lo = np.arange(9), np.arange(9, 18)
    gap = aperture_mm(co, up, lo)
    assert 7.0 < gap < 8.0
    closed = co.copy()
    closed[up, 2] = closed[lo, 2][::-1] + 0.0002
    assert aperture_mm(closed, up, lo) == pytest.approx(0.2, abs=0.01)
