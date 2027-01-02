from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_bakes_keep_native_motion_and_have_closed_phoneme_gaps():
    motion = np.load(ROOT / "keelmove/motion.npz", allow_pickle=False)
    for line in ("003", "040"):
        with np.load(Path(__file__).parent / f"{line}.npz", allow_pickle=False) as data:
            assert set(("v", "oral", "oral_f", "oral_rgb", "indices", "aperture")) <= set(data.files)
            n = len(data["indices"])
            assert data["v"].shape == (n, 18439, 3)
            assert data["oral"].shape[0] == n and data["oral"].shape[2] == 3
            assert data["oral_f"].ndim == 2 and data["oral_f"].shape[1] == 3
            assert data["oral_rgb"].shape == (len(data["oral"][-1]), 3)
            assert data["indices"].dtype.kind in "iu"
            assert data["indices"].min() >= 0 and data["indices"].max() < len(motion["v"])
            assert data["aperture"].shape == (n,)
            assert np.isfinite(data["v"]).all() and np.isfinite(data["oral"]).all()
            assert np.ptp(data["aperture"]) > 0.2
            assert np.any(data["aperture"] < 0.02)
            assert np.any(data["aperture"] > 0.15)
            native = motion["v"][data["indices"]]
            assert np.ptp(np.linalg.norm(data["v"] - native, axis=2)) > 0.1
            assert np.ptp(data["indices"]) > 0
            assert (Path(__file__).parent / f"{line}.wav").is_file()
    # Captain's bilabial P closes across several rendered frames before release.
    with np.load(Path(__file__).parent / "003.npz", allow_pickle=False) as data:
        assert np.all(data["aperture"][20:23] == 0)
        assert np.max(data["aperture"][23:30]) > 0.15
    with np.load(Path(__file__).parent / "040.npz", allow_pickle=False) as data:
        assert np.min(data["aperture"][101:105]) == 0
        assert np.max(data["aperture"][105:114]) > 0.1


def test_003_retiming_preserves_native_integer_frame_selection():
    from wave import open as open_wave
    with open_wave(str(Path(__file__).parent / "003.wav"), "rb") as source:
        duration = source.getnframes() / source.getframerate()
    with np.load(Path(__file__).parent / "003.npz", allow_pickle=False) as data:
        indices = data["indices"]
        assert np.all(np.diff(indices) >= 0)
        assert np.all((indices >= 0) & (indices <= 173))
        assert len(indices) == round(duration * 24)
