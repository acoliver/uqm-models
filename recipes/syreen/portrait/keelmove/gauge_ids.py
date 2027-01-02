"""Canonical Syreen hand and elbow gauge patches exported for renderer tests."""
from pathlib import Path

import numpy as np

with np.load(Path(__file__).with_name("gauge_ids.npz"), allow_pickle=False) as _patches:
    IDS = {name: _patches[name].copy() for name in _patches.files}
