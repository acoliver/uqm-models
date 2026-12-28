"""General humanoid character specs and image measurements.

This package is body-model agnostic: it validates JSON character specs and
measures silhouettes without importing or assuming any particular rig.
"""
from __future__ import annotations

from .spec import load_spec, validate_spec

__all__ = ["load_spec", "validate_spec"]
