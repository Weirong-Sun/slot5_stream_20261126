"""Shim: paths + hand landmark slices (no SOM training deps)."""
from __future__ import annotations

from pkg_paths import CSV_PATH, VIDEO_DIR  # noqa: F401

LEFT_SLICE = slice(9, 30)
RIGHT_SLICE = slice(30, 51)
