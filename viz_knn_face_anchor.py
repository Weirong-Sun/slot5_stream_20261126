"""Slim face anchor (no layout viz deps)."""
from __future__ import annotations

import numpy as np

from viz_frame_attr_knn_multiview import W_MIN


def face_anchor_xy(xy, conf):
    mask = conf >= W_MIN
    face = mask.copy()
    face[3:] = False
    if not face.any():
        face = mask
    c = xy[face].mean(0) if face.any() else np.zeros(2)
    return xy - c, c
