"""Frame pack cache helpers (KP → node features)."""
from __future__ import annotations

import numpy as np

from pkg_paths import VIDEO_DIR
from viz_frame_attr_knn_multiview import W_MIN, body_normalize, build_node_features
from viz_knn_face_anchor import face_anchor_xy

MAX_T_CACHE = 24


def frame_pack(kp_t, w_t):
    if (w_t >= W_MIN).sum() < 8:
        return None
    xy = body_normalize(kp_t, w_t)
    xy0, _ = face_anchor_xy(xy, w_t)
    pack = build_node_features(xy, w_t)
    vi = np.where(pack["mask"])[0]
    if len(vi) < 6:
        return None
    return {
        "x": pack["full"][vi].astype(np.float32),
        "mask": np.ones(len(vi), dtype=bool),
    }


def cache_video(name, max_t=MAX_T_CACHE):
    d = np.load(VIDEO_DIR / f"{name}.npz")
    kp = np.asarray(d["kp"], np.float32)
    w = np.asarray(d["w"], np.float32)
    T = len(kp)
    ix = np.linspace(0, T - 1, min(max_t, T)).astype(int)
    frames = []
    for t in ix:
        fr = frame_pack(kp[t], w[t])
        if fr is not None:
            frames.append(fr)
    return frames if len(frames) >= 4 else None
