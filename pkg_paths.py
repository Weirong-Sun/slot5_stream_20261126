"""Package path config. Override with env vars before importing other modules."""
from __future__ import annotations

import os
from pathlib import Path

# Package root = this file's directory
PKG_ROOT = Path(__file__).resolve().parent

# Workspace-style root (data + outputs live here)
ROOT = Path(os.environ.get("SLOT5_ROOT", str(PKG_ROOT))).resolve()

# Raw KP videos: {name}.npz with arrays kp, w
VIDEO_DIR = Path(
    os.environ["PHOENIX_VIDEO_DIR"]
    if os.environ.get("PHOENIX_VIDEO_DIR")
    else (ROOT / "videos")
).resolve()

# Gloss CSV (Phoenix | delimiter, columns include name + gloss/orth)
CSV_PATH = Path(
    os.environ.get("PHOENIX_CSV", str(ROOT / "data" / "PHOENIX-2014-T.train.csv"))
).resolve()

# Outputs
OUT = Path(os.environ.get("SLOT5_OUT", str(ROOT / "out"))).resolve()
KNNDIR = OUT / "slot_knn"
CACHE_DIR = OUT / "triplet_frame_pack_cache"
CKPT_DIR = ROOT / "ckpts"

# Pretrained frame encoder (bottom MoE frozen + pool head)
BOTTOM_CKPT = Path(
    os.environ.get("SLOT5_BOTTOM_CKPT", str(CKPT_DIR / "moe_euclid_rank_neighbor_top2.pt"))
)
POOL_CKPT = Path(
    os.environ.get("SLOT5_POOL_CKPT", str(CKPT_DIR / "frame_token_pool.pt"))
)

DEVICE = os.environ.get("SLOT5_DEVICE", "cuda")
SEED = int(os.environ.get("SLOT5_SEED", "0"))


def ensure_dirs():
    OUT.mkdir(parents=True, exist_ok=True)
    KNNDIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
