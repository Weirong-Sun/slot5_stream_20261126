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


def slot_run_paths(source: str = "orth") -> dict[str, Path]:
    """orth 用原来的文件名。translation 加后缀，避免盖掉 orth 的近邻和权重。"""
    if source not in ("orth", "translation"):
        raise ValueError(f"text source must be orth or translation, got {source}")
    tag = "" if source == "orth" else "_translation"
    return {
        "source": source,
        "knn": KNNDIR / f"sentence_slot_knn{tag}.npz",
        "knn_summary": KNNDIR / f"slot_knn_summary{tag}.json",
        "comm": KNNDIR / f"sentence_slot_communities{tag}.npz",
        "comm_l2": KNNDIR / f"sentence_slot_communities_l2{tag}.npz",
        "comm_summary": KNNDIR / f"sentence_slot_communities_l2_summary{tag}.json",
        "ckpt": OUT / f"triplet_frame_stream_slot_knn{tag}.pt",
        "ckpt_last": OUT / f"triplet_frame_stream_slot_knn{tag}_last.pt",
        "summary": OUT / f"triplet_frame_stream_slot_knn{tag}_summary.json",
        "png": OUT / f"triplet_frame_stream_slot_knn{tag}.png",
    }
