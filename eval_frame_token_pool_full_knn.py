"""List videos + load FrameTokenPool (package paths)."""
from __future__ import annotations

import csv

import torch

from model_frame_token_pool import FrameTokenPool
from model_moe_seq_neighbor import GRID, N_EXPERT, SeqNeighborMoE, TOP_K
from pkg_paths import BOTTOM_CKPT, CSV_PATH, DEVICE, POOL_CKPT, VIDEO_DIR


def list_videos():
    names = []
    with CSV_PATH.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="|"):
            name = r["name"]
            if (VIDEO_DIR / f"{name}.npz").exists():
                names.append(name)
    return sorted(set(names))


def load_model():
    bpack = torch.load(BOTTOM_CKPT, map_location="cpu", weights_only=False)
    bottom = SeqNeighborMoE(
        int(bpack["d_feat"]),
        int(bpack.get("d_model", 128)),
        N_EXPERT,
        GRID,
        top_k=int(bpack.get("top_k", TOP_K)),
    )
    bottom.load_state_dict(bpack["model"], strict=False)
    model = FrameTokenPool(bottom).to(DEVICE)
    pp = torch.load(POOL_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(pp["model"], strict=True)
    model.eval()
    return model
