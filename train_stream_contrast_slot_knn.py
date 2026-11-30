"""Community kNN accuracy helper."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def knn_comm_acc(Z, y, train_idx, hold_idx, k=15, device=None):
    # [改动] 句向量的相似度乘法和 topk 放到 GPU。
    # 每个验证句只在 k 个近邻里投票，这段很小，算完再拿回 CPU。
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if len(hold_idx) == 0 or len(train_idx) == 0:
        return 0.0
    Zt = F.normalize(
        torch.as_tensor(np.asarray(Z[train_idx], np.float32), device=device), dim=-1
    )
    Zh = F.normalize(
        torch.as_tensor(np.asarray(Z[hold_idx], np.float32), device=device), dim=-1
    )
    yt = np.asarray(y[train_idx])
    sim = Zh @ Zt.T
    top = sim.topk(min(k, Zt.size(0)), dim=-1).indices.detach().cpu().numpy()
    hit = 0
    for i, nbrs in enumerate(top):
        labs = yt[nbrs]
        vals, cnts = np.unique(labs, return_counts=True)
        pred = vals[cnts.argmax()]
        if pred == y[hold_idx[i]]:
            hit += 1
    return hit / max(len(hold_idx), 1)
