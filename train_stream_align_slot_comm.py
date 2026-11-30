"""Stream eval helpers."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MAX_T = 48


def eval_knn_recall(Z, knn_idx, keep_global, k=8, device=None):
    # [改动] 相似度矩阵和 topk 一次放到 GPU 上算完。
    # 原来在 CPU 上逐句 topk，大约 7000 句每个 epoch 都要重复一遍。
    # 哪些邻居算“对的”仍先在 CPU 上填一张表，再整块拷到 GPU。
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Zt = F.normalize(
        torch.as_tensor(np.asarray(Z, np.float32), device=device), dim=-1
    )
    n = Zt.size(0)
    if n <= 1:
        return 0.0
    g2l = {int(g): i for i, g in enumerate(keep_global)}
    gold = np.zeros((n, n), dtype=bool)
    kk_gold = min(k, knn_idx.shape[1])
    for li, gid in enumerate(keep_global):
        gid = int(gid)
        for r in range(kk_gold):
            jg = int(knn_idx[gid, r])
            lj = g2l.get(jg)
            if lj is not None and lj != li:
                gold[li, lj] = True
    has = gold.any(axis=1)
    if not has.any():
        return 0.0
    gold_t = torch.from_numpy(np.ascontiguousarray(gold)).to(device)
    has_t = torch.from_numpy(np.ascontiguousarray(has)).to(device)
    sim = Zt @ Zt.T
    sim.fill_diagonal_(-1e9)
    pred = sim.topk(min(k, n - 1), dim=1).indices
    hit_row = gold_t.gather(1, pred).any(dim=1)
    hit = int((hit_row & has_t).sum().item())
    tot = int(has_t.sum().item())
    return hit / max(tot, 1)
