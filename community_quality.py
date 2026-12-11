"""社区质量：用流向量到社区圆心的距离，做成 3 个社区的软标签。

第 1 步只产生词槽近邻，第 2 步只产生硬标签（每句一个社区号）。
软标签在第 3 步的训练循环里使用，不单独再训一遍：

    每个 epoch 开始时，用当前流向量给每个社区画一个圆，得到老师软标签。
    每个训练步里，对比损失和 KL 加在一起，一次反传同时更新流编码器。
    下一个 epoch 再用更新后的流向量重画圆，所以质量会跟着模型一起变。

质量的算法
    1. 圆心 = 该社区训练句流向量的平均，再归一化。
    2. 半径 = 这些句子到圆心的余弦距离的 90% 分位。半径只用来看中心还是边缘。
    3. 社区项 = 流向量和圆心的余弦相似度 / tau。
       tau 取「最近的圆和第三近的圆」余弦差的中位数再除以 2。
    4. 样本项 = 这句话的词槽近邻里，属于该社区的句子的权重之和。
       权重 = exp(-词槽距离 / tau_d)。词槽距离来自第 1 步，训练过程中不变。
       路由分数 = 社区项 + λ × 样本项。λ 让两项的平均幅度接近。
    5. 每句只留分数最高的 3 个社区，在这 3 个上归一化。这就是软标签。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pkg_paths import KNNDIR

# 每句软标签里保留的社区个数。三个圆一起圈住这个点。
TOPK = 3
# 至少 1 句训练样本就保留这个社区的圆心。
# 不足 3 句时，半径改用大社区的典型半径，避免一个点把圆缩成 0。
MIN_MEMBERS = 1


class CommunityRouter(nn.Module):
    """把流向量路由到社区。

    分数 = 社区项 + λ × 样本项。
    社区项 = 流向量 · 圆心 / tau。圆心来自上一轮流向量，不参与反传。
    样本项 = 词槽近邻按距离投给各个社区的票，整次训练固定不变。
    优化器只更新流向量，所以对比损失把向量拉开时，样本项仍留在路由分数里。
    """

    def __init__(self, centers: np.ndarray, tau: float, vote: np.ndarray | None = None, lam: float = 0.0):
        super().__init__()
        c = torch.as_tensor(np.asarray(centers, np.float32))
        c = F.normalize(c, dim=-1)
        self.register_buffer("centers", c)
        self.tau = float(tau)
        # vote[i, c] 是句子 i 的词槽近邻投给社区 c 的票。没有样本项时不登记。
        if vote is None:
            self.vote = None
            self.lam = 0.0
        else:
            v = torch.as_tensor(np.asarray(vote, np.float32))
            self.register_buffer("vote", v)
            self.lam = float(lam)

    def logits(self, z: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        """z 是若干句的流向量。index 是这些句子在全体句子里的下标，用来查样本项。"""
        z = F.normalize(z, dim=-1)
        score = z @ self.centers.T / self.tau
        if self.vote is None or self.lam == 0.0:
            return score
        if index is None:
            if z.size(0) != self.vote.size(0):
                raise RuntimeError("带样本距离的路由必须传入句子下标")
            index = torch.arange(z.size(0), device=z.device)
        index = index.to(device=score.device, dtype=torch.long)
        # 样本项不带梯度。流向量只通过社区项回传。
        return score + self.lam * self.vote[index]


def load_raw_l2(names: list[str], comm_path=None) -> np.ndarray:
    """按句子名字取出 L2 社区硬标签，顺序和 names 对齐。"""
    path = Path(comm_path) if comm_path is not None else (KNNDIR / "sentence_slot_communities_l2.npz")
    comm = np.load(path, allow_pickle=True)
    table = {str(n): int(y) for n, y in zip(comm["names"], comm["label_l2"])}
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError(f"社区文件里找不到 {len(missing)} 个句子，例如 {missing[:3]}")
    return np.asarray([table[n] for n in names], np.int32)


def choose_tau(z_train: np.ndarray, centers: np.ndarray) -> float:
    """温度：让最近的圆和第三近的圆在典型句子上差出明显的质量。"""
    cos = z_train @ centers.T
    top3 = np.partition(cos, -TOPK, axis=1)[:, -TOPK:]
    gap = top3.max(axis=1) - top3.min(axis=1)
    tau = float(np.median(gap) / 2.0)
    return max(tau, 0.02)


def fit_circles(z: np.ndarray, raw_y: np.ndarray, train_idx: np.ndarray):
    """用训练集的流向量给每个社区画一个圆。

    返回 comm_ids, centers [C,D], radii [C], tau。
    """
    train_idx = np.asarray(train_idx)
    z_train = z[train_idx]
    y_train = raw_y[train_idx]
    comm_ids, centers, radii = [], [], []
    for cid in sorted(set(int(v) for v in y_train)):
        member = z_train[y_train == cid]
        if len(member) < MIN_MEMBERS:
            continue
        mu = member.mean(axis=0)
        norm = float(np.linalg.norm(mu))
        if norm < 1e-8:
            continue
        mu = (mu / norm).astype(np.float32)
        dist = 1.0 - member @ mu
        if len(member) >= 3:
            radius = float(np.quantile(dist, 0.90))
        else:
            radius = 0.0
        comm_ids.append(cid)
        centers.append(mu)
        radii.append(radius)
    if not centers:
        raise RuntimeError("没有画出任何社区圆，请检查社区标签")
    centers_np = np.stack(centers).astype(np.float32)
    radii_np = np.asarray(radii, np.float32)
    typical = radii_np[radii_np > 0]
    if len(typical) == 0:
        raise RuntimeError("所有社区的训练句都少于 3，无法估计半径")
    typical_radius = float(np.median(typical))
    radii_np = np.where(radii_np > 0, radii_np, typical_radius).astype(np.float32)
    radii_np = np.maximum(radii_np, 1e-3)
    tau = choose_tau(z_train, centers_np)
    return np.asarray(comm_ids, np.int32), centers_np, radii_np, tau


def build_sample_vote(keep_global, knn_idx, knn_dist, raw_y, comm_ids):
    """用固定的词槽距离，给每句的每个社区投一票。

    只统计这句话的词槽近邻。近邻属于哪个社区，票就加到哪个社区上。
    距离越近，票的权重 exp(-距离 / tau_d) 越大。
    返回 vote [句子数, 社区数] 和 tau_d。
    """
    keep_global = np.asarray(keep_global)
    raw_y = np.asarray(raw_y)
    n = len(keep_global)
    n_comm = len(comm_ids)
    col_of = {int(cid): i for i, cid in enumerate(comm_ids)}
    g2l = {int(g): i for i, g in enumerate(keep_global)}
    pairs = []
    for i, gid in enumerate(keep_global):
        gid = int(gid)
        for r in range(knn_idx.shape[1]):
            jg = int(knn_idx[gid, r])
            j = g2l.get(jg)
            if j is None or j == i:
                continue
            dist = float(knn_dist[gid, r])
            if not np.isfinite(dist):
                continue
            col = col_of.get(int(raw_y[j]))
            if col is None:
                continue
            pairs.append((i, col, dist))
    if not pairs:
        raise RuntimeError("词槽近邻没有投出任何社区票，请检查 KNN 和社区标签是否对齐")
    tau_d = max(float(np.median([d for _, _, d in pairs])), 1e-3)
    vote = np.zeros((n, n_comm), np.float32)
    for i, col, dist in pairs:
        vote[i, col] += np.exp(-dist / tau_d)
    return vote, tau_d


def match_sample_scale(z_np, centers, tau, vote):
    """选 λ，让两项里“每句最强的那个分数”平均下来差不多大。

    样本项大部分社区是 0。若用全体平均值，λ 会被这些 0 撑得很大，
    路由就几乎只剩样本距离。这里只比每句的最大值。
    样本项全是 0 时 λ 取 0。
    """
    z = F.normalize(torch.as_tensor(np.asarray(z_np, np.float32)), dim=-1)
    c = F.normalize(torch.as_tensor(np.asarray(centers, np.float32)), dim=-1)
    community = (z @ c.T) / float(tau)
    sample = torch.as_tensor(np.asarray(vote, np.float32))
    has = sample.sum(dim=1) > 0
    if not bool(has.any()):
        return 0.0
    sample_amp = float(sample[has].amax(dim=1).mean())
    if sample_amp < 1e-8:
        return 0.0
    community_amp = float(community[has].abs().amax(dim=1).mean().clamp(min=1e-6))
    return community_amp / sample_amp


def build_teacher(z: torch.Tensor, router: CommunityRouter):
    """由当前流向量和固定样本项做成软标签快照。快照本身不带梯度。

    z 必须是全部句子、按下标 0..N-1 排列。分数里已经加上样本项。
    只保留每句分数最高的 3 个社区，概率在这 3 个上归一化。
    """
    with torch.no_grad():
        score = router.logits(z)
        top_score, top_col = score.topk(TOPK, dim=-1)
        top_prob = top_score.softmax(dim=-1)
        teacher = torch.zeros_like(score)
        teacher.scatter_(1, top_col, top_prob)
    return teacher, top_col, top_prob


def snapshot_teacher(
    z_np: np.ndarray,
    raw_y: np.ndarray,
    train_idx,
    device,
    keep_global=None,
    knn_idx=None,
    knn_dist=None,
):
    """画圆，加上词槽距离的样本项，生成这一轮的老师软标签。"""
    comm_ids, centers, radii, tau = fit_circles(z_np, raw_y, train_idx)
    vote, tau_d, lam = None, None, 0.0
    if keep_global is not None and knn_idx is not None and knn_dist is not None:
        vote, tau_d = build_sample_vote(keep_global, knn_idx, knn_dist, raw_y, comm_ids)
        lam = match_sample_scale(z_np, centers, tau, vote)
    router = CommunityRouter(centers, tau, vote, lam).to(device)
    z = torch.as_tensor(np.asarray(z_np, np.float32), device=device)
    teacher, _, _ = build_teacher(z, router)
    info = {
        "n_circles": int(len(comm_ids)),
        "tau": float(tau),
        "radius_min": float(radii.min()),
        "radius_max": float(radii.max()),
        "tau_d": None if tau_d is None else float(tau_d),
        "lambda": float(lam),
    }
    return router, teacher, info
