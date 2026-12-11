"""5 路对比：流 hidden 距保序对齐句槽距；解冻 FrameTokenPool（冻 bottom MoE）。

每步 (anchor, positive, n1, n2, n3) 五条帧序列
  d_slot(a,p) < d_slot(a,ni) → multi-neg margin + soft dist + 轻量 in-batch InfoNCE
支持 --resume 追加训练（存 model + opt + hist + split）

单卡：
  python step3_train_5way.py --epochs 60 --gpus 0
多卡（一组 5/10 个视频仍在同一张卡上，卡与卡之间分不同的组）：
  python step3_train_5way.py --epochs 60 --gpus 0,1,2,3
只用译文建的近邻和社区：
  python step3_train_5way.py --text-source translation --epochs 60 --gpus 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from community_quality import load_raw_l2, snapshot_teacher
from eval_frame_token_pool_full_knn import list_videos
from model_frame_token_pool import FrameTokenPool
from model_moe_seq_neighbor import GRID, N_EXPERT, SeqNeighborMoE, TOP_K
from train_frame_token_pool import cache_video
from train_stream_align_slot_comm import MAX_T, eval_knn_recall
from train_stream_contrast_slot_knn import knn_comm_acc
from pkg_paths import (
    BOTTOM_CKPT,
    CACHE_DIR,
    DEVICE,
    POOL_CKPT,
    SEED,
    ensure_dirs,
    slot_run_paths,
)

# 默认是 orth。真正用哪一套，由 --text-source 在 main 里调用 slot_run_paths 决定。
# translation 会换成带 _translation 的近邻、社区和权重，不会写进 orth 这套文件。
PATHS = slot_run_paths("orth")
COMM = PATHS["comm_l2"]
KNN = PATHS["knn"]
CKPT = PATHS["ckpt"]
CKPT_LAST = PATHS["ckpt_last"]
SUMMARY = PATHS["summary"]
PNG = PATHS["png"]

D_MODEL = 128
N_LAYER = 2
N_HEAD = 4
EPOCHS_DEFAULT = 60
# [改动] BATCH 是每张卡上的组数。4 张卡同时训练时，一步总共处理 卡数×BATCH 组。
# 一组视频（1 锚 + 1 正 + N_NEG 负）始终留在同一张卡上，不会被拆开。
BATCH = 48  # 单卡时一步的组数；每组视频数 = 1+1+N_NEG， 原12
N_NEG = 8  # 负样本个数，原来是 3。一组视频数 = 1 锚 + 1 正 + N_NEG
COMBOS_PER = 2  # each anchor yields this many 5-combos per epoch → more samples
LR_POOL = 5e-5
LR_STREAM = 2e-4
MARGIN = 0.3
TEMP = 0.07
HOLDOUT = 0.2
MAX_T_CACHE = 24
W_FRAME = 0.5
W_STREAM = 1.0
W_DIST = 0.25
W_NCE = 0.35  # in-batch InfoNCE on stream (a↔p as positives)
# [改动] 社区质量软标签的 KL 权重。和上面的对比损失加在同一次反传里。
# 0.35 和 InfoNCE 同一量级：质量会参与更新，但不会盖过近邻要拉开的要求。
W_KL = 0.35
# [改动] 每个训练步从这一步已经编码出来的流向量里取 50 条，做质量 KL。
KL_STREAMS = 50


class StreamEncoder(nn.Module):
    def __init__(self, d_in: int = D_MODEL, d_model: int = D_MODEL):
        super().__init__()
        self.proj = nn.Identity() if d_in == d_model else nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, MAX_T, d_model))
        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=N_HEAD,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=N_LAYER)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, pad):
        x = self.proj(h) + self.pos[:, : h.size(1)]
        y = self.encoder(x, src_key_padding_mask=pad)
        y = self.norm(y)
        m = (~pad).float().unsqueeze(-1)
        z = (y * m).sum(1) / m.sum(1).clamp(min=1.0)
        return F.normalize(z, dim=-1)


class JointTriplet(nn.Module):
    def __init__(self, pool: FrameTokenPool):
        super().__init__()
        self.pool = pool
        self.stream = StreamEncoder(pool.d_model, D_MODEL)

    def forward(self, packs: list[list[dict]]):
        # [改动] 多卡 DDP 必须走 forward，反传时才会把各卡梯度加总平均。
        return self.encode_stream(packs)

    def encode_frames_batch(self, frames: list[dict]):
        if not frames:
            raise ValueError("empty frames")
        B = len(frames)
        Fdim = frames[0]["x"].shape[1]
        Nm = max(len(f["x"]) for f in frames)
        device = next(self.pool.parameters()).device
        # [改动] 先在 CPU 上拼成一整块，再一次拷到 GPU。
        # 原来每帧单独 as_tensor(..., device=GPU)，帧数一多 CPU 会一直等。
        x_cpu = torch.zeros(B, Nm, Fdim)
        m_cpu = torch.zeros(B, Nm, dtype=torch.bool)
        for j, f in enumerate(frames):
            n = len(f["x"])
            x_cpu[j, :n] = torch.as_tensor(f["x"])
            m_cpu[j, :n] = True
        if device.type == "cuda":
            x = x_cpu.pin_memory().to(device, non_blocking=True)
            m = m_cpu.pin_memory().to(device, non_blocking=True)
        else:
            x = x_cpu.to(device)
            m = m_cpu.to(device)
        with torch.no_grad():
            H = self.pool.bottom.tok(x)
            pad = ~m
            for layer in self.pool.bottom.layers:
                H = layer(H, key_padding_mask=pad)
            H = H.detach()
        q = self.pool.frame_query.expand(B, -1, -1)
        ctx, _ = self.pool.pool(q, H, H, key_padding_mask=pad, need_weights=False)
        z = self.pool.out(self.pool.norm(q + ctx).squeeze(1))
        return F.normalize(z, dim=-1)

    def encode_stream(self, packs: list[list[dict]]):
        B = len(packs)
        lengths = [len(p) for p in packs]
        T = min(max(lengths), MAX_T)
        flat_frames, owners = [], []
        for b, p in enumerate(packs):
            take = (
                np.linspace(0, len(p) - 1, T).astype(int)
                if len(p) > T
                else np.arange(len(p))
            )
            for ti, fi in enumerate(take):
                flat_frames.append(p[int(fi)])
                owners.append((b, ti))
        zs = []
        chunk = 512
        for i in range(0, len(flat_frames), chunk):
            zs.append(self.encode_frames_batch(flat_frames[i : i + chunk]))
        z_all = torch.cat(zs, 0)
        d = z_all.size(-1)
        device = z_all.device
        seq = torch.zeros(B, T, d, device=device)
        pad = torch.ones(B, T, dtype=torch.bool, device=device)
        # [改动] 用下标一次把整段序列写入 GPU，不再逐帧赋值。
        if owners:
            b_idx = torch.tensor([b for b, _ in owners], device=device, dtype=torch.long)
            t_idx = torch.tensor([t for _, t in owners], device=device, dtype=torch.long)
            seq[b_idx, t_idx] = z_all
            pad[b_idx, t_idx] = False
        m = (~pad).float().unsqueeze(-1)
        z_f = F.normalize((seq * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1)
        z_s = self.stream(seq, pad)
        return z_f, z_s


def load_pool(device):
    bpack = torch.load(BOTTOM_CKPT, map_location="cpu", weights_only=False)
    bottom = SeqNeighborMoE(
        int(bpack["d_feat"]),
        int(bpack.get("d_model", 128)),
        N_EXPERT,
        GRID,
        top_k=int(bpack.get("top_k", TOP_K)),
    )
    bottom.load_state_dict(bpack["model"], strict=False)
    pool = FrameTokenPool(bottom)
    pp = torch.load(POOL_CKPT, map_location="cpu", weights_only=False)
    pool.load_state_dict(pp["model"], strict=True)
    pool.freeze_bottom(True)
    pool.to(device)
    pool.bottom.eval()
    return pool


def cos_dist(a, b):
    return 1.0 - (a * b).sum(-1)


def multi_neg_margin(za, zp, zn, margin=MARGIN):
    """za [B,D], zp [B,D], zn [B,N,D] → mean relu(d_ap - d_an + m)"""
    dp = cos_dist(za, zp)  # [B]
    # zn: [B,N,D]
    dn = 1.0 - (zn * za.unsqueeze(1)).sum(-1)  # [B,N]
    loss = F.relu(dp.unsqueeze(1) - dn + margin).mean()
    gap = (dn - dp.unsqueeze(1)).mean()
    return loss, dp.detach(), gap.detach()


def soft_dist_multi(za, zp, zn, d_ap, d_an):
    """d_ap [B], d_an [B,N]"""
    dp = cos_dist(za, zp)
    dn = 1.0 - (zn * za.unsqueeze(1)).sum(-1)
    return F.mse_loss(dp, d_ap) + F.mse_loss(dn, d_an)


def infonce_ap(z_a, z_p, temp=TEMP):
    """Treat (a_i, p_i) as positives among 2B in-batch vectors."""
    z = torch.cat([z_a, z_p], 0)
    B = z_a.size(0)
    sim = z @ z.T / temp
    sim = sim.masked_fill(torch.eye(2 * B, device=z.device, dtype=torch.bool), -1e9)
    labels = torch.arange(B, device=z.device)
    labels = torch.cat([labels + B, labels], 0)
    return F.cross_entropy(sim, labels)


def build_neighbor_tables(keep_global, knn_idx, knn_dist):
    g2l = {int(g): i for i, g in enumerate(keep_global)}
    tables = []
    for gid in keep_global:
        rows = []
        for r in range(knn_idx.shape[1]):
            jg = int(knn_idx[gid, r])
            if jg in g2l and g2l[jg] != g2l[int(gid)]:
                rows.append((g2l[jg], float(knn_dist[gid, r])))
        rows.sort(key=lambda t: t[1])
        seen, uniq = set(), []
        for j, d in rows:
            if j not in seen:
                seen.add(j)
                uniq.append((j, d))
        tables.append(uniq)
    return tables


def sample_five(a, tables, n_all, rng, n_neg=N_NEG):
    """Return p, negs[n_neg], d_ap, d_an[n_neg] with d_an_i > d_ap."""
    nbrs = tables[a]
    ban = {a}

    def rand_far(exclude, d_min):
        cand = [i for i in range(n_all) if i not in exclude]
        if not cand:
            return (a + 1) % n_all, 1.0
        return int(rng.choice(cand)), max(1.0, d_min + 0.2)

    if not nbrs:
        others = [i for i in range(n_all) if i != a]
        pick = rng.choice(others, size=1 + n_neg, replace=False)
        p = int(pick[0])
        negs = [int(x) for x in pick[1:]]
        return p, negs, 0.25, [0.5 + 0.15 * k for k in range(n_neg)]

    mid = max(1, len(nbrs) // 2)
    p, d_p = nbrs[int(rng.integers(0, mid))]
    ban |= {p} | {j for j, _ in nbrs[:mid]}

    far = [(j, d) for j, d in nbrs[mid:] if d > d_p + 1e-6]
    negs, d_ans = [], []
    # prefer farther knn then random
    pool = list(far)
    rng.shuffle(pool)
    for j, d in pool:
        if j in ban:
            continue
        negs.append(j)
        d_ans.append(float(d))
        ban.add(j)
        if len(negs) >= n_neg:
            break
    while len(negs) < n_neg:
        j, d = rand_far(ban, d_p)
        negs.append(j)
        d_ans.append(float(d))
        ban.add(j)
    return p, negs, float(d_p), d_ans


class FiveDS(Dataset):
    """Each anchor × COMBOS_PER → many 5-combos per epoch."""

    def __init__(self, indices, tables, n_all, rng_seed, combos_per=COMBOS_PER):
        self.base = list(indices)
        self.tables = tables
        self.n_all = n_all
        self.combos_per = combos_per
        self.rng = np.random.default_rng(rng_seed)
        self.items = []
        for a in self.base:
            for _ in range(combos_per):
                self.items.append(int(a))

    def reshuffle_epoch(self, ep):
        self.rng = np.random.default_rng(SEED + ep * 10007)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a = self.items[i]
        p, negs, d_ap, d_an = sample_five(a, self.tables, self.n_all, self.rng)
        return a, p, negs, d_ap, d_an


def collate_five(batch):
    a, p, negs, dap, dan = zip(*batch)
    return (
        torch.tensor(a, dtype=torch.long),
        torch.tensor(p, dtype=torch.long),
        torch.tensor(negs, dtype=torch.long),  # [B, N_NEG]
        torch.tensor(dap, dtype=torch.float32),
        torch.tensor(dan, dtype=torch.float32),  # [B, N_NEG]
    )


def ensure_cache(name_list, quiet=False):
    # [改动] quiet=True 时不打印。多卡只有 0 号进程打印，避免四份日志叠在一起。
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    packs = [None] * len(name_list)
    miss = []
    for i, name in enumerate(name_list):
        path = CACHE_DIR / f"{name}.npz"
        if path.exists():
            d = np.load(path, allow_pickle=True)
            packs[i] = [{"x": d[f"x{j}"], "mask": d[f"m{j}"]} for j in range(int(d["n"]))]
        else:
            miss.append(i)
    if not quiet:
        print(f"cache hit={len(name_list) - len(miss)} miss={len(miss)}", flush=True)
    for k, i in enumerate(miss):
        name = name_list[i]
        fr = cache_video(name, max_t=MAX_T_CACHE)
        if fr is None:
            continue
        packs[i] = fr
        payload = {"n": len(fr)}
        for j, f in enumerate(fr):
            payload[f"x{j}"] = f["x"]
            payload[f"m{j}"] = f["mask"]
        np.savez_compressed(CACHE_DIR / f"{name}.npz", **payload)
        if not quiet and (k + 1) % 200 == 0:
            print(f"  cached {k+1}/{len(miss)}", flush=True)
    return packs


def unwrap(model):
    # [改动] DDP 包了一层时，真正的网络在 .module 里。存盘和全量编码用这一层。
    return model.module if isinstance(model, DDP) else model


@torch.no_grad()
def encode_all_streams(model, packs, device, rank=0, world=1):
    # [改动] 全量编码按句子切到各张卡。每张卡只算自己的一段，再加总回完整矩阵。
    # 每个句子只会被一张卡写入，其余卡该行是 0，all_reduce 求和后就是完整结果。
    net = unwrap(model)
    was_training = net.training
    net.eval()
    n = len(packs)
    Zf = torch.zeros(n, D_MODEL, device=device)
    Zs = torch.zeros(n, D_MODEL, device=device)
    valid = [i for i, p in enumerate(packs) if p is not None and len(p) >= 4]
    mine = valid[rank::world]
    bs = 12
    for i0 in range(0, len(mine), bs):
        idxs = mine[i0 : i0 + bs]
        zf, zs = net.encode_stream([packs[i] for i in idxs])
        ii = torch.tensor(idxs, device=device, dtype=torch.long)
        Zf[ii] = zf
        Zs[ii] = zs
    if world > 1:
        dist.all_reduce(Zf, op=dist.ReduceOp.SUM)
        dist.all_reduce(Zs, op=dist.ReduceOp.SUM)
    out_f = Zf.cpu().numpy()
    out_s = Zs.cpu().numpy()
    if was_training:
        net.train()
        net.pool.bottom.eval()
    return out_f, out_s


def use_text_source(source: str):
    """按参数选出 orth 或 translation 的近邻、社区和权重路径。"""
    global PATHS, COMM, KNN, CKPT, CKPT_LAST, SUMMARY, PNG
    PATHS = slot_run_paths(source)
    COMM = PATHS["comm_l2"]
    KNN = PATHS["knn"]
    CKPT = PATHS["ckpt"]
    CKPT_LAST = PATHS["ckpt_last"]
    SUMMARY = PATHS["summary"]
    PNG = PATHS["png"]
    return PATHS


def parse_gpu_ids(text):
    # [改动] 命令行 --gpus 0,1,2,3 解析成编号列表。空字符串表示沿用原来的单卡设置。
    text = (text or "").strip()
    if not text:
        return None
    ids = []
    for part in text.split(","):
        part = part.strip()
        if part == "":
            continue
        ids.append(int(part))
    if not ids:
        return None
    return ids


def relaunch_torchrun(gpu_ids):
    # [改动] 普通 python 启动且指定了多张卡时，换成 torchrun，一张卡一个进程。
    # 子进程里 WORLD_SIZE>1，不会再次进入这里。
    # 用 nvidia-smi 数机器上的卡，不受当前进程 CUDA_VISIBLE_DEVICES 的影响。
    try:
        import subprocess

        listing = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        n = len([ln for ln in listing.splitlines() if ln.startswith("GPU ")])
    except Exception:
        n = torch.cuda.device_count()
    bad = [i for i in gpu_ids if i < 0 or i >= n]
    if bad:
        raise SystemExit(
            f"GPU 编号 {bad} 不存在。当前可见 {n} 张卡，编号从 0 到 {n - 1}。"
        )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(len(gpu_ids)),
        "--master_port",
        env.get("MASTER_PORT", "29531"),
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    print(">>", " ".join(cmd), flush=True)
    print(f">> CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}", flush=True)
    os.execvpe(sys.executable, cmd, env)


def init_device(gpu_ids):
    # [改动] 多进程时用本进程的 LOCAL_RANK（已被 CUDA_VISIBLE_DEVICES 映射到选中的卡）。
    # 单卡时直接用 --gpus 里的那一个编号。
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_env > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, world_env, torch.device(f"cuda:{local_rank}")
    if not torch.cuda.is_available():
        if gpu_ids:
            raise SystemExit("指定了 --gpus，但这台机器没有可用的 CUDA。")
        return 0, 1, torch.device("cpu")
    if gpu_ids:
        if gpu_ids[0] < 0 or gpu_ids[0] >= torch.cuda.device_count():
            raise SystemExit(
                f"GPU 编号 {gpu_ids[0]} 不存在。当前有 {torch.cuda.device_count()} 张卡。"
            )
        dev = torch.device(f"cuda:{gpu_ids[0]}")
        torch.cuda.set_device(dev)
        return 0, 1, dev
    dev = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return 0, 1, dev


def reduce_mean(values, device, world):
    # [改动] 把各卡的 loss / gap 加总后再除以总步数，日志里看到的是 4 张卡的平均。
    total = float(np.sum(values)) if len(values) else 0.0
    count = float(len(values))
    packed = torch.tensor([total, count], device=device, dtype=torch.float32)
    if world > 1:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    return float(packed[0].item() / max(packed[1].item(), 1.0))


def pack_meta(rng, paths):
    comm = np.load(paths["comm_l2"], allow_pickle=True)
    names_comm = [str(x) for x in comm["names"]]
    y1_all = comm["label_l2"].astype(np.int32)  # 改成L2社区
    #y1_all = comm["label_l1"].astype(np.int32)
    knn = np.load(paths["knn"], allow_pickle=True)
    knn_idx = knn["knn_idx"]
    knn_dist = np.where(
        np.isfinite(knn["knn_dist"]), knn["knn_dist"], 1.0
    ).astype(np.float32)

    valid = y1_all >= 0
    names_v = [n for n, ok in zip(names_comm, valid) if ok]
    y1_v = y1_all[valid]
    global_ids = np.flatnonzero(valid)
    u1 = np.unique(y1_v)
    map1 = {int(c): i for i, c in enumerate(u1)}
    y1_dense = np.asarray([map1[int(c)] for c in y1_v], np.int32)

    vid_names = set(list_videos())
    keep_local, keep_global, keep_names = [], [], []
    for li, (name, gid) in enumerate(zip(names_v, global_ids)):
        if name not in vid_names:
            continue
        keep_local.append(li)
        keep_global.append(int(gid))
        keep_names.append(name)
    keep_local = np.asarray(keep_local, np.int32)
    keep_global = np.asarray(keep_global, np.int32)
    y1 = y1_dense[keep_local]
    return keep_names, keep_global, y1, knn_idx, knn_dist, map1


def build_opt(model):
    pool_params = [p for p in model.pool.parameters() if p.requires_grad]
    stream_params = list(model.stream.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": pool_params, "lr": LR_POOL},
            {"params": stream_params, "lr": LR_STREAM},
        ],
        weight_decay=1e-4,
    )
    return opt, pool_params, stream_params


def save_bundle(path, model, opt, ep, hist, best, split, meta):
    torch.save(
        {
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(),
            "ep": ep,
            "hist": hist,
            "best": {
                **{k: best[k] for k in best if k != "state"},
                "state": best.get("state"),
            },
            "split": split,
            "meta": meta,
            "config": {
                "n_neg": N_NEG,
                "margin": MARGIN,
                "batch": BATCH,
                "combos_per": COMBOS_PER,
                "w_nce": W_NCE,
                "w_kl": W_KL,
                "kl_streams": KL_STREAMS,
            },
        },
        path,
    )


def plot_hist(hist, base_rec_s, base_comm_s, title, png_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), dpi=140)
    ep = [h["ep"] for h in hist]
    ax = axes[0]
    ax.plot(ep, [h["slotR_frame"] for h in hist], "o-", ms=3, label="frame")
    ax.plot(ep, [h["slotR_stream"] for h in hist], "s-", ms=3, label="stream")
    ax.axhline(base_rec_s, ls="--", color="#888", label=f"base_s={base_rec_s:.3f}")
    ax.set_title("slot-KNN recall@8")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(ep, [h["comm_frame"] for h in hist], "o-", ms=3, label="frame")
    ax.plot(ep, [h["comm_stream"] for h in hist], "s-", ms=3, label="stream")
    ax.axhline(base_comm_s, ls="--", color="#888", label=f"base_s={base_comm_s:.3f}")
    ax.set_title("comm kNN ACC")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(ep, [h["gap"] for h in hist], "d-", ms=3, color="#54a24b")
    ax.set_title("train gap d_n-d_p")
    ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="resume from last/best ckpt")
    ap.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    ap.add_argument("--ckpt", type=str, default="", help="explicit resume path")
    # [改动] 指定用哪几张卡。一张卡：--gpus 0。四张卡：--gpus 0,1,2,3。
    ap.add_argument(
        "--gpus",
        type=str,
        default="",
        help="用哪些 GPU，例如 0 或 0,1,2,3。多于一张时会自动用 torchrun。",
    )
    # [改动] 默认打开。社区质量软标签和对比损失在同一次训练里更新。
    ap.add_argument(
        "--no-quality-kl",
        action="store_true",
        help="关掉社区质量软标签。默认和对比损失一起训练。",
    )
    ap.add_argument(
        "--text-source",
        choices=["orth", "translation"],
        default="orth",
        help="orth：近邻和社区来自 gloss。translation：只用来自译文的近邻和社区，不读 orth。",
    )
    args = ap.parse_args()
    paths = use_text_source(args.text_source)

    # [改动] 多卡时本进程会被换成 torchrun，下面的训练在子进程里继续。
    gpu_ids = parse_gpu_ids(args.gpus)
    if gpu_ids and len(gpu_ids) > 1 and int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        relaunch_torchrun(gpu_ids)
    rank, world, device = init_device(gpu_ids)

    def say(msg):
        if rank == 0:
            print(msg, flush=True)

    ensure_dirs()
    if not paths["knn"].exists() or not paths["comm_l2"].exists():
        raise SystemExit(
            f"找不到 {paths['knn']} 或 {paths['comm_l2']}。"
            f"请先用 --text-source {args.text_source} 跑完 step1 和 step2。"
        )
    say(
        f"text_source={paths['source']}  knn={paths['knn']}  comm={paths['comm_l2']}"
    )
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)

    say("pack meta…")
    names, keep_global, y1, knn_idx, knn_dist, map1 = pack_meta(rng, paths)
    say(
        f"candidates={len(names)} device={device} world={world} "
        f"gpus={args.gpus or DEVICE}"
    )
    if len(names) == 0:
        from pkg_paths import VIDEO_DIR

        raise SystemExit(
            f"没有找到任何关键点视频，训练无法开始。当前视频目录是 {VIDEO_DIR}。"
            "请先设置 PHOENIX_VIDEO_DIR 指向真正的 npz 目录，再运行。"
        )

    # [改动] 只有 0 号进程补缓存。写完后其他卡再读，避免四个进程同时写同一个 npz。
    say("cache frame packs…")
    if rank == 0:
        packs = ensure_cache(names, quiet=False)
    if world > 1:
        dist.barrier()
    if rank != 0:
        packs = ensure_cache(names, quiet=True)
    # [改动] 等每张卡都把缓存读进内存，再进入后面的梯度同步。
    if world > 1:
        dist.barrier()
    ok = np.asarray([p is not None and len(p) >= 4 for p in packs])
    names = [n for n, o in zip(names, ok) if o]
    packs = [p for p, o in zip(packs, ok) if o]
    keep_global = keep_global[ok]
    y1 = y1[ok]
    N = len(names)
    say(f"usable streams={N}")

    tables = build_neighbor_tables(keep_global, knn_idx, knn_dist)

    resume_path = Path(args.ckpt) if args.ckpt else (
        paths["ckpt_last"] if paths["ckpt_last"].exists() else paths["ckpt"]
    )
    bundle = None
    if args.resume:
        if not resume_path.exists():
            raise FileNotFoundError(f"resume ckpt missing: {resume_path}")
        bundle = torch.load(resume_path, map_location="cpu", weights_only=False)
        say(f"resume ← {resume_path} ep={bundle.get('ep')}")

    if bundle and "split" in bundle:
        train_idx = np.asarray(bundle["split"]["train_idx"], np.int64)
        hold_idx = np.asarray(bundle["split"]["hold_idx"], np.int64)
    else:
        order = rng.permutation(N)
        n_hold = max(1, int(N * HOLDOUT))
        hold_idx = order[:n_hold]
        train_idx = order[n_hold:]
    split = {
        "train_idx": train_idx.tolist(),
        "hold_idx": hold_idx.tolist(),
    }

    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    opt, pool_params, stream_params = build_opt(model)
    say(
        f"train params pool={sum(p.numel() for p in pool_params)} "
        f"stream={sum(p.numel() for p in stream_params)}  "
        f"5-way n_neg={N_NEG} combos_per={COMBOS_PER} batch={BATCH}/gpu world={world}"
    )

    start_ep = 1
    hist = []
    best = {"score": -1.0}

    if bundle is not None:
        model.load_state_dict(bundle["state"], strict=True)
        if "opt" in bundle:
            try:
                opt.load_state_dict(bundle["opt"])
            except Exception as e:
                print(f"opt state skip: {e}", flush=True)
        start_ep = int(bundle.get("ep", 0)) + 1
        hist = list(bundle.get("hist") or [])
        if bundle.get("best") and bundle["best"].get("state") is not None:
            best = dict(bundle["best"])
        say(f"continue from ep{start_ep}  hist_len={len(hist)}")

    # [改动] 多卡：每张卡一份模型，梯度在反传时自动平均。
    if world > 1:
        model = DDP(model, device_ids=[device.index], output_device=device.index)

    end_ep = start_ep + args.epochs - 1 if args.resume else args.epochs
    # fresh run: epochs means total; resume: epochs means additional
    if not args.resume:
        end_ep = args.epochs
        start_ep = 1

    say("eval encode…")
    # [改动] 全量编码和打分都带上 device / rank，打分在对应的 GPU 上算。
    zf0, zs0 = encode_all_streams(model, packs, device, rank, world)
    base_rec_f = eval_knn_recall(zf0, knn_idx, keep_global, k=8, device=device)
    base_rec_s = eval_knn_recall(zs0, knn_idx, keep_global, k=8, device=device)
    base_comm_s = knn_comm_acc(zs0, y1, train_idx, hold_idx, k=15, device=device)
    say(
        f"[start] slotR@8 f/s={base_rec_f:.3f}/{base_rec_s:.3f}  "
        f"comm-kNN_s={base_comm_s:.3f}  next_ep={start_ep}..{end_ep}"
    )

    # [改动] 用开训前的流向量画第一轮的社区圆，得到软标签。
    # 圆心不参与反传。每个 epoch 结束会用新的流向量重画，所以质量跟着模型变。
    use_quality = not args.no_quality_kl
    router, teacher = None, None
    raw_y = None
    if use_quality:
        raw_y = load_raw_l2(names, paths["comm_l2"])
        router, teacher, qinfo = snapshot_teacher(
            zs0, raw_y, train_idx, device, keep_global, knn_idx, knn_dist
        )
        say(
            f"质量软标签已接上训练  社区圆={qinfo['n_circles']}  "
            f"tau={qinfo['tau']:.4f}  样本距离tau_d={qinfo['tau_d']:.4f}  "
            f"λ={qinfo['lambda']:.3f}  每步{KL_STREAMS}条流  KL权重={W_KL}"
        )

    ds = FiveDS(train_idx, tables, N, SEED, COMBOS_PER)
    n_samples = len(ds)
    # [改动] 多卡时按进程切开训练样本，每个进程只拿自己的那一份组。
    sampler = None
    if world > 1:
        sampler = DistributedSampler(
            ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True
        )
    say(
        f"samples/epoch={n_samples} (=train {len(train_idx)} × {COMBOS_PER})"
        + (f"  per-gpu≈{sampler.num_samples}" if sampler is not None else "")
    )

    meta = {
        "method": (
            "5-way multi-neg + NCE + community-quality KL"
            if use_quality
            else "5-way multi-neg margin + soft dist + in-batch NCE; unfreeze pool head"
        ),
        "quality_kl": use_quality,
        "w_kl": W_KL if use_quality else 0.0,
        "n_streams": N,
        "n_neg": N_NEG,
        "margin": MARGIN,
        "combos_per": COMBOS_PER,
        "world_size": world,
        "gpus": args.gpus,
        "text_source": args.text_source,
        "map1": {str(k): int(v) for k, v in map1.items()},
    }

    say("=== 5-way train ===")
    raw = unwrap(model)
    for ep in range(start_ep, end_ep + 1):
        # [改动] 各卡用不同随机种子抽负样本，避免四张卡抽出同一批组合。
        ds.reshuffle_epoch(ep + rank * 100003)
        if sampler is not None:
            sampler.set_epoch(ep)
        loader = DataLoader(
            ds,
            batch_size=BATCH,
            shuffle=(sampler is None),
            sampler=sampler,
            collate_fn=collate_five,
            drop_last=True,
            num_workers=0,
        )
        n_batch = torch.tensor([len(loader)], device=device)
        if world > 1:
            dist.all_reduce(n_batch, op=dist.ReduceOp.MIN)
        if int(n_batch.item()) == 0:
            raise SystemExit(
                f"每张卡的样本不够一个 batch（BATCH={BATCH}）。请把 BATCH 改小。"
            )
        model.train()
        raw.pool.bottom.eval()
        losses, gaps, nce_l, kl_l = [], [], [], []
        for a_i, p_i, n_i, dap, dan in loader:
            # n_i [B, N_NEG]
            B = a_i.size(0)
            ids = torch.cat([a_i, p_i, n_i.reshape(-1)], 0).tolist()
            # [改动] 先清梯度再前向。调用 model(...) 走 DDP.forward，一组视频仍在本卡上一起编码。
            opt.zero_grad()
            zf, zs = model([packs[i] for i in ids])
            zf_a, zf_p = zf[:B], zf[B : 2 * B]
            zf_n = zf[2 * B :].view(B, N_NEG, -1)
            zs_a, zs_p = zs[:B], zs[B : 2 * B]
            zs_n = zs[2 * B :].view(B, N_NEG, -1)
            dap = dap.to(device)
            dan = dan.to(device)

            lf, _, _ = multi_neg_margin(zf_a, zf_p, zf_n, MARGIN)
            ls, _, gap = multi_neg_margin(zs_a, zs_p, zs_n, MARGIN)
            ld = soft_dist_multi(zs_a, zs_p, zs_n, dap, dan)
            ln = infonce_ap(zs_a, zs_p, TEMP)
            loss = W_FRAME * lf + W_STREAM * ls + W_DIST * ld + W_NCE * ln
            lk = None
            if teacher is not None:
                # [改动] 从本步刚刚编码出的流向量里取 50 条。
                # 这 50 条和对比损失共用同一次 loss.backward，流编码器被两件事一起拉动：
                # 近邻要分开，同时这 50 条在 3 个社区上的质量要靠近当前软标签。
                n_kl = min(KL_STREAMS, zs.size(0))
                kl_idx = torch.as_tensor(ids[:n_kl], device=device, dtype=torch.long)
                # 下标用来加上这 50 句固定的词槽距离票。社区项仍从当前流向量算出。
                log_p = router.logits(zs[:n_kl], kl_idx).log_softmax(dim=-1)
                lk = F.kl_div(log_p, teacher[kl_idx], reduction="batchmean")
                if not torch.isfinite(lk):
                    raise RuntimeError(f"ep{ep} 的社区质量 KL 不是有限数，已停止")
                loss = loss + W_KL * lk

            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], 1.0
            )
            opt.step()
            losses.append(float(loss.detach()))
            gaps.append(float(gap))
            nce_l.append(float(ln.detach()))
            kl_l.append(float(lk.detach()) if lk is not None else 0.0)

        zf, zs = encode_all_streams(model, packs, device, rank, world)
        rec_f = eval_knn_recall(zf, knn_idx, keep_global, k=8, device=device)
        rec_s = eval_knn_recall(zs, knn_idx, keep_global, k=8, device=device)
        rec3_s = eval_knn_recall(zs, knn_idx, keep_global, k=3, device=device)
        hold_kl = 0.0
        if teacher is not None:
            # 留出集没参与抽训练组。用本轮的软标签看这些句子还跟不跟得上。
            with torch.no_grad():
                z_end = torch.as_tensor(zs, device=device)
                hidx = torch.as_tensor(hold_idx, device=device, dtype=torch.long)
                log_p = router.logits(z_end[hidx], hidx).log_softmax(dim=-1)
                hold_kl = float(
                    F.kl_div(log_p, teacher[hidx], reduction="batchmean")
                )
            # [改动] 用这一轮更新后的流向量重画圆。样本项仍用原来的词槽距离。
            router, teacher, qinfo = snapshot_teacher(
                zs, raw_y, train_idx, device, keep_global, knn_idx, knn_dist
            )
        comm_f = knn_comm_acc(zf, y1, train_idx, hold_idx, k=15, device=device)
        comm_s = knn_comm_acc(zs, y1, train_idx, hold_idx, k=15, device=device)
        # [改动] loss / gap / nce 先在各卡之间加总再平均，四张卡的日志才一致。
        row = {
            "ep": ep,
            "loss": reduce_mean(losses, device, world),
            "gap": reduce_mean(gaps, device, world),
            "nce": reduce_mean(nce_l, device, world),
            "kl": reduce_mean(kl_l, device, world),
            "hold_kl": hold_kl,
            "slotR_frame": rec_f,
            "slotR_stream": rec_s,
            "slotR3_stream": rec3_s,
            "comm_frame": comm_f,
            "comm_stream": comm_s,
        }
        hist.append(row)
        say(
            f"ep{ep:03d} loss={row['loss']:.4f} gap={row['gap']:.3f} nce={row['nce']:.3f}  "
            f"kl={row['kl']:.3f} holdKL={hold_kl:.3f}  "
            f"R@3/8 s={rec3_s:.3f}/{rec_s:.3f}  comm f/s={comm_f:.3f}/{comm_s:.3f}"
        )
        score = rec_s + 0.5 * rec_f + 0.5 * (comm_s + comm_f) + 0.15 * row["gap"]
        if score > best.get("score", -1.0):
            best = {
                "score": score,
                "ep": ep,
                "slotR_frame": rec_f,
                "slotR_stream": rec_s,
                "comm_frame": comm_f,
                "comm_stream": comm_s,
                "gap": row["gap"],
                "state": {
                    k: v.detach().cpu().clone()
                    for k, v in raw.state_dict().items()
                },
            }

        # [改动] 只有 0 号进程写权重，写完再等其他卡，避免下一个 epoch 的梯度同步对不上。
        if rank == 0:
            save_bundle(paths["ckpt_last"], raw, opt, ep, hist, best, split, meta)
            if best.get("state") is not None:
                torch.save(
                    {
                        "state": best["state"],
                        "opt": opt.state_dict(),
                        "ep": best["ep"],
                        "hist": hist,
                        "best": best,
                        "split": split,
                        "meta": meta,
                        "summary_metrics": {
                            k: best[k]
                            for k in (
                                "ep",
                                "slotR_frame",
                                "slotR_stream",
                                "comm_frame",
                                "comm_stream",
                                "gap",
                                "score",
                            )
                        },
                    },
                    paths["ckpt"],
                )
        if world > 1:
            dist.barrier()

    # baseline from first hist or start eval
    if rank == 0:
        first = hist[0] if hist else {}
        summary = {
            **meta,
            "start_slotR_frame": base_rec_f,
            "start_slotR_stream": base_rec_s,
            "start_comm_stream": base_comm_s,
            "best_ep": best.get("ep"),
            "best_slotR_frame": best.get("slotR_frame"),
            "best_slotR_stream": best.get("slotR_stream"),
            "best_comm_frame": best.get("comm_frame"),
            "best_comm_stream": best.get("comm_stream"),
            "best_gap": best.get("gap"),
            "last_ep": hist[-1]["ep"] if hist else None,
            "last_gap": hist[-1]["gap"] if hist else None,
            "n_samples_per_epoch": n_samples,
            "hist": hist,
            "first_row": first,
        }
        paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        plot_hist(
            hist,
            base_rec_s,
            base_comm_s,
            (
                f"5-way + community quality KL ({paths['source']})"
                if use_quality
                else f"5-way multi-neg + NCE ({paths['source']})"
            ),
            paths["png"],
        )
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        "start_slotR_stream",
                        "start_comm_stream",
                        "best_ep",
                        "best_slotR_stream",
                        "best_comm_stream",
                        "best_gap",
                        "last_ep",
                        "last_gap",
                        "n_samples_per_epoch",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
        print(f"→ {paths['png']}", flush=True)
        print(f"→ best {paths['ckpt']}", flush=True)
        print(f"→ last {paths['ckpt_last']}  (use --resume)", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
