"""单独重跑社区质量 KL 的实验脚本。

正式训练不要跑这个文件。软标签和 KL 已经放进 step3_train_5way.py，
`python run_pipeline.py` 会和对比损失一起更新流编码器。
这个文件保留，用来在已经训好的权重上单独复现一次“训完再调”的对照。

第 4 步：社区硬标签 → 带质量的软标签 → KL 蒸馏微调流编码器。

质量在这里的意思
    一个句子已经有一个硬标签（它被划进了哪个 L2 社区）。
    质量再回答一个更细的问题：它站在这个社区的中心，还是站在边上？
    站在边上时，它往往会同时靠近另外一两个社区。

用的算法（三个圆）
    1. 每个社区用「训练集里该社区句子的流向量」求一个圆心。
    2. 半径取这些句子到圆心的余弦距离的 90% 分位。
       半径只用来判断中心还是边缘，不直接当质量。
    3. 句子到某个圆心越近，这个圆给它的分越高：
           分数 = exp(余弦相似度 / tau)
       tau 不是半径。半径只回答“在不在自己圆的边上”。
       tau 看的是：最近的圆和第三近的圆，余弦相似度通常差多少。
       把这个差距除以 2，使最近的圆大约比第三近的圆重 e^2（约 7）倍。
       若直接用半径当 tau，200 多个社区一平均，每个质量都会掉到 1% 附近，
       路由器就分不出 40、20、10。
    4. 只留下分数最高的 3 个社区，把这 3 个分数归一化成概率。
       这就是软标签。三个数可以理解成三个圆各自盖住这个点的程度，
       例如 0.57、0.29、0.14，显示成质量 57、29、14。
       一个圆独大，三个圆的交集就小，点被定得更准。
       三个数接近，说明点落在重叠区，定位模糊。

路由器
    路由器不另学一套分类器。它的方向就是上面那些圆心，训练中固定不动。
    给它 50 个流向量，它报出每个句子最像的社区编号，以及对应的质量。
    质量 = 流向量和该圆心的对齐程度（softmax 后的概率 × 100）。

KL 蒸馏调优
    老师 = 调优前的流向量算出来的 3 社区软标签（固定，不再变）。
    学生 = 调优后的流向量，经过同一个路由器得到的分布。
    损失 = KL(老师 || 学生)。
    只更新流编码器。帧模型和社区圆心都不更新。
    效果是把落在三个圆之外的质量收进这三个圆里，同时保持老师给的比例。

这一步不覆盖原来的训练权重，新文件是：
    out/quality_kl_stream.pt
    out/quality_kl_summary.json
    out/quality_kl_batch50.json
    out/quality_kl.png

运行（单卡，视频目录换成自己的）：
    export PHOENIX_VIDEO_DIR=/path/to/kp_npz_dir
    export CUDA_VISIBLE_DEVICES=4
    python step4_stream_quality_kl.py
"""
from __future__ import annotations

import json
import os

# 必须在导入 pkg_paths 之前准备好视频目录。已经设置过环境变量时，不会覆盖。
os.environ.setdefault(
    "PHOENIX_VIDEO_DIR",
    "/data2/wsun/datasets/mediaPipe_phoenix_train/twoHands_videos",
)

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from community_quality import TOPK, CommunityRouter, build_teacher, fit_circles, load_raw_l2

from step3_train_5way import (
    CKPT_LAST,
    D_MODEL,
    JointTriplet,
    MAX_T,
    ensure_cache,
    load_pool,
    pack_meta,
)
from train_stream_align_slot_comm import eval_knn_recall
from train_stream_contrast_slot_knn import knn_comm_acc
from train_stream_word_ar import load_gloss
from pkg_paths import OUT, SEED

# 每次前向取多少条流。用户要求按 50 条一批交给路由器。
BATCH = 50
# 微调轮数。帧序列只编码一次，每一轮只跑流 Transformer，所以轮数可以少。
EPOCHS = 8
# 比原来的 2e-4 小。这是在已经训好的流编码器上做一次轻调。
LR = 5e-5
SUMMARY_PATH = OUT / "quality_kl_summary.json"
BATCH_PATH = OUT / "quality_kl_batch50.json"
CKPT_PATH = OUT / "quality_kl_stream.pt"
PNG_PATH = OUT / "quality_kl.png"


def say(msg: str) -> None:
    # 每一步都往屏幕打一行，中途出错时能看出停在哪。
    print(msg, flush=True)


def edge_ratio(z: np.ndarray, raw_y: np.ndarray, comm_ids, centers, radii):
    """句子离自己硬标签社区的圆心有多远，用该社区半径做单位。

    0 在圆心，1 在圆的边缘，大于 1 说明已经落到这个圆的外面。
    硬标签社区没有圆（训练句太少）时，记为 nan。
    """
    col_of = {int(c): i for i, c in enumerate(comm_ids)}
    own = np.asarray([col_of.get(int(y), -1) for y in raw_y], np.int32)
    cos = z @ centers.T
    edge = np.full(len(z), np.nan, np.float32)
    valid = own >= 0
    dist = 1.0 - cos[np.arange(len(z))[valid], own[valid]]
    edge[valid] = dist / radii[own[valid]]
    return edge, own


def precompute_frame_seq(model, packs, device):
    """帧模型已经冻结，把每句的帧序列先算好，后面每一轮只跑流编码器。

    写法与 step3 的 encode_stream 相同：缓存帧数不超过 24，小于 MAX_T，
    所以不会抽帧，只是在右侧补齐。下面会和 encode_stream 对一次账。
    """
    model.eval()
    lengths = [len(p) for p in packs]
    global_t = min(max(lengths), MAX_T)
    n = len(packs)
    seq = torch.zeros(n, global_t, D_MODEL, device=device)
    pad = torch.ones(n, global_t, dtype=torch.bool, device=device)
    bs = 16
    for i0 in range(0, n, bs):
        batch = packs[i0 : i0 + bs]
        b = len(batch)
        t = min(max(len(p) for p in batch), MAX_T)
        flat, owners = [], []
        for bi, p in enumerate(batch):
            take = (
                np.linspace(0, len(p) - 1, t).astype(int)
                if len(p) > t
                else np.arange(len(p))
            )
            for ti, fi in enumerate(take):
                flat.append(p[int(fi)])
                owners.append((bi, ti))
        pieces = []
        for j in range(0, len(flat), 512):
            pieces.append(model.encode_frames_batch(flat[j : j + 512]))
        z_all = torch.cat(pieces, 0)
        # 先写进这一小批自己的张量，再拷回总表。
        # 直接在大切片上做高级下标赋值，有时不会写回原张量。
        local_seq = torch.zeros(b, t, D_MODEL, device=device)
        local_pad = torch.ones(b, t, dtype=torch.bool, device=device)
        b_idx = torch.tensor([a for a, _ in owners], device=device, dtype=torch.long)
        t_idx = torch.tensor([a for _, a in owners], device=device, dtype=torch.long)
        local_seq[b_idx, t_idx] = z_all
        local_pad[b_idx, t_idx] = False
        seq[i0 : i0 + b, :t] = local_seq
        pad[i0 : i0 + b, :t] = local_pad
    return seq, pad


def check_seq_matches_encoder(model, packs, seq, pad, device):
    """对账：预计算的序列再过一遍流编码器，要和 encode_stream 一致。

    不一致就停止。否则后面的调优会在一套错误的帧序列上进行。
    """
    model.eval()
    take = min(8, len(packs))
    with torch.no_grad():
        _, zs_ref = model.encode_stream(packs[:take])
        zs_new = model.stream(seq[:take], pad[:take])
    gap = (zs_ref - zs_new).abs().max().item()
    say(f"帧序列对账：和 encode_stream 的最大差 {gap:.3e}")
    if gap > 1e-4:
        raise RuntimeError(f"预计算的帧序列和 encode_stream 不一致，差 {gap}")


@torch.no_grad()
def embed_all(model, seq, pad):
    """用当前流编码器把全部句子编出来。评估时关闭 dropout。"""
    was = model.stream.training
    model.stream.eval()
    outs = []
    for i0 in range(0, seq.size(0), 256):
        outs.append(model.stream(seq[i0 : i0 + 256], pad[i0 : i0 + 256]))
    if was:
        model.stream.train()
    return torch.cat(outs, 0)


def router_report(router, z, teacher, own_col, hold_idx):
    """在留出的句子上检查路由器。这些句子没有参加本步的 KL 更新。"""
    logits = router.logits(z[hold_idx])
    log_p = logits.log_softmax(dim=-1)
    kl = F.kl_div(log_p, teacher[hold_idx], reduction="batchmean").item()
    prob = log_p.exp()
    pred = prob.argmax(dim=-1)
    true = torch.as_tensor(own_col[hold_idx], device=z.device, dtype=torch.long)
    valid = true >= 0
    top1 = (pred[valid] == true[valid]).float().mean().item() if valid.any() else 0.0
    top3_idx = prob.topk(TOPK, dim=-1).indices
    hit3 = (top3_idx[valid] == true[valid].unsqueeze(1)).any(dim=-1)
    top3 = hit3.float().mean().item() if valid.any() else 0.0
    # 老师指定的 3 个社区上，学生一共放了多少概率。越接近 1，定位越集中。
    teacher_cols = teacher[hold_idx].topk(TOPK, dim=-1).indices
    mass = prob.gather(1, teacher_cols).sum(dim=-1).mean().item()
    return {
        "kl": float(kl),
        "top1_acc": float(top1),
        "top3_hit": float(top3),
        "mass_on_teacher3": float(mass),
    }


def retrieval_report(z, raw_y, knn_idx, keep_global, train_idx, hold_idx, device):
    """原来的两把尺子：词槽近邻 R@8，以及 15 近邻投票猜社区。"""
    z_np = z.detach().float().cpu().numpy()
    rec = eval_knn_recall(z_np, knn_idx, keep_global, k=8, device=device)
    comm = knn_comm_acc(z_np, raw_y, train_idx, hold_idx, k=15, device=device)
    return {"R@8": float(rec), "comm15": float(comm)}


def batch_view(names, gloss, raw_y, comm_ids, edge, router, z, indices):
    """把一批句子的路由结果写成可读的记录。质量是百分比。"""
    idx = torch.as_tensor(np.asarray(indices, np.int64), device=z.device)
    logits = router.logits(z[idx])
    prob = logits.softmax(dim=-1)
    top_p, top_i = prob.topk(TOPK, dim=-1)
    rows = []
    top_p = top_p.detach().cpu().numpy()
    top_i = top_i.detach().cpu().numpy()
    for row, i in enumerate(indices.tolist()):
        picks = []
        for k in range(TOPK):
            cid = int(comm_ids[int(top_i[row, k])])
            picks.append(
                {
                    "community": cid,
                    "quality": round(float(top_p[row, k]) * 100.0, 1),
                }
            )
        rows.append(
            {
                "name": names[i],
                "gloss": " ".join(gloss.get(names[i], [])),
                "hard_community": int(raw_y[i]),
                "edge": None if np.isnan(edge[i]) else round(float(edge[i]), 3),
                "router": picks,
            }
        )
    return rows


def plot_hist(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=140)
    ep = [h["ep"] for h in hist]
    ax = axes[0]
    ax.plot(ep, [h["hold_kl"] for h in hist], "o-", ms=4)
    ax.set_title("holdout KL")
    ax.set_xlabel("epoch")
    ax = axes[1]
    ax.plot(ep, [h["R@8"] for h in hist], "s-", ms=4, label="stream R@8")
    ax.plot(ep, [h["top1_acc"] for h in hist], "o-", ms=4, label="router top1")
    ax.set_ylim(0, 1)
    ax.set_title("retrieval and router")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("这一步需要 GPU。请设置 CUDA_VISIBLE_DEVICES 后再运行。")
    device = torch.device("cuda:0")
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    say("读取句子、社区和已经训好的流编码器…")
    names, keep_global, _y_dense, knn_idx, _knn_dist, _map1 = pack_meta(rng)
    packs = ensure_cache(names, quiet=True)
    ok = np.asarray([p is not None and len(p) >= 4 for p in packs])
    names = [n for n, o in zip(names, ok) if o]
    packs = [p for p, o in zip(packs, ok) if o]
    keep_global = keep_global[ok]
    raw_y = load_raw_l2(names)
    n = len(names)
    say(f"可用句子 {n}")

    if not CKPT_LAST.exists():
        raise FileNotFoundError(f"找不到已训练权重 {CKPT_LAST}")
    bundle = torch.load(CKPT_LAST, map_location="cpu", weights_only=False)
    say(f"载入 {CKPT_LAST.name}  第 {bundle.get('ep')} 轮")
    train_idx = np.asarray(bundle["split"]["train_idx"], np.int64)
    hold_idx = np.asarray(bundle["split"]["hold_idx"], np.int64)
    if train_idx.max() >= n or hold_idx.max() >= n:
        raise RuntimeError("权重里的训练/留出划分和当前句子数对不上")

    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    model.load_state_dict(bundle["state"], strict=True)
    # 帧模型整段冻结。质量调优只允许改流编码器。
    for p in model.pool.parameters():
        p.requires_grad_(False)
    model.pool.eval()

    say("编码全部帧序列（只做一次）…")
    seq, pad = precompute_frame_seq(model, packs, device)
    check_seq_matches_encoder(model, packs, seq, pad, device)

    with torch.no_grad():
        z0 = embed_all(model, seq, pad)
    z0_np = z0.float().cpu().numpy()

    say("按距离给每个社区画圆，并生成软标签…")
    comm_ids, centers, radii, tau = fit_circles(z0_np, raw_y, train_idx)
    say(
        f"社区圆 {len(comm_ids)} 个，温度 tau={tau:.4f}，"
        f"半径范围 {radii.min():.4f}–{radii.max():.4f}"
    )
    router = CommunityRouter(centers, tau).to(device)
    teacher, teacher_col, teacher_prob = build_teacher(z0, router)
    edge, own_col = edge_ratio(z0_np, raw_y, comm_ids, centers, radii)

    # 调优前：边缘程度和质量是不是反着走。这是在检查算法本身，还没有 KL。
    own_prob = np.zeros(n, np.float32)
    valid_own = own_col >= 0
    teacher_np = teacher.detach().cpu().numpy()
    own_prob[valid_own] = teacher_np[np.arange(n)[valid_own], own_col[valid_own]]
    edge_ok = edge[valid_own]
    prob_ok = own_prob[valid_own]
    corr = float(np.corrcoef(edge_ok, prob_ok)[0, 1]) if len(edge_ok) > 2 else float("nan")
    center_mask = edge_ok < 0.5
    rim_mask = edge_ok >= 1.0

    def _mean_or_nan(mask):
        if not np.any(mask):
            return float("nan")
        return float(prob_ok[mask].mean() * 100.0)

    quality_center = _mean_or_nan(center_mask)
    quality_rim = _mean_or_nan(rim_mask)
    say(
        f"边缘检查：离圆心越远，自己社区的软标签质量应该越低。"
        f"相关系数 {corr:.3f}（负数才符合）。"
    )
    say(
        f"  靠近圆心的句子（相对距离<0.5）平均质量 {quality_center:.1f}；"
        f"落到圆外的句子（相对距离≥1）平均质量 {quality_rim:.1f}"
    )
    in_top3 = teacher_np[np.arange(n)[valid_own], own_col[valid_own]] > 0
    say(f"  硬标签落在自己最近的 3 个圆里的比例 {in_top3.mean():.3f}")

    before = retrieval_report(z0, raw_y, knn_idx, keep_global, train_idx, hold_idx, device)
    before_router = router_report(router, z0, teacher, own_col, hold_idx)
    say(
        f"调优前  留出集 KL={before_router['kl']:.4f}  "
        f"路由 top1={before_router['top1_acc']:.3f}  "
        f"3圆命中={before_router['top3_hit']:.3f}  "
        f"质量集中在3圆={before_router['mass_on_teacher3']:.3f}  "
        f"R@8={before['R@8']:.3f}  comm15={before['comm15']:.3f}"
    )

    # 流编码器进入训练。圆心和帧模型保持 eval / 冻结。
    # 不加权重衰减。这一步只有 8 轮，衰减只会把已经训好的流编码器往 0 拉。
    opt = torch.optim.AdamW(model.stream.parameters(), lr=LR, weight_decay=0.0)
    hist = []
    train_idx_t = torch.as_tensor(train_idx, device=device, dtype=torch.long)
    say(f"开始 KL 微调：每批 {BATCH} 句，共 {EPOCHS} 轮，只更新流编码器")
    for ep in range(1, EPOCHS + 1):
        model.stream.train()
        model.pool.eval()
        order = train_idx_t[torch.randperm(train_idx_t.numel(), device=device)]
        losses = []
        # 最后一批不足 50 就丢掉，保证路由器每次都看到 50 条流。
        n_batch = order.numel() // BATCH
        for b in range(n_batch):
            idx = order[b * BATCH : (b + 1) * BATCH]
            opt.zero_grad(set_to_none=True)
            z = model.stream(seq[idx], pad[idx])
            log_p = router.logits(z).log_softmax(dim=-1)
            # KL(老师 || 学生)。老师这一行是固定软标签。
            loss = F.kl_div(log_p, teacher[idx], reduction="batchmean")
            if not torch.isfinite(loss):
                raise RuntimeError(f"第 {ep} 轮第 {b} 批 KL 不是有限数，已停止")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.stream.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        z_now = embed_all(model, seq, pad)
        hold = router_report(router, z_now, teacher, own_col, hold_idx)
        retr = retrieval_report(
            z_now, raw_y, knn_idx, keep_global, train_idx, hold_idx, device
        )
        row = {
            "ep": ep,
            "train_kl": float(np.mean(losses)) if losses else None,
            "hold_kl": hold["kl"],
            "top1_acc": hold["top1_acc"],
            "top3_hit": hold["top3_hit"],
            "mass_on_teacher3": hold["mass_on_teacher3"],
            "R@8": retr["R@8"],
            "comm15": retr["comm15"],
        }
        hist.append(row)
        say(
            f"ep{ep:02d}  训练KL={row['train_kl']:.4f}  留出KL={row['hold_kl']:.4f}  "
            f"top1={row['top1_acc']:.3f}  3圆命中={row['top3_hit']:.3f}  "
            f"质量集中={row['mass_on_teacher3']:.3f}  "
            f"R@8={row['R@8']:.3f}  comm15={row['comm15']:.3f}"
        )

    z_last = embed_all(model, seq, pad)
    after = retrieval_report(z_last, raw_y, knn_idx, keep_global, train_idx, hold_idx, device)
    after_router = router_report(router, z_last, teacher, own_col, hold_idx)

    # 用留出集里固定的 50 句演示路由器。这 50 句没有参与 KL 更新。
    gloss = load_gloss()
    demo_idx = hold_idx[:BATCH]
    demo = batch_view(names, gloss, raw_y, comm_ids, edge, router, z_last, demo_idx)
    # 同一批句子在调优前的路由，方便对照质量有没有收拢。
    demo_before = batch_view(names, gloss, raw_y, comm_ids, edge, router, z0, demo_idx)

    # 另外挑两句以前看过的句子，方便和硬标签社区对照。如果刚好被滤掉，就跳过。
    name_to_i = {name: i for i, name in enumerate(names)}
    spotlight_names = [
        "01April_2010_Thursday_heute-6695",
        "01April_2010_Thursday_heute-6696",
    ]
    spotlight = []
    for name in spotlight_names:
        i = name_to_i.get(name)
        if i is None:
            continue
        before_one = batch_view(
            names, gloss, raw_y, comm_ids, edge, router, z0, np.asarray([i])
        )[0]
        after_one = batch_view(
            names, gloss, raw_y, comm_ids, edge, router, z_last, np.asarray([i])
        )[0]
        spotlight.append({"before": before_one, "after": after_one})

    drift = float((z_last * z0).sum(dim=-1).mean().item())
    say(f"流向量平均余弦（调优后 vs 调优前）{drift:.4f}。越接近 1，流编码器动得越少。")
    say(
        f"调优后  留出集 KL={after_router['kl']:.4f}  "
        f"路由 top1={after_router['top1_acc']:.3f}  "
        f"3圆命中={after_router['top3_hit']:.3f}  "
        f"质量集中在3圆={after_router['mass_on_teacher3']:.3f}  "
        f"R@8={after['R@8']:.3f}  comm15={after['comm15']:.3f}"
    )

    torch.save(
        {
            "stream": {k: v.detach().cpu() for k, v in model.stream.state_dict().items()},
            "comm_ids": comm_ids,
            "centers": centers,
            "radii": radii,
            "tau": tau,
            "ep_base": bundle.get("ep"),
            "epochs": EPOCHS,
            "batch": BATCH,
        },
        CKPT_PATH,
    )
    plot_hist(
        [{"ep": 0, "hold_kl": before_router["kl"], "R@8": before["R@8"], "top1_acc": before_router["top1_acc"]}]
        + hist,
        PNG_PATH,
    )

    summary = {
        "base_checkpoint": str(CKPT_LAST),
        "base_epoch": bundle.get("ep"),
        "n": n,
        "n_circles": int(len(comm_ids)),
        "tau": tau,
        "radius_min": float(radii.min()),
        "radius_max": float(radii.max()),
        "edge_quality_corr": corr,
        "mean_quality_near_center": quality_center,
        "mean_quality_outside": quality_rim,
        "hard_label_in_top3": float(in_top3.mean()),
        "embedding_cosine": drift,
        "before": {**before, **before_router},
        "after": {**after, **after_router},
        "hist": hist,
        "spotlight": spotlight,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    BATCH_PATH.write_text(
        json.dumps(
            {
                "note": "留出集的前 50 句。quality 是路由器 softmax 概率×100，三句质量加起来通常小于 100，剩下的落在其它社区。",
                "before": demo_before,
                "after": demo,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    say(f"已写出 {SUMMARY_PATH}")
    say(f"已写出 {BATCH_PATH}")
    say(f"已写出 {CKPT_PATH}")
    say(f"已写出 {PNG_PATH}")

    say("—— 两句对照（调优后的路由）——")
    for item in spotlight:
        after_one = item["after"]
        say(
            f"{after_one['name']}  硬标签社区 {after_one['hard_community']}  "
            f"边缘程度 {after_one['edge']}"
        )
        say(f"  词：{after_one['gloss']}")
        for pick in after_one["router"]:
            mark = "←硬标签" if pick["community"] == after_one["hard_community"] else ""
            say(f"  社区 {pick['community']:>4d}  质量 {pick['quality']:5.1f}  {mark}")


if __name__ == "__main__":
    main()
