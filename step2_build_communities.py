"""Step2: sentence slot KNN → Louvain L1 → L2 (split large communities)."""
from __future__ import annotations

import argparse
import json
from collections import Counter

import networkx as nx
import numpy as np

from pkg_paths import ensure_dirs, slot_run_paths

EPS = 0.05
L2_MIN = 80  # split L1 communities larger than this


def build_mutual_graph(knn_idx, knn_dist):
    n, k = knn_idx.shape
    nbrs = [set() for _ in range(n)]
    for i in range(n):
        for r in range(k):
            j = int(knn_idx[i, r])
            if j >= 0:
                nbrs[i].add(j)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in nbrs[i]:
            if i in nbrs[j] and i < j:
                # use min dist either direction
                di = dj = 0.3
                for r in range(k):
                    if int(knn_idx[i, r]) == j:
                        di = float(knn_dist[i, r])
                    if int(knn_idx[j, r]) == i:
                        dj = float(knn_dist[j, r])
                d = min(di, dj)
                G.add_edge(i, j, d=d, weight=1.0 / (EPS + d))
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--text-source",
        choices=["orth", "translation"],
        default="orth",
        help="和 step1 用同一个来源。translation 不读 orth。",
    )
    args = ap.parse_args()
    ensure_dirs()
    paths = slot_run_paths(args.text_source)
    if not paths["knn"].exists():
        raise SystemExit(
            f"找不到 {paths['knn']}。请先运行 "
            f"python step1_build_slot_knn.py --text-source {args.text_source}"
        )
    knn = np.load(paths["knn"], allow_pickle=True)
    knn_idx = knn["knn_idx"]
    knn_dist = np.where(np.isfinite(knn["knn_dist"]), knn["knn_dist"], 1.0)
    names = [str(x) for x in knn["names"]]
    n = len(names)
    print(f"load knn n={n} source={args.text_source}", flush=True)

    G = build_mutual_graph(knn_idx, knn_dist)
    print(f"mutual graph nodes={G.number_of_nodes()} edges={G.number_of_edges()}", flush=True)
    communities = nx.community.louvain_communities(G, weight="weight", seed=0, resolution=1.0)
    communities = sorted(communities, key=len, reverse=True)
    label_l1 = np.full(n, -1, np.int32)
    for cid, com in enumerate(communities):
        for i in com:
            label_l1[i] = cid
    print(f"L1 communities={len(communities)} covered={(label_l1>=0).sum()}", flush=True)

    # L2: re-Louvain inside large L1 communities
    label_l2 = label_l1.copy()
    l2_offset = int(label_l1.max()) + 1 if (label_l1 >= 0).any() else 0
    n_split = 0
    for cid, com in enumerate(communities):
        if len(com) < L2_MIN:
            continue
        sub = G.subgraph(com).copy()
        parts = nx.community.louvain_communities(sub, weight="weight", seed=0, resolution=1.2)
        if len(parts) <= 1:
            continue
        n_split += 1
        for pi, part in enumerate(sorted(parts, key=len, reverse=True)):
            if pi == 0:
                continue  # keep original L1 id for largest piece
            for i in part:
                label_l2[i] = l2_offset
            l2_offset += 1

    np.savez_compressed(
        paths["comm"],
        names=np.asarray(names, dtype=object),
        label_l1=label_l1,
        n_comm=len(communities),
    )
    np.savez_compressed(
        paths["comm_l2"],
        names=np.asarray(names, dtype=object),
        label_l1=label_l1,
        label_l2=label_l2,
        label_l2g=label_l2,  # alias used by some scripts
    )
    sizes = Counter(int(x) for x in label_l1 if x >= 0)
    summary = {
        "text_source": args.text_source,
        "n": n,
        "n_l1": len(communities),
        "n_l2_labels": int(len(set(int(x) for x in label_l2 if x >= 0))),
        "l1_size_top10": sizes.most_common(10),
        "n_l1_split": n_split,
        "mutual_edges": G.number_of_edges(),
    }
    paths["comm_summary"].write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"→ {paths['comm_l2']}", flush=True)


if __name__ == "__main__":
    main()
