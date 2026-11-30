"""Step1: gloss → slot fillings → sentence KNN (needs CSV + lexicon; videos optional filter)."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pkg_lexicon import lexicon_type
from pkg_paths import KNNDIR, SEED, VIDEO_DIR, ensure_dirs
from train_stream_word_ar import load_gloss

SLOT_MAP = {
    "weekday": "time",
    "time": "time",
    "month": "time",
    "place": "place",
    "geo": "place",
    "weather": "weather",
    "precip": "weather",
    "sky": "weather",
    "wind": "weather",
    "temp": "weather",
    "direction": "direction",
    "number": "number",
    "unit": "number",
    "degree": "degree",
    "verb": "verb",
    "motion": "verb",
    "state": "verb",
    "frame": "frame",
    "pronoun": "frame",
}


def fill_sentence(toks, slot_map, slot_names):
    bags = {s: set() for s in slot_names}
    for w in toks:
        t = lexicon_type(w)
        if t is None:
            continue
        s = slot_map.get(t)
        if s in bags:
            bags[s].add(w)
    return {s: frozenset(v) for s, v in bags.items()}


def slot_jaccard(a, b):
    if not a and not b:
        return None
    if not a or not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return 1.0 - inter / max(union, 1)


def pair_distance(fa, fb, slot_names):
    ds, diffs = [], []
    for s in slot_names:
        d = slot_jaccard(fa[s], fb[s])
        if d is None:
            continue
        ds.append(d)
        if d > 1e-9:
            diffs.append(s)
    if not ds:
        return None, diffs
    return float(np.mean(ds)), diffs


def gloss_jaccard(a, b):
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--require-video", action="store_true", help="only sentences with KP npz")
    args = ap.parse_args()
    ensure_dirs()

    gloss = load_gloss()
    slot_names = sorted(set(SLOT_MAP.values()))
    rows = []
    for name, toks in gloss.items():
        if args.require_video and not (VIDEO_DIR / f"{name}.npz").exists():
            continue
        fill = fill_sentence(toks, SLOT_MAP, slot_names)
        if sum(1 for s in slot_names if fill[s]) < 1:
            continue
        rows.append({"name": name, "toks": toks, "fill": fill, "n_slots": sum(1 for s in slot_names if fill[s])})
    n = len(rows)
    print(f"sentences={n} slots={slot_names}", flush=True)
    if n < 10:
        raise SystemExit("too few sentences — check CSV / VIDEO_DIR")

    fills = [r["fill"] for r in rows]
    toks = [frozenset(r["toks"]) for r in rows]
    heaps = [[] for _ in range(n)]  # (-d, -gj, j) maxheap via sorted later

    def push(i, d, gj, j):
        heaps[i].append((-d, -gj, j))

    n_diff_hist = Counter()
    for i in range(n):
        fi, ti = fills[i], toks[i]
        for j in range(i + 1, n):
            d, diffs = pair_distance(fi, fills[j], slot_names)
            if d is None:
                continue
            gj = gloss_jaccard(ti, toks[j])
            push(i, d, gj, j)
            push(j, d, gj, i)
            n_diff_hist[len(diffs)] += 1
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"  row {i+1}/{n}", flush=True)

    knn_idx = np.full((n, args.k), -1, np.int32)
    knn_dist = np.full((n, args.k), np.inf, np.float32)
    for i in range(n):
        ordered = sorted(heaps[i], key=lambda t: (-t[0], -t[1], t[2]))
        for r, (nd, ng, j) in enumerate(ordered[: args.k]):
            knn_idx[i, r] = j
            knn_dist[i, r] = -nd  # distance

    out = KNNDIR / "sentence_slot_knn.npz"
    np.savez_compressed(
        out,
        knn_idx=knn_idx,
        knn_dist=knn_dist,
        names=np.asarray([r["name"] for r in rows], dtype=object),
        n_slots=np.asarray([r["n_slots"] for r in rows], np.int16),
        slots=np.asarray(slot_names, dtype=object),
    )
    summary = {
        "n_sentences": n,
        "k": args.k,
        "slots": slot_names,
        "n_diff_hist": {str(k): int(v) for k, v in sorted(n_diff_hist.items())},
        "mean_knn_dist": float(np.mean(knn_dist[knn_idx >= 0])),
        "out": str(out),
    }
    (KNNDIR / "slot_knn_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"→ {out}", flush=True)


if __name__ == "__main__":
    main()
