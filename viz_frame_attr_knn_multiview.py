"""Build attribute-enriched per-frame landmark kNN and visualize (no training).

Pipeline (home experiment):
  normalize coords → expand attrs (part already in nodes; pose / orient / …)
  → kNN graph on multi-dim features.

Views (parallel, for later MoE; here only for edge coloring):
  geometry | pose | orientation | distance-band
Each view will later have 5 experts; dist-band preview uses 5 spatial bands.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

from train_dual_tower_som_mediapipe import CSV_PATH, LEFT_SLICE, RIGHT_SLICE, VIDEO_DIR
from train_stage2_stream_sentband_moe import SEED

OUT = Path(
    r"D:\work\1022\newdata\stage2_temporal_rel\video_word_match\distband_moe"
    r"\frame_band_moe_derr\frame_word_combo\frame_attr_knn_multiview"
)

# landmark layout in kp[..., 51, 2]
# 0:3 true face anchors; 3:9 upper-body pose (R-shoulder/elbow/hip, L-shoulder/elbow/hip)
# 9:30 left hand 21; 30:51 right hand 21
FACE_IX = np.arange(0, 3)
BODY_IX = np.arange(3, 9)
R_SHOULDER, R_ELBOW, R_HIP = 3, 4, 5
L_SHOULDER, L_ELBOW, L_HIP = 6, 7, 8
N_LM = 51
PART_FACE, PART_BODY, PART_L, PART_R = 0, 1, 2, 3
PART_COLORS = {
    PART_FACE: "#7f7f7f",
    PART_BODY: "#bdb76b",
    PART_L: "#4c78a8",
    PART_R: "#e45756",
}
PART_NAMES = {PART_FACE: "face", PART_BODY: "body", PART_L: "handL", PART_R: "handR"}
# shrink finger span toward wrist after body norm (geometry canvas)
HAND_SHRINK = 0.72  # wrist-local finger scale; 1=no shrink

# MediaPipe hand 21 topology (local indices)
HAND_PARENT = {
    0: None,
    1: 0, 2: 1, 3: 2, 4: 3,
    5: 0, 6: 5, 7: 6, 8: 7,
    9: 0, 10: 9, 11: 10, 12: 11,
    13: 0, 14: 13, 15: 14, 16: 15,
    17: 0, 18: 17, 19: 18, 20: 19,
}
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

K_NN = 6
W_MIN = 0.25
N_BAND = 5  # preview of 5 dist-band experts
N_SHOW = 6  # frames across videos
VIEW_NAMES = ["geometry", "pose", "orientation", "distband"]


def part_id(i: int) -> int:
    if i < 3:
        return PART_FACE
    if i < 9:
        return PART_BODY
    if i < 30:
        return PART_L
    return PART_R


def hand_local(i: int) -> tuple[int, int] | None:
    """Global idx → (side_code, local 0..20) or None for face/body."""
    if 9 <= i < 30:
        return PART_L, i - 9
    if 30 <= i < 51:
        return PART_R, i - 30
    return None


def _shrink_hands(out: np.ndarray, conf: np.ndarray, shrink: float = HAND_SHRINK) -> np.ndarray:
    """Pull finger tips toward wrist so hand blobs don't dominate the canvas."""
    xy = out.copy()
    for wrist_g, sl in ((9, slice(9, 30)), (30, slice(30, 51))):
        if conf[wrist_g] < W_MIN:
            continue
        wxy = xy[wrist_g]
        for j in range(sl.start, sl.stop):
            if j == wrist_g or conf[j] < W_MIN:
                continue
            xy[j] = wxy + shrink * (xy[j] - wxy)
    return xy


def body_normalize(
    xy: np.ndarray,
    conf: np.ndarray,
    return_meta: bool = False,
    hand_shrink: float | None = None,
):
    """Body frame: shoulder-mid origin, shoulder-width scale; then shrink hands.

    Note: kp[0:9] is NOT pure face — [0:3] face, [3:9] torso pose. Old code
    treated all 9 as face and made hands look oversized in the hull.
    hand_shrink: None → HAND_SHRINK; 1.0 → no finger shrink.
    """
    if hand_shrink is None:
        hand_shrink = HAND_SHRINK
    out = xy.copy()
    valid = conf >= W_MIN
    vv = xy[valid]
    wl, wr = 9, 30
    has_l = bool(conf[wl] >= W_MIN)
    has_r = bool(conf[wr] >= W_MIN)
    wrist_dist = float(np.linalg.norm(xy[wr] - xy[wl])) if (has_l and has_r) else float("nan")
    face_scale = float("nan")
    shoulder_w = float("nan")
    mode = "none"

    face_m = conf[FACE_IX] >= W_MIN
    if face_m.sum() >= 2:
        face_xy = xy[FACE_IX][face_m]
        face_c = face_xy.mean(0)
        face_scale = float(np.mean(np.linalg.norm(face_xy - face_c, axis=1))) + 1e-8
    elif face_m.sum() == 1:
        face_c = xy[FACE_IX][face_m][0]
    else:
        face_c = None

    has_ls = bool(conf[L_SHOULDER] >= W_MIN)
    has_rs = bool(conf[R_SHOULDER] >= W_MIN)
    if has_ls and has_rs:
        origin = 0.5 * (xy[L_SHOULDER] + xy[R_SHOULDER])
        shoulder_w = float(np.linalg.norm(xy[R_SHOULDER] - xy[L_SHOULDER]))
        mode = "shoulder_mid"
    elif face_c is not None:
        origin = face_c
        mode = "face_mid"
    elif has_l and has_r:
        origin = 0.5 * (xy[wl] + xy[wr])
        mode = "wrist_mid"
    else:
        if len(vv) == 0:
            meta = {
                "origin": None,
                "scale": 1.0,
                "wrist_dist": wrist_dist,
                "face_scale": face_scale,
                "shoulder_w": shoulder_w,
                "hand_shrink": hand_shrink,
                "mode": mode,
                "ok": False,
            }
            return (out, meta) if return_meta else out
        origin = vv.mean(0)
        mode = "cloud"

    if len(vv):
        spread = float(np.median(np.linalg.norm(vv - origin, axis=1))) + 1e-8
    else:
        spread = 1.0

    # torso ruler: shoulder width preferred (stable, not hand-sized)
    SCALE_FLOOR = 1e-2
    cands = [SCALE_FLOOR, spread]
    if np.isfinite(shoulder_w):
        cands.append(shoulder_w)
    if np.isfinite(wrist_dist):
        cands.append(0.5 * wrist_dist)
    if np.isfinite(face_scale):
        cands.append(8.0 * face_scale)  # true face is small → weak lower bound
    scale = float(max(cands))

    out = (xy - origin) / scale
    out[:, 1] = -out[:, 1]
    if hand_shrink < 1.0 - 1e-6:
        out = _shrink_hands(out, conf, hand_shrink)
        mode = mode + f"+hshrink{hand_shrink:.2f}"
    else:
        mode = mode + "+noshrink"

    meta = {
        "origin": origin.tolist(),
        "scale": float(scale),
        "wrist_dist": wrist_dist,
        "face_scale": face_scale,
        "shoulder_w": shoulder_w,
        "hand_shrink": float(hand_shrink),
        "spread": float(spread),
        "mode": mode,
        "ok": True,
    }
    return (out, meta) if return_meta else out


def build_node_features(xy_n: np.ndarray, conf: np.ndarray):
    """Return feat dict + mask of valid nodes.

    feat dims (concat for full knn):
      geo:   [x, y]                          (2)
      part:  one-hot                         (3)  — already in graph nodes
      pose:  wrist-local xy + bone unit      (4)
      orient:[sin θ, cos θ] bone/palm        (2)
    """
    N = xy_n.shape[0]
    mask = conf >= W_MIN
    part = np.asarray([part_id(i) for i in range(N)], np.int32)
    part_oh = np.eye(4, dtype=np.float64)[part]

    pose = np.zeros((N, 4), np.float64)
    orient = np.zeros((N, 2), np.float64)

    # true-face center among valid face anchors
    face_ix = FACE_IX[mask[FACE_IX]]
    face_c = xy_n[face_ix].mean(0) if len(face_ix) else np.zeros(2)
    body_ix = BODY_IX[mask[BODY_IX]]
    body_c = xy_n[body_ix].mean(0) if len(body_ix) else face_c

    for i in range(N):
        if not mask[i]:
            continue
        hl = hand_local(i)
        if hl is None:
            # face/body: relative to face or body center
            center = face_c if i < 3 else body_c
            rel = xy_n[i] - center
            nrm = float(np.linalg.norm(rel)) + 1e-8
            pose[i, :2] = rel
            pose[i, 2:] = rel / nrm
            ang = np.arctan2(rel[1], rel[0])
            orient[i] = (np.sin(ang), np.cos(ang))
            continue
        side, loc = hl
        wrist_g = 9 if side == PART_L else 30
        wrist = xy_n[wrist_g] if conf[wrist_g] >= W_MIN else xy_n[i]
        # pose: wrist-local
        pose[i, :2] = xy_n[i] - wrist
        parent = HAND_PARENT[loc]
        if parent is None:
            # wrist: use middle MCP direction as palm proxy if available
            mid_g = wrist_g + 9
            if conf[mid_g] >= W_MIN:
                bone = xy_n[mid_g] - xy_n[i]
            else:
                bone = np.array([1.0, 0.0])
        else:
            bone = xy_n[i] - xy_n[wrist_g + parent]
        bn = float(np.linalg.norm(bone)) + 1e-8
        bone_u = bone / bn
        pose[i, 2:] = bone_u
        ang = np.arctan2(bone_u[1], bone_u[0])
        orient[i] = (np.sin(ang), np.cos(ang))

    geo = xy_n.astype(np.float64)
    # standardize each block on valid nodes for balanced knn
    def zscore(X):
        m = X[mask]
        if len(m) < 2:
            return X
        mu, sig = m.mean(0), m.std(0) + 1e-6
        Y = (X - mu) / sig
        Y[~mask] = 0
        return Y

    blocks = {
        "geometry": zscore(geo),
        "part": part_oh,  # already 0/1
        "pose": zscore(pose),
        "orientation": zscore(orient),
    }
    # full feature for structural knn (part included as attr, not its own view)
    full = np.concatenate(
        [blocks["geometry"], blocks["part"], blocks["pose"], blocks["orientation"]],
        axis=1,
    )
    full = zscore(full)
    return {
        "xy": xy_n,
        "conf": conf,
        "mask": mask,
        "part": part,
        "blocks": blocks,
        "full": full,
    }


def knn_graph(feat: np.ndarray, mask: np.ndarray, k: int = K_NN):
    """Return idx [n_valid,k], dist [n_valid,k], and valid global indices."""
    vi = np.where(mask)[0]
    X = feat[vi]
    # pairwise sq dist
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    kk = min(k, len(vi) - 1)
    if kk <= 0:
        return vi, np.zeros((len(vi), 0), np.int32), np.zeros((len(vi), 0), np.float64)
    part = np.argpartition(d2, kth=kk - 1, axis=1)[:, :kk]
    row = np.arange(len(vi))[:, None]
    sub = d2[row, part]
    order = np.argsort(sub, axis=1)
    nn_local = part[row, order]
    nn_dist = np.sqrt(sub[row, order])
    nn_global = vi[nn_local]
    return vi, nn_global, nn_dist


def pairwise_block_dist(blocks, a, b, key):
    va = blocks[key][a]
    vb = blocks[key][b]
    return float(np.linalg.norm(va - vb))


def spatial_dist(xy, a, b):
    return float(np.linalg.norm(xy[a] - xy[b]))


def collect_undirected_edges(vi, nn_idx, nn_dist):
    """Unique undirected edges with mean dist."""
    edge = {}
    for ii, gi in enumerate(vi):
        for jj, gj in enumerate(nn_idx[ii]):
            a, b = (int(gi), int(gj)) if gi < gj else (int(gj), int(gi))
            d = float(nn_dist[ii, jj])
            if (a, b) not in edge or d < edge[(a, b)]:
                edge[(a, b)] = d
    return edge


def view_edge_values(edge, pack):
    """For each undirected edge, compute 4-view scalar (higher=more related for color)."""
    xy = pack["xy"]
    blocks = pack["blocks"]
    # gather spatial distances for bands
    sp = np.asarray([spatial_dist(xy, a, b) for (a, b) in edge], float)
    # band edges by quantiles among existing knn edges
    if len(sp) >= N_BAND:
        qs = np.quantile(sp, np.linspace(0, 1, N_BAND + 1))
        qs[0], qs[-1] = -np.inf, np.inf
    else:
        qs = np.linspace(sp.min() - 1e-6, sp.max() + 1e-6, N_BAND + 1) if len(sp) else np.arange(N_BAND + 1)

    geo, pose, ori, band = {}, {}, {}, {}
    for (a, b), _ in edge.items():
        dg = pairwise_block_dist(blocks, a, b, "geometry")
        dp = pairwise_block_dist(blocks, a, b, "pose")
        do = pairwise_block_dist(blocks, a, b, "orientation")
        ds = spatial_dist(xy, a, b)
        # similarity-like for drawing: inv distance
        geo[(a, b)] = 1.0 / (1.0 + dg)
        pose[(a, b)] = 1.0 / (1.0 + dp)
        ori[(a, b)] = 1.0 / (1.0 + do)
        bi = int(np.searchsorted(qs, ds, side="right") - 1)
        bi = int(np.clip(bi, 0, N_BAND - 1))
        band[(a, b)] = bi
    return {"geometry": geo, "pose": pose, "orientation": ori, "distband": band, "band_edges": qs.tolist()}


def draw_frame_panel(ax, pack, edges, color_mode, title):
    xy = pack["xy"]
    mask = pack["mask"]
    part = pack["part"]
    # skeleton faint
    for side, sl in ((PART_L, LEFT_SLICE), (PART_R, RIGHT_SLICE)):
        base = sl.start
        for a, b in HAND_EDGES:
            ia, ib = base + a, base + b
            if not (mask[ia] and mask[ib]):
                continue
            ax.plot(
                [xy[ia, 0], xy[ib, 0]],
                [xy[ia, 1], xy[ib, 1]],
                color="#dddddd",
                lw=0.8,
                zorder=1,
            )

    # knn edges
    segs, cols, lws = [], [], []
    if color_mode == "distband":
        cmap = plt.cm.viridis
        for (a, b), bi in edges.items():
            segs.append([xy[a], xy[b]])
            cols.append(cmap(bi / max(N_BAND - 1, 1)))
            lws.append(1.2)
    else:
        vals = np.asarray(list(edges.values()), float)
        vmin, vmax = float(vals.min()), float(vals.max())
        span = max(vmax - vmin, 1e-8)
        cmap = plt.cm.plasma
        for (a, b), v in edges.items():
            segs.append([xy[a], xy[b]])
            t = (v - vmin) / span
            cols.append(cmap(t))
            lws.append(0.5 + 1.5 * t)
    if segs:
        lc = LineCollection(segs, colors=cols, linewidths=lws, alpha=0.85, zorder=2)
        ax.add_collection(lc)

    for i in np.where(mask)[0]:
        ax.scatter(
            xy[i, 0],
            xy[i, 1],
            c=PART_COLORS[int(part[i])],
            s=28 if part[i] >= PART_L else (16 if part[i] == PART_FACE else 20),
            edgecolors="k",
            linewidths=0.3,
            zorder=3,
        )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    # limits from face+body+wrists (not finger tips) so hands don't fill the axes
    core = np.zeros(len(xy), bool)
    core[:9] = mask[:9]
    core[9] = mask[9]
    core[30] = mask[30]
    if core.any():
        pts = xy[core]
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.15 * float(np.max(hi - lo) + 1e-6)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)


def pick_frames(rng, n=N_SHOW):
    names = sorted(p.stem for p in VIDEO_DIR.glob("*.npz"))
    # prefer frames with both hands visible
    chosen = []
    order = rng.permutation(len(names))
    for j in order:
        name = names[int(j)]
        d = np.load(VIDEO_DIR / f"{name}.npz")
        kp = np.asarray(d["kp"], np.float32)
        w = np.asarray(d["w"], np.float32)
        T = kp.shape[0]
        for t in rng.choice(T, size=min(5, T), replace=False):
            conf = w[int(t)]
            if (conf[LEFT_SLICE] >= W_MIN).sum() >= 10 and (conf[RIGHT_SLICE] >= W_MIN).sum() >= 10:
                chosen.append((name, int(t)))
                break
        if len(chosen) >= n:
            break
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    picks = pick_frames(rng, N_SHOW)
    print("picks:", picks, flush=True)

    # big grid: rows=frames, cols= overview + 4 views
    n = len(picks)
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.1 * n))
    if n == 1:
        axes = axes[None, :]

    summaries = []
    for r, (name, t) in enumerate(picks):
        d = np.load(VIDEO_DIR / f"{name}.npz")
        kp = np.asarray(d["kp"], np.float32)[t]
        conf = np.asarray(d["w"], np.float32)[t]
        xy_n = body_normalize(kp, conf)
        pack = build_node_features(xy_n, conf)
        vi, nn_idx, nn_dist = knn_graph(pack["full"], pack["mask"], K_NN)
        edge = collect_undirected_edges(vi, nn_idx, nn_dist)
        views = view_edge_values(edge, pack)

        # overview: knn on full feat, color by part only (edges gray-blue)
        ov = {e: 0.6 for e in edge}
        draw_frame_panel(axes[r, 0], pack, ov, "geometry", f"{name[:28]}\nt={t} full-feat kNN k={K_NN}")
        # force gray edges for overview
        axes[r, 0].cla()
        # redraw overview with uniform edge color
        xy, mask, part = pack["xy"], pack["mask"], pack["part"]
        for side, sl in ((PART_L, LEFT_SLICE), (PART_R, RIGHT_SLICE)):
            base = sl.start
            for a, b in HAND_EDGES:
                ia, ib = base + a, base + b
                if mask[ia] and mask[ib]:
                    axes[r, 0].plot([xy[ia, 0], xy[ib, 0]], [xy[ia, 1], xy[ib, 1]], color="#eeeeee", lw=0.7, zorder=1)
        for (a, b) in edge:
            axes[r, 0].plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]], color="#9ecae1", lw=0.9, alpha=0.8, zorder=2)
        for i in np.where(mask)[0]:
            axes[r, 0].scatter(
                xy[i, 0], xy[i, 1], c=PART_COLORS[int(part[i])],
                s=28 if part[i] >= PART_L else (16 if part[i] == PART_FACE else 20),
                edgecolors="k", linewidths=0.3, zorder=3,
            )
        axes[r, 0].set_aspect("equal")
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        axes[r, 0].set_title(f"{name[:28]}\nt={t} full-feat kNN", fontsize=8)

        draw_frame_panel(axes[r, 1], pack, views["geometry"], "geometry", "view: geometry")
        draw_frame_panel(axes[r, 2], pack, views["pose"], "pose", "view: pose")
        draw_frame_panel(axes[r, 3], pack, views["orientation"], "orientation", "view: orientation")
        draw_frame_panel(axes[r, 4], pack, views["distband"], "distband", "view: dist-band (5)")

        n_valid = int(pack["mask"].sum())
        summaries.append(
            {
                "name": name,
                "t": t,
                "n_valid": n_valid,
                "n_edges": len(edge),
                "part_counts": {
                    PART_NAMES[p]: int(((pack["part"] == p) & pack["mask"]).sum())
                    for p in (PART_FACE, PART_BODY, PART_L, PART_R)
                },
                "feat_dim_full": int(pack["full"].shape[1]),
                "band_edges": views["band_edges"],
            }
        )

    legend = [
        Patch(color=PART_COLORS[PART_FACE], label="face"),
        Patch(color=PART_COLORS[PART_BODY], label="body"),
        Patch(color=PART_COLORS[PART_L], label="handL"),
        Patch(color=PART_COLORS[PART_R], label="handR"),
    ]
    fig.legend(handles=legend, loc="upper right", fontsize=8)
    fig.suptitle(
        "Frame landmark attr-kNN  |  coords normalized + part/pose/orient  |  "
        "4 parallel views (×5 experts later)  — viz only",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 0.98, 0.97])
    png = OUT / "frame_attr_knn_multiview.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # also one large single-frame 2x2 views for readability
    name, t = picks[0]
    d = np.load(VIDEO_DIR / f"{name}.npz")
    kp = np.asarray(d["kp"], np.float32)[t]
    conf = np.asarray(d["w"], np.float32)[t]
    pack = build_node_features(body_normalize(kp, conf), conf)
    vi, nn_idx, nn_dist = knn_graph(pack["full"], pack["mask"], K_NN)
    edge = collect_undirected_edges(vi, nn_idx, nn_dist)
    views = view_edge_values(edge, pack)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    draw_frame_panel(axes[0, 0], pack, views["geometry"], "geometry", "geometry")
    draw_frame_panel(axes[0, 1], pack, views["pose"], "pose", "pose")
    draw_frame_panel(axes[1, 0], pack, views["orientation"], "orientation", "orientation")
    draw_frame_panel(axes[1, 1], pack, views["distband"], "distband", "dist-band (5)")
    fig.suptitle(f"{name} t={t}  4-view edge readout on same attr-kNN", fontsize=11)
    fig.tight_layout()
    png2 = OUT / "frame_attr_knn_4view_closeup.png"
    fig.savefig(png2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "k_nn": K_NN,
        "n_band": N_BAND,
        "views": VIEW_NAMES,
        "experts_per_view_planned": 5,
        "feat": "geo(2)+part(3)+pose(4)+orient(2) → zscored full for knn",
        "normalize": "wrist-mid origin, inter-wrist scale, y-up",
        "frames": summaries,
        "png": str(png),
        "png_closeup": str(png2),
    }
    (OUT / "frame_attr_knn_multiview.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
