"""把训好的流向量按关键点视频文件名导出，供 GFSLT-VLP 按句子名查找。

视频文件是 ``{句子名}.npz``。GFSLT 标签里的名字多一个划分前缀，例如
``train/11August_2010_Wednesday_tagesschau-1``。查表时用最后一段，和视频名相同。

默认读 orth 那一轮，写出 ``out/gfslt_stream_vectors.npz``。
加上 ``--text-source translation`` 则读译文那一轮的 last 权重，
写出 ``out/gfslt_stream_vectors_translation.npz``。

文件内容：
  names        视频名（npz 文件名去掉后缀）
  gfslt_name   对应的 GFSLT 标签名；对不上则为空字符串
  z_stream     float32 [N, 128]，L2 归一化的流向量
  valid        这句是否真的编出来了（关键点太少则为 False，向量为 0）
  epoch        使用的 checkpoint 轮数
  text_source  orth 或 translation
"""
from __future__ import annotations

import argparse
import gzip
import os
import pickle
from pathlib import Path

# 必须在导入 pkg_paths 之前定好视频目录。
os.environ.setdefault(
    "PHOENIX_VIDEO_DIR",
    "/data2/wsun/datasets/mediaPipe_phoenix_train/twoHands_videos",
)

import numpy as np
import torch

from pkg_paths import OUT, VIDEO_DIR, slot_run_paths
from step3_train_5way import (
    JointTriplet,
    encode_all_streams,
    ensure_cache,
    load_pool,
)

GFSLT_LABELS = Path(
    "/data2/wsun/Gloss-free-Sigh-Copy/GFSLT-VLP/data/Phonexi-2014T"
)
def out_file(source: str) -> Path:
    tag = "" if source == "orth" else "_translation"
    return OUT / f"gfslt_stream_vectors{tag}.npz"


def gfslt_name_by_stem() -> dict[str, str]:
    """GFSLT 的 name 形如 train/句子名。返回 句子名 -> 完整 name。"""
    found: dict[str, str] = {}
    if not GFSLT_LABELS.is_dir():
        return found
    for split in ("train", "dev", "test"):
        path = GFSLT_LABELS / f"labels.{split}"
        if not path.exists():
            continue
        with gzip.open(path, "rb") as f:
            data = pickle.load(f)
        for sample in data.values():
            full = str(sample.get("name") or "")
            stem = full.split("/")[-1]
            if stem and stem not in found:
                found[stem] = full
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text-source",
        choices=["orth", "translation"],
        default="orth",
        help="orth：gloss 那一轮。translation：译文那一轮。",
    )
    args = parser.parse_args()
    ckpt_last = slot_run_paths(args.text_source)["ckpt_last"]
    dest = out_file(args.text_source)

    names = sorted(p.stem for p in VIDEO_DIR.glob("*.npz"))
    if not names:
        raise SystemExit(f"视频目录里没有 npz：{VIDEO_DIR}")
    if not ckpt_last.exists():
        raise SystemExit(f"找不到上一轮权重：{ckpt_last}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(ckpt_last, map_location="cpu", weights_only=False)
    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    model.load_state_dict(bundle["state"], strict=True)
    model.eval()

    packs = ensure_cache(names, quiet=False)
    _, z_stream = encode_all_streams(model, packs, device)
    valid = np.asarray(
        [p is not None and len(p) >= 4 for p in packs], dtype=np.bool_
    )
    # 关键点不够的句子没有写入向量，保持 0，并用 valid 标出来。
    z_stream = np.asarray(z_stream, np.float32)
    z_stream[~valid] = 0.0

    name_map = gfslt_name_by_stem()
    gfslt_name = [name_map.get(n, "") for n in names]
    epoch = int(bundle.get("ep") or -1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        names=np.asarray(names, dtype=object),
        gfslt_name=np.asarray(gfslt_name, dtype=object),
        z_stream=z_stream,
        valid=valid,
        epoch=np.int32(epoch),
        text_source=np.asarray(args.text_source),
        video_dir=np.asarray(str(VIDEO_DIR)),
        source_ckpt=np.asarray(str(ckpt_last)),
    )
    n_hit = sum(bool(x) for x in gfslt_name)
    print(
        f"saved {dest}  n={len(names)} valid={int(valid.sum())} "
        f"gfslt_name_hit={n_hit} epoch={epoch} text_source={args.text_source} "
        f"device={device} z_stream={tuple(z_stream.shape)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
