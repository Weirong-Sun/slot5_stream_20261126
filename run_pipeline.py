"""End-to-end: gloss KNN → communities → 5-way frame+stream train.

第 3 步训练时会同时加上社区质量软标签的 KL。
对比损失和 KL 在同一次反传里更新流编码器，每个 epoch 再用新的流向量重画社区圆。
不想要质量损失时，给 step3 加 --no-quality-kl。

Usage (on colleague machine):
  set PHOENIX_VIDEO_DIR=D:\\path\\to\\kp_npz_dir
  set PHOENIX_CSV=D:\\path\\to\\PHOENIX-2014-T.train.csv   # optional if using data/
  cd slot5_stream_train
  python run_pipeline.py --epochs 60
  python run_pipeline.py --only train --resume --epochs 30
  python run_pipeline.py --only train --epochs 500 --gpus 4,5,6,7
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pkg_paths import BOTTOM_CKPT, CSV_PATH, POOL_CKPT, VIDEO_DIR, ensure_dirs


def run(cmd: list[str]):
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable, *cmd], check=False)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "knn", "comm", "train"], default="all")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--require-video", action="store_true", default=True)
    ap.add_argument("--k", type=int, default=16)
    # [改动] 训练阶段用哪些 GPU。第 1、2 步仍在 CPU 上，不看这个参数。
    ap.add_argument(
        "--gpus",
        type=str,
        default="",
        help="训练用哪些 GPU，例如 0 或 0,1,2,3。多于一张时 step3 会自动多卡跑。",
    )
    ap.add_argument(
        "--text-source",
        choices=["orth", "translation"],
        default="orth",
        help="默认 orth。translation 时建词槽和训练都只用译文，不读 orth。",
    )
    args = ap.parse_args()
    ensure_dirs()

    print(f"VIDEO_DIR={VIDEO_DIR} exists={VIDEO_DIR.exists()}", flush=True)
    print(f"CSV_PATH={CSV_PATH} exists={CSV_PATH.exists()}", flush=True)
    print(f"BOTTOM_CKPT={BOTTOM_CKPT} exists={BOTTOM_CKPT.exists()}", flush=True)
    print(f"POOL_CKPT={POOL_CKPT} exists={POOL_CKPT.exists()}", flush=True)
    if not CSV_PATH.exists():
        raise SystemExit("missing gloss CSV — set PHOENIX_CSV or put file in data/")
    if not VIDEO_DIR.exists():
        raise SystemExit("missing VIDEO_DIR — set PHOENIX_VIDEO_DIR to KP .npz folder")
    if args.only in ("all", "train") and not (BOTTOM_CKPT.exists() and POOL_CKPT.exists()):
        raise SystemExit("missing frame encoder ckpts in ckpts/")

    here = Path(__file__).resolve().parent
    if args.only in ("all", "knn"):
        cmd = [
            str(here / "step1_build_slot_knn.py"),
            "--k",
            str(args.k),
            "--text-source",
            args.text_source,
        ]
        if args.require_video:
            cmd.append("--require-video")
        run(cmd)
    if args.only in ("all", "comm"):
        run(
            [
                str(here / "step2_build_communities.py"),
                "--text-source",
                args.text_source,
            ]
        )
    if args.only in ("all", "train"):
        # 社区质量软标签在 step3 内部和对比损失一起训练，这里不用再单独跑第 4 步。
        print(
            "train 包含社区质量软标签 KL：每个 epoch 重画社区圆，"
            "每个训练步取 50 条流，和对比损失一起更新。",
            flush=True,
        )
        cmd = [
            str(here / "step3_train_5way.py"),
            "--epochs",
            str(args.epochs),
            "--text-source",
            args.text_source,
        ]
        if args.resume:
            cmd.append("--resume")
        # [改动] 把选中的 GPU 编号传给训练脚本。
        if args.gpus:
            cmd.extend(["--gpus", args.gpus])
        run(cmd)


if __name__ == "__main__":
    main()
