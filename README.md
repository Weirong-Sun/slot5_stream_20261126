# Slot-KNN → 5-way Frame+Stream 训练包

给同事在算力更好的机器上跑通：**gloss 句槽 KNN → Louvain 社区 → KP 帧编码（解冻 pool）+ 5 路对比学习**。

## 你需要准备的

1. **KP 视频目录**（环境变量 `PHOENIX_VIDEO_DIR`）  
   每个句子一个 `{name}.npz`，至少含：
   - `kp`：`float32 [T, 51, 2]`（或与现工程一致的关键点）
   - `w`：`float32 [T, 51]` 置信度  
   `name` 必须与 gloss CSV 里的 `name` 对齐。

2. **Gloss CSV**（默认用包内 `data/PHOENIX-2014-T.train.csv`）  
   `|` 分隔，需有 `name`、`orth` 列。可用 `PHOENIX_CSV` 覆盖路径。  
   默认训练用 `orth` 建词槽。换成只用译文时，先生成词表，再把同一参数传给三步：

```bash
python data/build_translation_slots.py
python run_pipeline.py --text-source translation --epochs 60 --gpus 0,1,2,3
```

`--text-source orth` 是原来的做法。`--text-source translation` 建词槽和训练都不读 `orth`，近邻和权重写到带 `_translation` 的文件里，不会盖掉 orth 那一轮。

3. **预训练帧编码器**（已打进 `ckpts/`）  
   - `moe_euclid_rank_neighbor_top2.pt`（bottom MoE，训练时冻结）  
   - `frame_token_pool.pt`（pool 头，训练时解冻）

## 环境

```bash
pip install -r requirements.txt
# 建议 CUDA 版 PyTorch，按机器自行安装
```

## 一键流程

Windows PowerShell：

```powershell
cd slot5_stream_train
$env:PHOENIX_VIDEO_DIR = "D:\path\to\kp_npz_dir"
# 可选：$env:PHOENIX_CSV = "D:\path\to\PHOENIX-2014-T.train.csv"
# 可选：$env:SLOT5_OUT = "D:\path\to\out"
python run_pipeline.py --epochs 60
```

Linux：

```bash
cd slot5_stream_train
export PHOENIX_VIDEO_DIR=/path/to/kp_npz_dir
python run_pipeline.py --epochs 60
```

指定 GPU（只影响第 3 步训练；第 1 步 KNN 和第 2 步 Louvain 仍在 CPU）：

```bash
# 只用 0 号卡
python run_pipeline.py --only train --epochs 60 --gpus 0

# 用 0、1、2、3 四张卡。一组视频仍在同一张卡上，不同的组分到不同的卡。
python run_pipeline.py --only train --epochs 60 --gpus 0,1,2,3

# 也可以只跑训练脚本
python step3_train_5way.py --epochs 60 --gpus 0,1,2,3
```

多卡时每张卡都会把帧缓存读进内存。`--gpus` 里写的是机器上的卡号。代码里搜 `[改动]` 可以看到本次为多卡和 GPU 打分改过的位置。

分步：

```bash
python run_pipeline.py --only knn
python run_pipeline.py --only comm
python run_pipeline.py --only train --epochs 60
```

## 追加训练

每 epoch 会写：

- `out/triplet_frame_stream_slot_knn_last.pt`（最新，含 opt/hist/split）
- `out/triplet_frame_stream_slot_knn.pt`（best）

```bash
python run_pipeline.py --only train --resume --epochs 30
```

## 流水线说明

| 步骤 | 脚本 | 作用 |
|------|------|------|
| 1 | `step1_build_slot_knn.py` | gloss 填槽 → 句间 Jaccard 距 → sentence KNN |
| 2 | `step2_build_communities.py` | 互惠图 Louvain L1/L2 社区 |
| 3 | `step3_train_5way.py` | KP→FrameTokenPool（解冻头）→流编码；一组是 1 个锚、1 个正样本和 `N_NEG` 个负样本；可 resume |
| 3 里的质量项 | `community_quality.py` | 和对比损失一起训练：每步 50 条流的社区质量 KL，每个 epoch 重画社区圆 |

训练日志里的 `gap` / `R@8` / `comm f/s` 含义与主工程一致。

## 输出目录（默认 `out/`）

- `slot_knn/sentence_slot_knn.npz`
- `slot_knn/sentence_slot_communities_l2.npz`
- `triplet_frame_pack_cache/`（帧特征缓存，可复用）
- `triplet_frame_stream_slot_knn*.pt` / `.png` / `_summary.json`
- `gfslt_stream_vectors.npz`（按视频名导出的流向量，给 GFSLT-VLP 用）

生成这个向量文件（用上一轮 `triplet_frame_stream_slot_knn_last.pt`，视频名来自 `PHOENIX_VIDEO_DIR`）：

```bash
export PHOENIX_VIDEO_DIR=/data2/wsun/datasets/mediaPipe_phoenix_train/twoHands_videos
python export_gfslt_stream.py
python export_gfslt_stream.py --text-source translation
```

第二条读译文那一轮的 `triplet_frame_stream_slot_knn_translation_last.pt`，写出 `gfslt_stream_vectors_translation.npz`。字段和上面相同，并多一个 `text_source`。

文件里 `names` 是 `{句子名}.npz` 的句子名，`gfslt_name` 是 GFSLT 标签里的完整名字（训练句为 `train/句子名`），`z_stream` 是 float32 `[N, 128]`。`valid` 为 False 的行没有可用关键点，向量是 0。

## 注意

- 首次会按视频缓存帧 pack，耗时与磁盘占用都较大，之后可命中缓存。  
- Step1 句对距离是 O(N²)，句数 ~7k 时可能要一段时间。  
- 本包**不重训** bottom MoE；只解冻 `FrameTokenPool` 头 + 流 Transformer。  
- 勿把 `videos/` 空目录当真数据；请指向同事自己的 KP 目录。

## 社区质量（和训练同步）

硬标签只说“这句属于哪个社区”。质量再看它站在圆心还是边上。`python run_pipeline.py` 跑到第 3 步时就会带上这个损失，不用再单独跑。

每个 epoch 用当前流向量给社区画圆。路由分数是两项相加：流向量离这个社区圆心有多近，加上这句话的词槽近邻投给这个社区的票。近邻距离越近，票越大。词槽距离来自第 1 步，训练过程中不变。每句留下分数最高的 3 个社区作为软标签。每个训练步从刚编码的流向量里取 50 条，KL 和原来的对比损失加在一起，一次更新流编码器。下一轮重画圆心，样本项仍用原来的词槽距离。

算法写在 `community_quality.py`。训练循环里的接入点在 `step3_train_5way.py`，日志里多了 `kl`、`holdKL` 和流向量 `R@3`。关掉它：

```bash
python step3_train_5way.py --epochs 60 --gpus 0,1,2,3 --no-quality-kl
```

## 上传到 Git

`.gitignore` 已经排除下面这些不该上传的大文件：

| 路径 | 大约多大 | 为什么不传 |
|------|----------|------------|
| `out/triplet_frame_pack_cache/` | 约 300MB，七千多个文件 | 训练时会重新生成 |
| `out/*.pt` | 每个约 10–15MB | 训练得到的权重，继续训练还会变大 |
| `videos/` 里的 `.npz` | 真正的视频数据会到数 GB | 数据放在本机目录，用 `PHOENIX_VIDEO_DIR` 指向它 |

代码、`data/PHOENIX-2014-T.train.csv`（约 1.7MB）、以及 `ckpts/` 里两个预训练权重（各约 3MB）可以上传。同事拿到仓库后需要这两个预训练文件才能开训。
