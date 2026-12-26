# 11 运行方式

本页是实操手册。更详尽的云端部署细节（上传方式、tmux、故障排查）见
[deploy/README.md](file:///d:/FNO_Airfoil/deploy/README.md) 与
[CLOUD_RUN_GUIDE.md](file:///d:/FNO_Airfoil/CLOUD_RUN_GUIDE.md)。

## 11.1 环境

```bash
python3 -m venv ~/venv/fno && source ~/venv/fno/bin/activate

# 先装与 CUDA 匹配的 torch（RTX 5090/Blackwell 需 cu128+；旧卡 cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 其余依赖（--no-deps 防止覆盖刚装好的 torch）
pip install -r requirements.txt --no-deps

# 验证
python -c "import torch, numpy, scipy, pandas, yaml, matplotlib; \
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
```

依赖清单（[requirements.txt](file:///d:/FNO_Airfoil/requirements.txt)）：

```
torch>=2.1.0      # 用到 torch.load(weights_only=)、GradScaler("cuda")、OutOfMemoryError
numpy>=1.24       # torch<2.2 请固定 numpy<2（ABI 不兼容）
scipy>=1.10       # distance_transform_edt / map_coordinates / contour
pandas>=1.5
PyYAML>=6.0
matplotlib>=3.6
tqdm>=4.64
```

硬件参考：GPU ≥ 8 GB（推荐 32 GB）、CPU ≥ 4 核（SDF 缓存与 DataLoader 吃 CPU）、
磁盘 ≥ 60 GB（数据集 12 GB + SDF 缓存 3.4 GB + 产物）。

## 11.2 数据准备

```
<数据根>/
├── train/reg/*.npz       约 26,722 条 / 1,475 翼型
├── train/shear/*.npz     约 27,108 条 / 1,483 翼型
└── test/*.npz            90 条 / 30 个未见翼型
```

默认 `data.root = ${FNO_DATA_ROOT:-../dataset}`，即**项目根目录的兄弟目录**。
换机器用 `export FNO_DATA_ROOT=/path/to/dataset` 或 `--data-root` 覆盖。

## 11.3 冒烟测试（必跑）

```bash
# 1) 数据自检：应打印 train/reg / train/shear / test 样本数
python scripts/inspect_data.py

# 2) 代码预检（纯 CPU，不加载数据）：全部变体可实例化 + 参数量
python scripts/_smoke_variants.py

# 3) 极小训练（64 样本 / 1 epoch，CPU 可跑）
python train.py --config configs/debug.yaml --set train.epochs=1 --tag smoke

# 4) 冒烟评估
python evaluate.py --config configs/debug.yaml --ckpt auto --tag smoke_eval
```

冒烟阶段误差接近 1.0 属正常（样本太少、epoch 太少），只验证**流程能跑通**。

## 11.4 全量训练

```bash
# 单卡 RTX 5090 32G
python train.py --config configs/cloud_full.yaml

# P1.medium 40GB 共享卡
python train.py --config configs/cloud_p1medium.yaml

# 4 卡 DDP（无需改代码）
torchrun --nproc_per_node=4 train.py --config configs/cloud_p1medium.yaml

# 长任务建议放 tmux
tmux new -s fno
python train.py --config configs/cloud_full.yaml --tag main
# Ctrl+B 然后 D 脱离；tmux attach -t fno 回来
```

统一预算：**50 epoch**，`best-ckpt` 约在 epoch 5 出现，验证误差随后进入平台。

### 常用覆盖

```bash
# 显存富余 → 加大 batch
python train.py --config configs/cloud_full.yaml --set train.batch_size=128

# 显存吃紧 → 减小 batch 并等比例下调 lr
python train.py --config configs/cloud_p1medium.yaml \
    --set train.batch_size=16 train.lr=0.00025

# 关闭某个改进点做消融
python train.py --config configs/cloud_full.yaml --set model.use_local_bypass=false
python train.py --config configs/cloud_full.yaml --set loss.lambda_continuity=0

# 换缓存模式 / 强制重建统计量
python train.py --config configs/cloud_full.yaml --set data.cache_mode=full
python train.py --config configs/cloud_full.yaml --set data.norm_recompute=true
```

## 11.5 监控进度

```bash
cat <run>/status.txt          # 单行：epoch / train_loss / val_loss / best / lr
tail -f <run>/logs/run.log    # 实时日志
ls -dt outputs/output_*/      # 找最近一次运行
```

每个 epoch 都会刷新 `history.json`、`loss_curves.png`、`status.txt`，
所以训练中断也留有曲线。

## 11.6 评估

```bash
# 最省事：自动找最近一次运行的 best.pth
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto --tag eval

# 显式指定权重
python evaluate.py --config configs/eval_cloud.yaml \
    --ckpt outputs/output_20260829_161500/checkpoints/best.pth

# 省时间（跳过 64×64 迁移，但论文 Table 3 需要它）
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto --skip-resolution-transfer
```

**前提**：`model.*` 必须与被评估权重的训练架构完全一致，否则 `size mismatch`。
`--norm-stats` 为空时会自动沿 `<ckpt>/../../norm_stats.json` 查找。

## 11.7 断点续训

```bash
python train.py --config configs/cloud_p1medium.yaml \
    --resume outputs/output_20260829_161500/checkpoints/emergency.pth \
    --norm-stats outputs/output_20260829_161500/norm_stats.json \
    --tag resumed
```

三条铁律（重复强调，因为最容易出错）：

1. **必须**同时指定 `--norm-stats`（原 run 的 `norm_stats.json`）；
2. **必须**把配置里的 `data.norm_recompute` 改为 `false`；
3. 架构配置必须与断点一致。

## 11.8 消融与基线

```bash
# 冒烟（先确认能跑通）
python scripts/run_ablation.py --base configs/debug.yaml \
    --variants MLP --epochs 1 --max-samples 64

# 全量（复用主实验的归一化统计可省一次统计时间）
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --norm-stats outputs/output_20260829_161500/norm_stats.json

# 只跑指定变体 / 多种子
python scripts/run_ablation.py --base configs/cloud_ablation.yaml --variants UNet MLP
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --variants GeoMSFNO_full --seeds 1 2

# 跨机器重启续跑（已完成变体自动跳过）
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --resume-dir outputs/paper_suite/suite
```

⚠️ **不要加 `--delete-ckpt`**。2026-11 云端事故中"评估后删权重"导致全部
`best.pth` 永久丢失，场图/力/Cp/跨分辨率都无法重生成。

## 11.9 预注册判读

```bash
python scripts/gate_superiority.py \
    --ablation-dir outputs/output_xxx/ablation \
    --seeds 0 1 2 \
    --out paper/gate_superiority_checklist.md
```

需要各变体目录下有 `per_sample_metrics.csv`（`run_ablation` 默认落盘）。

## 11.10 一键复现全流程

```bash
export FNO_DATA_ROOT=/data/FNO/dataset
export FNO_CACHE_DIR=/data/FNO/dataset_cache
export PY=/home/ubuntu/geo/bin/python
ulimit -n 1048576                       # 防 DataLoader "Too many open files"

nohup bash scripts/run_all_paper.sh all > paper_suite.log 2>&1 &

# 也可单跑某阶段
bash scripts/run_all_paper.sh 0    # 数据核查
bash scripts/run_all_paper.sh 1    # 主训练
bash scripts/run_all_paper.sh 2    # 统一评估
```

## 11.11 取回结果

```bash
# 整目录
scp -r user@host:/path/to/outputs/output_20260829_161500 ./

# 只取数据文件（跳过体积大的权重）
rsync -av --exclude='*.pth' user@host:/path/.../output_xxx ./

# 找最近一次运行
ls -dt outputs/output_*/
```

## 11.12 退出码

| 码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 运行异常 |
| 130 | Ctrl-C 中断 |
| 128+N | 被信号 N 终止 |

## 11.13 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `数据集根目录 (data.root)不存在` | 路径未解析正确 | 检查 `data.root` / `--data-root` / `FNO_DATA_ROOT`；确认项目根可用 `FNO_PROJECT_ROOT` 覆盖 |
| `Failed to initialize NumPy: _ARRAY_API not found` | `torch<2.2` + `numpy>=2` | `pip install "numpy<2"` 或升级 torch |
| `CUDA out of memory` | batch 太大 | `--set train.batch_size=32`（U-Net 基线尤其吃显存，可降到 16） |
| `权重文件缺少 'model' 字段` | 传入了 `torch.save(model)` 的原始对象 | 用本项目 `Trainer._save_ckpt` 保存的 `.pth` |
| `size mismatch for ...` | 架构配置与权重不一致 | 用该权重训练时的 `config_resolved.yaml` |
| `[cache] 磁盘空间不足！` | 缓存预估体积 > 剩余空间 | 换更大的分区，或 `cache_mode=sdf`，或 `cache_dtype=float16` |
| `No space left on device`（运行中） | 产物写满磁盘 | 清理旧 run 或 `--output-root` 指到大数据盘 |
| torchrun 多卡启动卡住 | NCCL 或 worker 问题 | `export NCCL_P2P_DISABLE=1`；`num_workers=4`；`persistent_workers=false` |
| DataLoader `Too many open files` | 文件句柄不足 | `ulimit -n 1048576`，并调小 `num_workers` |
| 训练损失出现 NaN | bf16/fp16 偶发 | 引擎会自动跳过该步；频繁出现则 `amp_dtype=none` 或减小 lr |
| 找不到上一次运行输出 | 目录名带时间戳 | `ls -dt outputs/output_*/ \| head -1` |
| Windows 上 `num_workers` 无效 | spawn 无法 pickle 局部 collate | 代码已强制置 0，属预期行为 |

## 11.14 最短可行路径（TL;DR）

```bash
export FNO_DATA_ROOT=/data/FNO/dataset
export FNO_CACHE_DIR=/data/FNO/dataset_cache

python scripts/_smoke_variants.py                                    # CPU 预检
python train.py --config configs/cloud_full.yaml --tag main          # 训练
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto      # 评估
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --norm-stats outputs/output_*/norm_stats.json                    # 消融
python scripts/gate_superiority.py \
    --ablation-dir outputs/output_*/ablation --seeds 0 1 2           # 判读
```
