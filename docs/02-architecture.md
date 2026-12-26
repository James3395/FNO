# 02 整体架构

## 2.1 分层视图

代码严格分为**六层**，依赖方向单向向下，没有环状依赖：

```
┌──────────────────────────────────────────────────────────────────┐
│  入口层  train.py │ evaluate.py │ scripts/*.py                    │
│          职责：argparse、--set 覆盖、调用 RunManager、编排产物登记   │
├──────────────────────────────────────────────────────────────────┤
│  实验层  engine.Trainer │ run_ablation.VARIANTS │ gate_superiority │
│          职责：训练循环、变体定义、配对统计                           │
├──────────────────────────────────────────────────────────────────┤
│  模型层  models.MSFNO │ models.baselines │ losses.CompositeLoss      │
│          职责：前向计算与损失                                         │
├──────────────────────────────────────────────────────────────────┤
│  数据层  data.build_dataloaders │ AirfoilDataset │ cache            │
│          职责：NPZ→张量、SDF、归一化、划分、DataLoader                │
├──────────────────────────────────────────────────────────────────┤
│  支撑层  utils.common（路径/配置/种子/指标）                          │
│          utils.runtime（输出目录/日志/清单/信号）                     │
│          utils.dist（DDP 退化封装）│ utils.field_metrics（场指标）    │
│          viz（绘图）                                                 │
└──────────────────────────────────────────────────────────────────┘
```

**关键设计约束**：

1. **代码中不出现绝对路径**。所有路径来自 YAML 中的 `${VAR:-默认}` 占位，
   经 `utils.common.expand_env` 展开、`resolve_path` 相对项目根解析。
2. **单进程即多进程的退化**。`utils.dist` 的每个函数在非 torchrun 环境下返回
   no-op / rank 0 语义，因此同一份代码 CPU 调试、单卡、4 卡 DDP 都能跑。
3. **产物自包含**。每次运行创建一个时间戳目录，`manifest.json` 记录全部产物，
   评估阶段不依赖训练阶段的目录布局（靠 `--ckpt auto` 或显式路径）。

## 2.2 运行时数据流

### 训练流程

```
YAML 配置
   │  load_config → expand_env
   ▼
argparse + --set 覆盖  (train.apply_overrides)
   │
   ▼
RunManager        ── 创建 outputs/output_<ts>_<tag>/，装 SIGINT/SIGTERM 处理器
   │
   ▼
prepare_config    ── 解析 data.root / cache_dir / norm_stats / run_root 为绝对路径
   │
   ▼
build_dataloaders ── collect_files → split_train_val → norm_stats → build_cache → 3×DataLoader
   │                 （同时落盘 split_manifest.json）
   ▼
Trainer.__init__  ── build_model → CompositeLoss → AdamW → [DDP] → AMP
   │
   ▼
Trainer.fit()     ── 每 epoch: train_one_epoch → validate → history/status/曲线/快照
   │                 → 刷新 best.pth → [save_last] → 异常时 emergency.pth
   ▼
mgr.finish()      ── manifest.json + outputs.txt + 控制台清单
```

### 评估流程

```
best.pth  ─┬─→ build_model(cfg)   ← 架构必须与训练时一致，否则 shape mismatch
           └─→ norm_stats.json    ← 反归一化必须用训练时的统计量
                    │
                    ▼
             run_inference(test_loader)  → (pred, true, mask, meta) 归一化空间
                    │
                    ▼
             denormalize  → 物理场
                    │
      ┌─────────────┼──────────────┬───────────────┬──────────────┐
      ▼             ▼              ▼               ▼              ▼
  逐样本 rel L2   CL/CD 积分   规范自由度分解   机制敏感指标    延迟测量
  metrics.csv    forces.csv   pressure_gauge   paper_metrics   summary
      │
      ▼
  raw/test_arrays.npz  →  离线可重画全部图表（不依赖权重与数据集）
```

## 2.3 模块依赖图

箭头表示「导入/调用」。注意 `data → utils`、`engine → {data, models, losses, viz, utils}`
都不存在反向依赖。

```
                        ┌────────────┐
                        │  utils     │◄───────────────┬───────────────┐
                        │  common    │                │               │
                        │  runtime   │                │               │
                        │  dist      │                │               │
                        │  field_    │                │               │
                        │  metrics   │                │               │
                        └─────▲──────┘                │               │
                              │                       │               │
   ┌──────────┐        ┌──────┴───────┐        ┌──────┴─────┐   ┌─────┴────┐
   │  viz     │◄───────┤   data       │        │  models    │   │ losses   │
   │  plots   │        │  dataset     │        │  msfno     │   │ losses   │
   └────▲─────┘        └──────▲───────┘        │  spectral  │   └────▲─────┘
        │                     │                │  baselines │        │
        │              ┌──────┴───────┐        └──────▲─────┘        │
        │              │   engine     │───────────────┴──────────────┘
        │              │  trainer     │
        │              └──────▲───────┘
        │                     │
   ┌────┴─────────────────────┴──────────────────────────────┐
   │  train.py   evaluate.py   scripts/*.py                  │
   └─────────────────────────────────────────────────────────┘
```

### 具体导入关系（逐文件）

| 文件 | 导入的本地模块 | 被谁导入 |
|---|---|---|
| [utils/common.py](file:///d:/FNO_Airfoil/utils/common.py) | —（仅 numpy/yaml） | 全仓库 |
| [utils/runtime.py](file:///d:/FNO_Airfoil/utils/runtime.py) | `utils.common`、`utils.dist`（延迟导入） | 所有入口 |
| [utils/dist.py](file:///d:/FNO_Airfoil/utils/dist.py) | —（torch.distributed） | `runtime`、`engine`、`data`、入口 |
| [utils/field_metrics.py](file:///d:/FNO_Airfoil/utils/field_metrics.py) | —（numpy/scipy） | `evaluate.py`、`run_ablation.py`、`gate_diagnostics.py` |
| [data/dataset.py](file:///d:/FNO_Airfoil/data/dataset.py) | `utils.dist`（延迟） | `engine`、入口、脚本 |
| [models/spectral.py](file:///d:/FNO_Airfoil/models/spectral.py) | — | `models.msfno` |
| [models/msfno.py](file:///d:/FNO_Airfoil/models/msfno.py) | `models.spectral` | `models.__init__`、`engine`、`evaluate.py` |
| [models/baselines.py](file:///d:/FNO_Airfoil/models/baselines.py) | — | `models.__init__` |
| [losses/losses.py](file:///d:/FNO_Airfoil/losses/losses.py) | — | `engine.trainer` |
| [engine/trainer.py](file:///d:/FNO_Airfoil/engine/trainer.py) | `losses`、`models`、`utils`、`viz` | 入口、`run_ablation.py` |
| [viz/plots.py](file:///d:/FNO_Airfoil/viz/plots.py) | —（numpy/matplotlib） | `engine`、入口、脚本 |

## 2.4 三条「单一事实来源」链路

这是本仓库最重要的架构性约定，修改时务必遵守，否则论文数字会出现口径错配：

### 链路 1：输入张量构造

```
data/dataset.py::assemble_sample   ← 唯一构造 X/Y 的地方
   ├─ 训练：AirfoilDataset.__getitem__（缓存 / 非缓存两条路径都调用它）
   ├─ 缓存：_cache_worker
   ├─ 归一化统计：compute_or_load_norm_stats（p_transform 口径一致）
   └─ 跨分辨率：field_metrics.resolution_transfer（grid=64 时复用同一函数）
```

**推论**：改输入通道顺序/数量，只需改 `assemble_sample` + `INPUT_FIELDS`，
但必须同时改 `models/msfno.py::MSFNO.coord_start` 的索引推导与
`losses/losses.py::CompositeLoss._near_wall` 的 SDF 通道位置（硬编码为 `x[:,1:2]`）。

### 链路 2：模型构造

```
models/__init__.py::build_model   ← 按 model.arch 分发
   ├─ "msfno"（默认）→ models.msfno.build_model
   ├─ "unet"        → models.baselines.UNet
   └─ "mlp"         → models.baselines.PointwiseMLP
```

`in_channels` 由 `use_sdf` / `use_coord` **自动推算**：
`1(mask) + use_sdf(1) + 3(工况) + 2·use_coord`。
所以 YAML 里写的 `model.in_channels: 7` 实际不起作用（`build_model` 会覆盖），
这是刻意的——保证模型与数据构造永远一致。

### 链路 3：评估口径

```
run_ablation.py::eval_physical    ← 消融/基线的统一评估协议
   └─ 对**所有变体对称**计算：raw rel L2、centered-p、物理散度、近壁/远场/高频/梯度

evaluate.py::main                 ← 主实验的论文级评估
   └─ 复用 utils/field_metrics.py 的 headline 指标实现

scripts/supplementary_analysis.py      ← 薄封装，键与历史版本一致，不维护第二套实现
```

**推论**：新增指标应加到 `utils/field_metrics.py`，而不是各入口各写一遍。

## 2.5 典型调用序列（训练单步）

```python
# train.py::main → engine/trainer.py::Trainer
Trainer.__init__(cfg, loaders, device, run_dir)
  ├─ build_model(cfg).to(device)          # models/__init__.build_model
  ├─ CompositeLoss(cfg, norm_stats)       # losses/losses.py
  ├─ AdamW + CosineAnnealingLR
  ├─ nn.parallel.DistributedDataParallel  # 仅 world>1
  └─ GradScaler                           # 仅 amp_dtype=="fp16"

Trainer.train_one_epoch(epoch)
  └─ for batch in loaders.train:
       ├─ x,y,mask,cond → device
       ├─ with autocast(dtype=bf16): pred = model(x, cond)
       │                             losses = criterion(pred, y, x=x, mask=mask)
       ├─ scaler.scale(total).backward()  |  total.backward()
       ├─ clip_grad_norm_
       ├─ scaler.step / opt.step
       └─ except OutOfMemoryError → skip batch；isfinite==False → skip step
```

## 2.6 扩展点

| 想做什么 | 改哪里 | 注意 |
|---|---|---|
| 加一个新的网络结构 | `models/` 新建模块 + `models/__init__.build_model` 加分支 | 接口须为 `forward(x, cond)`，返回 `(B,3,H,W)` |
| 加一个新的融合方式 | `models/spectral.py::MultiScaleSpectralConv2d` 的 `fusion_mode` | 同时补 `scripts/gate_diagnostics.py::_gate_weights` |
| 加一个新的损失项 | `losses/losses.py::CompositeLoss.forward` + 配置开关 | 开关为 0 时必须完全跳过，保证消融等价性 |
| 加一个新的评估指标 | `utils/field_metrics.py` | 保证对变体对称 |
| 加一个新的消融变体 | `scripts/run_ablation.py::VARIANTS` | 跑前用 `scripts/_smoke_variants.py` 预检 |
| 换数据集 | 保持 6 通道契约 + 文件名规则，或改 `parse_filename`/`assemble_sample` | 缓存目录名会自动随 sdf/coord 开关区分 |
