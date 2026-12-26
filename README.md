# GeoMSFNO —— 几何条件多尺度傅里叶神经算子（翼型 RANS 流场代理求解）

基于 Li et al. (ICLR 2021)《Fourier Neural Operator for Parametric PDEs》的核心思想，
面向 **RANS 翼型流场预测** 提出的**改进型**神经算子架构与完整实验工程。

> 学习映射：`(翼型几何 + 来流工况) → (压力场 p, 速度场 u, v)`，128×128 规则网格。

> **部署到 Linux 云服务器**：环境安装、代码上传、运行命令、产物说明与排错步骤，
> 全部见 [`deploy/README.md`](deploy/README.md)。
>
> 代码不含任何绝对路径：输入/输出路径均支持命令行参数与环境变量覆盖，
> 每次运行自动创建 `outputs/output_YYYYMMDD_HHMMSS/` 目录，产物互不覆盖。

---

## 1. 与原始 FNO 的差异（创新点）

| 维度 | 原始 FNO (Li et al. 2021) | 本工作 GeoMSFNO | 设计动机 |
|---|---|---|---|
| 谱分支 | 单一模态截断 | **多尺度并行谱分支 + 门控融合**（`use_multiscale`） | 单一截断丢高频；低频分支捕获远场光滑结构，高频分支捕获激波/剪切层 |
| 局部细节 | 仅 1×1 卷积 `W` | **并行轻量残差 CNN 局部旁路**（`use_local_bypass`） | 边界层、激波是局部/高频/非周期特征，全局谱方法难以分辨 |
| 工况注入 | 常数场拼接 | **FiLM 逐块特征调制**（`use_film`） | 对 (U∞, AoA, 剪切率) 的全局调制能力更强 |
| 几何编码 | 坐标网格 | **mask + SDF + 坐标**（`use_sdf/use_coord`） | 显式几何先验，SDF 刻画到壁面距离 |
| 非线性 | ReLU | **GELU** | 谱域训练更平滑 |
| 损失 | 相对 L2 | **掩码感知 L2 + 近壁加权 + 物理残差 + 梯度项** | 固体域无效、近壁区是气动关键、连续性软约束、梯度项锐化激波 |

每个改进点都有**配置开关**，可单独关闭做消融。

---

## 2. 数据

- 原始数据 `../dataset/`：每个 `.npz` 键为 `a`，shape `(6,128,128)` float64。
- 通道：`ch0`=来流速度场 U∞、`ch1`=攻角场 AoA、`ch2`=几何掩码(1=固体)、`ch3`=压力 p、`ch4`=u、`ch5`=v。
- 命名：`reg/test` 为 `翼型_速度×100_攻角×100`；`shear` 多一段剪切参数（`翼型_剪切_速度_攻角`），剪切率仅在文件名中，已解析为额外输入。
- **模型输入张量 X (7,H,W)**：`[mask, sdf, U_field, AoA_field, shear_field, coord_x, coord_y]`
- **模型输出 Y (3,H,W)**：`[p, u, v]`
- 归一化：流体域逐字段标准化，统计量缓存于 `<输出目录>/norm_stats.json`，测试时反归一化。
- 划分：train/reg + train/shear 合并 → train/val（可按翼型划分测几何泛化）；`dataset/test` 为 **30 种未见翼型的 OOD 测试集**。

---

## 3. 目录结构与各文件作用

```
FNO_Airfoil/
├── configs/
│   ├── debug.yaml            # 小规模调试：64 样本/2 epoch，CPU 可跑通
│   ├── cloud_full.yaml       # 云端全量：batch 64，适配 RTX 5090 32G
│   ├── cloud_p1medium.yaml   # 云端全量：batch 32，适配 P1.medium 40GB
│   ├── eval_cloud.yaml       # 评估配置：架构须与被评估的权重一致
│   └── cloud_ablation.yaml   # 消融/基线：15 个变体 × 50 epoch
├── data/
│   └── dataset.py            # NPZ 懒加载 Dataset、归一化统计、train/val/test 划分、SDF、DataLoader
├── models/
│   ├── spectral.py           # SpectralConv2d（标准谱卷积）+ MultiScaleSpectralConv2d（多尺度+门控）
│   └── msfno.py              # 主模型 MSFNO（FiLM、局部旁路、多尺度开关）、build_model、参数量
├── losses/
│   └── losses.py             # 掩码感知相对L2、近壁加权、连续性残差、梯度(Sobolev)项
├── engine/
│   └── trainer.py            # 训练/验证循环、AdamW、Cosine/Step 调度、断点续训、history 记录
├── utils/
│   └── common.py             # 配置读写、种子、日志、计时、反归一化、numpy 相对L2
├── viz/
│   └── plots.py              # 论文级图表：损失曲线、parity、空间误差、误差直方图/CDF、工况对比、Cp/速度型/散度/气动力
├── scripts/
│   ├── inspect_data.py       # 数据格式抽样检查（键/形状/通道统计）
│   ├── visualize_samples.py  # 通道空间分布可视化
│   ├── parse_filenames.py    # 文件名编码解析与翼型统计
│   └── run_ablation.py       # 消融实验运行器（多变体训练+评估+对比图）
├── train.py                  # 训练入口（支持 --set 覆盖任意配置）
├── evaluate.py               # 测试集评估 + 全部图表与数值产出 + 原始数据落盘
├── requirements.txt          # 依赖清单
├── utils/runtime.py          # 输出目录 / 日志 / 产物清单 / 信号处理（云端运行地基）
├── deploy/
│   └── README.md             # 云端部署与运行手册
├── results/                  # 论文全部实验记录（15.7 MB，见 results/README.md）
│   ├── variants/             # 25 个变体的逐样本指标（Table 5、§4.7）
│   ├── E14_supplementary_seeds/  # 补充种子（三种子稳健性）
│   ├── supplementary_analysis/  # 补充分析 S1–S12（区域异质性与网格收敛）
│   ├── fine_cfd_cases/       # 12 个细网格 CFD 算例（含 3 个高攻角 + 分离诊断）
│   ├── shear_bl_full/        # 剪切子集边界层统计
│   └── export/               # 三种子汇总、力系数、数据划分
├── paper/                    # 论文稿件与 LaTeX 源（未纳入本仓库）
└── outputs/                  # 每次运行自动生成的实验产物（未纳入版本控制）
```

### outputs/output_YYYYMMDD_HHMMSS/ 产物
```
outputs/output_<时间戳>[_<tag>]/
├── manifest.json             # 产物清单（JSON：相对路径/绝对路径/大小/说明）
├── outputs.txt               # 产物清单（纯文本）
├── config_resolved.yaml      # 实际生效配置（含命令行覆盖）
├── logs/run.log              # 完整日志（与控制台同内容）
├── loss_curves.png           # 损失/指标曲线（每 epoch 实时更新）
├── checkpoints/
│   ├── best.pth              # 验证集最优（仅刷新时写）
│   ├── final.pth             # 训练结束（last.pth 仅当 checkpoint.save_last=true 才出现）
│   └── emergency.pth         # 异常/被 kill 时的应急权重（可 --resume 续跑）
├── norm_stats.json           # 归一化统计量
├── metrics/
│   ├── history.json          # 逐 epoch 损失/指标
│   ├── metrics.csv           # 逐样本各通道相对误差 + 工况
│   ├── forces.csv            # 逐样本 CL/CD 真值 vs 预测
│   ├── metrics_summary.json  # 总体统计 + 参数量 + 单样本推理耗时
│   └── pressure_gauge.json   # 压力规范自由度分解
├── raw/
│   ├── test_arrays.npz       # 测试集 pred/true/mask 原始数组（离线重画全部图表）
│   └── test_meta.csv         # 测试集样本名与工况
├── figures/
│   ├── train_progress/       # 训练过程预测快照（每 vis_every 个 epoch）
│   ├── field_compare/*.png   # 真值/预测/误差 云图（每样本）
│   ├── parity.png            # 预测 vs 真值散点 + R²
│   ├── spatial_error.png     # 测试集平均/最大误差空间分布
│   ├── error_hist.png        # 误差分布直方图
│   ├── error_cdf.png         # 误差累积分布
│   ├── error_vs_velocity.png # 误差随来流速度
│   ├── error_vs_aoa.png      # 误差随攻角
│   ├── box_by_airfoil.png    # 按翼型分组误差箱线（最难样本）
│   ├── cp_profile/*.png      # 翼型表面 Cp 沿弦向分布（自动判别弦轴）
│   ├── velocity_profiles/*.png 速度型 u(y)
│   ├── divergence/*.png      # 连续性残差云图
│   └── forces.png            # CL/CD 预测 vs 真值（压力积分近似）
```

---

## 4. 快速开始

### 4.1 环境
```bash
python -m venv ~/venv/fno && source ~/venv/fno/bin/activate
# GPU 机器先装与 CUDA 匹配的 torch，再装其余依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 5090/Blackwell 需 cu128+；旧卡可换 cu121
pip install -r requirements.txt --no-deps
```

### 4.2 小规模调试（验证流程，CPU 可跑）
```bash
cd FNO_Airfoil
python train.py --config configs/debug.yaml --set train.epochs=1 --tag smoke
python evaluate.py --config configs/debug.yaml --ckpt auto --tag smoke_eval
```

### 4.3 云服务器全量训练（单卡 RTX5090 32G / P1.medium 40GB）
```bash
# 数据集默认取 ../dataset（项目根目录的兄弟目录），可用环境变量覆盖
export FNO_DATA_ROOT=/path/to/dataset   # 可选

# 单卡启动（自动用 CUDA + bf16 混合精度 + TF32 + cuDNN benchmark）
python train.py --config configs/cloud_full.yaml      # RTX 5090 32G
python train.py --config configs/cloud_p1medium.yaml  # P1.medium 40GB

# 4 卡 DDP（无需改代码）
torchrun --nproc_per_node=4 train.py --config configs/cloud_p1medium.yaml

# 断点续训（从应急检查点或 last.pth 继续，务必同时指定 norm_stats）
python train.py --config configs/cloud_p1medium.yaml \
  --resume outputs/output_20260829_161500/checkpoints/emergency.pth \
  --norm-stats outputs/output_20260829_161500/norm_stats.json \
  --tag resumed

# 训练完成后评估（--ckpt auto 自动找最近一次运行的 best.pth）
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto --tag eval

# 消融实验
python scripts/run_ablation.py --base configs/cloud_ablation.yaml
```

> 每次运行都会在 `outputs/` 下新建 `output_YYYYMMDD_HHMMSS/`，结束时打印绝对路径与
> 生成文件清单，同时写出 `manifest.json` / `outputs.txt` / `status.txt`。
> 长任务推荐用 `tmux` 跑，进度直接显示在会话里。

> 若后续改用多卡（如 4×RTX5090），无需改代码，把 `python` 换成 `torchrun --nproc_per_node=N` 即可，DDP 与分布式采样器会自动启用。

**单卡加速已内置**（无需改代码）：
- `bf16` 混合精度（RTX5090 Blackwell 原生支持；谱卷积的 FFT 内部强制走 fp32，数值稳定）
- TF32 矩阵乘 + cuDNN benchmark（固定尺寸自动选最优卷积/FFT 算子）
- **数据缓存**（`data.cache_dir`）：首次把全部样本预计算成未压缩 `.npy`（跳过逐样本 SDF 距离变换 + npz 解压 + 标准化），之后每个 epoch 只做快速 npy 读取，GPU 不再空等数据。首次运行会多花几分钟建缓存，后续 epoch 大幅提速（实测 300s/epoch → 约 1/3~1/5）
- DataLoader `persistent_workers=true` + `prefetch_factor=4` + `num_workers=12`，跨 epoch 复用、预取隐藏 I/O
- 训练损失在 GPU 上累加、仅日志时 `.item()`，减少 CPU-GPU 同步
- 权重存的是去 DDP 前缀的 `state_dict`，评估时直接加载，无需多卡

**调显存/速度**（`--set` 覆盖）：
```bash
# 显存富余（32G 单卡）→ 加大 batch（等效 batch 即 batch_size 本身）
python train.py --config configs/cloud_full.yaml --set train.batch_size=128
# 显存吃紧（如 40GB 共享卡）→ 减小 batch，学习率等比例下调
python train.py --config configs/cloud_p1medium.yaml --set train.batch_size=16 train.lr=0.00025
# 想再榨速度（实验性，首次编译慢）：torch.compile
python train.py --config configs/cloud_full.yaml --set train.compile=true
# 切换 sdf/coord 消融开关时缓存目录自动区分；若改了归一化需重建：--set data.norm_recompute=true
```

### 4.4 常用覆盖参数（--set key=value）
```bash
python train.py --config configs/cloud_p1medium.yaml \
  --set train.epochs=300 train.batch_size=32 model.width=96 model.n_layers=8
# 关闭某改进点做消融
python train.py --config configs/cloud_p1medium.yaml --set model.use_local_bypass=false
python train.py --config configs/cloud_p1medium.yaml --set loss.lambda_continuity=0
```

---

## 5. 关键超参数（cloud_full）

| 参数 | 值 | 说明 |
|---|---|---|
| width | 64 | 谱层通道宽 |
| n_layers | 6 | 谱块数 |
| modes_list | [[12,12],[24,24],[48,48]] | 多尺度分支截断模态 |
| batch_size / lr / epochs | 64 / 1e-3 / 50 | AdamW + Cosine；best-ckpt 约在 epoch 5，50 epoch 统一预算 |
| near_wall_weight | 1.0 | 近壁加权强度 |
| lambda_gradient / continuity | 0.1 / 0.01 | 梯度项/连续性项权重 |
| continuity_physical | false | 论文 legacy 口径（标准化空间散度）；true=物理尺度修正版（消融 full_physcont） |

---

## 6. 备注
- 产物默认写入项目内的 `outputs/`（自包含，便于整体迁移）；可用 `--output-root` 或
  `FNO_OUTPUT_ROOT` 指到别处（例如更大的数据盘）。
- 代码中不含任何绝对路径，输入/输出路径统一相对项目根解析，便于直接部署到任意 Linux 服务器。
- 长时间训练的稳定性已内置：单 batch 显存不足自动跳过并继续；损失出现 NaN/Inf 跳过该步；
  任何异常退出前保存 `checkpoints/emergency.pth`；收到 SIGTERM/SIGINT 也会先落盘清单再退出。
- `dataset/test` 为几何 OOD 集，用于检验对未见翼型的泛化——这是论文的核心卖点之一。
- 烟雾测试仅用数十样本、1–2 epoch，误差接近 1.0 属正常；全量训练后才会收敛到低误差。
