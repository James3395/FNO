# GeoMSFNO 云端部署与运行手册

面向 Linux 云服务器的部署文档。改造后的代码满足：

* **无绝对路径** —— 所有输入/输出路径都是相对路径或 `${ENV}` 占位，支持命令行参数与环境变量覆盖；
* **自动输出目录** —— 每次运行自动创建 `output_YYYYMMDD_HHMMSS/`，多次运行互不覆盖；
* **日志双通道** —— 同一份内容同时输出到控制台与 `logs/run.log`；
* **失败可诊断** —— 关键步骤失败给出中文排查建议并以非 0 状态码退出；
* **产物可获取** —— 结束（含失败）时写出 `manifest.json` + `outputs.txt`，并打印绝对路径清单。

> 项目本身的技术说明见仓库根目录的 [`README.md`](../README.md)。

## 0. 当前部署环境

本文档中的示例命令对应**当前这台机器**的实际路径，可直接复制运行：

| 项目 | 路径 |
|---|---|
| 项目根目录 | `/gemini/code/FNO/FNO_Airfoil` |
| 数据集根目录 | `/gemini/code/FNO/dataset` |
| SDF 缓存目录 | `/gemini/code/FNO/dataset_cache`（可选） |
| 产物输出根目录 | `/gemini/code/FNO/FNO_Airfoil/outputs` |

因为数据集正好位于项目根目录的**兄弟目录**，配置文件里 `data.root` 的默认值就是
`${FNO_DATA_ROOT:-../dataset}`，**所以 `--data-root` 可以省略**，直接跑即可：

```bash
cd /gemini/code/FNO/FNO_Airfoil
python scripts/parse_filenames.py          # 不需要任何参数
```

换到别的机器时，只需 `export FNO_DATA_ROOT=<新数据路径>` 或加 `--data-root <新数据路径>`，
代码不用改。

---

## 1. 环境要求

### 1.1 硬件

| 项目 | 最低 | 推荐（实测配置） |
|---|---|---|
| GPU | 8 GB 显存 | NVIDIA RTX 5090 32 GB |
| CPU | 4 核 | 16 核（SDF 缓存构建与 DataLoader 都吃 CPU） |
| 内存 | 16 GB | 64 GB |
| 磁盘 | 60 GB | ≥ 100 GB（数据集 12 GB + SDF 缓存 3.4 GB + 每次运行产物） |

### 1.2 软件

* Linux（Ubuntu 20.04 / 22.04、CentOS 7+ 均可）
* Python **3.10 ~ 3.12**
* NVIDIA 驱动 ≥ 525，CUDA Toolkit 11.8 / 12.1（与所选 PyTorch 版本匹配即可）
* `rsync` / `openssh-client`（本地上传代码用）

### 1.3 依赖安装

```bash
# 1) 创建虚拟环境（推荐，避免污染系统 Python）
python3 -m venv ~/venv/fno
source ~/venv/fno/bin/activate

# 2) 先装与 CUDA 匹配的 PyTorch（RTX 5090/Blackwell 需 cu128+；旧卡可用 cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#    CPU-only 机器改用：pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3) 安装其余依赖（--no-deps 防止把刚装好的 torch 覆盖掉）
pip install -r requirements.txt --no-deps

# 4) 验证
python -c "import torch, numpy, scipy, pandas, yaml, matplotlib; \
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), \
'| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
```

> **版本坑**：`torch < 2.2` 与 `numpy >= 2.0` 的 ABI 不兼容，会出现
> `Failed to initialize NumPy: _ARRAY_API not found`。解决办法二选一：
> `pip install "numpy<2"`，或升级到 `torch>=2.2`。

---

## 2. 数据集准备

数据集放在**服务器任意位置**（不一定要在项目目录内），结构必须如下：

```
<数据根>/
├── train/
│   ├── reg/      *.npz      # 常规工况
│   └── shear/    *.npz      # 带剪切来流
└── test/         *.npz      # 30 个未见翼型的 OOD 测试集
```

每个 `.npz` 含键 `a`，形状 `(6,128,128)`，通道依次为
`ch0=U∞场`、`ch1=AoA场`、`ch2=mask(1=固体)`、`ch3=p`、`ch4=u`、`ch5=v`。

文件名编码：`reg/test` 为 `翼型_速度×100_攻角×100`，`shear` 多一段剪切参数。

参考规模：train/reg 26,722 条（1,475 翼型）、train/shear 27,108 条（1,483 翼型）、test 90 条（30 翼型）。

---

## 3. 代码上传

以下三条任选其一。设服务器为 `user@your.server.ip`，项目部署到 `/gemini/code/FNO/FNO_Airfoil`。

### 3.1 rsync（推荐，增量且可排除产物）

```bash
rsync -avz --progress \
  --exclude '__pycache__/' --exclude '*.pyc' \
  --exclude 'outputs/' --exclude 'results/' --exclude 'dataset/' \
  --exclude '.workbuddy/' \
  ./FNO_Airfoil/ user@your.server.ip:/gemini/code/FNO/FNO_Airfoil/
```

### 3.2 scp（无 rsync 时）

```bash
# 本地先打包（排除缓存与历史产物）
cd /path/to/local
tar czf FNO_Airfoil.tar.gz \
  --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='outputs' --exclude='results' --exclude='dataset' \
  FNO_Airfoil

scp FNO_Airfoil.tar.gz user@your.server.ip:/gemini/code/
ssh user@your.server.ip "cd /gemini/code && tar xzf FNO_Airfoil.tar.gz && ls FNO_Airfoil"
```

### 3.3 git（有仓库时）

```bash
# 首次
ssh user@your.server.ip "git clone <你的仓库地址> /gemini/code/FNO/FNO_Airfoil"
# 后续更新
ssh user@your.server.ip "cd /gemini/code/FNO/FNO_Airfoil && git pull"
```

### 3.4 上传后立即自检

```bash
ssh user@your.server.ip
cd /gemini/code/FNO/FNO_Airfoil
source ~/venv/fno/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ls configs/
```

---

## 4. 目录结构说明

```
FNO_Airfoil/
├── train.py                 # 训练入口（单卡 / torchrun 多卡）
├── evaluate.py              # 评估入口（出图表 + 原始数据落盘）
├── requirements.txt         # 依赖清单
├── README.md                # 项目技术说明
├── deploy/
│   └── README.md            # 本文档
│
├── configs/                 # 配置（无绝对路径，全用 ${ENV} 占位）
│   ├── debug.yaml           #   冒烟测试：64 样本 / 2 epoch，CPU 可跑
│   ├── cloud_full.yaml      #   全量训练：5.4 万样本 / 50 epoch / batch 64（RTX 5090 32G）
│   ├── cloud_p1medium.yaml  #   全量训练：P1.medium 40GB 适配 / batch 32
│   ├── eval_cloud.yaml      #   评估配置（架构须与权重一致）
│   └── cloud_ablation.yaml  #   消融与基线实验
│
├── data/        # 数据集读取、SDF、归一化、划分
├── models/      # MSFNO 主模型 + U-Net/MLP 基线
├── engine/      # 训练器（含 OOM/NaN 容错与应急检查点）
├── losses/      # 复合损失
├── viz/         # 论文级绘图
├── utils/
│   ├── common.py    # 路径解析 ${ENV}、配置加载、指标
│   ├── runtime.py   # 输出目录、日志、清单、信号处理  ← 本次改造核心
│   └── dist.py      # DDP 工具
│
├── scripts/
│   ├── run_ablation.py       # 消融/基线批量实验（支持断点续跑）
│   ├── supplementary_analysis.py  # 气动力 R²、压力结构、跨分辨率迁移
│   ├── parse_filenames.py    # 数据集统计（论文 Table 1 数据来源）
│   ├── inspect_data.py       # 数据格式自检
│   ├── visualize_samples.py  # 样本通道可视化
│   ├── cloud_rerun.sh        # 补实验一键脚本
│   └── _legacy/              # 已被 evaluate.py 覆盖的旧脚本
│
├── paper/       # 论文与图表溯源文档
└── outputs/     # ★ 所有运行产物（自动创建，见第 7 节）
```

**关于 `FNO_PROJECT_ROOT`**：项目根目录默认取 `utils/` 的上一级，即代码所在目录。
只有当你在别处调用这些脚本时才需要显式设置它。

---

## 5. 路径与配置

覆盖优先级：**命令行参数 > 环境变量 > 配置文件 > 内置默认值**

| 用途 | 命令行参数 | 环境变量 | 配置文件键 | 默认值 |
|---|---|---|---|---|
| 项目根目录 | — | `FNO_PROJECT_ROOT` | — | 代码所在目录 |
| 数据集根目录 | `--data-root` | `FNO_DATA_ROOT` | `data.root` | `../dataset`（项目根兄弟目录） |
| 输出根目录 | `--output-root` | `FNO_OUTPUT_ROOT` | — | `outputs`（相对项目根） |
| SDF 预计算缓存 | `--cache-dir` | `FNO_CACHE_DIR` | `data.cache_dir` | 空＝不使用缓存 |
| 归一化统计 | `--norm-stats` | — | `paths.norm_stats` | `<输出目录>/norm_stats.json` |

配置文件里写 `${FNO_DATA_ROOT:-dataset}` 这种占位符即可，加载时自动展开。

一次性设置（写进 `~/.bashrc` 免去每次输入）：

```bash
cat >> ~/.bashrc <<'EOF'
export FNO_DATA_ROOT=/gemini/code/FNO/dataset
export FNO_OUTPUT_ROOT=/gemini/code/FNO/FNO_Airfoil/outputs
export FNO_CACHE_DIR=/gemini/code/FNO/dataset_cache
EOF
source ~/.bashrc
```

---

## 6. 完整运行命令

以下均假设已在项目根目录、已激活虚拟环境。

### 6.1 冒烟测试（上传后务必先跑）

数据集默认指向项目根目录的兄弟目录 `../dataset`（即 `/gemini/code/FNO/dataset`），
所以以下命令**不需要 `--data-root`**。

```bash
# 数据格式自检：应打印 train/reg 26722 条、train/shear 27108 条、test 90 条
python scripts/parse_filenames.py

# 通道统计检查
python scripts/inspect_data.py

# 极小规模训练（1 epoch、64 样本，几十秒出结果）
python train.py --config configs/debug.yaml --set train.epochs=1 --tag smoke
```

### 6.2 全量训练（单卡，P1.medium 40GB）

**推荐用 `tmux` 跑**，这样 epoch 进度直接显示在会话里，断线后重连也能继续看：

```bash
# 1. 新建 tmux 会话
tmux new -s fno

# 2. 在 tmux 里执行训练（当前配置已针对 P1.medium 40GB 调小 batch）
python train.py --config configs/cloud_p1medium.yaml \
    --cache-dir /gemini/code/FNO/dataset_cache \
    --tag full

# 3. 按 Ctrl+B，再按 D，脱离会话；之后可随时重连
#    tmux attach -t fno
```

> 如果你想沿用原来的 `cloud_full.yaml`（batch 64），请确认 GPU 显存空闲 ≥32 GB，
> 否则会出现 OOM。出现 OOM 时直接改 `--set train.batch_size=32 train.lr=0.0005`。

### 6.3 全量训练（多卡 DDP）

```bash
torchrun --nproc_per_node=4 --master_port=29500 \
    train.py --config configs/cloud_p1medium.yaml \
    --cache-dir /gemini/code/FNO/dataset_cache \
    --tag full_4gpu
```

> 多卡时 `train.batch_size` 是**每卡** batch，等效 batch = `batch_size × GPU 数`。

### 6.4 评估（出图表 + 原始数据）

```bash
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto --tag eval
```

`--ckpt auto` 会自动在输出根下找最近一次运行产出的 `best.pth`；
也可以显式指定路径：

```bash
python evaluate.py --config configs/eval_cloud.yaml \
    --ckpt outputs/output_20260829_161500/checkpoints/best.pth \
    --tag eval
```

### 6.5 补充定量分析

```bash
python scripts/supplementary_analysis.py --config configs/eval_cloud.yaml \
    --ckpt outputs/output_20260829_161500/checkpoints/best.pth
```

### 6.6 消融与基线实验

```bash
# 冒烟（先确认能跑通）
python scripts/run_ablation.py --base configs/debug.yaml \
    --variants MLP --epochs 1 --max-samples 64

# 全量（复用主实验的归一化统计可省一次统计时间）
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --cache-dir /gemini/code/FNO/dataset_cache \
    --norm-stats outputs/output_20260829_161500/norm_stats.json

# 只跑部分变体 / 多种子
python scripts/run_ablation.py --base configs/cloud_ablation.yaml --variants UNet MLP
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --variants GeoMSFNO_full --seeds 1 2
```

可用变体：`GeoMSFNO_full`、`wo_multiscale`、`wo_local_bypass`、`wo_film`、
`pure_FNO`、`UNet`、`MLP`、`wo_grad_loss`、`wo_cont_loss`、`wo_nearwall`、
`p_center`、`p_center_over_q`、`p_over_q`。

### 6.7 断点续跑

训练中断后（含被 kill），用应急检查点继续：

```bash
python train.py --config configs/cloud_p1medium.yaml \
    --resume outputs/output_20260829_161500/checkpoints/emergency.pth \
    --norm-stats outputs/output_20260829_161500/norm_stats.json \
    --tag full_resumed
```

续跑会恢复权重、优化器状态、学习率调度器位置与历史曲线。
**务必同时传 `--norm-stats`**，否则归一化统计会重算，与之前不可比。

---

## 7. 后台运行与查看进度

长时间训练**强烈推荐用 `tmux`**：训练进度直接显示在会话里，SSH 断线后重连仍能继续看，
比 `nohup + tail` 更直观。

### 7.1 tmux（推荐）

启动训练：

```bash
cd /gemini/code/FNO/FNO_Airfoil
source ~/venv/fno/bin/activate

tmux new -s fno
# 在 tmux 里执行：
python train.py --config configs/cloud_p1medium.yaml \
    --cache-dir /gemini/code/FNO/dataset_cache --tag full
```

操作：

```bash
tmux attach -t fno        # 重新连接，直接看到 epoch 进度
tmux ls                   # 列出会话
tmux kill-session -t fno  # 彻底结束会话
```

在 tmux 里按 `Ctrl+B` 再按 `D` 即可脱离，训练继续在后台跑。

### 7.2 快速查看最新状态（不用进 tmux）

训练每完成一个 epoch 都会把最新状态写到 `status.txt`，
另开终端直接 `cat` 即可：

```bash
# 查看最新 epoch、loss、val_relL2
cat outputs/output_*_full/status.txt

# 看完整日志
tail -f outputs/output_*_full/logs/run.log

# 扫异常
grep -E "ERROR|WARNING|OOM|显存不足" outputs/output_*_full/logs/run.log
```

### 7.3 nohup（备选）

如果服务器没有 tmux：

```bash
nohup python train.py --config configs/cloud_p1medium.yaml \
    --cache-dir /gemini/code/FNO/dataset_cache --tag full \
    > train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

查看：

```bash
tail -f train_*.log                       # 实时看控制台输出
cat outputs/output_*_full/status.txt      # 最新 epoch 状态
tail -f outputs/output_*/logs/run.log     # 结构化日志
```

---

## 8. 输出文件说明

### 8.1 输出目录结构

每次运行自动创建，**同一秒内重复启动会自动加 `-2`、`-3` 后缀，绝不覆盖**：

```
outputs/
└── output_20260829_161500_full/          ← 时间戳 + --tag
    ├── manifest.json                    产物清单（JSON，含绝对路径与大小）
    ├── outputs.txt                      产物清单（纯文本，可直接看）
    ├── config_resolved.yaml             本次运行实际生效的完整配置
    ├── status.txt                       最新 epoch 状态（一行，cat 即可看）
    │
    ├── logs/
    │   └── run.log                      完整日志（与控制台同内容）
    │
    ├── checkpoints/
    │   ├── best.pth                     验证集最优权重
    │   ├── final.pth                    最后一个 epoch 的权重
    │   └── emergency.pth                异常/被 kill 时的应急权重（可 --resume）
    │
    ├── metrics/
    │   ├── history.json                 逐 epoch 训练/验证损失与 rel-L2
    │   ├── metrics.csv                  逐样本相对 L2 误差 + 工况
    │   ├── forces.csv                   逐样本 CL/CD 真值与预测
    │   ├── metrics_summary.json         汇总指标
    │   ├── pressure_gauge.json          压力规范自由度分解
    │   └── supplementary_analysis.json       补充分析（若运行了该脚本）
    │
    ├── figures/                         全部 300 dpi 图表
    │   ├── loss_curves.png / parity.png / parity_centered.png
    │   ├── error_hist.png / error_cdf.png / spatial_error.png
    │   ├── error_vs_velocity.png / error_vs_aoa.png / box_by_airfoil.png
    │   ├── forces.png
    │   ├── field_compare/*.png          逐样本 真值/预测/误差 云图
    │   ├── cp_profile/*.png             表面压力系数分布
    │   ├── velocity_profiles/*.png      速度型
    │   ├── divergence/*.png             连续性残差
    │   └── train_progress/epoch_*.png   训练过程快照
    │
    ├── raw/                             ★ 离线重画全部图表所需的原始数据
    │   ├── test_arrays.npz              pred / true / mask 原始数组
    │   └── test_meta.csv                样本名与工况
    │
    └── norm_stats.json                  归一化统计（续跑/评估需复用）
```

### 8.2 关键产物一览

| 文件 | 格式 | 内容 |
|---|---|---|
| `manifest.json` | JSON | 全部产物清单：相对路径、绝对路径、大小、说明、运行状态 |
| `outputs.txt` | TXT | 同上，纯文本版 |
| `config_resolved.yaml` | YAML | 本次运行实际生效配置（含所有覆盖后的最终值） |
| `logs/run.log` | LOG | 完整日志，与控制台输出一致 |
| `checkpoints/best.pth` | PTH | 验证集最优权重，含 `model/optimizer/scheduler/epoch/history/config` |
| `metrics/history.json` | JSON | 逐 epoch 的 `train_loss / val_loss / val_rel_l2 / lr` |
| `metrics/metrics.csv` | CSV | 逐样本 `rel_l2_p/u/v/mean` + `airfoil/velocity/aoa/shear` |
| `metrics/forces.csv` | CSV | 逐样本 `CL_true/CL_pred/CD_true/CD_pred` |
| `metrics/metrics_summary.json` | JSON | 参数量、推理延迟、各通道误差均值/中位数、CL/CD 的 R² 与 MAE |
| `metrics/pressure_gauge.json` | JSON | 去均值前后压力误差、压力 datum 与工况的相关性 |
| `raw/test_arrays.npz` | NPZ | `pred (N,3,128,128)`、`true`、`mask`、`files` —— 离线重画全部图表所需 |
| `figures/*.png` | PNG | 论文级图表，300 dpi |

> `raw/test_arrays.npz` 是关键：有了它，即使删掉数据集和权重，也能离线重画
> 场对比、parity、空间误差、Cp、散度等原先"必须重跑模型才能重绘"的图表。

### 8.3 运行结束时的终端输出

无论成功还是失败，最后都会打印：

```
========================================================================
运行结束：success
========================================================================
输出目录（绝对路径）：/gemini/code/FNO/FNO_Airfoil/outputs/output_20260829_161500_full
生成文件 43 个，总大小 1.2 GB
  checkpoints/best.pth                  896.4 MB  验证集最优权重
  figures/parity.png                    438.1 KB
  metrics/metrics.csv                     6.2 KB  逐样本相对 L2 误差与工况
  ...
完整清单：/gemini/code/FNO/FNO_Airfoil/outputs/.../manifest.json
========================================================================
取数命令： scp -r user@host:/gemini/code/FNO/FNO_Airfoil/outputs/... ./
========================================================================
```

### 8.4 把结果取回本地

```bash
# 整目录
scp -r user@your.server.ip:/gemini/code/FNO/FNO_Airfoil/outputs/output_20260829_161500_full ./

# 或只取数据文件（跳过体积大的权重）
rsync -avz --exclude 'checkpoints/' \
  user@your.server.ip:/gemini/code/FNO/FNO_Airfoil/outputs/output_20260829_161500_full/ ./result_full/

# 找最近一次运行
ssh user@your.server.ip "ls -dt /gemini/code/FNO/FNO_Airfoil/outputs/output_* | head -3"
```

---

## 9. 退出码

| 码 | 含义 |
|---|---|
| `0` | 成功 |
| `1` | 运行异常（堆栈已写入日志） |
| `130` | 被 Ctrl-C 中断 |
| `143` | 被 SIGTERM 终止（`kill`、云平台抢占） |
| 其它非 0 | 脚本内部 `sys.exit(n)` |

被中断时同样会写出 `manifest.json`，并保存 `checkpoints/emergency.pth` 供续跑。

---

## 10. 常见报错排查

### 10.1 `数据集根目录 (data.root)不存在：/xxx`

程序启动时检查 `data.root` 及 `train/reg`、`train/shear`、`test` 三个子目录。

```bash
ls /gemini/code/FNO/dataset                       # 看数据在哪
ls /gemini/code/FNO/dataset/train/reg | head      # 看结构对不对
export FNO_DATA_ROOT=/正确的/路径           # 或用 --data-root 显式指定
```

### 10.2 `Failed to initialize NumPy: _ARRAY_API not found`

`torch<2.2` 与 `numpy>=2.0` 的 ABI 冲突。

```bash
pip install "numpy<2"        # 或
pip install --upgrade "torch>=2.2"
```

### 10.3 `CUDA out of memory`

训练器已内置 OOM 容错：单个 batch 显存不足会**跳过该 batch 并继续**，
日志里出现 `显存不足，已跳过`。若频繁出现，说明 batch 太大：

```bash
python train.py --config configs/cloud_full.yaml --set train.batch_size=32
# U-Net 基线尤其吃显存，可降到 16
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    --variants UNet --set train.batch_size=32
```

其它手段：关闭 `train.cudnn_benchmark`、减小 `model.width`、把 `amp_dtype` 从 `bf16` 改成 `fp16`。

### 10.4 `权重文件缺少 'model' 字段`

传了 `torch.save(model)` 保存的整个模型对象。本项目保存的是字典，
应传 `checkpoints/best.pth` 这类由训练器产出的文件。

### 10.5 `size mismatch for ...` 加载权重时

`configs/*.yaml` 里的 `model.*` 与训练该权重时的架构不一致。
核对 `width`、`n_layers`、`modes_list`、`use_sdf`、`use_coord`、`arch`。

### 10.6 `[cache] 磁盘空间不足！`

SDF 缓存需要空间（sdf 模式约 3.4 GB，full 模式约 34 GB）。

```bash
df -h
# 方案一：换个更大的缓存位置
export FNO_CACHE_DIR=/更大的分区/dataset_cache
# 方案二：不用缓存（每次现场算 SDF，慢一些但省磁盘）
python train.py --config configs/cloud_full.yaml --cache-dir ""
```

### 10.7 `No space left on device`（运行中）

```bash
du -sh outputs/* | sort -h | tail       # 找出占空间最大的运行
rm -rf outputs/output_旧日期_*/checkpoints/final.pth
find outputs -name "epoch_*.png" -delete   # 删除训练过程快照
```

### 10.8 torchrun 多卡启动后卡住不动

多半是端口被占用或 `num_workers` 过高。

```bash
torchrun --nproc_per_node=4 --master_port=29501 train.py ...   # 换端口
pkill -f "train.py"; sleep 3                                    # 清掉僵尸进程
nvidia-smi                                                      # 确认 GPU 没被别人占
# 还不行就把 train.num_workers 降到 4、persistent_workers 设为 false
```

### 10.9 DataLoader 报 `Too many open files` 或 worker 被杀

```bash
ulimit -n                       # 查看当前限制
ulimit -n 65535                 # 临时调高
# 同时把配置里的 train.num_workers 调小
```

### 10.10 训练损失出现 NaN

检查日志中的 `损失为 nan/inf，已跳过该步`。若大量出现：

* 把 `amp_dtype` 从 `bf16` 改成 `fp16` 或 `none`（关掉混合精度）；
* 降低 `train.lr`（如 `1e-4`）；
* 检查数据里是否有异常值：`python scripts/inspect_data.py --data-root ...` 看各通道 min/max。

### 10.11 权限问题 `Permission denied`

```bash
chmod +x scripts/cloud_rerun.sh
chmod -R u+w outputs/            # 若以不同用户跑过
```

### 10.12 找不到上一次运行的输出目录

```bash
ls -dt outputs/output_* | head -5                       # 最近 5 次
ls -dt outputs/output_*/checkpoints/best.pth | head -1  # 最近一次的最优权重
grep -l "success" outputs/*/manifest.json | tail -3     # 最近成功的运行
```

---

## 11. 推荐的标准流程

```bash
# 1. 上传（本地执行）
rsync -avz --exclude '__pycache__/' --exclude 'outputs/' --exclude 'results/' \
  ./FNO_Airfoil/ user@server:/gemini/code/FNO/FNO_Airfoil/

# 2. 登录 + 环境
ssh user@server
cd /gemini/code/FNO/FNO_Airfoil && source ~/venv/fno/bin/activate

# 3. 自检（应看到 26722 / 27108 / 90）
python scripts/parse_filenames.py --data-root /gemini/code/FNO/dataset

# 4. 冒烟（确认代码能跑通再提交长任务）
python train.py --config configs/debug.yaml --data-root /gemini/code/FNO/dataset \
    --set train.epochs=1 --tag smoke

# 5. 正式训练（后台）
nohup python train.py --config configs/cloud_full.yaml \
    --data-root /gemini/code/FNO/dataset --cache-dir /gemini/code/FNO/dataset_cache --tag full \
    > train.log 2>&1 &
echo $! > train.pid

# 6. 盯进度
tail -f outputs/output_*_full/logs/run.log

# 7. 评估
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto \
    --data-root /gemini/code/FNO/dataset --tag eval

# 8. 取回（本地执行）
scp -r user@server:/gemini/code/FNO/FNO_Airfoil/outputs/output_*_eval ./result_eval/
```
