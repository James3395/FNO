# GeoMSFNO 云服务器复现运行手册（统一 50 epoch 协议）

> 本手册按**执行顺序**给出在云服务器上复现论文主要结论所需的全部命令。
> 每条命令标注 **[作用]** 与 **[前提]**；请逐条执行，不要跳步。
> 配套代码修订见仓库根 `README.md` 与 `scripts/run_all_paper.sh`（全流程编排）。
>
> **本地路径约定（本手册中的"本地"指你的 Windows 机器）**：项目根 `D:\PC\FNO_Airfoil`，数据集 `D:\PC\FNO\dataset`。
> **服务器路径约定**：项目根 `/data/FNO/FNO_Airfoil`，数据集 `/data/FNO/dataset`，SDF 缓存 `/data/FNO/dataset_cache`，虚拟环境 `/home/ubuntu/geo`。
> 若你的服务器路径不同，请全局替换后再执行；代码本身不含绝对路径，全部由环境变量/参数注入。

---

## 0. 读前须知：协议、结论与诚实性边界

**统一协议（本次修订后）**

| 项 | 值 | 说明 |
|---|---|---|
| 训练预算 | **所有变体 50 epoch** | 验证最优检查点约在 epoch 5 出现（早饱和），50 epoch + best-ckpt 足以复现论文结论；主模型与基线/消融同预算，消除"200 vs 50"的不公平对照 |
| 检查点选择 | airfoil-disjoint 验证集最优 `best.pth` | 与论文一致 |
| 连续性损失 | `loss.continuity_physical: false` | **论文 legacy 口径**（标准化空间散度），论文全部 headline 数字由此产生；`true` 为审稿修正的物理尺度版，作为消融变体 `full_physcont` 并列报告 |
| 划分 | `val_by_airfoil: true`，5% 翼型留出；seed 0 时 51,133/2,697/90 | 划分随 `cfg.seed` 变化（与 2026-11 套件一致）；如需多种子固定划分，设 `data.split_seed: 0` |
| 权重保存 | **默认全部保留** | 2026-11 事故中"评估后删权重"导致全部 best.pth 永久丢失；现仅 `--delete-ckpt` 显式开启才删 |
| 评估入口 | `evaluate.py` 单一入口 | 一次性产出 Table 2/3 全部数字、pattern 相关、幅值比、prms/q、64×64 迁移、CL/CD、延迟（batch 摊销 + batch=1）、全部图与原始数组 |

**能复现的主要结论**：速度场高精度（u/v 中位相对 L2 约 2%/5.5% 量级）；压力**分布**被准确捕捉而 raw 误差被逐样本压力 datum 主导（centred 后大幅下降）；压力积分力的**排序**保持；几何泛化早饱和（epoch 5 最优）；128→64 零样本迁移温和退化；CPU 单场推理约 0.1 s；gauge-fixed 压力目标消除 datum  artefact。

**诚实性边界（重要）**：代码保证*协议公平、口径统一、产物可追溯*，但**不保证有利结果**。2026-11 套件已显示：全局 centred-p 上 `fusion_uniform`(0.115)、`single_high`(0.124) 不劣于甚至优于 full(0.126)。门控机制的优越性主张由 `scripts/gate_superiority.py` 的**预注册判据**裁决（全局优越 / 仅近壁·高频局部收益 / 不支持），阴性结果如实保留。若判读为后两者，论文相应主张需收窄——这是审稿人要求的方向，不是复现失败。

**与论文现稿的文字差异（重训后需作者更新，非代码问题）**：现稿写 200 epoch / 14.4 h；统一 50 epoch 后训练成本约 3.5–3.6 h，摘要/§3.2/§4.6 的预算与摊销数字需同步改写；Table IV、Fig 4/13/14 需换为重训产物（见 §15 映射表）。

**磁盘预算**：数据 11 GB + SDF 缓存 3.4 GB + 主模型权重 1.8 GB + 套件 25 变体权重约 45 GB + 评估原始数组/图 ≈ **≥ 70 GB 空闲**。磁盘不足时：分批跑套件，每批下载回本地后再删该批权重（`--delete-ckpt`，自担风险），或只保留关键变体权重。

**谱截断实现口径（回复 R6-Q5 / R5-7 时直接引用）**：`models/spectral.py` 中权重形状为 `(width, width, modes1, modes2)` 复数张量；前向取 `m1=min(modes1, H)`、`m2=min(modes2, W//2+1)`，即 **H 方向只保留非负频率行、W 方向保留 rfft 非负频率列**。128 网格上 48 支合法（48<64）；64 网格上 m1=48 超过 Nyquist 32、m2=33，超出部分按索引切片自然截断（权重前 48 行中 >32 的行对应负频率 wrap-around，训练于 128 时这些行承载的是 128 网格的低频负频率分量）——跨分辨率评估是"重采样输入 + 权重切片"的零样本迁移，**不是**严格离散不变性证明，论文主张应限于已测的 128→64。参数量 74.8M 按复数元素=1 计（`numel`）；若按实数自由度计约 149.6M，回复审稿时两种口径都给。

---

## 1. 登录与目录准备

```bash
ssh ubuntu@<服务器IP>
```
[作用] 登录服务器。[前提] 已有 SSH 密钥/密码；下文以 `ubuntu` 为例。

```bash
sudo mkdir -p /data/FNO && sudo chown -R ubuntu:ubuntu /data/FNO
df -h /data
```
[作用] 建立项目/数据根目录并确认磁盘 ≥70 GB 空闲。[前提] sudo 权限。

```bash
nvidia-smi
```
[作用] 确认 GPU 型号与显存（RTX 5090 32G 用 `cloud_full.yaml`；40G 共享卡用 `cloud_p1medium.yaml`）。[前提] 已装 NVIDIA 驱动。

---

## 2. 环境准备（依赖安装）

```bash
sudo apt-get update -qq
sudo apt-get install -y python3.10-venv python3-pip rsync tmux
```
[作用] 安装 venv/pip/rsync/tmux 系统包。[前提] Ubuntu/Debian；其它发行版换等价包管理器。

```bash
python3 -m venv /home/ubuntu/geo
/home/ubuntu/geo/bin/pip install --upgrade pip
```
[作用] 创建独立虚拟环境，避免污染系统 Python。[前提] 上一条完成。

```bash
/home/ubuntu/geo/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
[作用] 安装 CUDA 12.8 版 PyTorch。**RTX 5090（Blackwell, sm_120）必须 cu128+**；cu121  wheel 不含 sm_120 内核会报 "no kernel image available"。旧卡（A100/3090 等）可换 cu121。[前提] 驱动支持 CUDA 12.8（`nvidia-smi` 右上角 CUDA Version ≥ 12.8）。

```bash
/home/ubuntu/geo/bin/pip install numpy scipy pandas PyYAML matplotlib tqdm
```
[作用] 安装项目其余依赖（与 `requirements.txt` 一致；torch 已单独装好，勿再 `pip install -r requirements.txt` 以免覆盖 torch）。[前提] 上一条完成。

```bash
/home/ubuntu/geo/bin/python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('dev', torch.cuda.get_device_name(0)); print('cap', torch.cuda.get_device_capability(0)); x=torch.randn(64,64,device='cuda',dtype=torch.bfloat16); y=(x@x).float().sum().item(); print('bf16_matmul_ok', y==y)"
```
[作用] 验证 CUDA 可见、GPU 型号、bf16 矩阵乘可用（2026-11 云端即用此命令验收环境）。[前提] 依赖装完；应打印 `cuda True` 与 `bf16_matmul_ok True`。

```bash
ulimit -n 1048576
```
[作用] 提高单进程文件描述符上限。**2026-11 套件中 4 个变体因 `OSError: [Errno 24] Too many open files` 失败**，根因即默认 1024 上限 + 12 workers。[前提] 每个将要跑训练/评估的 shell 会话都要执行（或写入 `~/.bashrc`）。

---

## 3. 上传代码与数据

在**本地** Windows 的 Git Bash 中执行（非服务器）：

```bash
rsync -avz --exclude outputs --exclude results --exclude __pycache__ --exclude .workbuddy --exclude "*.pth" \
  /d/PC/FNO_Airfoil/ ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/
```
[作用] 增量上传代码/配置/脚本/论文模板，排除历史产物与权重。[前提] 服务器已装 rsync；本地 Git Bash 自带 rsync（若无，用 `scp -r` 或先 tar 打包）。

```bash
rsync -avP /d/PC/FNO/dataset/ ubuntu@<服务器IP>:/data/FNO/dataset/
```
[作用] 上传完整数据集（reg 26,722 + shear 27,108 + test 90，约 11 GB）。[前提] 服务器尚无该数据集；若已有同源数据可跳过并用 §4 计数核对。断点续传由 `-P` 支持。

```bash
rsync -avP /d/PC/FNO_Airfoil/results/cloud_full/norm_stats.json ubuntu@<服务器IP>:/data/FNO/legacy_norm_stats.json
```
[作用] 上传 legacy 归一化统计，**可选**：仅当你想与 legacy 200-epoch 数字做逐位口径对照时在训练加 `--norm-stats`（见 §6）。默认重训会自算统计（更自洽）。[前提] 无。

服务器上核对：

```bash
cd /data/FNO/FNO_Airfoil
for d in train/reg train/shear test; do echo -n "$d: "; find /data/FNO/dataset/$d -name "*.npz" | wc -l; done
```
[作用] 确认样本数 = 26722 / 27108 / 90。[前提] 数据上传完成；数字不符则停止并检查上传完整性。

---

## 4. 数据与配置检查（只读，不需 GPU）

```bash
cd /data/FNO/FNO_Airfoil
export FNO_DATA_ROOT=/data/FNO/dataset
export FNO_CACHE_DIR=/data/FNO/dataset_cache
export PY=/home/ubuntu/geo/bin/python
```
[作用] 注入数据/缓存/解释器路径；后续所有命令依赖这三个变量。[前提] 每个新 shell 会话重新执行（或写入 `~/.bashrc`）。

```bash
$PY scripts/inspect_data.py --data-root $FNO_DATA_ROOT --tag inspect
```
[作用] 抽样检查 npz 键/形状/六通道统计，确认数据格式与代码约定一致。[前提] §3 计数核对通过。

```bash
$PY scripts/verify_data.py
```
[作用] 全量文件名统计 + 抽样存储通道核对（Ux/Uy 与文件名差 ≤0.01）、Γ/Re 范围、shear∩test=0 的划分独立性；产出 `results/data_inspection/verification_report.json`。**直接回应审稿 R2-2/R2-8、R6-Q6/Q7**（Table I 的 Uy=99.1 系旧解析把 hybrid 四段名误读所致，现已修复）。[前提] 数据齐全；约 1–2 分钟。

```bash
$PY scripts/forces_fix.py
```
[作用] 仅用参考场验证力积分：闭合残差 |Σn·ds|≈0、压力加常数 1000 后 ΔCL/ΔCD≈1e-14（规范不变）、新旧 CL/CD 量级对比、文件名 vs 存储通道交叉核对；产出 `forces_validation.csv`。**回应 R2-3/R5-5/R6-Q9**。[前提] 同上。

```bash
$PY scripts/cp_fix.py
```
[作用] 仅用参考场验证 Cp 提取：marching-squares 闭合轮廓 + LE/TE 分上下翼面 + x/c∈[0,1] + α=atan2(Uy,Ux)，并与旧版锯齿图并排对比；产出 `cp_extraction_fixed.png`。**回应 R2-4/R6-Q13**。[前提] 同上。

```bash
grep -E "epochs|continuity_physical|batch_size|val_by_airfoil" configs/cloud_full.yaml configs/cloud_ablation.yaml
```
[作用] 目视确认统一协议：两配置均 `epochs: 50`、`continuity_physical: false`、`val_by_airfoil: true`。[前提] 代码上传完成。

---

## 5. 冒烟测试（必跑，几分钟）

```bash
$PY train.py --config configs/debug.yaml --set train.epochs=1 --tag smoke
```
[作用] 64 样本、1 epoch 端到端跑通训练管道（数据装配/SDF/损失/检查点/日志/划分清单）。[前提] §4 全部通过。Windows 本地运行时 `num_workers` 会被自动置 0（spawn 限制），无需手动覆盖。
[已验证] 2026-11-18 本地 Windows 全链路冒烟通过：train → evaluate → verify_data → forces_fix → cp_fix → make_fig4 → ranking_eval → run_ablation（含 full_physcont/fusion_uniform，权重保留、逐样本 CSV 落盘）→ gate_superiority（缺对照时正确记 N/A）。

```bash
$PY evaluate.py --config configs/debug.yaml --ckpt auto --tag smoke_eval
```
[作用] 用冒烟权重跑通评估管道（指标/图/原始数组/64×64 迁移）。`--ckpt auto` 自动找最近一次 `best.pth`。[前提] 上一条成功。冒烟误差接近 1.0 属正常，只看管道是否完整出产物。

```bash
ls outputs/output_*_smoke/ outputs/output_*_smoke_eval/metrics/
```
[作用] 确认产物齐全：`history.json`、`split_manifest.json`、`norm_stats.json`、`checkpoints/best.pth`、`metrics_summary.json`、`paper_metrics.json`、`pressure_gauge.json`、`raw/test_arrays.npz`。[前提] 上两条成功；缺任何一项先排错再继续。

---

## 6. 主模型训练（50 epoch，约 3.5 h）

```bash
tmux new -s fno
```
[作用] 建立可脱离会话，SSH 断开不杀训练。[前提] 已装 tmux。

在 tmux 内：

```bash
cd /data/FNO/FNO_Airfoil && ulimit -n 1048576
export FNO_DATA_ROOT=/data/FNO/dataset FNO_CACHE_DIR=/data/FNO/dataset_cache PY=/home/ubuntu/geo/bin/python
$PY train.py --config configs/cloud_full.yaml --tag main
```
[作用] 全量 53,830 样本、50 epoch、batch 64、bf16、cosine 1e-3→1e-6 训练主模型；每 epoch 落盘 history/status/曲线，val 刷新最优即写 `best.pth`。[前提] §5 冒烟通过；SDF 缓存首建约几分钟（3.4 GB）。
[可选] 逐位对照 legacy 口径时追加：`--norm-stats /data/FNO/legacy_norm_stats.json --set data.norm_recompute=false`。默认（自算统计）更自洽，推荐默认。

脱离会话：`Ctrl+B` 然后 `D`。重连：`tmux attach -t fno`。

**不用 tmux 的替代**（二选一）：

```bash
nohup $PY train.py --config configs/cloud_full.yaml --tag main > main_train.log 2>&1 &
```
[作用] 后台训练并重定向日志。[前提] 同一 shell 已 export 三变量与 ulimit。

**中断续跑**（被 kill/断电后）：

```bash
$PY train.py --config configs/cloud_full.yaml --tag main_resume \
  --resume outputs/output_<时间戳>_main/checkpoints/emergency.pth \
  --norm-stats outputs/output_<时间戳>_main/norm_stats.json \
  --set data.norm_recompute=false
```
[作用] 从应急检查点恢复权重/优化器/调度器/历史继续训练。[前提] 存在 emergency.pth；**必须**复用原 norm_stats 且关重算，否则归一化漂移。

---

## 7. 训练监控

```bash
cat outputs/output_*_main/status.txt
```
[作用] 单行看最新 epoch、train/val 损失、val relL2、**best 值与 best epoch**、当前 lr。[前提] 训练已启动。

```bash
tail -f outputs/output_*_main/logs/run.log
```
[作用] 实时完整日志（含每 epoch 耗时、OOM/NaN 跳步警告、损失协议行）。[前提] 同上；`Ctrl+C` 只退出 tail 不影响训练。

```bash
ls outputs/output_*_main/figures/train_progress/
nvidia-smi
```
[作用] 查看每 5 epoch 的预测快照图；确认 GPU 利用率/显存/温度。[前提] 同上。

**预期**：约 240–260 s/epoch；val relL2 在 epoch 4–6 触底（legacy 为 0.19937 @ epoch 5，0-based），随后平台/缓升——即论文"早饱和"结论的训练证据。

---

## 8. 权重与结果即时保全（2026-11 事故教训，必做）

在**本地**执行（训练期间即可开始，best.pth 每次刷新都同步）：

```bash
rsync -avP ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/outputs/output_*_main/checkpoints/ ./cloud_backup/main_checkpoints/
rsync -avP ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/outputs/output_*_main/{history.json,norm_stats.json,split_manifest.json,config_resolved.yaml} ./cloud_backup/main_record/
```
[作用] 把权重与训练记录拉回本地，服务器停机/清空不再致命。[前提] 训练已产出 best.pth。

训练期间自动周期同步（本地后台，可选）：

```bash
while true; do rsync -aP ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/outputs/output_*_main/checkpoints/ ./cloud_backup/main_checkpoints/; sleep 600; done
```
[作用] 每 10 分钟增量同步一次权重。[前提] 本地保持开机联网；`Ctrl+C` 停止。

---

## 9. 统一评估（论文全部数字与图，一条命令）

```bash
$PY evaluate.py --config configs/eval_cloud.yaml \
  --ckpt outputs/output_<时间戳>_main/checkpoints/best.pth --tag eval
```
[作用] 90 样本 OOD 测试集推理 + 反归一化 + 全部论文指标与图：
`metrics/metrics_summary.json`（逐场 raw/centred rel L2 mean/median、overall、CL/CD R²/Pearson/MAE、**batch 摊销与 batch=1 延迟**、pattern 相关、幅值比、prms/q、64×64 迁移）；
`metrics/paper_metrics.json`（headline 补充指标单独副本）；`metrics/pressure_gauge.json`（datum 分解与相关性）；
`metrics/metrics.csv`（逐样本含 speed/alpha_deg/centred-p）、`metrics/forces.csv`（含 α/U∞/弦长像素/**闭合残差**）；
`raw/test_arrays.npz` + `raw/test_meta.csv`（离线重画全部场图所需）；
`figures/`（parity、centred parity、空间误差含 gauge-centred 版、直方图/CDF、U_x/U_y/speed/α 工况图、翼型箱线、forces、12 例场对比/Cp/速度型/散度）。
[前提] 主训练完成；`eval_cloud.yaml` 架构与主配置同源（默认一致）。约几分钟（CPU 亦可，加 `--device cpu`）。
[省时间] 加 `--skip-resolution-transfer` 跳过 64×64（**论文 Table 3 需要它，正式跑不要加**）。

```bash
$PY scripts/make_fig4.py --history outputs/output_<时间戳>_main/history.json \
  --run-name main --fig-dir outputs/output_<时间戳>_main/figures
```
[作用] 从**真实** history.json 重生成 Fig 4 左右面板（左 log 轴、右线性轴 + best epoch 标注）与组合图，并写 `fig4_provenance.json`（源文件/best epoch/md5）。**回应 R2-M1/R5-M1/R6-Q8**：投稿版 Fig 4 误用 1000-epoch pilot 旧图，此命令保证图-文-检查点可追溯一致。[前提] 主训练 history.json 存在。

```bash
$PY scripts/ranking_eval.py --ckpt outputs/output_<时间戳>_main/checkpoints/best.pth
```
[作用] 修正力积分下的排序能力：pooled Spearman(CL/CD)、成对误排率、近匹配分箱（speed±5、α±3）内跨翼型 Spearman；产出 `<运行目录>/metrics/ranking_eval.csv`。**回应 R2-4/R6-Q12**（pooled R² 不等于定工况排序）。[前提] 评估已跑或至少权重+norm 存在；CPU 约 1–2 分钟。

**数字核对**（服务器或本地均可）：

```bash
$PY - <<'EOF'
import json, glob
p = sorted(glob.glob('outputs/output_*_eval/metrics/metrics_summary.json'))[-1]
s = json.load(open(p))
for k in ["rel_l2_u_median","rel_l2_v_median","rel_l2_p_median","rel_l2_p_centered_median",
          "rel_l2_mean_mean","CL_R2","CD_R2","pressure_pattern_corr_median",
          "rel_l2_u_64_median","rel_l2_v_64_median","latency_per_sample_sec","latency_batch1_sec"]:
    print(f"{k:32s} {s.get(k)}")
h = json.load(open(sorted(glob.glob('outputs/output_*_main/history.json'))[-1]))
print("best_epoch(0-based) =", h["best_epoch"], " best_val =", h["best_val_rel_l2"])
EOF
```
[作用] 一眼核对 headline 数字与 best epoch。[前提] 评估完成。
**legacy 参考值**（旧 200-epoch 跑、旧力积分口径）：u/v/p raw 中位 0.0211/0.0555/0.3711，centred-p 中位 0.099，overall mean 0.1941，best 0.19937@epoch5，64×64 u/v 中位 0.0356/0.0791，batch16 延迟 0.12 s。重训（50 epoch、新力积分）后速度/压力/早饱和应接近；**CL/CD R² 会因力积分修正而不同于旧 0.91/0.99，排序结论以 Spearman/误排率为准**。

---

## 10. 基线 / 消融 / 容量匹配 / 融合对照 / 多种子套件（统一 50 epoch）

```bash
export NORM=$(cat outputs/paper_suite/main_run.txt)/norm_stats.json
```
[作用] 让套件复用主实验的归一化统计（省每变体一次统计，且口径与主模型一致）。[前提] 主训练完成；若主训练不在 `outputs/paper_suite/` 下，改为指向其实际 `norm_stats.json`。

```bash
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch1
```
[作用] 主模型同预算重训 + pure FNO / U-Net / MLP 基线（batch1）。`--resume-dir` 固定结果目录，中断重跑自动跳过已完成变体。[前提] §9 完成且已 export NORM；磁盘见 §0。

```bash
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch2   # 架构×损失开关
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch3   # 压力重参数化 p_center / p_over_q / p_center_over_q
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch4   # full 的 seed 1/2（与 seed0 合成均值±std）
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch5   # 容量匹配 fno_capmatch/single_high + 融合 uniform/global/coord + 分支 no12/no24/no48 + wo_sdf
EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh batch6   # full_physcont（物理尺度连续性对照）
```
[作用] 逐批补齐论文 Table IV 的全部受控对照（**回应 R2-6/R5-2/R6-Q3/Q4/Q8**）。每变体训练完立即写 `ablation_results.json` 与逐样本 `per_sample_metrics.csv`，**权重默认保留**。[前提] 上一批完成或独立并行（单卡建议顺序）；每批约 4–14 GPU·h。
[一键] `EXTRA_ARGS="--resume-dir outputs/paper_suite/suite" bash scripts/cloud_rerun.sh all`。

**与 2026-11 套件键的映射**（写回复信时用）：套件 `GeoMSFNO_full`（物理连续性）== 现 `full_physcont`；套件 `full_stdcont` == 现默认 `GeoMSFNO_full`（论文口径）。

**磁盘紧张时**：每批下载回本地（§12）后，对该批显式加 `--delete-ckpt` 重跑评估不可行（权重已删）——正确做法是跑该批时就加 `--delete-ckpt` 并接受"只留指标不留权重"，或扩磁盘。**推荐扩磁盘/分批下载，不要删未下载的权重。**

---

## 11. 门控优越性预注册判读

```bash
$PY scripts/gate_superiority.py --ablation-dir outputs/paper_suite/suite/ablation \
  --seeds 0 1 2 --out outputs/paper_suite/gate_superiority_checklist.md \
  --json-out outputs/paper_suite/gate_superiority_checklist.json
```
[作用] 对 full vs 各对照做**按样本配对**检验（bootstrap 95% CI + Wilcoxon + Holm 校正 + 实用界值 0.01），按预注册判据自动判读：全局优越 / 仅近壁·高频局部收益 / 不支持；全部行如实输出，禁止事后挑指标/种子/epoch。[前提] batch1–5 完成且逐样本 CSV 存在（默认开启）。
[注意] 判据常量在脚本头部预注册；修改需重新预注册。若需固定划分跨种子，重跑 batch4 前设 `data.split_seed: 0`（会改变 s1/s2 数值，与旧套件不可比，需在回复信说明）。

---

## 12. 结果下载回本地

在**本地**执行：

```bash
rsync -avP ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/outputs/ ./cloud_results/outputs/
rsync -avP ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/results/data_inspection/ ./cloud_results/data_inspection/
```
[作用] 拉回全部运行产物（权重/指标/图/原始数组/划分清单/核查报告）。`outputs/` 含套件权重时体积大（~50 GB），可先只拉记录与图、权重分批：
`rsync -avP --include="*/" --include="*.json" --include="*.csv" --include="*.png" --include="*.yaml" --include="*.txt" --exclude="*" ubuntu@<服务器IP>:/data/FNO/FNO_Airfoil/outputs/ ./cloud_results/outputs_light/`
[前提] 服务器产物已生成；本地磁盘足够。

**论文图更新**（本地）：把 `cloud_results/outputs/output_*_main/figures/figure4-1.png / figure4-2.png`、`forces.png`、`cp_profile/ag09_2028_-174.png` 等复制到 `paper/Template_for_Submission_to_the_Journal_of_Mathematical_Physics/figure/` 覆盖旧图（旧 Fig 4/13/14 即审稿人批评的版本）。

---

## 13. 常用验证命令速查

| 命令 | 作用 | 预期 |
|---|---|---|
| `find /data/FNO/dataset/train/reg -name "*.npz" \| wc -l` | 样本计数 | 26722（shear 27108、test 90） |
| `$PY scripts/verify_data.py` | 文件名 vs 存储通道、Γ/Re、划分独立性 | max\|dUx\|,\|dUy\|≤0.01；shear∩test=0；Γ(shear)≈8.5–11.49；Re(c=0.5)≈[0.5,5]e6 |
| `$PY scripts/forces_fix.py` | 力积分闭合性/规范不变性 | closure≈0；gauge Δ≈1e-14 |
| `$PY -c "import json;m=json.load(open('outputs/output_<ts>_main/split_manifest.json'));print(len(m['train']),len(m['val']),len(m['test']));print(set(m['val_airfoils'])&set(m['test_airfoils']))"` | 划分清单可验证 | 51133/2697/90（seed0）；交集为空 |
| `$PY -c "import torch;from models import build_model;from utils import load_config;print(sum(p.numel() for p in build_model(load_config('configs/cloud_full.yaml')).parameters()))"` | 参数量口径 | 74,801,685（复数按 1 计；实数口径×2≈149.6M，回复 R6-Q5 时说明） |
| `cat outputs/output_*_main/status.txt` | 训练进度/best epoch | best 约 epoch 5 |
| `$PY scripts/make_fig4.py --history ... --fig-dir ...` | Fig4 溯源重生成 | fig4_provenance.json 的 md5 与面板一致 |
| `$PY evaluate.py --config configs/eval_cloud.yaml --ckpt <best.pth> --device cpu` | CPU 延迟复测 | summary 含 latency_batch1_sec |

---

## 14. 故障排查

| 症状 | 原因与处置 |
|---|---|
| `no kernel image available for execution on the device` | torch wheel 不含 sm_120；重装 cu128（§2） |
| `Failed to initialize NumPy: _ARRAY_API not found` | torch<2.2 与 numpy≥2 ABI 冲突；`pip install "numpy<2"` 或升级 torch |
| `OSError: [Errno 24] Too many open files` | fd 上限；`ulimit -n 1048576` 后重跑该变体（resume-dir 自动续） |
| `DataLoader worker ... killed by signal: Terminated` | 内存/fd 压力；降 `--set train.num_workers=6` 并重跑 |
| 日志出现"显存不足，已跳过" | 单 batch OOM 自动跳过继续；频繁出现则 `--set train.batch_size=32 train.lr=0.0005` |
| 日志出现"损失为 nan/inf，已跳过" | bf16 偶发自动跳步；连续出现则降 lr 或关 compile |
| 训练被 kill / SSH 断开 | tmux 内不受影响；nohup 用 emergency.pth 续跑（§6），**务必复用原 norm_stats** |
| `No space left on device` | 缓存/权重占满；`cache_mode: sdf`（3.4 GB）而非 full（34 GB）；分批下载后清理 |
| 切换 sdf/coord 开关或改归一化后误差异常 | 缓存桶未重建；`--set data.norm_recompute=true`（会重建缓存桶） |
| Windows 本地冒烟报 collate pickling 错 | 已内置保护：Windows 下 num_workers 自动置 0；若仍报错检查是否旧版代码 |
| 复用 2026-11 旧 full 缓存后误差异常 | 旧缓存烘焙了旧解析/旧归一化；删除对应缓存桶或 `--set data.norm_recompute=true` 重建 |
| 评估报权重 shape mismatch | `--config` 架构与权重不一致；用该运行目录的 `config_resolved.yaml` 作为 `--config` |

---

## 15. 论文图表 → 产物映射与待更新文字

| 论文项 | 重训产物（相对运行目录） |
|---|---|
| Table 1 | `scripts/verify_data.py` 报告 + `split_manifest.json` |
| Table 2 | `metrics/metrics_summary.json` + `pressure_gauge.json` |
| Table 3 | `metrics_summary.json` 的 `rel_l2_*_64_*` |
| Table 4 | `outputs/paper_suite/suite/ablation/ablation_results.json`（+ 三种子行） |
| Fig 4 | `scripts/make_fig4.py` 面板 + `fig4_provenance.json` |
| Fig 5/6/9/14/15 | `figures/field_compare|parity*.png|spatial_error*.png|cp_profile|divergence` |
| Fig 7/8/10/11/12 | `figures/error_hist|error_cdf|error_vs_*|box_by_airfoil.png`（或由 metrics.csv 离线重画） |
| Fig 13 | `figures/forces.png` + `forces.csv` + `ranking_eval.csv` |
| 效率段 | `metrics_summary.json` 的 latency 两口径 + 50 epoch 实际耗时（train.log） |

**待作者更新的文字**：200 epoch→50 epoch、14.4 h→实测约 3.5 h、摊销查询数重算、Table IV 全表换重训数字、摘要 headline 以重训为准、Fig 4/13/14 换图、门控主张按 §11 判读收窄或保留、`empty rows` 措辞删除（表已填满）。

---

## 16. 一键编排（可选，等价于 §4–§11 顺序执行）

```bash
cd /data/FNO/FNO_Airfoil && ulimit -n 1048576
export FNO_DATA_ROOT=/data/FNO/dataset FNO_CACHE_DIR=/data/FNO/dataset_cache PY=/home/ubuntu/geo/bin/python
nohup bash scripts/run_all_paper.sh all > paper_suite.log 2>&1 &
```
[作用] 顺序执行 核查→主训练→评估→Fig4→排序→套件→预注册判读；主训练以 `outputs/paper_suite/main_run.txt` 记录、套件固定 resume-dir，中断后重跑同命令自动续。[前提] §2–§3 完成；单卡约 2–3 天总机时。单阶段执行：`bash scripts/run_all_paper.sh <0..6>`。