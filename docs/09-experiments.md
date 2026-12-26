# 09 实验脚本

`scripts/` 下的脚本分三类：**实验编排**、**核查/诊断**、**一次性分析**。

## 9.1 脚本索引

| 脚本 | 类别 | 是否需要 GPU/权重 | 用途 |
|---|---|---|---|
| `run_ablation.py` | 编排 | 需要 | 多变体训练 + 统一物理口径评估 |
| `run_all_paper.sh` | 编排 | 需要 | 论文复现全流程 7 阶段 |
| `cloud_rerun.sh` | 编排 | 需要 | 补实验分批（batch1..6） |
| `gate_superiority.py` | 统计 | 否（只读 CSV） | 预注册配对判读 |
| `gate_diagnostics.py` | 诊断 | 需要权重 | 门控权重 vs 近壁距离 + FLOPs |
| `ranking_eval.py` | 诊断 | 需要权重 | 定工况/排序评估（Spearman、误排率） |
| `verify_data.py` | 核查 | 否 | 文件名 vs 存储通道、划分独立性 |
| `forces_fix.py` | 核查 | 否 | 力积分修正与规范不变性验证 |
| `cp_fix.py` | 核查 | 否 | Cp 提取修正（新旧对比图） |
| `inspect_data.py` | 核查 | 否 | 抽样通道统计 |
| `parse_filenames.py` | 核查 | 否 | 数据集统计（论文 Table 1） |
| `visualize_samples.py` | 核查 | 否 | 六通道可视化 |
| `supplementary_analysis.py` | 分析 | 需要权重 | 补充定量分析（薄封装） |
| `make_fig4.py` | 分析 | 否（只读 JSON） | Fig 4 重画 + 溯源 |
| `_centered_parity.py` / `_dc_decomp.py` | 一次性 | 需要权重 | 规范固定 parity / DC 分解 |
| `_smoke_variants.py` | 预检 | CPU | 全部变体可实例化 + 参数量 |

> `_legacy/` 下有 `_centered_parity.py`、`_dc_decomp.py` 的旧副本，`_` 前缀表示内部脚本。

## 9.2 `run_ablation.py` —— 实验编排核心

[scripts/run_ablation.py](file:///d:/FNO_Airfoil/scripts/run_ablation.py)（472 行）

### 变体定义 `VARIANTS`

键为变体名，值为分段覆盖字典（`model` / `loss` / `data` / `train`）：

```python
VARIANTS = {
    # 主模型与架构消融
    "GeoMSFNO_full":   {},
    "wo_multiscale":   {"model": {"use_multiscale": False}},
    "wo_local_bypass": {"model": {"use_local_bypass": False}},
    "wo_film":         {"model": {"use_film": False}},
    # 基线
    "pure_FNO":        {"model": {"use_multiscale": False, "use_local_bypass": False,
                                  "use_film": False}},
    "UNet":            {"model": {"arch": "unet"}},
    "MLP":             {"model": {"arch": "mlp"}},
    # 损失消融
    "wo_grad_loss":    {"loss": {"lambda_gradient": 0.0}},
    "wo_cont_loss":    {"loss": {"lambda_continuity": 0.0}},
    "wo_nearwall":     {"loss": {"near_wall_weight": 0.0}},
    # 压力重参数化
    "p_center":        {"data": {"p_transform": "center"}},
    "p_center_over_q": {"data": {"p_transform": "center_over_q"}},
    "p_over_q":        {"data": {"p_transform": "over_q"}},
    # 容量匹配
    "fno_capmatch":    {"model": {..., "width": 73, "modes1": 48, "modes2": 48}},
    "single_high":     {"model": {"use_multiscale": False, "width": 73,
                                  "modes1": 48, "modes2": 48}},
    # 融合机制
    "fusion_uniform":  {"model": {"fusion_mode": "uniform"}},
    "fusion_global":   {"model": {"fusion_mode": "global"}},
    "fusion_coord":    {"model": {"fusion_mode": "coord"}},
    # 分支互补
    "branch_no12":     {"model": {"modes_list": [[24,24],[48,48]]}},
    "branch_no24":     {"model": {"modes_list": [[12,12],[48,48]]}},
    "branch_no48":     {"model": {"modes_list": [[12,12],[24,24]]}},
    # 几何编码
    "wo_sdf":          {"model": {"use_sdf": False}},
    # 连续性物理尺度修正
    "full_physcont":   {"loss": {"continuity_physical": True}},
    # 基线延长预算
    "pure_FNO_long":   {..., "train": {"epochs": 150}},
    "UNet_long":       {"model": {"arch": "unet"}, "train": {"epochs": 150}},
    "MLP_long":        {"model": {"arch": "mlp"}, "train": {"epochs": 150}},
    # 解析修正敏感性重训
    "full_correctparse": {},
}
```

共 27 个变体定义（`results/` 中归档了 25 个，`*_long` 与 `full_correctparse` 未在其中）。

### 主流程

```python
for name in names:
    for sd in (args.seeds or [None]):
        tag = f"{name}_s{sd}" if sd else name
        if tag in results: 跳过（断点续跑）
        cfg = deepcopy(base); 应用 VARIANTS[name]; [seed / epochs / max_samples]
        run_dir = out_root / tag
        cfg["paths"]["run_root"] = run_dir
        prepare_config(...)                    # 复用主实验 norm_stats（条件见下）
        build_dataloaders(cfg)
        Trainer(cfg, loaders, device, run_dir).fit()
        model = build_model(cfg); load best.pth
        res = eval_physical(model, loaders.test, norm_stats, device,
                            p_transform=ptf, records_path=run_dir/"per_sample_metrics.csv")
        results[tag] = res
        finally: results_file.write_text(...)   # 每变体即时落盘
```

### 三个关键策略

1. **`best.pth` 而非 `final.pth` 评估**：验证误差在 ~epoch 5 即饱和，用 final 不公平。
2. **权重默认保留**：2026-11 云端事故（评估后删权重）导致全部 `best.pth` 永久丢失，
   场图/力/Cp/跨分辨率都无法重生成。仅 `--delete-ckpt` 或
   `checkpoint.delete_after_eval=true` 才删除。
3. **单变体失败不中断整批**：失败原因写入 `results["<tag>__error"]`，后续可单独重跑。

### `norm_stats` 复用条件

```python
reuse = (args.norm_stats and sd is None
         and "data" not in VARIANTS[name]
         and Path(args.norm_stats).exists())
```

即：**仅当变体不改动数据变换、且非多种子**时才复用主实验的统计量
（`p_transform` 变体必须自己重算，因为统计目标变了；多种子需要各自的随机划分）。

### `eval_physical` —— 变体统一评估协议

```python
@torch.no_grad()
def eval_physical(model, loader, norm, device, p_transform="none",
                  records_path=None, d_near=5.0, hf_cutoff=12) -> dict
```

对每个样本计算（**对所有变体对称**）：

| 指标族 | 字段 |
|---|---|
| 原始相对 L2 | `rel_l2_{p,u,v}_mean/median`、`rel_l2_overall_mean` |
| 规范不变压力 | `rel_l2_p_centered_mean/median` |
| 物理散度 | `div_abs_mean_pred/ref`、`div_nearwall_pred/ref`、`div_bulk_pred/ref` |
| 机制敏感 | `rel_l2_{f}_near/bulk/hf`、`rel_grad_{f}`、`rel_l2_p_centered_near/bulk` |
| 元信息 | `n_params`、`best_val_rel_l2`、`hf_cutoff`、`div_near_band_px` |

`p_transform` 口径处理：

| 值 | 处理 |
|---|---|
| `"over_q"` | 预测/真值都乘回 `q` 恢复物理压力再比较 |
| `"center"` / `"center_over_q"` | 目标已是规范固定压力，**直接在变换空间评估**（不与主模型直接比较） |

`_div_stats(u, v, mask, d_near)` 返回 `(全域, 近壁, 远场)` 的平均绝对物理散度，
用**同一离散算子**分别统计预测与参考场，以分离重采样误差与模型误差：

```python
dx = 2.0/(W-1); dy = 2.0/(H-1)          # 坐标域 [-1,1]
div = (u[:,1:]-u[:,:-1])/dx + (v[1:,:]-v[:-1,:])/dy
```

### 命令行

```bash
python scripts/run_ablation.py --base configs/cloud_ablation.yaml \
    [--variants UNet MLP] [--seeds 1 2] [--epochs N] [--max-samples N] \
    [--norm-stats <path>] [--resume-dir <dir>] [--delete-ckpt] \
    [--hf-cutoff 12] [--d-near 5] [--set train.batch_size=32]
```

`--resume-dir` 把结果累积到固定目录，已完成变体自动跳过——跨机器重启续跑的关键。

## 9.3 `gate_superiority.py` —— 预注册配对判读

[scripts/gate_superiority.py](file:///d:/FNO_Airfoil/scripts/gate_superiority.py)

### 预注册常量（修改需重新预注册）

```python
PRIMARY_METRICS   = ["rel_l2_p_centered", "overall"]
SECONDARY_METRICS = ["rel_l2_p_centered_near", "rel_l2_p_hf", "rel_grad_p",
                     "rel_l2_u_near", "rel_l2_u_hf", "rel_l2_v_near", "rel_l2_v_hf"]
KEY_CONTROLS      = ["fusion_uniform", "single_high", "fno_capmatch", "branch_no24"]
OTHER_CONTROLS    = ["fusion_global", "fusion_coord", "branch_no48", "branch_no12",
                     "pure_FNO", "wo_multiscale"]
FULL = "GeoMSFNO_full"
```

### 统计方法

```python
paired_test(full, ctrl, metric, n_boot=10000, seed=0):
    Δ = full - ctrl                      # 负值表示 full 更优
    bootstrap 95% CI（10000 次重采样）
    Wilcoxon signed-rank 双侧 p
    Cohen's dz
```

判据（三条同时满足才算达标）：

```python
criterion_met = (ci95_hi < 0) and (abs(delta_mean) > margin)   # margin 默认 0.01
达标 = criterion_met and (holm 校正后 p < 0.05)
```

`holm(pvals)` 是 Holm-Bonferroni 校正，**族内校正**（主指标族 2 个、次指标族 7 个分别校正）。

### 判读规则

```python
if 所有 KEY_CONTROLS 的主指标全达标:  "GLOBAL_SUPERIORITY_SUPPORTED"
elif 任一 KEY_CONTROLS 的次指标达标:  "LOCALIZED_BENEFIT_ONLY (...)"
else:                                "NOT_SUPPORTED (honest negative result stands)"
```

**实际判读结果**（[paper/gate_superiority_checklist.md](file:///d:/FNO_Airfoil/paper/gate_superiority_checklist.md#L4)）：

```
LOCALIZED_BENEFIT_ONLY (scope claim to near-wall/high-frequency)
```

即：门控多尺度的收益是**局部的**（近壁/高频），不能宣称全局优越。
脚本无论结果如何都**如实输出全部行**，防止事后挑选指标/种子/epoch。

## 9.4 `gate_diagnostics.py` —— 门控机制诊断

```bash
python scripts/gate_diagnostics.py --run-dir outputs/.../ablation/GeoMSFNO_full \
    --data-root /data/FNO/dataset --tag full
```

两部分输出：

1. **FLOPs 核算**：`torch.utils.flop_counter.FlopCounterMode` 统计单样本前向的
   counted conv/matmul FLOPs；FFT 项另给解析估计
   `T·K·5·C·H·W·log2(H·W)`。用于在「参数量匹配」之外提供**计算量匹配**的透明比较。
2. **门控权重 vs 近壁距离**：用 forward hook 捕获每个多尺度块的 `gate` 输出，
   按到固体距离分箱（0–40 px，5 箱），统计每支平均权重。

设计假设检验：

```python
out["mechanism_hypothesis_supported"] = (
    highfreq_branch_weight_nearwall > highfreq_branch_weight_farfield)
```

即「高频支在近壁被强调」是否成立。这是**解释性证据**，从属于受控对照
（`fusion_uniform`/`global`/`coord` 的配对统计才是主证据）。

> 脚本对 `uniform` / `global` 融合直接计算权重，对 `feature` / `coord` 用 hook。
> 单尺度变体记 `"N/A (single-scale)"`。

## 9.5 `ranking_eval.py` —— 定工况/排序评估

```bash
python scripts/ranking_eval.py --ckpt <run>/checkpoints/best.pth
```

测试集 90 样本 = 30 翼型 × 3 工况，**90 个工况互不相同**（无精确匹配工况）。因此：

- `pooled Spearman(CL/CD)` 与 `misrank()`（成对误排率）可直接算；
- 「定工况跨翼型排序」只能做**近匹配分箱近似**（`speed//10`、`alpha//6`，
  要求组内 ≥3 个翼型）。

脚本结尾明确声明：

```
NOTE: 90 distinct conditions; exact fixed-condition ranking needs new reference solutions.
```

即精确的固定工况排序需要新的参考解，现有测试集只能近似或限制主张。
该脚本用 `forces_fix.forces_new`（修正版力积分），不是 `evaluate.compute_forces`。

## 9.6 核查类脚本（无需权重/GPU）

| 脚本 | 核心检查 |
|---|---|
| `verify_data.py` | 全量文件名统计 + 分层抽样核对「文件名 vs 存储通道」（含 `|Uy|` 最大的 30 个）+ 划分独立性（`shear∩reg`、`shear∩test`、`reg∩test`）+ Re 数范围 |
| `forces_fix.py` | `forces_old` vs `forces_new` 对比；闭合残差 `\|Σn·ds\|`；规范不变性（加 C=1000 后 CL/CD 差应 ≈0）；`alpha`/`Uinf` 范围 |
| `cp_fix.py` | marching-squares 有序轮廓 vs 旧边界像素带（锯齿）的 Cp 对比图 |
| `inspect_data.py` | 抽样文件键/形状/dtype/各通道 min/max/mean/std/nan；六通道分布图 |
| `parse_filenames.py` | 各子集样本数/翼型数/工况范围 → `dataset_summary.csv`（论文 Table 1） |
| `visualize_samples.py` | 六通道图 + 流体域内 `ch0`/`ch1` 是否为常数场 |

## 9.7 编排脚本

### `run_all_paper.sh`（7 阶段）

| 阶段 | 内容 | 命令 |
|---|---|---|
| 0 | 数据/力积分/Cp 核查 | `verify_data.py` + `forces_fix.py` + `cp_fix.py` |
| 1 | 主模型训练（50 epoch） | `train.py --config cloud_full.yaml --tag main` |
| 2 | 统一评估 | `evaluate.py --config eval_cloud.yaml --ckpt <main>/best.pth` |
| 3 | Fig 4 重生成 | `make_fig4.py --history <main>/history.json` |
| 4 | 排序评估 | `ranking_eval.py` |
| 5 | 消融套件 | `cloud_rerun.sh all` |
| 6 | 预注册判读 | `gate_superiority.py` |

续跑机制：阶段 1 完成后写 `$PAPER_OUT/main_run.txt`，重跑时自动跳过。

```bash
export FNO_DATA_ROOT=/data/FNO/dataset
export FNO_CACHE_DIR=/data/FNO/dataset_cache
ulimit -n 1048576                    # 防 DataLoader "Too many open files"
nohup bash scripts/run_all_paper.sh all > paper_suite.log 2>&1 &
```

### `cloud_rerun.sh`（6 批次）

| 批次 | 变体 |
|---|---|
| batch1 | `GeoMSFNO_full pure_FNO UNet MLP` |
| batch2 | 架构开关 × 损失开关（6 个） |
| batch3 | 压力重参数化（`p_center` 为关键） |
| batch4 | `GeoMSFNO_full --seeds 1 2` |
| batch5 | 容量匹配 + 融合机制 + 分支互补 + SDF 消融（8 个） |
| batch6 | `full_physcont` |

`NORM` 未设置时自动找最近一次运行的 `norm_stats.json`。

## 9.8 实验结果速览

权威数据：[results/variant/variant_summary.csv](file:///d:/FNO_Airfoil/results/variant/variant_summary.csv)

| 变体 | 参数(M) | p_raw | **p_centered** | u | v | **overall** |
|---|---|---|---|---|---|---|
| `seed0_full` | 74.80 | 0.477 | **0.140** | 0.032 | 0.074 | **0.194** |
| `seed1_full` | 74.80 | 0.491 | 0.125 | 0.030 | 0.067 | 0.196 |
| `seed2_full` | 74.80 | 0.483 | 0.135 | 0.030 | 0.066 | 0.193 |
| `pure_fno` | 25.20 | 0.536 | 0.149 | 0.036 | 0.082 | 0.218 |
| `fno_capmatch` | 73.71 | 0.530 | 0.156 | 0.036 | 0.073 | 0.213 |
| `single_high` | 74.29 | 0.520 | 0.133 | 0.035 | 0.072 | 0.209 |
| `unet` | 7.70 | 0.584 | 0.207 | 0.044 | 0.128 | 0.252 |
| `mlp` | 0.20 | 0.899 | 0.413 | 0.092 | 0.269 | 0.420 |
| `wo_multiscale` | 25.65 | 0.530 | 0.131 | 0.024 | 0.064 | 0.206 |
| `wo_local_bypass` | 74.36 | 0.513 | 0.145 | 0.034 | 0.070 | 0.206 |
| `wo_film` | 74.80 | 0.500 | 0.135 | 0.034 | 0.069 | 0.201 |
| `wo_sdf` | 74.80 | 0.523 | 0.147 | 0.035 | 0.072 | 0.210 |
| `wo_grad_loss` | 74.80 | 0.528 | **0.111** | 0.034 | 0.071 | 0.211 |
| `wo_cont_loss` | 74.80 | 0.490 | 0.140 | 0.033 | 0.074 | 0.199 |
| `wo_nearwall` | 74.80 | 0.544 | 0.132 | 0.026 | 0.058 | 0.209 |
| `fusion_uniform` | 74.80 | 0.515 | 0.129 | 0.035 | 0.071 | 0.207 |
| `fusion_global` | 74.80 | 0.515 | 0.133 | 0.035 | 0.071 | 0.207 |
| `fusion_coord` | 74.80 | 0.513 | **0.120** | 0.035 | 0.071 | 0.206 |
| `branch_no12` | 71.26 | 0.518 | 0.129 | 0.035 | 0.071 | 0.208 |
| `branch_no24` | 60.64 | 0.515 | 0.136 | 0.035 | 0.071 | 0.207 |
| `branch_no48` | 18.18 | 0.520 | 0.132 | 0.035 | 0.072 | 0.209 |
| `p_center` | 74.80 | **0.128** | 0.127 | 0.038 | 0.075 | **0.080** |
| `p_center_over_q` | 74.80 | 0.124 | 0.124 | 0.037 | 0.073 | **0.078** |
| `p_over_q` | 74.80 | 0.470 | 0.129 | 0.031 | 0.069 | 0.190 |
| `full_physcont` | 74.80 | 0.483 | 0.138 | 0.033 | 0.067 | 0.194 |

### 诚实解读要点

1. **主模型的全局优势是清晰的**：0.194 vs `pure_fno` 0.218 / `unet` 0.252 / `mlp` 0.420，
   且 `fno_capmatch`（容量对齐的纯 FNO）0.213 仍明显更差 → **机制优于容量**。
2. **但 p_centered 上多个对照反超主模型**：`wo_grad_loss` 0.111、`fusion_coord` 0.120、
   `wo_multiscale` 0.131 都低于 full 的 0.140。这正是预注册判读给出
   `LOCALIZED_BENEFIT_ONLY` 的原因——门控多尺度在全局规范不变压力误差上**不占优**。
3. **`p_center` / `p_center_over_q` 的 0.080 不能与 0.194 直接比较**：
   它们的训练目标本身就是中心化压力，raw 口径自然也是 0.128（已去均值），
   属口径变化而非能力提升。
4. **`branch_no48` 只有 18 M**，其「更差」混杂容量效应，`single_high`/`fno_capmatch` 才是干净对照。
5. **`wo_multiscale` 的 u/v 反而更好**（0.024/0.064 vs 0.032/0.074）——
   与 p_centered 的表现一致，说明多尺度分支主要影响压力场建模。

> 这些数字与结论必须原样呈现，不得挑选。`paper/gate_superiority_checklist.md`
> 是自动生成的清单，任何主张收窄都应引用它而非自行取舍。
