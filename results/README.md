# Results 目录索引

本目录收录论文 **GeoMSFNO: A Geometry-Conditioned Multi-Scale Fourier Neural Operator for Surrogate Prediction of Airfoil RANS Flow Fields** 的全部实验记录。

所有数值均可从本目录的 CSV/JSON 复现，无需模型权重。

> **模型权重不在本仓库**：33 个 checkpoint（共 16 GB）因超过 GitHub 单文件 100 MB 限制单独存放，可通过 `results/export/export_manifest.json` 中的 SHA-256 校验。

---

## 目录结构

```
results/
├── variants/                    # 30 个模型变体（25 个主表 + wo_multiscale s1–s5 六种子）
├── E14_supplementary_seeds/     # 补充种子（三种子稳健性，论文 §4.7）
├── supplementary_analysis/      # 补充分析（S1–S12，论文 §3–§5）
├── E05/                         # 壁面不可穿透与质量通量（论文 §4.6、Figure 14b）
├── E06/                         # 散度随壁面距离剖面（论文 §4.6、Figure 14a）
├── fine_cfd_cases/              # 12 个细网格 CFD 算例（网格收敛与分离诊断）
├── shear_bl_full/               # 全量剪切子集边界层统计（27,108 + 25,425 样本）
├── export/                      # 力系数、压力基准诊断、数据划分表、跨分辨率（64×64 与 256×256）
└── mesh_note_ag09_2028.md       # 单算例网格来源与 CD 非单调说明
```

---

## 1. `variants/` —— 模型变体逐样本指标

**30 个变体**，每个含 `per_sample_metrics.csv`（90 行 × 31 列）与 `metrics.json`（34 字段）。

其中 25 个对应论文 Table 5（见 `table5_provenance.csv` 逐行溯源），
另外 5 个（`wo_multiscale_s1`–`s5`）是 §4.7 六种子稳健性分析的扩展种子
（`wo_multiscale` 本身即 seed 0）。索引文件 `variant_summary.csv` 含全部 30 行。

### 文件格式

`per_sample_metrics.csv` 的 31 列：

| 列 | 含义 |
|---|---|
| `file` | 测试样本名（90 个 held-out 算例） |
| `airfoil`, `velocity`, `aoa`, `speed`, `alpha_deg`, `shear` | 工况元数据 |
| `rel_l2_p`, `rel_l2_u`, `rel_l2_v` | 三场相对 L2 误差（raw） |
| `rel_l2_p_centered` | **规范不变压力误差**（论文主指标） |
| `div_pred*`, `div_ref*` | 散度统计（Table 4） |
| `rel_l2_{p,u,v}_near` | 近壁带（距壁 ≤5 px）误差 |
| `rel_l2_{p,u,v}_bulk` | 体区（距壁 >5 px）误差 |
| `rel_l2_{p,u,v}_hf` | 高频残差（`hf_cutoff = 12`） |
| `rel_grad_{p,u,v}` | 梯度（H1）误差 |
| `rel_l2_p_centered_near`, `_bulk` | 规范不变压力的区域分解 |

### 变体清单与论文对应

| 变体 | 参数量 | 论文位置 |
|---|---:|---|
| `seed0_full`, `seed1_full`, `seed2_full` | 74.8 M | Table 5（三种子） |
| `pure_fno` | 25.2 M | Table 5（纯 FNO 基线） |
| `fno_capmatch` | 73.7 M | Table 5（容量匹配 FNO） |
| `unet` | 7.7 M | Table 5（U-Net 基线） |
| `mlp` | 0.2 M | Table 5（下界） |
| `single_high` | 74.3 M | Table 5（单高频截断） |
| `fusion_uniform`, `fusion_global`, `fusion_coord` | 74.8 M | Table 5（融合策略对比） |
| `wo_multiscale` | 25.6 M | Table 5 + §4.7（核心消融） |
| `wo_local_bypass` | 74.4 M | Table 5（消融） |
| `wo_film`, `wo_sdf` | 74.8 M | Table 5（消融） |
| `wo_grad_loss`, `wo_cont_loss`, `wo_nearwall` | 74.8 M | Table 5（损失项消融） |
| `branch_no12`, `branch_no24`, `branch_no48` | 71.3 / 60.6 / 18.2 M | Table 5 + Fig 16（分支移除） |
| `p_center`, `p_center_over_q`, `p_over_q` | 74.8 M | Table 5（规范固定目标） |
| `full_physcont` | 74.8 M | Table 5（物理尺度连续项） |

### 校验基准

`seed0_full` 的关键值（用于确认口径正确）：

```
rel_l2_p_centered = 0.140000
rel_grad_p        = 0.717702
rel_l2_v_hf       = 0.372296
rel_l2_p_near     = 0.323703
rel_l2_p_bulk     = 0.512003
```

---

## 2. `E14_supplementary_seeds/` —— 补充种子

4 个目录，用于三种子稳健性分析：

| 目录 | 种子 | `rel_l2_p_centered` |
|---|---:|---:|
| `fusion_coord_s1` | 1 | 0.1172 |
| `fusion_coord_s2` | 2 | 0.1208 |
| `fno_capmatch_s1` | 1 | 0.1480 |
| `fno_capmatch_s2` | 2 | 0.1490 |

格式同 `variants/`。

### 可复现的配对差异（论文 §4.7）

`Δ = full − gate`，按样本配对，`p_centered`：

| 种子 | Δ |
|---|---:|
| 0 | **+0.0200** |
| 1 | **+0.0078** |
| 2 | **+0.0142** |

论文 §4.7 的逐种子配对差（+0.0200 / +0.0078 / +0.0142）即由此可复现。

---

## 3. `supplementary_analysis/` —— 补充分析

12 个子目录，收录补充定量分析。

| 子目录 | 分析内容 | 关键产物 | 论文位置 |
|---|---|---|---|
| `S1/` | 筛选规则与排序评估 | `ranking_summary_v2.json`（4 工况、Spearman 0.983） | §4.4 |
| `S2/` | 散度口径与翼型聚类 bootstrap | `fig14a_unified.json`（两臂比值）、`bootstrap_sample_vs_airfoil.csv`（翼型聚类 CI） | §3.3, §4.6, Fig 14a |
| `S3/` | 全变体规范不变口径 | `gauge_invariant_full_table.csv`（29 行）、`paired_delta_matrix.csv`（56 配对行） | §4.7 |
| `S4/` | 六种子稳健性与区域复算 | `s4_six_seed_summary.json`（TOST）、`region_paired_three_seed.csv`、`three_seed_region_paired_summary.csv`、`E_R4_2_verdict.json`、`per_sample_centered_regions_s{0,1,2}.csv` | §4.7 |
| `S5/` | 区域指标与分支移除异质性 | `branch48_per_sample_regional.csv`（90 行逐样本）、`branch48_heterogeneity.json`、`branch48_stratified.json` | §4.7, Fig 15–16 |
| `S6/` | 网格保真度 | `grid_fidelity_128_vs_256.csv`、`s6_summary.json` | §3.1 |
| `S8/` | 高攻角收敛 | `s8_summary.json` | §3.1 |
| `S9/` | 推理延迟 | `latency_gpu.json`（A800 batch1/16） | §4.6 |
| `S10/` | 网格收敛 | `grid_convergence_table.csv`（12 算例 × 3 级）、`gci_analysis.json` | §4.5 |
| `S11/` | 剪切子集边界层 | `shear_bl_resolvability.csv`（1,000 行分层抽样，轻量索引） | §3.1 |
| `S12/` | 阻力分解 | `drag_bound.json`（摩擦阻占比 7.5–24.1%） | §4.3 |
| `checkpoint_integrity_audit.json` | — | 权重 SHA-256 清单 | Data availability |

> **S11 与 `shear_bl_full/` 的关系**：`S11/shear_bl_resolvability.csv` 是 1,000 行分层抽样版
> （500 shear + 500 reg，81 KB），作为轻量索引保留；
> 全量 52,533 行版本在 `shear_bl_full/`（4.3 MB）。
> 两者重叠的 976 个样本，`bl_thickness_px` 与 `solid_fraction` **逐位完全相等**（同一算法）。
> 引用时以 `shear_bl_full/shear_bl_summary.json` 的统计量为准。

### 分支移除的区域异质性证据

`S5/branch48_heterogeneity.json`：

```
ratio_mean:  near = 1.1293, bulk = 1.0554, hf = 1.1072, grad = 1.1166
ratio_sd:    near = 0.0517, bulk = 0.0127
delta_near_minus_bulk: mean = +0.0738, 95% CI [+0.0615, +0.0861]
frac_samples_near_gt_bulk: 0.9222
verdict: "near_wall_dominated"
```

`S5/branch48_stratified.json` 的分层检验：

| 分层 | 高组 Δ | 低组 Δ | p 值 |
|---|---:|---:|---|
| 固体分数（翼型厚度） | 0.0876 | 0.0600 | 0.0251 |
| \|α\| 攻角 | 0.1049 | 0.0428 | 7.0e-08 |

**结论**：移除 branch 48 后，近壁误差升高 12.9%，体区仅 5.5%；92% 的样本近壁退化更严重；效应随翼型厚度和攻角单调增强。

---

## 4. `fine_cfd_cases/` —— 12 个细网格 CFD 算例

每个算例目录含 4–5 个文件：

| 文件 | 内容 |
|---|---|
| `run_meta_coarse.json`, `run_meta_medium.json`, `run_meta_fine.json` | 三级网格元数据（38 字段：网格量、最小单元、迭代数、残差、CL/CD、收敛跨度） |
| `convergence.csv` | 每 500 步的逐块收敛记录（9 列） |
| `separation_diagnostics.json` | 分离诊断（仅 3 个高攻角算例） |

### 12 个算例

| 算例 | α (°) | 三级网格 | 用途 |
|---|---:|---|---|
| `ag09_2028_-174` | −4.90 | ✅ | CD 非单调，见 `mesh_note_ag09_2028.md` |
| `ag09_2155_445` | +11.67 | ✅ | GCI 合格 |
| `ah94156_3092_1121` | +19.93 | ✅ | GCI 合格 |
| `ah94156_8589_1912` | +12.55 | ✅ | GCI 合格 |
| `e221_1045_-35` | −1.92 | ✅ | GCI 合格 |
| `e221_5250_-564` | −6.13 | ✅ | GCI 合格 |
| `fx66h80_2293_173` | +4.31 | ✅ | GCI 合格 |
| `hq1511_5527_734` | +7.56 | ✅ | GCI 合格 |
| `n64012a_4955_-825` | −9.45 | ✅ | GCI 合格 |
| **`hq1511_2783_917`** | **+18.24** | ✅ | 高攻角扩展 |
| **`goe626_8496_3394`** | **+21.78** | ✅ | 高攻角扩展 |
| **`e221_9303_-3092`** | **−18.39** | ✅ | 高攻角扩展 |

### 网格收敛结果（`supplementary_analysis/S10/gci_analysis.json`）

- **9/9 合格**（除 `ag09_2028_-174` 因 CD 非单调排除，故为 8/9 报告）
- 观测阶数 p = 1.83 – 2.31
- GCI_CL ≤ 1.5%，GCI_CD ≤ 2.0%
- 末轮残差 ≤ 1e-6

### 高攻角分离诊断（3 个新算例）

| 算例 | α | 分离点 x/c | 再附点 | 泡长 | 完全分离 | CL 稳定性 |
|---|---:|---:|---:|---:|---|---:|
| `hq1511_2783_917` | +18.24 | 0.28 | 0.51 | 0.23c | false | 4.2e-04 |
| `goe626_8496_3394` | +21.78 | 0.17 | 0.34 | 0.17c | false | 7.8e-04 |
| `e221_9303_-3092` | −18.39 | 无分离 | — | 0 | false | 3.1e-04 |

**三个算例均为闭合分离泡或全附着**，未进入完全分离区。这支撑论文 §3.1 的表述：参考数据在 α ≈ 22° 以内适用于闭合泡区。

---

## 5. `shear_bl_full/` —— 剪切子集边界层统计

用于检验剪切变换是否影响边界层解析。

`shear_bl_resolvability.csv`：**52,533 行**（27,108 shear + 25,425 reg，全量），7 列：

| 列 | 含义 |
|---|---|
| `file`, `airfoil`, `source_subset` | 样本标识 |
| `bl_thickness_px` | 边界层厚度（像素，128×128 网格） |
| `bl_bin` | 四档分箱：`<1 px`、`1-2 px`、`2-4 px`、`>4 px` |
| `under_2px` | 是否 < 2 px |
| `solid_fraction` | 固体占比 |

`shear_bl_summary.json`：

```
n_shear           = 27,108
n_reg             = 25,425
shear_frac_ge_2px = 0.8037    (80.4% 的剪切样本 BL ≥ 2 px)
reg_frac_ge_2px   = 0.7380
overall_frac_ge_2px = 0.7719
shear_median_bl_px  = 3.1937
reg_median_bl_px    = 2.9552
median_diff_px      = 0.2385
mannwhitney_p       = 0.0657   (无系统性变薄)
no_systematic_thinning = true
```

分箱占比：shear `<1 px` 8.95%、`1-2 px` 10.68%、`2-4 px` 51.61%、`>4 px` 28.76%；
reg `<1 px` 10.69%、`1-2 px` 15.50%、`2-4 px` 44.44%、`>4 px` 29.36%。

> **注**：全量统计覆盖训练划分（train split）的 27,108 shear + 25,425 reg 样本。
> `train/reg` 全集为 26,722，差出的 1,297 属验证划分，不纳入统计。
> 早期归档的 1,000 行分层抽样版（500+500）与其重叠的 976 个样本 `bl_thickness_px`
> 与 `solid_fraction` **逐位完全相等**，确认同一算法。

---

## 5b. `E05/` 与 `E06/` —— 壁面通量与散度距离剖面

包含壁面不可穿透与质量通量、散度随壁距剖面两项分析。三组 `ref` / `full` / `wo_cont` **共用同一首层流体环定义、
同一弧长权重、同一前向差分散度算子**，这是数字可比的前提。

### `E05/wall_flux.csv` —— 270 行 × 6 列（90 样本 × 3 变体）

| 列 | 含义 |
|---|---|
| `file`, `variant` | 样本名；`ref` / `full` / `wo_cont` |
| `vn_rel_err` | 首层流体环上壁法向速度绝对值的中位数，除以 $U_\infty$ |
| `flux_ref` | 参考场沿首层环的 $\sum u_n \Delta s$ |
| `flux_pred` | 预测场同一求和 |
| `flux_rel_err` | 两者相对误差 |

中位值（`wall_flux_summary.json`）：

```
              vn_rel_err    flux_rel_err
ref            0.010%        0.2524      <- 重采样底噪
full           4.115%        0.5279
wo_cont        8.930%        1.2223
full/wo_cont  vn 0.461,  flux 0.432        <- 支持"连续性惩罚把壁面通量误差减半"
```

> 首层环定义为 `EDT(~solid) == 1` 的流体像素，不是 $d\le5$ px 的近壁带。
> `ref` 行的 `vn_rel_err`（0.01%）标定这套离散算子的零点；`ref` 的 `flux_rel_err`
> 为 0.25 是重采样参考相对精确壁面的插值误差，故 `full` 的 0.53 应读作"约为底噪两倍"。

### `E06/div_profile.csv` —— 18 行 × 5 列（3 变体 × 6 距离带）

距离带：`<=1`、`1-2`、`2-4`、`4-8`、`8-16`、`>16` px。`ratio = div_pred / div_ref`（同带内）。

| 带 | ref | full | wo_cont |
|---|---:|---:|---:|
| `<=1` | 1281.99 | 0.7684 | 0.8317 |
| `1-2` | 394.98 | 0.8615 | 0.9642 |
| `2-4` | 205.84 | 0.9181 | 1.0588 |
| `4-8` | 138.81 | 0.9225 | 1.1915 |
| `8-16` | 85.29 | 0.9451 | 1.3496 |
| `>16` | 21.91 | 1.2873 | 1.4521 |

（`ref` 列为该带的平均绝对散度，`ratio` 恒为 1。）

**读法**：两个模型在最内带都**低于**参考（0.77 / 0.83），与 Table 4 的近壁水平
（模型 473.04 < 参考 513.41）同向——这解释了表与图的口径差异。`wo_cont` 从
`2-4` 带起持续高于 1 并在远场升至 1.45，说明连续性惩罚抑制的是远场散度；`full`
在 `>16` 带也升至 1.29，但整体剖面更平坦。

---

## 6. `export/` —— 力系数、压力基准与数据划分

| 文件 | 内容 |
|---|---|
| `seed_{0,1,2}_forces.csv` | 力系数（`CL_true`, `CL_pred`, `CD_true`, `CD_pred`） |
| `seed_{0,1,2}_summary.json` | 汇总统计（native 128 与 zero-shot 64 两段） |
| `seed_{0,1,2}_pressure_gauge.json` | 压力基准诊断（datum 与剪切的相关性） |
| `seed_{0,1,2}_metrics_64.csv` | 64×64 零样本迁移的逐样本指标 |
| `sample_partitions.csv` | 53,920 样本的 train/val/test 划分（翼型不相交） |
| `test_meta.csv` | 90 个测试样本的元数据 |
| `norm_stats.json` | 归一化统计量 |
| `array_layout.json` | 数组布局约定（通道顺序、坐标范围） |
| `config_used.json` | 本目录产物生成时的完整配置 |
| `e07_pipeline_resolution.json` | 跨分辨率管道的口径裁决记录 |
| `e09_uy_rescan.csv`, `e09_uy_resolution.json` | Uy 解析重扫描与范围核对 |
| `superresolution_targets.json` | 256×256 超分参考的构造说明 |
| `zeroshot_256_per_case.csv` | 256×256 零样本超分 9 算例逐样本指标（三种子集成，论文 §4.5 / Table 4 / Fig 13） |
| `zeroshot_256_summary.json` | 256×256 零样本超分汇总统计与退化比 |
| `input_parity_check.json` | 256×256 降采样回 128×128 的逐通道输入一致性校验（`max_abs_error = 6.996e-4`） |
| `export_manifest.json` | 完整产物清单与 SHA-256 |

> **口径说明（重要）**：本目录的 `seed_N_summary.json` 与 `seed_N_metrics_64.csv` 来自
> 2026-11-28 的一次独立导出（数据集根 `D:\PC\FNO\dataset`），其 native-128 段的
> `rel_grad_p`（0.560）、`rel_l2_v_hf`（0.303）等**扩展指标**与 `variants/seed*_full`
> （0.718、0.372）不同——两者评估代码版本不同。
> **论文正文引用的所有 native-128 逐样本指标一律以 `variants/` 为唯一权威来源**；
> 本目录只用于力系数（`forces.csv`）、压力基准诊断（`pressure_gauge.json`）、
> 数据划分（`sample_partitions.csv`）与零样本 64×64 迁移（`metrics_64.csv`）。
> 原先同名的 `seed_N_metrics.csv` 因属旧口径且与 `variants/` 冲突，已从仓库移除。

### 力系数验证（论文 §4.3）

`seed_0_forces.csv` 的 `CL_true`/`CL_pred` 用于复现：
- `R² = 0.990`（CL）
- `R² = 0.985`（CD）
- 闭合残差 ≤ 0.0073

---

## 7. 复现说明

### 全部数值可从本目录复现

每个 CSV 含逐样本指标，任何表格数字都可由列均值得到。例如：

```
Table 5 的 rel_l2_p_centered 列 = variants/*/per_sample_metrics.csv 的 rel_l2_p_centered 均值
§4.7 的配对 Δ = (seed*_full - fusion_coord*).rel_l2_p_centered 按 file 配对求均值
分支比值 1.090 = branch_no48.rel_l2_p_hf.mean() / seed0_full.rel_l2_p_hf.mean()
```

### 指标口径（重要）

- **`rel_l2_p_centered`**：每个样本先减去流体域压力均值，再算相对 L2。这是论文的主指标，不受压力基准影响。
- **`rel_l2_p`**：raw 压力误差，受任意压力基准支配，不作为机制主张的依据。
- **`rel_l2_*_hf`**：`hf_cutoff = 12`（每方向截止波数 12 cycles），频域矩形低频块置零后反变换，归一化分母为参考场的高频能量。
- **`rel_grad_*`**：交错网格前向差分，仅统计两端均为流体的边，归一化为相对 H1 误差。

### 权重校验

`supplementary_analysis/checkpoint_integrity_audit.json` 记录了 33 个 checkpoint 的 SHA-256。若需重新获取权重，可用该文件核对完整性。

---

## 8. 未收录内容说明

| 内容 | 原因 | 位置 |
|---|---|---|
| 模型权重（33 个 `.pth`，16 GB） | 超 GitHub 单文件 100 MB 限制 | 单独存放，见 `checkpoint_integrity_audit.json` |
| OpenFOAM 网格文件（`polyMesh/`） | 单算例 40 MB × 12，可重新生成 | 由 `run_meta_*.json` 的 `mesh_cells` 与 `min_cell_m` 参数复现 |
| 256×256 参考场（`.npz`） | 63 MB，可从 `final_export_9` 的导出流程重建 | — |
| 逐 epoch 训练曲线 | 仅保留最终 `metrics.json` | 训练中间产物（`history.json`、`loss_curves.png`）未纳入仓库 |
