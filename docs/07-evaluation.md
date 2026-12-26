# 07 评估与指标

涉及文件：[evaluate.py](file:///d:/FNO_Airfoil/evaluate.py)（主实验评估）、
[utils/field_metrics.py](file:///d:/FNO_Airfoil/utils/field_metrics.py)（指标实现）、
[scripts/run_ablation.py](file:///d:/FNO_Airfoil/scripts/run_ablation.py)（变体统一评估协议）。

## 7.1 评估入口总览

| 入口 | 用途 | 产物 |
|---|---|---|
| `evaluate.py` | 主实验：指标 + 全部图表 + 原始数组落盘 | `metrics/`、`figures/`、`raw/` |
| `run_ablation.eval_physical` | 变体统一协议：含近壁/远场/高频/梯度分解 | `ablation_results.json`、`per_sample_metrics.csv` |
| `scripts/supplementary_analysis.py` | 补充分析薄封装（键与历史版本一致） | `supplementary_analysis.json` |

> **口径一致性**：`evaluate.py` 与 `eval_physical` 都调用 `utils/field_metrics.py`
> 的同一套实现。新增指标应加到那里，不要各写一份。

## 7.2 权重加载

```bash
python evaluate.py --config configs/eval_cloud.yaml --ckpt auto
```

`_resolve_ckpt(spec, mgr)`：

| `--ckpt` | 行为 |
|---|---|
| `auto` | 在**输出根目录**下 `glob("output_*/checkpoints/best.pth")`，取排序后最后一个（最近一次运行） |
| 显式路径 | 相对路径按项目根解析；不存在则抛 `FileNotFoundError` |

加载时对缺少 `"model"` 字段的权重给出专门报错：

```python
try: model.load_state_dict(ck["model"])
except KeyError as e:
    raise KeyError(f"权重文件缺少 'model' 字段（内容为 {list(ck.keys())}）。"
                   f"请确认传入的是本项目保存的 .pth，而不是 torch.save(model) 的原始对象")
```

**架构必须与训练时完全一致**，否则 `size mismatch`。`model.*` 配置是唯一真相。

## 7.3 归一化统计的查找链

`evaluate.py` 的 `--norm-stats` 为空时按顺序尝试：

```
1. <ckpt>/../../norm_stats.json          # 权重同级的运行目录
2. <本次输出目录>/norm_stats.json
```

找到即复用并记日志。找不到则由 `prepare_config` 指向本次输出目录，
随后 `build_dataloaders` 会**重新统计**（此时若 `norm_recompute=false` 且文件不存在，
会走计算分支——结果虽可用但与训练统计量有细微差异，应尽量避免）。

## 7.4 压力规范自由度分析

[evaluate.py#L195-L244](file:///d:/FNO_Airfoil/evaluate.py#L195-L244)

```python
gauge_analysis(pp, tt, masks, metas) -> dict
```

把压力误差拆成 **DC 偏移** 与 **中心化残差**：

```python
d  = p.mean() - t.mean()                       # DC 偏移（不可学习的规范自由度）
pc, tc = p - p.mean(), t - t.mean()            # 规范固定后的残差
rel_raw = ||p-t|| / ||t||                      # 原始相对 L2（被 DC 主导）
rel_ctr = ||pc-tc|| / ||tc||                   # 中心化相对 L2（规范不变）
```

输出字段：

| 字段 | 含义 |
|---|---|
| `rel_l2_p_raw_mean/median` | 原始压力相对 L2 |
| `rel_l2_p_centered_mean/median` | 中心化压力相对 L2（**跨模型可比**） |
| `dc_offset_mean_abs` | 逐样本 DC 偏移绝对值均值 |
| `mean_level_pearson` / `mean_level_R2` | 逐样本压力均值层面的拟合优度 |
| `pooled_R2_raw` / `pooled_R2_centered` | 全流体像素合并 R²（不抽点，精确） |
| `datum_corr_with_q/uy/alpha/shear` | 压力基准与各工况参数的相关性（应接近 0） |

**关键结论**：`datum_corr_*` 全部 |corr| < 0.15 → 压力基准确实是**不可学习的**规范自由度，
因此 0.477 → 0.140 的落差不是模型缺陷，而是口径问题。这是论文必须解释的核心事实。

## 7.5 气动力系数 `compute_forces`

[evaluate.py#L138-L192](file:///d:/FNO_Airfoil/evaluate.py#L138-L192)

```python
compute_forces(p, mask, aoa_deg, Uinf, rho=1.0, return_diag=False) -> (CL, CD[, diag])
```

三步：

1. **闭合轮廓提取**：`sdf = edt(~solid) - edt(solid)`，用 matplotlib 的
   `contour(sdf, levels=[0.0])` 做 marching-squares，取最长环 `v`。
2. **沿轮廓积分**：

```python
for each segment (x0,y0)-(x1,y1):
    ds = hypot(dx, dy)
    pm = 中点压力（双线性插值）
    (nx, ny) = (dy/ds, -dx/ds)                # 段垂线
    若 n·∇sdf < 0 则翻转                        # 使法向朝流体
    Fx += pm*nx*ds;  Fy += pm*ny*ds
    Sx += nx*ds;     Sy += ny*ds               # 闭合性诊断
```

3. **风轴投影**：

```python
L = -Fx·sinα + Fy·cosα
D =  Fx·cosα + Fy·sinα
CL = L / (q·chord);   CD = D / (q·chord)
q = 0.5·ρ·U∞²;        chord = 固体 x 跨度（像素）
```

### 为什么这样写

| 设计 | 原因 |
|---|---|
| 闭合多边形 + 弧长权重 `ds` | 闭合时 $\sum n_i \Delta s_i = 0$（望远镜求和），故对**压力常数平移严格不变** |
| 用 `atan2(Uy,Ux)` 而非 `Uy` | 旧实现把速度分量当角度，导致量级错 |
| 用 `hypot(Ux,Uy)` 而非 `Ux` | 旧实现用 $U_x$ 当 $U_\infty$ |
| 弦长按像素 | 公共尺度因子不影响 R²/排序；量级是**离散积分单位，非绝对气动数据** |

`return_diag=True` 额外返回 `{chord_px, q, closure_x, closure_y}`，用于逐样本闭合性核查
（`forces.csv` 里有这两列）。`scripts/forces_fix.py` 是这条修正的验证脚本
（含 `forces_old` 对比与「加常数 C=1000 后 CL/CD 不变」的规范不变性检验）。

## 7.6 机制敏感指标 `utils/field_metrics.py`

这组指标针对「门控多尺度假设的收益在全局相对 L2 中被掩盖」这一问题设计，
**对每个变体对称计算**，作用于**物理（反归一化）场**。

### 区域划分

```python
near_wall_region(mask, d_near=5.0)   # 距固体 ≤ 5px 的流体点（近壁带）
bulk_region(mask, d_near=5.0)        # 近壁带之外的流体点（远场）
```

`d_near` 在 `run_ablation.py` 中是 `D_NEAR_PX = 5.0`，与 `gate_diagnostics` 一致。

### 指标清单

| 函数 | 指标 | 含义 |
|---|---|---|
| `region_rel_l2` | `rel_l2_{f}_near` / `_bulk` | 限定区域的相对 L2 |
| `highpass_fft` + `rel_highfreq_l2` | `rel_l2_{f}_hf` | 高频残差相对 L2（cutoff=12，对应最低谱支） |
| `rel_grad_l2` | `rel_grad_{f}` | 相对 H1 梯度误差（仅统计两端均为流体的差分边） |
| `per_field_extended` | 上述的批量封装 | 返回扁平 dict，另加 centered-p 的近壁/远场分解 |

**高频定义**（`highpass_fft`）：

```python
F = rfft2(field, norm="ortho")
low = (|ky| <= cutoff) & (kx <= cutoff)
F[low] = 0
return irfft2(F, s=(H,W))
```

即去掉每方向 $|k| \le 12$ 的低频块，保留高频残差。cutoff=12 正好是低频支的截断模态数，
直接检验「门控是否有助于表示高于 mode 12 的内容」。

### 论文 headline 指标

| 函数 | 输出字段 | 用途 |
|---|---|---|
| `pearson_fluid` | — | 流体域去均值 Pearson 相关（压力结构是否被捕捉） |
| `std_ratio` | — | $\sigma_\text{pred}/\sigma_\text{true}$（幅值压缩程度，1=无压缩） |
| `pressure_pattern_stats` | `pressure_pattern_corr_mean/median`、`pressure_std_ratio_mean/median` | 论文 §4.2 的数字来源 |
| `prms_over_q_stats` | `prms_over_q_mean`、`prms_over_q_cv` | 检验 $p \propto q$ 假设（CV 小才成立） |
| `resolution_transfer` | `rel_l2_{f}_64_mean/median` | 零样本跨分辨率迁移 |

### 跨分辨率迁移 `resolution_transfer`

```python
resolution_transfer(model, test_dataset, norm, device, grid=64)
```

流程（**整管道不变性**，而非仅权重）：

1. 原始 `(6,128,128)` 双线性插值到 `(6,64,64)`；
2. `mask` 重新二值化（`>0.5`）；
3. 调用 `assemble_sample(..., grid=64)` —— **复用训练时的装配函数**，SDF 重算、坐标网格重建；
4. 前向 → 反归一化 → 与 64×64 上的重采样真值比较。

这个设计保证测试的是「模型 + 预处理管线」的整体分辨率鲁棒性。

## 7.7 `evaluate.py` 的完整产物

```
<run>/config_resolved.yaml          生效配置
<run>/logs/run.log                  完整日志
<run>/metrics/
    ├── metrics.csv                 逐样本 p/u/v 相对 L2 + 工况（Ux/Uy/speed/alpha_deg/shear）
    ├── forces.csv                  逐样本 CL/CD 真值/预测 + chord_px/q/closure_x/closure_y
    ├── metrics_summary.json        汇总：误差 mean/median、参数量、延迟、CL/CD R²/Pearson
    ├── paper_metrics.json          pattern 相关、幅值比、prms/q、64×64 迁移
    └── pressure_gauge.json         规范自由度分解
<run>/raw/
    ├── test_arrays.npz             pred/true/mask/files/fields（离线重画全部图表）
    └── test_meta.csv               样本名与工况
<run>/figures/
    ├── field_compare/*.png         逐样本真值/预测/误差云图（num_vis_cases 个）
    ├── parity.png                  预测 vs 真值散点 + R²
    ├── parity_centered.png         规范固定后的压力 parity
    ├── spatial_error.png           平均/最大误差空间分布
    ├── spatial_error_gauge_centered.png  同上但压力已去均值
    ├── error_hist.png / error_cdf.png
    ├── error_vs_{velocity,uy,speed,aoa}.png
    ├── error_overall_vs_{velocity,speed}.png
    ├── box_by_airfoil.png          最难 12 个翼型的分组箱线
    ├── forces.png                  CL/CD 预测 vs 真值
    ├── cp_profile/*.png            表面 Cp 沿弦向（上/下翼面）
    ├── velocity_profiles/*.png     若干站位速度型 u(y)
    └── divergence/*.png            连续性残差云图
<run>/manifest.json + outputs.txt   产物清单
```

**`raw/test_arrays.npz` 的意义**：它让「场对比、parity、空间误差、Cp、散度」等图
可以**离线重画**，不再依赖权重与数据集。这是"必须重跑模型才能重绘图"问题的解法。

## 7.8 延迟测量 `measure_latency`

```python
measure_latency(model, loader, device, n_warm=2, n_rep=5)
  -> (batch 摊销每样本秒, batch=1 单样本秒, batch_size)
```

- batch 摊销值对应论文 0.12 s/sample 的吞吐口径；
- `batch=1` 才是**单查询延迟**（单次推理延迟口径）；
- 两者均**仅含 PyTorch 前向**，不含数据预处理。

CUDA 下前后各 `torch.cuda.synchronize()`，避免异步掩盖真实耗时。

## 7.9 指标速查表

| 想要 | 去哪看 |
|---|---|
| 主实验全部数字 | `metrics_summary.json` |
| 逐样本误差 | `metrics.csv` |
| 气动力 | `forces.csv` |
| 规范自由度解释 | `pressure_gauge.json` |
| 变体横向对比 | `results/variant/variant_summary.csv` |
| 变体数字溯源（含 sha256） | `results/variant/table5_provenance.csv` |
| 变体逐样本指标 | `<变体>/per_sample_metrics.csv`（供配对统计） |
