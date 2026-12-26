# 12 附录：约定与已知问题

本页记录**阅读代码时需要预先知道**的约定、口径差异与已知问题。
其中带 ⚠️ 的条目会影响对结果的解读或复现，务必先读。

## 12.1 命名约定

| 约定 | 说明 |
|---|---|
| `mask` | 恒为 `1=固体`、`0=流体`；所有掩码判断都写 `mask < 0.5` 表示流体 |
| `meta["velocity"]` / `meta["aoa"]` | **速度分量 $U_x$ / $U_y$**，不是速度大小与攻角 |
| `meta["speed"]` / `meta["alpha_deg"]` | 真实 $U_\infty$ 与攻角，**唯一正确的工况量** |
| `AoA_field`（通道名） | 历史命名，实际是 $U_y$ 场 |
| `p_raw` vs `p_centered` | 原始压力 vs 逐样本去流体均值压力；跨模型比较只能用后者 |
| `rel_l2_*_mean` | 逐样本误差的**算术平均**（非 batch 加权、非合并像素） |
| `best_epoch` | `history.json` / 检查点中是 **0-based**；论文与 `table5_provenance.csv` 同时给 1-based |
| `_` 前缀脚本 | 内部/一次性脚本，不作为正式入口 |
| 变体名 | `wo_*` = without；`*_long` = 延长预算；`full_*` = 主模型同架构不同口径 |

## 12.2 ⚠️ 口径与实现差异（影响结果解读）

### 1. 近壁加权只作用于梯度项，不作用于数据项

[losses.py#L127-L135](file:///d:/FNO_Airfoil/losses/losses.py#L127-L135)：

```python
data = masked_rel_l2(pred, target, mask, weight=None)   # 主数据项不加权
...
g = gradient_loss(pred, target, weight=weight)          # 近壁权重只进这里
```

`README.md` 中「近壁加权」的描述容易被理解为作用于整体损失。
实际效果：`wo_nearwall` 变体（`near_wall_weight=0`）关闭的是**梯度项内的近壁加权**。

### 2. `model.in_channels` 在 YAML 中是装饰性的

`build_model` 会按 `use_sdf` / `use_coord` 重新推算：
`1 + use_sdf + 3 + 2·use_coord`。改 YAML 里的 `in_channels` 不会生效。

### 3. `p_center` / `p_center_over_q` 的误差不能与主模型直接比较

这两个变体的**训练目标本身就是去均值压力**，所以其 `p_raw` 口径（0.128 / 0.124）
也是已去均值的量。`variant_summary.csv` 里 0.080 的 overall 是**口径变化**，
不是模型能力提升。`run_ablation.eval_physical` 已对此做了分支处理。

### 4. `branch_no48` 的对比混杂容量效应

去掉高频支（48×48 复数核）后参数量从 74.80 M 降到 18.18 M。
「更差」可能只是容量减少。干净对照是 `single_high`（74.29 M）与
`fno_capmatch`（73.71 M）。

### 5. ⚠️ 归档 `results/variant/*/metrics.json` 的 v 通道区域指标存在键位错移

实测（`seed0_full`）：

| 键 | `metrics.json` 值 | `per_sample_metrics.csv` 实际均值 | 结论 |
|---|---|---|---|
| `rel_l2_v_near_mean` | 0.0669 | 0.1241（near） | ❌ 存的是 bulk |
| `rel_l2_v_bulk_mean` | 0.3723 | 0.0669（bulk） | ❌ 存的是 hf |
| `rel_l2_v_hf_mean` | 0.5071 | 0.3723（hf） | ❌ 存的是 grad |
| `rel_grad_v_mean` | 0.5071 | 0.5071（grad） | ✅ 正确 |

`p`、`u` 通道与 `rel_l2_p_centered_*` 均**正确**，只有 `v` 的区域三兄弟整体错移一位。
`results/GeoMSFNO_full/metrics.json`（较早归档）是正确的。

**影响**：当前代码 [run_ablation.py](file:///d:/FNO_Airfoil/scripts/run_ablation.py#L221-L226)
用 `per_field_extended` 的返回键逐项写入，**不会产生该错移**；因此这是**归档文件的
历史产物问题，不是当前代码的 bug**。

**处置**：任何依赖 `v` 通道近壁/远场/高频数字的分析，一律以
`per_sample_metrics.csv` 为准，或重跑评估。

### 6. 文档与仓库状态的不一致

| 位置 | 描述 | 实际 |
|---|---|---|
| `README.md` §6 末尾 | 链接 `paper/figure_data_provenance.md` | 该文件**不存在** |
| `README.md` 目录树 | 列出 `outputs/` | 仓库中**没有** `outputs/`，运行时才创建 |
| `results/summary.csv` | `best_epoch` 有 50 / 40 等值 | 与 `variant_summary.csv`（5~26）不同协议，前者是早期云端套件的记录，**勿混用** |
| `configs/eval_local.yaml` | 含绝对路径 `D:/PC/FNO/dataset` | 全仓库唯一例外，仅本地用 |
| `deploy/README.md` | 提到 Python 3.10~3.12 | `results/variant/manifest.json` 记录实际环境为 Python 3.14.2 / torch 2.12.0+cu132 |

## 12.3 未使用/低影响代码

| 位置 | 内容 |
|---|---|
| [dataset.py#L55](file:///d:/FNO_Airfoil/data/dataset.py#L55) | `_STANDARDIZE_INPUTS` 定义后全仓库无引用（仅文档性） |
| [plots.py#L285](file:///d:/FNO_Airfoil/viz/plots.py#L285) | `labels.append(...) if False else None` 死语句 |
| `scripts/_legacy/` | `_centered_parity.py` / `_dc_decomp.py` 的旧副本 |

## 12.4 重复实现（改动需同步）

| 功能 | 实现 A | 实现 B | 关系 |
|---|---|---|---|
| 力积分 | [evaluate.py::compute_forces](file:///d:/FNO_Airfoil/evaluate.py#L138) | [forces_fix.py::forces_new](file:///d:/FNO_Airfoil/scripts/forces_fix.py#L76) | 算法等价；`forces_fix` 额外返回闭合残差，`ranking_eval` 用后者 |
| SDF | [dataset.py::compute_sdf](file:///d:/FNO_Airfoil/data/dataset.py#L92) | [evaluate.py::_sdf](file:///d:/FNO_Airfoil/evaluate.py#L129) | 逻辑相同；`evaluate._sdf` 在无 scipy 时返回全零（`compute_sdf` 返回近似值） |
| 场指标 | `utils/field_metrics.py` | — | 已收拢，`supplementary_analysis.py` 是薄封装 |

改动物理量提取（力/Cp/SDF）时，请**同时检查两处**。

## 12.5 平台与兼容性

| 场景 | 行为 | 位置 |
|---|---|---|
| Windows + `num_workers>0` | 强制置 0（spawn 无法 pickle 局部 `collate`） | `build_dataloaders` |
| Windows 控制台 GBK | `stdout.reconfigure(encoding="utf-8")` | `setup_logger`、`gate_superiority.main` |
| 无 scipy | SDF 退化为 `(0.5-mask)*10` | `compute_sdf` |
| 无 matplotlib | `visualize_samples` 只输出统计不画图 | 该脚本内部 |
| 无 CUDA | AMP 关闭、`cudnn.benchmark` 不设、DDP 不启用 | `Trainer.__init__` |
| `torch<2.2` + `numpy>=2` | ABI 不兼容 | 见 [11 运行方式](11-run-guide.md#1113-常见问题) |

## 12.6 稳定性与容错清单

| 故障 | 处理 | 位置 |
|---|---|---|
| 单 batch OOM | 跳过 + `empty_cache()`，最多告警 5 次 | `train_one_epoch` |
| 损失 NaN/Inf | 跳过该 step，最多告警 5 次 | `train_one_epoch` |
| 任何异常 | 保存 `emergency.pth` 后 re-raise | `fit` |
| SIGINT/SIGTERM | 先写清单再退出（128+signum） | `install_signal_handlers` |
| 缓存磁盘不足 | 预检 + 带建议的 `RuntimeError` | `build_cache` |
| 多卡目录名不一致 | rank 0 决定 + 广播 | `RunManager` |
| 同一秒重复启动 | 自动加 `-2`/`-3` 后缀 | `RunManager` |
| 单个消融变体失败 | 记录到 `<tag>__error`，继续下一个 | `run_ablation` |
| 绘图失败 | `_safe()` 包裹，只告警 | `evaluate.py` |
| 压力规范分析失败 | `try/except` 包裹，不影响其它结果 | `evaluate.py` |

## 12.7 修改代码前的自查清单

1. **改了输入通道？** → `assemble_sample` + `INPUT_FIELDS` + `MSFNO.coord_start`
   + `CompositeLoss._near_wall`（SDF 硬编码 `x[:,1:2]`）+ `gate_diagnostics` 的 coords 切片。
2. **改了输出通道顺序？** → `OUTPUT_FIELDS` + `CompositeLoss`（`pred[:,1:2]=u`）+ `FIELD_LABELS`。
3. **改了归一化？** → 必须 `norm_recompute=true`，并让评估复用同一份 `norm_stats.json`。
4. **新增变体？** → 先跑 `python scripts/_smoke_variants.py` 预检参数量与可实例化。
5. **新增指标？** → 加到 `utils/field_metrics.py`，保证对所有变体对称。
6. **新增图？** → 加到 `viz/plots.py` 并在 `viz/__init__.py` 导出，`evaluate.py` 用 `_safe()` 调用。
7. **不要**在评估后删权重（`--delete-ckpt`）——2026-11 事故教训。
