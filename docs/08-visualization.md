# 08 可视化

模块：`viz/`（[plots.py](file:///d:/FNO_Airfoil/viz/plots.py)）。
统一约定：`matplotlib.use("Agg")` 后端、`dpi=300`、英文坐标轴/图例（供论文使用）。

```python
FIELD_LABELS = ["p", "u", "v"]
_FIELD_TITLE = {"p": "Pressure $p$", "u": "Velocity $u$", "v": "Velocity $v$"}
_DPI = 300
_save(fig, path, dpi=_DPI)   # 自动 mkdir parent + bbox_inches="tight" + close
```

所有函数签名都是 `f(..., out: Path)` 形式，**不做任何数据加载**，
只接收已反归一化的物理场数组，便于离线重画。

## 8.1 函数清单

| 函数 | 输入 | 输出 | 调用方 |
|---|---|---|---|
| `plot_loss_curves(history, out, title)` | `history` dict | 左右两联：损失（log y）+ val rel-L2（标注最优 epoch） | `Trainer.fit` 每 epoch |
| `plot_field_comparison(true, pred, mask, out, case_name)` | `(3,H,W)`,`(3,H,W)`,`(H,W)` | `3×3` 网格：每通道 True/Pred/\|Error\| | `Trainer._save_snapshot`、`evaluate.py` |
| `plot_error_histograms(errors, out)` | `{field: array}` | 误差直方图 | `evaluate.py` |
| `plot_error_cdf(errors, out)` | 同上 | 误差累积分布 | `evaluate.py` |
| `plot_condition_comparison(df, out, x_key, x_label)` | `metrics.csv` DataFrame | 散点 + 8 分箱均值趋势线 | `evaluate.py` ×4 |
| `plot_error_vs_param(df, out, x_key, x_label)` | DataFrame | 总体误差 vs 标量工况 | `evaluate.py` ×2 |
| `plot_ablation_bar(results, out, metric)` | `{variant: {metric: val}}` | 三通道分组柱状图 | `run_ablation.py` |
| `plot_parity_scatter(trues, preds, masks, out, max_points)` | `(N,3,H,W)` | 三联 parity + R² | `evaluate.py` |
| `plot_parity_centered(trues_p, preds_p, masks, out)` | `(N,H,W)` | 单联 centered-p parity | `evaluate.py` |
| `plot_spatial_error_maps(trues, preds, masks, out, center_pressure)` | `(N,3,H,W)` | `2×3`：Mean \|err\| / Max \|err\| | `evaluate.py` ×2 |
| `plot_grouped_box(df, out, group_key, topk)` | DataFrame | 最难 `topk` 翼型的分组箱线 | `evaluate.py` |
| `plot_divergence_map(u_t, v_t, u_p, v_p, mask, out, case)` | `(H,W)`×4 | 真值/预测/残差散度三联 | `evaluate.py` |
| `plot_velocity_profiles(u_t, v_t, u_p, v_p, mask, out, case, stations)` | `(H,W)`×4 | 3 个站位（x/c=0.25/0.45/0.65）的 u(y) | `evaluate.py` |
| `plot_cp_profile(p_true, p_pred, mask, meta, out, case)` | `(H,W)`×2 | 表面 $-C_p$ vs $x/c$（上下翼面） | `evaluate.py` |
| `plot_forces_scatter(df, out)` | `forces.csv` DataFrame | CL/CD parity 双联 | `evaluate.py` |

## 8.2 几个易错点

### `plot_cp_profile` 的弦轴判别

```python
xmin, ymin = v.min(axis=0); xmax, ymax = v.max(axis=0)
if (ymax-ymin) >= (xmax-xmin):   # 轮廓竖直 → 弦轴是 y
    chord, side = v[:,1], v[:,0]
else:
    chord, side = v[:,0], v[:,1]
```

数据集中既有竖直放置也有水平放置的翼型，**必须按轮廓 bbox 长轴自动判别**。
随后按前缘（`argmin(chord)`）/后缘（`argmax(chord)`）把闭合环切成上/下两条弧。

`Cp = (p - p_inf)/q`，其中 `p_inf` 取远场（`sdf > 10`）均值，`q` 用真实速度 `hypot(Ux,Uy)`。
上翼面判定：`side[arcA].mean() > side[arcB].mean()` 时交换（吸力面在侧向坐标较小侧）。

### `plot_spatial_error_maps` 的 gauge 选项

`center_pressure=True` 时先逐样本减去压力流体域均值。用途：展示
「去掉不可学习的 datum 后，误差才集中在近壁」这一结论。

### `plot_parity_centered` 的随机下采样

```python
idx = np.random.RandomState(seed).choice(t.size, max_points, replace=False)
```

用**局部 RandomState(seed=0)** 而非全局 `np.random`，保证图可复现。
`evaluate.py` 里仍额外 `np.random.seed(cfg.seed)`，因为 `plot_parity_scatter`
用的是全局 `np.random.choice`。

### `plot_grouped_box` 里的死代码

```python
labels.append(f"{g}\n{f}") if False else None   # 无效语句，无副作用
```

不影响功能，但阅读时不必纠结。

## 8.3 图表 → 论文映射

| 论文元素 | 生成函数 | 文件 |
|---|---|---|
| Fig 4（训练曲线） | `scripts/make_fig4.py`（独立实现，带溯源 sha256） | `figure4-1.png` / `figure4-2.png` |
| Fig 6（parity） | `plot_parity_scatter` / `plot_parity_centered` | `parity.png` / `parity_centered.png` |
| Fig 7（空间误差） | `plot_spatial_error_maps` | `spatial_error*.png` |
| Fig 8（误差分布） | `plot_error_histograms` / `plot_error_cdf` | `error_hist.png` / `error_cdf.png` |
| Fig 9（门控权重 vs 距离） | `scripts/gate_diagnostics.py`（内联绘图） | `gate_weight_vs_distance.png` |
| 场对比云图 | `plot_field_comparison` | `field_compare/*.png` |
| Cp 分布 | `plot_cp_profile` | `cp_profile/*.png` |
| 气动力 | `plot_forces_scatter` | `forces.png` |

> `scripts/make_fig4.py` 是**唯一独立绘图实现**：它直接读 `history.json`，
> 用论文风格 rcParams（serif、去上/右边框、点状网格）重画 Fig 4，
> 并把 `best_epoch`、`plateau_mean`、输出文件 sha256 写入 `fig4_provenance.json`。
> 这样做是为了满足「论文图必须可溯源到唯一一次运行」的要求。
