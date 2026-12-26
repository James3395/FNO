"""论文级可视化函数：统一高分辨率 PNG 输出。

所有函数保存到 results/ 对应子目录，dpi 默认 300。
坐标轴、图例使用英文以便论文使用；标题可含中文说明。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from viz.pub_style import (
    CMAP_ERROR_MAG,
    CMAP_FIELD_DIV,
    CMAP_FIELD_SEQ,
    OKABE_ITO,
    PUB_RC,
    get_masked_cmap,
)

matplotlib.rcParams.update(PUB_RC)

FIELD_LABELS = ["p", "u", "v"]
_FIELD_TITLE = {"p": "Pressure $p$", "u": "Velocity $u$", "v": "Velocity $v$"}
_DPI = 600


def _save(fig, path: Path, dpi=_DPI):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def plot_loss_curves(history: Dict[str, List[float]], out: Path, title="Training Curves"):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="train loss")
    if history.get("val_loss"):
        ax.plot(epochs, history["val_loss"], label="val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_yscale("log")
    ax.legend(); ax.grid(alpha=0.3); ax.set_title("Loss")
    ax = axes[1]
    if history.get("val_rel_l2"):
        vals = np.asarray(history["val_rel_l2"], dtype=float)
        ax.plot(epochs, vals, color="C2", label="val rel-$L_2$")
        b = int(vals.argmin())
        ax.axvline(b, color="grey", ls=":", lw=1.0)
        ax.plot([b], [vals[b]], "o", ms=7, mfc="none", mec="red", mew=1.8)
        ax.annotate(f"best epoch {b}: {vals[b]:.4f}", xy=(b, vals[b]),
                    xytext=(b + max(1, len(vals) // 8), vals[b] + 0.012),
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
                    fontsize=9, color="red")
        ax.legend()
    ax.set_xlabel("Epoch"); ax.set_ylabel("Relative $L_2$"); ax.grid(alpha=0.3)
    ax.set_title("Validation Relative $L_2$")
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_field_comparison(true: np.ndarray, pred: np.ndarray, mask: np.ndarray,
                          out: Path, case_name: str = "case"):
    """逐通道绘制 true / pred / |error| 云图。true,pred: (3,H,W); mask: (H,W)。"""
    n = true.shape[0]
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.2 * n))
    if n == 1:
        axes = axes[None, :]
    solid = mask > 0.5
    for i in range(n):
        t, p = true[i], pred[i]
        e = np.abs(p - t)
        vmin, vmax = np.percentile(t[~solid], [1, 99]) if (~solid).any() else (t.min(), t.max())
        for ax, field, name, cmap_name in [
            (axes[i, 0], t, "True", CMAP_FIELD_DIV if i == 0 else CMAP_FIELD_SEQ),
            (axes[i, 1], p, "Pred", CMAP_FIELD_DIV if i == 0 else CMAP_FIELD_SEQ),
        ]:
            f = np.ma.masked_where(solid, field)
            im = ax.imshow(f, origin="lower", cmap=get_masked_cmap(cmap_name), vmin=vmin, vmax=vmax)
            ax.set_title(f"{_FIELD_TITLE[FIELD_LABELS[i]]} ({name})")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.axis("off")
        em = np.ma.masked_where(solid, e)
        im = axes[i, 2].imshow(em, origin="lower", cmap=get_masked_cmap(CMAP_ERROR_MAG))
        axes[i, 2].set_title(f"{_FIELD_TITLE[FIELD_LABELS[i]]} $|\\mathrm{{Error}}|$")
        plt.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.03)
        axes[i, 2].axis("off")
    fig.suptitle(f"Field Comparison — {case_name}", fontsize=14)
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_error_histograms(errors: Dict[str, np.ndarray], out: Path):
    """各通道相对误差分布直方图。errors: {field: array_of_relL2}。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, vals in errors.items():
        ax.hist(vals, bins=30, alpha=0.55, label=f"{name} (median={np.median(vals):.3f})")
    ax.set_xlabel("Relative $L_2$ error"); ax.set_ylabel("Count")
    ax.set_title("Per-sample Error Distribution"); ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_condition_comparison(df, out: Path, x_key: str, x_label: str):
    """不同工况下误差对比：按 x_key（如 AoA / velocity 分箱）绘各通道误差箱线/散点。"""
    import pandas as pd  # 局部引用
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, color in zip(["p", "u", "v"], ["C0", "C1", "C2"]):
        col = f"rel_l2_{name}"
        if col in df:
            ax.scatter(df[x_key], df[col], s=14, alpha=0.5, label=name, color=color)
            # 分箱均值趋势线
            bins = pd.cut(df[x_key], bins=8)
            trend = df.groupby(bins, observed=True)[col].mean()
            centers = [b.mid for b in trend.index]
            ax.plot(centers, trend.values, color=color, lw=2)
    ax.set_xlabel(x_label); ax.set_ylabel("Relative $L_2$ error")
    ax.set_title(f"Error vs {x_label}"); ax.legend(); ax.grid(alpha=0.3)
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_ablation_bar(results: Dict[str, Dict[str, float]], out: Path, metric="rel_l2_mean"):
    """消融对比柱状图。results: {variant_name: {metric: value}}。"""
    names = list(results)
    p = [results[n].get(f"{metric}_p", np.nan) for n in names]
    u = [results[n].get(f"{metric}_u", np.nan) for n in names]
    v = [results[n].get(f"{metric}_v", np.nan) for n in names]
    x = np.arange(len(names)); w = 0.27
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(names)), 5))
    ax.bar(x - w, p, w, label="p"); ax.bar(x, u, w, label="u"); ax.bar(x + w, v, w, label="v")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Relative $L_2$"); ax.set_title("Ablation Comparison")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_error_vs_param(df, out: Path, x_key="velocity", x_label="Free-stream velocity"):
    """误差随某标量工况变化的散点（单通道合成或总体）。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[x_key], df["rel_l2_mean"], s=16, alpha=0.6, color="C4")
    ax.set_xlabel(x_label); ax.set_ylabel("Mean relative $L_2$")
    ax.set_title(f"Overall Error vs {x_label}"); ax.grid(alpha=0.3)
    _save(fig, out)


# --------------------------------------------------------------------------- #
# ===== 以下为评估阶段新增的论文级图表 =====
# --------------------------------------------------------------------------- #
def plot_parity_scatter(trues: np.ndarray, preds: np.ndarray, masks: np.ndarray,
                        out: Path, max_points: int = 4000):
    """预测 vs 真值散点（各通道），含 y=x 线与 R²。trues,preds: (N,3,H,W); masks:(N,H,W)。"""
    fields = FIELD_LABELS
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for c, ax in enumerate(axes):
        t = trues[:, c]; p = preds[:, c]; m = masks
        fluid = (m < 0.5)
        tf = t[fluid]; pf = p[fluid]
        if tf.size > max_points:                       # 下采样以免卡顿
            idx = np.random.choice(tf.size, max_points, replace=False)
            tf = tf[idx]; pf = pf[idx]
        ss_res = np.sum((tf - pf) ** 2)
        ss_tot = np.sum((tf - tf.mean()) ** 2) + 1e-12
        r2 = 1 - ss_res / ss_tot
        ax.scatter(tf, pf, s=4, alpha=0.25, c="C0")
        lim = [min(tf.min(), pf.min()), max(tf.max(), pf.max())]
        ax.plot(lim, lim, "k--", lw=1, alpha=0.6)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", "box")
        ax.set_xlabel(f"True {fields[c]}"); ax.set_ylabel(f"Predicted {fields[c]}")
        ax.set_title(f"{_FIELD_TITLE[fields[c]]}   $R^2$={r2:.4f}")
        ax.grid(alpha=0.3)
    fig.suptitle("Predicted vs True (parity)")
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_parity_centered(trues_p: np.ndarray, preds_p: np.ndarray, masks: np.ndarray,
                         out: Path, max_points: int = 6000, seed: int = 0):
    """压力通道"逐样本去均值"后的 parity 图（规范固定，消除任意压力基准的影响）。

    不可压 RANS 的压力基准是任意的，原始 parity 会被这个无物理意义的常数主导。
    逐样本减去流体域均值后再比较，才能反映压力**分布**是否被预测对。

    参数
    ----
    trues_p, preds_p : (N,H,W) 反归一化后的压力场（物理量）
    masks : (N,H,W)，1=固体
    """
    tp, pp = [], []
    for i in range(len(masks)):
        m = masks[i] < 0.5
        t = trues_p[i][m]
        p = preds_p[i][m]
        if t.size == 0:
            continue
        tp.append(t - t.mean())
        pp.append(p - p.mean())
    if not tp:
        return
    t = np.concatenate(tp)
    p = np.concatenate(pp)
    if t.size > max_points:
        idx = np.random.RandomState(seed).choice(t.size, max_points, replace=False)
        ts, ps = t[idx], p[idx]
    else:
        ts, ps = t, p
    r2 = 1 - ((ts - ps) ** 2).sum() / (((ts - ts.mean()) ** 2).sum() + 1e-12)

    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.scatter(ts, ps, s=4, alpha=0.25, c="C0")
    lim = [min(ts.min(), ps.min()), max(ts.max(), ps.max())]
    ax.plot(lim, lim, "k--", lw=1, alpha=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", "box")
    ax.set_xlabel("True $p-\\bar{p}$ (gauge-fixed)")
    ax.set_ylabel("Predicted $p-\\bar{p}$ (gauge-fixed)")
    ax.set_title(f"Pressure parity after per-sample centering   $R^2$={r2:.3f}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_spatial_error_maps(trues: np.ndarray, preds: np.ndarray, masks: np.ndarray, out: Path,
                            center_pressure: bool = False):
    """测试集平均/最大绝对误差的空间分布（各通道），600 DPI 期刊级排版。"""
    from viz.pub_style import add_panel_label, pub_style
    fields = FIELD_LABELS
    if center_pressure:
        preds = preds.copy()
        trues = trues.copy()
        for i in range(len(masks)):
            m = masks[i] < 0.5
            if m.any():
                preds[i, 0] -= preds[i, 0][m].mean()
                trues[i, 0] -= trues[i, 0][m].mean()
    abs_err = np.abs(preds - trues)                    # (N,3,H,W)
    fluid = (masks < 0.5)[:, None, :, :]               # (N,1,H,W)
    fluid_count = fluid.sum(0)
    always_solid = (fluid_count[0] == 0)
    mean_err = (abs_err * fluid).sum(0) / np.maximum(fluid_count, 1.0)  # (3,H,W)
    masked = np.where(np.broadcast_to(fluid, abs_err.shape), abs_err, -np.inf)
    max_err = np.where(fluid_count > 0, masked.max(0), np.nan)         # (3,H,W)
    mean_mask = (masks.mean(0) > 0.5) | always_solid

    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    units = [r"$\mathrm{m}^2/\mathrm{s}^2$", r"$\mathrm{m/s}$", r"$\mathrm{m/s}$"]
    cmap = get_masked_cmap(CMAP_ERROR_MAG)

    with pub_style({"axes.grid": False}):
        fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.7), layout="constrained")
        for c in range(3):
            for r, (dat, ttl) in enumerate([(mean_err, "Mean $|e|$"), (max_err, "Max $|e|$")]):
                ax = axes[r, c]
                arr = np.ma.masked_where(mean_mask | ~np.isfinite(dat[c]), dat[c])
                valid = dat[c][~mean_mask & np.isfinite(dat[c])]
                vmax = float(np.percentile(valid, 99)) if valid.size else 1.0
                im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=0.0, vmax=max(vmax, 1e-9), interpolation="nearest")
                ax.contour(masks.mean(0), levels=[0.5], colors="#1A1A1A", linewidths=0.7)
                ax.set_title(f"{_FIELD_TITLE[fields[c]]} — {ttl}", fontsize=9.0, pad=4)
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend="max")
                cb.ax.tick_params(labelsize=7.5)
                cb.set_label(units[c], fontsize=7.5)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_color("#444444"); sp.set_linewidth(0.6)
                add_panel_label(ax, panel_labels[r * 3 + c], x=-0.06, y=1.12)
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_error_cdf(errors: Dict[str, np.ndarray], out: Path):
    """各通道相对误差的累积分布(CDF)，使用 Okabe-Ito 配色 + 线型冗余编码。"""
    from viz.pub_style import pub_style
    styles = [
        (OKABE_ITO["blue"], "-"),
        (OKABE_ITO["green"], "--"),
        (OKABE_ITO["vermilion"], "-."),
        (OKABE_ITO["purple"], ":"),
    ]
    with pub_style():
        fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
        for idx, (name, vals) in enumerate(errors.items()):
            xs = np.sort(np.asarray(vals, dtype=float))
            ys = np.arange(1, len(xs) + 1) / len(xs)
            col, ls = styles[idx % len(styles)]
            ax.plot(xs, ys, color=col, ls=ls, lw=1.9,
                    label=f"{name} (med={np.median(xs):.3f}, P95={np.percentile(xs, 95):.3f})")
        ax.axvline(0.10, color="#666666", ls=":", lw=1.0, alpha=0.85)
        ax.text(0.105, 0.06, "0.10 threshold", fontsize=7.5, color="#555555")
        ax.set_xlabel(r"Relative $L_2$ error")
        ax.set_ylabel("Cumulative fraction")
        ax.set_ylim(0.0, 1.02)
        ax.set_title("Cumulative Distribution of Per-Sample Relative $L_2$ Error")
        ax.legend(loc="lower right", fontsize=7.6)
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_grouped_box(df, out: Path, group_key="airfoil", topk=12):
    """按翼型分组的三通道误差箱线图（取误差最大的 topk 个翼型，看难样本）。"""
    from matplotlib.patches import Patch
    from viz.pub_style import pub_style
    fields = FIELD_LABELS
    if group_key not in df.columns:
        return
    agg = df.groupby(group_key)[[f"rel_l2_{f}" for f in fields]].mean()
    worst = agg.mean(axis=1).nlargest(topk).index
    sub = df[df[group_key].isin(worst)]
    cols = [OKABE_ITO["vermilion"], OKABE_ITO["blue"], OKABE_ITO["green"]]
    with pub_style():
        fig, ax = plt.subplots(figsize=(max(7.2, 0.55 * len(worst)), 3.8), layout="constrained")
        for pos, g in enumerate(worst):
            positions = [pos - 0.27, pos, pos + 0.27]
            bp = ax.boxplot([sub[sub[group_key] == g][f"rel_l2_{f}"].values for f in fields],
                            positions=positions, widths=0.24, patch_artist=True, showfliers=False,
                            medianprops=dict(color="#1A1A1A", lw=1.1))
            for patch, col in zip(bp["boxes"], cols):
                patch.set_facecolor(col); patch.set_alpha(0.78); patch.set_edgecolor("#222222"); patch.set_linewidth(0.6)
        ax.set_xticks(range(len(worst))); ax.set_xticklabels(list(worst), rotation=30, ha="right")
        ax.legend(handles=[Patch(facecolor=c, edgecolor="#222222", alpha=0.78, label=f) for f, c in zip(fields, cols)])
        ax.set_ylabel(r"Relative $L_2$ error")
        ax.set_title(f"Per-{group_key} Error (worst {len(worst)})")
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_divergence_map(u_true, v_true, u_pred, v_pred, mask, out: Path, case=""):
    """连续性残差 (du/dx+dv/dy) 的真值/预测/残差云图，对称发散色图 + 翼型轮廓线。"""
    from viz.pub_style import add_panel_label, pub_style
    def div(u, v):
        dudx = np.gradient(u, axis=1); dvdy = np.gradient(v, axis=0)
        return dudx + dvdy
    dt, dp = div(u_true, v_true), div(u_pred, v_pred)
    res = dp - dt
    solid = mask > 0.5
    fluid = ~solid
    vmax_div = float(np.percentile(np.abs(np.concatenate([dt[fluid], dp[fluid]])), 99)) if fluid.any() else 1.0
    vmax_res = float(np.percentile(np.abs(res[fluid]), 99)) if fluid.any() else 1.0
    vmax_div = max(vmax_div, 1e-6); vmax_res = max(vmax_res, 1e-6)
    cmap_div = get_masked_cmap(CMAP_FIELD_DIV)

    with pub_style({"axes.grid": False}):
        fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), layout="constrained")
        panels = [
            (dt,  "Reference $\\nabla\\cdot\\mathbf{u}$", vmax_div, "(a)"),
            (dp,  "Predicted $\\nabla\\cdot\\mathbf{u}$", vmax_div, "(b)"),
            (res, "Signed residual (Pred $-$ Ref)",        vmax_res, "(c)"),
        ]
        for ax, (fld, ttl, vm, plbl) in zip(axes, panels):
            f = np.ma.masked_where(solid, fld)
            norm = TwoSlopeNorm(vmin=-vm, vcenter=0.0, vmax=vm)
            im = ax.imshow(f, origin="lower", cmap=cmap_div, norm=norm, interpolation="nearest")
            ax.contour(mask, levels=[0.5], colors="#1A1A1A", linewidths=0.8)
            ax.set_title(ttl, fontsize=9.0, pad=4)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend="both")
            cb.ax.tick_params(labelsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#444444"); sp.set_linewidth(0.6)
            add_panel_label(ax, plbl, x=-0.06, y=1.14)
        if case:
            fig.suptitle(f"Continuity residual — {case}", fontsize=9.8, fontweight="semibold")
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_velocity_profiles(u_true, v_true, u_pred, v_pred, mask, out: Path, case="",
                           stations=(0.25, 0.45, 0.65)):
    """若干流向站位(x/c)上的速度型 u(y)：真值 vs 预测。"""
    from viz.pub_style import pub_style
    H, W = u_true.shape
    solid = mask > 0.5
    xs = np.linspace(0, 1, W)
    with pub_style():
        fig, axes = plt.subplots(1, len(stations), figsize=(2.6 * len(stations), 3.6), sharey=True, layout="constrained")
        for ax, sx in zip(axes, stations):
            j = int(np.argmin(np.abs(xs - sx)))
            yt = np.arange(H)
            ut = np.where(~solid[:, j], u_true[:, j], np.nan)
            up = np.where(~solid[:, j], u_pred[:, j], np.nan)
            ax.plot(ut, yt, color="#4D4D4D", ls="-", lw=1.8, label="Reference")
            ax.plot(up, yt, color=OKABE_ITO["vermilion"], ls="--", lw=1.7, label="GeoMSFNO")
            ax.set_xlabel(f"$u$ at $x/c\\approx${sx:.2f} (m/s)")
        axes[0].set_ylabel("$y$ (pixel)"); axes[0].legend(loc="best")
        if case:
            fig.suptitle(f"Velocity profiles — {case}", fontsize=9.8, fontweight="semibold")
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_cp_profile(p_true, p_pred, mask, meta, out: Path, case=""):
    """翼型表面 Cp 沿弦向分布（真值 vs 预测，上/下翼面分开，600 DPI 期刊级样式）。"""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from viz.pub_style import pub_style
    solid = mask > 0.5
    if solid.all() or (~solid).all():
        return
    sdf = (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)
    cs = plt.contour(sdf, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(cs.figure)
    if not segs:
        return
    v = np.asarray(max(segs, key=len))
    if len(v) < 4:
        return
    ux = float(meta.get("velocity", 1.0)); uy = float(meta.get("aoa", 0.0))
    speed = float(np.hypot(ux, uy)); alpha = float(np.degrees(np.arctan2(uy, ux)))
    q = 0.5 * speed**2 + 1e-12
    p_inf_t = float(p_true[sdf > 10].mean()) if (sdf > 10).any() else float(p_true[~solid].mean())
    p_inf_p = float(p_pred[sdf > 10].mean()) if (sdf > 10).any() else float(p_pred[~solid].mean())
    xmin, ymin = v.min(axis=0); xmax, ymax = v.max(axis=0)
    if (ymax - ymin) >= (xmax - xmin):
        chord = v[:, 1]; side = v[:, 0]
    else:
        chord = v[:, 0]; side = v[:, 1]
    xc = (chord - chord.min()) / max(chord.max() - chord.min(), 1e-9)
    le = int(np.argmin(chord)); te = int(np.argmax(chord))
    i0, i1 = sorted([le, te])
    arcA = np.arange(i0, i1 + 1)
    arcB = np.concatenate([np.arange(i1, len(v)), np.arange(0, i0 + 1)])
    if side[arcA].mean() > side[arcB].mean():
        arcA, arcB = arcB, arcA

    def cp_of(field, p_inf):
        pc = map_coordinates(field, [v[:, 1], v[:, 0]], order=1, mode="nearest")
        return (pc - p_inf) / q

    cp_t, cp_p = cp_of(p_true, p_inf_t), cp_of(p_pred, p_inf_p)
    with pub_style():
        fig, (ax_u, ax_l) = plt.subplots(2, 1, figsize=(4.6, 4.6), sharex=True, sharey=True, layout="constrained")
        for ax, arc, surf in [(ax_u, arcA, "Upper surface"), (ax_l, arcB, "Lower surface")]:
            o = np.argsort(xc[arc])
            x_s = xc[arc][o]
            yt, yp = cp_t[arc][o], cp_p[arc][o]
            rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
            ax.axhline(0.0, color="#BBBBBB", lw=0.7, ls=":")
            ax.plot(x_s, yt, color="#555555", ls="-", lw=1.9, label="Reference (CFD)")
            ax.plot(x_s, yp, color=OKABE_ITO["vermilion"], ls="--", lw=1.7, marker="o", ms=2.6, markevery=max(1, len(x_s)//12), label="GeoMSFNO")
            ax.set_ylabel(r"$C_p$")
            ax.set_title(f"{surf} (RMSE = {rmse:.3f})", fontsize=8.8)
            ax.legend(loc="best", fontsize=7.5)
        ax_u.invert_yaxis()
        ax_l.set_xlabel(r"Normalized chord $x/c$")
        fig.suptitle(f"Surface $C_p$ — {case} ($U_\\infty$={speed:.1f} m/s, $\\alpha$={alpha:+.1f}$^\\circ$)", fontsize=9.5, fontweight="semibold")
        _save(fig, out)


# --------------------------------------------------------------------------- #
def plot_forces_scatter(df, out: Path):
    """气动力系数 CL/CD 预测 vs 真值散点（含 y=x 线）。df 需含 CL_true/pred, CD_true/pred。"""
    from viz.pub_style import pub_style
    with pub_style():
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), layout="constrained")
        for ax, key, col in zip(axes, ["CL", "CD"], [OKABE_ITO["blue"], OKABE_ITO["vermilion"]]):
            if f"{key}_true" not in df:
                continue
            tt = df[f"{key}_true"].values; pp = df[f"{key}_pred"].values
            ax.scatter(tt, pp, s=26, alpha=0.8, c=col, edgecolors="white", linewidths=0.45)
            lim = [min(tt.min(), pp.min()), max(tt.max(), pp.max())]
            ax.plot(lim, lim, "k--", lw=1.0, alpha=0.65)
            ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", "box")
            ax.set_xlabel(f"True ${key}$"); ax.set_ylabel(f"Predicted ${key}$")
            err = np.abs(tt - pp)
            ax.set_title(f"${key}$  (MAE = {np.mean(err):.4f})")
        _save(fig, out)

