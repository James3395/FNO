"""Regenerate and beautify key figures for publication-quality output.

Usage (from D:\\FNO_Airfoil):
    python scripts/beautify_paper_figures.py

Outputs 600 DPI PNG + vector PDF into both:
    - paper/figure/
    - paper/Submission_TeX/figure/

Generated / upgraded figures:
    1. fig_zeroshot_256.{png,pdf}  — New Fig. 12b (9-case 128->256 zero-shot super-resolution)
    2. figure20.{png,pdf}          — Upgraded Fig. 18 (Accuracy-cost plane across all 30 variants)
    3. figure4_combined.{png,pdf}  — Upgraded Fig. 4 (50-epoch training & validation curves, if log present)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.pub_style import OKABE_ITO, add_panel_label, pub_style, save_pub_figure

MD_FIG_DIR = ROOT / "paper" / "figure"
TEX_FIG_DIR = ROOT / "paper" / "Submission_TeX" / "figure"


def _stems(md_name: str, tex_name: str | None = None):
    """Return output stems matching the exact figure filenames used by Markdown and LaTeX."""
    return [MD_FIG_DIR / md_name, TEX_FIG_DIR / (tex_name or md_name)]


# --------------------------------------------------------------------------- #
# 1. New Figure 12b: Zero-shot 128->256 super-resolution (9 fine-grid cases)
# --------------------------------------------------------------------------- #
def build_fig_zeroshot_256() -> None:
    base = ROOT / "results" / "result2" / "E_R4_3_zeroshot_256"
    csv_path = base / "zeroshot_256_per_case.csv"
    sum_path = base / "zeroshot_256_summary.json"
    if not csv_path.exists() or not sum_path.exists():
        print(f"[skip] Missing E_R4_3 data at {base}")
        return

    df = pd.read_csv(csv_path)
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    df = df.sort_values("p_centered", ascending=True).reset_index(drop=True)
    case_labels = [c.replace("_", " ") for c in df["file"]]
    y = np.arange(len(df))

    native_u = summary["native_128_median"]["u"]
    native_pc = summary["native_128_median"]["p_centered"]
    zs256_u = summary["median"]["u"]
    zs256_pc = summary["median"]["p_centered"]
    zs64_u = summary["zero_shot_64_median_reference"]["u"]
    zs64_pc = summary["zero_shot_64_median_reference"]["p_centered"]

    with pub_style():
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2,
            figsize=(7.6, 3.55),
            gridspec_kw={"width_ratios": [1.02, 1.56]},
            layout="constrained",
        )

        regimes = [
            "Native\n128×128\n(9 cases)",
            "Zero-shot\n256×256\n(3-seed ens.)",
            "Zero-shot\n64×64\n(90 cases)",
        ]
        x = np.arange(len(regimes))
        w = 0.34
        u_vals = [native_u, zs256_u, zs64_u]
        pc_vals = [native_pc, zs256_pc, zs64_pc]

        bars_u = ax_a.bar(
            x - w / 2, u_vals, width=w,
            color=OKABE_ITO["blue"], edgecolor="#1A1A1A", linewidth=0.6,
            label=r"Velocity $u$ (median)",
        )
        bars_pc = ax_a.bar(
            x + w / 2, pc_vals, width=w,
            color=OKABE_ITO["vermilion"], edgecolor="#1A1A1A", linewidth=0.6,
            hatch="///", alpha=0.92,
            label=r"Centred $p^c$ (median)",
        )
        for bars in (bars_u, bars_pc):
            for b in bars:
                h = b.get_height()
                ax_a.text(
                    b.get_x() + b.get_width() / 2, h + 0.006,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7.3, color="#1A1A1A",
                )

        ax_a.annotate(
            "vs. native:\n1.71× ($u$), 1.42× ($p^c$)",
            xy=(1.0 + w / 2, zs256_pc + 0.016),
            xytext=(0.95, 0.212),
            ha="center", va="bottom", fontsize=7.0, color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F6F8FA", ec="#C0C7CE", lw=0.6),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75),
        )

        ax_a.set_xticks(x)
        ax_a.set_xticklabels(regimes, fontsize=7.8)
        ax_a.set_ylabel(r"Median relative $L_2$ error")
        ax_a.set_ylim(0, 0.325)
        ax_a.set_title("Cross-resolution transfer", pad=7)
        ax_a.legend(loc="upper left", fontsize=7.3, handlelength=1.4)
        add_panel_label(ax_a, "(a)", x=-0.18, y=1.08)

        ax_b.hlines(y, 0, df["p_centered"], color="#D0D7DE", lw=1.1, zorder=1)
        ax_b.scatter(
            df["u"], y,
            marker="o", s=34, color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.5,
            zorder=3, label=r"$u$ rel. $L_2$",
        )
        ax_b.scatter(
            df["v"], y,
            marker="^", s=36, color=OKABE_ITO["green"], edgecolor="white", linewidth=0.5,
            zorder=3, label=r"$v$ rel. $L_2$",
        )
        ax_b.scatter(
            df["p_centered"], y,
            marker="s", s=36, color=OKABE_ITO["vermilion"], edgecolor="white", linewidth=0.5,
            zorder=4, label=r"$p^c$ rel. $L_2$",
        )

        ax_b.axvline(zs256_pc, color=OKABE_ITO["vermilion"], ls=":", lw=1.0, alpha=0.8)
        ax_b.text(
            zs256_pc + 0.008, 0.05, f"med $p^c$={zs256_pc:.3f}",
            fontsize=7.1, color=OKABE_ITO["vermilion"], va="bottom",
        )

        ax_b.text(0.595, 8.62, r"$r_p$", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="#333333")
        for yi, row in df.iterrows():
            r_val = row["pattern_corr"]
            txt_col = OKABE_ITO["vermilion"] if r_val < 0.95 else "#333333"
            ax_b.text(
                0.595, yi, f"{r_val:.3f}",
                va="center", ha="right", fontsize=7.2, color=txt_col,
                fontweight="semibold" if r_val < 0.95 else "normal",
            )

        ax_b.set_yticks(y)
        ax_b.set_yticklabels(case_labels, fontsize=7.5)
        ax_b.set_xlabel(r"Relative $L_2$ error on $256\times256$ OpenFOAM reference")
        ax_b.set_xlim(0, 0.615)
        ax_b.set_ylim(-0.6, 8.9)
        ax_b.set_title(r"Per-case $128\to256$ errors ($n=9$)", pad=7)
        ax_b.legend(loc="center right", bbox_to_anchor=(0.86, 0.25), fontsize=7.3)
        add_panel_label(ax_b, "(b)", x=-0.30, y=1.08)

        save_pub_figure(fig, _stems("fig_zeroshot_256", "figure13"), formats=("png", "pdf"), dpi=600)
        print("[ok] Saved fig_zeroshot_256 (MD) / figure13 (TeX).{png,pdf}")


# --------------------------------------------------------------------------- #
# 2. Upgraded Figure 18 (figure20): Accuracy-cost plane (raw + centred)
# --------------------------------------------------------------------------- #
def _classify_variant(name: str) -> str:
    if name.startswith("seed") and name.endswith("_full"):
        return "GeoMSFNO (full, 3 seeds)"
    if name in ("pure_fno", "fno_capmatch", "unet", "mlp"):
        return "Baselines (FNO / U-Net / MLP)"
    if name.startswith("fusion_") or name == "single_high":
        return "Fusion & single-cutoff controls"
    if name.startswith("wo_multiscale"):
        return "Bank-less (wo_multiscale, 6 seeds)"
    if name.startswith("p_center") or name == "p_over_q":
        return "Gauge-fixed / normalized targets"
    return "Other ablations & branch removals"


def build_fig_accuracy_cost() -> None:
    csv_path = ROOT / "results" / "variants" / "variant_summary.csv"
    if not csv_path.exists():
        print(f"[skip] Missing {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df["mean_centered_3f"] = (df["p_centered"] + df["u"] + df["v"]) / 3.0
    df["group"] = df["variant"].map(_classify_variant)

    style_map = {
        "GeoMSFNO (full, 3 seeds)":          (OKABE_ITO["vermilion"], "*", 115, 6),
        "Baselines (FNO / U-Net / MLP)":     (OKABE_ITO["black"],     "D",  42, 5),
        "Fusion & single-cutoff controls":   (OKABE_ITO["blue"],      "s",  40, 4),
        "Bank-less (wo_multiscale, 6 seeds)": (OKABE_ITO["green"],    "^",  46, 5),
        "Gauge-fixed / normalized targets":  (OKABE_ITO["purple"],    "P",  48, 4),
        "Other ablations & branch removals": (OKABE_ITO["grey"],      "o",  32, 3),
    }

    ann_a = {
        "mlp":              ("MLP",                 (0.32, 0.420), "left"),
        "unet":             ("U-Net",               (3.6,  0.275), "right"),
        "pure_fno":         ("Pure FNO",            (12.0, 0.305), "center"),
        "fno_capmatch":     ("FNO (cap-match)",     (73.7, 0.285), "center"),
        "seed0_full":       ("GeoMSFNO\n(3 seeds)", (9.5,  0.145), "right"),
        "wo_multiscale_s2": ("wo_multiscale\n(6 seeds)", (3.5, 0.105), "center"),
        "p_center":         ("p_center",            (18.0, 0.068), "right"),
    }
    ann_b = {
        "mlp":              ("MLP",                 (0.32, 0.258), "left"),
        "unet":             ("U-Net",               (3.8,  0.148), "right"),
        "pure_fno":         ("Pure FNO",            (16.0, 0.140), "center"),
        "fno_capmatch":     ("FNO (cap-match)",     (73.7, 0.148), "center"),
        "seed0_full":       ("GeoMSFNO\n(3 seeds)", (48.0, 0.115), "center"),
        "wo_multiscale_s2": ("wo_multiscale\n(6 seeds)", (4.2, 0.065), "center"),
        "p_center":         ("p_center",            (34.0, 0.060), "center"),
    }

    with pub_style():
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(7.6, 3.7), sharex=True, layout="constrained"
        )

        for ax, col, ylabel, panel_lbl, title, ann_map in [
            (ax1, "overall", "Raw overall relative $L_2$ error", "(a)", "Raw 3-field error vs. parameters", ann_a),
            (ax2, "mean_centered_3f", "Gauge-centred 3-field mean $L_2$", "(b)", "Gauge-centred error vs. parameters", ann_b),
        ]:
            for grp, (color, marker, size, z) in style_map.items():
                sub = df[df["group"] == grp]
                if sub.empty:
                    continue
                ax.scatter(
                    sub["params_M"], sub[col],
                    c=color, marker=marker, s=size, alpha=0.92,
                    edgecolors="white", linewidths=0.55, zorder=z, label=grp,
                )

            for var, (txt, (tx, ty), ha) in ann_map.items():
                row = df[df["variant"] == var]
                if row.empty:
                    continue
                px = float(row["params_M"].iloc[0])
                py = float(row[col].iloc[0])
                ax.annotate(
                    txt, xy=(px, py), xytext=(tx, ty),
                    textcoords="data", ha=ha, va="center", fontsize=7.0, color="#1A1A1A",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65, shrinkA=2, shrinkB=4),
                )

            ax.set_xscale("log")
            ax.set_xlim(0.12, 160)
            ax.set_xlabel("Parameters (millions, log scale)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=6)
            add_panel_label(ax, panel_lbl, x=-0.16, y=1.08)

        ax1.set_ylim(0.04, 0.46)
        ax2.set_ylim(0.045, 0.285)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="outside lower center", ncol=3, frameon=True, fontsize=7.5,
        )

        save_pub_figure(fig, _stems("figure20", "figure19"), formats=("png", "pdf"), dpi=600)
        print("[ok] Saved figure20 (MD) / figure18 (TeX).{png,pdf}")


# --------------------------------------------------------------------------- #
# 3. Upgraded Figure 4: 50-epoch training & validation curves
# --------------------------------------------------------------------------- #
def build_fig4_training() -> None:
    log_candidates = [
        ROOT / "results" / "variants" / "seed0_full" / "train.log",
        ROOT / "results" / "variants" / "logs" / "seed0_full_train.log",
        ROOT / "results" / "variant" / "logs" / "seed0_full_train.log",
    ]
    log_path = next((p for p in log_candidates if p.exists()), None)
    if log_path is None:
        print("[skip] seed0_full train.log not found; keeping existing Fig. 4")
        return

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(
        r"Epoch\s+(\d+)(?:/\d+)?.*?train(?:_loss)?[=:\s]+([0-9.eE+-]+).*?val(?:_rel_l2|_l2)?[=:\s]+([0-9.eE+-]+)",
        re.IGNORECASE,
    )
    rows = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in pat.finditer(text)]
    if not rows:
        print(f"[skip] Could not parse epoch rows from {log_path}")
        return

    epochs = np.array([r[0] for r in rows])
    tr_loss = np.array([r[1] for r in rows])
    val_l2 = np.array([r[2] for r in rows])
    best_i = int(np.argmin(val_l2))

    with pub_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")

        ax1.plot(epochs, tr_loss, color=OKABE_ITO["blue"], lw=1.8, marker="o", ms=2.8, markevery=5, label="Composite training loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Training loss (linear scale)")
        ax1.set_title("Training loss decay (50 epochs)")
        ax1.legend(loc="upper right")
        add_panel_label(ax1, "(a)", x=-0.16, y=1.08)

        ax2.axvspan(epochs[best_i], epochs[-1], color=OKABE_ITO["lightgrey"], alpha=0.35, label="Plateau (epochs 6–50)")
        ax2.plot(epochs, val_l2, color=OKABE_ITO["vermilion"], lw=1.8, marker="s", ms=2.8, markevery=5, label=r"Val. relative $L_2$")
        ax2.scatter([epochs[best_i]], [val_l2[best_i]], s=65, color=OKABE_ITO["black"], zorder=5)
        ax2.annotate(
            f"Best: epoch {epochs[best_i]}\n({val_l2[best_i]:.3f})",
            xy=(epochs[best_i], val_l2[best_i]),
            xytext=(epochs[best_i] + 8, val_l2[best_i] + 0.014),
            fontsize=7.8, fontweight="semibold", color="#111111",
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
        )
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel(r"Validation relative $L_2$")
        ax2.set_title("Airfoil-disjoint validation saturation")
        ax2.legend(loc="upper right")
        add_panel_label(ax2, "(b)", x=-0.16, y=1.08)

        save_pub_figure(fig, _stems("figure4_combined"), formats=("png", "pdf"), dpi=600)
        print("[ok] Saved figure4_combined.{png,pdf}")


# --------------------------------------------------------------------------- #
# 4. Upgraded Figure 7 (figure8): Per-sample error CDF
# --------------------------------------------------------------------------- #
def build_fig7_cdf() -> None:
    csv_path = ROOT / "results" / "variants" / "seed0_full" / "per_sample_metrics.csv"
    if not csv_path.exists():
        print(f"[skip] Missing {csv_path}")
        return
    df = pd.read_csv(csv_path)
    series = [
        (r"Velocity $u$",             df["rel_l2_u"].values,          OKABE_ITO["blue"],      "-"),
        (r"Velocity $v$",             df["rel_l2_v"].values,          OKABE_ITO["green"],     "--"),
        (r"Pressure $p^c$ (centred)", df["rel_l2_p_centered"].values, OKABE_ITO["vermilion"], "-."),
        (r"Pressure $p$ (raw)",       df["rel_l2_p"].values,          OKABE_ITO["purple"],    ":"),
    ]
    with pub_style():
        fig, ax = plt.subplots(figsize=(5.8, 3.6), layout="constrained")
        for label, vals, col, ls in series:
            xs = np.sort(np.asarray(vals, dtype=float))
            ys = np.arange(1, len(xs) + 1) / len(xs)
            ax.plot(xs, ys, color=col, ls=ls, lw=1.9,
                    label=f"{label} (med={np.median(xs):.3f}, P95={np.percentile(xs, 95):.3f})")
        ax.axvline(0.10, color="#666666", ls=":", lw=1.0, alpha=0.85)
        ax.text(0.11, 0.06, "0.10", fontsize=7.6, color="#555555")
        ax.set_xlabel(r"Per-sample relative $L_2$ error ($n=90$)")
        ax.set_ylabel("Cumulative fraction")
        ax.set_xlim(0, min(1.5, float(np.percentile(df["rel_l2_p"].values, 98)) * 1.05))
        ax.set_ylim(0, 1.02)
        ax.set_title("Cumulative Distribution of Test-Set Relative $L_2$ Errors")
        ax.legend(loc="lower right", fontsize=7.5)
        save_pub_figure(fig, _stems("figure8", "figure7"), formats=("png", "pdf"), dpi=600)
        print("[ok] Saved figure8 (MD) / figure7 (TeX).{png,pdf} (Fig. 7 CDF)")


# --------------------------------------------------------------------------- #
# 5. Upgraded Figure 8 (figure9), Figure 12 (figure14), Figure 13 (figure15)
#    from results/export/test_fields.npz
# --------------------------------------------------------------------------- #
def _extract_cp_curves(p_true: np.ndarray, p_pred: np.ndarray, mask: np.ndarray, speed: float):
    from scipy.ndimage import distance_transform_edt, map_coordinates
    solid = mask > 0.5
    sdf = (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)
    # Draw the contour on a dedicated throw-away figure so that closing it never
    # affects the figure under construction.
    tmp_fig, tmp_ax = plt.subplots()
    cs = tmp_ax.contour(sdf, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(tmp_fig)
    v = np.asarray(max(segs, key=len))
    q = 0.5 * (speed ** 2) + 1e-12
    p_inf_t = float(p_true[sdf > 10].mean()) if (sdf > 10).any() else float(p_true[~solid].mean())
    p_inf_p = float(p_pred[sdf > 10].mean()) if (sdf > 10).any() else float(p_pred[~solid].mean())
    xmin, ymin = v.min(axis=0); xmax, ymax = v.max(axis=0)
    if (ymax - ymin) >= (xmax - xmin):
        chord, side = v[:, 1], v[:, 0]
    else:
        chord, side = v[:, 0], v[:, 1]
    xc = (chord - chord.min()) / max(chord.max() - chord.min(), 1e-9)
    le, te = int(np.argmin(chord)), int(np.argmax(chord))
    i0, i1 = sorted([le, te])
    arcA = np.arange(i0, i1 + 1)
    arcB = np.concatenate([np.arange(i1, len(v)), np.arange(0, i0 + 1)])
    if side[arcA].mean() > side[arcB].mean():
        arcA, arcB = arcB, arcA
    cp_t = (map_coordinates(p_true, [v[:, 1], v[:, 0]], order=1, mode="nearest") - p_inf_t) / q
    cp_p = (map_coordinates(p_pred, [v[:, 1], v[:, 0]], order=1, mode="nearest") - p_inf_p) / q
    ou, ol = np.argsort(xc[arcA]), np.argsort(xc[arcB])
    return (xc[arcA][ou], cp_t[arcA][ou], cp_p[arcA][ou]), (xc[arcB][ol], cp_t[arcB][ol], cp_p[arcB][ol])


def build_field_and_cp_figures() -> None:
    npz_path = ROOT / "results" / "export" / "test_fields.npz"
    meta_path = ROOT / "results" / "export" / "test_meta.csv"
    if not npz_path.exists():
        print(f"[skip] Missing {npz_path} (pull Git LFS if needed to regenerate Fig. 8/12/13)")
        return
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception as exc:
        print(f"[skip] Could not load {npz_path} (check Git LFS pointer): {exc}")
        return

    ref = data["ref"]          # (90, 3, 128, 128)
    pred = data["pred"][0]     # seed_0: (90, 3, 128, 128)
    masks = data["mask"]       # (90, 128, 128)
    meta_df = pd.read_csv(meta_path) if meta_path.exists() else None
    files = list(meta_df["file"]) if meta_df is not None else [str(f) for f in data.get("files", range(len(ref)))]

    # --- Figure 8 (figure9 MD / figure8 TeX): Spatial maps of mean and max prediction error ---
    from viz.plots import plot_spatial_error_maps, plot_divergence_map
    for stem in _stems("figure9", "figure8"):
        plot_spatial_error_maps(ref, pred, masks, stem.with_suffix(".png"), center_pressure=False)
    print("[ok] Saved figure9 (MD) / figure8 (TeX).{png,pdf} (Fig. 8 spatial error maps)")

    # --- Figure 12 (figure14): 2x2 Surface Cp (e221_1045_-35 & ah94156_3092_1121) ---
    target_cases = ["e221_1045_-35", "ah94156_3092_1121"]
    idxs = [files.index(c) for c in target_cases if c in files]
    if len(idxs) == 2 and meta_df is not None:
        with pub_style():
            fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9), sharex=True, layout="constrained")
            panel_ids = [["(a)", "(b)"], ["(c)", "(d)"]]
            for col_i, idx in enumerate(idxs):
                row = meta_df.iloc[idx]
                speed = float(row["speed"]); alpha = float(row["alpha_deg"]); cname = str(row["file"])
                upper, lower = _extract_cp_curves(ref[idx, 0], pred[idx, 0], masks[idx], speed)
                ymin = min(upper[1].min(), upper[2].min(), lower[1].min(), lower[2].min()) - 0.15
                ymax = max(upper[1].max(), upper[2].max(), lower[1].max(), lower[2].max()) + 0.15
                for row_i, (surf_lbl, (xs, yt, yp)) in enumerate([("Upper surface", upper), ("Lower surface", lower)]):
                    ax = axes[row_i, col_i]
                    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
                    ax.axhline(0.0, color="#CCCCCC", lw=0.7, ls=":")
                    ax.plot(xs, yt, color="#5A5A5A", ls="-", lw=1.9, label="Reference (CFD)")
                    ax.plot(xs, yp, color=OKABE_ITO["vermilion"], ls="--", lw=1.7,
                            marker="o", ms=2.4, markevery=max(1, len(xs)//12), label="GeoMSFNO")
                    ax.set_ylim(ymax, ymin)  # inverted Cp axis (suction upward)
                    ax.set_title(
                        f"{cname.split('_')[0]} "
                        f"($U_\\infty$={speed:.1f} m/s, $\\alpha$={alpha:+.1f}$^\\circ$) — {surf_lbl}",
                        fontsize=8.0, pad=4,
                    )
                    ax.text(0.97, 0.08, f"RMSE = {rmse:.3f}", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=7.2, color="#333333",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#D0D7DE", lw=0.6))
                    if col_i == 0:
                        ax.set_ylabel(r"$C_p$")
                    if row_i == 1:
                        ax.set_xlabel(r"Normalized chord $x/c$")
                    if row_i == 0 and col_i == 0:
                        ax.legend(loc="lower left", fontsize=7.4)
                    add_panel_label(ax, panel_ids[row_i][col_i], x=-0.16, y=1.10)
            save_pub_figure(fig, _stems("figure14", "figure12"), formats=("png", "pdf"), dpi=600)
            print("[ok] Saved figure14 (MD) / figure12 (TeX).{png,pdf} (Fig. 12 surface Cp)")

    # --- Figure 13 (figure15 MD / figure13 TeX): Signed divergence residual map (representative case) ---
    rep_idx = files.index("ag09_2028_-174") if "ag09_2028_-174" in files else 0
    for stem in _stems("figure15", "figure14"):
        plot_divergence_map(
            ref[rep_idx, 1], ref[rep_idx, 2],
            pred[rep_idx, 1], pred[rep_idx, 2],
            masks[rep_idx], stem.with_suffix(".png"), case=files[rep_idx],
        )
    print("[ok] Saved figure15 (MD) / figure14 (TeX).{png,pdf} (Fig. 14 divergence residual map)")


if __name__ == "__main__":
    build_fig_zeroshot_256()
    build_fig_accuracy_cost()
    build_fig4_training()
    build_fig7_cdf()
    build_field_and_cp_figures()
    print("Done. All upgraded figures written to paper/figure/ and paper/Submission_TeX/figure/.")
