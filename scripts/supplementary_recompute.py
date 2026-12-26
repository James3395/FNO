"""补充分析复算：免 GPU 的本机复算（S1/S2/S3/S5/S6/S8）。

输入全部来自仓库已归档记录：
  results/E04/ranking.csv                 —— S1 四匹配工况筛选
  results/export/test_fields.npz          —— S2 统一散度算子
  results/variant/<v>/per_sample_metrics.csv —— S3/S5 逐样本指标
  results/E14/<v>_s1|s2/                  —— 补充种子
  results/export/reference_256_meta.csv   —— S6 128 vs 256 网格保真
  results/final_export_9/fine_cfd_convergence.csv —— S8 高攻角收敛

输出：results/supplementary_analysis/S1 ... S8 下的 CSV/JSON。
所有 bootstrap 固定 seed=0、10000 次，保证可复现。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "supplementary_analysis"
RNG = np.random.default_rng(0)
N_BOOT = 10000

VARIANT_DIR = RES / "variant"
E14_DIR = RES / "E14"


def boot_ci(delta: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    """逐样本 bootstrap 均值的 95% CI。"""
    n = len(delta)
    idx = RNG.integers(0, n, size=(n_boot, n))
    means = delta[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_boot_ci(values: np.ndarray, airfoils: np.ndarray,
                    n_boot: int = N_BOOT) -> tuple[float, float]:
    """按翼型整簇重采样的 bootstrap 均值 95% CI。"""
    clusters = pd.unique(airfoils)
    groups = {a: np.where(airfoils == a)[0] for a in clusters}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = RNG.choice(clusters, size=len(clusters), replace=True)
        idx = np.concatenate([groups[a] for a in pick])
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def icc_oneway(values: np.ndarray, groups: np.ndarray) -> float:
    """单因素随机效应 ICC(1) = (MSB-MSW)/(MSB+(k-1)MSW)，组大小相近时的近似口径。"""
    df = pd.DataFrame({"v": values, "g": groups})
    means = df.groupby("g").v.mean()
    counts = df.groupby("g").v.size()
    grand = df.v.mean()
    ss_b = float((counts * (means - grand) ** 2).sum())
    ss_w = float(((df.v - df.g.map(means)) ** 2).sum())
    k = len(means)
    n = len(df)
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (n - k)
    k0 = (n - (counts ** 2).sum() / n) / (k - 1)
    denom = ms_b + (k0 - 1) * ms_w
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    return float((ms_b - ms_w) / denom)


def load_psm(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["gi_overall"] = df[["rel_l2_p_centered", "rel_l2_u", "rel_l2_v"]].mean(axis=1)
    df["raw_overall"] = df[["rel_l2_p", "rel_l2_u", "rel_l2_v"]].mean(axis=1)
    return df


# --------------------------------------------------------------------------- #
# S1：四匹配工况筛选指标溯源与三种分母
# --------------------------------------------------------------------------- #
def s1_ranking() -> dict:
    d = pd.read_csv(RES / "E04" / "ranking.csv")
    out_dir = OUT / "S1"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_cond = []
    for (ux, uy), g in d.groupby(["Ux", "Uy"]):
        rho, _ = spearmanr(g.CL_pred, g.CL_ref)
        per_cond.append({"Ux": ux, "Uy": uy, "n": len(g), "spearman": float(rho)})
    pc = pd.DataFrame(per_cond)
    pc.to_csv(out_dir / "spearman_per_condition.csv", index=False)

    # 分母 A：逐样本 |Δrank|>2 的样本占比（论文 10.8%）
    sample_rate = float((d.rank_pred - d.rank_ref).abs().gt(2).mean())
    n_hit = int((d.rank_pred - d.rank_ref).abs().gt(2).sum())

    # 分母 B：全部两两配对的误排率
    inv = tot = 0
    far_bad = far_tot = 0
    adjacent = []
    for _, g in d.groupby(["Ux", "Uy"]):
        rp = g.rank_pred.to_numpy()
        rr = g.rank_ref.to_numpy()
        cl = g.CL_ref.to_numpy()
        n = len(g)
        for i in range(n):
            for j in range(i + 1, n):
                tot += 1
                if (rp[i] - rp[j]) * (rr[i] - rr[j]) < 0:
                    inv += 1
                if abs(rr[i] - rr[j]) > 2:
                    far_tot += 1
                    if abs(rp[i] - rp[j]) > 2:
                        far_bad += 1
                if abs(rr[i] - rr[j]) == 1:
                    adjacent.append(abs(rp[i] - rp[j]))

    # 相邻名次的 CL 间隔（按参考排名的名次距离配对，取成对 |ΔCL|）
    gap_rows = []
    for _, g in d.groupby(["Ux", "Uy"]):
        g = g.sort_values("rank_ref").reset_index(drop=True)
        rr = g.rank_ref.to_numpy()
        cl = g.CL_ref.to_numpy()
        n = len(g)
        for i in range(n):
            for j in range(i + 1, n):
                k = abs(rr[i] - rr[j])
                if k in (1, 2, 3):
                    gap_rows.append({"rank_gap": int(k), "abs_dCL": abs(cl[i] - cl[j])})
    gap_df = pd.DataFrame(gap_rows).groupby("rank_gap").abs_dCL.mean().reset_index()
    gap_df.columns = ["rank_gap", "mean_abs_dCL"]
    gap_df.to_csv(out_dir / "rank_gap_cl.csv", index=False)

    # top-3 选择损失的几种候选定义（核对归档的 0.1488）
    losses = {"best_minus_worst_in_pred_top3": [], "best_minus_mean_in_pred_top3": [],
              "mean_regret_pred_top3": [], "pred_error_on_ref_top3": []}
    for _, g in d.groupby(["Ux", "Uy"]):
        top_pred = g.nlargest(3, "CL_pred")
        top_ref = g.nlargest(3, "CL_ref")
        best = g.CL_ref.max()
        losses["best_minus_worst_in_pred_top3"].append(best - top_pred.CL_ref.min())
        losses["best_minus_mean_in_pred_top3"].append(best - top_pred.CL_ref.mean())
        losses["mean_regret_pred_top3"].append((best - top_pred.CL_ref).mean())
        losses["pred_error_on_ref_top3"].append((top_ref.CL_ref - top_ref.CL_pred).abs().mean())
    top3 = {k: float(np.mean(v)) for k, v in losses.items()}

    summary = {
        "n_rows": int(len(d)),
        "n_conditions": int(pc.shape[0]),
        "spearman_mean": float(pc.spearman.mean()),
        "spearman_sd": float(pc.spearman.std(ddof=1)),
        "spearman_min": float(pc.spearman.min()),
        "spearman_max": float(pc.spearman.max()),
        "misrank_sample_rate__abs_drank_gt2": sample_rate,
        "misrank_sample_hits": f"{n_hit}/{len(d)}",
        "pairwise_inversion_rate": inv / tot,
        "far_pair_conditional_rate__ref_gap_gt2_and_pred_gap_gt2": far_bad / far_tot,
        "adjacent_rank_mean_abs_drank_pred": float(np.mean(adjacent)),
        "adjacent_rank_frac_drank_pred_gt2": float(np.mean(np.array(adjacent) > 2)),
        "top3_candidate_definitions": top3,
        "archived_top3_selection_loss": 0.1488,
        "archived_summary": json.loads((RES / "E04" / "ranking_summary.json").read_text(encoding="utf-8")),
        "provenance_note": "results/E04/ranking.csv 的生成脚本不在仓库（scripts/ranking_eval.py 作用于 90 个真实测试工况，"
                           "与此处 4 个人为匹配工况不同）；CL_ref 来源无法从归档判定为求解器实算或插值。",
    }
    (out_dir / "s1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    d.to_csv(out_dir / "ranking_copy.csv", index=False)
    print("[S1] misrank=%.4f (%d/120), spearman=%.4f, top3候选=%s"
          % (sample_rate, n_hit, summary["spearman_mean"], {k: round(v, 4) for k, v in top3.items()}))
    return summary


# --------------------------------------------------------------------------- #
# S2：统一散度算子 + 翼型聚类 bootstrap + ICC
# --------------------------------------------------------------------------- #
def s2_divergence_and_cluster() -> dict:
    out_dir = OUT / "S2"
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(RES / "export" / "test_fields.npz")
    pred, ref, mask = z["pred"][0], z["ref"], z["mask"]   # seed0 full
    bins = [(0, 5), (5, 10), (10, 16), (16, 24), (24, 32), (32, 40)]

    def div(u, v):
        H, W = u.shape
        dx, dy = 2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)
        return ((u[:, 1:] - u[:, :-1]) / dx)[:-1, :] + \
               ((v[1:, :] - v[:-1, :]) / dy)[:, :-1]

    rows = []
    pooled = {t: {"all": [], "near": [], "bulk": []} for t in ("ref", "pred")}
    for i in range(mask.shape[0]):
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~(mask[i] > 0.5))[:-1, :-1]
        fluid = mask[i][:-1, :-1] < 0.5
        near = fluid & (dist <= 5)
        bulk = fluid & (dist > 5)
        for tag, fld in (("ref", ref[i]), ("pred", pred[i])):
            dv = np.abs(div(fld[1], fld[2]))
            pooled[tag]["all"].append(dv[fluid].mean())
            pooled[tag]["near"].append(dv[near].mean())
            pooled[tag]["bulk"].append(dv[bulk].mean())
            for lo, hi in bins:
                sel = fluid & (dist >= lo) & (dist < hi)
                rows.append({"sample": str(z["files"][i]), "variant": tag,
                             "bin": f"{lo}-{hi}", "mean_abs_div": float(dv[sel].mean()) if sel.any() else np.nan})
    prof = pd.DataFrame(rows).groupby(["bin", "variant"]).mean_abs_div.mean().unstack()
    prof["ratio"] = prof.pred / prof.ref
    prof.to_csv(out_dir / "fig14a_unified_profile.csv")

    table4 = {t: {k: float(np.mean(v)) for k, v in pooled[t].items()} for t in pooled}
    (out_dir / "table4_reproduced.json").write_text(json.dumps(table4, indent=2), encoding="utf-8")

    # 翼型聚类 bootstrap：seed0 full vs 关键对照
    full = load_psm(VARIANT_DIR / "seed0_full" / "per_sample_metrics.csv").set_index("file")
    comparisons = ["fusion_coord", "wo_multiscale", "fno_capmatch", "pure_fno",
                   "fusion_uniform", "fusion_global", "single_high", "wo_local_bypass",
                   "wo_film", "wo_sdf", "wo_grad_loss", "wo_nearwall", "wo_cont_loss",
                   "branch_no12", "branch_no24", "branch_no48"]
    recs = []
    for name in comparisons:
        p = VARIANT_DIR / name / "per_sample_metrics.csv"
        if not p.exists():
            continue
        ctl = load_psm(p).set_index("file")
        common = full.index.intersection(ctl.index)
        air = full.loc[common, "airfoil"].to_numpy()
        for metric in ["rel_l2_p_centered", "gi_overall"]:
            d = (full.loc[common, metric] - ctl.loc[common, metric]).to_numpy()
            lo_s, hi_s = boot_ci(d)
            lo_a, hi_a = cluster_boot_ci(d, air)
            recs.append({"control": name, "metric": metric, "n": len(d),
                         "delta": float(d.mean()),
                         "sample_ci_lo": lo_s, "sample_ci_hi": hi_s,
                         "airfoil_ci_lo": lo_a, "airfoil_ci_hi": hi_a,
                         "icc": icc_oneway(d, air)})
    ci = pd.DataFrame(recs)
    ci.to_csv(out_dir / "bootstrap_sample_vs_airfoil.csv", index=False)

    # 两个主指标的 ICC（full 自身的误差按翼型分组）
    icc = {m: icc_oneway(full[m].to_numpy(), full.airfoil.to_numpy())
           for m in ["rel_l2_p_centered", "gi_overall", "rel_l2_u", "rel_l2_v"]}
    (out_dir / "icc_by_airfoil.json").write_text(json.dumps(icc, indent=2), encoding="utf-8")
    print("[S2] Table4 ref=%.2f/%.2f/%.2f pred=%.2f/%.2f/%.2f; 聚类CI %d 行; ICC=%s"
          % (table4["ref"]["all"], table4["ref"]["near"], table4["ref"]["bulk"],
             table4["pred"]["all"], table4["pred"]["near"], table4["pred"]["bulk"],
             len(ci), {k: round(v, 3) for k, v in icc.items()}))
    return {"table4": table4, "icc": icc}


# --------------------------------------------------------------------------- #
# S3：全部变体的规范不变口径总表 + 配对检验
# --------------------------------------------------------------------------- #
def s3_gauge_table() -> pd.DataFrame:
    out_dir = OUT / "S3"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    dirs = sorted([p for p in VARIANT_DIR.iterdir() if p.is_dir() and (p / "per_sample_metrics.csv").exists()])
    dirs += sorted([p for p in E14_DIR.glob("*") if p.is_dir() and (p / "per_sample_metrics.csv").exists()])
    for d in dirs:
        f = d / "per_sample_metrics.csv"
        df = load_psm(f)
        mj = d / "metrics.json"
        npar = np.nan
        if mj.exists():
            try:
                npar = json.loads(mj.read_text(encoding="utf-8")).get("n_params", np.nan) / 1e6
            except Exception:
                pass
        rows.append({"variant": d.name, "params_M": npar, "n_samples": len(df),
                     "p_raw": df.rel_l2_p.mean(), "p_centered": df.rel_l2_p_centered.mean(),
                     "u": df.rel_l2_u.mean(), "v": df.rel_l2_v.mean(),
                     "gi_overall": df.gi_overall.mean(), "raw_overall": df.raw_overall.mean()})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "gauge_invariant_full_table.csv", index=False)

    # 三种子聚合：full / fusion_coord / fno_capmatch
    seed_groups = {
        "GeoMSFNO_full": [VARIANT_DIR / f"seed{s}_full" / "per_sample_metrics.csv" for s in (0, 1, 2)],
        "fusion_coord": [VARIANT_DIR / "fusion_coord" / "per_sample_metrics.csv"] +
                        [E14_DIR / f"fusion_coord_s{s}" / "per_sample_metrics.csv" for s in (1, 2)],
        "fno_capmatch": [VARIANT_DIR / "fno_capmatch" / "per_sample_metrics.csv"] +
                        [E14_DIR / f"fno_capmatch_s{s}" / "per_sample_metrics.csv" for s in (1, 2)],
    }
    srows = []
    for name, files in seed_groups.items():
        for s, f in enumerate(files):
            df = load_psm(f)
            srows.append({"family": name, "seed": s,
                          "p_centered": df.rel_l2_p_centered.mean(),
                          "gi_overall": df.gi_overall.mean(),
                          "raw_overall": df.raw_overall.mean()})
    seeds = pd.DataFrame(srows)
    seeds.to_csv(out_dir / "three_seed_families.csv", index=False)

    # full 与 fusion_coord / fno_capmatch 的逐种子配对 Δ（同种子、同样本）
    pair_seed_rows = []
    for fam, cfiles in [("fusion_coord", seed_groups["fusion_coord"]),
                        ("fno_capmatch", seed_groups["fno_capmatch"])]:
        for s in range(3):
            ff = load_psm(seed_groups["GeoMSFNO_full"][s]).set_index("file")
            cc = load_psm(cfiles[s]).set_index("file")
            common = ff.index.intersection(cc.index)
            for metric in ["rel_l2_p_centered", "gi_overall"]:
                dlt = (ff.loc[common, metric] - cc.loc[common, metric]).to_numpy()
                pair_seed_rows.append({"control": fam, "seed": s, "metric": metric,
                                       "delta": float(dlt.mean())})
    pd.DataFrame(pair_seed_rows).to_csv(out_dir / "three_seed_paired_deltas.csv", index=False)

    # seed0 full 对全部对照的配对 Δ/CI（gi 与 p_centered）
    full = load_psm(VARIANT_DIR / "seed0_full" / "per_sample_metrics.csv").set_index("file")
    pair_rows = []
    for r in rows:
        name = r["variant"]
        f = None
        for cand in [VARIANT_DIR / name / "per_sample_metrics.csv", E14_DIR / name / "per_sample_metrics.csv"]:
            if cand.exists():
                f = cand
                break
        if f is None or name == "seed0_full":
            continue
        ctl = load_psm(f).set_index("file")
        common = full.index.intersection(ctl.index)
        air = full.loc[common, "airfoil"].to_numpy()
        for metric in ["rel_l2_p_centered", "gi_overall"]:
            dlt = (full.loc[common, metric] - ctl.loc[common, metric]).to_numpy()
            ls, hs = boot_ci(dlt)
            la, ha = cluster_boot_ci(dlt, air)
            pair_rows.append({"control": name, "metric": metric, "delta_seed0": float(dlt.mean()),
                              "sample_ci": f"[{ls:+.4f},{hs:+.4f}]",
                              "airfoil_ci": f"[{la:+.4f},{ha:+.4f}]"})
    pd.DataFrame(pair_rows).to_csv(out_dir / "paired_delta_matrix.csv", index=False)
    print("[S3] 变体行=%d；三种子族=%d；配对行=%d" % (len(tab), len(seeds), len(pair_rows)))
    return tab


# --------------------------------------------------------------------------- #
# S5：区域指标矩阵 + 分支移除比值
# --------------------------------------------------------------------------- #
def s5_region_matrix() -> pd.DataFrame:
    out_dir = OUT / "S5"
    out_dir.mkdir(parents=True, exist_ok=True)
    region_cols = []
    for fld in ("p", "u", "v"):
        region_cols += [f"rel_l2_{fld}_near", f"rel_l2_{fld}_bulk",
                        f"rel_l2_{fld}_hf", f"rel_grad_{fld}"]
    rows = []
    for d in sorted(VARIANT_DIR.iterdir()):
        f = d / "per_sample_metrics.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        row = {"variant": d.name}
        for c in region_cols:
            row[c] = df[c].mean() if c in df.columns else np.nan
        rows.append(row)
    mat = pd.DataFrame(rows)
    mat.to_csv(out_dir / "region_metrics_matrix.csv", index=False)

    base = pd.read_csv(VARIANT_DIR / "seed0_full" / "per_sample_metrics.csv")
    br = []
    for name in ["branch_no12", "branch_no24", "branch_no48", "wo_multiscale"]:
        df = pd.read_csv(VARIANT_DIR / name / "per_sample_metrics.csv")
        row = {"variant": name}
        for c in ["rel_l2_p_near", "rel_l2_p_bulk", "rel_l2_p_hf", "rel_grad_p",
                  "rel_l2_u_hf", "rel_l2_v_hf"]:
            row[c + "_ratio_vs_full"] = df[c].mean() / base[c].mean()
        br.append(row)
    pd.DataFrame(br).to_csv(out_dir / "branch_removal_ratios.csv", index=False)
    print("[S5] 区域矩阵 %d 变体 × %d 指标；分支比值已输出" % (len(mat), len(region_cols)))
    return mat


# --------------------------------------------------------------------------- #
# S6：128 vs 256 网格保真度
# --------------------------------------------------------------------------- #
def s6_grid_fidelity() -> pd.DataFrame:
    out_dir = OUT / "S6"
    out_dir.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(RES / "export" / "reference_256_meta.csv")
    cols = ["file", "airfoil", "solid_fraction_native", "solid_fraction_fine", "solid_fraction_abs_diff",
            "p_native_node_rel_l2", "p_native_node_corr", "p_std_ratio",
            "u_native_node_rel_l2", "u_native_node_corr", "u_std_ratio",
            "v_native_node_rel_l2", "v_native_node_corr", "v_std_ratio"]
    have = [c for c in cols if c in m.columns]
    tab = m[have]
    tab.to_csv(out_dir / "grid_fidelity_128_vs_256.csv", index=False)
    summary = {
        "n_cases": int(len(m)),
        "solid_fraction_abs_diff_mean": float(m.solid_fraction_abs_diff.mean()),
        "solid_fraction_abs_diff_max": float(m.solid_fraction_abs_diff.max()),
        "p_node_rel_l2_range": [float(m.p_native_node_rel_l2.min()), float(m.p_native_node_rel_l2.max())],
        "u_node_rel_l2_range": [float(m.u_native_node_rel_l2.min()), float(m.u_native_node_rel_l2.max())],
        "v_node_rel_l2_range": [float(m.v_native_node_rel_l2.min()), float(m.v_native_node_rel_l2.max())],
        "node_corr_min": float(min(m.p_native_node_corr.min(), m.u_native_node_corr.min(), m.v_native_node_corr.min())),
        "std_ratio_mean": {"p": float(m.p_std_ratio.mean()), "u": float(m.u_std_ratio.mean()), "v": float(m.v_std_ratio.mean())},
    }
    (out_dir / "s6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[S6] 固体差 max=%.2e；p 节点误差 %.4f–%.4f；corr_min=%.6f"
          % (summary["solid_fraction_abs_diff_max"], summary["p_node_rel_l2_range"][0],
             summary["p_node_rel_l2_range"][1], summary["node_corr_min"]))
    return tab


# --------------------------------------------------------------------------- #
# S8：高攻角算例的收敛证据
# --------------------------------------------------------------------------- #
def s8_convergence() -> dict:
    out_dir = OUT / "S8"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = RES / "final_export_9" / "fine_cfd_convergence.csv"
    d = pd.read_csv(f)

    def alpha_of(stem: str) -> float:
        parts = stem.split("_")
        nums = []
        for p in parts[1:]:
            try:
                nums.append(float(p))
            except ValueError:
                pass
        if len(nums) >= 2:
            ux, uy = nums[-2] / 100.0, nums[-1] / 100.0
            return math.degrees(math.atan2(uy, ux))
        return float("nan")

    last = d.sort_values("iteration").groupby("file").tail(1).copy()
    last["alpha_deg"] = last.file.map(alpha_of)
    last["abs_alpha"] = last.alpha_deg.abs()
    last.to_csv(out_dir / "final_iteration_per_case.csv", index=False)
    hi = last[last.abs_alpha > 15]
    summary = {
        "n_cases": int(last.file.nunique()),
        "high_aoa_cases_gt15": int(len(hi)),
        "high_aoa_files": hi.file.tolist(),
        "high_aoa_final_residual_median": {
            c: float(hi[c].median()) for c in ["Ux_residual", "Uy_residual", "p_residual", "continuity"]
        },
        "all_final_residual_median": {
            c: float(last[c].median()) for c in ["Ux_residual", "Uy_residual", "p_residual", "continuity"]
        },
        "note": "稳态求解器残差收敛不等于物理流动稳态；此处仅提供归档的收敛证据。",
    }
    (out_dir / "s8_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[S8] 高攻角算例 %d 个：%s" % (len(hi), hi.file.tolist()))
    return summary


# --------------------------------------------------------------------------- #
# S4 最终版：wo_multiscale 六种子（s0 主实验 + s1..s5 补充）对 full 三种子
# --------------------------------------------------------------------------- #
def s4_six_seed() -> dict:
    """六种子 bank-less 对照的最终配对/等效性分析。

    配对口径（与论文 §4.7 的逐种子配对约定一致）：
      * 逐样本按 ``file`` 精确配对（全部 run 使用相同的 90 个 held-out 算例）；
      * 种子索引配对：``seed{s}_full`` ↔ ``wo_multiscale_s{s}``，s=0,1,2；
      * s=3,4,5 只有 bank-less 对照，进入六种子族分布与 Welch/TOST，不进入种子配对表。

    输出（results/supplementary_analysis/S4/）：
      s4_six_seed_seed_table.csv     9 个 run × 4 指标的种子级均值
      s4_six_seed_paired_deltas.csv  3 个配对种子 × 4 指标的 Δ 与样本/翼型聚类 CI，
                                     外加 seed-averaged per-file 行（seed=avg0-2）
      s4_six_seed_summary.json       族均值±SD、种子级 t CI、两种 TOST（δ=0.01）
    """
    from scipy import stats as st

    out_dir = OUT / "S4"
    abl = out_dir / "ablation"
    metrics = ["rel_l2_p_centered", "rel_l2_u", "rel_l2_v", "gi_overall"]

    runs = [("full", s, VARIANT_DIR / f"seed{s}_full" / "per_sample_metrics.csv")
            for s in (0, 1, 2)]
    w_paths = {
        0: VARIANT_DIR / "wo_multiscale" / "per_sample_metrics.csv",
        1: abl / "wo_multiscale_s1" / "per_sample_metrics.csv",
        2: abl / "wo_multiscale_s2" / "per_sample_metrics.csv",
        3: abl / "wo_multiscale_s3" / "per_sample_metrics.csv",
        4: abl / "wo_multiscale_s4" / "per_sample_metrics.csv",
        5: abl / "wo_multiscale_s5" / "per_sample_metrics.csv",
    }
    runs += [("wo_multiscale", s, p) for s, p in w_paths.items()]

    frames: dict[tuple[str, int], pd.DataFrame] = {}
    seed_rows = []
    for fam, s, p in runs:
        df = load_psm(p)
        frames[(fam, s)] = df.set_index("file")
        row = {"family": fam, "seed": s, "n_cases": int(len(df))}
        for m in metrics:
            row[m] = float(df[m].mean())
        seed_rows.append(row)
    seed_tab = pd.DataFrame(seed_rows)
    seed_tab.to_csv(out_dir / "s4_six_seed_seed_table.csv", index=False)

    pair_rows = []
    delta_by_seed: dict[str, list[float]] = {m: [] for m in metrics}
    for s in (0, 1, 2):
        fdf = frames[("full", s)]
        wdf = frames[("wo_multiscale", s)]
        common = fdf.index.intersection(wdf.index)
        air = fdf.loc[common, "airfoil"].to_numpy()
        for m in metrics:
            d = (fdf.loc[common, m] - wdf.loc[common, m]).to_numpy(float)
            lo, hi = boot_ci(d)
            cla, chi = cluster_boot_ci(d, air)
            pair_rows.append({
                "seed": s, "metric": m, "n_pairs": int(len(d)),
                "full_mean": float(fdf.loc[common, m].mean()),
                "wo_mean": float(wdf.loc[common, m].mean()),
                "delta_full_minus_wo": float(d.mean()),
                "sample_ci_lo": lo, "sample_ci_hi": hi,
                "airfoil_ci_lo": cla, "airfoil_ci_hi": chi})
            delta_by_seed[m].append(float(d.mean()))

    # 跨 3 个配对种子先按 file 平均（gate_superiority 的 groupby-file 口径），
    # 再对 90 个算例做普通/翼型聚类 bootstrap
    for m in metrics:
        per_file = []
        for s in (0, 1, 2):
            fdf = frames[("full", s)]
            wdf = frames[("wo_multiscale", s)]
            common = fdf.index.intersection(wdf.index)
            per_file.append(fdf.loc[common, m] - wdf.loc[common, m])
        avg = sum(per_file) / len(per_file)
        air = frames[("full", 0)].loc[avg.index, "airfoil"].to_numpy()
        d = avg.to_numpy(float)
        lo, hi = boot_ci(d)
        cla, chi = cluster_boot_ci(d, air)
        pair_rows.append({
            "seed": "avg0-2", "metric": m, "n_pairs": int(len(d)),
            "full_mean": float("nan"), "wo_mean": float("nan"),
            "delta_full_minus_wo": float(d.mean()),
            "sample_ci_lo": lo, "sample_ci_hi": hi,
            "airfoil_ci_lo": cla, "airfoil_ci_hi": chi})

    pair_tab = pd.DataFrame(pair_rows)
    pair_tab.to_csv(out_dir / "s4_six_seed_paired_deltas.csv", index=False)

    margin = 0.01
    summary: dict = {
        "design": "wo_multiscale 6 seeds (s0 main + s1-s5 supplementary_analysis/S4); full 3 seeds (seed0-2)",
        "n_test_cases": 90,
        "sign_convention": "delta = full - wo_multiscale; positive => bank-less control is better",
        "tost_margin": margin,
        "note": "TOST 为种子级探索性分析（n 很小）；0.01 界值沿用预注册的相对 L2 实用界值。",
    }
    for fam in ("full", "wo_multiscale"):
        sub = seed_tab[seed_tab.family == fam]
        summary[fam] = {
            "n_seeds": int(len(sub)),
            **{m: {"mean": float(sub[m].mean()),
                   "sd": float(sub[m].std(ddof=1)),
                   "values": [round(float(x), 6) for x in sub[m]]}
               for m in metrics}}

    # (a) 匹配种子级（n=3）单样本 t CI + TOST
    matched = {}
    for m in metrics:
        v = np.asarray(delta_by_seed[m], float)
        n = len(v)
        mean = float(v.mean())
        sd = float(v.std(ddof=1))
        se = sd / math.sqrt(n)
        tcrit = float(st.t.ppf(0.975, n - 1))
        t_lower = (mean + margin) / se
        t_upper = (margin - mean) / se
        p_lower = float(st.t.sf(t_lower, n - 1))
        p_upper = float(st.t.sf(t_upper, n - 1))
        matched[m] = {
            "delta_seed_values": [round(float(x), 6) for x in v],
            "mean": round(mean, 6), "sd": round(sd, 6), "se": round(se, 6),
            "t95_ci": [round(mean - tcrit * se, 6), round(mean + tcrit * se, 6)],
            "tost_p_lower": round(p_lower, 6), "tost_p_upper": round(p_upper, 6),
            "tost_equivalent": bool(max(p_lower, p_upper) < 0.05)}
    summary["matched_seed_level_n3"] = matched

    # (b) 族均值 Welch 两样本（full n=3 vs wo n=6）CI + TOST
    welch = {}
    for m in metrics:
        a = seed_tab.loc[seed_tab.family == "full", m].to_numpy(float)
        b = seed_tab.loc[seed_tab.family == "wo_multiscale", m].to_numpy(float)
        d = float(a.mean() - b.mean())
        va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
        na, nb = len(a), len(b)
        se = math.sqrt(va / na + vb / nb)
        dfw = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1)
                                          + (vb / nb) ** 2 / (nb - 1))
        tc95 = float(st.t.ppf(0.975, dfw))
        tc90 = float(st.t.ppf(0.95, dfw))
        t_lower = (d + margin) / se
        t_upper = (margin - d) / se
        p_lower = float(st.t.sf(t_lower, dfw))
        p_upper = float(st.t.sf(t_upper, dfw))
        welch[m] = {
            "delta_full_minus_wo": round(d, 6), "se": round(se, 6),
            "welch_df": round(dfw, 3),
            "ci95": [round(d - tc95 * se, 6), round(d + tc95 * se, 6)],
            "ci90_tost": [round(d - tc90 * se, 6), round(d + tc90 * se, 6)],
            "tost_p_lower": round(p_lower, 6), "tost_p_upper": round(p_upper, 6),
            "tost_equivalent": bool(max(p_lower, p_upper) < 0.05)}
    summary["welch_family_seed_level"] = welch

    (out_dir / "s4_six_seed_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[S4] 六种子 wo 均值：" + " ".join(
        "%s=%.4f±%.4f" % (m, summary["wo_multiscale"][m]["mean"],
                          summary["wo_multiscale"][m]["sd"]) for m in metrics))
    print("[S4] full 三种子均值：" + " ".join(
        "%s=%.4f±%.4f" % (m, summary["full"][m]["mean"],
                          summary["full"][m]["sd"]) for m in metrics))
    for m in metrics:
        w = welch[m]
        print("[S4] Welch %-22s Δ=%+.4f CI95=[%+.4f,%+.4f] TOST_eq=%s (pL=%.4f,pU=%.4f)"
              % (m, w["delta_full_minus_wo"], w["ci95"][0], w["ci95"][1],
                 w["tost_equivalent"], w["tost_p_lower"], w["tost_p_upper"]))
    return summary


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    s1_ranking()
    s2_divergence_and_cluster()
    s3_gauge_table()
    s4_six_seed()
    s5_region_matrix()
    s6_grid_fidelity()
    s8_convergence()
    print("\n全部完成 ->", OUT)
