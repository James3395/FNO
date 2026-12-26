"""门控多尺度优越性：预注册配对比较与判读清单生成器。

读取 run_ablation.py 落盘的逐样本指标（per_sample_metrics.csv），对 full 模型与
各对照做**按样本配对**的统计检验，按**事先固定**的判据（见
paper/gate_superiority_preregistration.md）自动判读，输出清单（Markdown + JSON）。

设计原则（防止 p-hacking）：
  * 指标族、对照集、判据、多重比较校正方法全部**预注册**，脚本只执行不挑选；
  * 主指标 = 全局规范不变压力误差 + 逐样本 overall；次指标 = 近壁/高频/梯度（机制敏感）；
  * 优越性判据：配对差 Δ=full−control 的 bootstrap 95% CI 上界 < 0，且 Holm 校正
    p < 0.05，且 |Δ| 超过实用界值 margin（默认 0.01，约种子噪声量级）；
  * 全局优越需对**所有关键对照**在主指标上达标；仅次指标达标 → 判为"局部收益"，
    主张必须收窄；都不达标 → "不支持"。无论结果如何，全部行如实输出。

用法::

    python scripts/gate_superiority.py \
        --ablation-dir outputs/output_xxx/ablation \
        --seeds 0 1 2 \
        --out paper/gate_superiority_checklist.md

    # 单种子目录（无 _sN 后缀）也可读；缺种子/缺变体记为 N/A。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---- 预注册常量（修改需重新预注册，不得事后调整）----
PRIMARY_METRICS = ["rel_l2_p_centered", "overall"]
SECONDARY_METRICS = [
    "rel_l2_p_centered_near", "rel_l2_p_hf", "rel_grad_p",
    "rel_l2_u_near", "rel_l2_u_hf", "rel_l2_v_near", "rel_l2_v_hf",
]
KEY_CONTROLS = ["fusion_uniform", "single_high", "fno_capmatch", "branch_no24"]
OTHER_CONTROLS = ["fusion_global", "fusion_coord", "branch_no48", "branch_no12",
                  "pure_FNO", "wo_multiscale"]
FULL = "GeoMSFNO_full"
LOWER_BETTER = True   # 所有指标越小越好


def _variant_dir(ablation_dir: Path, variant: str, seed):
    if seed is None:
        d = ablation_dir / variant
        return d if d.exists() else None
    d = ablation_dir / f"{variant}_s{seed}"
    if d.exists():
        return d
    d = ablation_dir / variant          # 单种子回退
    return d if d.exists() else None


def load_samples(ablation_dir: Path, variant: str, seeds):
    """读逐样本 CSV，跨种子按样本平均，返回 DataFrame（index=file）。"""
    frames = []
    used_seeds = []
    for sd in seeds:
        d = _variant_dir(ablation_dir, variant, sd)
        if d is None:
            continue
        csv = d / "per_sample_metrics.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        df["seed"] = sd
        frames.append(df)
        used_seeds.append(sd)
    if not frames:
        return None, []
    all_df = pd.concat(frames, ignore_index=True)
    num = all_df.select_dtypes(include=[np.number]).columns.drop("seed", errors="ignore")
    avg = all_df.groupby("file")[num].mean()
    # 逐样本 overall = 三场 rel_l2 的均值
    if {"rel_l2_p", "rel_l2_u", "rel_l2_v"}.issubset(avg.columns):
        avg["overall"] = avg[["rel_l2_p", "rel_l2_u", "rel_l2_v"]].mean(axis=1)
    avg["n_seeds"] = len(used_seeds)
    return avg, used_seeds


def paired_test(full: pd.DataFrame, ctrl: pd.DataFrame, metric: str,
                n_boot: int = 10000, seed: int = 0):
    """按样本配对的差值检验。Δ = full − control（负 = full 更优）。"""
    if metric not in full.columns or metric not in ctrl.columns:
        return None
    common = full.index.intersection(ctrl.index)
    f = full.loc[common, metric].to_numpy(float)
    c = ctrl.loc[common, metric].to_numpy(float)
    ok = np.isfinite(f) & np.isfinite(c)
    f, c = f[ok], c[ok]
    n = len(f)
    if n < 3:
        return None
    d = f - c
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    try:
        w = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        p = float(w.pvalue)
    except ValueError:
        p = 1.0
    dz = mean_d / sd_d if sd_d > 0 else 0.0
    return {
        "n": n, "full_mean": float(f.mean()), "ctrl_mean": float(c.mean()),
        "full_sd": float(f.std(ddof=1)), "ctrl_sd": float(c.std(ddof=1)),
        "delta_mean": mean_d, "delta_sd": sd_d,
        "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi),
        "p_wilcoxon": p, "cohens_dz": float(dz),
    }


def holm(pvals):
    """Holm-Bonferroni 校正，返回与输入同序的校正 p。"""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        prev = max(prev, val)
        adj[idx] = min(prev, 1.0)
    return adj.tolist()


def criterion_met(test, margin):
    """预注册优越性判据：CI 上界<0 且 |Δ|>margin（p 由 Holm 后单独判）。"""
    if test is None:
        return False
    return (test["ci95_hi"] < 0) and (abs(test["delta_mean"]) > margin)


def build(ablation_dir: Path, seeds, margin, n_boot):
    full, full_seeds = load_samples(ablation_dir, FULL, seeds)
    if full is None:
        raise SystemExit(f"未找到 {FULL} 的逐样本 CSV（需 run_ablation --per-sample）")
    controls = KEY_CONTROLS + OTHER_CONTROLS
    rows = []
    verdict = {"primary_vs_key": {}, "secondary_vs_key": {}}
    for ctrl in controls:
        cdf, ctrl_seeds = load_samples(ablation_dir, ctrl, seeds)
        if cdf is None:
            rows.append({"control": ctrl, "metric": "ALL", "status": "N/A (no data)"})
            if ctrl in KEY_CONTROLS:
                verdict["primary_vs_key"][ctrl] = None
                verdict["secondary_vs_key"][ctrl] = None
            continue
        # 主指标族（Holm 校正）
        prim_tests = [paired_test(full, cdf, m, n_boot) for m in PRIMARY_METRICS]
        prim_p = [t["p_wilcoxon"] if t else 1.0 for t in prim_tests]
        prim_adj = holm(prim_p)
        prim_pass = []
        for m, t, pa in zip(PRIMARY_METRICS, prim_tests, prim_adj):
            met = criterion_met(t, margin) and (pa < 0.05)
            prim_pass.append(met)
            rows.append(_row(ctrl, m, t, pa, met, "primary", full_seeds, ctrl_seeds))
        verdict["primary_vs_key"][ctrl] = bool(all(prim_pass)) if ctrl in KEY_CONTROLS else None
        # 次指标族（Holm 校正）
        sec_tests = [paired_test(full, cdf, m, n_boot) for m in SECONDARY_METRICS]
        sec_p = [t["p_wilcoxon"] if t else 1.0 for t in sec_tests]
        sec_adj = holm(sec_p)
        sec_pass = []
        for m, t, pa in zip(SECONDARY_METRICS, sec_tests, sec_adj):
            met = criterion_met(t, margin) and (pa < 0.05)
            sec_pass.append(met)
            rows.append(_row(ctrl, m, t, pa, met, "secondary", full_seeds, ctrl_seeds))
        verdict["secondary_vs_key"][ctrl] = bool(any(sec_pass)) if ctrl in KEY_CONTROLS else None

    key_primary = [verdict["primary_vs_key"][c] for c in KEY_CONTROLS
                   if verdict["primary_vs_key"][c] is not None]
    key_secondary = [verdict["secondary_vs_key"][c] for c in KEY_CONTROLS
                     if verdict["secondary_vs_key"][c] is not None]
    if key_primary and all(key_primary):
        overall = "GLOBAL_SUPERIORITY_SUPPORTED"
    elif key_secondary and any(key_secondary):
        overall = "LOCALIZED_BENEFIT_ONLY (scope claim to near-wall/high-frequency)"
    else:
        overall = "NOT_SUPPORTED (honest negative result stands)"
    return {"full_seeds": full_seeds, "margin": margin, "rows": rows,
            "verdict": verdict, "overall_verdict": overall}


def _row(ctrl, metric, t, p_adj, met, family, full_seeds, ctrl_seeds):
    if t is None:
        return {"control": ctrl, "metric": metric, "family": family, "status": "N/A"}
    return {
        "control": ctrl, "metric": metric, "family": family,
        "full_mean": round(t["full_mean"], 5), "ctrl_mean": round(t["ctrl_mean"], 5),
        "delta_full_minus_ctrl": round(t["delta_mean"], 5),
        "ci95": [round(t["ci95_lo"], 5), round(t["ci95_hi"], 5)],
        "p_holm": round(p_adj, 5), "cohens_dz": round(t["cohens_dz"], 4),
        "n_paired": t["n"], "full_seeds": full_seeds, "ctrl_seeds": ctrl_seeds,
        "superiority_criterion_met": met,
    }


def to_markdown(res):
    L = ["# 门控多尺度优越性 — 预注册判读清单（实际结果）", ""]
    L.append(f"- full 种子: {res['full_seeds']}  | 实用界值 margin = {res['margin']}")
    L.append(f"- **总判读: `{res['overall_verdict']}`**")
    L.append("")
    L.append("判据（预注册）：Δ=full−control 的 bootstrap 95% CI 上界 < 0，"
             "且 Holm 校正 p < 0.05，且 |Δ| > margin。Δ<0 表示 full 更优。")
    L.append("")
    L.append("| 对照 | 指标 | 族 | full | control | Δ(full−ctrl) | 95% CI | p(Holm) | dz | 达标 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        if r.get("status"):
            L.append(f"| {r['control']} | {r['metric']} | — | — | — | — | — | — | — | {r['status']} |")
            continue
        ci = f"[{r['ci95'][0]}, {r['ci95'][1]}]"
        mark = "✅" if r["superiority_criterion_met"] else "❌"
        L.append(f"| {r['control']} | {r['metric']} | {r['family']} | "
                 f"{r['full_mean']} | {r['ctrl_mean']} | {r['delta_full_minus_ctrl']} | "
                 f"{ci} | {r['p_holm']} | {r['cohens_dz']} | {mark} |")
    L.append("")
    L.append("## 关键对照判读")
    for c in KEY_CONTROLS:
        pv = res["verdict"]["primary_vs_key"].get(c)
        sv = res["verdict"]["secondary_vs_key"].get(c)
        L.append(f"- **{c}**: 主指标全达标={pv} | 次指标任一达标={sv}")
    L.append("")
    L.append("> 主张规则：仅当对所有关键对照主指标全达标 → 可宣称全局优越；"
             "仅次指标达标 → 主张收窄为近壁/高频局部收益；否则维持阴性结论。"
             "本清单由脚本按固定判据自动生成，不得事后挑选指标/种子/epoch。")
    return "\n".join(L)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):   # Windows GBK 控制台无法打印 −/✅ 等字符
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="门控优越性预注册配对判读")
    ap.add_argument("--ablation-dir", required=True, help="含各变体子目录的 ablation 目录")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--margin", type=float, default=0.01, help="实用界值（相对L2，默认0.01）")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default=None, help="输出 Markdown 清单路径")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    ad = Path(args.ablation_dir).expanduser().resolve()
    res = build(ad, args.seeds, args.margin, args.n_boot)
    md = to_markdown(res)
    out = Path(args.out) if args.out else ad / "gate_superiority_checklist.md"
    out.write_text(md, encoding="utf-8")
    jout = Path(args.json_out) if args.json_out else ad / "gate_superiority_checklist.json"
    jout.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md)
    print(f"\nsaved {out}\nsaved {jout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())