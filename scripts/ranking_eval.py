"""定工况/排序评估（回应 R2-4 / R6-Q12）。

测试集 90 样本=30 翼型×3 工况，且 90 个工况互不相同（无精确匹配工况）。
本脚本：本地 CPU 推理 best.pth → 修正闭合轮廓力积分 → 计算
  * pooled Spearman(CL/CD) 与成对误排率；
  * 近匹配分箱（speed±bin, alpha±bin）内跨翼型 Spearman（近似定工况排序）；
并明确：精确"固定工况排序"需新参考解，现有测试集只能近似或限制主张。
用法： python scripts/ranking_eval.py --ckpt <run>/checkpoints/best.pth [--data-root PATH]
"""
import sys, os, glob, json, math, argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from data.dataset import AirfoilDataset
from models import build_model
from utils import load_config, denormalize
from utils.common import resolve_path
from forces_fix import forces_new

PROJECT_ROOT = Path(HERE).parent


def misrank(pred, true):
    pred = np.asarray(pred); true = np.asarray(true)
    n = len(pred); bad = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            if true[i] == true[j]:
                continue
            tot += 1
            if (pred[i] - pred[j]) * (true[i] - true[j]) < 0:
                bad += 1
    return bad / max(tot, 1)


def main():
    ap = argparse.ArgumentParser(description="定工况/排序评估（修正闭合轮廓力积分）")
    ap.add_argument("--ckpt", required=True, help="best.pth 路径")
    ap.add_argument("--config", default=None,
                    help="默认取 ckpt 所在运行目录的 config_resolved.yaml（保证架构一致）")
    ap.add_argument("--norm-stats", default=None, help="默认取 ckpt 所在运行目录的 norm_stats.json")
    ap.add_argument("--data-root", default=None, help="数据集根目录（覆盖配置）")
    ap.add_argument("--out", default=None, help="输出 CSV（默认 <运行目录>/metrics/ranking_eval.csv）")
    args = ap.parse_args()
    ckpt = Path(args.ckpt).resolve()
    run_dir = ckpt.parent.parent
    cfg_path = Path(args.config) if args.config else (
        run_dir / "config_resolved.yaml" if (run_dir / "config_resolved.yaml").exists()
        else PROJECT_ROOT / "configs" / "eval_cloud.yaml")
    cfg = load_config(str(cfg_path))
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    norm = json.load(open(args.norm_stats or run_dir / "norm_stats.json"))
    test_dir = resolve_path(cfg["data"]["root"], must_exist=True, what="数据集根目录") / "test"
    files = sorted(glob.glob(str(test_dir / "*.npz")))
    ds = AirfoilDataset(files, norm,
                        use_sdf=cfg["model"].get("use_sdf", True),
                        use_coord=cfg["model"].get("use_coord", True), cache_dir=None)
    model = build_model(cfg).eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            it = ds[i]
            x = it["x"].unsqueeze(0); cond = it["cond"].unsqueeze(0)
            pred = model(x, cond)[0].numpy()
            y = it["y"].numpy(); mask = it["mask"].numpy(); meta = it["meta"]
            pp = denormalize(pred[0], norm, "p"); tp = denormalize(y[0], norm, "p")
            ux, uy = float(meta["velocity"]), float(meta["aoa"])
            alpha = math.degrees(math.atan2(uy, ux)); speed = math.hypot(ux, uy)
            clp, cdp = forces_new(pp, mask, alpha, speed)
            clt, cdt = forces_new(tp, mask, alpha, speed)
            rows.append(dict(airfoil=meta["airfoil"], speed=speed, alpha=alpha,
                             CLp=clp, CLt=clt, CDp=cdp, CDt=cdt))
    import pandas as pd
    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else run_dir / "metrics" / "ranking_eval.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("n =", len(df))
    for key in ["CL", "CD"]:
        p, t = df[key + "p"].values, df[key + "t"].values
        ok = np.isfinite(p) & np.isfinite(t)
        rho, _ = spearmanr(p[ok], t[ok])
        print(f"{key}: pooled Spearman={rho:.4f}  misranking={misrank(p[ok], t[ok]):.4f}  "
              f"Pearson={np.corrcoef(p[ok], t[ok])[0,1]:.4f}")
    # 近匹配分箱（近似定工况）：speed±5, alpha±3
    print("\n=== near-matched bins (speed±5 m/s, alpha±3 deg) ===")
    df["sbin"] = (df.speed // 10).astype(int)
    df["abin"] = (df.alpha // 6).astype(int)
    found = 0
    for (sb, ab), g in df.groupby(["sbin", "abin"]):
        if g.airfoil.nunique() >= 3:
            found += 1
            rc, _ = spearmanr(g.CLp, g.CLt)
            rd, _ = spearmanr(g.CDp, g.CDt)
            print(f"bin speed~{sb*10}-{sb*10+10} alpha~{ab*6}-{ab*6+6}: n={len(g)} "
                  f"airfoils={g.airfoil.nunique()} SpearmanCL={rc:.3f} SpearmanCD={rd:.3f}")
    print("bins with >=3 airfoils:", found)
    print("\nNOTE: 90 distinct conditions; exact fixed-condition ranking needs new reference solutions.")


if __name__ == "__main__":
    main()