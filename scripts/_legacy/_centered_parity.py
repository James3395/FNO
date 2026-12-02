"""生成"去均值压力 parity"图（审稿 M2 证据图）：规范固定后压力预测 R^2。

输出 paper/figure/fig6b_parity_centered.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import build_dataloaders
from models import build_model
from utils import load_config, denormalize, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 0))
    device = torch.device("cpu")
    loaders = build_dataloaders(cfg)
    norm = loaders.norm_stats
    model = build_model(cfg).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()

    tp, pp = [], []
    for batch in loaders.test:
        x = batch["x"].to(device); cond = batch["cond"].to(device)
        pred = model(x, cond).cpu().numpy()
        y = batch["y"].numpy(); mask = batch["mask"].numpy()
        for i in range(mask.shape[0]):
            m = mask[i] < 0.5
            t = denormalize(y[i, 0], norm, "p")[m]
            p = denormalize(pred[i, 0], norm, "p")[m]
            tp.append(t - t.mean()); pp.append(p - p.mean())   # 逐样本去均值
    t = np.concatenate(tp); p = np.concatenate(pp)
    idx = np.random.RandomState(0).choice(t.size, 6000, replace=False)
    ts, ps = t[idx], p[idx]
    r2 = 1 - ((ts - ps) ** 2).sum() / (((ts - ts.mean()) ** 2).sum() + 1e-12)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(ts, ps, s=4, alpha=0.25, c="C0")
    lim = [min(ts.min(), ps.min()), max(ts.max(), ps.max())]
    ax.plot(lim, lim, "k--", lw=1, alpha=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", "box")
    ax.set_xlabel("True $p-\\bar{p}$ (gauge-fixed)")
    ax.set_ylabel("Predicted $p-\\bar{p}$ (gauge-fixed)")
    ax.set_title(f"Pressure parity after per-sample centering   $R^2$={r2:.3f}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"saved {args.out}  R2={r2:.4f}")


if __name__ == "__main__":
    main()
