"""压力场误差机理分解（一次性分析脚本，审稿 M2 用）。

对每个测试样本把压力误差分解为：
  DC 偏移（逐样本流体域均值差）+ 中心化残差（pattern 误差）
并计算：中心化 rel L2、逐样本均值的相关性、全流体像素合并 R^2（精确，不抽点）、
逐样本中心化后的合并 R^2。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import build_dataloaders
from models import build_model
from utils import load_config, denormalize, set_seed
from viz import FIELD_LABELS


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 0))
    device = torch.device("cpu")
    loaders = build_dataloaders(cfg)
    norm = loaders.norm_stats
    model = build_model(cfg).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()

    preds, trues, masks = [], [], []
    for batch in loaders.test:
        x = batch["x"].to(device); cond = batch["cond"].to(device)
        preds.append(model(x, cond).cpu().numpy())
        trues.append(batch["y"].numpy()); masks.append(batch["mask"].numpy())
    preds = np.concatenate(preds); trues = np.concatenate(trues); masks = np.concatenate(masks)
    N = len(masks)
    pp = np.stack([denormalize(preds[i, 0], norm, "p") for i in range(N)])
    tt = np.stack([denormalize(trues[i, 0], norm, "p") for i in range(N)])

    dc, rel_raw, rel_ctr, mean_t, mean_p = [], [], [], [], []
    ss_res = ss_tot = ss_res_c = ss_tot_c = 0.0
    for i in range(N):
        m = masks[i] < 0.5
        t, p = tt[i][m], pp[i][m]
        d = float(p.mean() - t.mean())
        dc.append(d); mean_t.append(float(t.mean())); mean_p.append(float(p.mean()))
        num_raw = float(((p - t) ** 2).sum())
        pc, tc = p - p.mean(), t - t.mean()
        num_ctr = float(((pc - tc) ** 2).sum())
        den = float((t ** 2).sum()); den_c = float((tc ** 2).sum())
        rel_raw.append(np.sqrt(num_raw / (den + 1e-12)))
        rel_ctr.append(np.sqrt(num_ctr / (den_c + 1e-12)))
        ss_res += num_raw; ss_tot += float(((t - tt[i][m].mean()) ** 2).sum())
        ss_res_c += num_ctr; ss_tot_c += den_c

    dc = np.array(dc); mean_t = np.array(mean_t); mean_p = np.array(mean_p)
    out = {
        "rel_l2_p_raw_mean": float(np.mean(rel_raw)),
        "rel_l2_p_raw_median": float(np.median(rel_raw)),
        "rel_l2_p_centered_mean": float(np.mean(rel_ctr)),
        "rel_l2_p_centered_median": float(np.median(rel_ctr)),
        "dc_offset_mean_abs": float(np.abs(dc).mean()),
        "dc_offset_over_rms_true": float((np.abs(dc) / np.sqrt((np.array(mean_t) ** 2) + 1e-12)).mean()),
        "mean_level_pearson": float(np.corrcoef(mean_t, mean_p)[0, 1]),
        "mean_level_R2": float(1 - ((mean_p - mean_t) ** 2).sum() / (((mean_t - mean_t.mean()) ** 2).sum() + 1e-12)),
        "pooled_R2_exact": float(1 - ss_res / (ss_tot + 1e-12)),
        "pooled_R2_centered": float(1 - ss_res_c / (ss_tot_c + 1e-12)),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
