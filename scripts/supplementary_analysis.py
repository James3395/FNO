"""补充定量分析（气动力 R²、压力结构、p∝q、跨分辨率）——薄封装入口。

指标实现已收拢到 utils/field_metrics.py，并由 evaluate.py 一次性产出
（metrics/paper_metrics.json + metrics_summary.json）。本脚本仅保留独立 CLI
（产物 metrics/supplementary_analysis.json，键与历史版本一致），供单独复算/溯源，
不再维护第二套实现。日常流程只需运行 evaluate.py。

用法::

    python scripts/supplementary_analysis.py --config configs/eval_cloud.yaml \\
        --ckpt outputs/output_xxx/checkpoints/best.pth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import build_dataloaders
from models import build_model
from utils import (RunManager, denormalize, load_config, prepare_config, run_main,
                   set_seed)
from utils.field_metrics import (pressure_pattern_stats, prms_over_q_stats,
                                 resolution_transfer)
from utils.runtime import install_signal_handlers, log_section
from viz import FIELD_LABELS


def main() -> int:
    ap = argparse.ArgumentParser(description="补充定量分析（薄封装，实现见 utils/field_metrics）")
    ap.add_argument("--config", required=True, help="配置文件（架构须与权重一致）")
    ap.add_argument("--ckpt", required=True, help="权重路径")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录")
    ap.add_argument("--norm-stats", default=None, help="归一化统计（默认随检查点查找）")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu")
    ap.add_argument("--skip-resolution-transfer", action="store_true",
                    help="跳过 64×64 零样本分辨率迁移实验（省时间）")
    ap.add_argument("--tag", default="analysis", help="输出目录名后缀")
    args = ap.parse_args()

    mgr = RunManager(output_root=args.output_root, tag=args.tag or "analysis")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        ckpt = Path(args.ckpt)
        ckpt = ckpt if ckpt.is_absolute() else (mgr.project_root / ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"权重文件不存在：{ckpt}")
        ckpt = ckpt.resolve()
        logger.info("权重文件：%s", ckpt)

        norm_stats = args.norm_stats
        if norm_stats is None:
            for cand in (ckpt.parent.parent / "norm_stats.json", mgr.root / "norm_stats.json"):
                if cand.exists():
                    norm_stats = str(cand)
                    break

        cfg = load_config(args.config)
        cfg = prepare_config(cfg, mgr, data_root=args.data_root, norm_stats=norm_stats)
        set_seed(cfg.get("seed", 0))

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("device = %s", device)

        loaders = build_dataloaders(cfg)
        norm = loaders.norm_stats
        model = build_model(cfg).to(device)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()

        log_section(logger, "测试集推理")
        preds, trues, masks, metas = [], [], [], []
        with torch.no_grad():
            for batch in loaders.test:
                x = batch["x"].to(device)
                cond = batch["cond"].to(device)
                preds.append(model(x, cond).cpu().numpy())
                trues.append(batch["y"].numpy())
                masks.append(batch["mask"].numpy())
                metas.extend(batch["meta"])
        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        masks = np.concatenate(masks)
        N = len(metas)
        pp = np.stack([[denormalize(preds[i, c], norm, FIELD_LABELS[c]) for c in range(3)]
                       for i in range(N)])
        tt = np.stack([[denormalize(trues[i, c], norm, FIELD_LABELS[c]) for c in range(3)]
                       for i in range(N)])

        out: dict = {"n_test": N, "ckpt": str(ckpt)}

        # ---- 1. CL/CD R²（优先复用 evaluate 产出的 forces.csv，否则现算）----
        forces_csv = None
        for cand in (ckpt.parent.parent / "metrics" / "forces.csv",
                     ckpt.parent.parent / "forces.csv"):
            if cand.exists():
                forces_csv = cand
                break
        if forces_csv is not None:
            fdf = pd.read_csv(forces_csv)
        else:
            import evaluate as ev
            rows = []
            for i in range(N):
                ux, uy = float(metas[i]["velocity"]), float(metas[i]["aoa"])
                alpha = float(np.degrees(np.arctan2(uy, ux)))
                uinf = float(np.hypot(ux, uy))
                clt, cdt = ev.compute_forces(tt[i, 0], masks[i], alpha, uinf)
                clp, cdp = ev.compute_forces(pp[i, 0], masks[i], alpha, uinf)
                rows.append({"CL_true": clt, "CL_pred": clp, "CD_true": cdt, "CD_pred": cdp})
            fdf = pd.DataFrame(rows)
        fdf.to_csv(mgr.metrics / "forces_r2.csv", index=False)
        mgr.add(mgr.metrics / "forces_r2.csv", "逐样本 CL/CD 真值与预测", "table")
        for k in ("CL", "CD"):
            m = fdf[f"{k}_true"].notna() & fdf[f"{k}_pred"].notna()
            t, p = fdf.loc[m, f"{k}_true"].values, fdf.loc[m, f"{k}_pred"].values
            ss_res = float(((t - p) ** 2).sum())
            ss_tot = float(((t - t.mean()) ** 2).sum())
            out[f"{k}_R2"] = 1.0 - ss_res / (ss_tot + 1e-12)
            out[f"{k}_pearson"] = float(np.corrcoef(t, p)[0, 1])
        logger.info("CL R²=%.4f  CD R²=%.4f", out["CL_R2"], out["CD_R2"])

        # ---- 2/3/4. 压力 pattern、p∝q、跨分辨率（统一实现）----
        out.update(pressure_pattern_stats(pp[:, 0], tt[:, 0], masks))
        out.update(prms_over_q_stats(tt[:, 0], masks, metas))
        logger.info("压力 pattern 相关 median=%.4f | 幅值比 median=%.4f | prms/q CV=%.4f",
                    out["pressure_pattern_corr_median"], out["pressure_std_ratio_median"],
                    out["prms_over_q_cv"])
        if args.skip_resolution_transfer:
            logger.info("已跳过 64×64 分辨率迁移实验")
        else:
            log_section(logger, "64×64 零样本分辨率迁移")
            out.update(resolution_transfer(model, loaders.test.dataset, norm, device, grid=64))
            logger.info("64×64 迁移误差（中位数）：p=%.4f u=%.4f v=%.4f",
                        out["rel_l2_p_64_median"], out["rel_l2_u_64_median"],
                        out["rel_l2_v_64_median"])

        out_json = mgr.metrics / "supplementary_analysis.json"
        out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        mgr.add(out_json, "补充定量分析结果", "metrics")
        logger.info("结果：\n%s", json.dumps(out, indent=2))

        message = f"分析完成，{N} 个测试样本"
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("分析失败：%s", e)
        return 1
    finally:
        mgr.finish(status=status, message=message)


if __name__ == "__main__":
    sys.exit(run_main(main))