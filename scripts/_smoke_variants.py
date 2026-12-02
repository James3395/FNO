"""训练前预检（CPU 即可）：验证所有消融/基线变体可实例化、前向、损失有限。

仅依赖 torch + numpy（不加载数据/求解器），用于上云跑全量前快速确认代码无误，
并打印各变体参数量（复数按 1 计，与论文 count_parameters 同口径），便于核对
容量匹配变体（fno_capmatch / single_high）是否接近全模型 ~74.8M。

用法：
    python scripts/_smoke_variants.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models import build_model
from models.msfno import count_parameters
from losses import CompositeLoss

_ROOT = Path(__file__).resolve().parent.parent


def load_variants():
    """从 run_ablation.py 源码中静态提取 VARIANTS 字典（避免导入重依赖）。"""
    src = (_ROOT / "scripts/run_ablation.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "VARIANTS":
                    return ast.literal_eval(node.value)
    raise RuntimeError("未在 run_ablation.py 中找到 VARIANTS")


def base_cfg():
    return {
        "seed": 0,
        "model": {
            "in_channels": 7, "out_channels": 3, "width": 64,
            "modes1": 32, "modes2": 32,
            "modes_list": [[12, 12], [24, 24], [48, 48]],
            "n_layers": 6, "cond_dim": 3, "proj_hidden": 128,
            "use_multiscale": True, "use_local_bypass": True,
            "use_film": True, "use_sdf": True, "use_coord": True,
        },
        "loss": {
            "use_mask": True, "near_wall_weight": 1.0, "near_wall_delta": 0.5,
            "lambda_gradient": 0.1, "lambda_continuity": 0.01,
        },
        "data": {"p_transform": "none"},
    }


def main():
    torch.manual_seed(0)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    variants = load_variants()
    norm = {"p": {"mean": 0.0, "std": 1.0},
            "u": {"mean": 5.0, "std": 10.0},
            "v": {"mean": 0.0, "std": 3.0}}
    G = 32
    print(f"{'variant':<18} {'params(M)':>10} {'out_shape':>16} {'loss':>12}  ok")
    n_ok = 0
    for name, over in variants.items():
        cfg = base_cfg()
        for sect, kv in over.items():
            cfg.setdefault(sect, {}).update(kv)
        m = cfg["model"]
        cin = 1 + (1 if m.get("use_sdf", True) else 0) + 3 + (2 if m.get("use_coord", True) else 0)
        try:
            model = build_model(cfg).eval()
            x = torch.randn(2, cin, G, G)
            cond = torch.randn(2, 3)
            with torch.no_grad():
                pred = model(x, cond)
            assert pred.shape == (2, 3, G, G), pred.shape
            assert torch.isfinite(pred).all()
            crit = CompositeLoss(cfg, norm_stats=norm)
            mask = (torch.rand(2, G, G) > 0.8).float()
            losses = crit(pred, torch.randn_like(pred), x=x, mask=mask)
            lv = float(losses["total"])
            assert np.isfinite(lv), lv
            npar = count_parameters(model) / 1e6
            print(f"{name:<18} {npar:>10.3f} {str(tuple(pred.shape)):>16} {lv:>12.5f}  OK")
            n_ok += 1
        except Exception as e:
            print(f"{name:<18} {'-':>10} {'-':>16} {'-':>12}  FAIL {type(e).__name__}: {e}")
    print(f"\n{n_ok}/{len(variants)} 变体通过预检")
    return 0 if n_ok == len(variants) else 1


if __name__ == "__main__":
    sys.exit(main())