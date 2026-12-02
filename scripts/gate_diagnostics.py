"""门控机制诊断 + 计算量核算（门控多尺度优越性研究的解释性证据）。

用途（回应 R6-Q4：gate distributions 仅作解释性证据，从属于受控对照）：
  1. 提取每个 GeoMSFNO 块的多尺度门控权重 g_k(x)，统计其随**近壁距离**的分布，
     检验"高频支在近壁被强调、低频支在远场被强调"的设计假设是否成立；
  2. 用 torch FlopCounterMode 核算单次前向的 counted FLOPs（conv/matmul），
     供参数量匹配之外的**计算量匹配**透明比较（FFT 项另给解析估计）。

仅对 use_multiscale=True 的变体有意义；单尺度变体门控诊断记为 N/A。
本脚本不修改任何训练/评估协议，只读取已训好的 best.pth 做推理诊断。

用法::

    python scripts/gate_diagnostics.py \
        --run-dir outputs/output_xxx/ablation/GeoMSFNO_full \
        --data-root /data/FNO/dataset --tag full
    # 对每个对照（fusion_uniform/single_high/...）各跑一次，汇总比较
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
from models.msfno import count_parameters
from models.spectral import MultiScaleSpectralConv2d
from utils import load_config
from utils.field_metrics import near_wall_region


def _gate_weights(block, x, coords):
    """返回该块门控权重 (B,K,H,W)；非多尺度返回 None。"""
    spec = block.spectral
    if not isinstance(spec, MultiScaleSpectralConv2d):
        return None
    mode = spec.fusion_mode
    K = len(spec.branches)
    B, _, H, W = x.shape
    if mode == "uniform":
        return torch.full((B, K, H, W), 1.0 / K, device=x.device)
    if mode == "global":
        w = torch.softmax(spec.gate_logit.float(), dim=0)
        return w.view(1, K, 1, 1).expand(B, K, H, W)
    # feature / coord：门控卷积输出 logits -> softmax
    if mode == "coord":
        logits = spec.gate(coords.float())
    else:
        outs = [b(x) for b in spec.branches]
        logits = spec.gate(torch.cat(outs, dim=1).float())
    return torch.softmax(logits, dim=1)


@torch.no_grad()
def diagnose(run_dir: Path, data_root=None, device=None, d_near=5.0, n_bins=5):
    cfg = load_config(str(run_dir / "config_resolved.yaml"))
    if data_root:
        cfg["data"]["root"] = data_root
    cfg["data"]["cache_dir"] = None          # 诊断不建缓存
    cfg["data"]["max_samples"] = None
    cfg["train"]["num_workers"] = 0
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders = build_dataloaders(cfg)
    model = build_model(cfg).to(device).eval()
    ck = torch.load(run_dir / "checkpoints" / "best.pth", map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model"])

    multiscale = bool(cfg["model"].get("use_multiscale", True))
    out = {"variant_dir": str(run_dir), "n_params": int(count_parameters(model)),
           "use_multiscale": multiscale, "d_near_px": d_near}

    # ---- FLOPs 核算（counted conv/matmul；FFT 另给解析估计）----
    batch = next(iter(loaders.test))
    x1 = batch["x"][:1].to(device)
    c1 = batch["cond"][:1].to(device)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        fc = FlopCounterMode(display=False)
        with fc:
            model(x1, c1)
        out["counted_flops_per_sample"] = int(fc.get_total_flops())
    except Exception as e:
        out["counted_flops_per_sample"] = None
        out["flop_note"] = f"FlopCounterMode 不可用: {e}"
    # FFT 解析估计：每块 K 支 × (rfft2+irfft2) ≈ 5·C·H·W·log2(H·W)
    if multiscale:
        C = cfg["model"].get("width", 64)
        H = W = cfg["model"].get("grid_size", 128)
        K = len(cfg["model"].get("modes_list", [[12, 12], [24, 24], [48, 48]]))
        T = cfg["model"].get("n_layers", 6)
        out["fft_flops_estimate_per_sample"] = int(T * K * 5 * C * H * W * np.log2(H * W))

    if not multiscale:
        out["gate_diagnostic"] = "N/A (single-scale)"
        return out, None

    # ---- 门控权重 vs 近壁距离 ----
    # 按到固体距离分箱（0=近壁 ... 远场），统计每支平均权重
    edges = np.linspace(0, 40, n_bins + 1)
    bin_sum = np.zeros((n_bins, len(model.blocks[0].spectral.branches)))
    bin_cnt = np.zeros(n_bins)
    near_hi_sum = far_hi_sum = 0.0
    near_cnt = far_cnt = 0
    coords = None
    for batch in loaders.test:
        x = batch["x"].to(device)
        cond = batch["cond"].to(device)
        mask = batch["mask"].numpy()
        if cfg["model"].get("use_coord", True):
            cs = model.coord_start
            coords = x[:, cs:cs + 2]
        # 逐块前向，捕获门控权重（用 hook 复用真实前向，避免重复计算）
        captured = {}
        hooks = []
        for bi, blk in enumerate(model.blocks):
            spec = blk.spectral
            if isinstance(spec, MultiScaleSpectralConv2d) and spec.fusion_mode in ("feature", "coord"):
                def mk(bi):
                    def hook(mod, inp, outp):
                        captured[bi] = torch.softmax(outp.float(), dim=1).detach()
                    return hook
                hooks.append(spec.gate.register_forward_hook(mk(bi)))
        _ = model(x, cond)
        for h in hooks:
            h.remove()
        # 对 uniform/global 直接计算
        for bi, blk in enumerate(model.blocks):
            if bi not in captured:
                w = _gate_weights(blk, x, coords)
                if w is not None:
                    captured[bi] = w
        if not captured:
            continue
        # 取第一块为代表（也可平均所有块）
        w = captured[0].cpu().numpy()           # (B,K,H,W)
        K = w.shape[1]
        for i in range(w.shape[0]):
            dist = _distance_to_solid(mask[i])
            fluid = mask[i] < 0.5
            near = near_wall_region(mask[i], d_near)
            wi_flat = w[i].reshape(w.shape[1], -1)
            for b in range(n_bins):
                sel = fluid & (dist >= edges[b]) & (dist < edges[b + 1])
                if sel.any():
                    bin_sum[b] += wi_flat[:, sel.reshape(-1)].mean(axis=1)
                    bin_cnt[b] += 1
            # 高频支（最后一支）在近壁 vs 远场的平均权重
            hi = w[i, -1]
            near_hi_sum += hi[near].sum(); near_cnt += near.sum()
            far = fluid & ~near
            far_hi_sum += hi[far].sum(); far_cnt += far.sum()

    bin_mean = bin_sum / np.maximum(bin_cnt[:, None], 1)
    out["gate_weight_by_distance_bin"] = {
        "bin_edges_px": edges.tolist(),
        "mean_weight_per_branch": bin_mean.tolist(),   # (n_bins, K)
        "branch_order": "low->high cutoff",
    }
    out["highfreq_branch_weight_nearwall"] = float(near_hi_sum / max(near_cnt, 1))
    out["highfreq_branch_weight_farfield"] = float(far_hi_sum / max(far_cnt, 1))
    out["mechanism_hypothesis_supported"] = bool(
        out["highfreq_branch_weight_nearwall"] > out["highfreq_branch_weight_farfield"])
    return out, bin_mean


def _distance_to_solid(mask):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~(mask > 0.5))


def main() -> int:
    ap = argparse.ArgumentParser(description="门控机制诊断 + FLOPs 核算")
    ap.add_argument("--run-dir", required=True, help="变体目录（含 config_resolved.yaml + checkpoints/best.pth）")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--d-near", type=float, default=5.0)
    ap.add_argument("--out", default=None, help="输出 JSON 路径（默认 run_dir/gate_diagnostics.json）")
    args = ap.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    out, bin_mean = diagnose(run_dir, args.data_root, args.device, args.d_near)
    out_path = Path(args.out) if args.out else run_dir / "gate_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if bin_mean is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            for k in range(bin_mean.shape[1]):
                ax.plot(bin_mean[:, k], marker="o", label=f"branch {k}")
            ax.set_xlabel("distance-to-solid bin (near -> far)")
            ax.set_ylabel("mean gate weight")
            ax.legend(); ax.set_title("Gate weight vs near-wall distance")
            fig.tight_layout()
            fig.savefig(run_dir / "gate_weight_vs_distance.png", dpi=150)
            print(f"saved {run_dir / 'gate_weight_vs_distance.png'}")
        except Exception as e:
            print(f"plot skipped: {e}")
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())