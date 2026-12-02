"""机制敏感场指标（门控多尺度优越性受控研究专用）。

所有指标作用于**物理（反归一化）场**，并对每个变体**对称**计算。它们针对门控
多尺度谱支的假设收益——近壁 / 高频 /  sharp-gradient 精度——这些在全局相对 L2
平均中可能被掩盖（回应 R6-Q3 的 frequency-resolved / near-wall errors 要求）。

近壁带定义与 run_ablation._div_stats 一致：到固体距离 <= d_near 像素的流体点。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt


def near_wall_region(mask: np.ndarray, d_near: float = 5.0) -> np.ndarray:
    """布尔 (H,W)：距固体 <= d_near 像素的流体点（近壁带）。"""
    solid = mask > 0.5
    dist = distance_transform_edt(~solid)
    return (mask < 0.5) & (dist <= d_near)


def bulk_region(mask: np.ndarray, d_near: float = 5.0) -> np.ndarray:
    """布尔 (H,W)：近壁带之外的流体点（远场）。"""
    return (mask < 0.5) & ~near_wall_region(mask, d_near)


def region_rel_l2(pred: np.ndarray, target: np.ndarray, region: np.ndarray,
                  eps: float = 1e-8) -> float:
    """限定在布尔区域 region 内的相对 L2（分母 = 区域内 target 范数）。

    区域为空时返回 NaN。pred/target/region 同形 (H,W)。
    """
    if not region.any():
        return float("nan")
    p = pred[region]
    t = target[region]
    return float(np.linalg.norm(p - t) / (np.linalg.norm(t) + eps))


def highpass_fft(field: np.ndarray, cutoff: int = 12) -> np.ndarray:
    """Fourier 高通：去除每方向 |k| <= cutoff 的低频块，返回高频残差（同形）。

    cutoff 默认 12，对应最低谱支截断——直接检验"门控是否有助于表示
    高于 mode 12 的高频内容"。用 rfft2（末轴非负频率）+ fftfreq（首轴有符号）。
    """
    H, W = field.shape
    F = np.fft.rfft2(field, norm="ortho")
    ky = np.fft.fftfreq(H) * H          # 首轴整数 cycles（有符号）
    kx = np.fft.rfftfreq(W) * W         # 末轴非负整数 cycles
    low = (np.abs(ky)[:, None] <= cutoff) & (kx[None, :] <= cutoff)
    F_high = F.copy()
    F_high[low] = 0.0
    return np.fft.irfft2(F_high, s=(H, W), norm="ortho")


def rel_highfreq_l2(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                    cutoff: int = 12, eps: float = 1e-8) -> float:
    """流体域高频残差的相对 L2：||HP(pred)-HP(target)|| / ||HP(target)||。"""
    fluid = mask < 0.5
    hp_p = highpass_fft(pred, cutoff)[fluid]
    hp_t = highpass_fft(target, cutoff)[fluid]
    return float(np.linalg.norm(hp_p - hp_t) / (np.linalg.norm(hp_t) + eps))


def rel_grad_l2(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                eps: float = 1e-8) -> float:
    """流体域相对 H1（梯度）误差：||grad(pred-target)|| / ||grad(target)||。

    差分在交错网格上，仅统计两端均为流体的边（避免跨固体的无效差分）。
    """
    def g(f):
        return f[:, 1:] - f[:, :-1], f[1:, :] - f[:-1, :]

    pgx, pgy = g(pred)
    tgx, tgy = g(target)
    fluid = mask < 0.5
    wx = fluid[:, 1:] & fluid[:, :-1]
    wy = fluid[1:, :] & fluid[:-1, :]
    dpx, dpy = (pgx - tgx)[wx], (pgy - tgy)[wy]
    tpx, tpy = tgx[wx], tgy[wy]
    num = np.sqrt((dpx ** 2).sum() + (dpy ** 2).sum())
    den = np.sqrt((tpx ** 2).sum() + (tpy ** 2).sum()) + eps
    return float(num / den)


def per_field_extended(phys: dict, mask: np.ndarray, d_near: float = 5.0,
                       hf_cutoff: int = 12) -> dict:
    """对 {name: (pred_phys, target_phys)} 计算每场的近壁/远场/高频/梯度相对误差。

    返回扁平 dict，键形如 rel_l2_p_near / rel_l2_p_bulk / rel_l2_p_hf / rel_grad_p。
    另返回 centered-p 的近壁/远场误差（规范不变口径的区域分解）。
    """
    near = near_wall_region(mask, d_near)
    bulk = bulk_region(mask, d_near)
    out = {}
    for name, (pp, tp) in phys.items():
        out[f"rel_l2_{name}_near"] = region_rel_l2(pp, tp, near)
        out[f"rel_l2_{name}_bulk"] = region_rel_l2(pp, tp, bulk)
        out[f"rel_l2_{name}_hf"] = rel_highfreq_l2(pp, tp, mask, hf_cutoff)
        out[f"rel_grad_{name}"] = rel_grad_l2(pp, tp, mask)
    if "p" in phys:
        pp, tp = phys["p"]
        fluid = mask < 0.5
        if fluid.any():
            pp_c = pp - pp[fluid].mean()
            tp_c = tp - tp[fluid].mean()
            out["rel_l2_p_centered_near"] = region_rel_l2(pp_c, tp_c, near)
            out["rel_l2_p_centered_bulk"] = region_rel_l2(pp_c, tp_c, bulk)
    return out


# --------------------------------------------------------------------------- #
# 论文 headline 指标（统一由 evaluate.py 调用，单一事实来源）
# --------------------------------------------------------------------------- #
def pearson_fluid(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """流体域内去均值 Pearson 相关（衡量压力结构/pattern 是否被捕捉）。"""
    m = mask < 0.5
    a = pred[m] - pred[m].mean()
    b = true[m] - true[m].mean()
    denom = (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum()) + 1e-12)
    return float((a * b).sum() / denom)


def std_ratio(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """流体域内 std(pred)/std(true)：幅值压缩程度（1 = 无压缩）。"""
    m = mask < 0.5
    return float(pred[m].std() / (true[m].std() + 1e-12))


def pressure_pattern_stats(pp: np.ndarray, tt: np.ndarray, masks: np.ndarray) -> dict:
    """压力 pattern 相关与幅值比的 mean/median（论文 §4.2 / Fig 6 的数字来源）。

    pp, tt: (N,H,W) 物理压力场；masks: (N,H,W)。
    """
    pc = [pearson_fluid(pp[i], tt[i], masks[i]) for i in range(len(masks))]
    sr = [std_ratio(pp[i], tt[i], masks[i]) for i in range(len(masks))]
    return {"pressure_pattern_corr_mean": float(np.mean(pc)),
            "pressure_pattern_corr_median": float(np.median(pc)),
            "pressure_std_ratio_mean": float(np.mean(sr)),
            "pressure_std_ratio_median": float(np.median(sr))}


def prms_over_q_stats(tt: np.ndarray, masks: np.ndarray, metas: list) -> dict:
    """rms(p)/q 的均值与变异系数（检验 p ∝ q 假设；CV 小才成立）。q=0.5*U∞²。"""
    ratios = []
    for i in range(len(masks)):
        m = masks[i] < 0.5
        q = 0.5 * float(metas[i]["speed"]) ** 2 + 1e-12
        ratios.append(float(np.sqrt((tt[i][m] ** 2).mean()) / q))
    mean = float(np.mean(ratios))
    return {"prms_over_q_mean": mean,
            "prms_over_q_cv": float(np.std(ratios) / (mean + 1e-12))}


def resolution_transfer(model, test_dataset, norm: dict, device, grid: int = 64,
                        fields=("p", "u", "v")) -> dict:
    """零样本跨分辨率：训练于原生网格的模型直接在 grid×grid 重采样输入上推理。

    mask 下采样后重二值化、SDF 重算、坐标网格重建（整管道不变性，而非仅权重）。
    返回 rel_l2_<field>_<grid>_mean/median 与 rel_l2_mean_<grid>_mean。
    """
    import torch
    import torch.nn.functional as Fn
    from data.dataset import assemble_sample, parse_filename
    from utils.common import denormalize, rel_l2_np

    errs = {f: [] for f in fields}
    with torch.no_grad():
        for f in test_dataset.files:
            arr = np.load(f)["a"].astype(np.float32)
            arr_g = Fn.interpolate(torch.from_numpy(arr)[None], size=(grid, grid),
                                   mode="bilinear", align_corners=False)[0].numpy()
            arr_g[2] = (arr_g[2] > 0.5).astype(np.float32)
            meta = parse_filename(f.stem)
            xg, yg, mg = assemble_sample(arr_g, meta, norm, test_dataset.use_sdf,
                                         test_dataset.use_coord, grid=grid)
            cond = test_dataset._cond_from_meta(meta)
            pred = model(torch.from_numpy(xg)[None].to(device),
                         torch.from_numpy(cond)[None].to(device)).cpu().numpy()[0]
            for c, name in enumerate(fields):
                p_phys = denormalize(pred[c], norm, name)
                t_phys = denormalize(yg[c], norm, name)
                errs[name].append(rel_l2_np(p_phys, t_phys, mg))
    out = {}
    for name in fields:
        out[f"rel_l2_{name}_{grid}_mean"] = float(np.mean(errs[name]))
        out[f"rel_l2_{name}_{grid}_median"] = float(np.median(errs[name]))
    out[f"rel_l2_mean_{grid}_mean"] = float(np.mean([np.mean(v) for v in errs.values()]))
    out[f"rel_l2_mean_{grid}_median"] = float(np.median(
        [np.mean([errs[n][i] for n in fields]) for i in range(len(test_dataset.files))]))
    return out