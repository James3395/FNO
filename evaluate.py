"""测试集评估 + 论文级图表 + **原始数据落盘**，云端可直接运行。

相比旧版的三点关键变化
----------------------
1. 所有产物写入自动创建的 `<输出根>/output_YYYYMMDD_HHMMSS/`，多次运行互不覆盖。
2. 除 CSV/JSON 外，额外把测试集的**反归一化真值场、预测场、掩码**保存为
   `raw/test_arrays.npz`。有了它，原先"必须重跑模型才能重绘"的 6 张图
   （场对比、parity、空间误差、Cp、散度）都可以离线重画，不再依赖权重与数据集。
3. 规范固定（gauge-fixed）压力分析的结果写进 `metrics/pressure_gauge.json`，
   不再只打印到屏幕。

用法
----
`--data-root` 可省略（默认取项目根目录的兄弟目录 `../dataset`），`--ckpt auto`
会自动在输出根下找最近一次运行产出的 `best.pth`：
::

    # 最省事：自动找最近一次训练的 best.pth
    python evaluate.py --config configs/eval_cloud.yaml --ckpt auto

    # 显式指定权重
    python evaluate.py --config configs/eval_cloud.yaml \\
        --ckpt outputs/output_20260829_161500/checkpoints/best.pth

产物（均在输出目录内，见运行结束打印的清单）
------------------------------------------
::

    config_resolved.yaml      本次生效配置
    logs/run.log              完整日志（控制台同内容）
    metrics/history.json      训练曲线数据（若评估的是一次训练产物）
    metrics/metrics.csv       逐样本相对 L2（含 centred-p）+ 工况（Ux/Uy/speed/alpha_deg/shear）
    metrics/forces.csv        逐样本 CL/CD 真值与预测 + alpha/Uinf/弦长像素/闭合残差
    metrics/metrics_summary.json  汇总指标（参数量、延迟、误差均值/中位数）
    metrics/pressure_gauge.json   压力规范自由度分解（去均值前后误差、datum 相关性）
    raw/test_arrays.npz       测试集真值/预测/掩码原始数组（离线重画全部图表所需）
    raw/test_meta.csv         测试集样本的工况元数据
    figures/*.png             全部论文级图表（300 dpi）
    manifest.json / outputs.txt  产物清单

环境变量：FNO_PROJECT_ROOT / FNO_DATA_ROOT / FNO_OUTPUT_ROOT / FNO_CACHE_DIR
退出码：0 成功；1 运行异常；130 被中断。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_dataloaders
from models import build_model
from models.msfno import count_parameters
from utils import (RunManager, load_config, prepare_config, run_main, save_config,
                   set_seed, denormalize, rel_l2_np)
from utils.runtime import install_signal_handlers, log_section
from viz import (plot_field_comparison, plot_error_histograms,
                 plot_condition_comparison, plot_error_vs_param,
                 plot_parity_scatter, plot_parity_centered,
                 plot_spatial_error_maps, plot_error_cdf,
                 plot_grouped_box, plot_divergence_map, plot_velocity_profiles,
                 plot_cp_profile, plot_forces_scatter, FIELD_LABELS)

try:
    from scipy.ndimage import distance_transform_edt, binary_erosion, map_coordinates
    _HAS_SCIPY = True
except Exception:      # pragma: no cover
    _HAS_SCIPY = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt


# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_inference(model, loader, device):
    """跑完整个测试集，返回归一化空间的 pred/true/mask + 元数据。"""
    preds, trues, masks, metas, files = [], [], [], [], []
    for batch in loader:
        x = batch["x"].to(device)
        cond = batch["cond"].to(device)
        pred = model(x, cond).cpu().numpy()
        preds.append(pred)
        trues.append(batch["y"].numpy())
        masks.append(batch["mask"].numpy())
        metas.extend(batch["meta"])
        files.extend(batch["file"])
    return (np.concatenate(preds), np.concatenate(trues),
            np.concatenate(masks), metas, files)


def measure_latency(model, loader, device, n_warm=2, n_rep=5):
    """推理耗时：返回 (batch 摊销每样本秒, batch=1 单样本秒, batch 大小)。

    batch 摊销值对应论文 0.12 s/sample 的吞吐口径；batch=1 才是单查询延迟
    （回应 R2-minor1 / R6-Q14）。两者均仅含 PyTorch 前向，不含数据预处理。
    """
    model.eval()
    batch = next(iter(loader))
    x = batch["x"].to(device)
    cond = batch["cond"].to(device)

    def _time(xx, cc):
        with torch.no_grad():
            for _ in range(n_warm):
                model(xx, cc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n_rep):
                model(xx, cc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            return (time.time() - t0) / n_rep

    dt_batch = _time(x, cond)
    dt_single = _time(x[:1], cond[:1])
    return dt_batch / x.shape[0], dt_single, int(x.shape[0])


def _sdf(mask):
    if not _HAS_SCIPY:
        return np.zeros_like(mask, dtype=np.float32)
    solid = mask > 0.5
    if solid.all() or (~solid).all():
        return np.zeros_like(mask, dtype=np.float32)
    return (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)


def compute_forces(p, mask, aoa, Uinf, rho=1.0, return_diag=False):
    """由压力场沿**闭合轮廓**积分估算压力 CL/CD（无粘性剪切，离散近似，排序量）。

    修正（回应 R2-3/R5-5/R6-Q9）：
      * 用 marching-squares 提取 sdf=0 闭合轮廓，沿轮廓以真实弧长 ds 与外法向积分，
        闭合多边形满足 Σn·ds=0，故对压力常数平移严格不变（规范不变）；
      * aoa 须为**真实攻角（度）= atan2(Uy,Ux)**，Uinf 须为**真实来流速度 = hypot(Ux,Uy)**
        （调用处负责换算；旧版误把 Uy 当角度、Ux 当速度）；
      * 风向轴投影：CD = Fx·cosα + Fy·sinα，CL = −Fx·sinα + Fy·cosα。
    弦长以像素计（公共尺度因子，不影响 R²/排序）；量级为离散积分单位，非绝对气动数据。
    return_diag=True 时额外返回 {chord_px, q, closure_x, closure_y}，供逐样本闭合性核查。
    """
    def _empty():
        nan = float("nan")
        return (nan, nan, {}) if return_diag else (nan, nan)

    solid = mask > 0.5
    if solid.all() or (~solid).all() or not _HAS_SCIPY:
        return _empty()
    sdf = _sdf(mask)
    cs = _plt.contour(sdf, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    _plt.close(cs.figure)
    if not segs:
        return _empty()
    v = np.asarray(max(segs, key=lambda s: len(s)))
    if len(v) < 4:
        return _empty()
    gy, gx = np.gradient(sdf)
    Fx = Fy = Sx = Sy = 0.0
    for i in range(len(v) - 1):
        x0, y0 = v[i]; x1, y1 = v[i + 1]
        dx, dy = x1 - x0, y1 - y0
        ds = float(np.hypot(dx, dy))
        if ds < 1e-9:
            continue
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pm = float(map_coordinates(p, [[my], [mx]], order=1, mode="nearest")[0])
        nx, ny = dy / ds, -dx / ds
        gxm = float(map_coordinates(gx, [[my], [mx]], order=1, mode="nearest")[0])
        gym = float(map_coordinates(gy, [[my], [mx]], order=1, mode="nearest")[0])
        if nx * gxm + ny * gym < 0:
            nx, ny = -nx, -ny
        Fx += pm * nx * ds; Fy += pm * ny * ds
        Sx += nx * ds; Sy += ny * ds
    a = np.deg2rad(aoa)
    L = -Fx * np.sin(a) + Fy * np.cos(a)
    D = Fx * np.cos(a) + Fy * np.sin(a)
    xbody = np.where(solid.any(axis=0))[0]
    chord = max(float(xbody.max() - xbody.min()), 1.0)
    q = 0.5 * rho * Uinf ** 2 + 1e-12
    cl, cd = L / (q * chord), D / (q * chord)
    if return_diag:
        return cl, cd, {"chord_px": chord, "q": q, "closure_x": Sx, "closure_y": Sy}
    return cl, cd


def gauge_analysis(pp, tt, masks, metas):
    """压力误差的规范自由度（gauge freedom）分解。

    不可压 RANS 的压力基准是任意的，逐样本均值差属于不可学习的规范自由度，
    会主导原始 rel L2。这里把误差拆成"DC 偏移"与"中心化残差"两部分。
    """
    N = len(masks)
    dc, rel_raw, rel_ctr, mean_t, mean_p = [], [], [], [], []
    ss_res = ss_tot = ss_res_c = ss_tot_c = 0.0
    for i in range(N):
        m = masks[i] < 0.5
        t, p = tt[i][m], pp[i][m]
        d = float(p.mean() - t.mean())
        dc.append(d)
        mean_t.append(float(t.mean()))
        mean_p.append(float(p.mean()))
        num_raw = float(((p - t) ** 2).sum())
        pc, tc = p - p.mean(), t - t.mean()
        num_ctr = float(((pc - tc) ** 2).sum())
        den = float((t ** 2).sum())
        den_c = float((tc ** 2).sum())
        rel_raw.append(float(np.sqrt(num_raw / (den + 1e-12))))
        rel_ctr.append(float(np.sqrt(num_ctr / (den_c + 1e-12))))
        ss_res += num_raw
        ss_tot += float(((t - t.mean()) ** 2).sum())
        ss_res_c += num_ctr
        ss_tot_c += den_c
    mean_t = np.array(mean_t)
    mean_p = np.array(mean_p)
    q = np.array([0.5 * float(m["speed"]) ** 2 + 1e-12 for m in metas])
    uy = np.array([float(m["aoa"]) for m in metas])
    alpha = np.array([float(m["alpha_deg"]) for m in metas])
    shear = np.array([float(m["shear"]) for m in metas])
    return {
        "n_test": N,
        "rel_l2_p_raw_mean": float(np.mean(rel_raw)),
        "rel_l2_p_raw_median": float(np.median(rel_raw)),
        "rel_l2_p_centered_mean": float(np.mean(rel_ctr)),
        "rel_l2_p_centered_median": float(np.median(rel_ctr)),
        "dc_offset_mean_abs": float(np.abs(np.array(dc)).mean()),
        "mean_level_pearson": float(np.corrcoef(mean_t, mean_p)[0, 1]),
        "mean_level_R2": float(1 - ((mean_p - mean_t) ** 2).sum()
                               / (((mean_t - mean_t.mean()) ** 2).sum() + 1e-12)),
        "pooled_R2_raw": float(1 - ss_res / (ss_tot + 1e-12)),
        "pooled_R2_centered": float(1 - ss_res_c / (ss_tot_c + 1e-12)),
        "datum_corr_with_q": float(np.corrcoef(mean_t, q)[0, 1]),
        "datum_corr_with_uy": float(np.corrcoef(mean_t, uy)[0, 1]),
        "datum_corr_with_alpha": float(np.corrcoef(mean_t, alpha)[0, 1]),
        "datum_corr_with_shear": float(np.corrcoef(mean_t, shear)[0, 1]),
    }


# --------------------------------------------------------------------------- #
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GeoMSFNO 测试集评估（云端友好：相对路径 + 自动输出目录）")
    ap.add_argument("--config", required=True, help="YAML 配置文件（相对项目根亦可）")
    ap.add_argument("--ckpt", required=True,
                    help="模型权重路径；为 auto 时自动在输出根下查找最近的 best.pth")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录（默认 <项目根>/outputs）")
    ap.add_argument("--norm-stats", default=None,
                    help="归一化统计 JSON；默认随检查点目录一起查找，找不到则用 <输出目录>/norm_stats.json")
    ap.add_argument("--cache-dir", default=None, help="预计算缓存目录（可选）")
    ap.add_argument("--tag", default=None, help="输出目录名后缀")
    ap.add_argument("--device", default=None, help="强制设备，如 cuda:0 / cpu")
    ap.add_argument("--num-vis-cases", type=int, default=None,
                    help="逐样本云图数量（覆盖配置 eval.num_vis_cases）")
    ap.add_argument("--save-raw", dest="save_raw", action="store_true", default=True,
                    help="保存测试集原始数组 raw/test_arrays.npz（默认开启）")
    ap.add_argument("--no-save-raw", dest="save_raw", action="store_false",
                    help="不保存原始数组（省磁盘）")
    ap.add_argument("--skip-resolution-transfer", action="store_true",
                    help="跳过 64×64 零样本分辨率迁移（省时间；论文 Table 3 需要它）")
    return ap


def _resolve_ckpt(spec: str, mgr: RunManager) -> Path:
    """解析权重路径：`auto` 时在输出根下找最近一次运行的 best.pth。"""
    if spec.lower() != "auto":
        p = Path(spec)
        p = p if p.is_absolute() else (mgr.project_root / p)
        if not p.exists():
            raise FileNotFoundError(f"权重文件不存在：{p}")
        return p.resolve()
    cands = sorted((mgr.root.parent if mgr.root.parent.exists() else mgr.project_root
                    ).glob("output_*/checkpoints/best.pth"))
    if not cands:
        raise FileNotFoundError(
            f"未在 {mgr.root.parent} 下找到任何 output_*/checkpoints/best.pth，"
            f"请用 --ckpt 显式指定权重路径")
    return cands[-1].resolve()


def main() -> int:
    args = build_argparser().parse_args()
    ckpt = None

    mgr = RunManager(output_root=args.output_root, tag=args.tag or "eval")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        cfg = load_config(args.config)
        ckpt = _resolve_ckpt(args.ckpt, mgr)
        logger.info("权重文件：%s", ckpt)

        # 归一化统计：优先显式指定 → 权重同级目录 → 输出目录
        norm_stats = args.norm_stats
        if norm_stats is None:
            for cand in (ckpt.parent.parent / "norm_stats.json", mgr.root / "norm_stats.json"):
                if cand.exists():
                    norm_stats = str(cand)
                    break
            if norm_stats:
                logger.info("复用归一化统计：%s", norm_stats)

        cfg = prepare_config(cfg, mgr, data_root=args.data_root,
                             cache_dir=args.cache_dir, norm_stats=norm_stats)
        if args.num_vis_cases is not None:
            cfg.setdefault("eval", {})["num_vis_cases"] = args.num_vis_cases
        set_seed(cfg.get("seed", 0))
        np.random.seed(cfg.get("seed", 0))      # parity 图有随机下采样，固定种子保证可复现
        save_config(cfg, mgr.root / "config_resolved.yaml")
        mgr.add(mgr.root / "config_resolved.yaml", "本次运行实际生效的完整配置", "config")

        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("device = %s | torch %s", device, torch.__version__)

        fig_dir = mgr.figures
        for sub in ("field_compare", "cp_profile", "velocity_profiles", "divergence"):
            (fig_dir / sub).mkdir(parents=True, exist_ok=True)

        # ---- 数据 ----
        log_section(logger, "构建数据管道")
        loaders = build_dataloaders(cfg)
        norm = loaders.norm_stats

        # ---- 模型 ----
        model = build_model(cfg).to(device)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        try:
            model.load_state_dict(ck["model"])
        except KeyError as e:
            raise KeyError(
                f"权重文件缺少 'model' 字段（内容为 {list(ck.keys())}）。"
                f"请确认传入的是本项目保存的 .pth，而不是 torch.save(model) 的原始对象") from e
        model.eval()
        logger.info("模型参数量：%.3f M", count_parameters(model) / 1e6)

        # ---- 推理 ----
        log_section(logger, "测试集推理")
        t0 = time.time()
        preds, trues, masks, metas, files = run_inference(model, loaders.test, device)
        N = len(files)
        logger.info("推理完成：%d 个样本，用时 %.1f s", N, time.time() - t0)

        # ---- 反归一化 ----
        preds_phys = np.stack([[denormalize(preds[i, c], norm, FIELD_LABELS[c])
                                for c in range(3)] for i in range(N)]).astype(np.float32)
        trues_phys = np.stack([[denormalize(trues[i, c], norm, FIELD_LABELS[c])
                                for c in range(3)] for i in range(N)]).astype(np.float32)

        # ---- 逐样本误差与气动力 ----
        records, force_rows = [], []
        errors = {f: [] for f in FIELD_LABELS}
        for i in range(N):
            mask = masks[i]
            meta = metas[i]
            per = []
            for c, name in enumerate(FIELD_LABELS):
                e = rel_l2_np(preds_phys[i, c], trues_phys[i, c], mask)
                errors[name].append(e)
                per.append(e)
            fluid = mask < 0.5
            pc = preds_phys[i, 0] - preds_phys[i, 0][fluid].mean()
            tc = trues_phys[i, 0] - trues_phys[i, 0][fluid].mean()
            e_pc = rel_l2_np(pc, tc, mask)
            records.append({"file": files[i], "airfoil": meta["airfoil"],
                            "velocity": meta["velocity"], "aoa": meta["aoa"],
                            "speed": meta["speed"], "alpha_deg": meta["alpha_deg"],
                            "shear": meta["shear"],
                            "rel_l2_p": per[0], "rel_l2_u": per[1],
                            "rel_l2_v": per[2], "rel_l2_mean": float(np.mean(per)),
                            "rel_l2_p_centered": e_pc})
            # 真实攻角与来流速度（meta["aoa"]=Uy, meta["velocity"]=Ux，单位 m/s）
            _ux, _uy = float(meta["velocity"]), float(meta["aoa"])
            _alpha = float(np.degrees(np.arctan2(_uy, _ux)))
            _uinf = float(np.hypot(_ux, _uy))
            cl_t, cd_t, diag = compute_forces(trues_phys[i, 0], mask, _alpha, _uinf,
                                              return_diag=True)
            cl_p, cd_p = compute_forces(preds_phys[i, 0], mask, _alpha, _uinf)
            force_rows.append({"file": files[i], "airfoil": meta["airfoil"],
                               "alpha_deg": _alpha, "Uinf": _uinf,
                               "chord_px": diag.get("chord_px"),
                               "closure_x": diag.get("closure_x"),
                               "closure_y": diag.get("closure_y"),
                               "CL_true": cl_t, "CL_pred": cl_p,
                               "CD_true": cd_t, "CD_pred": cd_p})

        df = pd.DataFrame(records)
        fdf = pd.DataFrame(force_rows)
        df.to_csv(mgr.metrics / "metrics.csv", index=False)
        fdf.to_csv(mgr.metrics / "forces.csv", index=False)
        mgr.add(mgr.metrics / "metrics.csv", "逐样本相对 L2 误差与工况", "table")
        mgr.add(mgr.metrics / "forces.csv", "逐样本 CL/CD 真值与预测", "table")

        # ---- 论文 headline 补充指标（pattern/幅值比/prms-q/64×64 迁移），统一口径 ----
        from utils.field_metrics import (pressure_pattern_stats, prms_over_q_stats,
                                         resolution_transfer)
        paper = {}
        paper.update(pressure_pattern_stats(preds_phys[:, 0], trues_phys[:, 0], masks))
        paper.update(prms_over_q_stats(trues_phys[:, 0], masks, metas))
        logger.info("压力 pattern 相关 median=%.4f | 幅值比 median=%.4f",
                    paper["pressure_pattern_corr_median"], paper["pressure_std_ratio_median"])
        if args.skip_resolution_transfer:
            logger.info("已跳过 64×64 零样本分辨率迁移")
        else:
            paper.update(resolution_transfer(model, loaders.test.dataset, norm, device, grid=64))
            logger.info("64×64 迁移误差（中位数）：p=%.4f u=%.4f v=%.4f",
                        paper["rel_l2_p_64_median"], paper["rel_l2_u_64_median"],
                        paper["rel_l2_v_64_median"])
        (mgr.metrics / "paper_metrics.json").write_text(
            json.dumps(paper, indent=2), encoding="utf-8")
        mgr.add(mgr.metrics / "paper_metrics.json",
                "论文 headline 补充指标（pattern/幅值比/prms-q/64×64 迁移）", "metrics")

        # ---- 汇总指标 ----
        lat_batch, lat_single, lat_bs = measure_latency(model, loaders.test, device)
        summary = {"n_test": N,
                   "n_params": int(count_parameters(model)),
                   "ckpt": str(ckpt),
                   "device": str(device),
                   "latency_per_sample_sec": lat_batch,
                   "latency_batch_size": lat_bs,
                   "latency_batch1_sec": lat_single}
        summary.update(paper)
        for name in FIELD_LABELS + ["mean"]:
            col = f"rel_l2_{name}" if name != "mean" else "rel_l2_mean"
            summary[f"rel_l2_{name}_mean"] = float(df[col].mean())
            summary[f"rel_l2_{name}_median"] = float(df[col].median())
        for key in ("CL", "CD"):
            m = fdf[f"{key}_true"].notna()
            if m.any():
                t, p = fdf.loc[m, f"{key}_true"].values, fdf.loc[m, f"{key}_pred"].values
                summary[f"{key}_abs_err_mean"] = float(np.abs(t - p).mean())
                ss_res = float(((t - p) ** 2).sum())
                ss_tot = float(((t - t.mean()) ** 2).sum())
                summary[f"{key}_R2"] = 1.0 - ss_res / (ss_tot + 1e-12)
                summary[f"{key}_pearson"] = float(np.corrcoef(t, p)[0, 1])
        (mgr.metrics / "metrics_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        mgr.add(mgr.metrics / "metrics_summary.json", "汇总指标（误差/参数量/延迟/CL-CD R²）", "metrics")
        logger.info("汇总指标：%s", json.dumps(summary, indent=2))

        # ---- 压力规范自由度分析 ----
        try:
            gauge = gauge_analysis(preds_phys[:, 0], trues_phys[:, 0], masks, metas)
            (mgr.metrics / "pressure_gauge.json").write_text(
                json.dumps(gauge, indent=2), encoding="utf-8")
            mgr.add(mgr.metrics / "pressure_gauge.json",
                    "压力规范自由度分解（去均值前后误差、datum 相关性）", "metrics")
            logger.info("规范固定后压力 rel L2：raw=%.4f → centered=%.4f（中位数）",
                        gauge["rel_l2_p_raw_median"], gauge["rel_l2_p_centered_median"])
        except Exception as e:
            logger.warning("压力规范分析失败（不影响其它结果）：%s", e)

        # ---- 原始数据落盘（离线重画全部图表的关键）----
        if args.save_raw:
            meta_rows = pd.DataFrame([{"file": files[i], "airfoil": metas[i]["airfoil"],
                                       "velocity": metas[i]["velocity"],
                                       "aoa": metas[i]["aoa"],
                                       "speed": metas[i]["speed"],
                                       "alpha_deg": metas[i]["alpha_deg"],
                                       "shear": metas[i]["shear"]}
                                      for i in range(N)])
            meta_rows.to_csv(mgr.raw / "test_meta.csv", index=False)
            np.savez_compressed(
                mgr.raw / "test_arrays.npz",
                pred=preds_phys, true=trues_phys,
                mask=masks.astype(np.float32),
                files=np.array(files),
                fields=np.array(FIELD_LABELS))
            mgr.add(mgr.raw / "test_arrays.npz",
                    "测试集原始数组 pred/true/mask（离线重画全部图表所需）", "array")
            mgr.add(mgr.raw / "test_meta.csv", "测试集样本名称与工况元数据", "table")

        # ---- 图表 ----
        log_section(logger, "生成图表")
        def _safe(fn, *a, **k):
            try:
                fn(*a, **k)
                return True
            except Exception as e:
                logger.warning("绘图失败 %s：%s", fn.__name__, e)
                return False

        nvis = min(int(cfg.get("eval", {}).get("num_vis_cases", 3)), N)
        for i in range(nvis):
            _safe(plot_field_comparison, trues_phys[i], preds_phys[i], masks[i],
                  fig_dir / "field_compare" / f"{files[i]}.png", files[i])
        _safe(plot_parity_scatter, trues_phys, preds_phys, masks, fig_dir / "parity.png")
        _safe(plot_parity_centered, trues_phys[:, 0], preds_phys[:, 0], masks,
              fig_dir / "parity_centered.png")
        _safe(plot_spatial_error_maps, trues_phys, preds_phys, masks,
              fig_dir / "spatial_error.png")
        _safe(plot_spatial_error_maps, trues_phys, preds_phys, masks,
              fig_dir / "spatial_error_gauge_centered.png", center_pressure=True)
        _safe(plot_error_histograms, {k: np.array(v) for k, v in errors.items()},
              fig_dir / "error_hist.png")
        _safe(plot_error_cdf, {k: np.array(v) for k, v in errors.items()},
              fig_dir / "error_cdf.png")
        _safe(plot_condition_comparison, df, fig_dir / "error_vs_velocity.png",
              "velocity", "$U_x$ (m/s)")
        _safe(plot_condition_comparison, df, fig_dir / "error_vs_uy.png",
              "aoa", "$U_y$ (m/s)")
        _safe(plot_condition_comparison, df, fig_dir / "error_vs_speed.png",
              "speed", "$U_\\infty$ (m/s)")
        _safe(plot_condition_comparison, df, fig_dir / "error_vs_aoa.png",
              "alpha_deg", "Angle of attack (deg)")
        _safe(plot_error_vs_param, df, fig_dir / "error_overall_vs_velocity.png",
              "velocity", "$U_x$ (m/s)")
        _safe(plot_error_vs_param, df, fig_dir / "error_overall_vs_speed.png",
              "speed", "$U_\\infty$ (m/s)")
        _safe(plot_grouped_box, df, fig_dir / "box_by_airfoil.png", "airfoil", 12)
        _safe(plot_forces_scatter, fdf, fig_dir / "forces.png")
        for i in range(nvis):
            _safe(plot_cp_profile, trues_phys[i, 0], preds_phys[i, 0], masks[i], metas[i],
                  fig_dir / "cp_profile" / f"{files[i]}.png", files[i])
            _safe(plot_velocity_profiles, trues_phys[i, 1], trues_phys[i, 2],
                  preds_phys[i, 1], preds_phys[i, 2], masks[i],
                  fig_dir / "velocity_profiles" / f"{files[i]}.png", files[i])
            _safe(plot_divergence_map, trues_phys[i, 1], trues_phys[i, 2],
                  preds_phys[i, 1], preds_phys[i, 2], masks[i],
                  fig_dir / "divergence" / f"{files[i]}.png", files[i])

        message = (f"评估完成：{N} 个测试样本，"
                   f"rel L2 中位数 p={summary['rel_l2_p_median']:.4f} "
                   f"u={summary['rel_l2_u_median']:.4f} v={summary['rel_l2_v_median']:.4f}")
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断（Ctrl-C）"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("评估失败：%s", e)
        return 1
    finally:
        if mgr.is_main:
            mgr.finish(status=status, message=message)


if __name__ == "__main__":
    sys.exit(run_main(main))
