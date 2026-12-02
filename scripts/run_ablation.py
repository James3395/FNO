"""消融/基线实验运行器：训练各变体，并用各自 best.ckpt 在测试集上按物理口径评估。

变体覆盖：架构消融（多尺度/局部旁路/FiLM）、基线（pure FNO / U-Net / MLP）、
损失消融（梯度项/连续性项/近壁加权）、压力重参数化、多种子统计。

用法（`--data-root` 可省略，默认取项目根目录的兄弟目录 `../dataset`）::

    # 全量跑完所有变体
    python scripts/run_ablation.py --base configs/cloud_ablation.yaml

    # 复用主实验的归一化统计（省一次统计时间）
    python scripts/run_ablation.py --base configs/cloud_ablation.yaml \\
        --norm-stats outputs/output_20260829_161500/norm_stats.json

    # 只跑指定变体 / 多种子
    python scripts/run_ablation.py --base configs/cloud_ablation.yaml \\
        --variants UNet MLP
    python scripts/run_ablation.py --base configs/cloud_ablation.yaml \\
        --variants GeoMSFNO_full --seeds 1 2

    # 小样本冒烟（先验证能跑通再上全量）
    python scripts/run_ablation.py --base configs/debug.yaml \\
        --variants MLP --epochs 1 --max-samples 64

特性：
    * 断点续跑——已完成的变体自动跳过，中断后重跑同一条命令即可继续；
    * 每个变体训练完立刻写盘 `ablation_results.json`，中途被 kill 不丢结果；
    * 单个变体失败不会中断整批，失败原因记录在 JSON 的 `<变体>__error` 字段；
    * **权重默认保留**（best.pth 留在各变体目录），供场图/力/Cp/跨分辨率重生成；
      仅 --delete-ckpt 或 checkpoint.delete_after_eval=true 时删除；
    * 逐样本指标 CSV 默认落盘（per_sample_metrics.csv），供 gate_superiority.py 配对统计；
    * 注意：data.split_seed 未设时划分随 cfg.seed 变化（与 2026-11 套件一致）；
      若希望多种子只变初始化、划分固定，设 data.split_seed=0。

产物（输出目录内）：
    ablation/ablation_results.json   各变体的测试集误差、参数量、最优验证误差
    ablation/ablation_summary.csv    同上内容的表格版
    ablation/ablation_bar.png        对比柱状图
    ablation/<变体>/                 该变体的训练产物（配置/曲线/权重/逐样本指标/划分清单）
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import build_dataloaders
from data.dataset import _dyn_q
from engine import Trainer
from models import build_model
from models.msfno import count_parameters
from utils import (RunManager, denormalize, dist, load_config, prepare_config,
                   rel_l2_np, run_main, save_config, set_seed)
from utils.runtime import install_signal_handlers, log_section
from viz import plot_ablation_bar, FIELD_LABELS

# 变体定义：键为变体名，值为 {"model": {...}, "loss": {...}, "data": {...}} 分段覆盖
VARIANTS = {
    # ---- 主模型与架构消融 ----
    "GeoMSFNO_full":    {},
    "wo_multiscale":    {"model": {"use_multiscale": False}},
    "wo_local_bypass":  {"model": {"use_local_bypass": False}},
    "wo_film":          {"model": {"use_film": False}},
    # ---- 基线 ----
    "pure_FNO":         {"model": {"use_multiscale": False, "use_local_bypass": False,
                                    "use_film": False}},
    "UNet":             {"model": {"arch": "unet"}},
    "MLP":              {"model": {"arch": "mlp"}},
    # ---- 损失消融 ----
    "wo_grad_loss":     {"loss": {"lambda_gradient": 0.0}},
    "wo_cont_loss":     {"loss": {"lambda_continuity": 0.0}},
    "wo_nearwall":      {"loss": {"near_wall_weight": 0.0}},
    # ---- 压力重参数化（压力基准是规范自由度，center 是关键修复）----
    "p_center":         {"data": {"p_transform": "center"}},
    "p_center_over_q":  {"data": {"p_transform": "center_over_q"}},
    "p_over_q":         {"data": {"p_transform": "over_q"}},
    # ---- 容量匹配对照（响应 R2-6 / R5-2 / R6-Q8：分离容量与机制）----
    # 单尺度 FNO，width/modes 调到与全模型 ~74.8M 同容量（复数按 1 计，与主模型同口径）
    "fno_capmatch":     {"model": {"use_multiscale": False, "use_local_bypass": False,
                                    "use_film": False, "width": 73, "modes1": 48, "modes2": 48}},
    # 容量匹配的单高截断分支（保留旁路/FiLM/SDF），检验多分支互补性（R6-Q3）
    "single_high":      {"model": {"use_multiscale": False, "width": 73,
                                    "modes1": 48, "modes2": 48}},
    # ---- 融合机制对照（响应 R6-Q4 / R2-6：固定融合 vs 学习门控）----
    "fusion_uniform":   {"model": {"fusion_mode": "uniform"}},   # 固定 1/K
    "fusion_global":    {"model": {"fusion_mode": "global"}},    # 学习全局权重（无空间自适应）
    "fusion_coord":     {"model": {"fusion_mode": "coord"}},     # 坐标条件门控
    # ---- 分支互补性消融（响应 R6-Q3：逐分支移除）----
    "branch_no12":      {"model": {"modes_list": [[24, 24], [48, 48]]}},
    "branch_no24":      {"model": {"modes_list": [[12, 12], [48, 48]]}},
    "branch_no48":      {"model": {"modes_list": [[12, 12], [24, 24]]}},
    # ---- 几何编码消融（响应 R2-6：SDF 独立贡献）----
    "wo_sdf":           {"model": {"use_sdf": False}},
    # ---- 连续性损失物理尺度修正对照（响应 R2-7 / R6-Q1）----
    # 默认（论文 legacy 口径）为标准化空间散度；此变体恢复物理尺度（su/sv/dx/dy + U_char）。
    # 与 2026-11 云端套件键的对应：套件 GeoMSFNO_full == 本变体；套件 full_stdcont == 默认 full。
    "full_physcont":    {"loss": {"continuity_physical": True}},
    # ---- 基线延长预算（响应 R2-6/R6-Q8：小容量基线在 50 epoch 仍未收敛，公平起见延长）----
    # 独立 tag，不覆盖 50-epoch 结果；两者并列报告
    "pure_FNO_long":    {"model": {"use_multiscale": False, "use_local_bypass": False,
                                    "use_film": False}, "train": {"epochs": 150}},
    "UNet_long":        {"model": {"arch": "unet"}, "train": {"epochs": 150}},
    "MLP_long":         {"model": {"arch": "mlp"}, "train": {"epochs": 150}},
    # ---- 修正解析敏感性重训（兑现回复 R2-2(e)：架构同全模型，仅 parse_filename 修正后训练）----
    # 由 run_correctparse.sh 在主套件结束后、服务器解析改正后单独运行
    "full_correctparse": {},
}


D_NEAR_PX = 5.0  # 近壁带厚度（像素）：到固体距离 <= 5px 的流体点为近壁，其余为远场


def _div_stats(u_phys, v_phys, mask, d_near=D_NEAR_PX):
    """返回 (全域, 近壁, 远场) 平均绝对物理散度（同一离散算子，坐标域 [-1,1]）。

    u,v: (H,W)。近壁 = 到固体距离 <= d_near 像素的流体点；远场 = 其余流体点。
    用同一算子分别统计预测/参考场，分离重采样误差与模型误差（回应 R2-7/R6-Q1）。
    """
    H, W = u_phys.shape
    dx = 2.0 / max(W - 1, 1)
    dy = 2.0 / max(H - 1, 1)
    dudx = (u_phys[:, 1:] - u_phys[:, :-1]) / dx
    dvdy = (v_phys[1:, :] - v_phys[:-1, :]) / dy
    div = dudx[:-1, :] + dvdy[:, :-1]
    fluid = mask[:-1, :-1] < 0.5
    dist = distance_transform_edt(~(mask > 0.5))[:-1, :-1]
    near = fluid & (dist <= d_near)
    bulk = fluid & (dist > d_near)

    def m(sel):
        return float(np.abs(div[sel]).mean()) if sel.any() else float("nan")

    return m(fluid), m(near), m(bulk)


def _div_abs_mean(u_phys, v_phys, mask):
    """流体域平均绝对物理散度（全域，向后兼容）。"""
    return _div_stats(u_phys, v_phys, mask)[0]


@torch.no_grad()
def eval_physical(model, loader, norm, device, p_transform="none",
                  records_path=None, d_near=D_NEAR_PX, hf_cutoff=12):
    """测试集物理口径评估：逐场 masked 相对 L2（mean/median）。

    统一评估协议（响应 R2-5 / R2-7 / R6-Q1 / R6-Q11）：除原始 rel L2 外，
    对所有变体一律额外报告
      * rel_l2_p_centered_*：逐样本去流体均值后的压力 rel L2（规范不变口径，
        与训练目标无关，可跨变体直接比较，避免 0.130 vs 0.477 的口径错配）；
      * div_abs_mean_pred / div_abs_mean_ref：预测场与参考场的流体域平均绝对
        物理散度（同一离散算子，分离重采样误差与模型误差）。

    门控优越性受控研究扩展（对称作用于所有变体，回应 R6-Q3）：
      * rel_l2_{p,u,v}_near / _bulk：近壁带 / 远场的区域相对 L2；
      * rel_l2_{p,u,v}_hf：高频（>mode hf_cutoff）残差相对 L2；
      * rel_grad_{p,u,v}：相对 H1 梯度误差；
      * rel_l2_p_centered_near / _bulk：规范不变压力的区域分解。
    records_path 非 None 时，把逐样本指标（含工况/翼型）写成 CSV，供配对统计。

    p_transform 口径：
      "over_q" : p 通道存的是 p/q，乘回动压 q 恢复物理压力再比（与主模型同口径）；
      "center" / "center_over_q" : 目标已是去均值（规范固定）压力，直接在变换空间评估。
    """
    from utils.field_metrics import per_field_extended

    model.eval()
    per = {f: [] for f in FIELD_LABELS}
    per_p_centered, div_pred, div_ref = [], [], []
    div_pred_near, div_pred_bulk, div_ref_near, div_ref_bulk = [], [], [], []
    ext_lists = {}
    records = []
    for batch in loader:
        x = batch["x"].to(device)
        cond = batch["cond"].to(device)
        pred = model(x, cond).cpu().numpy()
        y = batch["y"].numpy()
        mask = batch["mask"].numpy()
        metas = batch["meta"]
        files = batch["file"]
        for i in range(len(metas)):
            q = _dyn_q(metas[i]) if p_transform == "over_q" else 1.0
            phys = {}
            rec = {"file": files[i], "airfoil": metas[i]["airfoil"],
                   "velocity": metas[i]["velocity"], "aoa": metas[i]["aoa"],
                   "speed": metas[i]["speed"], "alpha_deg": metas[i]["alpha_deg"],
                   "shear": metas[i]["shear"]}
            for c, name in enumerate(FIELD_LABELS):
                scale = q if name == "p" else 1.0
                p_phys = denormalize(pred[i, c], norm, name) * scale
                t_phys = denormalize(y[i, c], norm, name) * scale
                phys[name] = (p_phys, t_phys)
                e = rel_l2_np(p_phys, t_phys, mask[i])
                per[name].append(e)
                rec[f"rel_l2_{name}"] = e
            # 规范不变压力误差（逐样本去流体均值）
            pp, tp = phys["p"]
            fluid = mask[i] < 0.5
            if fluid.any():
                pp_c = pp - pp[fluid].mean()
                tp_c = tp - tp[fluid].mean()
                epc = rel_l2_np(pp_c, tp_c, mask[i])
                per_p_centered.append(epc)
                rec["rel_l2_p_centered"] = epc
            # 物理散度（预测 vs 参考，同一算子；全域 + 近壁/远场分区）
            o, n, b = _div_stats(phys["u"][0], phys["v"][0], mask[i])
            div_pred.append(o); div_pred_near.append(n); div_pred_bulk.append(b)
            rec["div_pred"], rec["div_pred_near"], rec["div_pred_bulk"] = o, n, b
            o, n, b = _div_stats(phys["u"][1], phys["v"][1], mask[i])
            div_ref.append(o); div_ref_near.append(n); div_ref_bulk.append(b)
            rec["div_ref"], rec["div_ref_near"], rec["div_ref_bulk"] = o, n, b
            # 机制敏感扩展指标（近壁/远场/高频/梯度）
            ext = per_field_extended(phys, mask[i], d_near=d_near, hf_cutoff=hf_cutoff)
            for k, v in ext.items():
                ext_lists.setdefault(k, []).append(v)
                rec[k] = v
            records.append(rec)
    out = {}
    for name in FIELD_LABELS:
        v = np.array(per[name])
        out[f"rel_l2_{name}_mean"] = float(v.mean())
        out[f"rel_l2_{name}_median"] = float(np.median(v))
    out["rel_l2_overall_mean"] = float(np.mean([out[f"rel_l2_{n}_mean"] for n in FIELD_LABELS]))
    if per_p_centered:
        pc = np.array(per_p_centered)
        out["rel_l2_p_centered_mean"] = float(pc.mean())
        out["rel_l2_p_centered_median"] = float(np.median(pc))
    out["div_abs_mean_pred"] = float(np.mean(div_pred))
    out["div_abs_mean_ref"] = float(np.mean(div_ref))
    out["div_nearwall_pred"] = float(np.nanmean(div_pred_near))
    out["div_bulk_pred"] = float(np.nanmean(div_pred_bulk))
    out["div_nearwall_ref"] = float(np.nanmean(div_ref_near))
    out["div_bulk_ref"] = float(np.nanmean(div_ref_bulk))
    out["div_near_band_px"] = D_NEAR_PX
    # 扩展指标的均值（NaN 安全）
    for k, vals in ext_lists.items():
        out[f"{k}_mean"] = float(np.nanmean(vals))
    out["hf_cutoff"] = hf_cutoff
    if records_path is not None:
        import csv
        records_path = Path(records_path)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        cols = list(records[0].keys())
        with open(records_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(records)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="消融与基线实验运行器")
    ap.add_argument("--base", required=True, help="基础配置（架构/损失/训练的默认值）")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录")
    ap.add_argument("--cache-dir", default=None, help="预计算缓存目录")
    ap.add_argument("--norm-stats", default=None,
                    help="复用已算好的归一化统计（非数据变换变体可省一次统计）")
    ap.add_argument("--variants", nargs="*", default=None, help="只跑指定变体")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="多种子：每个变体按这些 seed 各训一次（输出名加 _sN）")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 epochs")
    ap.add_argument("--max-samples", dest="max_samples", type=int, default=None,
                    help="限制训练样本数（冒烟测试用）")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu")
    ap.add_argument("--tag", default="ablation", help="输出目录名后缀")
    ap.add_argument("--resume-dir", dest="resume_dir", default=None,
                    help="固定输出目录（跨重启续跑）：结果累积写入 <dir>/ablation/ablation_results.json，"
                         "已完成变体自动跳过；不填则每次新建时间戳目录")
    ap.add_argument("--set", dest="overrides", nargs="*", default=[],
                    help="覆盖基础配置，形如 train.batch_size=32（可多个，作用于所有变体）")
    ap.add_argument("--delete-ckpt", action="store_true",
                    help="评估后删除权重以省磁盘（默认保留；删除后无法重绘场图/力/Cp/跨分辨率）")
    ap.add_argument("--per-sample", dest="per_sample", action="store_true", default=True,
                    help="落盘逐样本指标 CSV（默认开；供 gate_superiority.py 配对统计）")
    ap.add_argument("--no-per-sample", dest="per_sample", action="store_false",
                    help="关闭逐样本落盘")
    ap.add_argument("--hf-cutoff", dest="hf_cutoff", type=int, default=12,
                    help="高频误差的 Fourier 低通截断（默认 12，对应最低谱支）")
    ap.add_argument("--d-near", dest="d_near", type=float, default=D_NEAR_PX,
                    help="近壁带厚度（像素，默认 5）")
    args = ap.parse_args()

    dist.init_distributed(backend="nccl")
    mgr = RunManager(output_root=args.output_root, tag=args.tag or "ablation")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        base = load_config(args.base)
        # 应用 --set 覆盖（点分路径，值按字面量解析，失败则作字符串）
        for ov in args.overrides:
            if "=" not in ov:
                raise ValueError(f"--set 需 key=value 形式：{ov}")
            key, val = ov.split("=", 1)
            try:
                val = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                pass
            parts = key.split(".")
            node = base
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = val
            logger.info("覆盖配置 %s = %r", key, val)
        device = torch.device(args.device or
                              ("cuda" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and dist.get_world_size() > 1:
            device = torch.device(f"cuda:{dist.get_local_rank()}")
        logger.info("device = %s | world_size = %d", device, dist.get_world_size())

        out_root = mgr.root / "ablation"
        if args.resume_dir:
            # 续跑模式：把结果累积到固定目录，跳过其中已完成的变体
            out_root = Path(args.resume_dir).expanduser().resolve() / "ablation"
            logger.info("续跑模式：结果目录固定为 %s", out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        results_file = out_root / "ablation_results.json"
        results = {}
        if results_file.exists():
            results = json.loads(results_file.read_text(encoding="utf-8"))
            logger.info("检测到已有结果，将跳过已完成的 %d 个变体", len(results))

        names = args.variants or list(VARIANTS)
        unknown = [n for n in names if n not in VARIANTS]
        if unknown:
            raise ValueError(f"未知变体 {unknown}。可选：{list(VARIANTS)}")

        n_ok = n_skip = n_fail = 0
        for name in names:
            for sd in (args.seeds or [None]):
                tag = f"{name}_s{sd}" if sd is not None else name
                if tag in results:
                    logger.info("[%s] 已完成，跳过", tag)
                    n_skip += 1
                    continue
                log_section(logger, f"变体 {tag}", char="-")
                try:
                    cfg = copy.deepcopy(base)
                    for sect, over in VARIANTS[name].items():
                        cfg.setdefault(sect, {}).update(over)
                    if sd is not None:
                        cfg["seed"] = sd
                    if args.epochs:
                        cfg["train"]["epochs"] = args.epochs
                    if args.max_samples:
                        cfg["data"]["max_samples"] = args.max_samples

                    run_dir = out_root / tag
                    run_dir.mkdir(parents=True, exist_ok=True)
                    cfg.setdefault("paths", {})
                    cfg["paths"]["run_root"] = str(run_dir)
                    norm_dst = run_dir / "norm_stats.json"

                    # 归一化统计：可复用主实验的（仅当变体未改动数据变换且非多种子）
                    reuse = (args.norm_stats and sd is None
                             and "data" not in VARIANTS[name]
                             and Path(args.norm_stats).exists())
                    cfg = prepare_config(
                        cfg, mgr, data_root=args.data_root, cache_dir=args.cache_dir,
                        norm_stats=str(args.norm_stats) if reuse else None)
                    if reuse:
                        shutil.copy(args.norm_stats, norm_dst)
                        cfg["paths"]["norm_stats"] = str(norm_dst)
                        cfg["data"]["norm_recompute"] = False
                    else:
                        cfg["paths"]["norm_stats"] = str(norm_dst)
                    set_seed(cfg.get("seed", 0))
                    save_config(cfg, run_dir / "config_resolved.yaml")

                    loaders = build_dataloaders(cfg)
                    trainer = Trainer(cfg, loaders, device, run_dir, logger=logger)
                    trainer.fit()

                    # 用 best.pth（而非最后一个 epoch）在测试集按物理口径评估
                    ptf = str(cfg["data"].get("p_transform", "none"))
                    model = build_model(cfg).to(device)
                    ck_path = run_dir / "checkpoints" / "best.pth"
                    if not ck_path.exists():
                        raise FileNotFoundError(f"未找到 best.pth：{ck_path}")
                    ck = torch.load(ck_path, map_location=device, weights_only=False)
                    model.load_state_dict(ck["model"])
                    res = eval_physical(model, loaders.test, loaders.norm_stats,
                                        device, p_transform=ptf,
                                        records_path=(run_dir / "per_sample_metrics.csv")
                                        if args.per_sample else None,
                                        d_near=args.d_near, hf_cutoff=args.hf_cutoff)
                    res["n_params"] = int(count_parameters(model))
                    res["best_val_rel_l2"] = float(trainer.best_val)
                    res["run_dir"] = str(run_dir.resolve())
                    results[tag] = res
                    n_ok += 1
                    logger.info("[%s] %s", tag, json.dumps(res, ensure_ascii=False))

                    # 权重默认保留：2026-11 云端事故中"评估后删权重"使全部 best.pth 永久丢失，
                    # 场图/力/Cp/跨分辨率评估无法重生成。仅显式 --delete-ckpt 或
                    # checkpoint.delete_after_eval=true 时才删除（磁盘紧张时自担风险）。
                    del model, ck, trainer
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    delete = args.delete_ckpt or cfg.get("checkpoint", {}).get("delete_after_eval", False)
                    if delete:
                        for fn in ("best.pth", "final.pth", "last.pth", "emergency.pth"):
                            fp = run_dir / "checkpoints" / fn
                            if fp.exists():
                                fp.unlink()
                        logger.info("[%s] 已删除权重文件以省磁盘（指标已保存）", tag)
                except Exception as e:
                    # 单个变体失败不中断整批，记录原因后续可单独重跑
                    n_fail += 1
                    results[f"{tag}__error"] = f"{type(e).__name__}: {e}"
                    logger.exception("[%s] 失败：%s", tag, e)
                finally:
                    results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

        # ---- 汇总 ----
        results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        mgr.add(results_file, "各变体测试集误差、参数量、最优验证误差", "metrics")
        try:
            import pandas as pd
            rows = [{"variant": k, **{kk: vv for kk, vv in v.items()
                                      if not isinstance(vv, (dict, list))}}
                    for k, v in results.items() if isinstance(v, dict) and "n_params" in v]
            if rows:
                csv_path = out_root / "ablation_summary.csv"
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                mgr.add(csv_path, "消融结果表格版", "table")
        except Exception as e:
            logger.warning("写出 CSV 汇总失败：%s", e)

        try:
            clean = {k: v for k, v in results.items() if isinstance(v, dict) and "n_params" in v}
            if clean:
                plot_ablation_bar(clean, out_root / "ablation_bar.png")
                mgr.add(out_root / "ablation_bar.png", "消融对比柱状图", "figure")
        except Exception as e:
            logger.warning("绘制消融柱状图失败（不影响数值结果）：%s", e)

        message = f"消融完成：成功 {n_ok}，跳过 {n_skip}，失败 {n_fail}"
        return 0 if n_fail == 0 else 1

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("消融运行失败：%s", e)
        return 1
    finally:
        if mgr.is_main:
            mgr.finish(status=status, message=message)
        try:
            dist.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(run_main(main))
