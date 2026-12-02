"""训练入口（支持 torchrun 多卡 DDP），云端可直接运行。

所有路径均为相对路径或环境变量，启动后自动创建输出目录
`<输出根>/output_YYYYMMDD_HHMMSS/`，训练产物全部写入其中，多次运行互不覆盖。

用法
----
数据集默认取「项目根目录的兄弟目录」(`../dataset`)，当前部署正好匹配，
因此下面的命令都省略了 `--data-root`。换机器时加上 `--data-root <路径>` 即可。

单卡全量::

    python train.py --config configs/cloud_full.yaml

4 卡 DDP::

    torchrun --nproc_per_node=4 train.py --config configs/cloud_full.yaml

冒烟测试（1 epoch，几十秒）::

    python train.py --config configs/debug.yaml --set train.epochs=1

从已有检查点续跑::

    python train.py --config configs/cloud_full.yaml \
        --resume outputs/output_20260829_161500/checkpoints/emergency.pth \
        --norm-stats outputs/output_20260829_161500/norm_stats.json

覆盖任意配置项::

    python train.py --config configs/cloud_full.yaml --set train.batch_size=32 train.epochs=10

环境变量（命令行参数优先级更高）
------------------------------
FNO_PROJECT_ROOT  项目根目录（默认本文件所在目录）
FNO_DATA_ROOT     数据集根目录
FNO_OUTPUT_ROOT   输出根目录（默认 `<项目根>/outputs`）
FNO_CACHE_DIR     预计算缓存目录（可选，不设则每次现场算 SDF）

退出码：0 成功；1 运行异常；130 被 Ctrl-C 中断；128+signum 被信号终止。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_dataloaders
from engine import Trainer
from utils import (RunManager, dist, load_config, prepare_config, run_main,
                   save_config, set_seed)
from utils.runtime import install_signal_handlers, log_section
from viz import plot_loss_curves


def apply_overrides(cfg: dict, pairs):
    """把 `--set a.b.c=值` 形式的覆盖应用到配置字典上（自动推断类型）。"""
    for kv in pairs or []:
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        keys = key.split(".")
        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        val_c = None
        for cast in (int, float):
            try:
                val_c = cast(val)
                break
            except ValueError:
                val_c = None
        if val.lower() in ("true", "false"):
            val_c = val.lower() == "true"
        elif val.lower() in ("null", "none"):
            val_c = None
        elif val_c is None:
            val_c = val
        d[keys[-1]] = val_c
    return cfg


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GeoMSFNO 训练入口（云端友好：相对路径 + 自动输出目录）")
    ap.add_argument("--config", required=True, help="YAML 配置文件（相对项目根亦可）")
    ap.add_argument("--set", nargs="*", default=[],
                    help="覆盖配置项，如 train.epochs=3 train.batch_size=16")
    ap.add_argument("--data-root", default=None,
                    help="数据集根目录（覆盖配置 data.root 与环境变量 FNO_DATA_ROOT）")
    ap.add_argument("--output-root", default=None,
                    help="输出根目录（覆盖环境变量 FNO_OUTPUT_ROOT，默认 <项目根>/outputs）")
    ap.add_argument("--cache-dir", default=None,
                    help="预计算缓存目录；为空则不使用缓存（每次现场计算 SDF）")
    ap.add_argument("--norm-stats", default=None,
                    help="复用已有归一化统计 JSON（续跑时必须与主实验一致）")
    ap.add_argument("--resume", default=None,
                    help="从检查点续跑（恢复权重/优化器/调度器/历史）")
    ap.add_argument("--tag", default=None,
                    help="输出目录名后缀，便于区分实验，如 smoke / seed1")
    ap.add_argument("--device", default=None,
                    help="强制指定设备，如 cuda:0 / cpu；默认自动选择")
    return ap


def main() -> int:
    args = build_argparser().parse_args()

    # 分布式初始化（torchrun 启动时生效，否则单进程）
    dist.init_distributed(backend="nccl")

    # 输出目录必须在解析配置前建好，因为配置里的路径要指向它
    mgr = RunManager(output_root=args.output_root, tag=args.tag)
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    if mgr.is_main:
        print("=" * 60, flush=True)
        print(f"运行输出目录: {mgr.root.resolve()}", flush=True)
        print(f"实时训练进度会打印在本窗口", flush=True)
        print(f"查看最新状态: cat {mgr.root / 'status.txt'}", flush=True)
        print(f"查看完整日志: cat {mgr.root / 'logs' / 'run.log'}", flush=True)
        print("=" * 60, flush=True)

    try:
        # ---- 配置 ----
        cfg = load_config(args.config)
        cfg = apply_overrides(cfg, args.set)
        cfg = prepare_config(cfg, mgr, data_root=args.data_root,
                             cache_dir=args.cache_dir, norm_stats=args.norm_stats)
        if args.resume:
            cfg.setdefault("train", {})["resume"] = str(
                mgr.project_root / args.resume if not Path(args.resume).is_absolute()
                else Path(args.resume))
        set_seed(cfg.get("seed", 0))

        if mgr.is_main:
            save_config(cfg, mgr.root / "config_resolved.yaml")
            mgr.add(mgr.root / "config_resolved.yaml", "本次运行实际生效的完整配置", "config")

        # ---- 设备 ----
        if args.device:
            device = torch.device(args.device)
        elif torch.cuda.is_available():
            device = torch.device(
                f"cuda:{dist.get_local_rank()}" if dist.get_world_size() > 1 else "cuda")
        else:
            device = torch.device("cpu")
        logger.info("device = %s | world_size = %d | torch %s",
                    device, dist.get_world_size(), torch.__version__)
        if device.type == "cuda":
            logger.info("GPU: %s | 显存 %.1f GB",
                        torch.cuda.get_device_name(device),
                        torch.cuda.get_device_properties(device).total_memory / 1e9)

        # ---- 数据 ----
        log_section(logger, "构建数据管道")
        loaders = build_dataloaders(cfg)
        logger.info("样本数: train=%d val=%d test=%d",
                    loaders.n_train, loaders.n_val, loaders.n_test)

        # ---- 训练 ----
        log_section(logger, "开始训练")
        trainer = Trainer(cfg, loaders, device, mgr.root, logger=logger)
        trainer.fit()

        # ---- 产物登记 ----
        if mgr.is_main:
            mgr.add(mgr.root / "history.json", "逐 epoch 训练/验证损失与 rel-L2", "metrics")
            mgr.add(mgr.root / "loss_curves.png", "训练曲线图", "figure")
            mgr.add(mgr.root / "norm_stats.json", "归一化统计量", "metrics")
            for name, desc in (("best.pth", "验证集最优权重"),
                               ("final.pth", "最后一个 epoch 的权重"),
                               ("emergency.pth", "异常中断时的应急权重")):
                p = mgr.checkpoints / name
                if p.exists():
                    mgr.add(p, desc, "checkpoint")
            best = mgr.checkpoints / "best.pth"
            if best.exists():
                logger.info("最优权重：%s", best.resolve())
            message = f"训练完成，最优 val_relL2={trainer.best_val:.5f}"
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断（Ctrl-C）"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("训练失败：%s", e)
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
