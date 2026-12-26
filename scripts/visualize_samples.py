"""样本可视化：画若干样本的 6 个通道空间分布，并统计流体域内 ch0/ch1 是否为常数场。

用法（`--data-root` 可省略，默认取项目根目录的兄弟目录 `../dataset`）::

    python scripts/visualize_samples.py

产物（输出目录内）：
    figures/channels_<样本>.png   六通道空间分布图
    metrics/sample_stats.json     流体域统计（ch0/ch1 变化幅度、固体像素占比）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import RunManager, resolve_path, run_main
from utils.runtime import install_signal_handlers, log_section

CH_NAMES = ["ch0 U_inf", "ch1 AoA", "ch2 mask", "ch3 p", "ch4 u", "ch5 v"]

SAMPLE_RELS = [
    "train/reg/2032c_1725_590.npz",
    "train/shear/2032c_1018_1214_361.npz",
    "test/ag09_2028_-174.npz",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="可视化样本的六个通道")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录")
    ap.add_argument("--num-per-split", type=int, default=2, help="每个子目录最多取几个样本")
    ap.add_argument("--tag", default="viz", help="输出目录名后缀")
    args = ap.parse_args()

    mgr = RunManager(output_root=args.output_root, tag=args.tag or "viz")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        root = resolve_path(args.data_root or os.environ.get("FNO_DATA_ROOT") or "../dataset",
                            must_exist=True, what="数据集根目录 (data.root)")
        log_section(logger, f"数据根目录：{root}")

        samples: list[Path] = []
        for rel in SAMPLE_RELS:
            p = root / rel
            if p.exists():
                samples.append(p)
        if not samples:                      # 文件名对不上时按子目录兜底取样
            for sub in ("train/reg", "train/shear", "test"):
                d = root / sub
                if d.is_dir():
                    samples.extend(sorted(d.glob("*.npz"))[:args.num_per_split])
        if not samples:
            raise FileNotFoundError(f"在 {root} 下未找到任何 .npz 样本")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            _HAS_MPL = True
        except Exception as e:
            _HAS_MPL = False
            logger.warning("matplotlib 不可用，只输出统计不画图：%s", e)

        stats = []
        for p in samples:
            arr = np.load(p)["a"]
            fluid = arr[2] < 0.5
            rec = {"file": p.name, "solid_fraction": float(arr[2].mean())}
            for ci in (0, 1):
                vals = arr[ci][fluid]
                rec[f"ch{ci}_fluid_min"] = float(vals.min())
                rec[f"ch{ci}_fluid_max"] = float(vals.max())
                rec[f"ch{ci}_fluid_std"] = float(vals.std())
                rec[f"ch{ci}_is_const"] = bool(
                    vals.std() <= 0.05 * (abs(float(vals.mean())) + 1e-9))
            stats.append(rec)
            logger.info("%s 固体占比=%.4f ch0 std=%.4f(常数=%s) ch1 std=%.4f(常数=%s)",
                        p.name, rec["solid_fraction"], rec["ch0_fluid_std"],
                        rec["ch0_is_const"], rec["ch1_fluid_std"], rec["ch1_is_const"])

            if _HAS_MPL:
                from viz.pub_style import CMAP_FIELD_DIV, CMAP_FIELD_SEQ, add_panel_label, pub_style
                cmaps = [CMAP_FIELD_SEQ, CMAP_FIELD_DIV, "Greys", CMAP_FIELD_DIV, CMAP_FIELD_SEQ, CMAP_FIELD_DIV]
                with pub_style({"axes.grid": False}):
                    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6), layout="constrained")
                    for i, ax in enumerate(axes.flat):
                        im = ax.imshow(arr[i], origin="lower", cmap=cmaps[i], interpolation="nearest")
                        ax.set_title(CH_NAMES[i], fontsize=9.0, pad=4)
                        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                        cb.ax.tick_params(labelsize=7.5)
                        ax.set_xticks([]); ax.set_yticks([])
                        add_panel_label(ax, f"({chr(97 + i)})", x=-0.06, y=1.12)
                    fig.suptitle(p.stem, fontsize=10.0, fontweight="semibold")
                    fp = mgr.figures / f"channels_{p.stem}.png"
                    fig.savefig(fp, dpi=600)
                    fig.savefig(fp.with_suffix(".pdf"))
                    plt.close(fig)
                    mgr.add(fp, f"{p.stem} 六通道空间分布", "figure")

        out_json = mgr.metrics / "sample_stats.json"
        out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        mgr.add(out_json, "样本流体域统计", "metrics")

        message = f"可视化完成，共 {len(samples)} 个样本"
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("样本可视化失败：%s", e)
        return 1
    finally:
        mgr.finish(status=status, message=message)


if __name__ == "__main__":
    sys.exit(run_main(main))
