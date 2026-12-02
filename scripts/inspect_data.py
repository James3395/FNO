"""数据格式抽样检查：读取若干 npz，输出键名、形状、dtype 与各通道统计量。

上传到服务器后建议第一个跑这个脚本，用最小代价确认数据挂载正确。

用法（`--data-root` 可省略，默认取项目根目录的兄弟目录 `../dataset`）::

    python scripts/inspect_data.py

产物（输出目录内）：
    metrics/data_inspection.json   各抽样文件的通道统计
    figures/channels_<样本>.png    六个通道的空间分布图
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
    "train/reg/2032c_3250_440.npz",
    "train/shear/2032c_1018_1214_361.npz",
    "test/ag09_2028_-174.npz",
    "test/bw3_1628_-450.npz",
]


def inspect_one(path: Path) -> dict:
    d = np.load(path)
    out = {"file": path.name, "keys": list(d.keys())}
    for k in d.keys():
        arr = d[k]
        out["key"] = k
        out["shape"] = list(arr.shape)
        out["dtype"] = str(arr.dtype)
        ch = []
        for i in range(arr.shape[0]):
            a = arr[i]
            ch.append({
                "channel": i,
                "min": float(np.nanmin(a)),
                "max": float(np.nanmax(a)),
                "mean": float(np.nanmean(a)),
                "std": float(np.nanstd(a)),
                "nan": int(np.isnan(a).sum()),
                "unique_head": (np.unique(a)[:6].tolist()
                                if np.unique(a).size <= 12 else "many"),
            })
        out["channels"] = ch
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="检查数据集格式与通道统计")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录（默认 <项目根>/outputs）")
    ap.add_argument("--tag", default="inspect", help="输出目录名后缀")
    args = ap.parse_args()

    mgr = RunManager(output_root=args.output_root, tag=args.tag or "inspect")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        root = resolve_path(args.data_root or os.environ.get("FNO_DATA_ROOT") or "../dataset",
                            must_exist=True, what="数据集根目录 (data.root)")
        log_section(logger, f"数据根目录：{root}")

        # 抽样文件不存在时退化为"取该子目录下前若干个"，避免因文件名差异直接报错
        samples: list[Path] = []
        for rel in SAMPLE_RELS:
            p = root / rel
            if p.exists():
                samples.append(p)
            else:
                sub = root / Path(rel).parent
                if sub.is_dir():
                    samples.extend(sorted(sub.glob("*.npz"))[:2])
        if not samples:
            raise FileNotFoundError(
                f"在 {root} 下未找到任何 .npz 样本。期望结构：\n"
                f"  {{root}}/train/reg/*.npz\n  {{root}}/train/shear/*.npz\n  {{root}}/test/*.npz")

        reports = []
        for p in samples:
            r = inspect_one(p)
            reports.append(r)
            logger.info("%s | keys=%s shape=%s dtype=%s",
                        r["file"], r["keys"], r["shape"], r["dtype"])
            for c in r["channels"]:
                logger.info("  ch%d %-10s min=%-12.4g max=%-12.4g mean=%-12.4g "
                            "std=%-12.4g nan=%d",
                            c["channel"], CH_NAMES[c["channel"]], c["min"], c["max"],
                            c["mean"], c["std"], c["nan"])

        out_json = mgr.metrics / "data_inspection.json"
        out_json.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        mgr.add(out_json, "抽样文件的通道统计", "metrics")

        # 通道空间分布图
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            for p in samples[:3]:
                arr = np.load(p)["a"]
                fig, axes = plt.subplots(2, 3, figsize=(15, 8))
                for i, ax in enumerate(axes.flat):
                    im = ax.imshow(arr[i], origin="lower", cmap="jet")
                    ax.set_title(CH_NAMES[i], fontsize=11)
                    plt.colorbar(im, ax=ax, fraction=0.046)
                fig.suptitle(p.stem, fontsize=13)
                fig.tight_layout()
                fp = mgr.figures / f"channels_{p.stem}.png"
                fig.savefig(fp, dpi=150)
                plt.close(fig)
                mgr.add(fp, f"{p.stem} 六通道空间分布", "figure")
        except Exception as e:
            logger.warning("绘制通道分布图失败（不影响统计结果）：%s", e)

        message = f"检查完成，共 {len(reports)} 个样本"
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("数据检查失败：%s", e)
        return 1
    finally:
        mgr.finish(status=status, message=message)


if __name__ == "__main__":
    sys.exit(run_main(main))
