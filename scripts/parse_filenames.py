"""数据集统计：解析全部文件名，统计各子集的样本数、翼型数与工况取值范围。

这是论文 Table 1（数据集统计表）的数据来源。

用法（`--data-root` 可省略，默认取项目根目录的兄弟目录 `../dataset`）::

    python scripts/parse_filenames.py

产物（输出目录内）：
    metrics/dataset_summary.csv    各子集：样本数 / 翼型数 / U∞、α、S 的最小最大值
    metrics/dataset_by_airfoil.csv 每个翼型的样本数
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import parse_filename
from utils import RunManager, resolve_path, run_main
from utils.runtime import install_signal_handlers, log_section

SUBSETS = ["train/reg", "train/shear", "test"]


def scan_subset(root: Path, sub: str):
    files = sorted((root / sub).glob("*.npz"))
    metas = [parse_filename(f.stem) for f in files]
    return files, metas


def main() -> int:
    ap = argparse.ArgumentParser(description="统计数据集规模与工况范围")
    ap.add_argument("--data-root", default=None, help="数据集根目录")
    ap.add_argument("--output-root", default=None, help="输出根目录")
    ap.add_argument("--tag", default="stats", help="输出目录名后缀")
    args = ap.parse_args()

    mgr = RunManager(output_root=args.output_root, tag=args.tag or "stats")
    logger = mgr.logger
    install_signal_handlers(mgr)
    status, message = "success", ""

    try:
        root = resolve_path(args.data_root or os.environ.get("FNO_DATA_ROOT") or "../dataset",
                            must_exist=True, what="数据集根目录 (data.root)")
        log_section(logger, f"数据根目录：{root}")

        rows, per_foil_rows = [], []
        for sub in SUBSETS:
            d = root / sub
            if not d.is_dir():
                logger.warning("缺少子目录 %s，跳过", d)
                continue
            files, metas = scan_subset(root, sub)
            if not files:
                logger.warning("子目录 %s 为空，跳过", d)
                continue
            by_foil = defaultdict(int)
            for m in metas:
                by_foil[m["airfoil"]] += 1
            row = {"subset": sub, "n_samples": len(files), "n_airfoils": len(by_foil)}
            for key in ("velocity", "aoa", "shear"):
                vals = [m[key] for m in metas]
                row[f"{key}_min"] = round(min(vals), 4)
                row[f"{key}_max"] = round(max(vals), 4)
            rows.append(row)
            for foil, cnt in sorted(by_foil.items()):
                per_foil_rows.append({"subset": sub, "airfoil": foil, "n_samples": cnt})
            logger.info("%-12s 样本 %6d | 翼型 %5d | U∈[%.2f, %.2f] "
                        "α∈[%.2f, %.2f] S∈[%.2f, %.2f]",
                        sub, row["n_samples"], row["n_airfoils"],
                        row["velocity_min"], row["velocity_max"],
                        row["aoa_min"], row["aoa_max"],
                        row["shear_min"], row["shear_max"])

        if not rows:
            raise FileNotFoundError(f"{root} 下没有找到任何子集数据")

        df = pd.DataFrame(rows)
        out_csv = mgr.metrics / "dataset_summary.csv"
        df.to_csv(out_csv, index=False)
        mgr.add(out_csv, "各子集样本数/翼型数/工况范围（论文 Table 1）", "table")

        dfa = pd.DataFrame(per_foil_rows)
        out_csv2 = mgr.metrics / "dataset_by_airfoil.csv"
        dfa.to_csv(out_csv2, index=False)
        mgr.add(out_csv2, "每个翼型的样本数", "table")

        total = int(df["n_samples"].sum())
        message = f"统计完成：{len(df)} 个子集，共 {total} 个样本"
        return 0

    except KeyboardInterrupt:
        status, message = "interrupted", "被用户中断"
        logger.warning(message)
        return 130
    except Exception as e:
        status, message = "failed", f"{type(e).__name__}: {e}"
        logger.exception("统计失败：%s", e)
        return 1
    finally:
        mgr.finish(status=status, message=message)


if __name__ == "__main__":
    sys.exit(run_main(main))
