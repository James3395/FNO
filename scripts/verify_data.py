"""数据核查（回应 R2-2/R2-8, R5-3, R6-Q6/Q7）：文件名解析 vs 存储通道、α、Uy/Γ 范围、Re、划分。

只读 numpy，不需 GPU。全量做文件名统计（快），存储通道核对用分层抽样 +
对 |Uy| 最大的文件重点读取（直接检验 Table I 的 99.1 m/s 说法）。
解析统一使用 data.dataset.parse_filename（单一事实来源，含 hybrid 索引命名规则）。

用法： python scripts/verify_data.py [--data-root PATH] [--out JSON]
"""
import glob, os, sys, json, math, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import parse_filename

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBSETS = {"train/reg": "train/reg", "train/shear": "train/shear", "test": "test"}


def main():
    ap = argparse.ArgumentParser(description="数据集文件名/存储通道/划分独立性核查")
    ap.add_argument("--data-root", default=None, help="数据集根目录（默认 FNO_DATA_ROOT 或 ../dataset）")
    ap.add_argument("--out", default=None,
                    help="核查报告 JSON（默认 results/data_inspection/verification_report.json）")
    args = ap.parse_args()
    root = args.data_root or os.environ.get("FNO_DATA_ROOT") or str(PROJECT_ROOT.parent / "dataset")
    out = Path(args.out) if args.out else PROJECT_ROOT / "results" / "data_inspection" / "verification_report.json"

    report = {}
    allrows = {}
    for name, rel in SUBSETS.items():
        files = sorted(glob.glob(os.path.join(root, rel, "*.npz")))
        rows = []
        for f in files:
            m = parse_filename(Path(f).stem)
            rows.append((Path(f).stem, m["airfoil"], m["velocity"], m["aoa"],
                         m["shear"], m["speed"], m["alpha_deg"], f))
        allrows[name] = rows
        ux = np.array([r[2] for r in rows]); uy = np.array([r[3] for r in rows])
        sh = np.array([r[4] for r in rows]); sp = np.array([r[5] for r in rows])
        al = np.array([r[6] for r in rows])
        afs = sorted(set(r[1] for r in rows))
        report[name] = {
            "n": len(rows), "n_airfoils": len(afs),
            "Ux_range": [round(ux.min(), 2), round(ux.max(), 2)],
            "Uy_range": [round(uy.min(), 2), round(uy.max(), 2)],
            "Gamma_range": [round(sh.min(), 3), round(sh.max(), 3)],
            "speed_range": [round(sp.min(), 2), round(sp.max(), 2)],
            "alpha_deg_range": [round(al.min(), 2), round(al.max(), 2)],
            "Re_c1_range": [round(sp.min() * 1 / 1e-5 / 1e6, 3), round(sp.max() * 1 / 1e-5 / 1e6, 3)],
            "Re_c0.5_range": [round(sp.min() * 0.5 / 1e-5 / 1e6, 3), round(sp.max() * 0.5 / 1e-5 / 1e6, 3)],
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # 存储通道核对：每子集抽 200 + 各子集 |Uy| 最大的 30 个
    print("\n=== stored-channel vs filename (sample) ===")
    stored_check = {}
    for name, rows in allrows.items():
        idx = list(np.random.RandomState(0).choice(len(rows), min(200, len(rows)), replace=False))
        top = sorted(range(len(rows)), key=lambda i: -abs(rows[i][3]))[:30]
        sel = sorted(set(idx) | set(top))
        diffs = []
        uy_stored_max = 0.0
        for i in sel:
            stem, af, ux, uy, sh, sp, al, f = rows[i]
            a = np.load(f)["a"]
            sx = float(np.max(a[0])); sy_min = float(np.min(a[1])); sy_max = float(np.max(a[1]))
            sy = sy_min if abs(sy_min) > abs(sy_max) else sy_max
            diffs.append((abs(sx - ux), abs(sy - uy)))
            uy_stored_max = max(uy_stored_max, abs(sy))
        d = np.array(diffs)
        stored_check[name] = {"n_check": len(sel),
                              "max_abs_dUx": float(d[:, 0].max()),
                              "max_abs_dUy": float(d[:, 1].max()),
                              "stored_max_abs_Uy": uy_stored_max}
        print(f"{name}: n_check={len(sel)} max|dUx|={d[:,0].max():.4f} max|dUy|={d[:,1].max():.4f} "
              f"stored_max|Uy|={uy_stored_max:.2f}")

    # 重点：shear 中文件名 |Uy| 最大的 5 个，打印存储值
    print("\n=== top |Uy| sheared files (filename vs stored) ===")
    top_rows = []
    rows = allrows["train/shear"]
    for i in sorted(range(len(rows)), key=lambda i: -abs(rows[i][3]))[:5]:
        stem, af, ux, uy, sh, sp, al, f = rows[i]
        a = np.load(f)["a"]
        top_rows.append({"file": stem, "fnUx": ux, "fnUy": uy,
                         "storedUx": float(np.max(a[0])),
                         "storedUy_min": float(np.min(a[1])),
                         "storedUy_max": float(np.max(a[1]))})
        print(f"{stem}: fnUx={ux:.2f} fnUy={uy:.2f} | storedUx={np.max(a[0]):.2f} "
              f"storedUy=[{np.min(a[1]):.2f},{np.max(a[1]):.2f}]")

    # 划分独立性：shear 的 base 翼型是否与 reg 同名同组
    print("\n=== split grouping check ===")
    reg_af = set(r[1] for r in allrows["train/reg"])
    shear_af = set(r[1] for r in allrows["train/shear"])
    test_af = set(r[1] for r in allrows["test"])
    grouping = {"reg_airfoils": len(reg_af), "shear_airfoils": len(shear_af),
                "test_airfoils": len(test_af),
                "shear_intersect_reg": len(shear_af & reg_af),
                "shear_intersect_test": len(shear_af & test_af),
                "reg_intersect_test": len(reg_af & test_af)}
    print("reg airfoils:", len(reg_af), "shear airfoils:", len(shear_af), "test airfoils:", len(test_af))
    print("shear∩reg:", len(shear_af & reg_af), "shear∩test:", len(shear_af & test_af),
          "reg∩test:", len(reg_af & test_af))
    print("sample shear names:", sorted(shear_af)[:5])
    print("sample reg names:", sorted(reg_af)[:5])

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"subsets": report, "stored_channel_check": stored_check,
                               "top_abs_Uy_sheared": top_rows, "split_grouping": grouping},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()