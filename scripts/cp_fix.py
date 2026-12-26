"""Cp 表面提取修正。

旧版用边界像素带采样 + 体中心分上下表面，导致同一弦向位置多点、曲线竖直往返锯齿，
且 Uinf 误用 Ux、α 标签误用 Uy、p_inf 取任意流体子集。

修正：marching-squares 闭合轮廓有序采样；按前缘(LE)/后缘(TE)把轮廓分成上/下翼面两条弧；
弦向坐标 x/c 沿真实弦轴；Cp=(p−p_inf)/q，p_inf 取远场(sdf>阈值)均值，q 用真实速度 hypot(Ux,Uy)；
α 标签用 atan2(Uy,Ux)。本脚本仅用参考场验证提取流程（无需模型），输出干净上下翼面曲线，
并对比旧版锯齿。用法： python scripts/cp_fix.py [--case NPZ] [--out PNG]
"""
import os, sys, math, argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_case():
    root = os.environ.get("FNO_DATA_ROOT") or str(PROJECT_ROOT.parent / "dataset")
    return os.path.join(root, "test", "ag09_2028_-174.npz")


def sdf_of(mask):
    s = mask > 0.5
    return (distance_transform_edt(~s) - distance_transform_edt(s)).astype(np.float32)


def contour(sdf):
    cs = plt.contour(sdf, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(cs.figure)
    return np.asarray(max(segs, key=len)) if segs else None


def interp(field, x, y):
    return map_coordinates(field, [y, x], order=1, mode="nearest")


def main():
    ap = argparse.ArgumentParser(description="Cp 表面提取修正验证（仅参考场）")
    ap.add_argument("--case", default=None, help="测试样本 npz（默认 test/ag09_2028_-174.npz）")
    ap.add_argument("--out", default=None,
                    help="输出 PNG（默认 results/data_inspection/cp_extraction_fixed.png）")
    args = ap.parse_args()
    case = args.case or default_case()
    out = args.out or str(PROJECT_ROOT / "results" / "data_inspection" / "cp_extraction_fixed.png")
    a = np.load(case)["a"]
    ux = float(np.max(a[0]))
    sy0, sy1 = float(np.min(a[1])), float(np.max(a[1]))
    uy = sy0 if abs(sy0) > abs(sy1) else sy1
    mask, p = a[2], a[3]
    speed = math.hypot(ux, uy); alpha = math.degrees(math.atan2(uy, ux))
    q = 0.5 * speed**2
    sdf = sdf_of(mask)
    p_inf = float(p[sdf > 10].mean())          # 远场参考压力
    v = contour(sdf)                            # (N,2): x=col, y=row
    # 弦轴 = 轮廓 bbox 长轴
    xmin, ymin = v.min(axis=0); xmax, ymax = v.max(axis=0)
    if (ymax - ymin) >= (xmax - xmin):         # 竖放：弦轴=y(row)
        chord = v[:, 1]; side = v[:, 0]; axis = "y"
    else:
        chord = v[:, 0]; side = v[:, 1]; axis = "x"
    pc = interp(p, v[:, 0], v[:, 1])
    cp = (pc - p_inf) / q
    le = int(np.argmin(chord)); te = int(np.argmax(chord))
    clen = max(chord.max() - chord.min(), 1e-9)
    xc = (chord - chord.min()) / clen
    #  contour 是闭合环：在 LE/TE 处切成两条弧（上/下翼面）
    i0, i1 = sorted([le, te])
    arcA = np.arange(i0, i1 + 1)
    arcB = np.concatenate([np.arange(i1, len(v)), np.arange(0, i0 + 1)])
    # 上翼面 = side 均值较小者（吸力面）
    if side[arcA].mean() > side[arcB].mean():
        arcA, arcB = arcB, arcA
    sys.path.insert(0, str(PROJECT_ROOT))
    from viz.pub_style import OKABE_ITO, add_panel_label, pub_style
    with pub_style():
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
        # (a) 干净上下翼面
        ax = axes[0]
        for arc, lab, c, ls in [
            (arcA, "Upper surface", OKABE_ITO["blue"], "-"),
            (arcB, "Lower surface", OKABE_ITO["vermilion"], "--"),
        ]:
            o = np.argsort(xc[arc])
            ax.plot(xc[arc][o], cp[arc][o], ls=ls, color=c, lw=1.8, label=f"Reference ({lab})")
        ax.invert_yaxis()
        ax.axhline(0.0, color="#BBBBBB", lw=0.7, ls=":")
        ax.legend(loc="best", fontsize=7.6)
        ax.set_xlabel(r"Normalized chord $x/c$"); ax.set_ylabel(r"$C_p$")
        ax.set_title(f"Ordered contour extraction\n$U_\\infty$={speed:.1f} m/s, $\\alpha$={alpha:+.2f}$^\\circ$", fontsize=9.2)
        add_panel_label(ax, "(a)", x=-0.16, y=1.10)

        # (b) 旧版边界像素带对比
        from scipy.ndimage import binary_erosion
        solid = mask > 0.5
        b = (~solid) & ~binary_erosion(~solid)
        ys, xs = np.where(b)
        if axis == "y":
            cc = ys.astype(float); sc_ = xs.astype(float)
        else:
            cc = xs.astype(float); sc_ = ys.astype(float)
        x0 = cc.min(); cl = max(cc.max() - cc.min(), 1.0)
        xn = (cc - x0) / cl
        cpb = (p[ys, xs] - p_inf) / q
        sc_mean = sc_.mean()
        up = sc_ < sc_mean
        ax = axes[1]
        for sel, lab, c, ls in [
            (up, "Upper", OKABE_ITO["blue"], "-"),
            (~up, "Lower", OKABE_ITO["vermilion"], "--"),
        ]:
            o = np.argsort(xn[sel])
            ax.plot(xn[sel][o], cpb[sel][o], ls=ls, color=c, lw=1.3, alpha=0.85, label=f"Legacy ({lab})")
        ax.invert_yaxis()
        ax.axhline(0.0, color="#BBBBBB", lw=0.7, ls=":")
        ax.legend(loc="best", fontsize=7.6)
        ax.set_xlabel(f"Normalized chord $x/c$ (axis={axis})"); ax.set_ylabel(r"$C_p$")
        ax.set_title("Legacy boundary-pixel extraction", fontsize=9.2)
        add_panel_label(ax, "(b)", x=-0.16, y=1.10)

        os.makedirs(os.path.dirname(out), exist_ok=True)
        out_p = Path(out)
        fig.savefig(out_p, dpi=600)
        fig.savefig(out_p.with_suffix(".pdf"))
        plt.close(fig)
    print(f"speed={speed:.2f} alpha={alpha:.2f} p_inf={p_inf:.2f} contour_pts={len(v)}")
    print(f"upper arc pts={len(arcA)} lower arc pts={len(arcB)}")
    print("saved:", out)


if __name__ == "__main__":
    main()