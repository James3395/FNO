"""力积分修正与验证（回应 R2-3 / R5-5 / R6-Q9）。

修正点：
  1. 旋转角用真实攻角 alpha=atan2(Uy,Ux)（原代码误把 Uy(m/s) 当角度 deg2rad）；
  2. 动压用真实来流速度 Uinf=hypot(Ux,Uy)（原代码误用 Ux）；
  3. 加入弧长权重 ds=1/max(|nx|,|ny|)，使离散闭合 Σn·ds≈0，从而压力常数平移不变；
  4. 弦长归一化保持一致（排序量，公共尺度因子不影响 R²/排序）。

验证（仅用参考场，无需模型）：
  - 离散闭合残差 |Σnx·ds|, |Σny·ds|；
  - 规范不变性：forces(p) 与 forces(p+C) 之差（应≈0）；
  - 新旧 CL/CD 对比与量级；
  - 文件名解析 vs 存储通道（Ux/Uy 交叉核对）。
用法： python scripts/forces_fix.py [--data-root PATH] [--out CSV]
"""
import glob, os, sys, math, json, argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataset import parse_filename

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_test_dir():
    root = os.environ.get("FNO_DATA_ROOT") or str(PROJECT_ROOT.parent / "dataset")
    return os.path.join(root, "test")


def sdf_of(mask):
    solid = mask > 0.5
    return (distance_transform_edt(~solid) - distance_transform_edt(solid)).astype(np.float32)


def boundary_normals(mask):
    solid = mask > 0.5
    boundary = (~solid) & ~binary_erosion(~solid)
    sdf = sdf_of(mask)
    gy, gx = np.gradient(sdf)
    mag = np.sqrt(gx**2 + gy**2) + 1e-12
    nx, ny = gx/mag, gy/mag
    return boundary, nx, ny


def _closed_contour(sdf):
    """marching-squares 提取 sdf=0 的闭合轮廓（像素坐标, x=col,y=row），取最长环。"""
    cs = plt.contour(sdf, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(cs.figure)
    if not segs:
        return None
    seg = max(segs, key=lambda s: len(s))
    return np.asarray(seg)


def forces_old(p, mask, uy, ux, rho=1.0):
    """原实现：单位权重、aoa=Uy 当角度、Uinf=Ux、像素弦长。"""
    b, nx, ny = boundary_normals(mask)
    if not b.any():
        return float("nan"), float("nan")
    Fx = float(np.sum(p[b]*nx[b])); Fy = float(np.sum(p[b]*ny[b]))
    a = np.deg2rad(uy)                      # BUG: Uy 当角度
    L = -Fx*np.sin(a)+Fy*np.cos(a); D = Fx*np.cos(a)+Fy*np.sin(a)
    solid = mask > 0.5
    xb = np.where(solid.any(axis=0))[0]
    chord = max(float(xb.max()-xb.min()), 1.0)
    q = 0.5*rho*ux**2 + 1e-12               # BUG: Ux 当速度
    return L/(q*chord), D/(q*chord)


def forces_new(p, mask, alpha_deg, Uinf, rho=1.0, return_diag=False):
    """修正：闭合轮廓积分（marching squares）+ 真实攻角 + 真实速度。

    闭合多边形满足 Σn·ds=0（ telescoping ），故对压力常数平移严格不变。
    法向取轮廓段垂线并朝流体（与 +grad sdf 同向）；压力在段中点双线性插值。
    """
    sdf = sdf_of(mask)
    v = _closed_contour(sdf)
    nan = float("nan")
    if v is None or len(v) < 4:
        return (nan, nan, nan, nan) if return_diag else (nan, nan)
    gy, gx = np.gradient(sdf)
    Fx = Fy = 0.0
    cx = cy = 0.0
    for i in range(len(v)-1):
        x0, y0 = v[i]; x1, y1 = v[i+1]
        dx, dy = x1-x0, y1-y0
        ds = math.hypot(dx, dy)
        if ds < 1e-9:
            continue
        mx, my = 0.5*(x0+x1), 0.5*(y0+y1)
        pm = float(map_coordinates(p, [[my], [mx]], order=1, mode="nearest")[0])
        nx, ny = dy/ds, -dx/ds
        gxm = float(map_coordinates(gx, [[my], [mx]], order=1, mode="nearest")[0])
        gym = float(map_coordinates(gy, [[my], [mx]], order=1, mode="nearest")[0])
        if nx*gxm + ny*gym < 0:
            nx, ny = -nx, -ny
        Fx += pm*nx*ds; Fy += pm*ny*ds
        cx += nx*ds; cy += ny*ds
    a = np.deg2rad(alpha_deg)
    L = -Fx*np.sin(a)+Fy*np.cos(a); D = Fx*np.cos(a)+Fy*np.sin(a)
    solid = mask > 0.5
    xb = np.where(solid.any(axis=0))[0]
    chord = max(float(xb.max()-xb.min()), 1.0)
    q = 0.5*rho*Uinf**2 + 1e-12
    CL, CD = L/(q*chord), D/(q*chord)
    if return_diag:
        return CL, CD, cx, cy
    return CL, CD


def main():
    ap = argparse.ArgumentParser(description="力积分修正与验证（仅参考场）")
    ap.add_argument("--data-root", default=None, help="数据集根目录（默认 FNO_DATA_ROOT 或 ../dataset）")
    ap.add_argument("--test-dir", default=None, help="直接指定 test 目录（优先于 --data-root）")
    ap.add_argument("--out", default=None, help="输出 CSV（默认 results/data_inspection/forces_validation.csv）")
    args = ap.parse_args()
    test_dir = args.test_dir or (os.path.join(args.data_root, "test") if args.data_root
                                 else default_test_dir())
    out = args.out or str(PROJECT_ROOT / "results" / "data_inspection" / "forces_validation.csv")
    files = sorted(glob.glob(os.path.join(test_dir, "*.npz")))
    rows = []
    for f in files:
        a = np.load(f)["a"]
        ux = float(np.max(a[0]))
        sy_min, sy_max = float(np.min(a[1])), float(np.max(a[1]))
        uy = sy_min if abs(sy_min) > abs(sy_max) else sy_max
        mask = a[2]; p = a[3]
        meta = parse_filename(Path(f).stem)
        alpha = math.degrees(math.atan2(uy, ux)); Uinf = math.hypot(ux, uy)
        cl_o, cd_o = forces_old(p, mask, uy, ux)
        cl_n, cd_n, cx, cy = forces_new(p, mask, alpha, Uinf, return_diag=True)
        # 规范不变性：加常数 C=1000
        cl_g, cd_g = forces_new(p+1000.0, mask, alpha, Uinf)
        rows.append(dict(file=os.path.basename(f), alpha=alpha, Uinf=Uinf,
                         ux_fn=meta["velocity"], uy_fn=meta["aoa"],
                         dUx=ux-meta["velocity"], dUy=uy-meta["aoa"],
                         CL_old=cl_o, CD_old=cd_o, CL_new=cl_n, CD_new=cd_n,
                         closure_x=cx, closure_y=cy,
                         gauge_dCL=cl_g-cl_n, gauge_dCD=cd_g-cd_n))
    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print("n =", len(df))
    print("filename vs stored: max|dUx|=%.4f max|dUy|=%.4f" % (df.dUx.abs().max(), df.dUy.abs().max()))
    print("closure |Σnx·ds| mean/max: %.4f / %.4f" % (df.closure_x.abs().mean(), df.closure_x.abs().max()))
    print("closure |Σny·ds| mean/max: %.4f / %.4f" % (df.closure_y.abs().mean(), df.closure_y.abs().max()))
    print("gauge |ΔCL| mean/max: %.5f / %.5f" % (df.gauge_dCL.abs().mean(), df.gauge_dCL.abs().max()))
    print("gauge |ΔCD| mean/max: %.5f / %.5f" % (df.gauge_dCD.abs().mean(), df.gauge_dCD.abs().max()))
    print("CL_old range: %.2f .. %.2f" % (df.CL_old.min(), df.CL_old.max()))
    print("CL_new range: %.2f .. %.2f" % (df.CL_new.min(), df.CL_new.max()))
    print("CD_old range: %.2f .. %.2f" % (df.CD_old.min(), df.CD_old.max()))
    print("CD_new range: %.2f .. %.2f" % (df.CD_new.min(), df.CD_new.max()))
    print("alpha range: %.2f .. %.2f deg" % (df.alpha.min(), df.alpha.max()))
    print("saved:", out)


if __name__ == "__main__":
    main()