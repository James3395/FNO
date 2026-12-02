"""翼型 RANS 流场数据集（PyTorch）。

数据格式（已用 scripts/inspect_data.py 验证）：
    每个 .npz 含键 "a"，shape=(6,128,128)，float64。
    ch0 = U_field  : 来流速度场（流体域≈常数=U∞，固体内=0）
    ch1 = AoA_field: 攻角场（流体域≈常数=AoA/度，固体内=0）
    ch2 = mask     : 几何掩码（1=翼型固体, 0=流体），约占 1% 像素
    ch3 = p        : 压力场
    ch4 = u        : x 方向速度
    ch5 = v        : y 方向速度

命名规则：
    reg/test : {airfoil}_{velocity*100}_{aoa*100}.npz
    shear    : {airfoil}_{shear*100}_{velocity*100}_{aoa*100}.npz   (多一段剪切参数)

模型输入张量 X (C_in,H,W) 构造（顺序见 INPUT_FIELDS）：
    [mask, sdf, U_field, AoA_field, shear_field, coord_x, coord_y]
模型输出张量 Y (3,H,W)（顺序见 OUTPUT_FIELDS）：
    [p, u, v]
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kw):
        return x

try:
    from scipy.ndimage import distance_transform_edt
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False

# 原始 6 通道名称（按 npz 中的顺序）
CHANNEL_NAMES = ["U_field", "AoA_field", "mask", "p", "u", "v"]
# 模型输出（监督目标）字段
OUTPUT_FIELDS = ["p", "u", "v"]
# 模型输入字段（构造后）
INPUT_FIELDS = ["mask", "sdf", "U_field", "AoA_field", "shear_field", "coord_x", "coord_y"]

# 需要标准化（减均值除标准差）的输入字段；mask/coord 保持原样或仅缩放
_STANDARDIZE_INPUTS = ["sdf", "U_field", "AoA_field", "shear_field"]


def parse_filename(stem: str) -> Dict[str, object]:
    """解析文件名，返回 {airfoil, velocity, aoa, shear, speed, alpha_deg}。

    命名规则（存储通道已逐条核对，见 results/data_inspection/verification_report.txt）：
      reg/test      : {airfoil}_{Ux*100}_{Uy*100}
      shear         : {airfoil}_{Gamma*100}_{Ux*100}_{Uy*100}
      hybrid(reg)   : hybrid_{idx}_{Ux*100}_{Uy*100}           （无剪切，Gamma=0）
      hybrid(shear) : hybrid_{idx}_{Gamma*100}_{Ux*100}_{Uy*100}
    velocity/aoa 为历史键名，物理含义是来流速度分量 Ux/Uy（m/s），**不是**速度大小
    与攻角；speed=U∞、alpha_deg=atan2(Uy,Ux) 才是真实来流速度与攻角。
    """
    parts = stem.split("_")
    airfoil = parts[0]
    nums: List[float] = []
    for p in parts[1:]:
        try:
            nums.append(float(p) / 100.0)
        except ValueError:
            pass
    out = {"airfoil": airfoil, "velocity": 0.0, "aoa": 0.0, "shear": 0.0}
    hybrid = airfoil.startswith("hybrid")
    if len(nums) == 2:            # reg / test: [Ux, Uy]
        out["velocity"], out["aoa"] = nums
    elif len(nums) == 3 and hybrid:   # hybrid reg: [idx, Ux, Uy]，首数字为变体索引
        out["velocity"], out["aoa"] = nums[1], nums[2]
    elif len(nums) == 3:          # shear: [Gamma, Ux, Uy]
        out["shear"], out["velocity"], out["aoa"] = nums[0], nums[1], nums[2]
    elif len(nums) >= 4:          # hybrid shear: [idx, Gamma, Ux, Uy]
        out["shear"], out["velocity"], out["aoa"] = nums[1], nums[2], nums[3]
    out["speed"] = math.hypot(out["velocity"], out["aoa"])
    out["alpha_deg"] = math.degrees(math.atan2(out["aoa"], out["velocity"]))
    return out


def compute_sdf(mask: np.ndarray) -> np.ndarray:
    """由几何掩码计算有符号距离场（流体域为正、固体域为负），单位=像素。"""
    solid = mask > 0.5
    if not _HAS_SCIPY:
        # 退化：无 scipy 时用 (0.5 - mask) 近似符号
        return (0.5 - mask.astype(np.float32)) * 10.0
    if solid.all() or (~solid).all():
        return np.where(solid, -1.0, 1.0).astype(np.float32) * 10.0
    d_out = distance_transform_edt(~solid)   # 到固体的距离（流体域>0）
    d_in = distance_transform_edt(solid)     # 到流体的距离（固体域>0）
    sdf = d_out - d_in
    return sdf.astype(np.float32)


def _make_coord(grid: int = 128):
    """生成 [-1,1] 坐标网格 (gx, gy)，各 (grid,grid)。"""
    xs = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    return gx.astype(np.float32), gy.astype(np.float32)


def _dyn_q(meta: Dict[str, object]) -> float:
    """动压 q = 0.5*U∞^2（rho=1），U∞=hypot(Ux,Uy)；用于压力目标重参数化（p/q，Cp 类量）。"""
    uinf = (float(meta["speed"]) if "speed" in meta
            else math.hypot(float(meta["velocity"]), float(meta["aoa"])))
    return 0.5 * uinf ** 2 + 1e-8


def _apply_p_transform(p: np.ndarray, meta: Dict[str, object], mask: np.ndarray,
                       transform: str) -> np.ndarray:
    """压力目标重参数化（审稿 M2/Q3 实验）。

    机理背景：不可压 RANS 的压力是表压（gauge），基准可任意；本数据集的逐样本
    压力均值与任何工况参数几乎不相关（|corr|<0.15），属于不可学习的规范自由度，
    会主导原始 rel L2 误差。因此：
      "none"          : 原始 p
      "over_q"        : p/q（动压归一，消幅值随 U^2 的标度）
      "center"        : p - mean_fluid(p)（规范固定，只学压力分布/梯度——力与载荷
                        只依赖压力差，闭合面积分消去任意常数）
      "center_over_q" : 先去均值再除 q（规范固定 + 幅值归一）
    """
    if transform == "none":
        return p
    if transform == "over_q":
        return p / _dyn_q(meta)
    if transform == "center":
        fluid = mask < 0.5
        return p - float(p[fluid].mean())
    if transform == "center_over_q":
        fluid = mask < 0.5
        return (p - float(p[fluid].mean())) / _dyn_q(meta)
    raise ValueError(f"未知 p_transform: {transform}")


def assemble_sample(arr: np.ndarray, meta: Dict[str, object], norm_stats: Dict,
                    use_sdf: bool, use_coord: bool, grid: int = 128,
                    sdf: Optional[np.ndarray] = None, p_transform: str = "none"):
    """把单条原始 (6,H,W) 装配成模型输入 x(C_in,H,W)、输出 y(3,H,W)、mask(H,W)。

    逻辑与训练时完全一致；既用于缓存构建，也用于无缓存回退路径，保证一致。
    sdf : 可选，已算好的原始（未标准化）有符号距离场；传入则跳过 compute_sdf，
          用于 sdf-only 缓存模式，避免每个 epoch 重算 EDT。
    p_transform : 压力目标重参数化，见 _apply_p_transform。
    """
    U_field, AoA_field, mask = arr[0], arr[1], arr[2]
    p, u, v = arr[3], arr[4], arr[5]
    p = _apply_p_transform(p, meta, mask, p_transform)
    if sdf is None:
        sdf = compute_sdf(mask) if use_sdf else np.zeros(mask.shape, dtype=np.float32)
    shear = np.float32(meta["shear"])
    shear_field = np.full(mask.shape, shear, dtype=np.float32)

    def _std(name, x):
        st = norm_stats.get(name)
        if not st:
            return x.astype(np.float32)
        return ((x - st["mean"]) / (st["std"] + 1e-8)).astype(np.float32)

    feats: List[np.ndarray] = [mask.astype(np.float32)]
    if use_sdf:
        feats.append(_std("sdf", sdf))
    feats.append(_std("U_field", U_field))
    feats.append(_std("AoA_field", AoA_field))
    feats.append(_std("shear_field", shear_field))
    if use_coord:
        gx, gy = _make_coord(grid)
        feats.append(gx)
        feats.append(gy)
    x = np.stack(feats, axis=0)
    y = np.stack([_std("p", p), _std("u", u), _std("v", v)], axis=0)
    return x, y, mask.astype(np.float32)


class AirfoilDataset(Dataset):
    """懒加载 NPZ 翼型数据集。

    参数
    ----
    files : 样本文件路径列表
    norm_stats : 归一化统计（dict），键为字段名，含 mean/std
    use_sdf : 是否加入 SDF 输入通道（消融开关）
    use_coord : 是否加入坐标通道
    shear_scale : 文件名剪切参数除数（已是 *100，默认不再缩放）
    """

    def __init__(
        self,
        files: Sequence[Path],
        norm_stats: Optional[Dict[str, Dict[str, float]]] = None,
        use_sdf: bool = True,
        use_coord: bool = True,
        grid_size: int = 128,
        cache_dir: Optional[Path] = None,
        cache_mode: str = "full",
        p_transform: str = "none",
    ):
        self.files = [Path(f) for f in files]
        self.norm_stats = norm_stats or {}
        self.use_sdf = use_sdf
        self.use_coord = use_coord
        self.grid_size = grid_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_mode = cache_mode  # "sdf" 仅缓存 SDF；"full" 缓存整条 (x|y)
        self.p_transform = p_transform  # 压力目标重参数化（none/over_q/center/center_over_q）

    def _n_in(self) -> int:
        return 1 + (1 if self.use_sdf else 0) + 3 + (2 if self.use_coord else 0)

    def __len__(self) -> int:
        return len(self.files)

    def _std_scalar(self, name: str, val: np.float32) -> float:
        st = self.norm_stats.get(name)
        if not st:
            return float(val)
        return float((val - st["mean"]) / (st["std"] + 1e-8))

    def _cond_from_meta(self, meta: Dict[str, object]) -> np.ndarray:
        return np.array([
            self._std_scalar("U_field", np.float32(meta["velocity"])),
            self._std_scalar("AoA_field", np.float32(meta["aoa"])),
            self._std_scalar("shear_field", np.float32(meta["shear"])),
        ], dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path = self.files[idx]

        # ---- 缓存路径：直接读预计算 .npy，跳过 SDF/解压/标准化 ----
        if self.cache_dir is not None:
            key = path.parent.name + "_" + path.stem
            meta = parse_filename(path.stem)
            if self.cache_mode == "sdf":
                # 仅缓存 SDF：读 npz（解压便宜）+ 读缓存的原始 SDF，组装时跳过 compute_sdf
                raw_sdf = np.load(self.cache_dir / ("sdf_" + key + ".npy")) if self.use_sdf else None
                arr = np.load(path)["a"].astype(np.float32)   # (6,H,W)
                x, y, mask = assemble_sample(
                    arr, meta, self.norm_stats, self.use_sdf, self.use_coord,
                    self.grid_size, sdf=raw_sdf, p_transform=self.p_transform)
            else:
                arr = np.load(self.cache_dir / (key + ".npy"))
                n_in = self._n_in()
                x = arr[:n_in]
                y = arr[n_in:n_in + 3]
                mask = x[0]
            cond = self._cond_from_meta(meta)
            return {
                "x": torch.from_numpy(x),
                "y": torch.from_numpy(y),
                "mask": torch.from_numpy(mask),
                "cond": torch.from_numpy(cond),
                "meta": meta,
                "file": path.stem,
            }

        # ---- 回退路径（无缓存，行为与原版完全一致）----
        arr = np.load(path)["a"].astype(np.float32)   # (6,H,W)
        meta = parse_filename(path.stem)
        x, y, mask = assemble_sample(arr, meta, self.norm_stats,
                                     self.use_sdf, self.use_coord, self.grid_size,
                                     p_transform=self.p_transform)
        cond = self._cond_from_meta(meta)
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask),
            "cond": torch.from_numpy(cond),
            "meta": meta,
            "file": path.stem,
        }


# --------------------------------------------------------------------------- #
# 归一化统计
# --------------------------------------------------------------------------- #
def compute_or_load_norm_stats(
    files: Sequence[Path],
    cache_path: Path,
    max_files: int = 2000,
    recompute: bool = False,
    p_transform: str = "none",
) -> Dict[str, Dict[str, float]]:
    """在样本子集上统计各字段（流体域）均值/标准差并缓存为 JSON。

    统计字段：sdf, U_field, AoA_field, shear_field, p, u, v。
    p_transform 非 "none" 时 p 通道按变换后的量统计，与 assemble_sample 一致。
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not recompute:
        return json.loads(cache_path.read_text())

    rng = random.Random(0)
    files = list(files)
    rng.shuffle(files)
    files = files[:max_files]

    sums: Dict[str, float] = {}
    sqs: Dict[str, float] = {}
    cnts: Dict[str, int] = {}

    def _acc(name, arr, m):
        vals = arr[m]
        sums[name] = sums.get(name, 0.0) + float(vals.sum())
        sqs[name] = sqs.get(name, 0.0) + float((vals ** 2).sum())
        cnts[name] = cnts.get(name, 0) + int(vals.size)

    shear_vals: List[float] = []
    for f in files:
        arr = np.load(f)["a"].astype(np.float64)
        mask = arr[2]
        fluid = mask < 0.5
        sdf = compute_sdf(mask)
        meta = parse_filename(f.stem)
        p = _apply_p_transform(arr[3], meta, mask, p_transform)
        _acc("sdf", sdf, np.ones_like(fluid, bool))       # sdf 全域统计
        _acc("U_field", arr[0], fluid)
        _acc("AoA_field", arr[1], fluid)
        _acc("p", p, fluid)
        _acc("u", arr[4], fluid)
        _acc("v", arr[5], fluid)
        shear_vals.append(meta["shear"])

    stats: Dict[str, Dict[str, float]] = {}
    for name in sums:
        mean = sums[name] / cnts[name]
        var = sqs[name] / cnts[name] - mean ** 2
        stats[name] = {"mean": mean, "std": float(math.sqrt(max(var, 1e-12)))}
    sv = np.array(shear_vals, dtype=np.float64)
    stats["shear_field"] = {"mean": float(sv.mean()), "std": float(sv.std() + 1e-8)}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(stats, indent=2))
    return stats


# --------------------------------------------------------------------------- #
# 数据集收集与划分
# --------------------------------------------------------------------------- #
def collect_files(data_root: Path) -> Dict[str, List[Path]]:
    """收集各来源文件：train/reg, train/shear, test。"""
    data_root = Path(data_root)
    out = {
        "reg": sorted((data_root / "train" / "reg").glob("*.npz")),
        "shear": sorted((data_root / "train" / "shear").glob("*.npz")),
        "test": sorted((data_root / "test").glob("*.npz")),
    }
    return out


def split_train_val(
    files: Sequence[Path],
    val_ratio: float = 0.05,
    seed: int = 0,
    by_airfoil: bool = False,
) -> Tuple[List[Path], List[Path]]:
    """划分训练/验证。by_airfoil=True 时按翼型分组划分（测几何泛化）。

    注意：seed 同时决定划分与（调用方的）初始化；多种子实验若希望划分固定、
    只变初始化，请在配置中设 data.split_seed（见 build_dataloaders）。
    """
    files = list(files)
    rng = random.Random(seed)
    if by_airfoil:
        groups: Dict[str, List[Path]] = {}
        for f in files:
            groups.setdefault(parse_filename(f.stem)["airfoil"], []).append(f)
        foils = sorted(groups)
        rng.shuffle(foils)
        n_val = max(1, int(len(foils) * val_ratio))
        val_foils = set(foils[:n_val])
        tr, va = [], []
        for foil, fs in groups.items():
            (va if foil in val_foils else tr).extend(fs)
        return tr, va
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_ratio))
    return files[n_val:], files[:n_val]


def _cache_worker(arg):
    path, cache_dir, norm_stats, use_sdf, use_coord, grid, cache_mode, cache_dtype, p_transform = arg
    arr = np.load(path)["a"].astype(np.float32)
    meta = parse_filename(path.stem)
    key = path.parent.name + "_" + path.stem
    if cache_mode == "sdf":
        # 仅缓存原始 SDF（最贵的 EDT 计算）；use_sdf=False 时不产生文件
        if not use_sdf:
            return
        raw_sdf = compute_sdf(arr[2])
        np.save(cache_dir / ("sdf_" + key + ".npy"), raw_sdf.astype(cache_dtype))
    else:
        x, y, mask = assemble_sample(arr, meta, norm_stats, use_sdf, use_coord, grid,
                                     p_transform=p_transform)
        out = np.concatenate([x, y], axis=0).astype(cache_dtype)
        np.save(cache_dir / (key + ".npy"), out)


def build_cache(files, cache_dir, norm_stats, use_sdf, use_coord, grid=128,
                n_workers=8, cache_mode="full", cache_dtype="float32", p_transform="none"):
    """把全部样本预计算为未压缩 .npy。

    cache_mode="sdf"  : 仅缓存原始 SDF（1 通道，约 3.4GB/全量），训练时仍读 npz 但
                        跳过最贵的 EDT 距离变换。磁盘最省，推荐在云服务器空间紧张时用。
    cache_mode="full" : 缓存整条 (x|y)（约 34GB/全量），训练时完全不碰 npz，I/O 最省。

    缓存键 = {父目录名}_{文件名}.npy（sdf 模式前缀 sdf_），跨 reg/shear/test 唯一；
    缺失项才计算，支持中断后续建。仅在数据/参数变化（norm_recompute 或切换 sdf/coord
    开关）时需要重建一次。构建前会检查磁盘剩余空间，不足时直接给出清晰报错。
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [Path(f) for f in files]

    # ---- 磁盘剩余空间预检，避免写到一半 No space left on device ----
    import shutil
    will_write = not (cache_mode == "sdf" and not use_sdf)
    if will_write:
        elem = 4 if cache_dtype in ("float32", "float64") else 2
        if cache_mode == "sdf":
            bytes_per = 1 * grid * grid * elem
        else:
            c_in = 1 + (1 if use_sdf else 0) + 3 + (2 if use_coord else 0)
            bytes_per = (c_in + 3) * grid * grid * elem
        est = len(files) * bytes_per * 1.15
        free = shutil.disk_usage(cache_dir).free
        if est > free:
            raise RuntimeError(
                f"[cache] 磁盘空间不足！预估缓存需 {est/1e9:.1f} GB，但 {cache_dir} "
                f"所在分区仅剩 {free/1e9:.1f} GB。\n"
                f"  建议：1) 把 data.cache_dir 指向一个更大的分区/挂载点；\n"
                f"  2) 改用 cache_mode: sdf（仅缓存 SDF，约 full 模式的 1/10 体积）；\n"
                f"  3) 或把 data.cache_dtype 改为 float16 进一步减半。")

    todo = []
    for f in files:
        key = f.parent.name + "_" + f.stem
        fname = ("sdf_" + key + ".npy") if cache_mode == "sdf" else (key + ".npy")
        if not (cache_dir / fname).exists():
            todo.append(f)
    if not todo:
        print(f"[cache] 全部 {len(files)} 条已缓存，跳过构建", flush=True)
        return
    args = [(f, cache_dir, norm_stats, use_sdf, use_coord, grid, cache_mode, cache_dtype, p_transform)
            for f in todo]
    print(f"[cache] 预计算 {len(todo)}/{len(files)} 条样本 -> {cache_dir} "
          f"(mode={cache_mode}, dtype={cache_dtype})", flush=True)
    if n_workers and n_workers > 1:
        import multiprocessing as mp
        with mp.Pool(min(n_workers, len(args))) as pool:
            list(tqdm(pool.imap_unordered(_cache_worker, args), total=len(args), desc="cache"))
    else:
        for a in tqdm(args, desc="cache"):
            _cache_worker(a)


@dataclass
class LoaderBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    norm_stats: Dict[str, Dict[str, float]]
    n_train: int
    n_val: int
    n_test: int


def build_dataloaders(cfg: Dict) -> LoaderBundle:
    """按配置构建 train/val/test DataLoader。"""
    dcfg = cfg["data"]
    data_root = Path(dcfg["root"])
    seed = cfg.get("seed", 0)
    sources = collect_files(data_root)
    print(
        f"[data] root={data_root} | reg={len(sources['reg'])} "
        f"shear={len(sources['shear'])} test={len(sources['test'])}",
        flush=True,
    )
    if not (sources["reg"] or sources["shear"]):
        raise FileNotFoundError(
            f"在 {data_root}/train/(reg|shear) 下未找到任何 .npz 文件。"
            f"请检查配置 data.root 是否指向正确的数据集根目录。"
        )

    pool = sources["reg"] + sources["shear"]
    test_files = sources["test"]

    max_samples = dcfg.get("max_samples")          # debug 模式限制
    if max_samples:
        rng = random.Random(seed)
        rng.shuffle(pool)
        pool = pool[:max_samples]
        test_files = test_files[: max(1, min(len(test_files), max_samples // 10 or 1))]

    train_files, val_files = split_train_val(
        pool,
        val_ratio=dcfg.get("val_ratio", 0.05),
        seed=dcfg.get("split_seed") if dcfg.get("split_seed") is not None else seed,
        by_airfoil=dcfg.get("val_by_airfoil", False),
    )

    # ---- 划分清单落盘（可验证的 split list：翼型 disjoint、跨种子可追溯）----
    from utils import dist
    run_root = cfg.get("paths", {}).get("run_root")
    if run_root and dist.is_main_process():
        split_manifest = {
            "seed": seed,
            "split_seed": dcfg.get("split_seed") if dcfg.get("split_seed") is not None else seed,
            "val_ratio": dcfg.get("val_ratio", 0.05),
            "val_by_airfoil": dcfg.get("val_by_airfoil", False),
            "n_train": len(train_files), "n_val": len(val_files), "n_test": len(test_files),
            "train_airfoils": sorted({parse_filename(f.stem)["airfoil"] for f in train_files}),
            "val_airfoils": sorted({parse_filename(f.stem)["airfoil"] for f in val_files}),
            "test_airfoils": sorted({parse_filename(f.stem)["airfoil"] for f in test_files}),
            "train": [f.stem for f in train_files],
            "val": [f.stem for f in val_files],
            "test": [f.stem for f in test_files],
        }
        man_path = Path(run_root) / "split_manifest.json"
        man_path.parent.mkdir(parents=True, exist_ok=True)
        man_path.write_text(json.dumps(split_manifest, ensure_ascii=False), encoding="utf-8")
        print(f"[data] 划分清单已落盘: {man_path} "
              f"(train/val/test={len(train_files)}/{len(val_files)}/{len(test_files)})", flush=True)

    norm_path = Path(cfg["paths"]["norm_stats"])
    p_transform = str(dcfg.get("p_transform", "none"))   # 压力目标重参数化（实验开关）
    norm_stats = compute_or_load_norm_stats(
        train_files,
        norm_path,
        max_files=dcfg.get("norm_max_files", 2000),
        recompute=dcfg.get("norm_recompute", False),
        p_transform=p_transform,
    )

    use_sdf = cfg["model"].get("use_sdf", True)
    use_coord = cfg["model"].get("use_coord", True)
    grid = cfg["model"].get("grid_size", 128)

    # ---- 预计算缓存（可选；把 SDF/解压/标准化前置一次，训练时只读 npy）----
    cache_dir = dcfg.get("cache_dir")
    cache_mode = dcfg.get("cache_mode", "full")     # "sdf" 省空间 / "full" 省 I/O
    cache_dtype = dcfg.get("cache_dtype", "float32")  # 缓存精度，float16 可减半体积
    if cache_dir and not dcfg.get("max_samples"):   # debug 小样本不建缓存
        # full 模式缓存会烘焙 p_transform，缓存桶加后缀区分；sdf 模式只存 SDF 不受影响
        bucket = f"sdf{int(use_sdf)}_coord{int(use_coord)}"
        if cache_mode == "full" and p_transform != "none":
            bucket += f"_{p_transform}"
        cache_dir = Path(cache_dir) / bucket / cache_mode
        if dcfg.get("norm_recompute", False):
            import shutil
            shutil.rmtree(cache_dir, ignore_errors=True)
        cw = dcfg.get("cache_n_workers") or cfg["train"].get("num_workers", 0) or 8
        build_cache(train_files + val_files + test_files, cache_dir, norm_stats,
                    use_sdf, use_coord, grid=grid, n_workers=cw,
                    cache_mode=cache_mode, cache_dtype=cache_dtype, p_transform=p_transform)
    else:
        cache_dir = None

    ds_train = AirfoilDataset(train_files, norm_stats, use_sdf, use_coord, grid, cache_dir, cache_mode, p_transform)
    ds_val = AirfoilDataset(val_files, norm_stats, use_sdf, use_coord, grid, cache_dir, cache_mode, p_transform)
    ds_test = AirfoilDataset(test_files, norm_stats, use_sdf, use_coord, grid, cache_dir, cache_mode, p_transform)

    bsz = cfg["train"]["batch_size"]              # 此处为每卡 batch size
    nw = cfg["train"].get("num_workers", 0)
    if os.name == "nt" and nw > 0:
        # Windows spawn 无法 pickle 局部 collate 函数；本地冒烟强制单进程读数据
        print("[data] Windows 平台：num_workers 强制为 0（spawn 限制）", flush=True)
        nw = 0
    pin = cfg["train"].get("pin_memory", False)
    persistent = cfg["train"].get("persistent_workers", True) and nw > 0
    prefetch = cfg["train"].get("prefetch_factor", 4) if nw > 0 else None

    def collate(batch):
        return {
            "x": torch.stack([b["x"] for b in batch]),
            "y": torch.stack([b["y"] for b in batch]),
            "mask": torch.stack([b["mask"] for b in batch]),
            "cond": torch.stack([b["cond"] for b in batch]),
            "meta": [b["meta"] for b in batch],
            "file": [b["file"] for b in batch],
        }

    # 分布式：训练/验证用 DistributedSampler 分片；测试集在单进程 evaluate 时用全量
    world = dist.get_world_size()
    train_sampler = val_sampler = None
    if world > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            ds_train, num_replicas=world, rank=dist.get_rank(), shuffle=True, drop_last=True)
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            ds_val, num_replicas=world, rank=dist.get_rank(), shuffle=False)

    train = DataLoader(ds_train, batch_size=bsz, shuffle=(train_sampler is None),
                       sampler=train_sampler, num_workers=nw, pin_memory=pin,
                       collate_fn=collate, drop_last=True,
                       persistent_workers=persistent, prefetch_factor=prefetch)
    val = DataLoader(ds_val, batch_size=bsz, shuffle=(val_sampler is None),
                     sampler=val_sampler, num_workers=nw, pin_memory=pin,
                     collate_fn=collate, persistent_workers=persistent, prefetch_factor=prefetch)
    test = DataLoader(ds_test, batch_size=bsz, shuffle=False, num_workers=nw,
                      pin_memory=pin, collate_fn=collate,
                      persistent_workers=persistent, prefetch_factor=prefetch)

    bundle = LoaderBundle(train, val, test, norm_stats,
                          len(ds_train), len(ds_val), len(ds_test))
    bundle.train_sampler = train_sampler
    return bundle
