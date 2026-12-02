"""通用工具：配置、路径解析、随机种子、日志、计时、反归一化、指标。

路径约定（云端友好）：
    代码与配置中一律不出现绝对路径。字符串支持 `${VAR}` 与 `${VAR:-默认值}` 占位，
    由 `expand_env` 展开；相对路径统一相对项目根目录解析（见 `resolve_path`）。
    项目根目录可用环境变量 `FNO_PROJECT_ROOT` 覆盖。
"""
from __future__ import annotations

import copy
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

# --------------------------------------------------------------------------- #
# 路径与环境变量
# --------------------------------------------------------------------------- #
#: 项目根目录。utils/ 位于项目根下，因此 parents[1] 即项目根。
PROJECT_ROOT: Path = (
    Path(os.environ["FNO_PROJECT_ROOT"]).expanduser().resolve()
    if os.environ.get("FNO_PROJECT_ROOT")
    else Path(__file__).resolve().parents[1]
)

#: 支持 ${VAR} 与 ${VAR:-默认值}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """递归展开字符串中的 `${VAR}` / `${VAR:-默认}` 占位符。

    非字符串原样返回；dict/list 会递归处理。变量未定义且无默认值时展开为空串。
    """
    if isinstance(value, str):
        def _sub(m: "re.Match[str]") -> str:
            name, default = m.group(1), m.group(2)
            got = os.environ.get(name)
            if got:
                return got
            return default if default is not None else ""
        return _ENV_PATTERN.sub(_sub, value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def resolve_path(p: Any, base: "Path | None" = None,
                 must_exist: bool = False, what: str = "") -> Path:
    """把任意路径字符串解析为绝对路径。

    规则：先展开 `${VAR}` 占位与 `~`，相对路径相对 `base`（默认项目根目录）解析。

    参数
    ----
    must_exist : 为 True 时路径不存在直接抛 FileNotFoundError（带明确中文提示）。
    what : 用于错误信息的对象名，如 "数据集根目录"。
    """
    if p is None:
        raise ValueError(f"{what or '路径'}为空，请通过命令行参数或环境变量提供")
    s = os.path.expanduser(str(expand_env(p)))
    path = Path(s)
    if not path.is_absolute():
        path = (Path(base) if base else PROJECT_ROOT) / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(
            f"{what or '路径'}不存在：{path}\n"
            f"  请检查：1) 配置文件中的 data.root / 命令行 --data-root；\n"
            f"         2) 环境变量 FNO_DATA_ROOT；\n"
            f"         3) 当前项目根目录为 {PROJECT_ROOT}（可用 FNO_PROJECT_ROOT 覆盖）。"
        )
    return path


def human_bytes(n: float) -> str:
    """把字节数格式化为易读字符串。"""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:3.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def load_config(path: "str | Path", expand_env_vars: bool = True) -> Dict:
    """读取 YAML 配置为 dict，并展开其中的环境变量占位符。"""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在：{p}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"配置文件为空或格式错误：{p}")
    return expand_env(cfg) if expand_env_vars else cfg


def save_config(cfg: Dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_logger(name: str, log_file: str | Path = None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class AverageMeter:
    """滑动平均统计。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.n = 0

    def update(self, val: float, k: int = 1):
        self.sum += float(val) * k
        self.n += k

    @property
    def avg(self) -> float:
        return self.sum / max(self.n, 1)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0


def denormalize(arr: np.ndarray, stats: Dict[str, Dict[str, float]], name: str) -> np.ndarray:
    """对标准化场做反归一化。stats[name] 含 mean/std。"""
    st = stats[name]
    return arr * (st["std"] + 1e-8) + st["mean"]


def rel_l2_np(pred: np.ndarray, target: np.ndarray, mask: np.ndarray = None, eps=1e-8) -> float:
    """numpy 版相对 L2；mask 提供时只在流体域(mask=0)统计。"""
    if mask is not None:
        fluid = mask < 0.5
        pred = pred[..., fluid] if pred.shape[-2:] == mask.shape else pred[fluid]
        target = target[..., fluid] if target.shape[-2:] == mask.shape else target[fluid]
    num = np.linalg.norm((pred - target).ravel())
    den = np.linalg.norm(target.ravel()) + eps
    return float(num / den)
