"""云端运行时环境：输出目录管理、日志记录、产物清单、异常处理。

这是整个工程"能直接丢到 Linux 云服务器上跑"的地基，负责四件事：

1. **输出目录**：每次运行在项目根下自动创建 `output_YYYYMMDD_HHMMSS/`，
   内部再分 `logs/ checkpoints/ figures/ metrics/ raw/`，多次运行互不覆盖。
2. **日志**：同一份内容同时输出到控制台和 `<outdir>/logs/run.log`，
   多卡训练时只有 rank 0 写文件，避免多进程互相踩踏。
3. **产物清单**：运行结束（无论成功还是失败）都写出 `manifest.json` 与 `outputs.txt`，
   并在控制台打印输出目录的绝对路径和生成文件清单。
4. **异常**：封装 `run_main()`，捕获异常打印完整堆栈、写进日志、以非 0 状态码退出；
   安装 SIGINT/SIGTERM 处理器，被 kill 时也能留下可用的清单和应急检查点。

典型用法::

    from utils.runtime import RunManager, prepare_config, run_main

    def job(mgr, cfg, logger):
        ...                      # 真正的训练/评估逻辑
        return 0

    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", required=True)
        ap.add_argument("--data-root", default=None)
        ap.add_argument("--output-root", default=None)
        args = ap.parse_args()

        from utils import dist
        dist.init_distributed(backend="nccl")

        mgr = RunManager(output_root=args.output_root, tag=args.tag)
        logger = mgr.logger
        try:
            cfg = load_config(args.config)
            cfg = prepare_config(cfg, mgr, data_root=args.data_root)
            return job(mgr, cfg, logger)
        except Exception as e:
            logger.exception("运行失败：%s", e)
            return 1
        finally:
            mgr.finish()

    if __name__ == "__main__":
        sys.exit(run_main(main))
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import PROJECT_ROOT, expand_env, human_bytes, load_config, resolve_path


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
_LOG_FMT = logging.Formatter(
    fmt="[%(asctime)s] %(levelname)-8s %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def setup_logger(name: str = "fno",
                 log_file: "str | Path | None" = None,
                 level: int = logging.INFO,
                 write_file: bool = True) -> logging.Logger:
    """创建同时输出控制台与文件的 logger（重复调用同名 logger 不会重复挂 handler）。"""
    # Windows 控制台默认 GBK，清单/指标中的 unicode（²、→ 等）会触发 logging 编码错误
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    has_stream = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
                     for h in logger.handlers)
    if not has_stream:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(_LOG_FMT)
        sh.setLevel(level)
        logger.addHandler(sh)

    if log_file is not None and write_file:
        log_file = Path(log_file)
        has_file = any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
                       for h in logger.handlers)
        if not has_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            fh.setFormatter(_LOG_FMT)
            fh.setLevel(level)
            logger.addHandler(fh)
    return logger


def log_section(logger: logging.Logger, title: str, char: str = "=", width: int = 72):
    """打印一条分隔线，便于在长日志里定位阶段。"""
    logger.info(char * width)
    logger.info(title)
    logger.info(char * width)


# --------------------------------------------------------------------------- #
# 输出目录管理
# --------------------------------------------------------------------------- #
def _is_main() -> bool:
    try:
        from . import dist
        return dist.is_main_process()
    except Exception:
        return True


def _broadcast(obj):
    try:
        from . import dist
        return dist.broadcast_object(obj, src=0)
    except Exception:
        return obj


class RunManager:
    """一次运行的输出目录与产物清单管理器。

    参数
    ----
    output_root : 输出根目录，相对路径按项目根解析；为 None 时依次取
        环境变量 `FNO_OUTPUT_ROOT`、默认值 `outputs`。
    tag : 可选标记，拼进目录名（如 `output_20260829_161500_ablation`）。
    project_root : 项目根目录，默认 `utils.common.PROJECT_ROOT`。
    logger_name : logger 名称。
    """

    def __init__(self,
                 output_root: "str | Path | None" = None,
                 tag: "str | None" = None,
                 project_root: "Path | None" = None,
                 logger_name: str = "fno"):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.is_main = _is_main()
        self.t0 = time.time()
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.status = "running"
        self.message = ""
        self.artifacts: List[Dict[str, Any]] = []
        self._notes: List[str] = []

        # ---- 目录名：仅 rank 0 决定，再广播给其它 rank，避免时间戳不一致 ----
        root_str = str(output_root) if output_root else os.environ.get(
            "FNO_OUTPUT_ROOT", "outputs")
        base = resolve_path(root_str, base=self.project_root)

        name: Optional[str] = None
        if self.is_main:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"output_{ts}" + (f"_{self._safe(tag)}" if tag else "")
            cand = base / stem
            n = 1
            while cand.exists():          # 同一秒内重复启动也不会互相覆盖
                n += 1
                cand = base / f"{stem}-{n}"
            cand.mkdir(parents=True, exist_ok=True)
            name = cand.name
        name = _broadcast(name)
        if not name:
            raise RuntimeError("无法确定输出目录名（rank 0 未成功创建目录）")

        self.root = base / name
        self.logs = self.root / "logs"
        self.checkpoints = self.root / "checkpoints"
        self.figures = self.root / "figures"
        self.metrics = self.root / "metrics"
        self.raw = self.root / "raw"

        if self.is_main:
            for d in (self.logs, self.checkpoints, self.figures, self.metrics, self.raw):
                d.mkdir(parents=True, exist_ok=True)

        self.logger = setup_logger(
            logger_name,
            self.logs / "run.log",
            write_file=self.is_main,
        )

        if self.is_main:
            log_section(self.logger, f"运行输出目录：{self.root}")
            self.logger.info("项目根目录 : %s", self.project_root)
            self.logger.info("开始时间    : %s", self.started_at)
            self.logger.info("进程 rank   : %s（主进程=%s）",
                             os.environ.get("RANK", "0"), self.is_main)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe(s: str) -> str:
        """把标记字符串清理成可安全用于文件名的形式。"""
        keep = [c for c in str(s) if c.isalnum() or c in "-_"]
        return "".join(keep).strip("-_") or "run"

    def note(self, text: str):
        """记录一行说明，会写进 manifest 的 notes 字段。"""
        self._notes.append(str(text))

    def add(self, path: "str | Path", desc: str = "", kind: str = "") -> "Path | None":
        """登记一个产物文件（存在时才登记），返回其绝对路径。"""
        p = Path(path)
        if not p.exists():
            return None
        try:
            # 统一用 POSIX 分隔符，保证清单在 Windows 生成、Linux 消费时路径一致
            rel = p.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            rel = p.resolve().as_posix()
        self.artifacts.append({
            "path": rel,
            "absolute": str(p.resolve()),
            "size_bytes": p.stat().st_size,
            "size": human_bytes(p.stat().st_size),
            "desc": desc,
            "kind": kind,
        })
        return p.resolve()

    # ------------------------------------------------------------------ #
    def _scan(self) -> List[Dict[str, Any]]:
        """扫描输出目录下所有文件，补齐未显式登记的内容（图片等）。"""
        seen = {a["path"] for a in self.artifacts}
        extra: List[Dict[str, Any]] = []
        if not self.root.exists():
            return extra
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            try:
                rel = p.relative_to(self.root).as_posix()
            except ValueError:
                continue
            if rel in seen:
                continue
            extra.append({
                "path": rel,
                "absolute": str(p.resolve()),
                "size_bytes": p.stat().st_size,
                "size": human_bytes(p.stat().st_size),
                "desc": "",
                "kind": _guess_kind(p),
            })
        return extra

    # ------------------------------------------------------------------ #
    def finish(self, status: "str | None" = None, message: str = "",
               print_summary: bool = True) -> Dict[str, Any]:
        """结束运行：写 manifest.json / outputs.txt 并打印清单。可重复调用。"""
        if status:
            self.status = status
        if message:
            self.message = message
        self.elapsed_sec = time.time() - self.t0
        if not self.is_main:
            return {}

        files = self.artifacts + self._scan()
        # 去重（以相对路径为键，保留先登记的、带描述的那条）
        uniq: Dict[str, Dict[str, Any]] = {}
        for f in files:
            uniq.setdefault(f["path"], f)
        files = sorted(uniq.values(), key=lambda x: x["path"])

        manifest = {
            "run_dir": str(self.root.resolve()),
            "project_root": str(self.project_root),
            "started_at": self.started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(self.elapsed_sec, 1),
            "status": self.status,
            "message": self.message,
            "notes": self._notes,
            "n_files": len(files),
            "total_bytes": sum(f["size_bytes"] for f in files),
            "total_size": human_bytes(sum(f["size_bytes"] for f in files)),
            "files": files,
        }

        try:
            (self.root / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            lines = [
                f"运行输出目录（绝对路径）: {self.root.resolve()}",
                f"状态: {self.status}   耗时: {self.elapsed_sec:.1f} s   "
                f"文件数: {len(files)}   总大小: {manifest['total_size']}",
                "",
                f"{'相对路径':<58} {'大小':>10}  说明",
                "-" * 100,
            ]
            for f in files:
                lines.append(f"{f['path']:<58} {f['size']:>10}  {f['desc']}")
            (self.root / "outputs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as e:      # 清单本身失败不能掩盖主流程结果
            self.logger.warning("写出产物清单失败（不影响已有结果）：%s", e)

        if print_summary:
            self.logger.info("")
            log_section(self.logger, f"运行结束：{self.status}")
            self.logger.info("输出目录（绝对路径）：%s", self.root.resolve())
            self.logger.info("生成文件 %d 个，总大小 %s", len(files), manifest["total_size"])
            for f in files:
                self.logger.info("  %-56s %10s  %s", f["path"], f["size"], f["desc"])
            self.logger.info("完整清单：%s", (self.root / "manifest.json").resolve())
            log_section(self.logger, f"取数命令： scp -r user@host:{self.root.resolve()} ./")
        return manifest


def _guess_kind(p: Path) -> str:
    ext = p.suffix.lower()
    return {
        ".png": "figure", ".jpg": "figure", ".pdf": "figure",
        ".csv": "table", ".json": "metrics", ".npz": "array",
        ".npy": "array", ".pth": "checkpoint", ".yaml": "config",
        ".log": "log", ".txt": "report", ".md": "doc",
    }.get(ext, "other")


# --------------------------------------------------------------------------- #
# 配置准备
# --------------------------------------------------------------------------- #
def prepare_config(cfg: Dict,
                   mgr: RunManager,
                   data_root: "str | None" = None,
                   cache_dir: "str | None" = None,
                   norm_stats: "str | None" = None,
                   require_data: bool = True) -> Dict:
    """把配置里的路径统一解析为绝对路径，并指向本次运行的输出目录。

    覆盖优先级：命令行参数 > 环境变量 > 配置文件 > 内置默认值。

    解析后 `cfg["paths"]["run_root"]` 与 `cfg["paths"]["norm_stats"]` 一定指向
    本次运行的输出目录，下游 `data/`、`engine/`、`viz/` 无需改动即可正常工作。
    """
    cfg = expand_env(cfg)
    cfg.setdefault("paths", {})

    # ---- 数据根目录 ----
    root_src = data_root or os.environ.get("FNO_DATA_ROOT") or cfg.get("data", {}).get("root") or "../dataset"
    data_path = resolve_path(root_src, base=mgr.project_root,
                             must_exist=require_data, what="数据集根目录 (data.root)")
    cfg.setdefault("data", {})
    cfg["data"]["root"] = str(data_path)
    if require_data:
        for sub in ("train/reg", "train/shear", "test"):
            if not (data_path / sub).is_dir():
                raise FileNotFoundError(
                    f"数据集目录结构不完整，缺少 {data_path / sub}\n"
                    f"  期望结构：{{root}}/train/reg/*.npz、{{root}}/train/shear/*.npz、{{root}}/test/*.npz")

    # ---- 预计算缓存（可选）----
    cache_src = cache_dir or os.environ.get("FNO_CACHE_DIR") or cfg["data"].get("cache_dir")
    if cache_src:
        cfg["data"]["cache_dir"] = str(resolve_path(cache_src, base=mgr.project_root))
    else:
        cfg["data"]["cache_dir"] = None

    # ---- 归一化统计：优先复用外部给定文件，否则放在本次输出目录 ----
    if norm_stats:
        ns = resolve_path(norm_stats, base=mgr.project_root, must_exist=True,
                          what="归一化统计文件 (norm_stats)")
        cfg["paths"]["norm_stats"] = str(ns)
        cfg["data"]["norm_recompute"] = False
    else:
        cfg["paths"]["norm_stats"] = str(mgr.root / "norm_stats.json")

    # ---- 输出根目录 ----
    cfg["paths"]["run_root"] = str(mgr.root)
    return cfg


# --------------------------------------------------------------------------- #
# 异常与信号
# --------------------------------------------------------------------------- #
def install_signal_handlers(mgr: RunManager, exit_on_signal: bool = True):
    """安装 SIGINT / SIGTERM 处理器，让被中断的长任务也能留下清单与日志。

    nohup / 云平台抢占实例时常用 SIGTERM，装了这个才不会丢掉已完成的部分。
    """
    def _handler(signum, _frame):
        name = signal.Signals(signum).name
        mgr.logger.warning("收到信号 %s，正在保存已有产物后退出……", name)
        mgr.logger.warning("如需续跑，使用 --resume %s", mgr.checkpoints / "emergency.pth")
        mgr.finish(status="interrupted", message=f"被信号 {name} 中断")
        if exit_on_signal:
            sys.exit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass        # 非主线程等场景下无法注册，忽略即可


def run_main(main_fn) -> int:
    """包装 main()，统一处理异常、记录堆栈、保证返回码正确。

    用法： ``sys.exit(run_main(main))``
    """
    try:
        rc = main_fn()
        return int(rc) if rc is not None else 0
    except KeyboardInterrupt:
        traceback.print_exc()
        return 130
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 0
    except Exception as e:
        traceback.print_exc()
        logging.getLogger("fno").error("未捕获异常，进程即将退出：%s: %s",
                                       type(e).__name__, e)
        return 1


__all__ = [
    "PROJECT_ROOT", "RunManager", "prepare_config", "setup_logger",
    "log_section", "install_signal_handlers", "run_main",
    "resolve_path", "expand_env", "load_config", "human_bytes",
]
