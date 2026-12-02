"""训练引擎：DDP 多卡 + 混合精度(AMP) + TF32/cuDNN + 断点续训 + 训练中出图。

单进程（CPU/单卡 debug）时所有分布式逻辑自动退化为 no-op，向后兼容。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from losses import CompositeLoss, masked_rel_l2
from models import build_model
from models.msfno import count_parameters
from utils import AverageMeter, get_logger, set_seed, denormalize
from utils import dist
from viz import plot_loss_curves, plot_field_comparison, FIELD_LABELS


class Trainer:
    """训练器。

    稳定性设计（面向长时间无人值守的云端训练）：
      * 单个 batch 显存不足(OutOfMemoryError)时跳过该 batch 并释放显存，不中断整个训练；
      * 损失出现 NaN/Inf 时跳过该步的参数更新，避免污染整套权重；
      * 任何异常退出前都会保存 `checkpoints/emergency.pth`，可用 `--resume` 续跑；
      * 每个 epoch 结束即落盘 `history.json` 与 `loss_curves.png`，中途被 kill 也留有曲线。

    参数
    ----
    logger : 外部 logger（通常由 `utils.runtime.RunManager` 提供）。
        为 None 时自行创建写到 `run_dir/logs/train.log` 的 logger（仅主进程）。
    """

    def __init__(self, cfg: Dict, loaders, device: torch.device, run_dir: Path,
                 logger: Optional[logging.Logger] = None):
        self.cfg = cfg
        self.loaders = loaders
        self.device = device
        self.run_dir = Path(run_dir)
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.is_main = dist.is_main_process()
        if self.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.ckpt_dir = self.run_dir / "checkpoints"
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        if logger is not None:
            self.logger = logger if self.is_main else None
        else:
            self.logger = (get_logger("trainer", self.run_dir / "logs" / "train.log")
                           if self.is_main else None)
        set_seed(cfg.get("seed", 0) + self.rank)

        # ---- 性能开关：TF32 + cuDNN benchmark（RTX 5090 显著加速） ----
        tcfg = cfg["train"]
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = tcfg.get("cudnn_benchmark", True)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # ---- 模型（可选 torch.compile）----
        self.model = build_model(cfg).to(device)
        if tcfg.get("compile", False) and torch.cuda.is_available():
            try:
                self.model = torch.compile(self.model, mode=tcfg.get("compile_mode", "default"))
                if self.logger: self.logger.info("已启用 torch.compile")
            except Exception as e:
                if self.logger: self.logger.warning(f"torch.compile 失败，回退: {e}")
        self.criterion = CompositeLoss(cfg, norm_stats=getattr(self.loaders, "norm_stats", None))
        self.n_params = count_parameters(self.model)

        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=tcfg["lr"],
            weight_decay=tcfg.get("weight_decay", 1e-4))
        sched = tcfg.get("scheduler", "cosine")
        if sched == "cosine":
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=tcfg["epochs"], eta_min=tcfg.get("lr_min", 1e-6))
        elif sched == "step":
            self.sched = torch.optim.lr_scheduler.StepLR(
                self.opt, step_size=tcfg.get("step_size", 50), gamma=tcfg.get("gamma", 0.5))
        else:
            self.sched = None

        # ---- DDP 包装（多卡时）----
        self.ddp = False
        if self.world > 1 and torch.cuda.is_available():
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[dist.get_local_rank()],
                output_device=dist.get_local_rank(),
                find_unused_parameters=tcfg.get("find_unused_parameters", False),
                static_graph=tcfg.get("static_graph", False))
            self.ddp = True

        # ---- 混合精度 ----
        self.amp_dtype = tcfg.get("amp_dtype", "bf16")
        if self.amp_dtype == "fp16" and torch.cuda.is_available():
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = None
        self.amp_enabled = self.amp_dtype in ("bf16", "fp16") and torch.cuda.is_available()

        self.epochs = tcfg["epochs"]
        self.grad_clip = tcfg.get("grad_clip", 0.0)
        self.history = {"train_loss": [], "val_loss": [], "val_rel_l2": [], "lr": []}
        self.best_val = float("inf")
        self.best_epoch = -1
        self.start_epoch = 0

        ck = cfg.get("checkpoint", {})
        self.save_best = ck.get("save_best", True)
        self.save_last = ck.get("save_last", False)
        self.save_final = ck.get("save_final", True)
        self.vis_every = tcfg.get("vis_every", 1)
        self.vis_dir = self.run_dir / "figures" / "train_progress"
        if self.is_main:
            self.vis_dir.mkdir(parents=True, exist_ok=True)
        self._fixed_vis_batch = None

        if self.logger:
            self.logger.info(f"模型参数量: {self.n_params/1e6:.3f} M | world_size={self.world} "
                             f"| amp={self.amp_dtype if self.amp_enabled else 'off'}")
            lc = cfg.get("loss", {})
            self.logger.info(
                "损失协议: continuity_physical=%s | lambda_g=%s lambda_c=%s | "
                "near_wall=%s (delta=%s) | fusion_mode=%s",
                lc.get("continuity_physical", False), lc.get("lambda_gradient", 0.0),
                lc.get("lambda_continuity", 0.0), lc.get("near_wall_weight", 0.0),
                lc.get("near_wall_delta", 0.5), cfg.get("model", {}).get("fusion_mode", "feature"))
            self.logger.info(f"训练/验证/测试样本数: {loaders.n_train}/{loaders.n_val}/{loaders.n_test} "
                             f"(每卡 batch={tcfg['batch_size']}, 等效 batch≈{tcfg['batch_size']*self.world})")
        self._log_gpu_memory("训练启动前")

    # ------------------------------------------------------------------ #
    def _log_gpu_memory(self, tag: str):
        """打印当前 GPU 显存占用，方便排查 OOM。"""
        if not torch.cuda.is_available():
            return
        try:
            t = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            a = torch.cuda.memory_allocated(self.device) / 1e9
            r = torch.cuda.memory_reserved(self.device) / 1e9
            msg = f"{tag} GPU 显存: 总计 {t:.2f} GB | 已分配 {a:.2f} GB | 预留 {r:.2f} GB | 可用 {t-r:.2f} GB"
            if self.logger:
                self.logger.info(msg)
            if self.is_main:
                print(msg, flush=True)
        except Exception:
            pass

    def _write_status(self, epoch: int, train_loss: float, val_loss: float, val_l2: float):
        """把最新 epoch 状态写成单行文件，方便用户不用 tail 也能一眼看到进度。"""
        if not self.is_main:
            return
        try:
            status_path = self.run_dir / "status.txt"
            status_path.write_text(
                f"Epoch {epoch+1}/{self.epochs} | train_loss={train_loss:.5f} | "
                f"val_loss={val_loss:.5f} | val_relL2={val_l2:.5f} | "
                f"best_val_relL2={self.best_val:.5f} @epoch={self.best_epoch} | "
                f"lr={self.opt.param_groups[0]['lr']:.2e}\n",
                encoding="utf-8")
        except Exception as e:
            if self.logger:
                self.logger.warning(f"写入 status.txt 失败: {e}")

    def _raw_model(self) -> nn.Module:
        return self.model.module if self.ddp else self.model

    def _forward_loss(self, batch):
        x = batch["x"].to(self.device, non_blocking=True)
        y = batch["y"].to(self.device, non_blocking=True)
        mask = batch["mask"].to(self.device, non_blocking=True)
        cond = batch["cond"].to(self.device, non_blocking=True)
        if self.amp_enabled:
            dt = torch.bfloat16 if self.amp_dtype == "bf16" else torch.float16
            with torch.amp.autocast("cuda", dtype=dt):
                pred = self.model(x, cond)
                losses = self.criterion(pred, y, x=x, mask=mask)
        else:
            pred = self.model(x, cond)
            losses = self.criterion(pred, y, x=x, mask=mask)
        return pred, y, mask, losses

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        if hasattr(self.loaders, "train_sampler") and self.loaders.train_sampler is not None:
            self.loaders.train_sampler.set_epoch(epoch)
        t0 = time.time()
        n_batches = len(self.loaders.train)
        log_every = max(1, n_batches // 10)
        run_loss = torch.zeros((), device=self.device)   # GPU 上累加，避免每步 .item() 同步
        n_done = 0
        n_oom = 0            # 显存不足被跳过的 batch 数
        n_bad = 0            # 损失非有限值被跳过的 batch 数
        for bi, batch in enumerate(self.loaders.train):
            self.opt.zero_grad(set_to_none=True)
            try:
                _, _, _, losses = self._forward_loss(batch)
                if self.scaler is not None:
                    self.scaler.scale(losses["total"]).backward()
                    if self.grad_clip and self.grad_clip > 0:
                        self.scaler.unscale_(self.opt)
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    losses["total"].backward()
                    if self.grad_clip and self.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.opt.step()
            except torch.cuda.OutOfMemoryError as e:
                # 长时间训练里最常见的可恢复故障：跳过这一个 batch 继续跑
                n_oom += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self.logger and n_oom <= 5:
                    bs = self.cfg["train"].get("batch_size", "?")
                    self.logger.warning(
                        "[Epoch %d] batch %d 显存不足，已跳过（累计 %d 个）。"
                        "建议调小 train.batch_size（当前 %s），或在启动时加 "
                        "--set train.batch_size=32。错误：%s",
                        epoch + 1, bi + 1, n_oom, bs, e)
                continue
            loss_val = losses["total"].detach()
            if not torch.isfinite(loss_val):
                # bf16/fp16 下偶发；跳过这一步，避免 NaN 污染整套权重
                n_bad += 1
                if self.logger and n_bad <= 5:
                    self.logger.warning(
                        "[Epoch %d] batch %d 损失为 %s，已跳过该步（累计 %d 个）",
                        epoch + 1, bi + 1, loss_val.item(), n_bad)
                continue
            run_loss += loss_val
            n_done += 1
            step = bi + 1
            if self.is_main and (step % log_every == 0 or step == n_batches):
                dt = time.time() - t0
                speed = step / dt if dt > 0 else 0.0
                eta = (n_batches - step) / speed if speed > 0 else 0.0
                avg = (run_loss.item() / max(n_done, 1))
                print(f"[Epoch {epoch+1}/{self.epochs}] batch {step}/{n_batches} "
                      f"({100*step/n_batches:5.1f}%) | loss={avg:.5f} | "
                      f"{speed:.2f} it/s | ETA {eta:.0f}s", flush=True)
        if self.sched is not None:
            self.sched.step()
        if self.logger and (n_oom or n_bad):
            self.logger.warning("[Epoch %d] 本轮跳过 %d 个 OOM batch、%d 个 NaN/Inf batch"
                                "（有效 %d/%d）", epoch + 1, n_oom, n_bad, n_done, n_batches)
        # 多卡平均训练损失
        avg = run_loss.item() / max(n_done, 1)
        if self.world > 1:
            t = torch.tensor([avg], device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            avg = (t.item() / self.world)
        lr = self.opt.param_groups[0]["lr"]
        if self.logger:
            self.logger.info(f"Epoch {epoch:03d} | train_loss={avg:.5f} | lr={lr:.2e} | "
                             f"{time.time()-t0:.1f}s")
        self.history["lr"].append(lr)
        return avg

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        tot_loss = torch.zeros((), device=self.device)
        tot_l2 = torch.zeros((), device=self.device)
        cnt = torch.zeros((), device=self.device)
        for batch in self.loaders.val:
            pred, y, mask, losses = self._forward_loss(batch)
            bsz = batch["x"].shape[0]
            tot_loss += losses["total"].detach() * bsz
            tot_l2 += masked_rel_l2(pred, y, mask).detach() * bsz
            cnt += bsz
        if self.world > 1:
            dist.all_reduce(tot_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(tot_l2, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
        val_loss = (tot_loss / cnt).item()
        val_l2 = (tot_l2 / cnt).item()
        if self.logger:
            self.logger.info(f"Epoch {epoch:03d} | val_loss={val_loss:.5f} | val_relL2={val_l2:.5f}")
        return {"val_loss": val_loss, "val_rel_l2": val_l2}

    # ------------------------------------------------------------------ #
    def fit(self):
        self._maybe_resume()
        if self.logger:
            self.logger.info(
                "开始训练: epochs=%d->%d | train_batches/rank=%d | params=%.3fM | world=%d",
                self.start_epoch, self.epochs, len(self.loaders.train),
                self.n_params / 1e6, self.world)
        cur_epoch = self.start_epoch
        try:
            for epoch in range(self.start_epoch, self.epochs):
                cur_epoch = epoch
                tr = self.train_one_epoch(epoch)
                va = self.validate(epoch)
                if not self.is_main:
                    continue
                self.history["train_loss"].append(tr)
                self.history["val_loss"].append(va["val_loss"])
                self.history["val_rel_l2"].append(va["val_rel_l2"])
                self._save_history()
                self._write_status(epoch, tr, va["val_loss"], va["val_rel_l2"])
                try:
                    plot_loss_curves(self.history, self.run_dir / "loss_curves.png",
                                     title=f"Training Curves — {self.cfg.get('experiment_name','')}")
                except Exception as e:
                    self.logger.warning(f"绘制损失曲线失败: {e}")
                if self.vis_every and (epoch % self.vis_every == 0 or epoch == self.epochs - 1):
                    try:
                        self._save_snapshot(epoch)
                    except Exception as e:
                        self.logger.warning(f"保存训练快照失败: {e}")
                if va["val_rel_l2"] < self.best_val:
                    self.best_val = va["val_rel_l2"]
                    self.best_epoch = epoch
                    if self.save_best:
                        self._save_ckpt("best.pth", epoch)
                if self.save_last:
                    self._save_ckpt("last.pth", epoch)
        except BaseException as e:
            # 任何原因（含 Ctrl-C / SIGTERM / OOM / 磁盘满）退出前都留一份可续跑的权重
            if self.is_main:
                self.logger.error("训练在 epoch %d 中断：%s: %s",
                                  cur_epoch, type(e).__name__, e)
                try:
                    self._save_ckpt("emergency.pth", cur_epoch)
                    self.logger.error("已保存应急检查点：%s（可用 --resume 续跑）",
                                      self.ckpt_dir / "emergency.pth")
                except Exception as se:
                    self.logger.error("保存应急检查点失败：%s", se)
            raise
        dist.barrier()
        if self.is_main and self.save_final:
            self._save_ckpt("final.pth", max(self.epochs - 1, 0))
        if self.logger:
            self.logger.info(f"训练完成，最优 val_relL2={self.best_val:.5f}")
        return self.history

    @torch.no_grad()
    def _save_snapshot(self, epoch: int):
        if self._fixed_vis_batch is None:
            self._fixed_vis_batch = next(iter(self.loaders.val))
        batch = self._fixed_vis_batch
        x = batch["x"].to(self.device); cond = batch["cond"].to(self.device)
        self.model.eval()
        if self.amp_enabled:
            dt = torch.bfloat16 if self.amp_dtype == "bf16" else torch.float16
            with torch.amp.autocast("cuda", dtype=dt):
                pred = self.model(x, cond).float().cpu().numpy()
        else:
            pred = self.model(x, cond).cpu().numpy()
        y = batch["y"].numpy(); mask = batch["mask"].numpy()
        norm = self.loaders.norm_stats
        true_phys = np.stack([denormalize(y[0, c], norm, FIELD_LABELS[c]) for c in range(3)])
        pred_phys = np.stack([denormalize(pred[0, c], norm, FIELD_LABELS[c]) for c in range(3)])
        plot_field_comparison(true_phys, pred_phys, mask[0],
                              self.vis_dir / f"epoch_{epoch:03d}.png",
                              case_name=f"{batch['file'][0]} @ epoch {epoch}")
        self.model.train()

    # ------------------------------------------------------------------ #
    def _save_ckpt(self, name: str, epoch: int):
        torch.save({
            "epoch": epoch,
            "model": self._raw_model().state_dict(),   # 去掉 DDP module. 前缀
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict() if self.sched else None,
            "best_val": self.best_val,
            "best_epoch": self.best_epoch,
            "history": self.history,
            "config": self.cfg,
        }, self.ckpt_dir / name)

    def _maybe_resume(self):
        r = self.cfg["train"].get("resume")
        if not r:
            return
        path = Path(r)
        if not path.exists():
            if self.logger: self.logger.warning(f"断点不存在: {path}")
            return
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self._raw_model().load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        if self.sched and ck.get("scheduler"):
            self.sched.load_state_dict(ck["scheduler"])
        self.start_epoch = ck["epoch"] + 1
        self.best_val = ck.get("best_val", float("inf"))
        self.best_epoch = ck.get("best_epoch", -1)
        self.history = ck.get("history", self.history)
        if self.logger: self.logger.info(f"已从断点恢复: epoch {self.start_epoch}")

    def _save_history(self):
        out = dict(self.history)
        out["best_epoch"] = self.best_epoch          # 0-based，与 train.log / best.pth 一致
        out["best_val_rel_l2"] = self.best_val if self.best_epoch >= 0 else None
        with open(self.run_dir / "history.json", "w") as f:
            json.dump(out, f, indent=2)
