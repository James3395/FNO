# 06 训练引擎

模块：`engine/`（[trainer.py](file:///d:/FNO_Airfoil/engine/trainer.py)），导出 `Trainer`。

## 6.1 设计目标

面向**长时间无人值守的云端训练**，四项稳定性保障：

| 保障 | 实现 |
|---|---|
| 显存不足不中断 | 捕获 `torch.cuda.OutOfMemoryError` → 跳过该 batch + `empty_cache()` |
| 数值异常不污染权重 | 损失非有限值时跳过该 step 的参数更新 |
| 任何异常都可续跑 | `fit()` 的 `except BaseException` 里保存 `emergency.pth` |
| 被 kill 也不丢曲线 | 每 epoch 结束即落盘 `history.json` 与 `loss_curves.png` |

## 6.2 `Trainer.__init__`

[trainer.py#L40-L139](file:///d:/FNO_Airfoil/engine/trainer.py#L40-L139)

初始化顺序（**顺序有依赖，勿随意调整**）：

```python
1. rank/world/is_main ← utils.dist
2. is_main 时创建 run_dir 与 checkpoints/，然后 dist.barrier()
3. logger：外部传入 or 自建（仅主进程写文件）
4. set_seed(cfg.seed + rank)                    # 每卡不同种子
5. TF32 + cudnn.benchmark（仅 CUDA）
6. model = build_model(cfg).to(device)          # 可选 torch.compile
7. criterion = CompositeLoss(cfg, loaders.norm_stats)
8. opt = AdamW(lr, weight_decay)
9. sched = CosineAnnealingLR | StepLR | None
10. [world>1] model = DistributedDataParallel(...)
11. [fp16] scaler = GradScaler("cuda")
12. 记录 epochs / grad_clip / history / best_val / checkpoint 策略
```

### 调度器

| `train.scheduler` | 类 | 参数 |
|---|---|---|
| `"cosine"`（默认） | `CosineAnnealingLR` | `T_max=epochs`, `eta_min=lr_min` |
| `"step"` | `StepLR` | `step_size`, `gamma` |
| 其他 | `None` | 恒定学习率 |

### AMP 策略

```python
amp_dtype ∈ {"bf16", "fp16", "none"}
scaler  = GradScaler("cuda") if amp_dtype=="fp16" and cuda else None
amp_enabled = amp_dtype in ("bf16","fp16") and cuda
```

bf16 不需要 GradScaler（动态范围足够），fp16 需要。谱卷积内部强制 fp32（见 [04 模型](04-model.md#amp-安全性关键实现细节)）。

### DDP 包装

```python
DistributedDataParallel(model, device_ids=[local_rank],
                        find_unused_parameters=tcfg.get(...),
                        static_graph=tcfg.get(...))
```

权重保存时通过 `_raw_model()` 取 `model.module`，**去掉 `module.` 前缀**，
因此评估时单卡直接 `load_state_dict` 即可，无需 DDP 包装。

## 6.3 `train_one_epoch`

[trainer.py#L192-L268](file:///d:/FNO_Airfoil/engine/trainer.py#L192-L268)

```python
def train_one_epoch(self, epoch) -> float:
    self.model.train()
    if train_sampler: train_sampler.set_epoch(epoch)      # DDP 必须
    run_loss = torch.zeros((), device=device)             # GPU 上累加，避免每步 .item()
    for bi, batch in enumerate(loaders.train):
        opt.zero_grad(set_to_none=True)
        try:
            pred, y, mask, losses = self._forward_loss(batch)
            scaler.scale(total).backward() / total.backward()
            clip_grad_norm_(...)                          # grad_clip>0 时
            scaler.step(opt) / opt.step()
        except OutOfMemoryError:  n_oom += 1; empty_cache(); continue
        if not isfinite(loss):    n_bad += 1; continue
        run_loss += loss.detach(); n_done += 1
        # 每 n_batches//10 步打印进度 + ETA
    sched.step()
    avg = run_loss.item() / max(n_done, 1)
    if world > 1: all_reduce(avg) / world                 # 多卡平均
```

性能要点：
- 损失在 GPU 上累加，只在打印/记录时 `.item()`，减少 CPU-GPU 同步。
- 进度打印频率自适应：`log_every = max(1, n_batches // 10)`，每 epoch 约 10 行。
- OOM / NaN 各最多告警 5 次，避免日志刷屏。

## 6.4 `validate`

[trainer.py#L270-L290](file:///d:/FNO_Airfoil/engine/trainer.py#L270-L290)

```python
@torch.no_grad()
def validate(self, epoch) -> {"val_loss", "val_rel_l2"}:
    tot_loss += losses["total"] * bsz          # batch 加权平均
    tot_l2   += masked_rel_l2(pred, y, mask) * bsz
    [DDP] all_reduce(tot_loss), all_reduce(tot_l2), all_reduce(cnt)
    val_loss = (tot_loss/cnt); val_l2 = (tot_l2/cnt)
```

- `val_rel_l2` 用 `masked_rel_l2`（与训练数据项同实现，但不含梯度/连续性项）。
- **batch 大小加权**：最后一个不满的 batch 不会被高估权重。
- `best.pth` 的选择依据就是这个 `val_rel_l2`。

## 6.5 `fit`

[trainer.py#L293-L347](file:///d:/FNO_Airfoil/engine/trainer.py#L293-L347)

```python
def fit(self):
    self._maybe_resume()
    for epoch in range(start_epoch, epochs):
        tr = train_one_epoch(epoch)
        va = validate(epoch)
        if not is_main: continue
        history append  → _save_history()  → _write_status()
        plot_loss_curves(loss_curves.png)
        if vis_every and (epoch % vis_every == 0 or last): _save_snapshot()
        if va.val_rel_l2 < best_val: best_val=..., _save_ckpt("best.pth")
        if save_last: _save_ckpt("last.pth")
    except BaseException:                       # Ctrl-C / SIGTERM / OOM / 磁盘满
        _save_ckpt("emergency.pth")
        raise
    dist.barrier()
    if save_final: _save_ckpt("final.pth")
```

### 每个 epoch 的落盘产物

| 文件 | 内容 | 频率 |
|---|---|---|
| `history.json` | `train_loss`, `val_loss`, `val_rel_l2`, `lr`, `best_epoch`, `best_val_rel_l2` | 每 epoch 覆盖 |
| `status.txt` | 单行进度摘要（`Epoch N/M \| train_loss \| val_loss \| val_relL2 \| best \| lr`） | 每 epoch 覆盖 |
| `loss_curves.png` | 左：损失曲线（log y）；右：val rel-L2 + 最优 epoch 标注 | 每 epoch 覆盖 |
| `figures/train_progress/epoch_NNN.png` | 固定验证 batch 的真值/预测/误差云图 | 每 `vis_every` |
| `checkpoints/best.pth` | 验证最优 | 刷新时 |

`_save_snapshot` 用一个**固定的验证 batch**（`_fixed_vis_batch`，首次调用时缓存），
保证不同 epoch 的对比图是同一批样本，可直接看出收敛趋势。

## 6.6 检查点格式

[trainer.py#L372-L382](file:///d:/FNO_Airfoil/engine/trainer.py#L372-L382)

```python
torch.save({
    "epoch": epoch,
    "model": self._raw_model().state_dict(),   # 无 DDP 前缀
    "optimizer": self.opt.state_dict(),
    "scheduler": self.sched.state_dict() if sched else None,
    "best_val": self.best_val,
    "best_epoch": self.best_epoch,
    "history": self.history,
    "config": self.cfg,                        # 完整配置，便于溯源
}, ckpt_dir / name)
```

**评估时必须读 `ck["model"]` 字段**，而不是直接 `torch.load` 整个对象。
`evaluate.py` 对此有明确报错提示（见 [07 评估与指标](07-evaluation.md#72-权重加载)）。

## 6.7 断点续训 `_maybe_resume`

[trainer.py#L384-L401](file:///d:/FNO_Airfoil/engine/trainer.py#L384-L401)

```python
r = cfg["train"].get("resume")
ck = torch.load(r, map_location=device, weights_only=False)
raw_model().load_state_dict(ck["model"])
opt.load_state_dict(ck["optimizer"])
sched.load_state_dict(ck["scheduler"])
start_epoch = ck["epoch"] + 1
best_val, best_epoch, history ← ck
```

**续训的三条铁律**：

1. 必须同时指定 `--norm-stats <原 run>/norm_stats.json`，否则归一化不一致。
2. 必须把 `data.norm_recompute` 改为 `false`，否则统计量被重算、缓存桶被删。
3. 架构配置必须与断点时的 `config` 完全一致（shape mismatch 会直接报错）。

## 6.8 状态与监控

训练过程中可用的三个「不看日志也能知道进度」的入口：

```bash
cat <run>/status.txt                       # 单行：epoch / loss / best / lr
cat <run>/logs/run.log                     # 完整日志
tail -f <run>/logs/run.log                 # 实时跟随
```

`_log_gpu_memory(tag)` 在启动前后打印显存占用（总计/已分配/预留/可用），
是排查 OOM 的第一手信息。

## 6.9 与 `utils.dist` 的配合

`Trainer` 中所有分布式调用都走 `utils.dist` 的退化封装：

| 调用 | 单进程行为 | 多进程行为 |
|---|---|---|
| `dist.get_world_size()` | 1 | 真实 world |
| `dist.get_rank()` | 0 | 真实 rank |
| `dist.is_main_process()` | `True` | rank 0 为 True |
| `dist.barrier()` | no-op | 同步 |
| `dist.all_reduce(t)` | 返回原张量 | 真实求和 |
| `dist.broadcast_object(obj)` | 原样返回 | 从 rank 0 广播 |
| `dist.init_distributed("nccl")` | `False`（未 torchrun） | 初始化进程组 |

因此 `python train.py ...` 与 `torchrun --nproc_per_node=4 train.py ...`
是**完全同一条代码路径**，无需任何条件分支。

## 6.10 退出码约定

| 场景 | 返回码 | 触发点 |
|---|---|---|
| 正常完成 | 0 | `main()` return 0 |
| 未捕获异常 | 1 | `run_main` / `except Exception` |
| Ctrl-C | 130 | `except KeyboardInterrupt` |
| 被信号终止 | 128 + signum | `install_signal_handlers` |
