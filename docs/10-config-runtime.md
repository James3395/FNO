# 10 配置与运行时

涉及：`configs/*.yaml`、[utils/common.py](file:///d:/FNO_Airfoil/utils/common.py)、
[utils/runtime.py](file:///d:/FNO_Airfoil/utils/runtime.py)、
[utils/dist.py](file:///d:/FNO_Airfoil/utils/dist.py)。

## 10.1 配置文件一览

| 文件 | 用途 | 关键差异 |
|---|---|---|
| [debug.yaml](file:///d:/FNO_Airfoil/configs/debug.yaml) | CPU 冒烟（64 样本 / 2 epoch） | `width=32`, `n_layers=2`, `batch=4`, `amp=none`, `num_workers=2` |
| [cloud_full.yaml](file:///d:/FNO_Airfoil/configs/cloud_full.yaml) | 单卡 RTX 5090 32G 全量 | `batch=64`, `lr=1e-3`, `cache_mode=sdf`, `norm_recompute=true` |
| [cloud_p1medium.yaml](file:///d:/FNO_Airfoil/configs/cloud_p1medium.yaml) | P1.medium 40GB 共享卡 | `batch=32`, `lr=5e-4`（保持 per-sample 梯度强度） |
| [cloud_ablation.yaml](file:///d:/FNO_Airfoil/configs/cloud_ablation.yaml) | 消融/基线套件 | `norm_recompute=false`, `save_final=false`, `vis_every=10` |
| [eval_cloud.yaml](file:///d:/FNO_Airfoil/configs/eval_cloud.yaml) | 云端评估 | `batch=16`, `amp=none`, `norm_recompute=false`（**必须**） |
| [eval_local.yaml](file:///d:/FNO_Airfoil/configs/eval_local.yaml) | 本地 CPU 评估 | 含绝对路径 `D:/PC/FNO/dataset`（**唯一例外**），`num_workers=0` |

> `eval_local.yaml` 是全仓库唯一带绝对路径的配置，用于本地临时评估。
> 云端部署请勿使用它。

## 10.2 YAML 结构

```yaml
experiment_name: cloud_full      # 仅用于图表标题
seed: 0
mode: cloud                      # 信息性字段

paths:
  norm_stats: null               # 运行时填充为 <输出目录>/norm_stats.json
  run_root:   null               # 运行时填充为自动创建的输出目录

data:
  root: ${FNO_DATA_ROOT:-../dataset}
  max_samples: null              # debug 时限制样本数
  cache_dir: ${FNO_CACHE_DIR:-}  # 空 → 不用缓存
  cache_mode: sdf                # sdf | full
  cache_dtype: float32           # float16 可减半
  cache_n_workers: 16
  val_ratio: 0.05
  val_by_airfoil: true           # 按翼型划分 → 测几何泛化
  split_seed: null               # 固定划分种子（多种子实验用）
  norm_max_files: 8000
  norm_recompute: true
  p_transform: none              # none|over_q|center|center_over_q

model:
  arch: msfno                    # msfno | unet | mlp（默认 msfno）
  in_channels: 7                 # 装饰性，实际由开关推算
  out_channels: 3
  width: 64
  modes1: 32
  modes2: 32
  modes_list: [[12,12],[24,24],[48,48]]
  n_layers: 6
  cond_dim: 3
  proj_hidden: 128
  use_multiscale: true
  use_local_bypass: true
  use_film: true
  use_sdf: true
  use_coord: true
  fusion_mode: feature           # feature|uniform|global|coord
  grid_size: 128

loss:
  use_mask: true
  near_wall_weight: 1.0
  near_wall_delta: 0.5
  lambda_gradient: 0.1
  lambda_continuity: 0.01
  continuity_physical: false

checkpoint:
  save_best: true
  save_last: false
  save_final: true
  delete_after_eval: false       # 消融套件专用

train:
  epochs: 50
  batch_size: 64
  lr: 0.001
  lr_min: 0.000001
  weight_decay: 0.0001
  scheduler: cosine              # cosine|step
  grad_clip: 1.0
  num_workers: 12
  pin_memory: true
  persistent_workers: true
  prefetch_factor: 4
  vis_every: 5
  amp_dtype: bf16                # bf16|fp16|none
  cudnn_benchmark: true
  compile: false
  compile_mode: default
  find_unused_parameters: false
  static_graph: false
  resume: null                   # 由 --resume 填入

eval:
  num_vis_cases: 12
```

## 10.3 路径解析（无绝对路径原则）

### 环境变量占位

`utils.common.expand_env` 递归展开 `${VAR}` 与 `${VAR:-默认}`：

```python
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
# 变量未定义且无默认值 → 展开为空串
```

支持的环境变量：

| 变量 | 作用 | 默认 |
|---|---|---|
| `FNO_PROJECT_ROOT` | 项目根目录 | 本文件所在目录 |
| `FNO_DATA_ROOT` | 数据集根 | `../dataset` |
| `FNO_OUTPUT_ROOT` | 输出根 | `<项目根>/outputs` |
| `FNO_CACHE_DIR` | 缓存目录 | 空（不用缓存） |

### `resolve_path`

```python
resolve_path(p, base=None, must_exist=False, what="")
```

1. `expand_env` + `os.path.expanduser`
2. 相对路径相对 `base`（默认 `PROJECT_ROOT`）解析
3. `.resolve()`
4. `must_exist=True` 且不存在 → 抛 `FileNotFoundError`，错误信息里带三条排查建议

### 覆盖优先级

```
命令行参数  >  环境变量  >  配置文件  >  内置默认值
```

实现于 `prepare_config`。

## 10.4 `prepare_config`

[utils/runtime.py#L337-L384](file:///d:/FNO_Airfoil/utils/runtime.py#L337-L384)

```python
prepare_config(cfg, mgr, data_root=None, cache_dir=None,
               norm_stats=None, require_data=True) -> cfg
```

依次处理：

| 步骤 | 结果 |
|---|---|
| 1. `data.root` | `--data-root` > `FNO_DATA_ROOT` > `cfg.data.root` > `"../dataset"`，解析为绝对路径 |
| 2. 结构校验 | `require_data=True` 时强校验 `train/reg`、`train/shear`、`test` 三个子目录存在 |
| 3. `data.cache_dir` | `--cache-dir` > `FNO_CACHE_DIR` > 配置值；空则为 `None` |
| 4. `paths.norm_stats` | 显式指定则解析并要求存在（并强制 `norm_recompute=false`）；否则指向 `<本次输出目录>/norm_stats.json` |
| 5. `paths.run_root` | 恒等于本次输出目录 |

**关键保证**：解析后 `cfg["paths"]["run_root"]` 与 `cfg["paths"]["norm_stats"]`
一定指向本次运行的输出目录，下游 `data/`、`engine/`、`viz/` 无需任何改动。

## 10.5 `RunManager` —— 输出目录与产物清单

[utils/runtime.py#L134-L321](file:///d:/FNO_Airfoil/utils/runtime.py#L134-L321)

### 目录创建

```python
mgr = RunManager(output_root=None, tag=None)
# → <output_root>/output_YYYYMMDD_HHMMSS[_<tag>]/
```

- 目录名**仅由 rank 0 决定**，再通过 `broadcast_object` 广播给其它 rank
  （避免多卡时间戳不一致导致各写各的目录）。
- 同一秒内重复启动时自动加 `-2`、`-3` 后缀，**绝不覆盖**。
- `tag` 经 `_safe()` 清理：只保留字母数字与 `-_`。

### 子目录

```
<run>/logs/          run.log（仅主进程写）
<run>/checkpoints/   best.pth / final.pth / last.pth / emergency.pth
<run>/figures/       所有图
<run>/metrics/       csv / json
<run>/raw/           npz / csv 原始数组
```

### 产物登记

```python
mgr.add(path, desc="", kind="")   # 仅当文件存在时登记；路径统一转 POSIX 分隔符
mgr.note(text)                    # 写入 manifest 的 notes
mgr.finish(status=, message=)     # 写 manifest.json + outputs.txt + 打印清单
```

`finish()` 会：
1. 把显式登记项与 `_scan()` 扫描到的未登记文件合并去重（以相对路径为键，保留带描述的那条）；
2. 写 `manifest.json`（含 `run_dir`、`started_at`、`elapsed_sec`、`status`、`message`、`notes`、`files[]`）；
3. 写 `outputs.txt`（人类可读的表格版）；
4. 打印清单与 `scp` 取数命令。

`finish()` 可**重复调用**（信号处理器里会调一次，`finally` 里再调一次）。

`_guess_kind(p)` 按扩展名推断产物类型：`.png/.jpg/.pdf→figure`、`.csv→table`、
`.json→metrics`、`.npz/.npy→array`、`.pth→checkpoint`、`.yaml→config`、`.log→log`。

## 10.6 日志

```python
setup_logger(name="fno", log_file=None, level=INFO, write_file=True)
```

- 同一份内容同时输出到 **stdout** 与 `<run>/logs/run.log`；
- 重复调用不会重复挂 handler（按类型与路径去重）；
- Windows 下强制 `sys.stdout.reconfigure(encoding="utf-8")`，避免 `²`、`→` 等字符
  触发 GBK 编码错误；
- `log_section(logger, title)` 打印 72 字符分隔线，便于在长日志里定位阶段。

## 10.7 信号处理与退出

```python
install_signal_handlers(mgr, exit_on_signal=True)
```

捕获 `SIGINT` / `SIGTERM`：先 `mgr.finish(status="interrupted")` 落盘清单，
再 `sys.exit(128 + signum)`。同时打印续跑提示：

```
如需续跑，使用 --resume <run>/checkpoints/emergency.pth
```

`run_main(main_fn)` 统一包装入口：捕获 `KeyboardInterrupt→130`、
`SystemExit→原码`、其他异常→打印堆栈并返回 1。

## 10.8 `utils.dist` 完整 API

| 函数 | 单进程 | 多进程 |
|---|---|---|
| `is_distributed()` | `False` | `True` |
| `get_world_size()` | 1 | world |
| `get_rank()` | 0 | rank |
| `is_main_process()` | `True` | rank==0 |
| `get_local_rank()` | `int(os.environ["LOCAL_RANK"])`，默认 0 | 同 |
| `init_distributed(backend="nccl")` | `False`（无 RANK/WORLD_SIZE） | 初始化进程组 + `set_device(local_rank)` |
| `barrier()` | no-op | `dist.barrier()` |
| `cleanup()` | no-op | barrier + `destroy_process_group()` |
| `reduce_sum(t)` | 返回原张量 | `all_reduce(SUM)` |
| `broadcast_object(obj, src=0)` | 原样返回 | `broadcast_object_list` |
| `all_gather_cat(t)` | 返回原张量 | `all_gather` 后 `cat` |

**使用约束**：`broadcast_object` 要求所有 rank 都调用，且必须在
`init_process_group` 之后。`RunManager` 的目录名同步依赖这一点。

## 10.9 命令行参数总表

### `train.py`

| 参数 | 说明 |
|---|---|
| `--config`（必填） | YAML 路径，相对项目根亦可 |
| `--set k=v ...` | 覆盖任意配置项，点分路径，自动推断类型 |
| `--data-root` | 覆盖 `data.root` 与 `FNO_DATA_ROOT` |
| `--output-root` | 覆盖 `FNO_OUTPUT_ROOT` |
| `--cache-dir` | 预计算缓存目录 |
| `--norm-stats` | 复用已有归一化统计（**续训必须**） |
| `--resume` | 断点续训（恢复权重/优化器/调度器/历史） |
| `--tag` | 输出目录后缀 |
| `--device` | `cuda:0` / `cpu` |

`apply_overrides` 的类型推断顺序：`int` → `float` → `"true"/"false"` → `"null"/"none"` → 原字符串。

### `evaluate.py`

| 参数 | 说明 |
|---|---|
| `--config`（必填） | 架构须与权重一致 |
| `--ckpt`（必填） | `auto` 或显式路径 |
| `--norm-stats` | 为空时按 `<ckpt>/../../norm_stats.json` → `<输出目录>/norm_stats.json` 查找 |
| `--num-vis-cases` | 覆盖 `eval.num_vis_cases` |
| `--save-raw` / `--no-save-raw` | 是否落盘 `raw/test_arrays.npz`（默认开） |
| `--skip-resolution-transfer` | 跳过 64×64 迁移（省时间，但 Table 3 需要它） |
| `--data-root` / `--output-root` / `--cache-dir` / `--tag` / `--device` | 同上 |

## 10.10 产物目录树（运行时）

```
<output_root>/output_<ts>[_<tag>]/
├── manifest.json            产物清单（相对/绝对路径、大小、说明、kind）
├── outputs.txt              清单纯文本版
├── config_resolved.yaml     实际生效配置（含 --set 覆盖）
├── status.txt               最近 epoch 单行状态
├── split_manifest.json      数据划分清单（翼型 disjoint 可核查）
├── norm_stats.json          归一化统计量
├── history.json             逐 epoch 损失/指标
├── loss_curves.png          训练曲线（每 epoch 更新）
├── logs/run.log
├── checkpoints/{best,final,last,emergency}.pth
├── metrics/{metrics.csv, forces.csv, metrics_summary.json,
│            paper_metrics.json, pressure_gauge.json}
├── raw/{test_arrays.npz, test_meta.csv}
└── figures/...
```

消融套件在 `<run>/ablation/` 下：

```
ablation/
├── ablation_results.json    各变体指标（含 <变体>__error 失败记录）
├── ablation_summary.csv
├── ablation_bar.png
└── <变体>/                  各自的 config_resolved / history / checkpoints / per_sample_metrics.csv
```
