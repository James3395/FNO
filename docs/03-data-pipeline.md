# 03 数据管线

模块：`data/`（[data/dataset.py](file:///d:/FNO_Airfoil/data/dataset.py) 单文件 616 行 + 导出壳）
对外导出（[data/\_\_init\_\_.py](file:///d:/FNO_Airfoil/data/__init__.py)）：
`AirfoilDataset`、`build_dataloaders`、`compute_or_load_norm_stats`、
`CHANNEL_NAMES`、`INPUT_FIELDS`、`OUTPUT_FIELDS`。

## 3.1 数据契约

| 常量 | 值 | 用途 |
|---|---|---|
| `CHANNEL_NAMES` | `["U_field","AoA_field","mask","p","u","v"]` | 原始 npz 通道顺序 |
| `INPUT_FIELDS` | `["mask","sdf","U_field","AoA_field","shear_field","coord_x","coord_y"]` | 构造后的 X 通道顺序 |
| `OUTPUT_FIELDS` | `["p","u","v"]` | 监督目标顺序 |
| `_STANDARDIZE_INPUTS` | `["sdf","U_field","AoA_field","shear_field"]` | 需要减均值除标准差的输入字段（**当前未被引用，仅作文档性常量**） |

目录结构（由 `utils/runtime.prepare_config` 强校验）：

```
{data.root}/train/reg/*.npz
{data.root}/train/shear/*.npz
{data.root}/test/*.npz
```

默认 `data.root = ${FNO_DATA_ROOT:-../dataset}`，即**项目根目录的兄弟目录**。

## 3.2 文件名解析 `parse_filename`

[dataset.py#L58-L89](file:///d:/FNO_Airfoil/data/dataset.py#L58-L89)

```python
def parse_filename(stem: str) -> Dict[str, object]:
    """返回 {airfoil, velocity, aoa, shear, speed, alpha_deg}"""
```

解析规则（`parts = stem.split("_")`，`parts[0]` 为翼型名，其后各段 `/100`）：

| 数字段数 | 条件 | 解释 | 赋值 |
|---|---|---|---|
| 2 | — | `reg` / `test` | `velocity=Ux`, `aoa=Uy` |
| 3 | 翼型名以 `hybrid` 开头 | `hybrid` 正则集 | `velocity=nums[1]`, `aoa=nums[2]`（`nums[0]` 是变体索引，被忽略） |
| 3 | 其他 | `shear` | `shear=nums[0]`, `velocity=nums[1]`, `aoa=nums[2]` |
| ≥4 | — | `hybrid` 剪切集 | `shear=nums[1]`, `velocity=nums[2]`, `aoa=nums[3]` |

派生量（**物理含义正确的一对**）：

```python
out["speed"]     = hypot(velocity, aoa)          # 真实来流速度 U∞
out["alpha_deg"] = degrees(atan2(aoa, velocity)) # 真实攻角
```

> ⚠️ 全仓库所有「攻角」与「来流速度」都必须通过 `speed` / `alpha_deg` 获取，
> **绝不能**直接把 `meta["aoa"]` 当角度、`meta["velocity"]` 当速度。
> 历史 bug（见 [scripts/forces_fix.py](file:///d:/FNO_Airfoil/scripts/forces_fix.py#L61-L73) 的 `forces_old`）
> 正是犯了这个错，导致 CL/CD 量级错 1~2 个数量级。
> `scripts/verify_data.py` 用「文件名 vs 存储通道」交叉核对这条解析规则。

## 3.3 SDF 计算 `compute_sdf`

[dataset.py#L92-L103](file:///d:/FNO_Airfoil/data/dataset.py#L92-L103)

```python
def compute_sdf(mask: np.ndarray) -> np.ndarray:
    """流体域为正、固体域为负，单位=像素"""
```

- 主路径：`scipy.ndimage.distance_transform_edt`
  - `d_out = edt(~solid)`：到固体的距离（流体域 > 0）
  - `d_in = edt(solid)`：到流体的距离（固体域 > 0）
  - `sdf = d_out - d_in`
- 退化路径（无 scipy）：`(0.5 - mask) * 10`
- 全固/全流退化：`±10`

**成本提示**：EDT 是全流程最贵的预处理步骤，因此缓存机制优先缓存 SDF。

## 3.4 压力重参数化 `_apply_p_transform`

[dataset.py#L113-L143](file:///d:/FNO_Airfoil/data/dataset.py#L113-L143)

```python
_dyn_q(meta)  -> q = 0.5 * U∞² + 1e-8        # 动压，rho=1
_apply_p_transform(p, meta, mask, transform)
```

| `transform` | 变换 | 动机 |
|---|---|---|
| `"none"` | $p$ | 论文主口径 |
| `"over_q"` | $p/q$ | 消去幅值随 $U^2$ 的标度 |
| `"center"` | $p - \overline{p}_{\text{fluid}}$ | **规范固定**：力与载荷只依赖压力差 |
| `"center_over_q"` | $(p - \overline{p})/q$ | 两者结合 |

对应消融变体 `p_center` / `p_over_q` / `p_center_over_q`（见 [09 实验脚本](09-experiments.md)）。
注意：`center` / `center_over_q` 会改变监督目标本身，因此其**测试误差与主模型不可直接比较**
（评估时必须用与训练一致的口径）。

## 3.5 样本装配 `assemble_sample`（单一事实来源）

[dataset.py#L146-L182](file:///d:/FNO_Airfoil/data/dataset.py#L146-L182)

```python
def assemble_sample(arr, meta, norm_stats, use_sdf, use_coord,
                    grid=128, sdf=None, p_transform="none"):
    """返回 x (C_in,H,W), y (3,H,W), mask (H,W)"""
```

装配顺序：

```
feats = [mask]                      # 不标准化
if use_sdf:  feats.append(std(sdf))
feats += [std(U_field), std(AoA_field), std(shear_field)]
if use_coord: feats += [coord_x, coord_y]    # [-1,1] 网格，不标准化
x = stack(feats)                    # C_in = 1 + use_sdf + 3 + 2*use_coord
y = stack([std(p), std(u), std(v)])
```

其中 `_std(name, x) = (x - mean) / (std + 1e-8)`，统计量来自 `norm_stats[name]`。

`sdf` 参数的作用：传入**已算好的原始（未标准化）SDF** 时跳过 `compute_sdf`，
供 `cache_mode="sdf"` 使用——这是把最贵的 EDT 前置的关键。

**坐标索引起点**（`models/msfno.py` 依赖）：

```python
coord_start = 1 + (1 if use_sdf else 0) + 3
```

## 3.6 数据集类 `AirfoilDataset`

[dataset.py#L185-L280](file:///d:/FNO_Airfoil/data/dataset.py#L185-L280)

```python
AirfoilDataset(files, norm_stats=None, use_sdf=True, use_coord=True,
               grid_size=128, cache_dir=None, cache_mode="full",
               p_transform="none")
```

`__getitem__` 返回 dict：

| 键 | 类型 | 说明 |
|---|---|---|
| `x` | `(C_in,H,W) float32` | 模型输入 |
| `y` | `(3,H,W) float32` | 标准化后的监督目标 |
| `mask` | `(H,W) float32` | 1=固体（**不标准化**，供损失与指标掩码） |
| `cond` | `(3,) float32` | FiLM 条件向量，见下 |
| `meta` | dict | `parse_filename` 结果 |
| `file` | str | 样本名（用于图表标题与溯源） |

`cond` 的构造（[dataset.py#L229-L234](file:///d:/FNO_Airfoil/data/dataset.py#L229-L234)）：

```python
cond = [std_scalar("U_field", meta["velocity"]),
        std_scalar("AoA_field", meta["aoa"]),
        std_scalar("shear_field", meta["shear"])]
```

即用**场统计量**去标准化**标量工况**。这是一种近似（场统计含空间分布），
但与 `shear_field` 常数场的标准化口径自洽，属既定实现。

### 两条读取路径

```
cache_dir is not None
├─ cache_mode == "sdf"  → 读 npz(6,H,W) + 读 sdf_<key>.npy → assemble_sample(sdf=...)
└─ cache_mode == "full" → 读 <key>.npy（已含 x|y 拼接）→ 直接切片
cache_dir is None        → 读 npz → assemble_sample（现场算 SDF）
```

缓存键：`{父目录名}_{文件名}.npy`，例如 `test_ag09_2028_-174.npy`；
`sdf` 模式前缀 `sdf_`。父目录名参与键，保证 `train/reg`、`train/shear`、`test` 不冲突。

## 3.7 归一化统计 `compute_or_load_norm_stats`

[dataset.py#L286-L343](file:///d:/FNO_Airfoil/data/dataset.py#L286-L343)

```python
compute_or_load_norm_stats(files, cache_path, max_files=2000,
                           recompute=False, p_transform="none")
```

行为：

1. 若 `cache_path` 存在且 `recompute=False` → 直接 `json.load` 返回。
2. 否则用 **固定种子 0** 打乱、取前 `max_files` 个文件，流式累加一阶/二阶矩。
3. 统计域：`sdf` 全域，其余字段**仅流体域**（`mask < 0.5`）。
4. `shear_field` 不走 `_acc`，而是收集各文件文件名里的 `shear` 值直接求 mean/std。
5. `p` 通道按 `p_transform` 变换后的量统计，与 `assemble_sample` 一致。

输出形如：

```json
{ "sdf": {"mean": 0.0, "std": 26.1}, "p": {...}, "u": {...}, "v": {...},
  "U_field": {...}, "AoA_field": {...}, "shear_field": {...} }
```

> ⚠️ **子集固定**：`max_files` 只决定统计样本量，而抽样种子恒为 0，不随 `cfg.seed` 变化。
> 这保证了多种子实验共享同一套统计量（否则不同种子的归一化不一致，指标不可比）。
> 但因此**划分随 `cfg.seed` 变化时，统计量的抽样集可能落在验证集里**——
> 实际影响很小（统计量是全局近似），若严格划分需设 `data.split_seed` 固定。

## 3.8 数据收集与划分

```python
collect_files(data_root) -> {"reg": [...], "shear": [...], "test": [...]}
split_train_val(files, val_ratio=0.05, seed=0, by_airfoil=False) -> (train, val)
```

`split_train_val` 两种模式：

| 模式 | 行为 | 用途 |
|---|---|---|
| `by_airfoil=False` | 逐文件随机打乱，前 `n_val` 个作验证 | 快速调试 |
| `by_airfoil=True` | 按翼型分组 → 打乱翼型 → 前 `n_val` 个翼型整体进验证集 | **测几何泛化**（`cloud_full` 默认） |

`n_val = max(1, int(N * val_ratio))`，注意**至少 1 个**（翼型或样本）。

划分种子优先级（[dataset.py#L504-L509](file:///d:/FNO_Airfoil/data/dataset.py#L504-L509)）：
`data.split_seed`（若显式设置）> `cfg.seed`。

划分清单落盘（仅主进程、且 `cfg["paths"]["run_root"]` 存在时）：

```
<run_root>/split_manifest.json
{
  "seed", "split_seed", "val_ratio", "val_by_airfoil",
  "n_train","n_val","n_test",
  "train_airfoils","val_airfoils","test_airfoils",   # 排序后的翼型名集合
  "train","val","test"                                # 各样本 stem 列表
}
```

这份清单是**可验证的 split list**：翼型集合 disjoint 可核查，跨种子可追溯。

## 3.9 预计算缓存 `build_cache`

[dataset.py#L390-L463](file:///d:/FNO_Airfoil/data/dataset.py#L390-L463)

```python
build_cache(files, cache_dir, norm_stats, use_sdf, use_coord, grid=128,
            n_workers=8, cache_mode="full", cache_dtype="float32", p_transform="none")
```

| 模式 | 缓存内容 | 全量体积 | 训练时 I/O |
|---|---|---|---|
| `"full"` | `(C_in+3, H, W)` 拼接数组 | ≈34 GB | 完全不碰 npz，最省 |
| `"sdf"` | 仅 1 通道原始 SDF | ≈3.4 GB | 仍读 npz（解压便宜），跳过 EDT |

工程细节：

1. **磁盘空间预检**：按 `elem=4B`、`bytes_per = (C_in+3)·grid²·elem` 估算，
   乘 1.15 余量后与 `shutil.disk_usage().free` 比较，不足则抛带建议的 `RuntimeError`。
2. **增量构建**：只计算缺失的 `key`，支持中断后续建。
3. **多进程**：`multiprocessing.Pool(min(n_workers, len(args)))` + `imap_unordered`。
4. **缓存桶命名**（[dataset.py#L552-L564](file:///d:/FNO_Airfoil/data/dataset.py#L552-L564)）：

```
{cache_dir}/sdf{0|1}_coord{0|1}[_{p_transform}]/{cache_mode}/
```

这样切换 `use_sdf`/`use_coord`/`p_transform` 会自动落到不同目录，不会读到错的数据。
`norm_recompute=true` 时会 `rmtree` 该桶目录强制重建。

`max_samples`（debug 模式）非空时**不建缓存**，避免为几十个样本写几十 GB。

## 3.10 DataLoader 构建 `build_dataloaders`

[dataset.py#L477-L615](file:///d:/FNO_Airfoil/data/dataset.py#L477-L615)

返回 `LoaderBundle`（dataclass）：

```python
@dataclass
class LoaderBundle:
    train, val, test: DataLoader
    norm_stats: Dict
    n_train, n_val, n_test: int
    # 运行期附加：train_sampler（仅 DDP）
```

关键逻辑：

| 环节 | 实现 |
|---|---|
| 空数据保护 | `train/(reg|shear)` 下无 npz 时抛 `FileNotFoundError` 并提示检查 `data.root` |
| 样本池 | `reg + shear` 合并后划分；`test` 独立全量 |
| `max_samples` | 打乱后截断；测试集取 `max(1, min(len, max_samples//10))` |
| 缓存目录 | 仅当 `cache_dir` 配置且无 `max_samples` 时启用 |
| Windows 兼容 | `os.name == "nt"` 时**强制 `num_workers=0`**（spawn 无法 pickle 局部 `collate`） |
| 分布式 | `world>1` 时 train/val 用 `DistributedSampler`（train `drop_last=True`，val 不 shuffle） |
| `persistent_workers` | 仅在 `num_workers>0` 时生效 |
| `prefetch_factor` | 仅在 `num_workers>0` 时传入（否则 torch 报错） |
| `collate` | 栈化 `x/y/mask/cond`，`meta/file` 保持 list |

## 3.11 数据规模参考

来自 [deploy/README.md](file:///d:/FNO_Airfoil/deploy/README.md#L234) 的自检期望值：

```
train/reg   26722 条
train/shear 27108 条
test           90 条   （30 个未见翼型 × 3 工况）
```

`val_ratio=0.05` + `val_by_airfoil=true` → 验证集约为若干个完整翼型的全部工况。

## 3.12 修改数据管线的检查清单

1. 通道顺序变了？同步改 `INPUT_FIELDS`、`assemble_sample`、`MSFNO.coord_start`、
   `CompositeLoss._near_wall`（SDF 固定取 `x[:,1:2]`）、`gate_diagnostics._gate_weights`（coords 切片）。
2. 改了归一化？必须 `data.norm_recompute=true` 重建统计量，否则缓存与统计错配。
3. 换了 `p_transform`？`full` 缓存桶名带后缀会自动区分，但**评估口径必须与训练一致**。
4. 想复现旧的划分？设置 `data.split_seed` 固定。
