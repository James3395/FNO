# 04 模型

模块：`models/`（[spectral.py](file:///d:/FNO_Airfoil/models/spectral.py)、
[msfno.py](file:///d:/FNO_Airfoil/models/msfno.py)、
[baselines.py](file:///d:/FNO_Airfoil/models/baselines.py)）。

## 4.1 谱卷积 `SpectralConv2d`

[spectral.py#L31-L56](file:///d:/FNO_Airfoil/models/spectral.py#L31-L56)

标准 FNO 的 2D 谱卷积：`rFFT → 保留低频 modes → 复乘 → irFFT`。

```python
class SpectralConv2d(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        self.weight = nn.Parameter(                       # (C, C, m1, m2) 复数
            scale * torch.rand(width, width, modes1, modes2, dtype=torch.cfloat))
        # scale = 1 / width²
```

前向：

```python
x_ft  = rfft2(x.float(), norm="ortho")                  # (B,C,H,W//2+1)
out_ft = zeros(B, C, H, W//2+1, cfloat)
m1, m2 = min(modes1,H), min(modes2,W//2+1)              # 防止 modes > 分辨率
out_ft[:,:,:m1,:m2] = einsum("bixy,ioxy->boxy",
                             x_ft[:,:,:m1,:m2], weight[:,:,:m1,:m2])
out = irfft2(out_ft, s=(H,W), norm="ortho").to(orig_dtype)
```

### AMP 安全性（关键实现细节）

`_no_autocast(x)` 返回 `torch.amp.autocast("cuda", enabled=False)`（CPU 时为空上下文）。
原因：**`rfft2`/`irfft2` 不支持 bfloat16**，在 `amp_dtype=bf16` 下必须把 FFT 路径
强制退回 fp32，算完再转回原 dtype。所有谱卷积与门控计算都包在这个上下文里。

### 复数参数计数

`count_parameters` 直接 `sum(p.numel())`，**复数张量每个元素计 1**（不是 2）。
`run_ablation.VARIANTS` 里 `fno_capmatch` / `single_high` 的 width/modes 就是按这个口径
调到与全模型 ~74.8M 对齐的——若改用实部虚部分计的统计，容量匹配会失准。

## 4.2 多尺度谱卷积 `MultiScaleSpectralConv2d`

[spectral.py#L59-L121](file:///d:/FNO_Airfoil/models/spectral.py#L59-L121)

```python
MultiScaleSpectralConv2d(width, modes_list, fusion_mode="feature")
```

内部持有 `K = len(modes_list)` 个独立 `SpectralConv2d`，默认
`modes_list = [[12,12],[24,24],[48,48]]`（低/中/高频截断）。

### 四种融合方式（`fusion_mode`）

| 模式 | 门控来源 | 可学习参数 | 空间自适应 | 消融变体 |
|---|---|---|---|---|
| `"feature"`（默认） | 拼接的 K 个分支输出 → `Conv2d(C·K, K, 1)` → softmax | 有 | 是 | `GeoMSFNO_full` |
| `"uniform"` | 固定 $1/K$ | **无** | 否 | `fusion_uniform` |
| `"global"` | 全局 per-branch logit `Parameter(K)` → softmax | 有（K 个标量） | 否 | `fusion_global` |
| `"coord"` | 仅坐标通道 `(2,)` → `Conv2d(2, K, 1)` → softmax | 有 | 是（仅依赖位置） | `fusion_coord` |

融合计算：

```python
fused = Σ_k  outs[k].float() * w[:, k:k+1]     # w: (B,K,H,W)，softmax 归一
```

门控在 fp32 下计算（`_no_autocast`），开销可忽略但避免 bf16 下的 softmax 精度损失。

设计意图（对应消融结论）：`fusion_uniform` / `fusion_global` / `fusion_coord` 三个对照
把「学到的空间自适应门控」拆解为三个维度——是否学习、是否空间自适应、是否依赖特征，
从而把「多尺度增益」归因到具体机制而非单纯容量。

## 4.3 基础组件

### `LocalBypass`

[msfno.py#L28-L41](file:///d:/FNO_Airfoil/models/msfno.py#L28-L41)

```python
Sequential(Conv2d(width, hidden, 3, padding=1), GELU(),
           Conv2d(hidden, width, 3, padding=1))
```

轻量残差 CNN，与谱分支并行。动机：边界层、激波是局部/高频/**非周期**特征，
全局谱方法天然不擅长。`hidden` 默认等于 `width`。

### `FiLM`

[msfno.py#L44-L56](file:///d:/FNO_Airfoil/models/msfno.py#L44-L56)

```python
class FiLM(nn.Module):
    def __init__(self, cond_dim, width):
        self.fc = nn.Linear(cond_dim, 2 * width)
    def forward(self, x, cond):
        s, b = self.fc(cond).chunk(2, dim=1)      # (B,C) each
        return x * (1.0 + s) + b                  # 残差式调制
```

用 `1+s` 而非 `s` 使初始状态接近恒等映射（`fc` 零初始化时 `x*1+0`），利于稳定训练。
`cond` 维度默认 3 = `(U_field, AoA_field, shear_field)`。

## 4.4 主块 `MSFNOBlock`

[msfno.py#L59-L86](file:///d:/FNO_Airfoil/models/msfno.py#L59-L86)

```python
class MSFNOBlock(nn.Module):
    def __init__(self, width, modes1, modes2, modes_list=None,
                 use_multiscale=True, use_local_bypass=True, use_film=True,
                 cond_dim=3, local_hidden=None, fusion_mode="feature"):
        self.use_multiscale = use_multiscale and modes_list and len(modes_list) > 1
        self.spectral = (MultiScaleSpectralConv2d(width, modes_list, fusion_mode)
                         if self.use_multiscale else SpectralConv2d(width, modes1, modes2))
        self.local = LocalBypass(width, local_hidden) if use_local_bypass else None
        self.w     = nn.Conv2d(width, width, kernel_size=1)   # 原文的 W 项
        self.film  = FiLM(cond_dim, width) if use_film else None
        self.act   = nn.GELU()
```

前向：

```python
out = spectral(x[, coords=coords]) + w(x)
if local: out = out + local(x)
if film and cond is not None: out = film(out, cond)
return act(out)
```

注意：`use_multiscale` 只有在 `modes_list` 长度 > 1 时才真正启用多分支，
传单个 modes 时会自动退化为 `SpectralConv2d`。

## 4.5 主模型 `MSFNO`

[msfno.py#L89-L152](file:///d:/FNO_Airfoil/models/msfno.py#L89-L152)

```python
class MSFNO(nn.Module):
    def __init__(self, in_channels=7, out_channels=3, width=64,
                 modes1=32, modes2=32,
                 modes_list=((12,12),(24,24),(48,48)),
                 n_layers=4, cond_dim=3, proj_hidden=128,
                 use_multiscale=True, use_local_bypass=True, use_film=True,
                 use_sdf=True, use_coord=True, fusion_mode="feature"):
        self.cfg = dict(...)          # 自描述配置，便于 checkpoint 溯源
        self.use_coord  = use_coord
        self.coord_start = 1 + (1 if use_sdf else 0) + 3
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList([MSFNOBlock(...) for _ in range(n_layers)])
        self.proj = nn.Sequential(Conv2d(width, proj_hidden, 1), GELU(),
                                  Conv2d(proj_hidden, out_channels, 1))
```

前向：

```python
coords = x[:, coord_start:coord_start+2] if use_coord else None
x = lift(x)
for blk in blocks: x = blk(x, cond, coords=coords)
return proj(x)
```

**坐标通道从输入张量中直接切片复用**，而不是重新生成网格——这样训练/推理/跨分辨率
（`grid=64`）都能自动一致。

## 4.6 构造入口 `build_model`

两层分发：

```python
# models/__init__.py
def build_model(cfg):
    arch = cfg.get("model", {}).get("arch", "msfno")
    if arch == "msfno": return _build_msfno(cfg)      # models.msfno.build_model
    return build_baseline(arch, cfg)                  # unet / mlp
```

```python
# models/msfno.py::build_model
use_sdf, use_coord = m.get("use_sdf", True), m.get("use_coord", True)
in_channels = 1 + (1 if use_sdf else 0) + 3 + (2 if use_coord else 0)   # 自动推算
```

⚠️ 因此 YAML 中的 `model.in_channels` 是**装饰性**的，真实值由开关推算。
`baselines.build_baseline` 使用同一套推算，保证三者输入维度一致。

## 4.7 基线模型

[baselines.py](file:///d:/FNO_Airfoil/models/baselines.py)，接口与 MSFNO 一致：`forward(x, cond)`。

| 类 | 结构 | 说明 |
|---|---|---|
| `UNet` | 3 次下采样 + 3 次转置卷积上采样，`ConvBlock` = 两层 3×3 Conv+GELU | `base=64` 与主模型 width 对齐，参数量同量级 |
| `PointwiseMLP` | 若干 1×1 卷积（`hidden=256`, 4 层） | **无空间上下文**的下界基线 |

条件注入方式（基线通用）：`_cond_cat` 把 `cond (B,Cc)` 展成常数通道拼到 `x` 上
（而主模型用 FiLM）。这个差异本身是消融的一部分——见 [09 实验脚本](09-experiments.md) 的
`pure_FNO` / `UNet` / `MLP` 变体。

## 4.8 超参数与参数量

`cloud_full` / `cloud_p1medium` / `cloud_ablation` 共用同一架构：

| 参数 | 值 | 说明 |
|---|---|---|
| `width` | 64 | 谱层通道宽 |
| `n_layers` | 6 | 谱块数 |
| `modes1, modes2` | 32, 32 | 单尺度谱卷积截断（`use_multiscale=False` 时生效） |
| `modes_list` | `[[12,12],[24,24],[48,48]]` | 多尺度三分支 |
| `proj_hidden` | 128 | 投影头隐层 |
| `cond_dim` | 3 | FiLM 条件维度 |
| **参数量** | **74.80 M** | 复数按 1 计 |

参数量对照（[variant_summary.csv](file:///d:/FNO_Airfoil/results/variant/variant_summary.csv)）：

| 变体 | 参数量 | 说明 |
|---|---|---|
| `GeoMSFNO_full` | 74.80 M | 三分支 + 旁路 + FiLM |
| `fno_capmatch` | 73.71 M | 单尺度 width=73 modes=48，**容量对齐**的纯 FNO |
| `single_high` | 73.71 M | 单高截断但保留旁路/FiLM/SDF |
| `branch_no12` | 71.26 M | 去掉低频支 |
| `branch_no24` | 60.64 M | 去掉中频支 |
| `branch_no48` | 18.18 M | 去掉高频支（参数量骤降） |
| `pure_FNO` | 25.20 M | 所有机制关闭 |

> 注意 `branch_no48` 只有 18 M：高频支（48×48 复数核）占了全模型一半以上参数。
> 因此「去掉高频支更差」这个结论**混杂了容量效应**，而 `single_high`/`fno_capmatch`
> 正是为剥离容量而设计的对照。

## 4.9 显存与速度调优

| 手段 | 配置 | 说明 |
|---|---|---|
| bf16 AMP | `train.amp_dtype: bf16` | FFT 内部强制 fp32，数值稳定 |
| TF32 | 代码内固定开启 | `allow_tf32=True` + `cudnn.benchmark` |
| batch | `train.batch_size` | 64 @32G / 32 @40G 共享卡 |
| `torch.compile` | `train.compile: true` | 首次编译慢，实验性 |
| 数据缓存 | `data.cache_dir` + `cache_mode` | 消除 GPU 空等 |

单卡实测口径：300 s/epoch → 约 1/3~1/5（开启 `cache_mode=sdf` 后）。
