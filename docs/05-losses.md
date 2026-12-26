# 05 损失函数

模块：`losses/`（[losses.py](file:///d:/FNO_Airfoil/losses/losses.py)），
导出 `CompositeLoss`、`masked_rel_l2`、`rel_l2`。

## 5.1 总览

$$
\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_g \mathcal{L}_{\text{grad}} + \lambda_c \mathcal{L}_{\text{cont}}
$$

| 项 | 函数 | 权重配置 | 默认值 | 是否参与主损失 |
|---|---|---|---|---|
| 数据项 | `masked_rel_l2` | `loss.use_mask` | `true` | 恒参与（基准项） |
| 梯度项 | `gradient_loss` | `loss.lambda_gradient` | 0.1 | `>0` 时参与 |
| 连续性项 | `continuity_loss` | `loss.lambda_continuity` | 0.01 | `>0` 时参与 |
| 近壁加权 | `_near_wall` | `loss.near_wall_weight` | 1.0 | **只作用于梯度项** |

> ⚠️ **重要实现细节**：`CompositeLoss.forward` 中数据项调用
> `masked_rel_l2(pred, target, mask, weight=None)`——注释明确写「主数据项不加权，保持尺度」。
> 近壁权重 `weight` 只被传入 `gradient_loss`。
> 因此 `wo_nearwall` 消融（`near_wall_weight=0`）实际关闭的是**梯度项里的近壁加权**，
> 而非数据项的近壁加权。阅读 README 中「近壁加权」的描述时需注意这一点。

## 5.2 基础度量

### `rel_l2`（全局相对 L2）

```python
def rel_l2(pred, target, eps=1e-8):
    num = norm((pred-target).reshape(B,-1), dim=1)
    den = norm(target.reshape(B,-1), dim=1) + eps
    return (num/den).mean()
```

### `masked_rel_l2`（掩码相对 L2）

[losses.py#L26-L38](file:///d:/FNO_Airfoil/losses/losses.py#L26-L38)

```python
def masked_rel_l2(pred, target, mask, weight=None, eps=1e-8):
    fluid = (mask < 0.5).float().unsqueeze(1)     # (B,1,H,W)
    w = fluid if weight is None else fluid * weight
    num = ((pred-target)**2 * w).sum(dim=(2,3)).sqrt()    # (B,C)
    den = (target**2 * w).sum(dim=(2,3)).sqrt() + eps
    return (num/den).mean()                        # 逐通道再平均
```

要点：
- **逐通道**算相对误差再取均值，避免 $p$（量级大）压过 $u,v$（量级小）。
- 分母只统计流体域目标能量，固体域被 `w=0` 完全排除。
- 这是训练损失与验证指标（`Trainer.validate` 里的 `val_rel_l2`）共用的同一实现。

## 5.3 梯度项（Sobolev H1）

[losses.py#L41-L57](file:///d:/FNO_Airfoil/losses/losses.py#L41-L57)

```python
def gradient_loss(pred, target, weight=None):
    gx = f[..., :, 1:] - f[..., :, :-1]     # x 方向前向差分
    gy = f[..., 1:, :] - f[..., :-1, :]     # y 方向前向差分
    lx = mse(pgx, tgx)  # 或加权 mean(((pgx-tgx)**2)*wx)
    ly = mse(pgy, tgy)
    return lx + ly
```

动机：促使激波、剪切层等**梯度结构**更锐利。加权版本对每个差分边使用对应位置的权重。

## 5.4 连续性项

[losses.py#L60-L83](file:///d:/FNO_Airfoil/losses/losses.py#L60-L83)

```python
def continuity_loss(u, v, weight=None, su=1.0, sv=1.0, dx=1.0, dy=1.0):
    dudx = (u[..., :, 1:] - u[..., :, :-1]) * (su/dx)
    dvdy = (v[..., 1:, :] - v[..., :-1, :]) * (sv/dy)
    div  = dudx[..., :-1, :] + dvdy[..., :, :-1]     # 对齐到 (H-1,W-1)
    return ((div**2)*w).sum() / (w.sum()+1e-8)  # 加权时
```

不可压约束 $\partial u/\partial x + \partial v/\partial y \approx 0$ 的软惩罚。

### 两套口径：`continuity_physical`

| 值 | 含义 | 数字来源 |
|---|---|---|
| `false`（默认，论文 legacy 口径） | 在**标准化空间、单位网格间距**上求散度，`su=sv=dx=dy=1` | 论文全部 headline 数字 |
| `true`（物理尺度修正版） | 恢复物理尺度：$s_u=\sigma_u$、$s_v=\sigma_v$、$d_x=2/(W-1)$、$d_y=2/(H-1)$，并按 $U_\text{char}=\sqrt{\sigma_u^2+\sigma_v^2}$ 无量纲化 | 消融变体 `full_physcont` |

物理尺度修正版实现（[losses.py#L143-L154](file:///d:/FNO_Airfoil/losses/losses.py#L143-L154)）：

```python
su = norm_stats["u"]["std"]; sv = norm_stats["v"]["std"]
dx = 2.0/max(W-1,1); dy = 2.0/max(H-1,1)      # 坐标域 [-1,1]
u_char = sqrt(su**2 + sv**2)
su, sv = su/u_char, sv/u_char                  # 无量纲化
```

不加无量纲化时，物理散度量级可达 ~1e2，会压制数据拟合项——这是这条分支的必要性所在。

> 该口径切换是**评估口径的关键点**（标准化空间散度不等于物理散度）。
> 两种口径都保留，`full_physcont` 变体用于展示「修正后散度显著下降但精度有代价」。

## 5.5 `CompositeLoss`

[losses.py#L86-L159](file:///d:/FNO_Airfoil/losses/losses.py#L86-L159)

```python
class CompositeLoss(nn.Module):
    def __init__(self, cfg, norm_stats=None):
        lc = cfg["loss"]
        self.use_mask           = lc.get("use_mask", True)
        self.near_wall_weight   = lc.get("near_wall_weight", 0.0)
        self.near_wall_delta    = lc.get("near_wall_delta", 0.5)
        self.lambda_gradient    = lc.get("lambda_gradient", 0.0)
        self.lambda_continuity  = lc.get("lambda_continuity", 0.0)
        self.continuity_physical= lc.get("continuity_physical", False)
        self._has_sdf           = cfg.get("model", {}).get("use_sdf", True)
```

### 近壁权重

```python
def _near_wall(self, x, mask):
    if self.near_wall_weight <= 0 or not self._has_sdf: return None
    sdf = x[:, 1:2]                                   # 标准化 SDF（硬编码通道位置）
    return 1.0 + w * exp(-|sdf| / (delta + 1e-8))     # 近壁 → 权重接近 1+w
```

- 输入是**标准化后**的 SDF，近壁处 $|sdf|$ 小 → 权重趋近 $1+w$（默认 2.0）。
- `_has_sdf` 为 `false` 时自动禁用（避免 `x[:,1:2]` 取到错误通道）。
- 硬编码 `x[:,1:2]` 依赖 `assemble_sample` 的通道顺序（mask 后紧接 sdf）。

### 前向返回值

```python
{"data": ..., "gradient": ..., "continuity": ..., "total": ...}
```

前三个是 `.detach()` 后的标量（用于日志/监控），`total` 是带梯度的总损失。
`gradient` / `continuity` 键仅在对应 λ>0 时出现。

## 5.6 消融对应表

| 变体 | 配置覆盖 | 关掉的项 |
|---|---|---|
| `wo_grad_loss` | `loss.lambda_gradient: 0.0` | 梯度项 |
| `wo_cont_loss` | `loss.lambda_continuity: 0.0` | 连续性项 |
| `wo_nearwall` | `loss.near_wall_weight: 0.0` | 梯度项内的近壁加权 |
| `full_physcont` | `loss.continuity_physical: true` | 切换为物理尺度连续性（非关闭） |

`cloud_ablation.yaml` 中 `continuity_physical: false` 与主实验同口径，
`full_physcont` 是唯一 `true` 的变体。

## 5.7 已知注意点

1. **主数据项不受近壁加权影响**（见 §5.1 警告）。
2. **`continuity` 需要 `pred.shape[1] >= 3`**，否则静默跳过（`if ... and pred.shape[1] >= 3`）。
3. **连续性项假设输出通道顺序为 `[p, u, v]`**（`pred[:,1:2]=u`、`pred[:,2:3]=v`），
   改 `OUTPUT_FIELDS` 必须同步改这里。
4. **`_near_wall` 的 SDF 通道位置硬编码**，改输入布局必须同步。
