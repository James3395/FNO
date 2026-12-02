"""损失函数：掩码感知相对 L2 + 近壁加权 + 物理残差 + 梯度(Sobolev)项。

设计动机（区别于原文仅相对 L2）：
  * 翼型固体域(mask=1)无流动，损失应只在流体域计算，避免被无效区域稀释；
  * 边界层/近壁区是气动精度关键，用随 SDF 衰减的权重提高该区域权重；
  * 连续性残差（速度散度≈0）作为软物理约束，提升物理一致性；
  * 梯度项（预测场与真实场梯度之差）促使激波/剪切层等梯度结构更锐利。
所有项均可通过配置开关/权重设为 0 关闭（用于消融）。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """整体相对 L2：||pred-target||_2 / ||target||_2（对 batch 与空间求和）。"""
    num = torch.norm(pred.reshape(pred.shape[0], -1) - target.reshape(target.shape[0], -1), dim=1)
    den = torch.norm(target.reshape(target.shape[0], -1), dim=1) + eps
    return (num / den).mean()


def masked_rel_l2(pred, target, mask, weight: Optional[torch.Tensor] = None, eps=1e-8):
    """仅在流体域(mask=0)计算相对 L2；可选逐像素权重 weight（如近壁加权）。

    pred,target: (B,C,H,W); mask: (B,H,W) 1=固体,0=流体; weight: (B,1,H,W) 或 None
    """
    fluid = (mask < 0.5).float().unsqueeze(1)            # (B,1,H,W)
    w = fluid if weight is None else fluid * weight
    diff2 = ((pred - target) ** 2) * w
    tgt2 = (target ** 2) * w
    # 逐通道相对误差再平均
    num = diff2.sum(dim=(2, 3)).sqrt()                   # (B,C)
    den = tgt2.sum(dim=(2, 3)).sqrt() + eps
    return (num / den).mean()


def gradient_loss(pred, target, weight=None):
    """Sobolev(H1) 梯度项：x/y 方向差分误差，强调梯度结构（激波/剪切层）。"""
    def grad(f):
        gx = f[..., :, 1:] - f[..., :, :-1]
        gy = f[..., 1:, :] - f[..., :-1, :]
        return gx, gy
    pgx, pgy = grad(pred)
    tgx, tgy = grad(target)
    if weight is not None:
        wx = weight[..., :, 1:]
        wy = weight[..., 1:, :]
        lx = (((pgx - tgx) ** 2) * wx).mean()
        ly = (((pgy - tgy) ** 2) * wy).mean()
    else:
        lx = F.mse_loss(pgx, tgx)
        ly = F.mse_loss(pgy, tgy)
    return lx + ly


def continuity_loss(u, v, weight=None, su=1.0, sv=1.0, dx=1.0, dy=1.0):
    """连续性残差：du/dx + dv/dy ≈ 0（不可压 RANS 的软约束）。

    u,v: (B,1,H,W) 或 (B,H,W)，可为标准化量。weight: 逐像素权重（流体域）。

    物理尺度恢复（响应审稿 R2-7 / R6-Q1）：u、v 通道在数据预处理中被独立
    标准化，直接对标准化量求散度并不等于物理速度场的散度。传入各自的标准化
    标准差 su、sv 与网格间距 dx、dy 后，本函数按
        div = su/dx * du_std/dx_idx + sv/dy * dv_std/dy_idx
    恢复物理散度（常数均值在差分中消去）。su=sv=dx=dy=1 时退化为旧行为。
    """
    if u.dim() == 4:
        u = u[:, 0]
        v = v[:, 0]
    dudx = (u[..., :, 1:] - u[..., :, :-1]) * (su / dx)
    dvdy = (v[..., 1:, :] - v[..., :-1, :]) * (sv / dy)
    # 对齐到公共尺寸
    dudx = dudx[..., :-1, :]
    dvdy = dvdy[..., :, :-1]
    div = dudx + dvdy                                    # (B,H-1,W-1)
    if weight is not None:
        w = weight[:, 0, :-1, :-1] if weight.dim() == 4 else weight[..., :-1, :-1]
        return ((div ** 2) * w).sum() / (w.sum() + 1e-8)
    return (div ** 2).mean()


class CompositeLoss(nn.Module):
    """组合损失。

    配置（loss 段）：
      use_mask          : 是否只在流体域计损（默认 True）
      near_wall_weight  : 近壁加权强度，0 关闭；权重 = 1 + w*exp(-sdf/delta)
      near_wall_delta   : 近壁衰减速率（归一化 SDF 单位）
      lambda_gradient   : 梯度项权重，0 关闭
      lambda_continuity : 连续性项权重，0 关闭
    """

    def __init__(self, cfg: Dict, norm_stats: Optional[Dict] = None):
        super().__init__()
        lc = cfg["loss"]
        self.use_mask = lc.get("use_mask", True)
        self.near_wall_weight = lc.get("near_wall_weight", 0.0)
        self.near_wall_delta = lc.get("near_wall_delta", 0.5)
        self.lambda_gradient = lc.get("lambda_gradient", 0.0)
        self.lambda_continuity = lc.get("lambda_continuity", 0.0)
        # 连续性项是否恢复物理尺度。默认 False = 论文已报告跑（legacy）的口径：
        # 在标准化空间、单位网格间距上求散度，论文全部 headline 数字由此产生。
        # 设 True = 审稿修正版（R2-7/R6-Q1）：恢复 u/v 标准差与网格间距并无量纲化，
        # 散度显著下降但精度有代价，作为消融变体 full_physcont 报告。
        self.continuity_physical = lc.get("continuity_physical", False)
        self.norm_stats = norm_stats
        # 仅当输入确实包含 SDF 通道（mask 之后第 1 个通道）时才启用近壁加权
        self._has_sdf = cfg.get("model", {}).get("use_sdf", True)

    def _near_wall(self, x: torch.Tensor, mask: torch.Tensor) -> Optional[torch.Tensor]:
        """由输入张量 x 中的 sdf 通道构造近壁权重。sdf 已标准化，近壁处 |sdf| 小。"""
        if self.near_wall_weight <= 0 or not self._has_sdf:
            return None
        # x: (B,C,H,W)，约定 sdf 在第 1 个通道（mask 之后），见 data/dataset.py 的 INPUT_FIELDS
        sdf = x[:, 1:2]                                  # 标准化 SDF，近壁处 |sdf| 小
        w = 1.0 + self.near_wall_weight * torch.exp(-torch.abs(sdf) / (self.near_wall_delta + 1e-8))
        return w

    def forward(self, pred, target, x=None, mask=None) -> Dict[str, torch.Tensor]:
        weight = None
        if x is not None and mask is not None:
            weight = self._near_wall(x, mask)
        if self.use_mask and mask is not None:
            data = masked_rel_l2(pred, target, mask, weight=None)  # 主数据项不加权，保持尺度
        else:
            data = rel_l2(pred, target)
        total = data
        out = {"data": data.detach()}

        if self.lambda_gradient > 0:
            g = gradient_loss(pred, target, weight=weight)
            total = total + self.lambda_gradient * g
            out["gradient"] = g.detach()
        if self.lambda_continuity > 0 and pred.shape[1] >= 3:
            u = pred[:, 1:2]
            v = pred[:, 2:3]
            fluid_w = ((mask < 0.5).float().unsqueeze(1)) if (self.use_mask and mask is not None) else None
            su = sv = dx = dy = 1.0
            if self.continuity_physical and self.norm_stats is not None:
                # 恢复物理尺度：u/v 各自标准差 + 归一化坐标网格间距（坐标域 [-1,1]）
                su = float(self.norm_stats["u"]["std"]) + 1e-8
                sv = float(self.norm_stats["v"]["std"]) + 1e-8
                H, W = pred.shape[-2:]
                dx = 2.0 / max(W - 1, 1)
                dy = 2.0 / max(H - 1, 1)
                # 无量纲归一化：物理散度除以特征速度尺度 U_char，使惩罚与
                # 分辨率/速度量级无关（否则物理散度量级达 ~1e2，会压制数据拟合项）。
                u_char = (su * su + sv * sv) ** 0.5
                su = su / u_char
                sv = sv / u_char
            c = continuity_loss(u, v, weight=fluid_w, su=su, sv=sv, dx=dx, dy=dy)
            total = total + self.lambda_continuity * c
            out["continuity"] = c.detach()
        out["total"] = total
        return out
