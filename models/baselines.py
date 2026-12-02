"""基线模型：U-Net 与点wise MLP（用于论文基线对比实验，响应审稿 M1）。

接口与 MSFNO 一致：forward(x, cond) -> (B, out_channels, H, W)。
cond (B, cond_dim) 以常数通道方式拼接到输入（基线通用的条件注入手法）。
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _cond_cat(x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """把条件向量 (B,Cc) 展成常数通道拼到 x (B,C,H,W) 上。"""
    B, _, H, W = x.shape
    c = cond.view(B, -1, 1, 1).expand(B, cond.shape[1], H, W)
    return torch.cat([x, c], dim=1)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """标准 2D U-Net（Ronneberger et al., 2015），3 次下采样。

    base : 首层宽度（默认 64，与主模型 width 对齐，参数量同量级）。
    """

    def __init__(self, in_channels: int = 7, out_channels: int = 3,
                 cond_dim: int = 3, base: int = 64):
        super().__init__()
        c = base
        self.enc1 = ConvBlock(in_channels + cond_dim, c)      # 128
        self.enc2 = ConvBlock(c, c * 2)                       # 64
        self.enc3 = ConvBlock(c * 2, c * 4)                   # 32
        self.bott = ConvBlock(c * 4, c * 8)                   # 16
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, 1)

    def forward(self, x, cond=None):
        if cond is not None:
            x = _cond_cat(x, cond)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bott(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class PointwiseMLP(nn.Module):
    """点wise 全连接下界基线：若干 1x1 卷积（无空间上下文）。"""

    def __init__(self, in_channels: int = 7, out_channels: int = 3,
                 cond_dim: int = 3, hidden: int = 256, n_layers: int = 4):
        super().__init__()
        layers = [nn.Conv2d(in_channels + cond_dim, hidden, 1), nn.GELU()]
        for _ in range(n_layers - 1):
            layers += [nn.Conv2d(hidden, hidden, 1), nn.GELU()]
        layers += [nn.Conv2d(hidden, out_channels, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, cond=None):
        if cond is not None:
            x = _cond_cat(x, cond)
        return self.net(x)


def build_baseline(arch: str, cfg: Dict) -> nn.Module:
    """按 arch 构造基线模型。arch ∈ {"unet", "mlp"}。"""
    m = cfg["model"]
    use_sdf = m.get("use_sdf", True)
    use_coord = m.get("use_coord", True)
    in_channels = 1 + (1 if use_sdf else 0) + 3 + (2 if use_coord else 0)
    kw = dict(in_channels=in_channels, out_channels=m.get("out_channels", 3),
              cond_dim=m.get("cond_dim", 3))
    if arch == "unet":
        return UNet(base=m.get("unet_base", 64), **kw)
    if arch == "mlp":
        return PointwiseMLP(**kw)
    raise ValueError(f"未知基线 arch: {arch}")
