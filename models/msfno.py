"""MSFNO：几何条件多尺度傅里叶神经算子（Geometry-conditioned Multi-Scale FNO）。

在原始 FNO (Li et al., ICLR 2021) 基础上的改进点（均可在配置中开关，用于消融）：
  1. 多尺度谱分支 (use_multiscale)：多个不同模态截断的谱卷积并行 + 门控融合，
     兼顾远场光滑结构与激波/剪切层等中高频结构，缓解单一截断丢失高频的问题。
  2. 局部细节旁路 (use_local_bypass)：与谱分支并行的轻量残差 CNN，捕捉边界层、
     激波等局部/高频/非周期特征——这正是全局谱方法的短板。
  3. FiLM 工况注入 (use_film)：把 (U∞, AoA, 剪切率) 标量经 FiLM 逐块调制特征，
     而非仅拼接常数场，增强对不同工况的调制能力。
  4. 几何编码 (use_sdf / use_coord)：mask + 有符号距离场(SDF) + 坐标网格，
     提供显式的几何与位置先验。
  5. 非线性采用 GELU（原文为 ReLU），更平滑、利于谱域训练。

每层结构：x <- GELU( FiLM( Spectral(x) + Local(x) + W(x) ) )，其中 W 为 1x1 卷积
（即原文的局部线性项，负责处理非周期边界的低频偏移）。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spectral import SpectralConv2d, MultiScaleSpectralConv2d


class LocalBypass(nn.Module):
    """局部细节旁路：轻量残差 CNN，捕捉高频局部特征。"""

    def __init__(self, width: int, hidden: int = None):
        super().__init__()
        hidden = hidden or width
        self.net = nn.Sequential(
            nn.Conv2d(width, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, width, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class FiLM(nn.Module):
    """特征级线性调制：cond -> (scale, shift)，x <- x*(1+scale)+shift。"""

    def __init__(self, cond_dim: int, width: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, 2 * width)

    def forward(self, x, cond):
        B, C, H, W = x.shape
        s, b = self.fc(cond).chunk(2, dim=1)             # (B,C) each
        s = s.view(B, C, 1, 1)
        b = b.view(B, C, 1, 1)
        return x * (1.0 + s) + b


class MSFNOBlock(nn.Module):
    def __init__(self, width, modes1, modes2, modes_list=None,
                 use_multiscale=True, use_local_bypass=True,
                 use_film=True, cond_dim=3, local_hidden=None,
                 fusion_mode="feature"):
        super().__init__()
        self.use_local_bypass = use_local_bypass
        self.use_film = use_film
        self.use_multiscale = use_multiscale and modes_list and len(modes_list) > 1
        if self.use_multiscale:
            self.spectral = MultiScaleSpectralConv2d(width, modes_list, fusion_mode=fusion_mode)
        else:
            self.spectral = SpectralConv2d(width, modes1, modes2)
        self.local = LocalBypass(width, local_hidden) if use_local_bypass else None
        self.w = nn.Conv2d(width, width, kernel_size=1)
        self.film = FiLM(cond_dim, width) if use_film else None
        self.act = nn.GELU()

    def forward(self, x, cond=None, coords=None):
        if self.use_multiscale:
            out = self.spectral(x, coords=coords) + self.w(x)
        else:
            out = self.spectral(x) + self.w(x)
        if self.local is not None:
            out = out + self.local(x)
        if self.film is not None and cond is not None:
            out = self.film(out, cond)
        return self.act(out)


class MSFNO(nn.Module):
    """主模型。

    参数
    ----
    in_channels : 输入通道数（由数据构造决定，含 mask/sdf/U/AoA/shear/coord）
    out_channels: 输出通道数（默认 3 = p,u,v）
    width       : 谱层宽度
    modes1,modes2: 单尺度谱卷积截断模态
    modes_list  : 多尺度分支的模态列表，如 [[12,12],[24,24],[48,48]]
    n_layers    : 谱块数量
    cond_dim    : FiLM 条件向量维度（U,AoA,shear = 3）
    """

    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 3,
        width: int = 64,
        modes1: int = 32,
        modes2: int = 32,
        modes_list: Sequence[Sequence[int]] = ((12, 12), (24, 24), (48, 48)),
        n_layers: int = 4,
        cond_dim: int = 3,
        proj_hidden: int = 128,
        use_multiscale: bool = True,
        use_local_bypass: bool = True,
        use_film: bool = True,
        use_sdf: bool = True,
        use_coord: bool = True,
        fusion_mode: str = "feature",
    ):
        super().__init__()
        self.cfg = dict(
            in_channels=in_channels, out_channels=out_channels, width=width,
            modes1=modes1, modes2=modes2, modes_list=list(map(list, modes_list)),
            n_layers=n_layers, cond_dim=cond_dim, proj_hidden=proj_hidden,
            use_multiscale=use_multiscale, use_local_bypass=use_local_bypass,
            use_film=use_film, use_sdf=use_sdf, use_coord=use_coord,
            fusion_mode=fusion_mode,
        )
        self.use_coord = use_coord
        # 坐标通道在输入中的起始索引：mask(1) + sdf(0/1) + 工况(3)
        self.coord_start = 1 + (1 if use_sdf else 0) + 3
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([
            MSFNOBlock(width, modes1, modes2, modes_list,
                       use_multiscale, use_local_bypass, use_film,
                       cond_dim=cond_dim, local_hidden=width,
                       fusion_mode=fusion_mode)
            for _ in range(n_layers)
        ])
        self.proj = nn.Sequential(
            nn.Conv2d(width, proj_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(proj_hidden, out_channels, kernel_size=1),
        )

    def forward(self, x, cond=None):
        coords = x[:, self.coord_start:self.coord_start + 2] if self.use_coord else None
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x, cond, coords=coords)
        return self.proj(x)


def build_model(cfg: Dict) -> MSFNO:
    """按配置实例化模型。配置 model 段见 configs/*.yaml。

    in_channels 由 use_sdf/use_coord 自动推算，保证与数据构造一致：
        1(mask) + use_sdf(1) + 3(U/AoA/shear) + 2*use_coord
    """
    m = cfg["model"]
    use_sdf = m.get("use_sdf", True)
    use_coord = m.get("use_coord", True)
    in_channels = 1 + (1 if use_sdf else 0) + 3 + (2 if use_coord else 0)
    model = MSFNO(
        in_channels=in_channels,
        out_channels=m.get("out_channels", 3),
        width=m.get("width", 64),
        modes1=m.get("modes1", 32),
        modes2=m.get("modes2", 32),
        modes_list=m.get("modes_list", [[12, 12], [24, 24], [48, 48]]),
        n_layers=m.get("n_layers", 4),
        cond_dim=m.get("cond_dim", 3),
        proj_hidden=m.get("proj_hidden", 128),
        use_multiscale=m.get("use_multiscale", True),
        use_local_bypass=m.get("use_local_bypass", True),
        use_film=m.get("use_film", True),
        use_sdf=use_sdf,
        use_coord=use_coord,
        fusion_mode=m.get("fusion_mode", "feature"),
    )
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
