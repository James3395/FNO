"""谱卷积层。

SpectralConv2d          : 标准 FNO 的 2D 谱卷积（Li et al., 2021）。
MultiScaleSpectralConv2d: 本文改进——多分支并行谱卷积 + 可学习门控融合。
                          不同分支保留不同截断模态数，低频分支捕获远场光滑结构，
                          高频分支捕获激波/剪切层等中高频结构，门控按通道自适应加权。
"""
from __future__ import annotations

import contextlib
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _no_autocast(x: torch.Tensor):
    """返回一个禁用 cuda autocast 的上下文（CPU 时为空上下文）。
    FNO 的 rfft2/irfft2 不支持 bfloat16，混合精度下必须强制在 fp32 计算。"""
    if x.is_cuda:
        return torch.amp.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


def compl_mul2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """复数乘法: (B, Cin, m1, m2) * (Cin, Cout, m1, m2) -> (B, Cout, m1, m2)"""
    return torch.einsum("bixy,ioxy->boxy", x, w)


class SpectralConv2d(nn.Module):
    """单尺度 2D 谱卷积：rFFT -> 保留 modes1 x modes2 低频 -> 复乘 -> irFFT。

    FFT 路径强制 float32（AMP 安全）：rfft2/irfft2 不接受 bfloat16，
    故在混合精度下显式关闭 autocast 并把输入转 fp32，输出再转回原 dtype。
    """

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (width * width)
        self.weight = nn.Parameter(
            scale * torch.rand(width, width, modes1, modes2, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        orig_dtype = x.dtype
        with _no_autocast(x):
            x_ft = torch.fft.rfft2(x.float(), norm="ortho")        # (B,C,H,W//2+1)
            out_ft = torch.zeros(B, C, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            m1 = min(self.modes1, H)
            m2 = min(self.modes2, W // 2 + 1)
            out_ft[:, :, :m1, :m2] = compl_mul2d(x_ft[:, :, :m1, :m2], self.weight[:, :, :m1, :m2])
            out = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")
        return out.to(orig_dtype)


class MultiScaleSpectralConv2d(nn.Module):
    """多尺度谱卷积：K 个不同模态截断的谱分支并行 + 门控融合。

    参数
    ----
    width : 通道宽
    modes_list : 每个分支的 (modes1, modes2)，按频率从低到高
    fusion_mode : 分支融合方式（响应审稿 R6-Q4 / R2-6 的融合机制对照）
        "feature" : 默认。由拼接的分支输出经 1x1 卷积 + softmax 得到
                    逐位置、逐分支的门控（特征条件 + 空间自适应）。
        "uniform" : 固定均匀权重 1/K，无可学习参数（固定融合对照）。
        "global"  : 可学习的全局逐分支权重（softmax），空间上恒定，
                    不依赖输入特征（仅学习全局融合，无空间自适应）。
        "coord"   : 门控仅由坐标通道 (coord_x, coord_y) 经 1x1 卷积 + softmax
                    得到，依赖位置但不依赖特征（坐标条件门控对照）。
    """

    def __init__(self, width: int, modes_list: Sequence[Sequence[int]],
                 fusion_mode: str = "feature"):
        super().__init__()
        self.branches = nn.ModuleList(
            [SpectralConv2d(width, m1, m2) for m1, m2 in modes_list]
        )
        self.fusion_mode = fusion_mode
        K = len(modes_list)
        if fusion_mode == "feature":
            # 门控：对 K 个分支输出做逐通道 softmax 加权
            self.gate = nn.Conv2d(width * K, K, kernel_size=1)
        elif fusion_mode == "global":
            # 全局逐分支 logit（空间恒定），softmax 归一
            self.gate_logit = nn.Parameter(torch.zeros(K))
        elif fusion_mode == "coord":
            # 门控仅由 2 个坐标通道驱动
            self.gate = nn.Conv2d(2, K, kernel_size=1)
        elif fusion_mode == "uniform":
            pass  # 固定 1/K，无参数
        else:
            raise ValueError(f"未知 fusion_mode: {fusion_mode}")

    def forward(self, x: torch.Tensor, coords: torch.Tensor = None) -> torch.Tensor:
        orig_dtype = x.dtype
        outs = [b(x) for b in self.branches]              # K 个 (B,C,H,W)
        K = len(outs)
        # 门控在 fp32 计算（AMP 安全，开销可忽略）
        with _no_autocast(x):
            if self.fusion_mode == "uniform":
                w = torch.full((x.shape[0], K, 1, 1), 1.0 / K,
                               dtype=torch.float32, device=x.device)
                w = w.expand(-1, -1, x.shape[2], x.shape[3])
            elif self.fusion_mode == "global":
                w = torch.softmax(self.gate_logit.float(), dim=0)   # (K,)
                w = w.view(1, K, 1, 1).expand(x.shape[0], -1, x.shape[2], x.shape[3])
            elif self.fusion_mode == "coord":
                if coords is None:
                    raise ValueError("fusion_mode='coord' 需要传入坐标通道 coords")
                w = torch.softmax(self.gate(coords.float()), dim=1)  # (B,K,H,W)
            else:  # feature
                cat = torch.cat(outs, dim=1)                      # (B,K*C,H,W)
                w = torch.softmax(self.gate(cat.float()), dim=1)  # (B,K,H,W)
            fused = outs[0].float() * w[:, 0:1]
            for i in range(1, K):
                fused = fused + outs[i].float() * w[:, i:i + 1]
        return fused.to(orig_dtype)
