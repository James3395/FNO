"""模型包：多尺度谱卷积块 + 主模型 MSFNO + 消融基线（U-Net / MLP）。"""
from .spectral import SpectralConv2d, MultiScaleSpectralConv2d
from .msfno import MSFNO, build_model as _build_msfno
from .baselines import UNet, PointwiseMLP, build_baseline


def build_model(cfg):
    """按配置构造模型。model.arch: "msfno"(默认) / "unet" / "mlp"。"""
    arch = cfg.get("model", {}).get("arch", "msfno")
    if arch == "msfno":
        return _build_msfno(cfg)
    return build_baseline(arch, cfg)


__all__ = ["SpectralConv2d", "MultiScaleSpectralConv2d", "MSFNO",
           "UNet", "PointwiseMLP", "build_model"]
