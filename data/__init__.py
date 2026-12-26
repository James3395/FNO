"""数据包：NPZ 数据集读取、归一化、划分、SDF 计算。"""
from .dataset import (
    AirfoilDataset,
    build_dataloaders,
    compute_or_load_norm_stats,
    CHANNEL_NAMES,
    INPUT_FIELDS,
    OUTPUT_FIELDS,
)

__all__ = [
    "AirfoilDataset",
    "build_dataloaders",
    "compute_or_load_norm_stats",
    "CHANNEL_NAMES",
    "INPUT_FIELDS",
    "OUTPUT_FIELDS",
]
