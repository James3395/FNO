"""损失函数包。"""
from .losses import CompositeLoss, masked_rel_l2, rel_l2

__all__ = ["CompositeLoss", "masked_rel_l2", "rel_l2"]
