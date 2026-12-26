"""分布式训练工具（DDP / torchrun 启动）。单进程时所有函数退化为 no-op。"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def init_distributed(backend: str = "nccl") -> bool:
    """若由 torchrun 启动则初始化进程组，返回是否处于分布式模式。"""
    if not dist.is_available():
        return False
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True
    return False


def barrier():
    if is_distributed():
        dist.barrier()


def cleanup():
    if is_distributed():
        dist.barrier()
        dist.destroy_process_group()


def reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    if not is_distributed():
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    return rt


def broadcast_object(obj, src: int = 0):
    """把 Python 对象从 src rank 广播到所有 rank（用于同步输出目录名等）。

    非分布式时原样返回。注意调用前必须已 init_process_group，且所有 rank 都要调用。
    """
    if not is_distributed():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def all_gather_cat(tensor: torch.Tensor) -> torch.Tensor:
    """把各 rank 上的张量按第 0 维拼接返回（仅用于小张量，如指标）。"""
    if not is_distributed():
        return tensor
    world = get_world_size()
    if tensor.dim() == 0:
        tensor = tensor.view(1)
    out = [torch.zeros_like(tensor) for _ in range(world)]
    dist.all_gather(out, tensor)
    return torch.cat(out)
