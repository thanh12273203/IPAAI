import os
import random
from datetime import timedelta
from typing import Optional

import numpy as np

import torch
from torch.distributed import (
    is_initialized,
    init_process_group,
    destroy_process_group
)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Seed random generators and configure deterministic PyTorch operations.

    Parameters
    ----------
    seed : int
        Seed shared by Python, NumPy, and PyTorch generators.
    deterministic : bool
        Require deterministic algorithms when True (the compatible default).
        Use False for CUDA BEVFormer because `grid_sample` backward does not
        support strict determinism. Seeding alone does not promise bitwise CUDA
        reproducibility. Call before model construction and CUDA initialization.

    Notes
    -----
    Setting `PYTHONHASHSEED` here affects child processes, not the already-running
    interpreter's hash seed. Set it before launching Python when that is needed.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic)


def setup_ddp(
    rank: int,
    world_size: int,
    backend: str = 'nccl',
    init_method: Optional[str] = None,
    timeout: Optional[timedelta] = None
) -> None:
    """
    Initialize a process group when multiple workers are requested.

    Parameters
    ----------
    rank : int
        Global process rank; LOCAL_RANK selects the CUDA device when supplied.
    world_size : int
        Number of distributed workers.
    backend : str
        NCCL for CUDA training or Gloo for CPU training.
    init_method : str, optional
        Explicit rendezvous URI, such as env:// for torchrun or file:// for
        locally spawned workers. None retains the legacy localhost setup.
    timeout : timedelta, optional
        Collective timeout; None uses the PyTorch backend default.
    """
    if world_size <= 1:
        return

    if init_method is None:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
    if backend == 'nccl':
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', rank)))

    options = {'backend': backend, 'rank': rank, 'world_size': world_size}
    if init_method is not None:
        options['init_method'] = init_method
    if timeout is not None:
        options['timeout'] = timeout

    init_process_group(**options)


def cleanup_ddp() -> None:
    """
    Destroy the distributed process group if it is initialized.
    """
    if is_initialized():
        destroy_process_group()
