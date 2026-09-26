import math
from typing import List

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class WarmupCosineLR(LRScheduler):
    """
    Linearly warm up learning rates, then decay them with a bounded cosine.

    Parameters
    ----------
    optimizer : Optimizer
        Optimizer whose parameter-group LR ratios remain fixed.
    total_steps : int
        Planned successful optimizer updates, including warmup.
    warmup_steps : int
        Updates from the initial factor to the configured base learning rate.
    warmup_start_factor : float
        Initial multiplier of each group's base learning rate.
    min_lr_ratio : float
        Final multiplier relative to each group's base learning rate.
    last_epoch : int
        Scheduler counter; normally restored through its state dictionary.

    Notes
    -----
    Construction sets the LR for the first update. Call `step()` after each
    successful optimizer update, never after an AMP-skipped update. The LR
    reaches its floor after `total_steps` updates and does not rebound.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        warmup_steps: int = 500,
        warmup_start_factor: float = 1 / 3,
        min_lr_ratio: float = 1e-3,
        last_epoch: int = -1
    ) -> None:
        if type(total_steps) is not int or total_steps < 1:
            raise ValueError("`total_steps` must be a positive integer.")
        if type(warmup_steps) is not int or not 0 <= warmup_steps < total_steps:
            raise ValueError("`warmup_steps` must be nonnegative and less than `total_steps`.")
        if not math.isfinite(warmup_start_factor) or not 0 < warmup_start_factor <= 1:
            raise ValueError("`warmup_start_factor` must be in `(0, 1]`.")
        if not math.isfinite(min_lr_ratio) or not 0 <= min_lr_ratio <= 1:
            raise ValueError("`min_lr_ratio` must be in `[0, 1]`.")

        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.warmup_start_factor = warmup_start_factor
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        step = max(self.last_epoch, 0)
        if step < self.warmup_steps:
            factor = self.warmup_start_factor + (1 - self.warmup_start_factor) * step / self.warmup_steps
        else:
            progress = min((step - self.warmup_steps) / (self.total_steps - self.warmup_steps), 1.)
            factor = self.min_lr_ratio + (1 - self.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

        return [lr * factor for lr in self.base_lrs]
