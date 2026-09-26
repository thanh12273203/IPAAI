from torch.optim import lr_scheduler

from .schedulers import WarmupCosineLR


SCHEDULER_REGISTRY = {
    'warmup_cosine_lr': WarmupCosineLR,
    'cosine_annealing_lr': lr_scheduler.CosineAnnealingLR,
    'exponential_lr': lr_scheduler.ExponentialLR,
    'reduce_lr_on_plateau': lr_scheduler.ReduceLROnPlateau
    # Add more schedulers here as needed
}
