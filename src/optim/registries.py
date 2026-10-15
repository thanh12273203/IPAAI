from torch import optim
from torch.optim import lr_scheduler

from .schedulers import WarmupCosineLR


OPTIM_REGISTRY = {
    'adam': optim.Adam,
    'adamw': optim.AdamW,
    'radam': optim.RAdam,
    'sgd': optim.SGD
    # Add more optimizers here as needed
}


SCHEDULER_REGISTRY = {
    'warmup_cosine_lr': WarmupCosineLR,
    'cosine_annealing_lr': lr_scheduler.CosineAnnealingLR,
    'exponential_lr': lr_scheduler.ExponentialLR,
    'reduce_lr_on_plateau': lr_scheduler.ReduceLROnPlateau
    # Add more schedulers here as needed
}
