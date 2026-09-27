import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TrainConfig:
    """
    Store generic trainer defaults and configurable component specifications.

    Notes
    -----
    Optimizer, criterion, scheduler, and callback dictionaries name registry
    entries and provide constructor kwargs. These generic defaults are not
    the BEVFormer-specific training configuration.
    `scheduler_interval` defaults to `validation` for backward compatibility.
    New runs should explicitly select `optimizer_step` or `epoch` for ordinary
    schedulers; `ReduceLROnPlateau` requires `validation` and uses validation loss.
    """

    task_mode: str = 'symreg'
    batch_size: int = 800
    files_per_step: int = 0
    criterion: Dict = field(default_factory=lambda: {'name': 'cross_entropy_loss', 'kwargs': {}})
    optimizer: Dict = field(default_factory=lambda: {'name': 'adam', 'kwargs': {'lr': 1e-3, 'eps': 1e-4}})
    optimizer_wrapper: Dict = None
    scheduler: Dict = None
    scheduler_interval: str = 'validation'
    callbacks: List = None
    num_epochs: int = 50
    start_epoch: int = 0
    logging_dir: str = 'logs'
    logging_steps: int = 25
    eval_strategy: str = 'epoch'
    eval_steps: int = 0
    progress_bar: bool = True
    best_model_monitor: str = 'val_loss'
    best_model_mode: str = 'min'
    save_best: bool = True
    save_ckpt: bool = True
    save_fig: bool = False
    num_workers: int = 0
    pin_memory: bool = False

    @classmethod
    def from_dict(cls, d: Dict) -> 'TrainConfig':
        """
        Construct training configuration from keyword fields.

        Parameters
        ----------
        d : Dict
            Keyword fields accepted by TrainConfig.

        Returns
        -------
        'TrainConfig'
            Constructed object or collection described above.
        """
        return cls(**d)


@dataclass
class BEVFormerTrainConfig(TrainConfig):
    """
    Configure single-device or DDP temporal detection training and resumable updates.

    Parameters
    ----------
    precision : str
        `fp32`, CUDA `fp16`, or CUDA `bf16`. Default is laptop FP16 autocast.
    gradient_accumulation_steps : int
        Micro-batches per update. A final partial window is averaged over its
        actual micro-batch count instead of underweighting the last update.
    max_grad_norm : float
        Maximum gradient norm after AMP unscaling and window normalization.
    seed : int
        Reproducible epoch-specific loader permutations. The trainer does not
        reset global RNGs. Call `set_seed` before constructing the model.
    check_component_gradients : bool
        Require nonzero backbone, FPN, BEV encoder and head gradients at every
        finite update. Intended for supervised overfit diagnostics.
    shuffle_train : bool
        Shuffle each epoch when True. False cycles fixed sample order for overfit.
    validation_precision : str, optional
        None follows training precision; `fp32` gives deterministic-precision
        diagnostic evaluation while retaining mixed-precision training.
    validate_at_epoch_end : bool
        Validate at each epoch end. Disable for tiny datasets with explicit
        update-based evaluation; step-limit stops still run final validation.
    max_optimizer_steps : int, optional
        Stop after this many successful parameter updates, including resumed ones.
    checkpoint_steps : int
        Successful updates between latest-checkpoint saves; zero means only
        validation, epoch-end, and clean-stop checkpoints. Retains one latest
        resumable checkpoint and one best model per run.

    validation_mode : str
        `chronological` carries BEV through each scene in timestamp order.
        `window` rebuilds training-style history independently per target.

    Notes
    -----
    Inherits generic optimizer, scheduler, callback, logging, and validation
    options. `eval_steps` counts successful optimizer updates. Loader settings
    here take precedence over loader fields in `DataConfig`. Epoch scheduling
    is the default; select `validation` for `ReduceLROnPlateau`.
    """

    batch_size: int = 1
    criterion: Dict = field(default_factory=lambda: {'name': 'detection_loss', 'kwargs': {}})
    optimizer: Dict = field(default_factory=lambda: {'name': 'adamw', 'kwargs': {'lr': 0.0005, 'weight_decay': 0.01}})
    scheduler_interval: str = 'epoch'
    num_epochs: int = 1
    precision: str = 'fp16'
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 35.
    seed: int = 42
    check_component_gradients: bool = False
    shuffle_train: bool = True
    validation_precision: Optional[str] = None
    validate_at_epoch_end: bool = True
    max_optimizer_steps: Optional[int] = None
    checkpoint_steps: int = 0
    validation_mode: str = 'chronological'

    def __post_init__(self) -> None:
        if self.scheduler is not None and self.scheduler.get('name') == 'warmup_cosine_lr' and self.scheduler_interval != 'optimizer_step':
            raise ValueError("Warmup cosine requires `scheduler_interval='optimizer_step'`.")

        if self.validation_mode not in ('chronological', 'window'):
            raise ValueError("`validation_mode` must be chronological or window.")

        if self.validation_precision not in (None, 'fp32'):
            raise ValueError("`validation_precision` must be None or 'fp32'.")
        if any(type(value) is not bool for value in (self.shuffle_train, self.validate_at_epoch_end, self.check_component_gradients)):
            raise ValueError("Loader and validation flags must be Boolean.")
        if not self.validate_at_epoch_end and self.eval_strategy != 'steps':
            raise ValueError("Disabling epoch-end validation requires `eval_strategy='steps'`.")
        if self.precision not in ('fp32', 'fp16', 'bf16'):
            raise ValueError("Unsupported `precision`.")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("`max_grad_norm` must be finite and positive.")

        for name in ('batch_size', 'num_epochs', 'gradient_accumulation_steps', 'logging_steps'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"`{name}` must be a positive integer.")

        for name in ('seed', 'num_workers', 'checkpoint_steps', 'start_epoch'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"`{name}` must be a nonnegative integer.")

        if self.max_optimizer_steps is not None and (type(self.max_optimizer_steps) is not int or self.max_optimizer_steps < 1):
            raise ValueError("`max_optimizer_steps` must be positive or None.")
        if self.optimizer_wrapper is not None:
            raise ValueError("Optimizer wrappers are not supported by BEVFormer AMP checkpointing yet.")
