from dataclasses import dataclass, field
from typing import Dict, List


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
