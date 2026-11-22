import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import yaml

from .train_config import TrainConfig


@dataclass
class FlowPureTrainConfig(TrainConfig):
    """
    Configure FP32 Gaussian flow training with image-counted accumulation.

    Parameters
    ----------
    gradient_accumulation_steps : int
        Micro-batches per update. Effective batch is this value times physical
        batch times world size; final partial windows use their actual image count.
    sigma_max : float
        Gaussian endpoint standard deviation in unnormalized RGB units.
    seed : int
        Epoch permutation and stateless per-image training-pair seed.
    validation_seed : int
        Fixed per-image validation noise/time seed, independent of training.
    checkpoint_steps : int
        Update interval for replacing the latest checkpoint; zero means epoch end.
    max_optimizer_steps : int, optional
        Absolute update limit for short runs, including updates restored on resume.
    late_time_probability : float
        Mixture probability for uniform late-time training instead of uniform
        full-path training. Zero preserves the original draws; must be below one.
    late_time_start : float
        Lower endpoint of the late-time component, default `5/6`.

    Notes
    -----
    Defaults use Adam at `2e-4`, zero weight decay, effective batch 64 on one
    device and ten epochs. Physical batch and accumulation require profiling.
    Validation runs at epoch ends; best weights minimize fixed-noise CFM loss.
    No AMP, clipping, data augmentation or scheduler is enabled by default.
    """

    task_mode: str = 'flow_matching'
    batch_size: int = 1
    gradient_accumulation_steps: int = 64
    criterion: Dict = field(default_factory=lambda: {'name': 'flow_matching_loss'})
    optimizer: Dict = field(default_factory=lambda: {'name': 'adam', 'kwargs': {'lr': 2e-4, 'weight_decay': 0.}})
    scheduler_interval: str = 'epoch'
    num_epochs: int = 10
    logging_dir: str = 'logs/sanitization/flowpure'
    sigma_max: float = 0.3
    seed: int = 42
    validation_seed: int = 43
    checkpoint_steps: int = 100
    max_optimizer_steps: Optional[int] = None
    late_time_probability: float = 0.
    late_time_start: float = 5 / 6

    def __post_init__(self) -> None:
        for name in ('batch_size', 'gradient_accumulation_steps', 'num_epochs', 'logging_steps'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"`{name}` must be a positive integer.")

        for name in ('seed', 'validation_seed', 'num_workers', 'checkpoint_steps'):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2 ** 63:
                raise ValueError(f"`{name}` must be a nonnegative integer below `2**63`.")

        if self.max_optimizer_steps is not None and (
            type(self.max_optimizer_steps) is not int or self.max_optimizer_steps < 1
        ):
            raise ValueError("`max_optimizer_steps` must be positive or None.")

        for name in ('late_time_probability', 'late_time_start'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"`{name}` must be finite and in `[0, 1)`.")

        if self.late_time_start == 0:
            raise ValueError("`late_time_start` must be positive.")
        if (
            isinstance(self.sigma_max, bool)
            or not isinstance(self.sigma_max, (int, float))
            or not math.isfinite(self.sigma_max)
            or self.sigma_max <= 0
        ):
            raise ValueError("`sigma_max` must be finite and positive.")
        if self.eval_strategy != 'epoch' or self.best_model_monitor != 'val_loss' or self.best_model_mode != 'min':
            raise ValueError("FlowPure requires epoch validation and minimum `val_loss` selection.")
        if self.start_epoch != 0:
            raise ValueError("Resume through `load_checkpoint`, not `start_epoch`.")
        if self.optimizer_wrapper is not None or self.callbacks or self.save_fig:
            raise ValueError("FlowPure does not support optimizer wrappers, callbacks or trainer figures.")
        if self.criterion != {'name': 'flow_matching_loss'}:
            raise ValueError("FlowPure requires the paired velocity MSE criterion.")


@dataclass
class FlowPureDataConfig:
    """
    Specify clean image sources and deterministic RGB resolution.

    Notes
    -----
    Paths are relative to the working directory, as in the detector entry point.
    """

    dataroot: str = 'data'
    manifest_path: str = 'configs/nuscenes_official_trainval/partition.json'
    image_size: Tuple[int, int] = (450, 800)

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value for value in (self.dataroot, self.manifest_path)):
            raise ValueError("Data paths must be nonempty strings.")
        if len(self.image_size) != 2 or any(type(value) is not int or value < 1 for value in self.image_size):
            raise ValueError("Image size must contain positive integer height and width.")

        self.image_size = tuple(self.image_size)


@dataclass
class FlowPureModelConfig:
    """
    Select the compact or DDPM++ velocity backbone independently of training.

    Parameters
    ----------
    architecture : str
        `compact` preserves historical weights; `ddpmpp` selects the local
        BigGAN-residual, attention-equipped DDPM++ adaptation.
    attention_levels : Tuple[int, ...]
        DDPM++ encoder/decoder attention scales, indexed from full resolution.
        Bottleneck attention is always present. Use only coarse levels for AV RGB.
    attention_chunk_size : int
        Query count per exact spatial-attention chunk; no keys are discarded.
    dropout : float
        DDPM++ residual dropout, disabled during evaluation.
    """

    width: int = 64
    channel_multipliers: Tuple[int, ...] = (1, 2, 2, 4)
    blocks_per_scale: int = 2
    architecture: str = 'compact'
    attention_levels: Tuple[int, ...] = ()
    attention_chunk_size: int = 256
    dropout: float = 0.

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width < 8 or self.width % 8:
            raise ValueError("Width must be a positive multiple of eight.")
        if not self.channel_multipliers or any(type(value) is not int or value < 1 for value in self.channel_multipliers):
            raise ValueError("Channel multipliers must be positive integers.")
        if type(self.blocks_per_scale) is not int or self.blocks_per_scale < 1:
            raise ValueError("Blocks per scale must be a positive integer.")
        if self.architecture not in ('compact', 'ddpmpp'):
            raise ValueError("FlowPure architecture must be `compact` or `ddpmpp`.")
        if (
            len(set(self.attention_levels)) != len(self.attention_levels)
            or any(type(level) is not int or not 0 <= level < len(self.channel_multipliers) for level in self.attention_levels)
        ):
            raise ValueError("Attention levels must be unique valid scale indices.")
        if type(self.attention_chunk_size) is not int or self.attention_chunk_size < 1:
            raise ValueError("Attention chunk size must be a positive integer.")
        if type(self.dropout) not in (int, float) or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be finite and in `[0, 1)`.")
        if self.architecture == 'compact' and (self.attention_levels or self.dropout):
            raise ValueError("Attention and dropout require the DDPM++ architecture.")

        self.channel_multipliers = tuple(self.channel_multipliers)
        self.attention_levels = tuple(sorted(self.attention_levels))


@dataclass
class GaussianFlowConfig:
    """
    Fix Gaussian endpoint/inference standard deviations and Euler interval count.
    """

    sigma_max: float = 0.3
    sigma: float = 0.15
    steps: int = 10

    def __post_init__(self) -> None:
        for value in (self.sigma_max, self.sigma):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Noise standard deviations must be finite numbers.")

        if self.sigma_max <= 0 or not 0 <= self.sigma <= self.sigma_max:
            raise ValueError("Require `sigma_max > 0` and `0 <= sigma <= sigma_max`.")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Euler intervals must be a positive integer.")


@dataclass
class FlowPureEvaluationConfig:
    """
    Set camera micro-batching and the destination for profiling reports.

    Notes
    -----
    This config does not enable detector or adaptive-attack integration.
    """

    camera_batch_size: int = 4
    output_dir: str = 'outputs/sanitization/flowpure'

    def __post_init__(self) -> None:
        if type(self.camera_batch_size) is not int or not 1 <= self.camera_batch_size <= 6:
            raise ValueError("Camera batch size must be an integer from one to six.")
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError("Output directory must be a nonempty string.")


@dataclass
class FlowPureExperiment:
    """
    Load strict YAML sections and resolve a global effective image batch.

    Notes
    -----
    Accumulation is derived from physical batch and world size. Noise settings
    live only in the flow section; resolved training snapshots include sigma_max.
    """

    data: FlowPureDataConfig
    model: FlowPureModelConfig
    flow: GaussianFlowConfig
    train: FlowPureTrainConfig
    evaluation: FlowPureEvaluationConfig
    device: str = 'auto'
    cpu_threads: int = 2
    effective_batch_size: int = 64
    allow_tf32: bool = False
    wall_time_budget_hours: Optional[float] = None

    def __post_init__(self) -> None:
        if self.device not in ('auto', 'cpu', 'cuda') and not (
            isinstance(self.device, str) and self.device.startswith('cuda:') and self.device[5:].isdigit()
        ):
            raise ValueError("Device must be auto, cpu, cuda or cuda:N.")
        if any(type(value) is not int or value < 1 for value in (self.cpu_threads, self.effective_batch_size)):
            raise ValueError("CPU threads and effective batch must be positive integers.")
        if type(self.allow_tf32) is not bool:
            raise ValueError("`allow_tf32` must be Boolean.")
        if self.wall_time_budget_hours is not None and (
            type(self.wall_time_budget_hours) not in (int, float)
            or not math.isfinite(self.wall_time_budget_hours) or self.wall_time_budget_hours <= 0
        ):
            raise ValueError("Wall time budget must be finite and positive or null.")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'FlowPureExperiment':
        """
        Read all YAML sections, rejecting unknown or ambiguous settings.

        Parameters
        ----------
        path : str or Path
            YAML file with experiment, data, model, flow, train and evaluation sections.

        Returns
        -------
        FlowPureExperiment
            Validated settings; call resolve_train with the actual world size.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        sections = {'experiment', 'data', 'model', 'flow', 'train', 'evaluation'}
        if (
            not isinstance(payload, dict) or set(payload) != sections
            or any(not isinstance(value, dict) for value in payload.values())
        ):
            raise ValueError(f"FlowPure YAML must contain mapping sections {sorted(sections)}.")
        if {'sigma_max', 'gradient_accumulation_steps'}.intersection(payload['train']):
            raise ValueError("Set noise in `flow`; accumulation is resolved from the global effective batch.")

        flow = GaussianFlowConfig(**payload['flow'])
        return cls(
            data=FlowPureDataConfig(**payload['data']),
            model=FlowPureModelConfig(**payload['model']),
            flow=flow,
            train=FlowPureTrainConfig(sigma_max=flow.sigma_max, **payload['train']),
            evaluation=FlowPureEvaluationConfig(**payload['evaluation']),
            **payload['experiment']
        )

    def resolve_train(self, world_size: int) -> FlowPureTrainConfig:
        """
        Resolve accumulation without rounding or changing the requested global batch.

        Parameters
        ----------
        world_size : int
            Number of participating training processes.

        Returns
        -------
        FlowPureTrainConfig
            Training settings with an exact accumulation factor.
        """
        if type(world_size) is not int or world_size < 1:
            raise ValueError("World size must be a positive integer.")

        physical = self.train.batch_size * world_size
        if self.effective_batch_size % physical:
            raise ValueError("Effective batch must be divisible by physical batch times world size.")

        return replace(self.train, gradient_accumulation_steps=self.effective_batch_size // physical)
