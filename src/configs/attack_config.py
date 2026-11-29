import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import yaml


@dataclass(frozen=True)
class RobustnessEvaluationConfig:
    """
    Reusable settings for clean evaluation of a frozen adversarial subset.

    Notes
    -----
    Detector architecture, preprocessing, label filters, and decoding settings
    come exclusively from the pinned checkpoint. `subset` selects complete scenes.
    Attack generation and sanitizer settings will have separate configurations.
    """

    manifest_path: str = 'configs/nuscenes_official_trainval/partition.json'
    source_path: str = 'logs/adversarial/bevformer_r50_700train_50dev/frozen/source.json'
    subset: str = 'smoke'
    device: str = 'cpu'
    cpu_threads: int = 2
    dataroot: Optional[str] = None
    output_dir: str = 'outputs/adversarial/bevformer_r50_700train_50dev'
    logging_dir: str = 'logs/adversarial/bevformer_r50_700train_50dev'

    def __post_init__(self) -> None:
        if self.subset not in ('smoke', 'development', 'evaluation'):
            raise ValueError("`subset` must be smoke, development, or evaluation.")
        if type(self.cpu_threads) is not int or self.cpu_threads < 1:
            raise ValueError("`cpu_threads` must be a positive integer.")

        for name in ('manifest_path', 'source_path', 'device', 'output_dir', 'logging_dir'):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"`{name}` must be a nonempty string.")

        if self.dataroot is not None and (not isinstance(self.dataroot, str) or not self.dataroot.strip()):
            raise ValueError("`dataroot` must be a nonempty string or null.")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'RobustnessEvaluationConfig':
        """
        Load the strict evaluation section of a reusable YAML configuration.

        Parameters
        ----------
        path : str or Path
            YAML containing one `evaluation` mapping; unknown fields fail.

        Returns
        -------
        RobustnessEvaluationConfig
            Validated evaluation settings.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or set(payload) != {'evaluation'} or not isinstance(payload['evaluation'], dict):
            raise ValueError("Evaluation YAML must contain exactly one `evaluation` mapping.")

        return cls(**payload['evaluation'])


@dataclass(frozen=True)
class PGDConfig:
    """
    Single-frame PGD objective and budgets in resized RGB units.

    Notes
    -----
    `epsilon` and `step_size` are measured before normalization in `[0, 1]`.
    Camera names follow the dataset ordering. Optimization uses FP32, uniform
    random starts, and a local seed without changing global random state.
    `decoder_gradient_policy='full'` retains current-frame decoder reference
    derivatives. The default `detached` preserves historical attack settings;
    changing this policy defines a new experiment, not a compatible resume.
    """

    epsilon: float = 5 / 255
    step_size: float = 1 / 255
    iterations: int = 20
    restarts: int = 1
    random_start: bool = True
    cameras: Tuple[str, ...] = ('CAM_FRONT',)
    seed: int = 42
    objective: str = 'classification'
    # Inert legacy metadata retained for exact saved classification-PGD config roundtrips.
    localization_match_distance: float = 2.0
    decoder_gradient_policy: str = 'detached'

    def __post_init__(self) -> None:
        if self.decoder_gradient_policy not in ('detached', 'full'):
            raise ValueError("`decoder_gradient_policy` must be detached or full.")
        if self.objective != 'classification':
            raise ValueError("Only classification PGD is supported.")
        if (
            isinstance(self.localization_match_distance, bool)
            or not isinstance(self.localization_match_distance, (int, float))
            or not math.isfinite(self.localization_match_distance)
            or self.localization_match_distance <= 0
        ):
            raise ValueError("Legacy matching-distance metadata must be finite and positive.")

        for name in ('epsilon', 'step_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"`{name}` must be a finite number.")

        if not 0 <= self.epsilon <= 1 or self.step_size <= 0:
            raise ValueError("Require `epsilon` in [0, 1] and positive `step_size`.")
        for name in ('iterations', 'restarts', 'seed'):
            if type(getattr(self, name)) is not int or getattr(self, name) < (0 if name == 'seed' else 1):
                raise ValueError(f"Invalid integer setting `{name}`.")

        if type(self.random_start) is not bool:
            raise ValueError("`random_start` must be Boolean.")
        if isinstance(self.cameras, str) or not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("`cameras` must contain unique camera names.")

        object.__setattr__(self, 'cameras', tuple(self.cameras))


@dataclass(frozen=True)
class PGDDiagnosticConfig:
    """
    Pin one development frame and its explicit clean chronological warmup.

    Parameters
    ----------
    evaluation : RobustnessEvaluationConfig
        Checkpoint provenance and execution/artifact settings.
    attack : PGDConfig
        RGB attack settings.
    scene : str
        Scene name from the frozen development partition.
    frame_index : int
        Zero-based frame index; all preceding keyframes provide clean history.
    artifact_dir : str
        Canonical perturbation root, separate from reports and source data.
    """

    evaluation: RobustnessEvaluationConfig
    attack: PGDConfig
    scene: str
    frame_index: int
    artifact_dir: str = 'data/adversarial/bevformer_r50_700train_50dev'

    def __post_init__(self) -> None:
        if not isinstance(self.scene, str) or not self.scene:
            raise ValueError("`scene` must be a nonempty development scene name.")
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("`frame_index` must be a nonnegative integer.")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'PGDDiagnosticConfig':
        """
        Load evaluation, attack, and sample mappings from diagnostic YAML.

        Parameters
        ----------
        path : str or Path
            YAML with exactly `evaluation`, `attack`, and `sample` mappings.

        Returns
        -------
        PGDDiagnosticConfig
            Validated one-frame attack experiment.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or set(payload) != {'evaluation', 'attack', 'sample'}:
            raise ValueError("PGD YAML requires `evaluation`, `attack`, and `sample` mappings.")
        if any(not isinstance(value, dict) for value in payload.values()):
            raise ValueError("Every PGD YAML section must be a mapping.")

        return cls(
            RobustnessEvaluationConfig(**payload['evaluation']),
            PGDConfig(**payload['attack']),
            **payload['sample']
        )


@dataclass(frozen=True)
class PGDCorpusConfig:
    """
    Complete-scene PGD generation with explicit causal memory policy.

    Parameters
    ----------
    evaluation : RobustnessEvaluationConfig
        Frozen subset and runtime settings.
    attack : PGDConfig
        Per-frame attack settings; seeds derive from the base seed and sample token.
    protocol : str
        `isolated`, `continuous`, or `burst`. Isolated trials always commit clean
        history. Other protocols commit each arm's own selected observation.
    warmup_frames : int
        Explicit clean prefix in every scene, included in paired metrics.
    burst_start : int
        First attacked frame for burst mode, inclusive and after warmup.
    burst_length : int
        Number of attacked frames in burst mode; subsequent frames measure recovery.
    artifact_dir : str
        Root for immutable source-linked perturbations and replay records.
    """

    evaluation: RobustnessEvaluationConfig
    attack: PGDConfig
    protocol: str = 'isolated'
    warmup_frames: int = 0
    burst_start: int = 3
    burst_length: int = 5
    artifact_dir: str = 'data/adversarial/bevformer_r50_700train_50dev'

    def __post_init__(self) -> None:
        if self.protocol not in ('isolated', 'continuous', 'burst'):
            raise ValueError("`protocol` must be isolated, continuous, or burst.")
        for name in ('warmup_frames', 'burst_start', 'burst_length'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"`{name}` must be a nonnegative integer.")

        if self.protocol == 'burst' and (self.burst_start < self.warmup_frames or self.burst_length < 1):
            raise ValueError("Burst must start after warmup and have positive length.")
        if not isinstance(self.artifact_dir, str) or not self.artifact_dir:
            raise ValueError("`artifact_dir` must be a nonempty path.")

    def attacks_frame(self, index: int) -> bool:
        """
        Return whether a scene-relative frame belongs to the attack interval.

        Parameters
        ----------
        index : int
            Zero-based chronological frame index within one scene.

        Returns
        -------
        bool
            Whether PGD and random noise apply to the current frame.
        """
        if index < self.warmup_frames:
            return False

        return self.protocol != 'burst' or self.burst_start <= index < self.burst_start + self.burst_length

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'PGDCorpusConfig':
        """
        Load strict evaluation, attack, and generation YAML mappings.

        Parameters
        ----------
        path : str or Path
            Corpus configuration YAML.

        Returns
        -------
        PGDCorpusConfig
            Validated complete-scene experiment settings.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or set(payload) != {'evaluation', 'attack', 'generation'}:
            raise ValueError("Corpus YAML requires `evaluation`, `attack`, and `generation` mappings.")
        if any(not isinstance(value, dict) for value in payload.values()):
            raise ValueError("Every corpus YAML section must be a mapping.")

        return cls(RobustnessEvaluationConfig(**payload['evaluation']), PGDConfig(**payload['attack']), **payload['generation'])


@dataclass(frozen=True)
class PGDSweepConfig:
    """
    Fixed development frames and named PGD settings for a paired strength sweep.

    Notes
    -----
    All variants use clean chronological history and the same selected frames.
    Full PGD settings are resolved from the base attack and each YAML override.
    """

    evaluation: RobustnessEvaluationConfig
    variants: Dict[str, PGDConfig]
    scenes: Tuple[str, ...]
    frame_indices: Tuple[int, ...]
    artifact_dir: str = 'data/adversarial/bevformer_r50_700train_50dev'

    def __post_init__(self) -> None:
        if not self.variants or any(not name or Path(name).name != name or name in ('.', '..') for name in self.variants):
            raise ValueError("Sweep variants require distinct directory names.")
        if not self.scenes or len(set(self.scenes)) != len(self.scenes):
            raise ValueError("Sweep scenes must be nonempty and unique.")
        if not self.frame_indices or any(type(index) is not int or index < 0 for index in self.frame_indices):
            raise ValueError("Sweep frame indices must be nonnegative integers.")
        if tuple(sorted(set(self.frame_indices))) != tuple(self.frame_indices):
            raise ValueError("Sweep frame indices must be increasing and unique.")

        supports = {(attack.cameras, attack.seed) for attack in self.variants.values()}
        if len(supports) != 1:
            raise ValueError("Strength sweeps require identical camera support and base seeds.")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'PGDSweepConfig':
        """
        Load evaluation, base attack, named overrides, and frame selection.

        Parameters
        ----------
        path : str or Path
            Sweep YAML with `evaluation`, `attack`, `variants`, and `sweep` sections.

        Returns
        -------
        PGDSweepConfig
            Resolved experiment settings.
        """
        payload = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or set(payload) != {'evaluation', 'attack', 'variants', 'sweep'}:
            raise ValueError("Sweep YAML requires evaluation, attack, variants, and sweep mappings.")

        selection = dict(payload['sweep'])
        selection['scenes'] = tuple(selection['scenes'])
        selection['frame_indices'] = tuple(selection['frame_indices'])
        return cls(
            evaluation=RobustnessEvaluationConfig(**payload['evaluation']),
            variants={name: PGDConfig(**{**payload['attack'], **changes}) for name, changes in payload['variants'].items()},
            **selection
        )
