import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

from .serialization import JsonConfig


@dataclass(frozen=True)
class LossConfig(JsonConfig):
    """
    Configure focal/L1 detection losses and independent Hungarian cost weights.

    Parameters
    ----------
    objective_version : str
        `metric_centers_v2` converts normalized center differences to meters
        in both assignment and regression. Old unversioned runs are incompatible.
    classification_weight : float
        Focal loss multiplier; reference default 2.0.
    box_weight : float
        L1 loss multiplier after center conversion and code weighting.
    matching_classification_weight : float
        Focal assignment-cost multiplier, independent of training loss weights.
    matching_box_weight : float
        L1 assignment-cost multiplier after center conversion and code weighting.
    focal_alpha : float
        Foreground focal balance; reference default 0.25.
    focal_gamma : float
        Focal focusing power; reference default 2.0.
    box_code_weights : Tuple[float, ...]
        Eight regression weights in metric xyz/logwlh/sincos order.
    matching_box_code_weights : Tuple[float, ...]
        Eight assignment weights in the same units, independent of regression.
    auxiliary_losses : bool
        Independently match and supervise each intermediate decoder layer.
    auxiliary_weight : float
        Multiplier for each intermediate layer's weighted loss.

    Notes
    -----
    Model outputs and target v1 retain normalized xyz and omit velocity.
    The criterion requires their actual normalization bounds to recover metric
    center differences. Nominal focal/L1 defaults are starting points, not
    calibrated training guarantees. Evaluation metrics are not training losses.
    """

    objective_version: str = 'metric_centers_v2'
    classification_weight: float = 2.0
    box_weight: float = 0.25
    matching_classification_weight: float = 2.0
    matching_box_weight: float = 0.25
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    box_code_weights: Tuple[float, ...] = (1., 1., 1., 1., 1., 1., 1., 1.)
    matching_box_code_weights: Tuple[float, ...] = (1., 1., 1., 1., 1., 1., 1., 1.)
    auxiliary_losses: bool = True
    auxiliary_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.objective_version != 'metric_centers_v2':
            raise ValueError("Unsupported loss objective version; use a fresh run for metric center supervision.")

        object.__setattr__(self, 'box_code_weights', tuple(self.box_code_weights))
        object.__setattr__(self, 'matching_box_code_weights', tuple(self.matching_box_code_weights))
        for name in ('classification_weight', 'box_weight', 'matching_classification_weight', 'matching_box_weight', 'focal_gamma', 'auxiliary_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"`{name}` must be finite and nonnegative.")

        if self.matching_classification_weight + self.matching_box_weight <= 0:
            raise ValueError("At least one matching cost must be positive.")
        if self.classification_weight + self.box_weight <= 0:
            raise ValueError("At least one training loss weight must be positive.")
        if not math.isfinite(self.focal_alpha) or not 0 < self.focal_alpha < 1:
            raise ValueError("`focal_alpha` must be in `(0, 1)`.")
        if type(self.auxiliary_losses) is not bool:
            raise ValueError("`auxiliary_losses` must be Boolean.")
        for name in ('box_code_weights', 'matching_box_code_weights'):
            weights = getattr(self, name)
            if len(weights) != 8 or not all(math.isfinite(value) and value >= 0 for value in weights) or not any(weights):
                raise ValueError(f"`{name}` must contain eight finite nonnegative values, with at least one positive.")

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'LossConfig':
        """
        Load a versioned objective without reinterpreting legacy loss settings.

        Parameters
        ----------
        path : str or Path
            Saved loss configuration containing `objective_version`.

        Returns
        -------
        LossConfig
            Validated metric-center objective configuration.
        """
        values = json.loads(Path(path).read_text(encoding='utf-8'))
        if 'objective_version' not in values:
            raise ValueError("Unversioned loss settings used normalized centers; start a fresh run instead of resuming with a different objective.")

        return cls(**values)
