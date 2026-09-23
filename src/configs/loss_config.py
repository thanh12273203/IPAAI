import math
from dataclasses import dataclass
from typing import Tuple

from .serialization import JsonConfig


@dataclass(frozen=True)
class LossConfig(JsonConfig):
    """
    Configure focal/L1 detection losses and independent Hungarian cost weights.

    Parameters
    ----------
    classification_weight : float
        Focal loss multiplier; reference default 2.0.
    box_weight : float
        Encoded-box L1 loss multiplier; reference default 0.25.
    matching_classification_weight : float
        Focal assignment-cost multiplier, independent of training loss weights.
    matching_box_weight : float
        Encoded L1 assignment-cost multiplier.
    focal_alpha : float
        Foreground focal balance; reference default 0.25.
    focal_gamma : float
        Focal focusing power; reference default 2.0.
    box_code_weights : Tuple[float, ...]
        Eight L1 regression weights in normalized xyz/logwlh/sincos order.
        Assignment uses unweighted encoded L1, as in the reference matcher.
    auxiliary_losses : bool
        Independently match and supervise each intermediate decoder layer.
    auxiliary_weight : float
        Multiplier for each intermediate layer's weighted loss.

    Notes
    -----
    Defaults follow the official BEVFormer focal/L1 configuration. The local
    target v1 uses normalized xyz and omits velocity, unlike the official box
    representation. Evaluation mAP/NDS and TP errors are not training losses.
    """

    classification_weight: float = 2.0
    box_weight: float = 0.25
    matching_classification_weight: float = 2.0
    matching_box_weight: float = 0.25
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    box_code_weights: Tuple[float, ...] = (1., 1., 1., 1., 1., 1., 1., 1.)
    auxiliary_losses: bool = True
    auxiliary_weight: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'box_code_weights', tuple(self.box_code_weights))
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
        if len(self.box_code_weights) != 8 or not all(math.isfinite(value) and value >= 0 for value in self.box_code_weights) or not any(self.box_code_weights):
            raise ValueError("Box code weights must contain eight finite nonnegative values, with at least one positive.")
