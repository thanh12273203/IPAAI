from dataclasses import replace
from typing import Dict, List, Tuple

from torch import Tensor, nn

from ..configs import LossConfig
from ..loss import DetectionLoss


class FinalClassificationObjective(nn.Module):
    """
    Reuse the detector's weighted final-decoder focal classification loss.

    Parameters
    ----------
    config : LossConfig
        Saved focal parameters, classification weight, and matching costs.
    center_range : Tuple[float, ...]
        Saved bounds for metric-center Hungarian matching.

    Notes
    -----
    Hungarian assignments are recomputed without gradients on every call.
    No intermediate decoder or box-regression loss contributes to the returned
    scalar. Empty targets retain all-negative classification supervision.
    """

    def __init__(self, config: LossConfig, center_range: Tuple[float, ...]) -> None:
        super().__init__()
        if config.classification_weight <= 0:
            raise ValueError("A classification attack requires a positive classification loss weight.")

        self.criterion = DetectionLoss(replace(config, auxiliary_losses=False), center_range=center_range).eval()

    def forward(self, predictions: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Tensor:
        """
        Return a differentiable scalar for gradient ascent on current RGB.

        Parameters
        ----------
        predictions : Dict[str, Tensor]
            Raw final logits and encoded boxes, not decoded detections.
        targets : List[Dict[str, Tensor]]
            Prepared current-frame labels and encoded boxes.

        Returns
        -------
        Tensor
            Weighted FP32 final classification loss.
        """
        final = {key: predictions[key] for key in ('class_logits', 'box_predictions')}
        return self.criterion(final, targets)['loss_cls']
