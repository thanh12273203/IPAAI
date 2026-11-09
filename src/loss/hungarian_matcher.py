import math
from typing import Dict, List, Optional, Tuple

from scipy.optimize import linear_sum_assignment

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..configs.loss_config import LossConfig


def _center_scale(center_range: Optional[Tuple[float, ...]]) -> Tuple[float, ...]:
    if center_range is None or len(center_range) != 6 or not all(math.isfinite(value) for value in center_range):
        raise ValueError("Metric center supervision requires six finite `center_range` bounds from the data/model configuration.")

    extents = tuple(center_range[index + 3] - center_range[index] for index in range(3))
    if not all(math.isfinite(value) and value > 0 for value in extents):
        raise ValueError("`center_range` must have finite positive extents.")

    return (*extents, 1., 1., 1., 1., 1.)


def _validate(logits: Tensor, boxes: Tensor, targets: List[Dict[str, Tensor]]) -> None:
    if logits.ndim != 3 or logits.shape[-1] != 10 or min(logits.shape[:2]) < 1 or boxes.shape != (*logits.shape[:2], 8):
        raise ValueError("Expected nonempty predictions `[B, Q, 10]` and `[B, Q, 8]`.")
    if len(targets) != logits.shape[0]:
        raise ValueError("Target list must match the prediction batch.")

    for tensor in (logits, boxes):
        if tensor.device != logits.device or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("Predictions must be finite floating tensors on one device.")

    for target in targets:
        labels, encoded = target['labels'], target['encoded_boxes']
        if labels.ndim != 1 or labels.dtype != torch.int64 or ((labels < 0) | (labels >= 10)).any():
            raise ValueError("Target labels must be int64 `[N]` in `[0, 9]`.")
        if encoded.shape != (len(labels), 8) or labels.device != logits.device or encoded.device != logits.device:
            raise ValueError("Targets must be `[N, 8]` with labels on the prediction device.")
        if not encoded.is_floating_point() or not torch.isfinite(encoded).all():
            raise ValueError("Target boxes must be finite floating values.")
        if ((encoded[:, :3] < 0) | (encoded[:, :3] > 1)).any():
            raise ValueError("Target centers must be normalized to `[0, 1]`.")

        dimensions = encoded[:, 3:6].float().exp()
        if not torch.isfinite(dimensions).all() or (dimensions <= 0).any():
            raise ValueError("Target dimensions must be finite and positive.")
        if not torch.allclose(
            encoded[:, 6:8].float().norm(dim=-1),
            torch.ones(len(labels), device=logits.device),
            atol=1e-4,
            rtol=1e-4
        ):
            raise ValueError("Target yaw must be a unit sine/cosine pair.")
        if 'boxes' in target:
            metric = target['boxes']
            if (
                metric.shape != (len(labels), 7)
                or not metric.is_floating_point()
                or not torch.isfinite(metric).all()
                or (metric[:, 3:6] <= 0).any()
            ):
                raise ValueError("Metric target boxes must be finite `[N, 7]` with positive dimensions.")


class HungarianMatcher(nn.Module):
    """
    Assign queries with focal classification and L1 using metric center errors.

    Parameters
    ----------
    config : LossConfig, optional
        Independent assignment weights and focal parameters.
    center_range : Tuple[float, ...]
        Required xyz normalization bounds from the matching data/model config.
        Centers remain normalized at the interface; differences use meters.

    Notes
    -----
    Assignment is non-differentiable and computed in FP32. Only the final cost
    matrix transfers to CPU for SciPy. Empty-ground-truth frames return empty
    assignments; excess targets receive at most one assignment per query.

    .. References::
        Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, and Piotr Dollár.
        [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
        In *Proceedings of the IEEE international conference on computer vision*, pages 2980-2988, 2017.
    """

    def __init__(
        self,
        config: Optional[LossConfig] = None,
        *,
        center_range: Optional[Tuple[float, ...]] = None
    ) -> None:
        super().__init__()
        self.config = config or LossConfig()
        self.center_scale = _center_scale(center_range)

    @torch.no_grad()
    def forward(self, predictions: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> List[Tuple[Tensor, Tensor]]:
        logits, boxes = predictions['class_logits'], predictions['box_predictions']
        _validate(logits, boxes, targets)
        matches = []
        with torch.autocast(device_type=logits.device.type, enabled=False):
            for scores, predicted, target in zip(logits.float(), boxes.float(), targets):
                labels = target['labels']
                if labels.numel() == 0:
                    empty = torch.empty(0, dtype=torch.int64, device=logits.device)
                    matches.append((empty, empty))
                    continue

                probabilities = scores.sigmoid()
                positive = self.config.focal_alpha * (1 - probabilities).pow(self.config.focal_gamma) * F.softplus(-scores)
                negative = (1 - self.config.focal_alpha) * probabilities.pow(self.config.focal_gamma) * F.softplus(scores)
                classification = positive[:, labels] - negative[:, labels]
                scale = predicted.new_tensor(self.center_scale) * predicted.new_tensor(self.config.matching_box_code_weights)
                regression = torch.cdist(predicted * scale, target['encoded_boxes'].float() * scale, p=1)
                cost = self.config.matching_classification_weight * classification + self.config.matching_box_weight * regression
                if not torch.isfinite(cost).all():
                    raise ValueError("Hungarian cost must be finite.")

                rows, columns = linear_sum_assignment(cost.cpu().numpy())
                matches.append((torch.as_tensor(rows, device=logits.device), torch.as_tensor(columns, device=logits.device)))

        return matches
