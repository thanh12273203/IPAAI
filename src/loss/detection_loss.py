from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from .hungarian_matcher import HungarianMatcher
from ..configs.loss_config import LossConfig


class DetectionLoss(nn.Module):
    """
    Supervise DETR queries with focal loss and matched L1 in metric center units.

    Parameters
    ----------
    config : LossConfig, optional
        Loss, matching, focal, code-weight, and auxiliary-layer settings.
    center_range : Tuple[float, ...]
        Required xyz normalization bounds shared by model outputs and targets.
        Center differences are converted to meters before applying code weights.

    Notes
    -----
    Unmatched queries have all-negative class targets. Regression supervises
    matched queries only. Each component divides by the number of matches,
    clamped to one; initialized distributed training uses the cross-rank mean
    match count to remain consistent with DDP gradient averaging. Evaluation
    mode uses local counts and performs no distributed collectives. Empty frames
    retain classification supervision and a graph-connected zero box loss.
    Each intermediate decoder layer is independently assigned and supervised.
    All loss arithmetic runs in FP32; this is not nuScenes metric evaluation.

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
        self.matcher = HungarianMatcher(self.config, center_range=center_range)

    def _layer_loss(self, predictions: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        matches = self.matcher(predictions, targets)
        logits = predictions['class_logits'].float()
        boxes = predictions['box_predictions'].float()
        class_targets = torch.zeros_like(logits)
        regression = boxes.sum() * 0
        normalizer = logits.new_tensor(sum(len(rows) for rows, _ in matches))
        if self.training and dist.is_available() and dist.is_initialized():
            dist.all_reduce(normalizer)
            normalizer /= dist.get_world_size()

        normalizer = normalizer.clamp_min(1)
        code_weights = boxes.new_tensor(self.config.box_code_weights) * boxes.new_tensor(self.matcher.center_scale)
        for item, (rows, columns) in enumerate(matches):
            class_targets[item, rows, targets[item]['labels'][columns]] = 1
            regression = regression + ((boxes[item, rows] - targets[item]['encoded_boxes'][columns].float()).abs() * code_weights).sum()

        probabilities = logits.sigmoid()
        probability_correct = probabilities * class_targets + (1 - probabilities) * (1 - class_targets)
        alpha = self.config.focal_alpha * class_targets + (1 - self.config.focal_alpha) * (1 - class_targets)
        classification = F.binary_cross_entropy_with_logits(logits, class_targets, reduction='none')
        classification = (classification * alpha * (1 - probability_correct).pow(self.config.focal_gamma)).sum() / normalizer
        return {
            'loss_cls': classification * self.config.classification_weight,
            'loss_bbox': regression / normalizer * self.config.box_weight
        }

    def forward(self, predictions: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        """
        Compute weighted main and auxiliary losses from decoder predictions.

        Parameters
        ----------
        predictions : Dict[str, Tensor]
            Final logits `[B, Q, 10]`, boxes `[B, Q, 8]`, and optional paired
            `all_class_logits` `[L, B, Q, 10]` / `all_box_predictions` `[L, B, Q, 8]`.
        targets : List[Dict[str, Tensor]]
            Per-frame `labels` `[N]` and target-v1 `encoded_boxes` `[N, 8]` on
            the prediction device. Use matching model/data normalization bounds.

        Returns
        -------
        Dict[str, Tensor]
            FP32 `loss`, weighted `loss_cls`, weighted `loss_bbox`, and, when
            enabled, `loss_cls_aux_i` / `loss_bbox_aux_i`. Total is the sum of
            all returned components. No velocity, IoU, or metric loss is added.
        """
        with torch.autocast(device_type=predictions['class_logits'].device.type, enabled=False):
            losses = self._layer_loss(predictions, targets)
            if self.config.auxiliary_losses:
                classes = predictions.get('all_class_logits')
                boxes = predictions.get('all_box_predictions')
                if (classes is None) != (boxes is None):
                    raise ValueError("Auxiliary class and box tensors must be provided together.")

                if classes is not None:
                    if (
                        classes.ndim != 4
                        or boxes.ndim != 4
                        or classes.shape[0] < 1
                        or classes.shape[0] != boxes.shape[0]
                        or classes.shape[1:] != predictions['class_logits'].shape
                        or boxes.shape[1:] != predictions['box_predictions'].shape
                    ):
                        raise ValueError("Auxiliary predictions must have matching `[L, B, Q, C]` shapes.")
                    if not torch.equal(classes[-1], predictions['class_logits']) or not torch.equal(boxes[-1], predictions['box_predictions']):
                        raise ValueError("Final auxiliary layer must equal final predictions.")

                    for index in range(classes.shape[0] - 1):
                        components = self._layer_loss({'class_logits': classes[index], 'box_predictions': boxes[index]}, targets)
                        for name, value in components.items():
                            losses[f'{name}_aux_{index}'] = value * self.config.auxiliary_weight

            losses['loss'] = sum(losses.values())
            if not all(torch.isfinite(value) for value in losses.values()):
                raise ValueError("Detection losses must be finite.")

        return losses
