import math
from typing import Dict, List, Optional

import torch
from torch import Tensor, nn

from .deformable_attention import MultiScaleDeformableAttention
from ..configs import ModelConfig
from ..utils.data import decode_boxes


class DetectionHead(nn.Module):
    """
    Decode learned object queries against BEV features into nuScenes boxes.

    Parameters
    ----------
    config : ModelConfig, optional
        Decoder size, sampling, box bounds, and inference settings.

    Notes
    -----
    Each layer performs query self-attention, deformable BEV cross-attention,
    and a ReLU feed-forward network, with post-residual LayerNorm. Learned
    normalized xyz references are refined in inverse-sigmoid space; xy drives
    BEV sampling and refined references detach between layers by default. All layers
    expose predictions for future auxiliary losses. Ten sigmoid class logits
    follow the dataset's `DETECTION_CLASSES` order, without a background logit.
    Box encoding is normalized xyz, log(wlh), sin(yaw), cos(yaw), matching
    target v1. Yaw is ego-frame heading from +x. Velocity is not yet enabled.

    .. References::
        Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, and Sergey Zagoruyko.
        [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872).
        In *European conference on computer vision*, pages 213-229. Springer, 2020.
    """

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        channels = self.config.model_dim
        self.object_queries = nn.Embedding(self.config.num_object_queries, 2 * channels)
        self.reference_points = nn.Linear(channels, 3)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'self_attention': nn.MultiheadAttention(
                    channels,
                    self.config.num_decoder_heads,
                    dropout=self.config.decoder_dropout,
                    batch_first=True
                ),
                'cross_attention': MultiScaleDeformableAttention(
                    model_dim=channels,
                    num_heads=self.config.num_decoder_heads,
                    num_levels=1,
                    num_points=self.config.num_decoder_points,
                    query_chunk_size=self.config.attention_chunk_size
                ),
                'self_norm': nn.LayerNorm(channels),
                'cross_norm': nn.LayerNorm(channels),
                'ffn_norm': nn.LayerNorm(channels),
                'dropout': nn.Dropout(self.config.decoder_dropout),
                'ffn': nn.Sequential(
                    nn.Linear(channels, self.config.decoder_ffn_dim),
                    nn.ReLU(),
                    nn.Dropout(self.config.decoder_dropout),
                    nn.Linear(self.config.decoder_ffn_dim, channels)
                ),
                'classification': self._prediction_branch(channels, 10, normalize=True),
                'regression': self._prediction_branch(channels, 8, normalize=False)
            })
            for _ in range(self.config.num_decoder_layers)
        ])
        nn.init.normal_(self.object_queries.weight, std=self.config.query_init_std)
        nn.init.xavier_uniform_(self.reference_points.weight)
        nn.init.zeros_(self.reference_points.bias)
        for layer in self.layers:
            nn.init.constant_(layer['classification'][-1].bias, math.log(0.01 / 0.99))
            nn.init.zeros_(layer['regression'][-1].weight)
            nn.init.zeros_(layer['regression'][-1].bias)
            with torch.no_grad():
                layer['regression'][-1].bias[7] = 1

    def _prediction_branch(self, channels: int, outputs: int, normalize: bool) -> nn.Sequential:
        layers = []
        for _ in range(self.config.head_hidden_layers):
            layers.append(nn.Linear(channels, channels))
            if normalize:
                layers.append(nn.LayerNorm(channels))

            layers.append(nn.ReLU())

        layers.append(nn.Linear(channels, outputs))
        return nn.Sequential(*layers)

    def forward(self, bev: Tensor, detach_references: bool = True) -> Dict[str, Tensor]:
        """
        Predict classes and encoded current-ego boxes at every decoder layer.

        Parameters
        ----------
        bev : Tensor
            Finite BEV features `[B, C, H_bev, W_bev]` on the configured grid.
        detach_references : bool
            Preserve the training reference-detachment policy by default. False
            retains reference-coordinate derivatives for frozen-model input
            attacks, with identical forward values and checkpoint parameters.

        Returns
        -------
        Dict[str, Tensor]
            `class_logits` `[B, Q, 10]` and FP32 `box_predictions` `[B, Q, 8]`
            are final-layer outputs. `all_class_logits` `[L, B, Q, 10]` and
            `all_box_predictions` `[L, B, Q, 8]` retain auxiliary graphs.
            `object_features` `[B, Q, C]` exposes final decoder features.
            Centers are normalized to `config.detection_center_range`, which
            must match the data configuration's target center bounds.
        """
        if bev.ndim != 4 or bev.shape[0] < 1 or bev.shape[1:] != (self.config.model_dim, *self.config.bev_shape):
            raise ValueError("Expected BEV `[B, C, H_bev, W_bev]` matching the model configuration.")
        if not bev.is_floating_point() or not torch.isfinite(bev).all():
            raise ValueError("BEV features must be finite floating values.")

        batch = bev.shape[0]
        position, content = self.object_queries.weight.chunk(2, dim=-1)
        position = position[None].expand(batch, -1, -1)
        content = content[None].expand(batch, -1, -1)
        with torch.autocast(device_type=bev.device.type, enabled=False):
            reference = self.reference_points(position.float()).sigmoid()

        classes, boxes = [], []
        for layer in self.layers:
            positioned = content + position
            update, _ = layer['self_attention'](positioned, positioned, content, need_weights=False)
            content = layer['self_norm'](content + layer['dropout'](update))
            update = layer['cross_attention'](
                query=content + position,
                reference_points=reference[:, :, None, :2],
                features=[bev]
            )
            content = layer['cross_norm'](content + layer['dropout'](update))
            content = layer['ffn_norm'](content + layer['dropout'](layer['ffn'](content)))
            classes.append(layer['classification'](content))
            delta = layer['regression'](content).float()
            with torch.autocast(device_type=bev.device.type, enabled=False):
                center = (torch.logit(reference.clamp(1e-5, 1 - 1e-5)) + delta[..., :3]).sigmoid()
                prediction = torch.cat((center, delta[..., 3:]), dim=-1)

            boxes.append(prediction)
            reference = center.detach() if detach_references else center

        return {
            'class_logits': classes[-1],
            'box_predictions': boxes[-1],
            'all_class_logits': torch.stack(classes),
            'all_box_predictions': torch.stack(boxes),
            'object_features': content
        }

    @torch.no_grad()
    def decode(self, predictions: Dict[str, Tensor]) -> List[Dict[str, Tensor]]:
        """
        Select sigmoid-scored query/class pairs and decode current-ego boxes.

        Parameters
        ----------
        predictions : Dict[str, Tensor]
            Final `class_logits` `[B, Q, 10]` and `box_predictions` `[B, Q, 8]`.
            Encoded boxes must use the model's target normalization bounds.

        Returns
        -------
        List[Dict[str, Tensor]]
            Per-frame `boxes` `[N, 7]` as metric xyz/wlh/yaw, `scores` `[N]`,
            `labels` `[N]`, and `query_indices` `[N]`. Threshold and top-k use
            configured settings; multiple classes may select the same query.
            No NMS, global-coordinate conversion, or velocity is fabricated.
            Valid empty outputs preserve these shapes. Invalid boxes fail loudly.
        """
        logits, encoded = predictions['class_logits'], predictions['box_predictions']
        if logits.ndim != 3 or logits.shape[-1] != 10 or encoded.shape != (*logits.shape[:2], 8):
            raise ValueError("Expected logits `[B, Q, 10]` and boxes `[B, Q, 8]`.")
        if logits.device != encoded.device or not logits.is_floating_point() or not encoded.is_floating_point():
            raise ValueError("Predictions must be floating tensors on the same device.")
        if not torch.isfinite(logits).all() or not torch.isfinite(encoded).all():
            raise ValueError("Detection predictions must be finite.")

        with torch.autocast(device_type=logits.device.type, enabled=False):
            metric = decode_boxes(encoded.float(), self.config.detection_center_range)
            probabilities = logits.float().sigmoid()
            detections = []
            for scores, frame_boxes in zip(probabilities, metric):
                scores, indices = scores.flatten().topk(min(self.config.max_detections, scores.numel()))
                keep = scores >= self.config.detection_score_threshold
                indices = indices[keep]
                queries = indices // 10
                detections.append({
                    'boxes': frame_boxes[queries],
                    'scores': scores[keep],
                    'labels': indices % 10,
                    'query_indices': queries
                })

        return detections
