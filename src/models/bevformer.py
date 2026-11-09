from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

from .detection_head import DetectionHead
from .image_encoder import ImageEncoder
from .spatial_cross_attention import SpatialCrossAttention
from .temporal_self_attention import TemporalSelfAttention
from ..configs import ModelConfig


class BEVEncoder(nn.Module):
    """
    Encode camera features into a learnable temporal BEV query grid.

    Parameters
    ----------
    config : ModelConfig, optional
        Grid, attention, encoder depth, and feed-forward settings.

    Notes
    -----
    Each layer applies temporal attention, spatial attention, and a ReLU
    feed-forward network, each followed by residual addition and LayerNorm.
    Learned row/column positions are summed and added to attention queries.
    Each layer attends to the same previous-frame state; history is never
    replaced with a current-frame intermediate inside the layer stack.
    """

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        height, width = self.config.bev_shape
        channels = self.config.model_dim
        self.queries = nn.Embedding(height * width, channels)
        self.row_position = nn.Embedding(height, channels)
        self.column_position = nn.Embedding(width, channels)
        for embedding in (self.queries, self.row_position, self.column_position):
            nn.init.normal_(embedding.weight, std=0.02)

        self.camera_embeddings = nn.Embedding(6, channels) if self.config.use_camera_embeddings else None
        self.level_embeddings = nn.Embedding(3, channels) if self.config.use_level_embeddings else None
        self.can_bus_embedding = None
        if self.config.use_can_bus_embedding:
            self.can_bus_embedding = nn.Sequential(
                nn.Linear(18, max(channels // 2, 1)),
                nn.ReLU(),
                nn.Linear(max(channels // 2, 1), channels),
                nn.ReLU(),
                nn.LayerNorm(channels)
            )

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'temporal': TemporalSelfAttention.from_config(self.config),
                'spatial': SpatialCrossAttention.from_config(self.config),
                'temporal_norm': nn.LayerNorm(channels),
                'spatial_norm': nn.LayerNorm(channels),
                'ffn_norm': nn.LayerNorm(channels),
                'dropout': nn.Dropout(self.config.encoder_dropout),
                'ffn': nn.Sequential(
                    nn.Linear(channels, self.config.ffn_dim),
                    nn.ReLU(),
                    nn.Dropout(self.config.encoder_dropout),
                    nn.Linear(self.config.ffn_dim, channels)
                )
            })
            for _ in range(self.config.num_encoder_layers)
        ])

    def forward(
        self,
        features: List[Tensor],
        camera_from_ego: Tensor,
        camera_intrinsics: Tensor,
        image_size: Tuple[int, int],
        previous_bev: Optional[Tensor] = None,
        previous_ego_to_global: Optional[Tensor] = None,
        current_ego_to_global: Optional[Tensor] = None,
        history_valid_mask: Optional[Tensor] = None,
        can_bus: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Return current BEV and the final layer's aligned temporal context.

        Parameters
        ----------
        features : List[Tensor]
            Three camera feature levels `[B, 6, C, H_level, W_level]`.
        camera_from_ego : Tensor
            Current reference ego to camera transforms `[B, 6, 4, 4]`.
        camera_intrinsics : Tensor
            Resized camera intrinsics `[B, 6, 3, 3]`.
        image_size : Tuple[int, int]
            Resized image height and width.
        previous_bev : Tensor, optional
            Previous ego-frame state `[B, C, H_bev, W_bev]`.
        previous_ego_to_global : Tensor, optional
            Previous ego-to-global poses `[B, 4, 4]`, required with history.
        current_ego_to_global : Tensor, optional
            Current ego-to-global poses `[B, 4, 4]`, required with history.
        history_valid_mask : Tensor, optional
            Boolean `[B]`; False resets an item at a scene boundary.

        can_bus : Tensor, optional
            Finite caller-prepared `[B, 18]` CAN-bus vector, required when its
            embedding is enabled and rejected otherwise. Official ordering is
            translation delta `[3]`, quaternion `[4]`, acceleration `[3]`, angular
            velocity `[3]`, velocity `[3]`, absolute yaw radians, yaw delta degrees.
            Translation/yaw deltas must reset at scene boundaries. Poses alone
            cannot supply acceleration and velocity; no signals are fabricated.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Current BEV and aligned context `[B, C, H_bev, W_bev]` in the
            current ego frame. Without history, context is the final layer's
            current-query map. Outputs retain the current graph.
        """
        if len(features) != 3 or any(feature.ndim != 5 for feature in features):
            raise ValueError("Expected three camera feature levels `[B, 6, C, H, W]`.")

        batch = features[0].shape[0]
        height, width = self.config.bev_shape
        query = self.queries.weight.unsqueeze(0).expand(batch, -1, -1)
        if self.can_bus_embedding is not None:
            if (
                can_bus is None
                or can_bus.shape != (batch, 18)
                or can_bus.device != query.device
                or not can_bus.is_floating_point()
                or not torch.isfinite(can_bus).all()
            ):
                raise ValueError("Enabled CAN-bus embedding requires finite `[B, 18]` signals on the model device.")

            query = query + self.can_bus_embedding(can_bus.to(query.dtype))[:, None]
        elif can_bus is not None:
            raise ValueError("CAN-bus signals supplied while their embedding is disabled.")

        embedded_features = []
        for level, feature in enumerate(features):
            if feature.shape[:3] != (batch, 6, self.config.model_dim):
                raise ValueError("Camera features must share `[B, 6, C]` with the configured width.")

            if self.camera_embeddings is not None:
                feature = feature + self.camera_embeddings.weight.to(feature.dtype)[None, :, :, None, None]

            if self.level_embeddings is not None:
                feature = feature + self.level_embeddings.weight[level].to(feature.dtype)[None, None, :, None, None]

            embedded_features.append(feature)

        position = (self.row_position.weight[:, None] + self.column_position.weight[None]).reshape(1, height * width, -1)
        for layer in self.layers:
            temporal, aligned = layer['temporal'](
                query=query,
                query_pos=position,
                previous_bev=previous_bev,
                previous_ego_to_global=previous_ego_to_global,
                current_ego_to_global=current_ego_to_global,
                history_valid_mask=history_valid_mask
            )
            query = layer['temporal_norm'](query + layer['dropout'](temporal))
            spatial = layer['spatial'](
                query=query + position,
                features=embedded_features,
                camera_from_ego=camera_from_ego,
                camera_intrinsics=camera_intrinsics,
                image_size=image_size
            )
            query = layer['spatial_norm'](query + layer['dropout'](spatial))
            query = layer['ffn_norm'](query + layer['dropout'](layer['ffn'](query)))

        return query.transpose(1, 2).reshape(batch, self.config.model_dim, height, width), aligned


class BEVFormer(nn.Module):
    """
    Extract shared camera features and encode one frame into temporal BEV.

    Parameters
    ----------
    config : ModelConfig, optional
        Persisted image and BEV encoder settings.
    initialize_backbone : bool
        False skips external backbone weights before loading a full checkpoint,
        allowing offline resume while preserving the recorded configuration.

    Notes
    -----
    The detector predicts the target v1 box encoding without velocity. Temporal
    state is explicit and never cached internally. Run historical calls under
    `torch.no_grad()` and pass their final state into the current-frame call.
    Reset state between scenes. Training/evaluation mode remains caller-owned;
    `no_grad` alone does not freeze backbone BatchNorm running statistics.

    .. References::
        Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu, Qiao Yu, and Jifeng Dai.
        [BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers](https://arxiv.org/abs/2203.17270).
        *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 47(3):2020-2036, 2024.
    """

    def __init__(self, config: Optional[ModelConfig] = None, initialize_backbone: bool = True) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.image_encoder = ImageEncoder(self.config, initialize_backbone=initialize_backbone)
        self.bev_encoder = BEVEncoder(self.config)
        self.detection_head = DetectionHead(self.config)

    def forward(
        self,
        images: Tensor,
        camera_from_ego: Tensor,
        camera_intrinsics: Tensor,
        previous_bev: Optional[Tensor] = None,
        previous_ego_to_global: Optional[Tensor] = None,
        current_ego_to_global: Optional[Tensor] = None,
        history_valid_mask: Optional[Tensor] = None,
        can_bus: Optional[Tensor] = None,
        only_bev: bool = False,
        detach_decoder_references: bool = True
    ) -> Tuple[Dict[str, Tensor], Tensor]:
        """
        Encode current images and return outputs plus explicit temporal state.

        Parameters
        ----------
        images : Tensor
            Normalized current images `[B, 6, 3, H, W]`.
        camera_from_ego : Tensor
            Current reference ego to camera transforms `[B, 6, 4, 4]`.
        camera_intrinsics : Tensor
            Resized intrinsics `[B, 6, 3, 3]`.
        previous_bev : Tensor, optional
            Previous ego-frame state `[B, C, H_bev, W_bev]`.
        previous_ego_to_global : Tensor, optional
            Previous ego-to-global poses `[B, 4, 4]`, required with history.
        current_ego_to_global : Tensor, optional
            Current ego-to-global poses `[B, 4, 4]`, required with history.
        history_valid_mask : Tensor, optional
            Boolean `[B]` history validity; False resets a scene item.

        can_bus : Tensor, optional
            Finite caller-prepared `[B, 18]` CAN-bus vector, required when its
            embedding is enabled and rejected otherwise. Official ordering is
            translation delta `[3]`, quaternion `[4]`, acceleration `[3]`, angular
            velocity `[3]`, velocity `[3]`, absolute yaw radians, yaw delta degrees.
            Translation/yaw deltas must reset at scene boundaries. Poses alone
            cannot supply acceleration and velocity; no signals are fabricated.

        only_bev : bool
            Skip the detection decoder for historical feature construction.
        detach_decoder_references : bool
            False retains decoder reference-coordinate derivatives for input
            attacks. Training and ordinary inference keep the default policy.

        Returns
        -------
        Tuple[Dict[str, Tensor], Tensor]
            Outputs containing `bev_features` and `aligned_previous_bev`, plus
            current state `[B, C, H_bev, W_bev]`. The aligned entry is fallback
            current-query context when history is absent. Unless `only_bev`
            is True, the dictionary also contains the detection head outputs.
            The state aliases `bev_features` and retains gradients for detection;
            history detaches on its next use.
        """
        features = self.image_encoder(images)
        current_bev, aligned = self.bev_encoder(
            features=features,
            camera_from_ego=camera_from_ego,
            camera_intrinsics=camera_intrinsics,
            image_size=tuple(images.shape[-2:]),
            previous_bev=previous_bev,
            previous_ego_to_global=previous_ego_to_global,
            current_ego_to_global=current_ego_to_global,
            history_valid_mask=history_valid_mask,
            can_bus=can_bus
        )
        outputs = {'bev_features': current_bev, 'aligned_previous_bev': aligned}
        if not only_bev:
            outputs.update(self.detection_head(current_bev, detach_references=detach_decoder_references))

        return outputs, current_bev
