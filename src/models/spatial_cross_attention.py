from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from .deformable_attention import MultiScaleDeformableAttention
from ..configs import ModelConfig
from ..utils.geometry import DEFAULT_BEV_RANGE, bev_reference_points, project_ego_points


class SpatialCrossAttention(nn.Module):
    """
    Sample projected BEV pillars from hit camera views and average their updates.

    Parameters
    ----------
    model_dim : int
        Shared query and image feature width.
    num_heads : int
        Deformable attention heads.
    num_levels : int
        Number of image feature scales.
    num_points : int
        Total sampling points per scale/head, divisible by `num_heights`.
        Point index cycles through heights; default eight means two per height.
    num_heights : int
        Pillar reference heights; default four.
    bev_shape : Tuple[int, int]
        BEV rows and columns; flattened queries are row-major.
    bev_range : Tuple[float, ...]
        Ego-frame metric xmin, ymin, xmax, ymax.
    height_range : Tuple[float, float]
        Ego-frame reference height bounds; references use bin centers.
    query_chunk_size : int, optional
        Maximum hit queries sampled together; None disables chunking.

    Notes
    -----
    Points cycle through pillar heights within each image scale, matching the
    reference sampling layout and radial initialization. Weights normalize over
    scales and total points; invalid heights are then zeroed without reallocating
    their weights. This explicit visibility mask is a retained safety difference
    from the reference. The final update averages hit cameras.
    Residual addition, positional encodings, and normalization belong to the
    caller. Non-visible queries receive an exact zero update.
    """

    def __init__(
        self,
        model_dim: int = 128,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 8,
        num_heights: int = 4,
        bev_shape: Tuple[int, int] = (100, 100),
        bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE,
        height_range: Tuple[float, float] = (-5.0, 3.0),
        query_chunk_size: Optional[int] = 512
    ) -> None:
        super().__init__()
        if type(num_levels) is not int or num_levels < 1:
            raise ValueError("`num_levels` must be a positive integer.")

        if type(num_points) is not int or num_points < 1 or type(num_heights) is not int or num_heights < 1 or num_points % num_heights:
            raise ValueError("`num_points` must be positive and divisible by positive `num_heights`.")

        self.num_points = num_points
        points = bev_reference_points(bev_shape, bev_range, height_range, num_heights)
        self.model_dim = model_dim
        self.num_levels = num_levels
        self.num_heights = num_heights
        self.bev_shape = tuple(bev_shape)
        self.register_buffer('reference_points', points, persistent=False)
        self.attention = MultiScaleDeformableAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            query_chunk_size=query_chunk_size
        )

    @classmethod
    def from_config(cls, config: ModelConfig) -> 'SpatialCrossAttention':
        """
        Construct attention from persisted model settings.

        Parameters
        ----------
        config : ModelConfig
            Shared dimensions, geometry, and attention settings.

        Returns
        -------
        SpatialCrossAttention
            Configured attention module.
        """
        return cls(
            model_dim=config.model_dim,
            num_heads=config.num_attention_heads,
            num_points=config.num_spatial_sampling_points,
            num_levels=3,
            num_heights=config.num_reference_heights,
            height_range=config.reference_height_range,
            bev_shape=config.bev_shape,
            bev_range=config.bev_range,
            query_chunk_size=config.attention_chunk_size
        )

    def forward(
        self,
        query: Tensor,
        features: List[Tensor],
        camera_from_ego: Tensor,
        camera_intrinsics: Tensor,
        image_size: Tuple[int, int],
        reference_points: Optional[Tensor] = None,
        feature_valid_masks: Optional[List[Tensor]] = None
    ) -> Tensor:
        """
        Project ego-frame pillars and aggregate calibrated multi-camera features.

        Parameters
        ----------
        query : Tensor
            BEV queries `[B, Q, C]`, optionally including position embeddings.
        features : List[Tensor]
            FPN levels `[B, N_camera, C, H_level, W_level]` in calibration order.
        camera_from_ego : Tensor
            Capture-time reference-ego to camera transforms `[B, N_camera, 4, 4]`.
        camera_intrinsics : Tensor
            Resized image intrinsics `[B, N_camera, 3, 3]`.
        image_size : Tuple[int, int]
            Resized image height and width, matching intrinsics.
        reference_points : Tensor, optional
            Override ego-frame pillar coordinates `[Q, D, 3]`; otherwise use
            configured BEV cell centers and heights. Shared across the batch.
        feature_valid_masks : List[Tensor], optional
            Per-level Boolean masks `[B, N_camera, H_level, W_level]`; True is valid.

        Returns
        -------
        Tensor
            Attention update `[B, Q, C]` in query dtype. Projection, camera
            accumulation, and division remain FP32 under autocast. No residual
            is added. Queries and every feature level must be finite.
        """
        if query.ndim != 3 or query.shape[-1] != self.model_dim or query.shape[0] < 1:
            raise ValueError("Expected BEV queries `[B, Q, C]` matching `model_dim`.")
        if len(features) != self.num_levels or not features or features[0].ndim != 5:
            raise ValueError("Expected FPN levels `[B, N_camera, C, H, W]`.")

        batch, queries, _ = query.shape
        cameras = features[0].shape[1]
        if cameras < 1 or camera_from_ego.shape != (batch, cameras, 4, 4) or camera_intrinsics.shape != (batch, cameras, 3, 3):
            raise ValueError("Camera calibration must match the feature batch and camera count.")
        if feature_valid_masks is not None and len(feature_valid_masks) != self.num_levels:
            raise ValueError("Expected one validity mask per image feature level.")

        for level, feature in enumerate(features):
            if feature.ndim != 5 or feature.shape[:3] != (batch, cameras, self.model_dim) or min(feature.shape[-2:]) < 1:
                raise ValueError("FPN levels must share `[B, N_camera, C]` with positive spatial dimensions.")
            if feature_valid_masks is not None:
                mask = feature_valid_masks[level]
                if mask.shape != (batch, cameras, *feature.shape[-2:]) or mask.dtype != torch.bool or mask.device != query.device:
                    raise ValueError("Feature masks must be Boolean `[B, N_camera, H, W]` on the query device.")

        points = self.reference_points if reference_points is None else reference_points
        if points.shape != (queries, self.num_heights, 3):
            raise ValueError("Reference pillars must have shape `[Q, num_heights, 3]` matching queries.")

        for tensor in [query, points, camera_from_ego, camera_intrinsics, *features]:
            if tensor.device != query.device or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError("Queries, features, and calibration must be finite floating tensors on one device.")

        projection = project_ego_points(points, camera_from_ego, camera_intrinsics, image_size)
        references = (projection['grid'] + 1) / 2
        visibility = projection['valid_mask']
        updates = []
        for item in range(batch):
            accumulated = query[item].float() * 0
            counts = query.new_zeros(queries, dtype=torch.float32)
            for camera in range(cameras):
                indices = visibility[item, camera].any(dim=-1).nonzero(as_tuple=True)[0]
                if indices.numel() == 0:
                    continue

                camera_features = [feature[item:item + 1, camera] for feature in features]
                masks = None if feature_valid_masks is None else [mask[item:item + 1, camera] for mask in feature_valid_masks]
                anchors = torch.arange(self.num_points, device=query.device) % self.num_heights
                reference = references[item, camera, indices][:, anchors, :]
                reference = reference[:, None].expand(-1, self.num_levels, -1, -1)
                valid = visibility[item, camera, indices][:, anchors]
                valid = valid[:, None].expand(-1, self.num_levels, -1)
                update = self.attention(
                    query=query[item:item + 1, indices],
                    reference_points=reference[None],
                    features=camera_features,
                    reference_valid_mask=valid.any(dim=-1)[None],
                    sampling_valid_mask=valid[None],
                    feature_valid_masks=masks
                )
                accumulated = accumulated.index_add(0, indices, update[0].float())
                counts = counts.index_add(0, indices, torch.ones_like(indices, dtype=torch.float32))

            updates.append(accumulated / counts.clamp_min(1).unsqueeze(-1))

        return torch.stack(updates).to(query.dtype)
