import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"`{name}` must be a positive integer.")


def _sample_levels(values: List[Tensor], locations: Tensor, weights: Tensor) -> Tensor:
    batch, queries, heads, levels, points = weights.shape
    channels = values[0].shape[2]
    result = locations.new_zeros(batch, heads, channels, queries)
    for level in range(levels):
        height, width = values[level].shape[-2:]
        grid = locations[:, :, :, level].permute(0, 2, 1, 3, 4).reshape(batch * heads, queries, points, 2)
        sampled = F.grid_sample(
            values[level].reshape(batch * heads, channels, height, width),
            grid * 2 - 1,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        sampled = sampled.reshape(batch, heads, channels, queries, points)
        level_weights = weights[:, :, :, level].permute(0, 2, 1, 3).unsqueeze(2)
        result = result + (sampled * level_weights).sum(dim=-1)

    return result.permute(0, 3, 1, 2).reshape(batch, queries, heads * channels)


def multi_scale_deformable_sample(
    values: List[Tensor],
    sampling_locations: Tensor,
    attention_weights: Tensor,
    query_chunk_size: Optional[int] = 512
) -> Tensor:
    """
    Bilinearly sample and combine projected multi-head feature maps in FP32.

    Parameters
    ----------
    values : List[Tensor]
        Per-level projected values `[B, M, D, H_level, W_level]`. The spatial
        axes may differ between levels; heads and channels must agree.
    sampling_locations : Tensor
        Normalized xy locations `[B, Q, M, L, P, 2]`. Feature-pixel center
        `(x, y)` is represented by `[(x + 0.5) / W, (y + 0.5) / H]`.
        Locations outside `[0, 1]` use zero padding, including bilinear
        interpolation with zeros at image boundaries. Locations are not clipped.
    attention_weights : Tensor
        Finite weights `[B, Q, M, L, P]`, normally normalized across `L * P`.
        This numerical primitive does not normalize or apply validity masks.
    query_chunk_size : int, optional
        Maximum queries sampled together; None disables chunking.

    Returns
    -------
    Tensor
        FP32 aggregate `[B, Q, M * D]`. Coordinates, values, and accumulation
        use FP32 even under autocast, preserving gradients through casts.
    """
    if query_chunk_size is not None:
        _positive_integer(query_chunk_size, 'query_chunk_size')

    if not values or attention_weights.ndim != 5:
        raise ValueError("Expected feature levels and weights `[B, Q, M, L, P]`.")

    batch, queries, heads, levels, points = attention_weights.shape
    if min(batch, heads, levels, points) < 1 or len(values) != levels:
        raise ValueError("Invalid batch, head, level, or sampling-point count.")
    if sampling_locations.shape != (*attention_weights.shape, 2):
        raise ValueError("Locations must have shape `[B, Q, M, L, P, 2]` matching weights.")
    if values[0].ndim != 5:
        raise ValueError("Values must have shape `[B, M, D, H, W]`.")

    channels = values[0].shape[2]
    for value in values:
        if value.ndim != 5 or value.shape[:3] != (batch, heads, channels) or min(value.shape) < 1:
            raise ValueError("Feature levels must agree on `[B, M, D]` and have positive dimensions.")

    for tensor in [*values, sampling_locations, attention_weights]:
        if tensor.device != sampling_locations.device or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("Sampling inputs must be finite floating tensors on one device.")

    with torch.autocast(device_type=sampling_locations.device.type, enabled=False):
        projected = [value.float().contiguous() for value in values]
        locations, weights = sampling_locations.float(), attention_weights.float()
        if queries == 0:
            zero = sum(value.sum() * 0 for value in projected) + locations.sum() * 0 + weights.sum() * 0
            return locations.new_empty(batch, 0, heads * channels) + zero

        chunk_size = query_chunk_size or queries
        chunks = [
            _sample_levels(projected, locations[:, start:start + chunk_size], weights[:, start:start + chunk_size])
            for start in range(0, queries, chunk_size)
        ]
        return torch.cat(chunks, dim=1)


class MultiScaleDeformableAttention(nn.Module):
    """
    Query-predicted multi-scale deformable attention using ordinary PyTorch.

    Parameters
    ----------
    model_dim : int
        Value/output width, divisible by `num_heads`.
    num_heads : int
        Number of attention heads.
    num_levels : int
        Number of feature scales.
    num_points : int
        Learned sampling points per head and scale.
    query_chunk_size : int, optional
        Maximum queries whose offsets, weights, and samples are materialized
        together. None disables chunking. Backward still retains necessary
        activations across chunks; chunking does not bound total graph memory.
    query_dim : int, optional
        Offset/logit predictor input width; defaults to `model_dim`.
    level_normalization : str
        `joint` normalizes over all levels/points. `separate_mean` normalizes
        points separately in each level and averages level outputs, retaining
        the fixed divisor even for masked levels. Used for temporal sources.

    Notes
    -----
    Implements the multi-scale aggregation in Deformable DETR equation (3),
    with radial offset initialization and uniform initial attention weights.
    Value/offset/logit projections, coordinate construction, bilinear sampling,
    and accumulation remain FP32. The output projection may use autocast.
    No residual, normalization, dropout, positional encoding, camera pooling,
    BEV-height aggregation, or temporal state is included here.

    .. References::
    Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, and Jifeng Dai.
    [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159).
    *arXiv preprint arXiv:2010.04159*, 2020.
    """

    def __init__(
        self,
        model_dim: int = 128,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
        query_chunk_size: Optional[int] = 512,
        query_dim: Optional[int] = None,
        level_normalization: str = 'joint'
    ) -> None:
        super().__init__()
        for name, value in (('model_dim', model_dim), ('num_heads', num_heads), ('num_levels', num_levels), ('num_points', num_points)):
            _positive_integer(value, name)

        if model_dim % num_heads:
            raise ValueError("`model_dim` must be divisible by `num_heads`.")
        if query_chunk_size is not None:
            _positive_integer(query_chunk_size, 'query_chunk_size')

        query_dim = model_dim if query_dim is None else query_dim
        _positive_integer(query_dim, 'query_dim')
        if level_normalization not in ('joint', 'separate_mean'):
            raise ValueError("Unsupported level normalization.")

        self.query_dim = query_dim
        self.level_normalization = level_normalization
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.query_chunk_size = query_chunk_size
        self.value_proj = nn.Linear(model_dim, model_dim)
        self.output_proj = nn.Linear(model_dim, model_dim)
        self.sampling_offsets = nn.Linear(query_dim, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(query_dim, num_heads * num_levels * num_points)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for projection in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)

        nn.init.zeros_(self.sampling_offsets.weight)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        with torch.no_grad():
            angles = torch.arange(self.num_heads, dtype=torch.float32) * (2 * math.pi / self.num_heads)
            directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
            directions = directions / directions.abs().amax(dim=-1, keepdim=True)
            radii = torch.arange(1, self.num_points + 1, dtype=torch.float32)
            offsets = directions[:, None, None, :] * radii[None, None, :, None]
            offsets = offsets.expand(self.num_heads, self.num_levels, self.num_points, 2)
            self.sampling_offsets.bias.copy_(offsets.reshape(-1))

    def forward(
        self,
        query: Tensor,
        reference_points: Tensor,
        features: List[Tensor],
        reference_valid_mask: Optional[Tensor] = None,
        feature_valid_masks: Optional[List[Tensor]] = None,
        sampling_valid_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Aggregate image features around reference points or boxes.

        Parameters
        ----------
        query : Tensor
            Query content, including any caller-supplied position embedding,
            shaped `[B, Q, query_dim]`.
        reference_points : Tensor
            Normalized xy `[B, Q, L, 2]`, per-point xy `[B, Q, L, P, 2]`,
            or xywh `[B, Q, L, 4]`, relative to
            each complete feature map, including padding. Point offsets are
            measured in feature pixels and divided by `[W, H]`. Box offsets
            are scaled by half the reference wh divided by `num_points`.
            Without an explicit validity mask, centers outside `[0, 1]` are
            invalid. Box widths/heights must be positive. Non-finite inputs
            are rejected, even when masked.
        features : List[Tensor]
            Feature pyramid with each level shaped `[B, C, H_level, W_level]`.
            Camera or temporal axes must be handled explicitly by the caller.
        reference_valid_mask : Tensor, optional
            Boolean `[B, Q, L]`; True permits that query/level reference.
            When supplied, this mask is authoritative instead of the default
            normalized-center bounds check. This preserves camera visibility
            for half-pixel-adjusted coordinates slightly beyond `[0, 1]`.
            Invalid references receive zero attention weight; weights normalize
            according to `level_normalization`. Separate normalization leaves
            masked levels at zero without redistributing their share.
            All-invalid queries return exactly zero, including output bias.
        feature_valid_masks : List[Tensor], optional
            Boolean `[B, H_level, W_level]` masks; True means a valid value.
            Invalid values are zeroed after value projection. Attention is not
            renormalized by sampled pixel validity or displaced sample bounds.

        sampling_valid_mask : Tensor, optional
            Boolean `[B, Q, L, P]`. Zero invalid samples after softmax without
            renormalization, preserving their share of the sampling budget.

        Returns
        -------
        Tensor
            Attention update `[B, Q, C]`. Output projection follows the active
            autocast policy. Projection grids from geometry use `[-1, 1]`;
            convert them with `(grid + 1) / 2` and pass their visibility mask.
            Zero-padded bilinear sampling handles boundary coordinates.
        """
        if query.ndim != 3 or query.shape[-1] != self.query_dim or query.shape[0] < 1:
            raise ValueError("Expected query `[B, Q, query_dim]`.")

        batch, queries, _ = query.shape
        point_references = reference_points.ndim == 5
        valid_shape = reference_points.shape == (batch, queries, self.num_levels, self.num_points, 2) if point_references else (
            reference_points.ndim == 4 and reference_points.shape[:3] == (batch, queries, self.num_levels) and reference_points.shape[-1] in (2, 4)
        )
        if not valid_shape:
            raise ValueError("Expected references `[B, Q, L, 2]`, `[B, Q, L, 4]`, or `[B, Q, L, P, 2]`.")
        if len(features) != self.num_levels:
            raise ValueError("Feature-level count must equal `num_levels`.")
        if feature_valid_masks is not None and len(feature_valid_masks) != self.num_levels:
            raise ValueError("Expected one feature validity mask per level.")

        for level, feature in enumerate(features):
            if feature.ndim != 4 or feature.shape[:2] != (batch, self.model_dim) or min(feature.shape[-2:]) < 1:
                raise ValueError("Expected feature levels `[B, C, H, W]` matching the query batch and width.")

            if feature_valid_masks is not None:
                mask = feature_valid_masks[level]
                if mask.shape != (batch, *feature.shape[-2:]) or mask.dtype != torch.bool or mask.device != query.device:
                    raise ValueError("Feature validity masks must be Boolean `[B, H, W]` on the query device.")

        for tensor in [query, reference_points, *features]:
            if tensor.device != query.device or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError("Queries, references, and features must be finite floating tensors on one device.")

        if reference_valid_mask is not None:
            if (
                reference_valid_mask.shape != (batch, queries, self.num_levels)
                or reference_valid_mask.dtype != torch.bool
                or reference_valid_mask.device != query.device
            ):
                raise ValueError("Reference validity must be Boolean `[B, Q, L]` on the query device.")

        if reference_points.shape[-1] == 4 and (reference_points[..., 2:] <= 0).any():
            raise ValueError("Reference box widths and heights must be positive.")
        if queries == 0:
            return self.output_proj(query[..., :1].expand(batch, 0, self.model_dim))

        if sampling_valid_mask is not None:
            if (
                sampling_valid_mask.shape != (batch, queries, self.num_levels, self.num_points)
                or sampling_valid_mask.dtype != torch.bool
                or sampling_valid_mask.device != query.device
            ):
                raise ValueError("Sampling validity must be Boolean `[B, Q, L, P]` on the query device.")

        references = reference_points.float()
        valid = ((references[..., :2] >= 0) & (references[..., :2] <= 1)).all(dim=-1)
        if point_references:
            valid = valid.any(dim=-1)

        if reference_valid_mask is not None:
            valid = reference_valid_mask

        projected = []
        projection_cache = {}
        for level, feature in enumerate(features):
            mask_identity = None if feature_valid_masks is None else id(feature_valid_masks[level])
            cache_key = (id(feature), mask_identity)
            if cache_key in projection_cache:
                projected.append(projection_cache[cache_key])
                continue

            # Large finite image features can overflow this projection in FP16.
            # Casting after the linear operation cannot recover lost values.
            with torch.autocast(device_type=feature.device.type, enabled=False):
                value = self.value_proj(feature.permute(0, 2, 3, 1).float())

            if feature_valid_masks is not None:
                value = value.masked_fill(~feature_valid_masks[level][..., None], 0)

            value = value.reshape(batch, *feature.shape[-2:], self.num_heads, self.model_dim // self.num_heads)
            projection_cache[cache_key] = value.permute(0, 3, 4, 1, 2).float().contiguous()
            projected.append(projection_cache[cache_key])

        normalizer = query.new_tensor([(level.shape[-1], level.shape[-2]) for level in features], dtype=torch.float32)
        chunk_size = self.query_chunk_size or queries
        outputs = []
        for start in range(0, queries, chunk_size):
            stop = start + chunk_size
            with torch.autocast(device_type=query.device.type, enabled=False):
                content = query[:, start:stop].float()
                offsets = F.linear(content, self.sampling_offsets.weight.float(), self.sampling_offsets.bias.float())
                offsets = offsets.reshape(batch, -1, self.num_heads, self.num_levels, self.num_points, 2)
                logits = F.linear(content, self.attention_weights.weight.float(), self.attention_weights.bias.float())
                logits = logits.reshape(batch, -1, self.num_heads, self.num_levels, self.num_points)
                allowed = valid[:, start:stop, None, :, None].expand_as(logits)
                logits = logits.masked_fill(~allowed, -torch.inf)
                has_reference = valid[:, start:stop].any(dim=-1)
                if self.level_normalization == 'joint':
                    logits = torch.where(has_reference[:, :, None, None, None], logits, 0)
                    weights = logits.flatten(-2).softmax(dim=-1).reshape_as(logits)
                else:
                    logits = torch.where(allowed, logits, 0)
                    weights = logits.softmax(dim=-1) / self.num_levels

                weights = weights.masked_fill(~allowed, 0)
                if sampling_valid_mask is not None:
                    weights = weights.masked_fill(~sampling_valid_mask[:, start:stop, None], 0)

                reference = references[:, start:stop, None] if point_references else references[:, start:stop, None, :, None]
                reference = torch.where(valid[:, start:stop, None, :, None, None], reference, 0)
                if references.shape[-1] == 2:
                    locations = reference + offsets / normalizer[None, None, None, :, None]
                else:
                    locations = reference[..., :2] + offsets * reference[..., 2:] / (2 * self.num_points)

                aggregate = _sample_levels(projected, locations, weights)

            output = self.output_proj(aggregate)
            outputs.append(output.masked_fill(~has_reference[..., None], 0))

        return torch.cat(outputs, dim=1)
