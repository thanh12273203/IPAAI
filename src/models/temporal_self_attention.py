from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from .deformable_attention import MultiScaleDeformableAttention
from ..configs import ModelConfig
from ..utils.geometry import DEFAULT_BEV_RANGE, bev_cell_centers, bev_warp_grid, warp_previous_bev


class TemporalSelfAttention(nn.Module):
    """
    Align history and deformably fuse previous BEV with current BEV queries.

    Parameters
    ----------
    model_dim : int
        BEV channel width.
    num_heads : int
        Attention heads.
    num_points : int
        Sampling points per temporal source and head.
    bev_shape : Tuple[int, int]
        BEV rows and columns, shared by history and current queries.
    bev_range : Tuple[float, ...]
        Ego-frame xmin, ymin, xmax, ymax in meters.
    query_chunk_size : int, optional
        Maximum queries sampled together; None disables chunking.
    detach_history : bool
        Detach historical features before alignment by default. False is an
        explicit experimental alternative; historical construction should still
        use `no_grad` in the future trainer under the baseline policy.

    Notes
    -----
    Offsets and weights are predicted directly from concatenated aligned
    history and positioned current queries of width `2C`. Each temporal source
    normalizes its sampling weights independently; the two outputs are averaged.
    Positions condition attention but are never added to sampled values.
    The module owns no persistent state; callers reset history at scene changes.
    Residuals, normalization, and positional encodings remain caller-owned.
    """

    def __init__(
        self,
        model_dim: int = 128,
        num_heads: int = 8,
        num_points: int = 4,
        bev_shape: Tuple[int, int] = (100, 100),
        bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE,
        query_chunk_size: Optional[int] = 512,
        detach_history: bool = True
    ) -> None:
        super().__init__()
        if type(detach_history) is not bool:
            raise ValueError("`detach_history` must be Boolean.")

        centers = bev_cell_centers(bev_shape, bev_range)
        self.bev_shape = tuple(bev_shape)
        self.bev_range = tuple(bev_range)
        self.model_dim = model_dim
        self.detach_history = detach_history
        # Exact cell-center fractions avoid normalizing large metric coordinates.
        height, width = centers.shape[:2]
        yy, xx = torch.meshgrid(
            (torch.arange(height, dtype=torch.float32) + 0.5) / height,
            (torch.arange(width, dtype=torch.float32) + 0.5) / width,
            indexing='ij'
        )
        self.register_buffer('reference_points', torch.stack((xx, yy), dim=-1).reshape(-1, 2), persistent=False)
        self.attention = MultiScaleDeformableAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_levels=2,
            num_points=num_points,
            query_chunk_size=query_chunk_size,
            query_dim=2 * model_dim,
            level_normalization='separate_mean'
        )

    @classmethod
    def from_config(cls, config: ModelConfig) -> 'TemporalSelfAttention':
        """
        Construct attention from persisted model settings.

        Parameters
        ----------
        config : ModelConfig
            Shared dimensions, geometry, and attention settings.

        Returns
        -------
        TemporalSelfAttention
            Configured attention module.
        """
        return cls(
            model_dim=config.model_dim,
            num_heads=config.num_attention_heads,
            num_points=config.num_sampling_points,
            detach_history=config.detach_history,
            bev_shape=config.bev_shape,
            bev_range=config.bev_range,
            query_chunk_size=config.attention_chunk_size
        )

    def forward(
        self,
        query: Tensor,
        previous_bev: Optional[Tensor] = None,
        previous_ego_to_global: Optional[Tensor] = None,
        current_ego_to_global: Optional[Tensor] = None,
        history_valid_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """
        Align a historical BEV and return a temporal attention update.

        Parameters
        ----------
        query : Tensor
            Current row-major BEV queries `[B, H * W, C]`.
        previous_bev : Tensor, optional
            Historical feature map `[B, C, H, W]` in the previous ego frame.
        previous_ego_to_global : Tensor, optional
            Historical reference ego poses `[B, 4, 4]`, required with history.
        current_ego_to_global : Tensor, optional
            Current reference ego poses `[B, 4, 4]`, required with history.
        history_valid_mask : Tensor, optional
            Boolean `[B]`; False resets that batch item to current-query context.
            Defaults to True when history is supplied, otherwise False. Callers
            must mark scene changes or pass no history. No scene tokens are inferred.
        query_pos : Tensor, optional
            Position embeddings `[B, H * W, C]` or `[1, H * W, C]`. Added only
            to current queries for offset/logit prediction, never to values.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Update `[B, H * W, C]` and aligned context `[B, C, H, W]`, both in
            query dtype. Context equals current queries for missing history.
            Historical centers outside the previous BEV range are excluded from
            attention, while current context is always available. Poses and warp
            coordinates remain FP32 under autocast. No residual is added.
        """
        height, width = self.bev_shape
        if query.ndim != 3 or query.shape[1:] != (height * width, self.model_dim) or query.shape[0] < 1:
            raise ValueError("Expected current BEV queries `[B, H * W, C]` matching the configured grid.")
        if not query.is_floating_point() or not torch.isfinite(query).all():
            raise ValueError("Current BEV queries must be finite floating values.")

        batch = query.shape[0]
        if query_pos is not None:
            if query_pos.shape not in ((1, height * width, self.model_dim), tuple(query.shape)):
                raise ValueError("Positions must have shape `[1, H * W, C]` or `[B, H * W, C]`.")
            if query_pos.device != query.device or not query_pos.is_floating_point() or not torch.isfinite(query_pos).all():
                raise ValueError("Positions must be finite floating values on the query device.")

        if history_valid_mask is None:
            history_valid_mask = torch.full((batch,), previous_bev is not None, dtype=torch.bool, device=query.device)
        if history_valid_mask.shape != (batch,) or history_valid_mask.dtype != torch.bool or history_valid_mask.device != query.device:
            raise ValueError("History validity must be Boolean `[B]` on the query device.")
        if previous_bev is None and history_valid_mask.any():
            raise ValueError("Valid history requires `previous_bev`.")

        current = query.transpose(1, 2).reshape(batch, self.model_dim, height, width)
        aligned = current
        prior_valid = torch.ones(batch, height, width, dtype=torch.bool, device=query.device)
        if previous_bev is not None:
            if (
                previous_bev.shape != current.shape
                or previous_bev.device != query.device
                or not previous_bev.is_floating_point()
                or not torch.isfinite(previous_bev).all()
            ):
                raise ValueError("Previous BEV must be finite `[B, C, H, W]` on the query device.")

            for pose in (previous_ego_to_global, current_ego_to_global):
                if pose is None or pose.shape != (batch, 4, 4) or pose.device != query.device or not pose.is_floating_point():
                    raise ValueError("History requires previous/current poses `[B, 4, 4]` on the query device.")

            identity = torch.eye(4, dtype=torch.float32, device=query.device).expand(batch, 4, 4)
            previous_pose = torch.where(history_valid_mask[:, None, None], previous_ego_to_global.float(), identity)
            current_pose = torch.where(history_valid_mask[:, None, None], current_ego_to_global.float(), identity)
            historical = previous_bev.detach() if self.detach_history else previous_bev
            historical = torch.where(history_valid_mask[:, None, None, None], historical, 0)
            warped = warp_previous_bev(historical, previous_pose, current_pose, self.bev_range)
            grid = bev_warp_grid(previous_pose, current_pose, self.bev_shape, self.bev_range)
            in_bounds = ((grid >= -1) & (grid <= 1)).all(dim=-1)
            warped = warped.masked_fill(~in_bounds[:, None], 0)
            prior_valid = in_bounds | ~history_valid_mask[:, None, None]
            aligned = torch.where(history_valid_mask[:, None, None, None], warped.to(query.dtype), current)

        aligned_tokens = aligned.flatten(2).transpose(1, 2)
        positioned = query if query_pos is None else query + query_pos
        conditioned = torch.cat((aligned_tokens, positioned), dim=-1)
        references = self.reference_points[None, :, None].expand(batch, -1, 2, -1)
        validity = torch.stack((prior_valid.flatten(1), torch.ones_like(prior_valid.flatten(1))), dim=-1)
        update = self.attention(
            query=conditioned,
            reference_points=references,
            features=[aligned, current],
            reference_valid_mask=validity
        )
        return update.to(query.dtype), aligned
