from math import isfinite
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from .bev import DEFAULT_BEV_RANGE, bev_cell_centers
from .frames import _finite_tensor, transform_points


def bev_reference_points(
    bev_shape: Tuple[int, int] = (100, 100),
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE,
    height_range: Tuple[float, float] = (-5.0, 3.0),
    num_heights: int = 4,
    device: Optional[torch.device] = None
) -> Tensor:
    """
    Build metric ego-frame pillars at BEV cell and height-bin centres.

    Parameters
    ----------
    bev_shape : Tuple[int, int]
        Height and width of the BEV grid.
    bev_range : Tuple[float, ...]
        Outer xy edges (xmin, ymin, xmax, ymax) in ego metres.
    height_range : Tuple[float, float]
        Lower and upper height-bin edges in ego metres.
    num_heights : int
        Number of equally spaced height-bin centres; default heights are
        -4, -2, 0, 2 metres for the default `[-5, 3]` interval.
    device : torch.device, optional
        Output device; defaults to CPU.

    Returns
    -------
    Tensor
        FP32 ego xyz reference points `[H * W, num_heights, 3]`.
        Query flattening is row-major (x/column changes fastest).
    """
    if type(num_heights) is not int or num_heights <= 0:
        raise ValueError("num_heights must be a positive integer.")

    if (
        len(height_range) != 2
        or not all(isfinite(value) for value in height_range)
        or height_range[1] <= height_range[0]
    ):
        raise ValueError("Height range must contain increasing finite edges.")

    xy = bev_cell_centers(bev_shape, bev_range, device).reshape(-1, 2)
    heights = height_range[0] + (
        torch.arange(
            num_heights,
            device=device,
            dtype=torch.float32
        ) + 0.5
    ) * ((height_range[1] - height_range[0]) / num_heights)
    return torch.cat(
        (
                xy[:, None, :].expand(-1, num_heights, -1),
                heights[None, :, None].expand(xy.shape[0], -1, -1)
            ),
        dim=-1
    )


def project_ego_points(
    points_ego: Tensor,
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    image_size: Tuple[int, int],
    min_depth: float = 1e-5
) -> Dict[str, Tensor]:
    """
    Project shared ego points through calibrated cameras with visibility masks.

    Parameters
    ----------
    points_ego : Tensor
        Shared metric reference points `[N, 3]` or pillars `[Q, D, 3]`.
    camera_from_ego : Tensor
        Reference-ego-to-camera transforms `[..., 4, 4]`, usually `[T, C, 4, 4]`.
    intrinsics : Tensor
        Resized pixel intrinsics `[..., 3, 3]` with matching transform axes.
    image_size : Tuple[int, int]
        Resized image height and width.
    min_depth : float
        Positive camera-z threshold in metres, excluding near-zero division.

    Returns
    -------
    Dict[str, Tensor]
        `pixels` and `grid` are FP32 `[..., N, 2]` or `[..., Q, D, 2]`; `depth`
        and Boolean `valid_mask` omit the last coordinate axis. Validity
        requires z > `min_depth` and 0 <= u < W, 0 <= v < H. Grid coordinates
        use 2 * (pixel + 0.5) / size - 1 (`align_corners`=False); invalid entries
        use finite sentinel 2. Invalid pixels are zeroed; retain the mask when
        plotting or aggregating. For pillars, `hit_mask` reduces the height
        axis to `[..., Q]`, identifying each query's hit cameras. For `[N, 3]`
        points it equals `valid_mask`. No occlusion test is made.
    """
    if points_ego.ndim not in (2, 3) or points_ego.shape[-1] != 3:
        raise ValueError("Points must have shape `[N, 3]` or `[Q, D, 3]`.")
    if (len(image_size) != 2 or any(type(value) is not int or value <= 0 for value in image_size)):
        raise ValueError("Image size must contain positive integer height and width.")
    if not isfinite(min_depth) or min_depth <= 0:
        raise ValueError("min_depth must be finite and positive.")

    _finite_tensor(intrinsics, (3, 3), 'intrinsics')
    if intrinsics.shape[:-2] != camera_from_ego.shape[:-2]:
        raise ValueError("Camera and intrinsic batch dimensions must match.")
    if intrinsics.device != points_ego.device:
        raise ValueError("Intrinsics and ego points must share a device.")

    if not torch.allclose(
        intrinsics.float()[..., 2, :],
        intrinsics.new_tensor(
            [0, 0, 1],
            dtype=torch.float32
        ).expand_as(
            intrinsics[..., 2, :]
        )
    ):
        raise ValueError("Expected intrinsic bottom row `[0, 0, 1]`.")

    with torch.autocast(device_type=points_ego.device.type, enabled=False):
        camera_points = transform_points(points_ego.reshape(-1, 3), camera_from_ego)
        depth = camera_points[..., 2]
        homogeneous = camera_points @ intrinsics.float().transpose(-1, -2)
        pixels = homogeneous[..., :2] / depth.clamp_min(min_depth).unsqueeze(-1)
        height, width = image_size
        valid = (
            (depth > min_depth)
            & torch.isfinite(pixels).all(dim=-1)
            & (pixels[..., 0] >= 0)
            & (pixels[..., 0] < width)
            & (pixels[..., 1] >= 0)
            & (pixels[..., 1] < height)
        )
        pixels = torch.where(valid[..., None], pixels, torch.zeros_like(pixels))
        grid = 2 * (pixels + 0.5) / pixels.new_tensor((width, height)) - 1
        grid = torch.where(valid[..., None], grid, torch.full_like(grid, 2))
        output_shape = camera_from_ego.shape[:-2] + points_ego.shape[:-1]
        valid = valid.reshape(output_shape)

    return {
        'pixels': pixels.reshape(*output_shape, 2),
        'grid': grid.reshape(*output_shape, 2),
        'depth': depth.reshape(output_shape),
        'valid_mask': valid,
        'hit_mask': valid.any(dim=-1) if points_ego.ndim == 3 else valid
    }
