from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .frames import _finite_tensor, relative_transform, transform_points

DEFAULT_BEV_RANGE = (-51.2, -51.2, 51.2, 51.2)


def _validate_grid(bev_shape: Tuple[int, int], bev_range: Tuple[float, ...]) -> None:
    if (len(bev_shape) != 2 or any(type(size) is not int or size <= 0 for size in bev_shape)):
        raise ValueError("BEV shape must contain positive integer height and width.")
    if (len(bev_range) != 4 or not torch.isfinite(torch.tensor(bev_range)).all()):
        raise ValueError("BEV range must be finite (xmin, ymin, xmax, ymax).")
    if bev_range[2] <= bev_range[0] or bev_range[3] <= bev_range[1]:
        raise ValueError("BEV range must have positive x and y extents.")


def bev_cell_centers(
    bev_shape: Tuple[int, int] = (100, 100),
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE,
    device: Optional[torch.device] = None
) -> Tensor:
    """
    Construct metric ego-frame xy centres for a BEV grid.

    Parameters
    ----------
    bev_shape : Tuple[int, int]
        Grid height (y rows) and width (x columns).
    bev_range : Tuple[float, ...]
        Outer grid edges (xmin, ymin, xmax, ymax), in ego-frame metres.
    device : torch.device, optional
        Output device; defaults to CPU.

    Returns
    -------
    Tensor
        FP32 xy coordinates `[H, W, 2]` in row-major order.
    """
    _validate_grid(bev_shape, bev_range)
    height, width = bev_shape
    xmin, ymin, xmax, ymax = bev_range
    x = xmin + (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * ((xmax - xmin) / width)
    y = ymin + (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * ((ymax - ymin) / height)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), dim=-1)


def metric_to_bev_indices(
    points_ego_xy: Tensor,
    bev_shape: Tuple[int, int] = (100, 100),
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE
) -> Tensor:
    """
    Convert ego-frame xy metres to fractional BEV column/row indices.

    Parameters
    ----------
    points_ego_xy : Tensor
        Finite ego-frame coordinates `[..., 2]`.
    bev_shape : Tuple[int, int]
        BEV height and width.
    bev_range : Tuple[float, ...]
        Outer grid edges (xmin, ymin, xmax, ymax) in metres.

    Returns
    -------
    Tensor
        FP32 `[..., 2]` indices ordered (column, row). Integers identify cell
        centres. Out-of-range points remain out of range, without clamping.
    """
    _validate_grid(bev_shape, bev_range)
    if (points_ego_xy.shape[-1:] != (2,) or not torch.isfinite(points_ego_xy).all()):
        raise ValueError("Ego xy points must be finite with shape `[..., 2]`.")

    with torch.autocast(device_type=points_ego_xy.device.type, enabled=False):
        points = points_ego_xy.float()
        origin = points.new_tensor(bev_range[:2])
        resolution = points.new_tensor(
            (
                (bev_range[2] - bev_range[0]) / bev_shape[1],
                (bev_range[3] - bev_range[1]) / bev_shape[0]
            )
        )
        return (points - origin) / resolution - 0.5


def bev_indices_to_metric(
    indices_xy: Tensor,
    bev_shape: Tuple[int, int] = (100, 100),
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE
) -> Tensor:
    """
    Convert fractional BEV column/row indices to ego-frame metres.

    Parameters
    ----------
    indices_xy : Tensor
        Finite `[..., 2]` indices in (column, row) order.
    bev_shape : Tuple[int, int]
        BEV height and width.
    bev_range : Tuple[float, ...]
        Outer grid edges (xmin, ymin, xmax, ymax) in metres.

    Returns
    -------
    Tensor
        FP32 metric ego-frame xy coordinates `[..., 2]`.
    """
    _validate_grid(bev_shape, bev_range)
    if indices_xy.shape[-1:] != (2,) or not torch.isfinite(indices_xy).all():
        raise ValueError("BEV indices must be finite with shape `[..., 2]`.")

    with torch.autocast(device_type=indices_xy.device.type, enabled=False):
        indices = indices_xy.float()
        resolution = indices.new_tensor(
            (
                (bev_range[2] - bev_range[0]) / bev_shape[1],
                (bev_range[3] - bev_range[1]) / bev_shape[0]
            )
        )
        return (indices + 0.5) * resolution + indices.new_tensor(bev_range[:2])


def bev_warp_grid(
    previous_ego_to_global: Tensor,
    current_ego_to_global: Tensor,
    bev_shape: Tuple[int, int] = (100, 100),
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE
) -> Tensor:
    """
    Build backward sampling coordinates for previous BEV -> current ego BEV.

    Parameters
    ----------
    previous_ego_to_global : Tensor
        Previous ego-to-global poses `[..., 4, 4]`.
    current_ego_to_global : Tensor
        Current ego-to-global poses, matching the previous pose shape.
    bev_shape : Tuple[int, int]
        Shared previous/current BEV height and width.
    bev_range : Tuple[float, ...]
        Shared metric edges (xmin, ymin, xmax, ymax).

    Returns
    -------
    Tensor
        FP32 `[..., H, W, 2]` `grid_sample` coordinates, `align_corners`=False.
        Each current cell at z=0 is mapped into previous ego; its previous xy
        position selects the source feature. This is a planar BEV approximation
        for poses with pitch/roll or vertical motion.
    """
    if previous_ego_to_global.shape != current_ego_to_global.shape:
        raise ValueError("Previous and current pose shapes must match.")

    _finite_tensor(current_ego_to_global, (4, 4), 'current_ego_to_global')
    if previous_ego_to_global.device != current_ego_to_global.device:
        raise ValueError("Previous and current ego poses must share a device.")

    with torch.autocast(device_type=current_ego_to_global.device.type, enabled=False):
        previous_from_current = relative_transform(
            current_ego_to_global,
            previous_ego_to_global
        )
        xy = bev_cell_centers(
            bev_shape,
            bev_range,
            current_ego_to_global.device
        )
        xyz = torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1).reshape(-1, 3)
        previous_xy = transform_points(xyz, previous_from_current)[..., :2]
        indices = metric_to_bev_indices(previous_xy, bev_shape, bev_range)
        size_xy = indices.new_tensor((bev_shape[1], bev_shape[0]))
        grid = 2 * (indices + 0.5) / size_xy - 1
        return grid.reshape(*previous_from_current.shape[:-2], *bev_shape, 2)


def warp_previous_bev(
    previous_bev: Tensor,
    previous_ego_to_global: Tensor,
    current_ego_to_global: Tensor,
    bev_range: Tuple[float, ...] = DEFAULT_BEV_RANGE
) -> Tensor:
    """
    Bilinearly align historical features to current ego, with zero padding.

    Parameters
    ----------
    previous_bev : Tensor
        Floating previous-ego BEV features `[B, C, H, W]`.
    previous_ego_to_global : Tensor
        Previous ego-to-global poses `[B, 4, 4]`.
    current_ego_to_global : Tensor
        Current ego-to-global poses `[B, 4, 4]`.
    bev_range : Tuple[float, ...]
        Shared outer metric edges (xmin, ymin, xmax, ymax).

    Returns
    -------
    Tensor
        Current-ego features with the input shape and dtype. Sampling runs in
        FP32 for portable `grid_sample` support; feature gradients are preserved.
        This function does not detach history or manage temporal state.
    """
    if previous_bev.ndim != 4 or not previous_bev.is_floating_point():
        raise ValueError("Previous BEV must be floating `[B, C, H, W]` features.")
    if previous_ego_to_global.shape != (previous_bev.shape[0], 4, 4):
        raise ValueError("Expected one `[4, 4]` previous pose per BEV batch item.")
    if previous_bev.device != previous_ego_to_global.device:
        raise ValueError("BEV features and ego poses must share a device.")

    grid = bev_warp_grid(
        previous_ego_to_global,
        current_ego_to_global,
        tuple(previous_bev.shape[-2:]),
        bev_range
    )
    with torch.autocast(device_type=previous_bev.device.type, enabled=False):
        warped = F.grid_sample(
            previous_bev.float(),
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

    return warped.to(previous_bev.dtype)
