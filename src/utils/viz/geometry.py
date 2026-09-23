from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import torch
from torch import Tensor


def plot_camera_reference_points(
    images: Tensor,
    pixels: Tensor,
    valid_mask: Tensor,
    camera_names: Optional[Sequence[str]] = None
) -> Figure:
    """
    Overlay valid projected reference points on camera RGB images.

    Parameters
    ----------
    images : Tensor
        Display RGB images `[C, 3, H, W]`, uint8 or floating `[0, 1]`. Undo
        normalization before calling; geometry uses these image dimensions.
    pixels : Tensor
        Projected pixel coordinates `[C, ..., 2]`.
    valid_mask : Tensor
        Projection validity `[C, ...]`; invalid entries are never drawn.
    camera_names : Sequence[str], optional
        Optional labels in the same order as the cameras.

    Returns
    -------
    Figure
        Matplotlib figure with at most three cameras per row. No files are
        written and plt.show is not called.
    """
    if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0:
        raise ValueError("Display images must have shape `[C, 3, H, W]`.")
    if pixels.shape != valid_mask.shape + (2,) or pixels.shape[0] != images.shape[0]:
        raise ValueError("Projected pixels and masks must match the camera images.")
    if valid_mask.dtype != torch.bool:
        raise ValueError("Projection mask must be Boolean.")
    if camera_names is not None and len(camera_names) != images.shape[0]:
        raise ValueError("Expected one name per camera.")

    if images.dtype != torch.uint8:
        if not images.is_floating_point() or not torch.isfinite(images).all():
            raise ValueError("Display RGB values must be uint8 or finite floats in `[0, 1]`.")
        if (images < 0).any() or (images > 1).any():
            raise ValueError("Undo image normalization before plotting.")

    cameras = images.shape[0]
    columns = min(cameras, 3)
    rows = (cameras + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(6 * columns, 4 * rows),
        squeeze=False
    )
    for index, axis in enumerate(axes.flat):
        if index >= cameras:
            axis.set_visible(False)
            continue

        axis.imshow(images[index].detach().cpu().permute(1, 2, 0).numpy())
        points = (pixels[index][valid_mask[index]].detach().float().cpu().numpy())
        axis.scatter(points[:, 0], points[:, 1], s=2, c='lime', alpha=0.5)
        axis.set_title(camera_names[index] if camera_names else f"Camera {index}")
        axis.set_xlim(-0.5, images.shape[-1] - 0.5)
        axis.set_ylim(images.shape[-2] - 0.5, -0.5)
        axis.set_axis_off()

    figure.tight_layout()
    return figure


def plot_bev_alignment(
    previous_bev: Tensor,
    aligned_bev: Tensor,
    bev_range: Tuple[float, ...] = (-51.2, -51.2, 51.2, 51.2)
) -> Figure:
    """
    Compare historical BEV features before and after ego-motion compensation.

    Parameters
    ----------
    previous_bev : Tensor
        Previous-ego feature map `[C, H, W]` for one sample.
    aligned_bev : Tensor
        Same-shaped feature map warped into current ego.
    bev_range : Tuple[float, ...]
        Metric outer edges (xmin, ymin, xmax, ymax).

    Returns
    -------
    Figure
        Side-by-side channel-L2 magnitudes with shared color scale and metric
        axes. No file is written. This is a diagnostic, not temporal attention.
    """
    if previous_bev.ndim != 3 or previous_bev.shape != aligned_bev.shape:
        raise ValueError("BEV features must have matching `[C, H, W]` shapes.")

    values = [
        tensor.detach().float().norm(dim=0).cpu().numpy()
        for tensor in (previous_bev, aligned_bev)
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    extent = (bev_range[0], bev_range[2], bev_range[1], bev_range[3])
    maximum = max(float(value.max()) for value in values)
    for axis, value, title in zip(axes, values, ('Previous ego', 'Aligned to current ego')):
        axis.imshow(value, origin='lower', extent=extent, vmin=0, vmax=maximum)
        axis.set_title(title)
        axis.set_xlabel('Ego x (m)')
        axis.set_ylabel('Ego y (m)')

    figure.tight_layout()
    return figure
