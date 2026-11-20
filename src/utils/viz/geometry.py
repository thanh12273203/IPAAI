from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

import torch
from torch import Tensor

from ._camera import _camera_indices
from ._figure import _finish_figure


def _bev_plot_coordinates(points: Tensor) -> Tensor:
    return torch.stack((-points[..., 1], points[..., 0]), dim=-1)


def _bev_plot_extent(bev_range: Tuple[float, ...]) -> Tuple[float, float, float, float]:
    return (-bev_range[3], -bev_range[1], bev_range[0], bev_range[2])


def _set_bev_axes(axis: plt.Axes, bev_range: Tuple[float, ...]) -> None:
    horizontal_min, horizontal_max, forward_min, forward_max = _bev_plot_extent(bev_range)
    axis.set(
        xlim=(horizontal_min, horizontal_max),
        ylim=(forward_min, forward_max),
        xlabel="Right / -ego y (m)",
        ylabel="Forward / ego x (m)",
        aspect='equal'
    )


def plot_camera_reference_points(
    images: Tensor,
    pixels: Tensor,
    valid_mask: Tensor,
    camera_names: Optional[Sequence[str]] = None,
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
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

    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        Camera panels, returned only when `show=False`. Otherwise shown once.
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
        figsize=(4 * columns, 3 * rows),
        squeeze=False,
        layout='constrained'
    )
    figure.get_layout_engine().set(h_pad=0.15, hspace=0.18)
    order = _camera_indices(len(images), camera_names)
    for position, axis in enumerate(axes.flat):
        if position >= cameras:
            axis.set_visible(False)
            continue

        index = order[position]
        axis.imshow(images[index].detach().cpu().permute(1, 2, 0).numpy())
        points = (pixels[index][valid_mask[index]].detach().float().cpu().numpy())
        axis.scatter(points[:, 0], points[:, 1], s=2, c='lime', alpha=0.5)
        axis.set_title(camera_names[index] if camera_names else f"Camera {index}")
        axis.set_xlim(-0.5, images.shape[-1] - 0.5)
        axis.set_ylim(images.shape[-2] - 0.5, -0.5)
        axis.set_axis_off()

    return _finish_figure(figure, savefig, show)


def _feature_rgb(features: Sequence[Tensor]) -> List[np.ndarray]:
    values = [feature.detach().float().cpu().permute(1, 2, 0) for feature in features]
    flat = torch.cat([value.reshape(-1, value.shape[-1]) for value in values])
    if not torch.isfinite(flat).all():
        raise ValueError("BEV features must be finite.")

    centered = flat - flat.mean(0)
    _, basis = torch.linalg.eigh(centered.T @ centered)
    basis = basis[:, -min(3, basis.shape[1]):].flip(1)
    # Fix eigenvector signs so identical inputs produce identical RGB colors.
    signs = basis[basis.abs().argmax(0), torch.arange(basis.shape[1])].sign()
    projected = centered @ (basis * signs)
    low, high = torch.quantile(projected, torch.tensor([0.01, 0.99]), dim=0)
    rgb = ((projected - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
    if rgb.shape[1] < 3:
        rgb = torch.cat([rgb, rgb.new_zeros(len(rgb), 3 - rgb.shape[1])], dim=1)

    chunks = rgb.split([value.shape[0] * value.shape[1] for value in values])
    return [chunk.reshape(*value.shape[:2], 3).numpy() for chunk, value in zip(chunks, values)]


def plot_bev_features(
    bev_features: Tensor,
    bev_range: Tuple[float, ...] = (-51.2, -51.2, 51.2, 51.2),
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Display current BEV features as PCA colors, without semantic class meaning.

    Display forward (`+ego x`) upward and left (`+ego y`) to the left.

    Parameters
    ----------
    bev_features : Tensor
        Current ego feature map `[C, H, W]` for one sample, with ego-y rows
        and ego-x columns. Only the displayed image is reoriented.
    bev_range : Tuple[float, ...]
        Metric xmin, ymin, xmax, ymax boundaries.
    savefig : str or Path, optional
        Save a 300-DPI PNG before display.
    show : bool
        Show and close the figure; False returns it for composition.

    Returns
    -------
    Figure or None
        Square feature visualization. PCA is fitted to this sample, so colors
        are not semantic classes and are not comparable across separate calls.
    """
    if bev_features.ndim != 3 or min(bev_features.shape) < 1:
        raise ValueError("BEV features must have shape `[C, H, W]`.")

    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(
        np.rot90(_feature_rgb([bev_features])[0], k=-1),
        origin='lower',
        extent=_bev_plot_extent(bev_range)
    )
    _set_bev_axes(axis, bev_range)
    axis.set_title("Current BEV features — PCA colors (not semantic classes)")
    figure.tight_layout()
    return _finish_figure(figure, savefig, show)


def plot_bev_alignment(
    previous_bev: Tensor,
    aligned_bev: Tensor,
    bev_range: Tuple[float, ...] = (-51.2, -51.2, 51.2, 51.2),
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Compare historical BEV features before and after ego-motion compensation.

    Display forward (`+ego x`) upward and left (`+ego y`) to the left.

    Parameters
    ----------
    previous_bev : Tensor
        Previous-ego feature map `[C, H, W]` for one sample.
    aligned_bev : Tensor
        Same-shaped feature map warped into current ego.
    bev_range : Tuple[float, ...]
        Metric outer edges (xmin, ymin, xmax, ymax).

    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        Side-by-side PCA colors with a shared basis and color scale. Colors
        represent feature directions, not semantic classes.
    """
    if previous_bev.ndim != 3 or previous_bev.shape != aligned_bev.shape:
        raise ValueError("BEV features must have matching `[C, H, W]` shapes.")

    values = _feature_rgb([previous_bev, aligned_bev])
    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    extent = _bev_plot_extent(bev_range)
    for axis, value, title in zip(axes, values, ('Previous ego', 'Aligned to current ego')):
        # With a lower image origin, clockwise array rotation puts +ego x up.
        axis.imshow(np.rot90(value, k=-1), origin='lower', extent=extent)
        axis.set_title(title + " | feature PCA")
        _set_bev_axes(axis, bev_range)

    figure.tight_layout()
    return _finish_figure(figure, savefig, show)
