from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import torch
from torch import Tensor

from ._camera import _camera_indices
from ._figure import _finish_figure
from .boxes import _box_colors, plot_camera_boxes
from .geometry import _bev_plot_coordinates, _set_bev_axes
from ..data import CAMERA_CHANNELS
from ..geometry import BOX_EDGES, box_corners
from ...configs import DataConfig
from ...contracts import BEVBatch, NuScenesSample


def _display_rgb(images: Tensor, config: DataConfig) -> Tensor:
    values = images.detach().float().cpu()
    mean = values.new_tensor(config.mean).view(1, 3, 1, 1)
    std = values.new_tensor(config.std).view(1, 3, 1, 1)
    return (values * std + mean).clamp(0, 1)


def _camera_panels(images: Tensor, names: Sequence[str], title: str) -> Figure:
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), squeeze=False, layout='constrained')
    figure.get_layout_engine().set(h_pad=0.15, hspace=0.18)
    for index, axis in zip(_camera_indices(len(images), names), axes.flat):
        axis.imshow(images[index].detach().cpu().permute(1, 2, 0))
        axis.set_title(names[index], pad=10)
        axis.axis('off')

    figure.suptitle(title, fontsize=10)
    return figure


def plot_raw_sample(
    sample: NuScenesSample,
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Show the current keyframe's six original camera images.

    Parameters
    ----------
    sample : NuScenesSample
        Untransformed dataset sample with uint8 images `[T, 6, 3, H, W]`.

    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        Raw camera mosaic with resolution, sample identity, and annotation count.
        Returned only when `show=False`; otherwise displayed once.
    """
    images = sample['images'][-1]
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[:2] != (6, 3):
        raise ValueError("Raw images must be uint8 with shape `[6, 3, H, W]`.")

    height, width = images.shape[-2:]
    figure = _camera_panels(
        images,
        sample['camera_channels'],
        f"1. Raw keyframe | {width} × {height} RGB uint8 | "
        f"{len(sample['targets']['labels'])} supported-category annotations\n"
        f"Sample: {sample['sample_token']}"
    )
    return _finish_figure(figure, savefig, show)


def plot_preprocessed_sample(
    sample: NuScenesSample,
    config: DataConfig,
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Show resized cameras while reporting the actual normalized tensor values.

    Parameters
    ----------
    sample : NuScenesSample
        Preprocessed dataset sample with FP32 images `[T, 6, 3, H, W]`.
    config : DataConfig
        Normalization settings used by the dataset.

    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        Current-frame camera mosaic. Normalization is reversed only for RGB
        display; title statistics refer to the unmodified normalized tensor.
    """
    images = sample['images'][-1]
    if images.dtype != torch.float32 or tuple(images.shape) != (6, 3, *config.image_size):
        raise ValueError("Preprocessed images must be FP32 with configured shape `[6, 3, H, W]`.")

    height, width = images.shape[-2:]
    figure = _camera_panels(
        _display_rgb(images, config),
        sample['camera_channels'],
        f"2. Preprocessed | {width} × {height} | resized intrinsics | FP32 normalized RGB\n"
        f"Tensor range: {images.min().item():.2f} to {images.max().item():.2f} | "
        "Normalization reversed for display"
    )
    return _finish_figure(figure, savefig, show)


def plot_model_batch(
    batch: BEVBatch,
    config: DataConfig,
    sample_index: int = 0,
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Dict[str, Figure]]:
    """
    Visualize temporal model inputs and current-ego ground-truth targets.

    Parameters
    ----------
    batch : BEVBatch
        Prepared batch with images `[B, T, 6, 3, H, W]`, FP32 calibration,
        history masks, and variable-length detection targets.
    config : DataConfig
        Normalization and target-range settings.
    sample_index : int
        Batch entry to display.

    savefig : str or Path, optional
        PNG path prefix: saves `<stem>_temporal_inputs.png`,
        `<stem>_camera_targets.png`, and `<stem>_bev_targets.png` at 300 DPI.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Dict[str, Figure] or None
        Temporal camera grid, current-camera ground-truth overlays, and a BEV
        target/encoding summary. These are inputs and targets, not predictions
        or learned BEV features. Returned only when `show=False`.
    """
    images = batch['images'][sample_index]
    valid = batch['frame_valid_mask'][sample_index].detach().cpu()
    target = batch['targets'][sample_index]
    frames = len(images)
    figure, axes = plt.subplots(frames, 6, figsize=(14, 2.2 * frames), squeeze=False)
    timestamps = batch['timestamps'][sample_index].detach().cpu()
    for time, row in enumerate(axes):
        display = _display_rgb(images[time], config)
        age = (timestamps[time] - timestamps[-1]).item() / 1e6
        role = 'current' if time == frames - 1 else ('history' if valid[time] else 'padding — ignored')
        for camera, axis in enumerate(row):
            axis.imshow(display[camera].permute(1, 2, 0))
            axis.set_title(f"{batch['camera_channels'][camera]}\n{role}, {age:+.1f}s", fontsize=8)
            axis.set_xticks([])
            axis.set_yticks([])
            if not valid[time]:
                for spine in axis.spines.values():
                    spine.set_color('tab:red')
                    spine.set_linewidth(2)

    figure.suptitle(
        f"3. Model-ready temporal cameras | tensor `{list(batch['images'].shape)}` | "
        f"{batch['images'].dtype} on {batch['images'].device}\n"
        f"Sample: {batch['sample_tokens'][sample_index]} | RGB unnormalized only for display",
        fontsize=10
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93), h_pad=3.0)
    camera_figure = plot_camera_boxes(
        images=_display_rgb(images[-1], config),
        boxes=target['boxes'].detach().cpu(),
        labels=target['labels'].detach().cpu(),
        camera_from_ego=batch['camera_from_ego'][sample_index, -1].detach().cpu(),
        intrinsics=batch['camera_intrinsics'][sample_index, -1].detach().cpu(),
        rotations=target['rotations_ego'].detach().cpu(),
        camera_names=batch['camera_channels'],
        show=False
    )
    camera_figure.suptitle("Current-frame ground truth | filtered targets with full annotation rotations")

    summary, (bev_axis, text_axis) = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
    corners = _bev_plot_coordinates(box_corners(target['boxes'], target['rotations_ego']).detach().cpu())
    colors = _box_colors(target['labels'], len(corners), 'tab:blue')
    for points, color in zip(corners, colors):
        for first, second in BOX_EDGES:
            bev_axis.plot(points[[first, second], 0], points[[first, second], 1], color=color)

    bev_axis.scatter([0], [0], color='black', marker='^', label='Ego origin')
    bounds = config.center_range
    _set_bev_axes(bev_axis, (bounds[0], bounds[1], bounds[3], bounds[4]))
    bev_axis.grid(True)
    bev_axis.legend()
    bev_axis.set_title("Current-ego ground-truth boxes")
    text_axis.axis('off')
    text_axis.text(
        0,
        0.95,
        f"Targets kept: {len(target['boxes'])} / {len(target['selection_mask'])}\n\n"
        f"Metric boxes: `{list(target['boxes'].shape)}`\n"
        "[x, y, z, width, length, height, yaw]\n\n"
        f"Encoded targets: `{list(target['encoded_boxes'].shape)}`\n"
        "[normalized xyz, log wlh, sin yaw, cos yaw]\n\n"
        f"Valid frames: {valid.tolist()}\n"
        f"Previous-state mask: {batch['previous_valid_mask'][sample_index].tolist()}\n\n"
        "Camera projection uses capture-time poses.\n"
        "Geometry stays FP32. LiDAR is auxiliary metadata.\n"
        "No model forward or predictions yet.",
        va='top',
        fontsize=9
    )
    figures = {'temporal_inputs': figure, 'camera_targets': camera_figure, 'bev_targets': summary}
    for name, item in figures.items():
        path = None if savefig is None else Path(savefig).with_name(f'{Path(savefig).stem}_{name}.png')
        _finish_figure(item, path, show=False)

    if show:
        plt.show()
        for item in figures.values():
            plt.close(item)

        return None

    return figures


def plot_image_features(
    images: Tensor,
    features: List[Tensor],
    config: DataConfig,
    initialization: str,
    sample_index: int = 0,
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Show current camera inputs and FPN activation magnitudes at three scales.

    Parameters
    ----------
    images : Tensor
        Normalized current-frame images `[B, 6, 3, H, W]`.
    features : List[Tensor]
        Three feature levels `[B, 6, C, H_level, W_level]` from the same images.
    config : DataConfig
        Normalization used to display RGB images.
    initialization : str
        Recorded backbone initialization source, such as scratch or checkpoint.
    sample_index : int
        Batch entry to display.

    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        RGB row followed by channel-RMS activation heatmaps. Each feature row
        uses a common color scale across cameras; these are not predictions or
        attention weights. Scratch features are untrained activations.
    """
    if images.ndim != 5 or images.shape[1:3] != (6, 3) or len(features) != 3:
        raise ValueError("Expected images `[B, 6, 3, H, W]` and three FPN levels.")
    if any(level.ndim != 5 or level.shape[:2] != images.shape[:2] for level in features):
        raise ValueError("Feature batches and camera counts must match the input images.")

    figure, axes = plt.subplots(4, 6, figsize=(14, 8), constrained_layout=True)
    display = _display_rgb(images[sample_index], config)
    for camera, name in enumerate(CAMERA_CHANNELS):
        axes[0, camera].imshow(display[camera].permute(1, 2, 0))
        axes[0, camera].set_title(name, fontsize=8)
        axes[0, camera].axis('off')

    for row, (stride, level) in enumerate(zip((16, 32, 64), features), start=1):
        magnitude = level[sample_index].detach().float().cpu().square().mean(dim=1).sqrt()
        maximum = max(magnitude.max().item(), 1e-8)
        for camera, axis in enumerate(axes[row]):
            heatmap = axis.imshow(magnitude[camera], vmin=0, vmax=maximum, cmap='magma', interpolation='nearest')
            axis.set_title(f"1/{stride} | `{list(level.shape[-3:])}`", fontsize=8)
            axis.axis('off')

        figure.colorbar(heatmap, ax=list(axes[row]), shrink=0.75, label='Channel RMS')

    figure.suptitle(f"4. Image features | backbone: {initialization} | FPN untrained | no detection head", fontsize=10)
    return _finish_figure(figure, savefig, show)
