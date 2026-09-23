from typing import Any, Dict, List

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import torch
from torch import Tensor

from .boxes import plot_camera_boxes
from ..data.nuscenes_dataset import CAMERA_CHANNELS
from ..geometry.boxes import BOX_EDGES, box_corners
from ...configs.data_config import DataConfig


def _display_rgb(images: Tensor, config: DataConfig) -> Tensor:
    values = images.detach().float().cpu()
    mean = values.new_tensor(config.mean).view(1, 3, 1, 1)
    std = values.new_tensor(config.std).view(1, 3, 1, 1)
    return (values * std + mean).clamp(0, 1)


def _camera_panels(images: Tensor, names: Any, title: str) -> Figure:
    figure, axes = plt.subplots(2, 3, figsize=(16, 7), squeeze=False)
    for image, name, axis in zip(images, names, axes.flat):
        axis.imshow(image.detach().cpu().permute(1, 2, 0))
        axis.set_title(name)
        axis.axis('off')

    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    return figure


def plot_raw_sample(sample: Dict[str, Any]) -> Figure:
    """
    Show the current keyframe's six original camera images.

    Parameters
    ----------
    sample : Dict[str, Any]
        Untransformed dataset sample with uint8 images `[T, 6, 3, H, W]`.

    Returns
    -------
    Figure
        Raw camera mosaic with resolution, sample identity, and annotation count.
        No files are written; the caller owns the figure lifecycle.
    """
    images = sample['images'][-1]
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[:2] != (6, 3):
        raise ValueError("Raw images must be uint8 with shape `[6, 3, H, W]`.")

    height, width = images.shape[-2:]
    return _camera_panels(
        images,
        sample['camera_channels'],
        f"1. Raw keyframe | {width} × {height} RGB uint8 | "
        f"{len(sample['targets']['labels'])} supported-category annotations\n"
        f"Sample: {sample['sample_token']}"
    )


def plot_preprocessed_sample(sample: Dict[str, Any], config: DataConfig) -> Figure:
    """
    Show resized cameras while reporting the actual normalized tensor values.

    Parameters
    ----------
    sample : Dict[str, Any]
        Preprocessed dataset sample with FP32 images `[T, 6, 3, H, W]`.
    config : DataConfig
        Normalization settings used by the dataset.

    Returns
    -------
    Figure
        Current-frame camera mosaic. Normalization is reversed only for RGB
        display; title statistics refer to the unmodified normalized tensor.
    """
    images = sample['images'][-1]
    if images.dtype != torch.float32 or tuple(images.shape) != (6, 3, *config.image_size):
        raise ValueError("Preprocessed images must be FP32 with configured shape `[6, 3, H, W]`.")

    height, width = images.shape[-2:]
    return _camera_panels(
        _display_rgb(images, config),
        sample['camera_channels'],
        f"2. Preprocessed | {width} × {height} | resized intrinsics | FP32 normalized RGB\n"
        f"Tensor range: {images.min().item():.2f} to {images.max().item():.2f} | "
        "Normalization reversed for display"
    )


def plot_model_batch(
    batch: Dict[str, Any],
    config: DataConfig,
    sample_index: int = 0
) -> Dict[str, Figure]:
    """
    Visualize temporal model inputs and current-ego ground-truth targets.

    Parameters
    ----------
    batch : Dict[str, Any]
        Prepared batch with images `[B, T, 6, 3, H, W]`, FP32 calibration,
        history masks, and variable-length detection targets.
    config : DataConfig
        Normalization and target-range settings.
    sample_index : int
        Batch entry to display.

    Returns
    -------
    Dict[str, Figure]
        Temporal camera grid, current-camera ground-truth overlays, and a BEV
        target/encoding summary. These are inputs and targets, not predictions
        or learned BEV features. The caller saves or shows and closes figures.
    """
    images = batch['images'][sample_index]
    valid = batch['frame_valid_mask'][sample_index].detach().cpu()
    target = batch['targets'][sample_index]
    frames = len(images)
    figure, axes = plt.subplots(frames, 6, figsize=(20, 2.6 * frames), squeeze=False)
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
        f"Sample: {batch['sample_tokens'][sample_index]} | RGB unnormalized only for display"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    camera_figure = plot_camera_boxes(
        images=_display_rgb(images[-1], config),
        boxes=target['boxes'].detach().cpu(),
        camera_from_ego=batch['camera_from_ego'][sample_index, -1].detach().cpu(),
        intrinsics=batch['camera_intrinsics'][sample_index, -1].detach().cpu(),
        rotations=target['rotations_ego'].detach().cpu(),
        camera_names=batch['camera_channels']
    )
    camera_figure.suptitle("Current-frame ground truth | filtered targets with full annotation rotations")
    camera_figure.tight_layout(rect=(0, 0, 1, 0.93))

    summary, (bev_axis, text_axis) = plt.subplots(1, 2, figsize=(15, 7))
    corners = box_corners(target['boxes'], target['rotations_ego']).detach().cpu()
    for points in corners:
        for first, second in BOX_EDGES:
            bev_axis.plot(points[[first, second], 0], points[[first, second], 1], color='tab:blue')

    bev_axis.scatter([0], [0], color='black', marker='^', label='Ego origin')
    bounds = config.center_range
    bev_axis.set(xlim=(bounds[0], bounds[3]), ylim=(bounds[1], bounds[4]), xlabel='Ego x (m)', ylabel='Ego y (m)', aspect='equal')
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
        fontsize=11
    )
    summary.tight_layout()
    return {'temporal_inputs': figure, 'camera_targets': camera_figure, 'bev_targets': summary}


def plot_image_features(
    images: Tensor,
    features: List[Tensor],
    config: DataConfig,
    initialization: str,
    sample_index: int = 0
) -> Figure:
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

    Returns
    -------
    Figure
        RGB row followed by channel-RMS activation heatmaps. Each feature row
        uses a common color scale across cameras; these are not predictions or
        attention weights. Scratch features are untrained activations.
    """
    if images.ndim != 5 or images.shape[1:3] != (6, 3) or len(features) != 3:
        raise ValueError("Expected images `[B, 6, 3, H, W]` and three FPN levels.")
    if any(level.ndim != 5 or level.shape[:2] != images.shape[:2] for level in features):
        raise ValueError("Feature batches and camera counts must match the input images.")

    figure, axes = plt.subplots(4, 6, figsize=(20, 11), constrained_layout=True)
    display = _display_rgb(images[sample_index], config)
    for camera, name in enumerate(CAMERA_CHANNELS):
        axes[0, camera].imshow(display[camera].permute(1, 2, 0))
        axes[0, camera].set_title(name, fontsize=9)
        axes[0, camera].axis('off')

    for row, (stride, level) in enumerate(zip((16, 32, 64), features), start=1):
        magnitude = level[sample_index].detach().float().cpu().square().mean(dim=1).sqrt()
        maximum = max(magnitude.max().item(), 1e-8)
        for camera, axis in enumerate(axes[row]):
            heatmap = axis.imshow(magnitude[camera], vmin=0, vmax=maximum, cmap='magma', interpolation='nearest')
            axis.set_title(f"1/{stride} | `{list(level.shape[-3:])}`", fontsize=9)
            axis.axis('off')

        figure.colorbar(heatmap, ax=list(axes[row]), shrink=0.75, label='Channel RMS')

    figure.suptitle(f"4. Image features | backbone: {initialization} | FPN untrained | no detection head")
    return figure
