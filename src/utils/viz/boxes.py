from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import torch
from torch import Tensor

from ._camera import _camera_indices
from ._figure import _finish_figure
from .geometry import _bev_plot_coordinates, _set_bev_axes
from ..data import DETECTION_CLASSES
from ..geometry import BOX_EDGES, box_corners, project_box_edges


def _box_colors(labels: Optional[Tensor], count: int, fallback: str) -> Sequence:
    if labels is None:
        return [fallback] * count
    if labels.shape != (count,) or labels.dtype != torch.int64 or ((labels < 0) | (labels >= len(DETECTION_CLASSES))).any():
        raise ValueError("Box labels must be int64 `[N]` valid detection classes.")

    palette = plt.get_cmap('tab10')
    return [palette(label) for label in labels.detach().cpu().tolist()]


def _class_legend(axis: plt.Axes, labels: Optional[Tensor]) -> None:
    if labels is None:
        return

    for label in sorted(set(labels.detach().cpu().tolist())):
        axis.plot([], [], color=plt.get_cmap('tab10')(label), label=DETECTION_CLASSES[label])

    if len(labels):
        axis.legend(fontsize=7, loc='upper right')


def plot_bev_boxes(
    boxes: Tensor,
    rotations: Optional[Tensor] = None,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2),
    *,
    labels: Optional[Tensor] = None,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Plot metric ground-truth or decoded boxes in reference-ego BEV.

    Display forward (`+ego x`) upward and left (`+ego y`) to the left.
    Input boxes, rotations and bounds retain their original ego coordinates.

    Parameters
    ----------
    boxes : Tensor
        `[N,7]` xyz/wlh/yaw boxes in meters/radians.
    rotations : Tensor, optional
        Full box-local to ego rotations for annotation diagnostics.
    bev_range : Tuple[float, float, float, float]
        Fixed ego-frame bounds `(xmin, ymin, xmax, ymax)` in meters. Defaults
        to the full square perception range, independent of box positions.

    labels : Tensor, optional
        Detection class indices `[N]`; shared class colors replace the default.
    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    Returns
    -------
    Figure or None
        Equal-aspect ego x/y plot, including projected box edges and headings.
        Returned only when `show=False`; otherwise displayed once.
    """
    colors = _box_colors(labels, len(boxes), 'tab:blue')
    corners = _bev_plot_coordinates(box_corners(boxes, rotations).detach().cpu())
    values = boxes.detach().cpu()
    figure, axis = plt.subplots(figsize=(6, 6))
    for box, points, color in zip(values, corners, colors):
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color=color)

        axis.arrow(
            -box[1],
            box[0],
            -box[6].sin() * box[4] / 2,
            box[6].cos() * box[4] / 2,
            head_width=0.3,
            color=color
        )

    _set_bev_axes(axis, bev_range)
    axis.grid(True)
    _class_legend(axis, labels)
    figure.tight_layout()
    return _finish_figure(figure, savefig, show)


def plot_camera_boxes(
    images: Tensor,
    boxes: Tensor,
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    rotations: Optional[Tensor] = None,
    camera_names: Optional[Sequence[str]] = None,
    *,
    labels: Optional[Tensor] = None,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True,
    title: Optional[str] = None
) -> Optional[Figure]:
    """
    Overlay clipped reference-ego boxes on camera images.

    Parameters
    ----------
    images : Tensor
        `[C, 3, H, W]` RGB uint8 or unnormalized floating RGB in `[0, 1]`.
    boxes : Tensor
        `[N, 7]` metric reference-ego boxes.
    camera_from_ego : Tensor
        `[C, 4, 4]` reference ego to capture-time camera transforms.
    intrinsics : Tensor
        `[C, 3, 3]` intrinsics matching the displayed image resolution.
    rotations : Tensor, optional
        Full annotation rotations; defaults to yaw-only boxes.
    camera_names : Sequence[str], optional
        Camera labels in tensor order.

    labels : Tensor, optional
        Detection class indices `[N]`; shared class colors replace the default.
    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    title : str, optional
        Heading applied before saving or display.

    Returns
    -------
    Figure or None
        Camera panels, returned only when `show=False`.
    """
    if images.ndim != 4 or images.shape[1] != 3 or len(images) < 1:
        raise ValueError("Expected camera RGB images `[C,3,H,W]`.")
    if len(camera_from_ego) != len(images) or (camera_names is not None and len(camera_names) != len(images)):
        raise ValueError("Camera images and calibration/names must agree.")

    colors = _box_colors(labels, len(boxes), 'lime')
    segments, visible = project_box_edges(
        box_corners(boxes, rotations),
        camera_from_ego,
        intrinsics,
        tuple(images.shape[-2:])
    )
    segments, visible = segments.detach().cpu(), visible.detach().cpu()
    figure, axes = plt.subplots(
        (len(images) + 2) // 3,
        3,
        squeeze=False,
        figsize=(12, 3 * ((len(images) + 2) // 3)),
        layout='constrained'
    )
    figure.get_layout_engine().set(h_pad=0.15, hspace=0.18)
    order = _camera_indices(len(images), camera_names)
    for position, axis in enumerate(axes.flat):
        axis.axis('off')
        if position >= len(images):
            continue

        index = order[position]
        axis.imshow(images[index].detach().cpu().permute(1, 2, 0))
        for box_segments, box_visible, color in zip(segments[index], visible[index], colors):
            for segment in box_segments[box_visible]:
                axis.plot(segment[:, 0], segment[:, 1], color=color, linewidth=1)

        if camera_names is not None:
            axis.set_title(camera_names[index], pad=10)

    _class_legend(axes.flat[0], labels)
    if title is not None:
        figure.suptitle(title)

    return _finish_figure(figure, savefig, show)


def plot_detection_comparison(
    target_boxes: Tensor,
    predicted_boxes: Tensor,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2),
    *,
    target_labels: Optional[Tensor] = None,
    predicted_labels: Optional[Tensor] = None,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True,
    title: Optional[str] = None
) -> Optional[Figure]:
    """
    Overlay target and predicted metric boxes in the current ego BEV.

    Both arms use the same forward-up display; input boxes remain in ego axes.

    Parameters
    ----------
    target_boxes : Tensor
        Ground-truth xyz/wlh/yaw boxes `[N, 7]`.
    predicted_boxes : Tensor
        Decoded prediction boxes `[M, 7]`, after the caller's score selection.
    bev_range : Tuple[float, float, float, float]
        Fixed ego-frame bounds `(xmin, ymin, xmax, ymax)` in meters.

    target_labels : Tensor, optional
        Ground-truth class indices `[N]`, drawn with solid outlines.
    predicted_labels : Tensor, optional
        Prediction class indices `[M]`, drawn with dashed outlines.
    savefig : str or Path, optional
        Save a 300-DPI PNG to this path before display; None skips saving.
    show : bool
        Show and close the completed figure when True. False returns it for
        composition or headless callers, which then own closing it.

    title : str, optional
        Heading applied before saving or display.

    Returns
    -------
    Figure or None
        Class-colored solid targets and dashed predictions when labels are
        supplied; otherwise blue/orange. Returned only when `show=False`.
    """
    figure = plot_bev_boxes(target_boxes, bev_range=bev_range, labels=target_labels, show=False)
    axis = figure.axes[0]
    corners = _bev_plot_coordinates(box_corners(predicted_boxes).detach().cpu())
    colors = _box_colors(predicted_labels, len(predicted_boxes), 'tab:orange')
    for points, color in zip(corners, colors):
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color=color, linestyle='--', alpha=0.7)

    axis.plot([], [], color='black' if target_labels is not None else 'tab:blue', label='Ground truth')
    axis.plot([], [], color='black' if predicted_labels is not None else 'tab:orange', linestyle='--', label='Predictions')
    _class_legend(axis, predicted_labels)
    handles, names = axis.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    axis.legend(unique.values(), unique.keys(), fontsize=7)
    if title is not None:
        axis.set_title(title)

    return _finish_figure(figure, savefig, show)
