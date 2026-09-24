from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from torch import Tensor

from ._figure import _finish_figure
from ..geometry.boxes import BOX_EDGES, box_corners, project_box_edges


def plot_bev_boxes(
    boxes: Tensor,
    rotations: Optional[Tensor] = None,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2),
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Plot metric ground-truth or decoded boxes in reference-ego BEV.

    Parameters
    ----------
    boxes : Tensor
        `[N,7]` xyz/wlh/yaw boxes in meters/radians.
    rotations : Tensor, optional
        Full box-local to ego rotations for annotation diagnostics.
    bev_range : Tuple[float, float, float, float]
        Fixed ego-frame bounds `(xmin, ymin, xmax, ymax)` in meters. Defaults
        to the full square perception range, independent of box positions.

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
    corners = box_corners(boxes, rotations).detach().cpu()
    values = boxes.detach().cpu()
    figure, axis = plt.subplots(figsize=(6, 6))
    for box, points in zip(values, corners):
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color='tab:blue')

        axis.arrow(box[0], box[1], box[6].cos() * box[4] / 2, box[6].sin() * box[4] / 2, head_width=0.3)

    axis.set(xlabel='Ego x (m)', ylabel='Ego y (m)', aspect='equal')
    axis.set_xlim(bev_range[0], bev_range[2])
    axis.set_ylim(bev_range[1], bev_range[3])
    axis.grid(True)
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
    for index, axis in enumerate(axes.flat):
        axis.axis('off')
        if index >= len(images):
            continue

        axis.imshow(images[index].detach().cpu().permute(1, 2, 0))
        for segment in segments[index][visible[index]]:
            axis.plot(segment[:, 0], segment[:, 1], color='lime', linewidth=1)

        if camera_names is not None:
            axis.set_title(camera_names[index], pad=10)

    if title is not None:
        figure.suptitle(title)

    return _finish_figure(figure, savefig, show)


def plot_detection_comparison(
    target_boxes: Tensor,
    predicted_boxes: Tensor,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2),
    *,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True,
    title: Optional[str] = None
) -> Optional[Figure]:
    """
    Overlay target and predicted metric boxes in the current ego BEV.

    Parameters
    ----------
    target_boxes : Tensor
        Ground-truth xyz/wlh/yaw boxes `[N, 7]`.
    predicted_boxes : Tensor
        Decoded prediction boxes `[M, 7]`, after the caller's score selection.
    bev_range : Tuple[float, float, float, float]
        Fixed ego-frame bounds `(xmin, ymin, xmax, ymax)` in meters.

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
        Targets in blue and predictions in orange; returned when `show=False`.
    """
    figure = plot_bev_boxes(target_boxes, bev_range=bev_range, show=False)
    axis = figure.axes[0]
    corners = box_corners(predicted_boxes).detach().cpu()
    for points in corners:
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color='tab:orange', alpha=0.7)

    axis.plot([], [], color='tab:blue', label='Ground truth')
    axis.plot([], [], color='tab:orange', label='Predictions')
    axis.legend()
    if title is not None:
        axis.set_title(title)

    return _finish_figure(figure, savefig, show)
