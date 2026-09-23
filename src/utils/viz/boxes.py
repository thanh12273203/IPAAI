from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from torch import Tensor

from ..geometry.boxes import BOX_EDGES, box_corners, project_box_edges


def plot_bev_boxes(
    boxes: Tensor,
    rotations: Optional[Tensor] = None,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2)
) -> Figure:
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

    Returns
    -------
    Figure
        Equal-aspect ego x/y plot, including projected box edges and headings.
        The caller owns saving, displaying, and closing the figure.
    """
    corners = box_corners(boxes, rotations).detach().cpu()
    values = boxes.detach().cpu()
    figure, axis = plt.subplots(figsize=(8, 8))
    for box, points in zip(values, corners):
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color='tab:blue')

        axis.arrow(box[0], box[1], box[6].cos() * box[4] / 2, box[6].sin() * box[4] / 2, head_width=0.3)

    axis.set(xlabel='Ego x (m)', ylabel='Ego y (m)', aspect='equal')
    axis.set_xlim(bev_range[0], bev_range[2])
    axis.set_ylim(bev_range[1], bev_range[3])
    axis.grid(True)
    figure.tight_layout()
    return figure


def plot_camera_boxes(
    images: Tensor,
    boxes: Tensor,
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    rotations: Optional[Tensor] = None,
    camera_names: Optional[Sequence[str]] = None
) -> Figure:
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

    Returns
    -------
    Figure
        Camera panels. Caller owns figure lifecycle.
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
    figure, axes = plt.subplots((len(images) + 2) // 3, 3, squeeze=False, figsize=(15, 4 * ((len(images) + 2) // 3)))
    for index, axis in enumerate(axes.flat):
        axis.axis('off')
        if index >= len(images):
            continue

        axis.imshow(images[index].detach().cpu().permute(1, 2, 0))
        for segment in segments[index][visible[index]]:
            axis.plot(segment[:, 0], segment[:, 1], color='lime', linewidth=1)

        if camera_names is not None:
            axis.set_title(camera_names[index])

    figure.tight_layout()
    return figure


def plot_detection_comparison(
    target_boxes: Tensor,
    predicted_boxes: Tensor,
    bev_range: Tuple[float, float, float, float] = (-51.2, -51.2, 51.2, 51.2)
) -> Figure:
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

    Returns
    -------
    Figure
        Targets in blue and predictions in orange; caller saves and closes it.
    """
    figure = plot_bev_boxes(target_boxes, bev_range=bev_range)
    axis = figure.axes[0]
    corners = box_corners(predicted_boxes).detach().cpu()
    for points in corners:
        for first, second in BOX_EDGES:
            axis.plot(points[[first, second], 0], points[[first, second], 1], color='tab:orange', alpha=0.7)

    axis.plot([], [], color='tab:blue', label='Ground truth')
    axis.plot([], [], color='tab:orange', label='Predictions')
    axis.legend()
    return figure
