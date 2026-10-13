from pathlib import Path
from typing import Optional, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import torch

from .boxes import _box_colors, plot_detection_comparison
from ._figure import _finish_figure
from ..data import CAMERA_CHANNELS, DETECTION_CLASSES
from ..geometry import box_corners, project_box_edges
from ...configs import DataConfig
from ...contracts import BEVBatch, DetectionData


def _comparison_frame(
    batch: BEVBatch,
    prediction: DetectionData,
    config: DataConfig,
    caption: str,
    score_threshold: float
) -> np.ndarray:
    images = batch['images'][0, -1].cpu()
    mean = torch.tensor(config.mean).view(1, 3, 1, 1)
    std = torch.tensor(config.std).view(1, 3, 1, 1)
    images = ((images * std + mean).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
    tile_width = 320
    tile_height = max(2, round(tile_width * config.image_size[0] / config.image_size[1]))
    row_height = tile_height + 24
    height = 100 + 2 * row_height + 70
    height += height % 2
    canvas = np.full((height, 1920, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, caption, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA)
    order = (5, 0, 1, 4, 3, 2)
    target = batch['targets'][0]
    titles = ("GROUND TRUTH | solid boxes", f"PREDICTIONS | dashed boxes | score >= {score_threshold:g}")
    for side, boxes in enumerate((target, prediction)):
        metric_boxes = boxes['boxes'].detach().float().cpu()
        rotations = boxes.get('rotations_ego')
        if rotations is not None:
            rotations = rotations.detach().float().cpu()

        segments, visible = project_box_edges(
            box_corners(metric_boxes, rotations),
            batch['camera_from_ego'][0, -1].cpu(),
            batch['camera_intrinsics'][0, -1].cpu(),
            config.image_size
        )
        colors = _box_colors(boxes['labels'], len(metric_boxes), 'white')
        cv2.putText(
            img=canvas,
            text=f"{titles[side]} ({len(metric_boxes)} boxes)",
            org=(side * 960 + 12, 65),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.6,
            color=(240, 240, 240),
            thickness=1,
            lineType=cv2.LINE_AA
        )
        for position, camera in enumerate(order):
            x = side * 960 + position % 3 * tile_width
            y = 100 + position // 3 * row_height
            tile = cv2.resize(images[camera, :, :, ::-1], (tile_width, tile_height)).copy()
            scale = np.array([tile_width / config.image_size[1], tile_height / config.image_size[0]])
            for box_index, color in enumerate(colors):
                bgr = tuple(round(channel * 255) for channel in color[:3][::-1])
                for edge in segments[camera, box_index][visible[camera, box_index]].numpy():
                    start, end = edge * scale
                    if side == 0:
                        cv2.line(tile, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)), bgr, 2, cv2.LINE_AA)
                    else:
                        length = float(np.linalg.norm(end - start))
                        for offset in np.arange(0, max(length, 1), 9):
                            a = start + (end - start) * (offset / max(length, 1))
                            b = start + (end - start) * min((offset + 5) / max(length, 1), 1)
                            cv2.line(tile, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), bgr, 2, cv2.LINE_AA)

            canvas[y:y + tile_height, x:x + tile_width] = tile
            cv2.putText(canvas, CAMERA_CHANNELS[camera], (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    colors = _box_colors(torch.arange(len(DETECTION_CLASSES)), len(DETECTION_CLASSES), 'white')
    for index, (name, color) in enumerate(zip(DETECTION_CLASSES, colors)):
        x = 12 + index % 5 * 380
        y = 100 + 2 * row_height + 20 + index // 5 * 25
        bgr = tuple(round(channel * 255) for channel in color[:3][::-1])
        cv2.putText(canvas, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)

    cv2.line(canvas, (960, 40), (960, 100 + 2 * row_height), (180, 180, 180), 1)
    return canvas


def _bev_camera_frame(
    batch: BEVBatch,
    prediction: DetectionData,
    config: DataConfig,
    caption: str,
    score_threshold: float
) -> np.ndarray:
    canvas = _comparison_frame(batch, prediction, config, caption, score_threshold)
    target = batch['targets'][0]
    bounds = config.center_range
    figure = plot_detection_comparison(
        target['boxes'].detach().cpu(),
        prediction['boxes'].detach().cpu(),
        bev_range=(bounds[0], bounds[1], bounds[3], bounds[4]),
        target_labels=target['labels'].detach().cpu(),
        predicted_labels=prediction['labels'].detach().cpu(),
        show=False,
        title="BEV | ground truth: solid | predictions: dashed"
    )
    try:
        height = canvas.shape[0] - 110
        figure.set_size_inches(9.6, height / 100)
        figure.set_dpi(100)
        axis = figure.axes[0]
        axis.scatter([0], [0], color='black', marker='x', s=30)
        axis.annotate("Ego", (0, 0), xytext=(5, 5), textcoords='offset points', fontsize=8)
        figure.tight_layout(pad=1.2)
        renderer = FigureCanvasAgg(figure)
        renderer.draw()
        rgb = np.asarray(renderer.buffer_rgba())[:, :, :3]
        canvas[40:40 + height, :960] = cv2.resize(rgb[:, :, ::-1], (960, height))
    finally:
        plt.close(figure)

    return canvas


def plot_bev_camera_predictions(
    batch: BEVBatch,
    prediction: DetectionData,
    config: DataConfig,
    *,
    caption: str = "BEV and six-camera predictions",
    score_threshold: float = 0.3,
    savefig: Optional[Union[str, Path]] = None,
    show: bool = True
) -> Optional[Figure]:
    """
    Display synchronized ego-frame BEV boxes and six-camera predictions.

    Parameters
    ----------
    batch : BEVBatch
        One collated frame with images `[1, T, 6, 3, H, W]` and ego calibration.
    prediction : DetectionData
        Decoded ego-frame boxes `[N, 7]`, labels and scores, already filtered
        by the caller at `score_threshold`.
    config : DataConfig
        Image normalization and metric perception bounds.
    caption : str
        Heading identifying the frame or scene.
    score_threshold : float
        Displayed confidence threshold used to select predictions.
    savefig : str or Path, optional
        Save a 300-DPI PNG before display.
    show : bool
        Display and close by default; False returns the figure for composition.

    Returns
    -------
    Figure or None
        Completed figure when `show=False`; otherwise None.
    """
    frame = _bev_camera_frame(batch, prediction, config, caption, score_threshold)
    figure, axis = plt.subplots(figsize=(19.2, frame.shape[0] / 100))
    axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    axis.axis('off')
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _finish_figure(figure, savefig, show)
