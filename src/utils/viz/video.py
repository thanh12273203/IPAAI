from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

import torch
from torch import Tensor

from ._camera import CAMERA_DISPLAY_ORDER
from ._figure import _finish_figure
from .boxes import _box_colors, plot_bev_boxes
from ..data import CAMERA_CHANNELS, DETECTION_CLASSES
from ..geometry import box_corners, project_box_edges
from ...configs import DataConfig
from ...contracts import BEVBatch, DetectionData


def export_video_preview(
    source_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    width: int = 1000,
    max_frames: int = 40,
    crop: Optional[Tuple[int, int, int, int]] = None
) -> Path:
    """
    Export a short GIF preview while preserving the shared detection palette.

    Parameters
    ----------
    source_path : str or Path
        Existing rendered video. Model inference is not repeated.
    output_path : str or Path
        New GIF destination. Existing files are not overwritten.
    width : int
        Preview width in pixels; retain the cropped source aspect ratio.
    max_frames : int
        Maximum number of consecutive frames from the start of the video.
    crop : Tuple[int, int, int, int], optional
        Source pixel rectangle `(left, top, right, bottom)` before resizing.
        None preserves the complete video frame.

    Returns
    -------
    Path
        Looping GIF with source playback timing rounded to GIF centiseconds.
        Ten class colors are reserved before quantizing the scene background.
    """
    source_path, output_path = Path(source_path), Path(output_path)
    if output_path.suffix.lower() != '.gif':
        raise ValueError("Preview output must have a .gif extension.")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if type(width) is not int or width < 1 or type(max_frames) is not int or max_frames < 1:
        raise ValueError("Preview width and frame limit must be positive integers.")

    capture = cv2.VideoCapture(str(source_path))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video with positive finite FPS: {source_path}")

        for _ in range(max_frames):
            ok, frame = capture.read()
            if not ok:
                break

            if crop is not None:
                left, top, right, bottom = crop
                if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
                    raise ValueError("Preview crop must lie inside the source frame.")

                frame = frame[top:bottom, left:right]

            height = max(1, round(frame.shape[0] * width / frame.shape[1]))
            resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))

    finally:
        capture.release()

    if not frames:
        raise ValueError("Video contains no readable frames.")

    # Rare colored outlines must survive even when scenery dominates the clip.
    colors = _box_colors(torch.arange(len(DETECTION_CLASSES)), len(DETECTION_CLASSES), 'white')
    class_rgb = [round(channel * 255) for color in colors for channel in color[:3]]
    samples = Image.new('RGB', (200, 100 * len(frames)))
    for index, frame in enumerate(frames):
        samples.paste(frame.resize((200, 100)), (0, index * 100))

    background_count = 256 - len(colors)
    background = samples.quantize(colors=background_count, method=Image.Quantize.MEDIANCUT)
    palette = Image.new('P', (1, 1))
    palette.putpalette(class_rgb + background.getpalette()[:background_count * 3])
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        output_path,
        save_all=True,
        append_images=indexed[1:],
        duration=max(10, round(100 / fps) * 10),
        loop=0,
        disposal=2,
        optimize=False
    )
    return output_path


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
        for position, camera_name in enumerate(CAMERA_DISPLAY_ORDER):
            camera = CAMERA_CHANNELS.index(camera_name)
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


def _camera_prediction_tile(
    rgb: Tensor,
    prediction: DetectionData,
    batch: BEVBatch,
    camera_index: int,
    score_threshold: float,
    output_size: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, int]:
    height, width = rgb.shape[-2:]
    pixels = rgb.detach().cpu().permute(1, 2, 0).numpy()[:, :, ::-1]
    tile = np.ascontiguousarray(np.rint(pixels * 255).clip(0, 255).astype(np.uint8))
    if output_size is not None:
        tile = cv2.resize(tile, output_size)

    scale = np.array([tile.shape[1] / width, tile.shape[0] / height])
    keep = prediction['scores'] >= score_threshold
    boxes = prediction['boxes'][keep].detach().float().cpu()
    labels = prediction['labels'][keep].detach().cpu()
    scores = prediction['scores'][keep].detach().cpu()
    segments, visible = project_box_edges(
        box_corners(boxes),
        batch['camera_from_ego'][0, -1, camera_index:camera_index + 1].cpu(),
        batch['camera_intrinsics'][0, -1, camera_index:camera_index + 1].cpu(),
        (height, width)
    )
    count = 0
    for index, color in enumerate(_box_colors(labels, len(boxes), 'white')):
        edges = segments[0, index][visible[0, index]].numpy() * scale
        if not len(edges):
            continue

        count += 1
        bgr = tuple(round(channel * 255) for channel in color[:3][::-1])
        for start, end in edges:
            cv2.line(tile, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)), bgr, 2, cv2.LINE_AA)

        x, y = np.rint(edges.reshape(-1, 2).min(axis=0)).astype(int)
        label = f"{DETECTION_CLASSES[int(labels[index])]} {float(scores[index]):.2f}"
        cv2.putText(tile, label, (max(0, x), max(15, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1, cv2.LINE_AA)

    return tile, count


def _bev_camera_frame(
    batch: BEVBatch,
    prediction: DetectionData,
    config: DataConfig,
    caption: str,
    score_threshold: float
) -> np.ndarray:
    images = batch['images'][0, -1].detach().cpu()
    mean = images.new_tensor(config.mean).view(1, 3, 1, 1)
    std = images.new_tensor(config.std).view(1, 3, 1, 1)
    images = (images * std + mean).clamp(0, 1)
    keep = prediction['scores'] >= score_threshold
    prediction = {key: value[keep] for key, value in prediction.items()}
    tile_height = max(2, round(320 * config.image_size[0] / config.image_size[1]))
    side = 2 * (tile_height + 24)
    top = 76
    canvas = np.full((top + side, side + 960, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, caption, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "BEV predictions", (12, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"PREDICTIONS | class + confidence | score >= {score_threshold:g}",
        (side + 12, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (240, 240, 240),
        1,
        cv2.LINE_AA
    )
    for position, camera_name in enumerate(CAMERA_DISPLAY_ORDER):
        camera = CAMERA_CHANNELS.index(camera_name)
        tile, _ = _camera_prediction_tile(
            images[camera],
            prediction,
            batch,
            camera,
            score_threshold,
            output_size=(320, tile_height)
        )
        x = side + position % 3 * 320
        y = top + position // 3 * (tile_height + 24)
        canvas[y + 24:y + 24 + tile_height, x:x + 320] = tile
        cv2.putText(canvas, camera_name, (x + 6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    bounds = config.center_range
    figure = plot_bev_boxes(
        prediction['boxes'].detach().cpu(),
        bev_range=(bounds[0], bounds[1], bounds[3], bounds[4]),
        labels=prediction['labels'].detach().cpu(),
        show=False
    )
    try:
        figure.set_size_inches(side / 100, side / 100)
        figure.set_dpi(100)
        axis = figure.axes[0]
        axis.set_title("")
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()

        colors = _box_colors(prediction['labels'], len(prediction['boxes']), 'white')
        for box, label, score, color in zip(
            prediction['boxes'].detach().cpu(),
            prediction['labels'].detach().cpu(),
            prediction['scores'].detach().cpu(),
            colors
        ):
            axis.annotate(
                f"{DETECTION_CLASSES[int(label)]} {float(score):.2f}",
                xy=(-float(box[1]), float(box[0])),
                xytext=(4, 4),
                textcoords='offset points',
                color=color,
                fontsize=6,
                clip_on=True
            )

        axis.scatter([0], [0], color='black', marker='^', s=35)
        axis.set_xticks(np.linspace(*axis.get_xlim(), 101), minor=True)
        axis.set_yticks(np.linspace(*axis.get_ylim(), 101), minor=True)
        axis.grid(which='minor', alpha=0.12, linewidth=0.3)
        axis.tick_params(which='minor', length=0)
        figure.tight_layout(pad=0.6)
        renderer = FigureCanvasAgg(figure)
        renderer.draw()
        rgb = np.asarray(renderer.buffer_rgba())[:, :, :3]
        canvas[top:top + side, :side] = rgb[:, :, ::-1]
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

    Solid outlines carry class/confidence labels, matching PGD comparison
    videos. The square forward-up BEV panel shares the camera grid height;
    there is no class-legend footer.

    Parameters
    ----------
    batch : BEVBatch
        One collated frame with images `[1, T, 6, 3, H, W]` and ego calibration.
    prediction : DetectionData
        Decoded ego-frame boxes `[N, 7]`, labels and scores. Apply the same
        `score_threshold` to BEV and camera predictions.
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
    figure, axis = plt.subplots(figsize=(frame.shape[1] / 100, frame.shape[0] / 100))
    axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    axis.axis('off')
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return _finish_figure(figure, savefig, show)


def render_adversarial_camera_comparison(
    images: Tuple[Tensor, Tensor],
    predictions: Tuple[DetectionData, DetectionData],
    batch: BEVBatch,
    camera_index: int,
    caption: str,
    score_threshold: float,
    titles: Tuple[str, str] = ("Original | best-model predictions", "PGD attacked | best-model predictions")
) -> np.ndarray:
    """
    Render clean and attacked camera RGB with projected model detections.

    Parameters
    ----------
    images : Tuple[Tensor, Tensor]
        Clean and attacked RGB `[3, H, W]` in `[0, 1]`, before normalization.
    predictions : Tuple[DetectionData, DetectionData]
        Clean and attacked detections with metric ego-frame boxes.
    batch : BEVBatch
        Current-frame calibration; projection uses FP32 geometry.
    camera_index : int
        Selected camera in the six-camera batch.
    caption : str
        Scene/frame information displayed above both panels.
    score_threshold : float
        Identical minimum confidence for both panels.
    titles : Tuple[str, str]
        Panel descriptions, overridable for paired sanitization comparisons.

    Returns
    -------
    ndarray
        BGR uint8 video frame. Class colors are shared across panels; labels
        include class names and confidence scores for visible detections.
    """
    height, width = images[0].shape[-2:]
    canvas = np.full((height + 80, width * 2, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, caption, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    for column, (rgb, prediction, title) in enumerate(zip(images, predictions, titles)):
        tile, count = _camera_prediction_tile(
            rgb,
            prediction,
            batch,
            camera_index,
            score_threshold
        )
        canvas[80:, column * width:(column + 1) * width] = tile
        cv2.putText(
            canvas,
            f"{title} | {count} visible | score >= {score_threshold:g}",
            (column * width + 12, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA
        )

    return canvas
