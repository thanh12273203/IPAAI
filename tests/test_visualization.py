from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytest

import torch

from src.configs import DataConfig, ModelConfig
from src.models import ImageEncoder
from src.utils.data import CAMERA_CHANNELS, bevformer_collate_fn
from src.utils.viz import (
    _bev_camera_frame,
    _comparison_frame,
    plot_bev_alignment,
    plot_bev_camera_predictions,
    plot_camera_reference_points
)


# Batching

def test_box_diagnostic_figures() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from src.utils.viz import plot_bev_boxes, plot_camera_boxes

    boxes = torch.tensor([[0., 0., 10., 2., 4., 2., 0.]])
    intrinsics = torch.tensor([[[10., 0., 20.], [0., 10., 20.], [0., 0., 1.]]])
    bev = plot_bev_boxes(boxes, show=False)
    camera = plot_camera_boxes(torch.zeros(1, 3, 40, 40), boxes, torch.eye(4)[None], intrinsics, show=False)
    try:
        assert len(bev.axes[0].lines) == 12
        assert len(camera.axes[0].lines) == 12
        bev.canvas.draw()
        camera.canvas.draw()
    finally:
        plt.close(bev)
        plt.close(camera)


def test_pipeline_visualizations_preserve_inputs_and_mark_padding(
    sample_factory: Callable,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.utils.data import ImagePreprocessor
    from src.utils.viz.example import plot_model_batch, plot_preprocessed_sample, plot_raw_sample

    config = DataConfig(image_size=(2, 3))
    raw = sample_factory(3, 1)
    raw['images'] = torch.full((4, 6, 3, 4, 6), 128, dtype=torch.uint8)
    raw['history_valid_mask'] = torch.zeros(3, dtype=torch.bool)
    raw['timestamps'] = torch.zeros(4, dtype=torch.int64)
    processed = dict(raw)
    processed['images'], processed['camera_intrinsics'] = ImagePreprocessor(config.image_size)(raw['images'], raw['camera_intrinsics'])
    batch = bevformer_collate_fn([processed], config)
    before = batch['images'].clone()
    figures = []
    try:
        figures.append(plot_raw_sample(raw, show=False))
        figures.append(plot_preprocessed_sample(processed, config, show=False))
        stages = plot_model_batch(batch, config, show=False)
        figures.extend(stages.values())
        assert figures[0].axes[0].images[0].get_array().shape == (4, 6, 3)
        displayed = torch.as_tensor(figures[1].axes[0].images[0].get_array().copy())
        torch.testing.assert_close(displayed, torch.full((2, 3, 3), 128 / 255))
        assert 'padding' in stages['temporal_inputs'].axes[0].get_title()
        assert 'current' in stages['temporal_inputs'].axes[-1].get_title()
        for figure in (figures[0], figures[1], stages['camera_targets']):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            for upper, lower in zip(figure.axes[:3], figure.axes[3:6]):
                assert lower.title.get_window_extent(renderer).y1 + 10 < upper.get_window_extent(renderer).y0

        torch.testing.assert_close(batch['images'], before)
    finally:
        for figure in figures:
            plt.close(figure)

    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(tuple(plt.get_fignums())))
    saved = tmp_path / 'raw.png'
    assert plot_raw_sample(raw, savefig=saved) is None
    with Image.open(saved) as image:
        assert image.format == 'PNG'
        assert image.info['dpi'] == pytest.approx((300, 300), abs=0.01)

    assert len(shown) == 1 and len(shown[0]) == 1
    assert not plt.get_fignums()
    assert plot_model_batch(batch, config, savefig=tmp_path / 'batch.png') is None
    assert len(shown) == 2 and len(shown[-1]) == 3
    assert not plt.get_fignums()
    for name in ('temporal_inputs', 'camera_targets', 'bev_targets'):
        with Image.open(tmp_path / f'batch_{name}.png') as image:
            assert image.info['dpi'] == pytest.approx((300, 300), abs=0.01)


# Geometry

def test_geometry_visualizations_return_figures_without_writing_files() -> None:
    images = torch.zeros(6, 3, 8, 12, dtype=torch.uint8)
    pixels = torch.tensor([[[[3.0, 4.0], [100.0, 100.0]]]]).expand(6, 1, 2, 2)
    mask = torch.tensor([[[True, False]]]).expand(6, 1, 2)
    figure = plot_camera_reference_points(images, pixels, mask, show=False)
    assert len(figure.axes) == 6
    assert all(len(axis.collections[0].get_offsets()) == 1 for axis in figure.axes)
    plt.close(figure)
    figure = plot_bev_alignment(torch.zeros(2, 3, 4), torch.zeros(2, 3, 4), show=False)
    assert len(figure.axes) == 2
    plt.close(figure)


# Image encoder

def test_feature_preview_preserves_features() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from src.configs import DataConfig
    from src.utils.viz import plot_image_features

    model = ImageEncoder(ModelConfig(model_dim=16)).eval()
    images = torch.randn(1, 6, 3, 64, 96)
    with torch.no_grad():
        features = model(images)

    before = [level.clone() for level in features]
    figure = plot_image_features(images, features, DataConfig(image_size=(64, 96)), 'scratch', show=False)
    try:
        assert len(figure.axes) == 27
        assert 'scratch' in figure._suptitle.get_text()
        for actual, expected in zip(features, before):
            torch.testing.assert_close(actual, expected)

        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_class_colors_and_pca_features_preserve_information() -> None:
    from src.utils.viz import plot_bev_boxes, plot_bev_features, plot_camera_boxes

    boxes = torch.tensor([[0., 0., 10., 2., 4., 2., 0.], [2., 0., 10., 1., 1., 2., 0.]])
    labels = torch.tensor([0, 8])
    intrinsics = torch.tensor([[[10., 0., 20.], [0., 10., 20.], [0., 0., 1.]]])
    bev = plot_bev_boxes(boxes, labels=labels, show=False)
    camera = plot_camera_boxes(torch.zeros(1, 3, 40, 40), boxes, torch.eye(4)[None], intrinsics, labels=labels, show=False)
    features = torch.nn.functional.layer_norm(torch.randn(8, 8, 16), (16,)).permute(2, 0, 1)
    figure = plot_bev_features(features, show=False)
    try:
        assert bev.axes[0].lines[0].get_color() != bev.axes[0].lines[12].get_color()
        assert camera.axes[0].lines[0].get_color() == bev.axes[0].lines[0].get_color()
        assert figure.axes[0].images[0].get_array().std() > 0.1
        assert 'not semantic' in figure.axes[0].get_title()
    finally:
        for item in (bev, camera, figure):
            plt.close(item)


def test_video_frame_projects_boxes_on_synchronized_camera_panels(tmp_path: Path) -> None:
    config = DataConfig(image_size=(180, 320), mean=(0, 0, 0), std=(1, 1, 1), history_frames=0)
    boxes = torch.tensor([[0., 0., 10., 2., 4., 2., 0.]])
    labels = torch.tensor([0])
    target = {'boxes': boxes, 'labels': labels, 'rotations_ego': torch.eye(3)[None]}
    prediction = {'boxes': boxes.clone(), 'labels': labels.clone(), 'scores': torch.tensor([0.9])}
    images = torch.arange(1, 7).view(1, 1, 6, 1, 1, 1).expand(1, 1, 6, 3, 180, 320).float() / 8
    batch = {
        'images': images,
        'targets': [target],
        'camera_from_ego': torch.eye(4).expand(1, 1, 6, 4, 4),
        'camera_intrinsics': torch.tensor([[100., 0., 160.], [0., 100., 90.], [0., 0., 1.]]).expand(1, 1, 6, 3, 3)
    }
    frame = _comparison_frame(batch, prediction, config, "Synthetic projection check | frame 1/2", 0.3)
    assert frame.shape == (578, 1920, 3)
    expected_cameras = (
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
        'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT'
    )
    for position, camera_name in enumerate(expected_cameras):
        expected_pixel = int((CAMERA_CHANNELS.index(camera_name) + 1) * 255 / 8)
        y = 100 + position // 3 * 204
        for side in (0, 960):
            x = side + position % 3 * 320 + 10
            assert np.all(frame[y, x] == expected_pixel)

    left, right = frame[100:280, :320], frame[100:280, 960:1280]
    left_colored = np.ptp(left.astype(int), axis=-1) > 30
    right_colored = np.ptp(right.astype(int), axis=-1) > 30
    assert left_colored.sum() > right_colored.sum() > 0
    assert np.array_equal(left[0, 10], right[0, 10])
    assert torch.equal(images, batch['images'])
    assert cv2.imwrite(str(tmp_path / 'comparison.png'), frame)
    bev_frame = _bev_camera_frame(batch, prediction, config, "Synthetic projection check | frame 1/2", 0.3)
    assert bev_frame.shape == (578, 1368, 3)
    assert np.array_equal(bev_frame[76:484, 408:], frame[76:484, 960:])
    assert np.ptp(bev_frame[76:484, :408]) > 0
    assert cv2.imwrite(str(tmp_path / 'bev-camera.png'), bev_frame)
    before = set(plt.get_fignums())
    figure = plot_bev_camera_predictions(batch, prediction, config, show=False)
    try:
        assert len(figure.axes) == 1
        assert len(set(plt.get_fignums()) - before) == 1
    finally:
        plt.close(figure)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('renderer', ['boxes', 'references'])
def test_camera_panels_follow_named_order_with_reordered_inputs(renderer: str) -> None:
    from src.utils.viz import CAMERA_DISPLAY_ORDER, plot_camera_boxes

    names = tuple(reversed(CAMERA_CHANNELS))
    images = torch.arange(6).view(6, 1, 1, 1).expand(6, 3, 8, 12).float() / 6
    if renderer == 'boxes':
        figure = plot_camera_boxes(
            images,
            torch.empty(0, 7),
            torch.eye(4).expand(6, 4, 4),
            torch.eye(3).expand(6, 3, 3),
            camera_names=names,
            show=False
        )
    else:
        figure = plot_camera_reference_points(
            images,
            torch.zeros(6, 1, 2),
            torch.zeros(6, 1, dtype=torch.bool),
            camera_names=names,
            show=False
        )

    try:
        for axis, name in zip(figure.axes, CAMERA_DISPLAY_ORDER):
            assert axis.get_title() == name
            assert np.allclose(axis.images[0].get_array(), names.index(name) / 6)

    finally:
        plt.close(figure)
