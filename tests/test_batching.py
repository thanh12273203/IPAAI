from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import pytest

import torch

from src.configs import DataConfig
from src.utils.data import CAMERA_CHANNELS, bevformer_collate_fn, decode_boxes, move_batch_to_device, prepare_detection_targets
from src.utils.geometry import box_corners, pose_to_matrix, project_box_edges


def _targets(count: int = 1) -> Dict[str, Any]:
    return {
        'centers_global': torch.tensor([[10., 2., 0.]]).repeat(count, 1),
        'sizes_wlh': torch.tensor([[2., 4., 1.5]]).repeat(count, 1),
        'rotations_global_wxyz': torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1),
        'labels': torch.zeros(count, dtype=torch.int64),
        'annotation_tokens': [str(index) for index in range(count)]
    }


def _sample(history: int, count: int) -> Dict[str, Any]:
    time = history + 1
    poses = {'translation': torch.zeros(time, 3), 'rotation_wxyz': torch.tensor([1., 0., 0., 0.]).repeat(time, 1)}
    cameras = {'translation': torch.zeros(time, 6, 3), 'rotation_wxyz': torch.tensor([1., 0., 0., 0.]).repeat(time, 6, 1)}
    return {
        'images': torch.zeros(time, 6, 3, 2, 3),
        'camera_channels': CAMERA_CHANNELS,
        'history_valid_mask': torch.ones(history, dtype=torch.bool),
        'camera_intrinsics': torch.eye(3).repeat(time, 6, 1, 1),
        'ego_poses': poses, 'camera_extrinsics': cameras, 'camera_ego_poses': cameras,
        'sample_token': str(count), 'scene_token': 'scene',
        'targets': _targets(count), 'lidar_path': '/auxiliary/lidar.bin'
    }


def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    config = DataConfig()
    path = tmp_path / 'data.json'
    config.save(path)
    assert DataConfig.load(path) == config
    for options in ({'history_frames': 4}, {'std': (1, 0, 1)}, {'image_size': (0, 2)}, {'center_range': (0,) * 6}, {'box_encoding': 'unknown'}):
        with pytest.raises(ValueError):
            replace(config, **options)


@pytest.mark.parametrize('history', [0, 3])
def test_batch_variable_targets_and_transfer(history: int) -> None:
    config = DataConfig(history_frames=history, image_size=(2, 3))
    batch = bevformer_collate_fn([_sample(history, 0), _sample(history, 2)], config)
    assert batch['images'].shape == (2, history + 1, 6, 3, 2, 3)
    assert [len(target['boxes']) for target in batch['targets']] == [0, 2]
    assert batch['targets'][0]['encoded_boxes'].shape == (0, 8)
    assert batch['previous_valid_mask'][:, 0].sum() == 0
    moved = move_batch_to_device(batch, 'cpu')
    assert moved['lidar_path'] == ['/auxiliary/lidar.bin'] * 2
    assert moved['sample_tokens'] == ['0', '2']
    assert moved['camera_from_ego'].dtype == torch.float32


def test_batch_padding_and_motion_direction() -> None:
    sample = _sample(3, 1)
    sample['history_valid_mask'] = torch.tensor([False, True, True])
    sample['ego_poses']['translation'][:, 0] = torch.tensor([0., 0., 1., 2.])
    batch = bevformer_collate_fn([sample], DataConfig(image_size=(2, 3)))
    assert batch['previous_valid_mask'].tolist() == [[False, False, True, True]]
    torch.testing.assert_close(batch['previous_from_current'][0, :, 0, 3], torch.tensor([0., 0., 1., 1.]))
    sample['history_valid_mask'] = torch.tensor([True, False, True])
    with pytest.raises(ValueError, match='padding'):
        bevformer_collate_fn([sample], DataConfig(image_size=(2, 3)))


def test_targets_rotated_ego_filter_and_roundtrip() -> None:
    pose = pose_to_matrix(torch.tensor([10., 0., 0.]), torch.tensor([2 ** -0.5, 0., 0., 2 ** -0.5]))
    raw = _targets(2)
    raw['centers_global'][1, 0] = 1000
    with torch.autocast('cpu', dtype=torch.bfloat16):
        target = prepare_detection_targets(raw, pose, DataConfig())

    assert target['selection_mask'].tolist() == [True, False]
    assert target['encoded_boxes'].dtype == torch.float32
    torch.testing.assert_close(target['boxes'][0, :3], torch.tensor([2., 0., 0.]), atol=1e-5, rtol=0)
    assert target['boxes'][0, 6].item() == pytest.approx(-torch.pi / 2)
    torch.testing.assert_close(decode_boxes(target['encoded_boxes'], DataConfig().center_range), target['boxes'], atol=1e-5, rtol=1e-5)
    assert raw['centers_global'][0, 0] == 10


@pytest.mark.parametrize('field,value', [('sizes_wlh', -1.), ('centers_global', float('nan')), ('labels', 10)])
def test_invalid_targets_fail(field: str, value: float) -> None:
    target = _targets()
    target[field].fill_(value)
    with pytest.raises(ValueError):
        prepare_detection_targets(target, torch.eye(4), DataConfig())


def test_box_dimensions_and_clipped_projection() -> None:
    boxes = torch.tensor([[0., 0., 1., 2., 4., 4.], [0., 0., -5., 2., 4., 2.]])
    boxes = torch.cat([boxes, torch.zeros(2, 1)], dim=1)
    corners = box_corners(boxes)
    torch.testing.assert_close(corners[0, 0], torch.tensor([2., 1., -1.]))
    intrinsics = torch.tensor([[[10., 0., 20.], [0., 10., 20.], [0., 0., 1.]]])
    segments, visible = project_box_edges(corners, torch.eye(4)[None], intrinsics, (40, 40))
    assert visible[0, 0].any()
    assert not visible[0, 1].any()
    assert torch.isfinite(segments).all()
    assert (segments[visible] >= 0).all() and (segments[visible] <= 39.0001).all()


def test_box_diagnostic_figures() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from src.utils.viz import plot_bev_boxes, plot_camera_boxes

    boxes = torch.tensor([[0., 0., 10., 2., 4., 2., 0.]])
    intrinsics = torch.tensor([[[10., 0., 20.], [0., 10., 20.], [0., 0., 1.]]])
    bev = plot_bev_boxes(boxes)
    camera = plot_camera_boxes(torch.zeros(1, 3, 40, 40), boxes, torch.eye(4)[None], intrinsics)
    try:
        assert len(bev.axes[0].lines) == 12
        assert len(camera.axes[0].lines) == 12
        bev.canvas.draw()
        camera.canvas.draw()
    finally:
        plt.close(bev)
        plt.close(camera)


def test_batch_rejects_unprocessed_images_and_mismatched_poses() -> None:
    sample = _sample(0, 1)
    config = DataConfig(history_frames=0, image_size=(2, 3))
    sample['images'] = sample['images'].to(torch.uint8)
    with pytest.raises(ValueError, match='preprocessed'):
        bevformer_collate_fn([sample], config)

    sample['images'] = sample['images'].float()
    sample['camera_ego_poses'] = {'translation': torch.zeros(1, 3), 'rotation_wxyz': torch.tensor([[1., 0., 0., 0.]])}
    with pytest.raises(ValueError, match='camera_ego_poses'):
        bevformer_collate_fn([sample], config)


def test_pipeline_visualizations_preserve_inputs_and_mark_padding() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from src.utils.data import ImagePreprocessor
    from src.utils.viz.example import plot_model_batch, plot_preprocessed_sample, plot_raw_sample

    config = DataConfig(image_size=(2, 3))
    raw = _sample(3, 1)
    raw['images'] = torch.full((4, 6, 3, 4, 6), 128, dtype=torch.uint8)
    raw['history_valid_mask'] = torch.zeros(3, dtype=torch.bool)
    raw['timestamps'] = torch.zeros(4, dtype=torch.int64)
    processed = dict(raw)
    processed['images'], processed['camera_intrinsics'] = ImagePreprocessor(config.image_size)(raw['images'], raw['camera_intrinsics'])
    batch = bevformer_collate_fn([processed], config)
    before = batch['images'].clone()
    figures = []
    try:
        figures.append(plot_raw_sample(raw))
        figures.append(plot_preprocessed_sample(processed, config))
        stages = plot_model_batch(batch, config)
        figures.extend(stages.values())
        assert figures[0].axes[0].images[0].get_array().shape == (4, 6, 3)
        displayed = torch.as_tensor(figures[1].axes[0].images[0].get_array().copy())
        torch.testing.assert_close(displayed, torch.full((2, 3, 3), 128 / 255))
        assert 'padding' in stages['temporal_inputs'].axes[0].get_title()
        assert 'current' in stages['temporal_inputs'].axes[-1].get_title()
        torch.testing.assert_close(batch['images'], before)
    finally:
        for figure in figures:
            plt.close(figure)
