import json
import os
import pickle
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import cv2
import pytest
from PIL import Image
from nuscenes.utils.splits import create_splits_scenes

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset

from src.configs import BEVFormerTrainConfig, DataConfig, ModelConfig
from src.engine import (
    BEVFormerTrainer,
    TemporalBEVState,
    export_comparison_video,
    load_bevformer_inference,
    select_overfit_samples,
    select_overfit_scene
)
from src.models import BEVFormer
from src.utils.data import (
    CAMERA_CHANNELS,
    DETECTION_CLASSES,
    ImagePreprocessor,
    NuScenesDataset,
    SceneReference,
    SceneSplitManifest,
    bevformer_collate_fn,
    build_nuscenes_manifest,
    build_scene_split_manifest,
    decode_boxes,
    iter_metadata_records,
    load_scene_split_manifest,
    move_batch_to_device,
    prepare_detection_targets,
    resize_intrinsics,
    resolve_official_train_scenes,
    save_scene_split_manifest,
    validate_scene_split_manifest
)
from src.utils.geometry import pose_to_matrix


# Transforms

def test_resize_normalizes_rgb_and_preserves_leading_axes() -> None:
    rgb = torch.tensor([0, 128, 255], dtype=torch.uint8).view(1, 1, 3, 1, 1)
    images = rgb.expand(2, 6, 3, 6, 8).clone()
    intrinsics = torch.tensor([[10.0, 2.0, 4.0], [0.0, 12.0, 3.0], [0.0, 0.0, 1.0]])
    intrinsics = intrinsics.expand(2, 6, 3, 3).clone()
    original_images, original_intrinsics = images.clone(), intrinsics.clone()
    transform = ImagePreprocessor(
        (3, 4),
        mean=(0.1, 0.2, 0.3),
        std=(0.5, 1.0, 2.0)
    )
    output, scaled = transform(images, intrinsics)

    assert output.shape == (2, 6, 3, 3, 4)
    expected = rgb.float() / 255 - torch.tensor([0.1, 0.2, 0.3]).view(1, 1, 3, 1, 1)
    expected = expected / torch.tensor([0.5, 1.0, 2.0]).view(1, 1, 3, 1, 1)
    torch.testing.assert_close(output, expected.expand_as(output))
    torch.testing.assert_close(
        scaled[0, 0],
        torch.tensor([[5.0, 1.0, 2.0], [0.0, 6.0, 1.5], [0.0, 0.0, 1.0]])
    )
    assert output.dtype == scaled.dtype == torch.float32
    assert torch.equal(images, original_images)
    assert torch.equal(intrinsics, original_intrinsics)
    assert torch.equal(transform(images, intrinsics)[0], output)


@pytest.mark.parametrize('output_size', [(450, 800), (64, 112), (32, 64)])
def test_uint8_resize_preserves_rgb_bounds_and_in_range_values(output_size: Tuple[int, int]) -> None:
    images = torch.tensor([0, 128, 255], dtype=torch.uint8).view(1, 3, 1, 1).expand(1, 3, 900, 1600)
    transform = ImagePreprocessor(output_size)
    raw = F.interpolate(
        images.float() / 255,
        size=output_size,
        mode='bilinear',
        align_corners=False,
        antialias=True
    )
    rgb, _ = transform.resize_rgb(images, torch.eye(3)[None])
    assert torch.isfinite(rgb).all()
    assert rgb.min() >= 0 and rgb.max() <= 1
    in_range = (raw >= 0) & (raw <= 1)
    assert torch.equal(rgb[in_range], raw[in_range])
    assert (rgb[raw > 1] == 1).all()
    assert (rgb[raw < 0] == 0).all()
    assert torch.isfinite(transform(images, torch.eye(3)[None])[0]).all()


def test_intrinsic_scaling_uses_independent_height_width_ratios() -> None:
    intrinsics = torch.tensor([[20.0, 2.0, 10.0], [0.0, 30.0, 5.0], [0.0, 0.0, 1.0]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        scaled = resize_intrinsics(intrinsics, (10, 20), (3, 8))

    torch.testing.assert_close(
        scaled,
        torch.tensor([[8.0, 0.8, 4.0], [0.0, 9.0, 1.5], [0.0, 0.0, 1.0]])
    )
    assert scaled.dtype == torch.float32


@pytest.mark.parametrize('size', [(0, 8), (2.5, 8)])
def test_invalid_output_size_fails(size: Tuple) -> None:
    with pytest.raises(ValueError, match='positive integer'):
        ImagePreprocessor(size)


@pytest.mark.parametrize('std', [(1, float('nan'), 1), (1, 2)])
def test_invalid_normalization_fails(std: Tuple) -> None:
    with pytest.raises(ValueError, match='std'):
        ImagePreprocessor(std=std)


def test_rejects_float_images_and_mismatched_intrinsics() -> None:
    transform = ImagePreprocessor()
    with pytest.raises(ValueError, match='uint8'):
        transform(torch.zeros(6, 3, 4, 8), torch.eye(3).expand(6, 3, 3))

    with pytest.raises(ValueError, match='leading dimensions'):
        transform(torch.zeros(6, 3, 4, 8, dtype=torch.uint8), torch.eye(3))


# Batching

def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    config = DataConfig()
    path = tmp_path / 'data.json'
    config.save(path)
    assert DataConfig.load(path) == config
    for options in ({'history_frames': 4}, {'std': (1, 0, 1)}, {'image_size': (0, 2)}, {'center_range': (0,) * 6}, {'box_encoding': 'unknown'}):
        with pytest.raises(ValueError):
            replace(config, **options)


@pytest.mark.parametrize('history', [0, 3])
def test_batch_variable_targets_and_transfer(sample_factory: Callable, history: int) -> None:
    config = DataConfig(history_frames=history, image_size=(2, 3))
    batch = bevformer_collate_fn([sample_factory(history, 0), sample_factory(history, 2)], config)
    assert batch['images'].shape == (2, history + 1, 6, 3, 2, 3)
    assert [len(target['boxes']) for target in batch['targets']] == [0, 2]
    assert batch['targets'][0]['encoded_boxes'].shape == (0, 8)
    assert batch['previous_valid_mask'][:, 0].sum() == 0
    moved = move_batch_to_device(batch, 'cpu')
    assert moved['lidar_path'] == ['/auxiliary/lidar.bin'] * 2
    assert moved['sample_tokens'] == ['0', '2']
    assert moved['camera_from_ego'].dtype == torch.float32


def test_batch_padding_and_motion_direction(sample_factory: Callable) -> None:
    sample = sample_factory(3, 1)
    sample['history_valid_mask'] = torch.tensor([False, True, True])
    sample['ego_poses']['translation'][:, 0] = torch.tensor([0., 0., 1., 2.])
    batch = bevformer_collate_fn([sample], DataConfig(image_size=(2, 3)))
    assert batch['previous_valid_mask'].tolist() == [[False, False, True, True]]
    torch.testing.assert_close(batch['previous_from_current'][0, :, 0, 3], torch.tensor([0., 0., 1., 1.]))
    sample['history_valid_mask'] = torch.tensor([True, False, True])
    with pytest.raises(ValueError, match='padding'):
        bevformer_collate_fn([sample], DataConfig(image_size=(2, 3)))


def test_targets_rotated_ego_filter_and_roundtrip(sample_factory: Callable) -> None:
    pose = pose_to_matrix(torch.tensor([10., 0., 0.]), torch.tensor([2 ** -0.5, 0., 0., 2 ** -0.5]))
    raw = sample_factory(0, 2)['targets']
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
def test_invalid_targets_fail(sample_factory: Callable, field: str, value: float) -> None:
    target = sample_factory(0, 1)['targets']
    target[field].fill_(value)
    with pytest.raises(ValueError):
        prepare_detection_targets(target, torch.eye(4), DataConfig())


def test_batch_rejects_unprocessed_images_and_mismatched_poses(sample_factory: Callable) -> None:
    sample = sample_factory(0, 1)
    config = DataConfig(history_frames=0, image_size=(2, 3))
    sample['images'] = sample['images'].to(torch.uint8)
    with pytest.raises(ValueError, match='preprocessed'):
        bevformer_collate_fn([sample], config)

    sample['images'] = sample['images'].float()
    sample['camera_ego_poses'] = {'translation': torch.zeros(1, 3), 'rotation_wxyz': torch.tensor([[1., 0., 0., 0.]])}
    with pytest.raises(ValueError, match='camera_ego_poses'):
        bevformer_collate_fn([sample], config)


# nuScenes dataset

def _write_tables(root: Path, tables: Dict[str, Any]) -> None:
    metadata = root / 'v1.0-trainval'
    metadata.mkdir(exist_ok=True)
    for name, records in tables.items():
        (metadata / f'{name}.json').write_text(
            json.dumps(records),
            encoding='utf-8'
        )


@pytest.fixture
def dataset_files(tmp_path: Path) -> Tuple[Path, SceneSplitManifest, Dict[str, List]]:
    tables = {
        name: [] for name in (
            'scene',
            'sample',
            'sensor',
            'calibrated_sensor',
            'sample_data',
            'ego_pose',
            'sample_annotation',
            'instance',
            'category'
        )
    }
    channels = CAMERA_CHANNELS + ('LIDAR_TOP',)
    for view, channel in enumerate(channels):
        tables['sensor'].append(
            {
                'token': channel,
                'channel': channel,
                'modality': 'lidar' if channel == 'LIDAR_TOP' else 'camera'
            }
        )
        tables['calibrated_sensor'].append(
            {
                'token': f'cal-{channel}',
                'sensor_token': channel,
                'translation': [view, 0, 1],
                'rotation': [1, 0, 0, 0],
                'camera_intrinsic': [[10, 0, 2], [0, 12, 1], [0, 0, 1]]
            }
        )

    for scene_index, count in enumerate([5, 2, 1]):
        scene_token = f'scene-{scene_index}'
        tokens = [f'{scene_token}-{frame}' for frame in range(count)]
        tables['scene'].append(
            {
                'token': scene_token,
                'name': scene_token,
                'first_sample_token': tokens[0],
                'last_sample_token': tokens[-1],
                'nbr_samples': count
            }
        )
        for frame, token in enumerate(tokens):
            timestamp = (scene_index * 10 + frame + 1) * 500000
            tables['sample'].append(
                {
                    'token': token,
                    'scene_token': scene_token,
                    'timestamp': timestamp,
                    'prev': tokens[frame - 1] if frame else '',
                    'next': tokens[frame + 1] if frame + 1 < count else ''
                }
            )
            for view, channel in enumerate(channels):
                filename = f'samples/{token}-{channel}.png'
                path = tmp_path / filename
                path.parent.mkdir(exist_ok=True)
                if channel == 'LIDAR_TOP':
                    path.write_bytes(b'auxiliary lidar; never read by model')
                else:
                    Image.new('RGB', (4, 3), (frame * 10 + view, 20, 30)).save(path)

                pose_token = f'pose-{token}-{channel}'
                tables['ego_pose'].append(
                    {
                        'token': pose_token,
                        'translation': [frame, view, 0],
                        'rotation': [1, 0, 0, 0],
                        'timestamp': timestamp + view
                    }
                )
                tables['sample_data'].append(
                    {
                        'token': f'data-{token}-{channel}',
                        'sample_token': token,
                        'calibrated_sensor_token': f'cal-{channel}',
                        'ego_pose_token': pose_token,
                        'filename': filename,
                        'is_key_frame': True,
                        'timestamp': timestamp + view,
                        'width': 4,
                        'height': 3,
                        'prev': 'missing-non-keyframe',
                        'next': 'missing-non-keyframe'
                    }
                )

    # Sweep metadata intentionally references a file and calibration not installed
    tables['sample_data'].append(
        {
            'token': 'missing-non-keyframe',
            'sample_token': 'scene-0-0',
            'is_key_frame': False,
            'filename': 'sweeps/not-installed.bin'
        }
    )
    tables['category'] = [
        {'token': 'car-category', 'name': 'vehicle.car'},
        {'token': 'ignored-category', 'name': 'animal'}
    ]
    tables['instance'] = [
        {'token': 'car-instance', 'category_token': 'car-category'},
        {'token': 'ignored-instance', 'category_token': 'ignored-category'}
    ]
    for instance in tables['instance']:
        tables['sample_annotation'].append(
            {
                'token': f"ann-{instance['token']}",
                'sample_token': 'scene-0-3',
                'instance_token': instance['token'],
                'num_lidar_pts': 1,
                'num_radar_pts': 0,
                'translation': [100, 200, 3],
                'size': [2, 4, 1.5],
                'rotation': [1, 0, 0, 0]
            }
        )

    references = [SceneReference(f'scene-{i}', f'scene-{i}') for i in range(3)]
    manifest = SceneSplitManifest(
        dataset_version='v1.0-trainval',
        seed=42,
        subset_size=3,
        validation_fraction=1 / 3,
        selected_scenes=references,
        train_scenes=references[:2],
        validation_scenes=references[2:]
    )
    _write_tables(tmp_path, tables)
    return tmp_path, manifest, tables


def test_manifest_partition_loading_and_pickle(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    path = save_scene_split_manifest(manifest, root / 'manifest.json')
    train = NuScenesDataset(root, path)
    validation = NuScenesDataset(root, path, split='validation')

    assert len(train) == 7
    assert len(validation) == 1
    assert set(train.sample_tokens).isdisjoint(validation.sample_tokens)
    restored = pickle.loads(pickle.dumps(train))
    assert restored[0]['sample_token'] == train[0]['sample_token']


@pytest.mark.parametrize(
    ('index', 'mask', 'tokens'),
    [
        (0, [False, False, False], ['scene-0-0'] * 4),
        (1, [False, False, True], ['scene-0-0'] * 3 + ['scene-0-1']),
        (3, [True, True, True], [f'scene-0-{i}' for i in range(4)]),
        (5, [False, False, False], ['scene-1-0'] * 4)
    ]
)
def test_temporal_history_and_scene_reset(
    dataset_files: Tuple,
    index: int,
    mask: List[bool],
    tokens: List[str]
) -> None:
    root, manifest, _ = dataset_files
    item = NuScenesDataset(root, manifest)[index]

    assert item['frame_sample_tokens'] == tokens
    assert item['history_valid_mask'].tolist() == mask
    assert item['sample_token'] == tokens[-1]
    assert item['images'].shape == (4, 6, 3, 3, 4)
    assert item['images'].dtype == torch.uint8
    for frame, token in enumerate(tokens):
        number = int(token.rsplit('-', 1)[1])
        assert item['images'][frame, :, 0, 0, 0].tolist() == [
            number * 10 + v for v in range(6)
        ]


def test_calibration_capture_times_and_auxiliary_lidar(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    item = NuScenesDataset(root, manifest, history_frames=0)[3]

    assert item['history_valid_mask'].shape == (0,)
    assert item['images'].shape[0] == 1
    assert item['camera_channels'] == CAMERA_CHANNELS
    assert item['camera_intrinsics'].dtype == torch.float32
    assert item['camera_intrinsics'][0, 0].tolist() == [
        [10, 0, 2],
        [0, 12, 1],
        [0, 0, 1]
    ]
    assert item['camera_extrinsics']['translation'][0, 2].tolist() == [2, 0, 1]
    assert item['camera_ego_poses']['translation'][0, 2].tolist() == [3, 2, 0]
    assert item['ego_poses']['translation'][0].tolist() == [3, 6, 0]
    assert item['camera_timestamps'][0, 2].item() == 2000002
    assert item['ego_pose_timestamps'][0].item() == 2000006
    assert item['lidar_token'] == 'data-scene-0-3-LIDAR_TOP'
    assert Path(item['lidar_path']).is_file()
    assert 'lidar_points' not in item


def test_targets_are_current_global_boxes_and_support_empty(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    dataset = NuScenesDataset(root, manifest)
    target = dataset[3]['targets']

    assert target['labels'].tolist() == [DETECTION_CLASSES.index('car')]
    assert target['centers_global'].tolist() == [[100, 200, 3]]
    assert target['sizes_wlh'].tolist() == [[2, 4, 1.5]]
    assert target['rotations_global_wxyz'].tolist() == [[1, 0, 0, 0]]

    # History contains a car, but the current frame has no annotations
    empty = dataset[4]['targets']
    assert empty['centers_global'].shape == (0, 3)
    assert empty['rotations_global_wxyz'].shape == (0, 4)
    assert empty['labels'].shape == (0,)


def test_optional_preprocessing_preserves_metadata_and_history(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    raw = NuScenesDataset(root, manifest)[1]
    dataset = NuScenesDataset(
        root,
        manifest,
        image_transform=ImagePreprocessor((6, 8), mean=(0, 0, 0), std=(1, 1, 1))
    )
    item = pickle.loads(pickle.dumps(dataset))[1]

    assert item['images'].shape == (4, 6, 3, 6, 8)
    assert item['images'].dtype == torch.float32
    torch.testing.assert_close(
        item['images'][..., 0, 0],
        raw['images'][..., 0, 0].float() / 255
    )
    torch.testing.assert_close(
        item['camera_intrinsics'][0, 0],
        torch.tensor([[20.0, 0.0, 4.0], [0.0, 24.0, 2.0], [0.0, 0.0, 1.0]])
    )
    assert torch.equal(item['history_valid_mask'], raw['history_valid_mask'])
    assert item['frame_sample_tokens'] == raw['frame_sample_tokens']
    assert item['camera_paths'] == raw['camera_paths']
    assert item['lidar_token'] == raw['lidar_token']
    for name in ('camera_extrinsics', 'camera_ego_poses', 'ego_poses'):
        for field in raw[name]:
            assert torch.equal(item[name][field], raw[name][field])


@pytest.mark.parametrize('channel', ['CAM_FRONT', 'LIDAR_TOP'])
def test_required_keyframe_file_missing_fails(dataset_files: Tuple, channel: str) -> None:
    root, manifest, _ = dataset_files
    (root / 'samples' / f'scene-0-0-{channel}.png').unlink()
    with pytest.raises(FileNotFoundError, match=channel):
        NuScenesDataset(root, manifest)


def test_unselected_sensor_files_are_not_required(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    (root / 'samples' / 'scene-2-0-CAM_FRONT.png').unlink()
    assert len(NuScenesDataset(root, manifest)) == 7


@pytest.mark.parametrize(
    ('fault', 'message'),
    [
        ('cross_scene', 'scene boundary'),
        ('cycle', 'Cycle'),
        ('prev', 'previous sample'),
        ('count', 'count mismatch'),
        ('timestamp', 'timestamp'),
        ('missing_camera', 'missing keyframe channels'),
        ('duplicate_camera', 'Duplicate keyframe'),
        ('identity', 'identity mismatch')
    ]
)
def test_invalid_metadata_rejected(dataset_files: Tuple, fault: str, message: str) -> None:
    root, manifest, tables = dataset_files
    if fault == 'cross_scene':
        tables['sample'][4]['next'] = 'scene-1-0'
    elif fault == 'cycle':
        tables['sample'][4]['next'] = 'scene-0-0'
    elif fault == 'prev':
        tables['sample'][1]['prev'] = ''
    elif fault == 'count':
        tables['scene'][0]['nbr_samples'] = 20
    elif fault == 'timestamp':
        tables['sample'][1]['timestamp'] = tables['sample'][0]['timestamp']
    elif fault == 'missing_camera':
        tables['sample_data'].pop(0)
    elif fault == 'duplicate_camera':
        tables['sample_data'].append(dict(tables['sample_data'][0]))
    elif fault == 'identity':
        tables['scene'][0]['name'] = 'wrong'

    _write_tables(root, tables)
    with pytest.raises(ValueError, match=message):
        NuScenesDataset(root, manifest)


@pytest.mark.parametrize('invalid_size', [[0, 4, 2], [float('nan'), 4, 2]])
def test_invalid_boxes_fail(dataset_files: Tuple, invalid_size: List[float]) -> None:
    root, manifest, tables = dataset_files
    tables['sample_annotation'][0]['size'] = invalid_size
    _write_tables(root, tables)
    with pytest.raises(ValueError, match='dimensions|finite'):
        NuScenesDataset(root, manifest)[3]


@pytest.mark.parametrize('content', ['{}', '[{},]', '[{}', '[3]', '[] trailing'])
def test_streaming_reader_rejects_malformed_tables(
    tmp_path: Path,
    content: str
) -> None:
    path = tmp_path / 'table.json'
    path.write_text(content, encoding='utf-8')
    with pytest.raises(ValueError):
        list(iter_metadata_records(path))


def test_streaming_reader_handles_chunk_boundaries(tmp_path: Path) -> None:
    records = [{'token': 'x' * (1024 * 1024 + 7)}, {'token': 'last'}]
    path = tmp_path / 'table.json'
    path.write_text(json.dumps(records), encoding='utf-8')
    assert list(iter_metadata_records(path)) == records


# nuScenes splits

def _official_train_scenes(count: int = 12) -> List[Dict[str, str]]:
    return [
        {'name': f'scene-{index:04d}', 'token': f'token-{index:04d}'}
        for index in range(count)
    ]


def test_scene_split_rejects_duplicate_official_scene_name() -> None:
    scenes = _official_train_scenes()
    scenes.append({'name': scenes[0]['name'], 'token': 'different-token'})

    with pytest.raises(ValueError, match='duplicate scene names'):
        build_scene_split_manifest(scenes, subset_size=8)


def test_scene_split_rejects_partition_overlap() -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8,
        validation_fraction=0.25,
        seed=9
    )
    overlapping_validation = [manifest.train_scenes[0]]
    overlapping_manifest = replace(
        manifest,
        validation_scenes=overlapping_validation
    )

    with pytest.raises(ValueError, match='overlap'):
        validate_scene_split_manifest(overlapping_manifest)


def test_scene_split_rejects_subset_larger_than_official_training_set() -> None:
    with pytest.raises(ValueError, match='exceeds'):
        build_scene_split_manifest(_official_train_scenes(4), subset_size=5)


def test_scene_split_rejects_invalid_manifest_json(tmp_path: Path) -> None:
    path = tmp_path / 'invalid.json'
    path.write_text('{not valid json', encoding='utf-8')

    with pytest.raises(ValueError, match='Invalid JSON'):
        load_scene_split_manifest(path)


@pytest.fixture
def scene_table() -> List[Dict[str, str]]:
    splits = create_splits_scenes()
    return [
        {'name': name, 'token': f'token-{name}'}
        for name in splits['train'] + splits['val']
    ]


def test_official_resolution_excludes_validation_and_ignores_order(
    scene_table: List[Dict[str, str]]
) -> None:
    resolved = resolve_official_train_scenes(scene_table)
    splits = create_splits_scenes()

    assert resolved == resolve_official_train_scenes(
        list(reversed(scene_table))
    )
    assert {scene['name'] for scene in resolved} == set(splits['train'])
    assert {scene['name'] for scene in resolved}.isdisjoint(splits['val'])
    assert all(scene['token'] == f"token-{scene['name']}" for scene in resolved)


def test_missing_official_training_scene_fails_before_selection(
    scene_table: List[Dict[str, str]]
) -> None:
    with pytest.raises(ValueError, match='Missing official training scenes'):
        resolve_official_train_scenes(scene_table[1:])


@pytest.mark.parametrize('field', ['name', 'token'])
def test_official_resolution_rejects_duplicate_identities(
    scene_table: List[Dict[str, str]],
    field: str
) -> None:
    # Include an identity collision with a held-out scene, not just within train.
    scene_table[-1][field] = scene_table[0][field]
    with pytest.raises(ValueError, match='duplicate scene'):
        resolve_official_train_scenes(scene_table)


@pytest.mark.parametrize('partition', ['validation_scenes'])
def test_wrong_name_for_selected_token_is_rejected(
    tmp_path: Path,
    partition: str
) -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8
    )
    payload = manifest.to_dict()
    payload[partition][0]['name'] = 'wrong-name'

    with pytest.raises(ValueError, match='name/token mismatch'):
        SceneSplitManifest.from_dict(payload)

    altered = list(getattr(manifest, partition))
    altered[0] = SceneReference('wrong-name', altered[0].token)
    with pytest.raises(ValueError, match='name/token mismatch'):
        save_scene_split_manifest(
            replace(manifest, **{partition: altered}),
            tmp_path / 'bad.json'
        )


def test_build_from_metadata_reproducible_and_persisted(
    tmp_path: Path,
    scene_table: List[Dict[str, str]]
) -> None:
    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    scene_path = metadata_dir / 'scene.json'
    scene_path.write_text(json.dumps(scene_table), encoding='utf-8')
    first = build_nuscenes_manifest(tmp_path)
    scene_path.write_text(
        json.dumps(list(reversed(scene_table))),
        encoding='utf-8'
    )
    second = build_nuscenes_manifest(tmp_path)
    save_scene_split_manifest(first, tmp_path / 'first.json')
    save_scene_split_manifest(second, tmp_path / 'second.json')

    assert first == second
    train_tokens = {scene.token for scene in first.train_scenes}
    validation_tokens = {scene.token for scene in first.validation_scenes}
    assert train_tokens.isdisjoint(validation_tokens)
    assert train_tokens | validation_tokens == {scene.token for scene in first.selected_scenes}
    validate_scene_split_manifest(first)
    assert len(first.selected_scenes) == 200
    assert len(first.validation_scenes) == 20
    assert len(first.train_scenes) == 180
    assert {scene.name for scene in first.selected_scenes} <= set(
        create_splits_scenes()['train']
    )
    assert (tmp_path / 'first.json').read_bytes() == (
        tmp_path / 'second.json'
    ).read_bytes()
    assert load_scene_split_manifest(tmp_path / 'first.json') == first


@pytest.mark.parametrize('version', ['v1.0-mini', '../outside'])
def test_build_rejects_unsupported_versions(
    tmp_path: Path,
    version: str
) -> None:
    with pytest.raises(ValueError, match='Only dataset_version'):
        build_nuscenes_manifest(tmp_path, dataset_version=version)


def test_build_reports_missing_or_malformed_scene_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_nuscenes_manifest(tmp_path)

    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    scene_path = metadata_dir / 'scene.json'
    scene_path.write_text('{invalid', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid JSON scene metadata'):
        build_nuscenes_manifest(tmp_path)

    scene_path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='sequence of scene records'):
        build_nuscenes_manifest(tmp_path)


def test_manifest_cli_and_overwrite_policy(
    tmp_path: Path,
    scene_table: List[Dict[str, str]]
) -> None:
    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    (metadata_dir / 'scene.json').write_text(
        json.dumps(scene_table),
        encoding='utf-8'
    )
    output = tmp_path / 'manifest.json'
    repo_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        'scripts/build_manifest.py',
        '--dataroot',
        str(tmp_path),
        '--output',
        str(output),
        '--subset-size',
        '10',
        '--validation-fraction',
        '0.2',
        '--seed',
        '17'
    ]
    environment = dict(os.environ, PYTHONPATH=str(repo_root))
    result = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert '10 scenes (8 train, 2 model-validation)' in result.stdout
    assert load_scene_split_manifest(output).seed == 17
    original = output.read_bytes()
    repeated = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert repeated.returncode != 0
    assert output.read_bytes() == original
    overwritten = subprocess.run(
        command + ['--overwrite'],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert overwritten.returncode == 0, overwritten.stderr
    assert output.read_bytes() == original


# Overfit

class Samples(Dataset):
    def __init__(self) -> None:
        self.reads = []

    def __len__(self) -> int:
        return 10

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads.append(index)
        return {'sample_token': str(index), 'images': torch.tensor(index)}


def test_sample_selection_caches_raw_inputs_in_requested_order() -> None:
    dataset = Samples()
    fixed = select_overfit_samples(dataset, [3, 1, 8, 0])
    assert fixed.sample_tokens == ['3', '1', '8', '0']
    assert dataset.reads == [3, 1, 8, 0]
    assert [sample['images'].item() for sample in fixed] == [3, 1, 8, 0]
    assert dataset.reads == [3, 1, 8, 0]


@pytest.mark.parametrize('indices', [[], [1, 1], [0, 1, 2, 3, 4], [10]])
def test_invalid_overfit_selection_is_rejected(indices: object) -> None:
    with pytest.raises(ValueError):
        select_overfit_samples(Samples(), indices)


class SceneSamples(Samples):
    def __init__(self) -> None:
        super().__init__()
        self.split = 'train'
        self.manifest = SimpleNamespace(train_scenes=[SimpleNamespace(name='scene-a', token='a')])
        self.sample_tokens = [str(index) for index in range(10)]
        self.samples = {
            str(index): {
                'token': str(index),
                'scene_token': 'a' if index < 6 else 'b',
                'timestamp': index,
                'prev': str(index - 1) if index not in (0, 6) else '',
                'next': str(index + 1) if index not in (5, 9) else ''
            }
            for index in range(10)
        }


def test_complete_scene_selection_keeps_order_and_caches_only_its_frames() -> None:
    dataset = SceneSamples()
    selected = select_overfit_scene(dataset)
    assert selected.sample_tokens == [str(index) for index in range(6)]
    assert selected.scene_name == 'scene-a'
    assert dataset.reads == list(range(6))
    assert selected.manifest is dataset.manifest


@pytest.mark.parametrize('fault', ['partition', 'missing_start', 'missing_middle', 'missing_end', 'timestamp'])
def test_scene_selection_rejects_incomplete_or_unordered_chains(fault: str) -> None:
    dataset = SceneSamples()
    if fault == 'partition':
        dataset.split = 'validation'
    elif fault == 'timestamp':
        dataset.samples['2']['timestamp'] = 0
    else:
        index = {'missing_start': 0, 'missing_middle': 2, 'missing_end': 5}[fault]
        dataset.sample_tokens.remove(str(index))

    with pytest.raises(ValueError):
        select_overfit_scene(dataset)

    assert dataset.reads == []


def test_scene_selection_rejects_unknown_scene() -> None:
    with pytest.raises(ValueError):
        select_overfit_scene(SceneSamples(), 'missing')


def test_sensor_point_filter_preserves_radar_only_and_empty_frames(dataset_files: Tuple) -> None:
    root, manifest, tables = dataset_files
    annotation = tables['sample_annotation'][0]
    annotation['num_lidar_pts'] = 0
    annotation['num_radar_pts'] = 0
    _write_tables(root, tables)
    filtered = NuScenesDataset(root, manifest)
    assert filtered[3]['targets']['labels'].numel() == 0
    unfiltered = NuScenesDataset(root, manifest, filter_empty_boxes=False)
    assert len(unfiltered[3]['targets']['labels']) == 1
    annotation['num_radar_pts'] = 1
    _write_tables(root, tables)
    radar_only = NuScenesDataset(root, manifest)
    assert len(radar_only[3]['targets']['labels']) == 1
    del annotation['num_radar_pts']
    _write_tables(root, tables)
    with pytest.raises(ValueError, match='sensor-point counts'):
        NuScenesDataset(root, manifest)[3]


# Dataset acquisition

def test_nuscenes_archive_extraction_and_path_safety(tmp_path: Path) -> None:
    import io
    import tarfile

    from src.utils.data.nuscenes_download import extract_nuscenes_archive

    archive = tmp_path / 'data.tgz'
    root = tmp_path / 'dataset'
    with tarfile.open(archive, 'w:gz') as stream:
        for name in ('./samples/CAM_FRONT/frame.jpg', 'maps/map.png', 'v1.0-trainval/scene.json', 'LICENSE', 'sweeps/CAM_FRONT/frame.jpg'):
            info = tarfile.TarInfo(name)
            info.size = 4
            stream.addfile(info, io.BytesIO(b'data'))

    assert extract_nuscenes_archive(archive, root) == 4
    assert not (root / 'sweeps').exists()
    image = root / 'samples/CAM_FRONT/frame.jpg'
    modified = image.stat().st_mtime_ns
    assert extract_nuscenes_archive(archive, root) == 4
    assert image.stat().st_mtime_ns == modified
    image.write_bytes(b'')
    extract_nuscenes_archive(archive, root)
    assert image.read_bytes() == b'data'
    for name in ('../escape', '/absolute', 'samples/../../escape'):
        with tarfile.open(archive, 'w:gz') as stream:
            info = tarfile.TarInfo(name)
            info.size = 4
            stream.addfile(info, io.BytesIO(b'data'))

        with pytest.raises(ValueError, match='unsafe'):
            extract_nuscenes_archive(archive, root)

    with tarfile.open(archive, 'w:gz') as stream:
        info = tarfile.TarInfo('samples/link')
        info.type = tarfile.SYMTYPE
        info.linkname = '/tmp'
        stream.addfile(info)

    with pytest.raises(ValueError, match='links'):
        extract_nuscenes_archive(archive, root)


def test_nuscenes_download_resume_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import tarfile

    from src.utils.data import nuscenes_download as module

    source = tmp_path / 'source.tgz'
    with tarfile.open(source, 'w:gz') as stream:
        info = tarfile.TarInfo('v1.0-trainval/scene.json')
        info.size = 2
        stream.addfile(info, io.BytesIO(b'[]'))

    urls = tmp_path / 'urls.txt'
    urls.write_text('https://example.com/v1.0-trainval_meta.tgz?signature=private\n')
    cache = tmp_path / 'cache'
    cache.mkdir()
    partial = cache / 'v1.0-trainval_meta.tgz.part'
    partial.write_bytes(source.read_bytes()[:10])
    calls = []

    def download(command: List[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        assert '--continue-at' in command
        assert 'private' not in ' '.join(command)
        assert 'signature=private' in kwargs['input']
        assert partial.stat().st_size == 10
        partial.write_bytes(source.read_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.shutil, 'which', lambda name: '/usr/bin/curl')
    monkeypatch.setattr(module.subprocess, 'run', download)
    module.download_nuscenes_archives(urls, tmp_path / 'dataset', cache)
    module.download_nuscenes_archives(urls, tmp_path / 'dataset', cache, remove_archives=True)
    assert len(calls) == 1
    assert not (cache / 'v1.0-trainval_meta.tgz').exists()
    assert not partial.exists()
    assert (tmp_path / 'dataset/v1.0-trainval/scene.json').read_text() == '[]'
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=22))
    with pytest.raises(RuntimeError, match='Refresh expired links'):
        module.download_nuscenes_archives(urls, tmp_path / 'dataset', cache)


def test_nuscenes_installation_verifies_keyframes_without_sweeps(dataset_files: Tuple) -> None:
    from src.utils.data.nuscenes_download import verify_nuscenes_download

    root, manifest, tables = dataset_files
    for name in ('attribute', 'log', 'map', 'visibility'):
        (root / 'v1.0-trainval' / f'{name}.json').write_text('[]')

    for record in tables['sample_data']:
        if not record['is_key_frame']:
            continue

        original = root / record['filename']
        channel = record['calibrated_sensor_token'].removeprefix('cal-')
        destination = root / 'samples' / channel / original.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        original.rename(destination)
        record['filename'] = str(destination.relative_to(root))

    _write_tables(root, tables)
    counts = verify_nuscenes_download(root)
    assert counts == {'samples': 8, 'required_sensor_files': 56}
    record = next(record for record in tables['sample_data'] if record['is_key_frame'])
    (root / record['filename']).write_bytes(b'')
    with pytest.raises(FileNotFoundError, match='empty keyframe'):
        verify_nuscenes_download(root)


@pytest.mark.parametrize('launcher,device', [('single', 'cpu'), ('spawn', 'cpu'), ('torchrun', 'cpu'), ('spawn', 'cuda')])
def test_yaml_training_cli_and_resume(dataset_files: Tuple, launcher: str, device: str) -> None:
    import yaml

    if device == 'cuda' and torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs are required for the local CUDA launcher.")

    workers = 1 if launcher == 'single' else 2
    root, manifest, _ = dataset_files
    manifest_path = save_scene_split_manifest(manifest, root / 'manifest.json')
    repo = Path(__file__).resolve().parents[1]
    payload = yaml.safe_load((repo / 'configs/train_BEVFormer.yaml').read_text())
    payload['experiment'].update(
        device=device,
        output_dir=str(root / 'outputs'),
        partition_path=None,
        effective_batch_size=None
    )
    payload['split'] = {'train_scenes': 2, 'validation_scenes': 1}
    payload['data'].update(dataroot=str(root), manifest_path=str(manifest_path), image_size=[32, 32], history_frames=1)
    payload['model'].update(
        backbone='resnet18',
        backbone_weights=None,
        model_dim=16,
        bev_shape=[4, 4],
        num_object_queries=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32
    )
    payload['train'].update(logging_dir=str(root / 'logs'), num_epochs=2, max_optimizer_steps=1, gradient_accumulation_steps=2, save_fig=False)
    payload['train']['scheduler']['kwargs']['warmup_steps'] = 0
    config_path = root / 'train.yaml'
    config_path.write_text(yaml.safe_dump(payload))
    command = [sys.executable]
    if launcher == 'torchrun':
        command += ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', '--module', 'scripts.train']
    else:
        command += ['-m', 'scripts.train']

    if launcher == 'spawn':
        command += ['--num-processes', '2']

    environment = {**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONPATH': str(repo)}
    if device == 'cpu':
        environment['CUDA_VISIBLE_DEVICES'] = ''

    config_option = '--config' if launcher == 'torchrun' else '--config-path'
    resume_option = '--resume' if launcher == 'torchrun' else '--checkpoint-path'
    command += [config_option, str(config_path), '--benchmark-warmup', '1', '--benchmark-updates', '2', '--benchmark-validation-batches', '2']
    result = subprocess.run(command + ['--estimate-only'], cwd=repo, env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not list((root / 'logs').glob('BEVFormer/checkpoints/*.pt'))
    reports = list((root / 'logs').glob('BEVFormer/*/runtime_estimate.json'))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report['world_size'] == workers
    assert report['wall_time_budget_hours'] == 168
    assert report['remaining_optimizer_updates'] == 1
    result = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoints = list((root / 'logs').glob('BEVFormer/checkpoints/*.pt'))
    assert len(checkpoints) == 1
    state = torch.load(checkpoints[0], weights_only=True)
    assert state['optimizer_step'] == 1
    assert state['contract']['world_size'] == workers
    assert state['contract']['train']['precision'] == ('fp32' if device == 'cpu' else 'fp16')
    run = root / 'logs' / 'BEVFormer' / state['run_name']
    assert (run / 'scene_manifest.json').exists()
    assert json.loads((run / 'experiment.json').read_text())['world_size'] == workers
    horizon = state['contract']['train']['scheduler']['kwargs']['total_steps']
    payload['train']['max_optimizer_steps'] = 2
    config_path.write_text(yaml.safe_dump(payload))
    run_directories = {path.parent for path in (root / 'logs').glob('BEVFormer/*/config.json')}
    result = subprocess.run(command + [resume_option, str(checkpoints[0])], cwd=repo, env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    resumed = torch.load(checkpoints[0], weights_only=True)
    assert resumed['optimizer_step'] == 2
    assert resumed['contract']['train']['scheduler']['kwargs']['total_steps'] == horizon
    assert (run / 'resume_experiment.json').exists()
    assert (run / 'resume_environment.json').exists()
    assert {path.parent for path in (root / 'logs').glob('BEVFormer/*/config.json')} == run_directories
    assert not (root / 'outputs').exists()


def test_full_official_manifest_and_cli(tmp_path: Path, scene_table: List[Dict[str, str]]) -> None:
    metadata = tmp_path / 'v1.0-trainval'
    metadata.mkdir()
    path = metadata / 'scene.json'
    path.write_text(json.dumps(scene_table))
    manifest = build_nuscenes_manifest(tmp_path, official_split=True)
    splits = create_splits_scenes()
    assert len(manifest.selected_scenes) == 850
    assert {scene.name for scene in manifest.train_scenes} == set(splits['train'])
    assert {scene.name for scene in manifest.validation_scenes} == set(splits['val'])
    path.write_text(json.dumps(list(reversed(scene_table))))
    assert build_nuscenes_manifest(tmp_path, official_split=True) == manifest
    output = tmp_path / 'official.json'
    result = subprocess.run(
        [sys.executable, '-m', 'scripts.build_manifest', '--dataroot', str(tmp_path), '--output', str(output), '--official-split'],
        capture_output=True,
        text=True,
        timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert load_scene_split_manifest(output) == manifest
    path.write_text(json.dumps(scene_table[:-1]))
    with pytest.raises(ValueError, match='Missing official validation'):
        build_nuscenes_manifest(tmp_path, official_split=True)


@pytest.mark.parametrize('layout', ['comparison', 'bev-camera'])
def test_video_evaluation_cli_uses_checkpoint_and_exports_synchronized_frames(dataset_files: Tuple, layout: str) -> None:
    root, manifest, _ = dataset_files
    manifest = replace(manifest, train_scenes=manifest.selected_scenes[1:], validation_scenes=manifest.selected_scenes[:1])
    model_config = ModelConfig(
        backbone='resnet18',
        model_dim=16,
        bev_shape=(4, 4),
        num_object_queries=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32
    )
    data_config = DataConfig(dataroot=str(root), image_size=(32, 32), history_frames=3)
    model = BEVFormer(model_config, initialize_backbone=False)
    checkpoint = root / 'checkpoint.pt'
    torch.save(
        {
            'format': 'bevformer_trainer_v1',
            'model_state_dict': model.state_dict(),
            'optimizer_step': 42,
            'contract': {
                'model': asdict(model_config),
                'data': asdict(data_config),
                'val_dataset': {'manifest': manifest.to_dict()}
            }
        },
        checkpoint
    )
    output = root / 'comparison.mp4'
    repo = Path(__file__).resolve().parents[1]
    command = [
        sys.executable, '-m', 'scripts.evaluate', '--checkpoint', str(checkpoint),
        '--output', str(output), '--max-frames', '2', '--score-threshold', '1', '--cpu-threads', '1',
        '--layout', layout
    ]
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(repo), 'OMP_NUM_THREADS': '1'}
    result = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.with_suffix('.json').read_text())
    assert report['optimizer_step'] == 42
    assert report['layout'] == layout
    assert report['video_duration_seconds'] == 1
    if layout == 'bev-camera':
        assert report['panel_geometry']['bev_xywh'] == [0, 76, 688, 688]
        assert report['panel_geometry']['camera_grid_xywh'] == [688, 76, 960, 688]
        assert report['bev_display'] == {
            'horizontal': '-ego_y', 'vertical': 'ego_x', 'forward': 'up'
        }
        assert report['prediction_style'] == {
            'outlines': 'solid', 'labels': 'class_and_confidence', 'legend_footer': False
        }
        assert report['video_size'] == [1648, 764]

    assert report['model']['bev_shape'] == [4, 4]
    assert report['data']['history_frames'] == 0
    assert [frame['sample_token'] for frame in report['frames']] == ['scene-0-0', 'scene-0-1']
    assert all(frame['prediction_count'] == 0 for frame in report['frames'])
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == 2
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
        for _ in range(2):
            ok, image = capture.read()
            assert ok and image.shape[1] == (1648 if layout == 'bev-camera' else 1920)
            assert report['video_size'] == [image.shape[1], image.shape[0]]

        assert not capture.read()[0]
    finally:
        capture.release()

    repeated = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True, timeout=30)
    assert repeated.returncode != 0 and "Output already exists" in repeated.stderr


@pytest.mark.parametrize('selection', ['direct', 'subset', 'nested', 'training_split'])
def test_inference_checkpoint_preserves_subset_population(
    dataset_files: Tuple,
    selection: str,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    root, manifest, _ = dataset_files
    monkeypatch.chdir(root)
    manifest = replace(
        manifest,
        train_scenes=manifest.selected_scenes[2:],
        validation_scenes=manifest.selected_scenes[:2],
        validation_fraction=2 / 3
    )
    data = DataConfig(dataroot=str(root), image_size=(32, 32), history_frames=0)
    base = NuScenesDataset(
        root,
        manifest,
        split='train' if selection == 'training_split' else 'validation',
        history_frames=0,
        image_transform=ImagePreprocessor(data.image_size)
    )
    selected = base
    indices = list(range(len(base)))
    if selection == 'subset':
        indices = [1, 3, 4, 6]
        selected = Subset(base, indices)
    elif selection == 'nested':
        selected = Subset(Subset(base, [6, 3, 1, 4]), [2, 1, 3, 0])
        indices = [1, 3, 4, 6]
    elif selection == 'training_split':
        selected = Subset(base, [-1])

    model = BEVFormer(ModelConfig(
        model_dim=16,
        bev_shape=(4, 4),
        num_object_queries=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32
    ))
    trainer = BEVFormerTrainer(
        model,
        base,
        selected,
        data,
        config=BEVFormerTrainConfig(logging_dir=str(root / 'logs'), precision='fp32', progress_bar=False),
        device='cpu'
    )
    trainer.save_checkpoint()
    inference = load_bevformer_inference(trainer.checkpoint_path)
    expected_tokens = [base.sample_tokens[index] for index in indices]
    assert inference.dataset.sample_tokens == expected_tokens
    assert len(inference.dataset) == len(selected)
    assert inference.dataset.split == base.split
    assert inference.dataset.manifest == base.manifest
    for index, token in enumerate(expected_tokens):
        original = selected[index]
        restored = inference.dataset[index]
        assert restored['sample_token'] == token
        assert restored['previous_sample_token'] == original['previous_sample_token']
        assert restored['camera_paths'] == original['camera_paths']
        assert restored['lidar_path'] == original['lidar_path']
        torch.testing.assert_close(restored['images'], original['images'], rtol=0, atol=0)

    # A skipped annotated frame must reset memory; adjacent selected frames carry it.
    if selection in ('subset', 'nested'):
        state = TemporalBEVState()
        previous_inputs = []

        def capture_previous(module: torch.nn.Module, args: Tuple, kwargs: Dict) -> None:
            previous_inputs.append(kwargs['previous_bev'])

        hook = inference.model.register_forward_pre_hook(capture_previous, with_kwargs=True)
        with torch.no_grad():
            for position, should_reset in enumerate([True, True, False, True]):
                batch = bevformer_collate_fn([inference.dataset[position]], inference.data_config)
                output = state.forward(inference.model, batch)
                assert (previous_inputs[-1] is None) == should_reset
                fresh = TemporalBEVState().forward(inference.model, batch)
                if should_reset:
                    torch.testing.assert_close(output['bev_features'], fresh['bev_features'], rtol=0, atol=0)

                assert state.token == expected_tokens[position]

        hook.remove()
    elif selection == 'training_split':
        video = export_comparison_video(trainer.checkpoint_path, root / 'selected.mp4', score_threshold=1.)
        report = json.loads(video.with_suffix('.json').read_text())
        assert [frame['sample_token'] for frame in report['frames']] == expected_tokens


def test_inference_identity_rejects_invalid_selections(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    base = NuScenesDataset(root, manifest, history_frames=0)
    identity = {
        'type': 'NuScenesDataset',
        'manifest': manifest.to_dict(),
        'sample_tokens': base.sample_tokens,
        'length': len(base),
        'filter_empty_boxes': True
    }
    cases = [
        ([], 'nonempty'),
        ([len(base)], 'bounds'),
        ([-len(base) - 1], 'bounds'),
        ([True], 'integers'),
        ([0.5], 'integers'),
        ([1, 1], 'duplicate'),
        ([3, 1], 'timestamps'),
        ([0, 5, 1], 'revisit')
    ]
    for indices, message in cases:
        with pytest.raises(ValueError, match=message):
            NuScenesDataset.from_identity({'dataset': identity, 'indices': indices}, root)

    nested = {'dataset': {'dataset': identity, 'indices': [1, 3]}, 'indices': [2]}
    with pytest.raises(ValueError, match='parent dataset bounds'):
        NuScenesDataset.from_identity(nested, root)

    assert base.sample_tokens == identity['sample_tokens']


def test_inference_identity_rejects_changed_or_unsupported_base(dataset_files: Tuple) -> None:
    root, manifest, _ = dataset_files
    base = NuScenesDataset(root, manifest, history_frames=0)
    identity = {
        'type': 'NuScenesDataset',
        'manifest': manifest.to_dict(),
        'sample_tokens': base.sample_tokens,
        'length': len(base),
        'filter_empty_boxes': True
    }
    cases = [
        ({**identity, 'type': 'OtherDataset'}, 'Unsupported'),
        ({**identity, 'length': 1}, 'length'),
        ({**identity, 'sample_tokens': list(reversed(base.sample_tokens))}, 'population or order'),
        ({**identity, 'sample_tokens': ['missing-token']}, 'absent'),
        ({**identity, 'filter_empty_boxes': False}, 'filtering'),
        ({'type': 'TensorDataset', 'length': 1}, 'manifest'),
        ({'dataset': identity}, 'subset dataset identity'),
        ({'dataset': {'manifest': manifest.to_dict()}, 'indices': [0]}, 'saved base')
    ]
    for saved, message in cases:
        with pytest.raises(ValueError, match=message):
            NuScenesDataset.from_identity(saved, root)


def test_shared_inference_loader_preserves_predictions_and_metric_threshold(dataset_files: Tuple) -> None:
    import hashlib

    from src.engine import TemporalBEVState, load_bevformer_inference

    root, manifest, _ = dataset_files
    config = ModelConfig(
        backbone='resnet18',
        model_dim=16,
        bev_shape=(4, 4),
        num_object_queries=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32
    )
    data = DataConfig(dataroot=str(root), image_size=(32, 32))
    model = BEVFormer(config, initialize_backbone=False).eval()
    checkpoint = root / 'inference.pt'
    torch.save(
        {
            'format': 'bevformer_trainer_v1',
            'model_state_dict': model.state_dict(),
            'contract': {
                'model': asdict(config),
                'data': asdict(data),
                'val_dataset': {'manifest': manifest.to_dict()}
            }
        },
        checkpoint
    )
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    inference = load_bevformer_inference(checkpoint, expected_sha256=digest)
    assert inference.metadata['model']['detection_score_threshold'] == config.detection_score_threshold
    assert inference.data_config.history_frames == 0
    assert not inference.model.training
    assert all(not parameter.requires_grad for parameter in inference.model.parameters())
    batch = bevformer_collate_fn([inference.dataset[0]], inference.data_config)
    # The dataset fixture's original cameras miss this BEV grid. Make pillar
    # projections land inside the image so this test exercises image gradients.
    batch['camera_from_ego'] = torch.eye(4).expand(1, 1, 6, 4, 4).clone()
    batch['camera_from_ego'][..., 2, 3] = 60
    batch['camera_intrinsics'] = torch.tensor([[8., 0., 16.], [0., 8., 16.], [0., 0., 1.]]).expand(1, 1, 6, 3, 3)
    with torch.no_grad():
        expected, _ = model(
            images=batch['images'][:, -1],
            camera_from_ego=batch['camera_from_ego'][:, -1],
            camera_intrinsics=batch['camera_intrinsics'][:, -1],
            current_ego_to_global=batch['ego_to_global'][:, -1]
        )

    clean = TemporalBEVState().forward(inference.model, batch)
    original_clean = TemporalBEVState().forward(model, batch)
    for name in ('class_logits', 'box_predictions'):
        torch.testing.assert_close(original_clean[name], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(clean[name], expected[name], rtol=1e-5, atol=1e-6)

    batch['images'].requires_grad_()
    candidate = TemporalBEVState().candidate(inference.model, batch)
    for name in ('class_logits', 'box_predictions'):
        # Autograd can select different attention kernels than no-gradient inference.
        torch.testing.assert_close(candidate.output[name], expected[name], rtol=1e-5, atol=1e-6)

    gradient, = torch.autograd.grad(candidate.output['class_logits'].sum(), batch['images'])
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
    assert all(parameter.grad is None for parameter in inference.model.parameters())
    with pytest.raises(ValueError, match='SHA256'):
        load_bevformer_inference(checkpoint, expected_sha256='0' * 64)

    display = load_bevformer_inference(checkpoint, score_threshold=0.3)
    assert display.metadata['model']['detection_score_threshold'] == 0.3
    assert inference.metadata['model']['detection_score_threshold'] == config.detection_score_threshold
