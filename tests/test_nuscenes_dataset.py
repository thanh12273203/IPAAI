import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from PIL import Image

import torch

from src.utils.data import (
    CAMERA_CHANNELS,
    DETECTION_CLASSES,
    NuScenesDataset,
    ImagePreprocessor,
    SceneReference,
    SceneSplitManifest,
    iter_metadata_records,
    save_scene_split_manifest
)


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
        (4, [True, True, True], [f'scene-0-{i}' for i in range(1, 5)]),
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
