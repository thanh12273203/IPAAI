import os
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import pytest
from PIL import Image

import torch

from src.utils.data import (
    CAMERA_CHANNELS,
    DETECTION_CLASSES,
    ImagePreprocessor,
    NuScenesDataset,
    build_nuscenes_manifest
)
from src.utils.geometry import (
    bev_reference_points,
    bev_warp_grid,
    camera_from_reference_ego,
    pose_to_matrix,
    project_ego_points,
    warp_previous_bev
)


pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def real_dataroot() -> Path:
    configured = os.environ.get('NUSCENES_DATAROOT')
    default = Path(__file__).resolve().parents[1] / 'data'
    root = Path(configured).expanduser() if configured is not None else default
    metadata = root / 'v1.0-trainval'
    if configured is None and not metadata.exists() and not (root / 'samples').exists():
        pytest.skip("nuScenes is absent; set NUSCENES_DATAROOT to test it.")

    assert (metadata / 'scene.json').is_file(), (
        f"Incomplete nuScenes installation at {root}: missing scene.json"
    )
    return root.resolve()


@pytest.fixture(scope='module')
def real_dataset(real_dataroot: Path) -> Iterator[NuScenesDataset]:
    manifest = build_nuscenes_manifest(
        real_dataroot,
        subset_size=2,
        validation_fraction=0.5,
        seed=42
    )
    original_threads = torch.get_num_threads()
    torch.set_num_threads(min(original_threads, 2))
    try:
        dataset = NuScenesDataset(
            real_dataroot,
            manifest,
            image_transform=ImagePreprocessor()
        )
        assert len(dataset) >= 4
        yield dataset
    finally:
        torch.set_num_threads(original_threads)


@pytest.fixture(scope='module', params=[0, 3], ids=['first', 'with_history'])
def real_sample(request: pytest.FixtureRequest, real_dataset: NuScenesDataset) -> Dict[str, Any]:
    return real_dataset[request.param]


def _devkit_pose(record: Dict[str, Any], inverse: bool = False) -> np.ndarray:
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion

    return transform_matrix(
        np.asarray(record['translation'], dtype=np.float64),
        Quaternion(record['rotation']),
        inverse=inverse
    )


def _lidar_pose(dataset: NuScenesDataset, sample_token: str) -> Dict[str, Any]:
    record = dataset.sample_data[dataset._data[sample_token]['LIDAR_TOP']]
    return dataset.poses[record['ego_pose_token']]


def test_real_manifest_uses_official_training_scenes(real_dataroot: Path) -> None:
    from nuscenes.utils.splits import create_splits_scenes

    manifest = build_nuscenes_manifest(real_dataroot)
    official = create_splits_scenes()
    train = {scene.name for scene in manifest.train_scenes}
    validation = {scene.name for scene in manifest.validation_scenes}
    assert len(train) == 180
    assert len(validation) == 20
    assert train.isdisjoint(validation)
    assert (train | validation) <= set(official['train'])
    assert (train | validation).isdisjoint(official['val'])


def test_real_keyframes_history_and_annotations(
    real_dataset: NuScenesDataset,
    real_sample: Dict[str, Any]
) -> None:
    from nuscenes.eval.detection.utils import category_to_detection_name

    sample = real_sample
    tokens = sample['frame_sample_tokens']
    current = real_dataset.samples[sample['sample_token']]
    expected = [current['token']]
    while current['prev'] and len(expected) < 4:
        current = real_dataset.samples[current['prev']]
        expected.insert(0, current['token'])

    padding = 4 - len(expected)
    assert tokens == [expected[0]] * padding + expected
    assert sample['history_valid_mask'].tolist() == ([False] * padding + [True] * (3 - padding))
    assert sample['camera_channels'] == CAMERA_CHANNELS
    assert sample['images'].shape == (4, 6, 3, 450, 800)
    assert sample['images'].dtype == torch.float32
    assert torch.isfinite(sample['images']).all()
    assert 'lidar_points' not in sample
    assert Path(sample['lidar_path']).is_file()
    for frame, token in enumerate(tokens):
        assert real_dataset.samples[token]['scene_token'] == (sample['scene_token'])
        for camera, channel in enumerate(CAMERA_CHANNELS):
            data_token = sample['camera_sample_data_tokens'][frame][camera]
            record = real_dataset.sample_data[data_token]
            assert record['sample_token'] == token
            assert record['is_key_frame']
            assert real_dataset._data[token][channel] == data_token
            assert sample['camera_timestamps'][frame, camera] == (record['timestamp'])

    targets = sample['targets']
    annotations = sorted(
        real_dataset.annotations[sample['sample_token']],
        key=lambda record: record['token']
    )
    supported = []
    for annotation in annotations:
        category = real_dataset._instance_categories[annotation['instance_token']]
        label = category_to_detection_name(category)
        if label is not None:
            supported.append((annotation, label))

    assert supported, "Selected real sample must exercise nonempty targets."
    assert targets['annotation_tokens'] == [a['token'] for a, _ in supported]
    assert targets['labels'].tolist() == [DETECTION_CLASSES.index(label) for _, label in supported]
    for field, source in (
        ('centers_global', 'translation'),
        ('sizes_wlh', 'size'),
        ('rotations_global_wxyz', 'rotation')
    ):
        torch.testing.assert_close(
            targets[field],
            torch.tensor([a[source] for a, _ in supported])
        )


def test_real_rgb_resize_and_intrinsics(
    real_dataset: NuScenesDataset,
    real_sample: Dict[str, Any]
) -> None:
    transform = real_dataset.image_transform
    mean = torch.tensor(transform.mean).view(3, 1, 1)
    std = torch.tensor(transform.std).view(3, 1, 1)
    for camera, path in enumerate(real_sample['camera_paths'][-1]):
        data_token = real_sample['camera_sample_data_tokens'][-1][camera]
        record = real_dataset.sample_data[data_token]
        calibration = real_dataset.calibrations[record['calibrated_sensor_token']]
        with Image.open(path) as image:
            width, height = image.size
            resized = image.convert('RGB').resize(
                (800, 450),
                resample=Image.Resampling.BILINEAR
            )
            expected_rgb = torch.from_numpy(np.array(resized, copy=True))

        expected_rgb = expected_rgb.permute(2, 0, 1).float() / 255
        actual_rgb = real_sample['images'][-1, camera] * std + mean
        error = (actual_rgb - expected_rgb).abs()

        # Pillow rounds intermediate uint8 values; PyTorch resizes in FP32
        assert error.max() <= 2 / 255
        assert error.mean() < 0.6 / 255
        original = np.asarray(calibration['camera_intrinsic'])
        expected_intrinsics = np.diag([800 / width, 450 / height, 1]) @ (original)
        np.testing.assert_allclose(
            real_sample['camera_intrinsics'][-1, camera].numpy(),
            expected_intrinsics,
            rtol=1e-6,
            atol=1e-5
        )


def test_real_projection_matches_devkit(
    real_dataset: NuScenesDataset,
    real_sample: Dict[str, Any]
) -> None:
    from nuscenes.utils.geometry_utils import view_points

    sample = real_sample
    camera_transforms = camera_from_reference_ego(
        pose_to_matrix(**sample['camera_extrinsics']),
        pose_to_matrix(**sample['camera_ego_poses']),
        pose_to_matrix(**sample['ego_poses'])
    )
    pillars = bev_reference_points()
    result = project_ego_points(
        pillars,
        camera_transforms[-1],
        sample['camera_intrinsics'][-1],
        (450, 800)
    )
    xyz = pillars.reshape(-1, 3).numpy().astype(np.float64)
    homogeneous = np.column_stack((xyz, np.ones(len(xyz))))
    reference = _devkit_pose(_lidar_pose(real_dataset, sample['sample_token']))
    for camera, data_token in enumerate(sample['camera_sample_data_tokens'][-1]):
        record = real_dataset.sample_data[data_token]
        calibration = real_dataset.calibrations[record['calibrated_sensor_token']]
        capture = real_dataset.poses[record['ego_pose_token']]
        expected_transform = (
            _devkit_pose(calibration, inverse=True) @ _devkit_pose(capture, inverse=True) @ reference
        )
        np.testing.assert_allclose(
            camera_transforms[-1, camera].numpy(),
            expected_transform,
            atol=2e-4,
            rtol=1e-5
        )
        camera_xyz = (expected_transform @ homogeneous.T)[:3]
        intrinsics = np.asarray(calibration['camera_intrinsic']).copy()
        intrinsics[0] *= 800 / record['width']
        intrinsics[1] *= 450 / record['height']
        pixels = view_points(camera_xyz, intrinsics, normalize=True)[:2].T
        positive = camera_xyz[2] > 1e-5
        valid = (
            positive
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < 800)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < 450)
        )

        # Kilometer-scale global poses enter the dataset as FP32. Their
        # quantization can shift near-camera projections by ~0.06 pixels
        # versus the devkit's raw FP64 metadata; allow 0.1 pixel, not a pixel.
        boundary = (
            (np.abs(pixels[:, 0]) < 0.1)
            | (np.abs(pixels[:, 0] - 800) < 0.1)
            | (np.abs(pixels[:, 1]) < 0.1)
            | (np.abs(pixels[:, 1] - 450) < 0.1)
            | (np.abs(camera_xyz[2] - 1e-5) < 2e-4)
        )
        actual_valid = result['valid_mask'][camera].flatten().numpy()
        np.testing.assert_array_equal(
            actual_valid[~boundary],
            valid[~boundary]
        )
        comparison = valid & actual_valid & ~boundary
        assert comparison.sum() > 100
        np.testing.assert_allclose(
            result['pixels'][camera].reshape(-1, 2).numpy()[comparison],
            pixels[comparison],
            atol=0.1,
            rtol=1e-5
        )


def test_real_ego_motion_warps_coordinate_features(
    real_dataset: NuScenesDataset,
    real_sample: Dict[str, Any]
) -> None:
    poses = pose_to_matrix(**real_sample['ego_poses'])
    previous, current = poses[-2:-1], poses[-1:]
    grid = bev_warp_grid(previous, current)
    tokens = real_sample['frame_sample_tokens']
    previous_record = _lidar_pose(real_dataset, tokens[-2])
    current_record = _lidar_pose(real_dataset, tokens[-1])
    motion = _devkit_pose(previous_record, inverse=True) @ _devkit_pose(current_record)
    x, y = np.meshgrid(
        np.linspace(-50.688, 50.688, 100),
        np.linspace(-50.688, 50.688, 100)
    )
    points = np.stack((x, y, np.zeros_like(x), np.ones_like(x)), axis=-1)
    expected_xy = (points @ motion.T)[..., :2]
    expected_grid = expected_xy / 51.2
    np.testing.assert_allclose(
        grid[0].numpy(),
        expected_grid,
        atol=1e-5,
        rtol=1e-5
    )

    # No model BEV exists yet: coordinate ramps probe real-pose resampling
    features = torch.from_numpy(np.stack((x, y))).float().unsqueeze(0)
    warped = warp_previous_bev(features, previous, current)
    interior = (np.abs(expected_xy) < 50).all(axis=-1)
    assert interior.any()
    np.testing.assert_allclose(
        warped[0].permute(1, 2, 0).numpy()[interior],
        expected_xy[interior],
        atol=5e-4,
        rtol=1e-5
    )


def test_real_prepared_batch_and_devkit_boxes(real_dataset: NuScenesDataset) -> None:
    from nuscenes.utils.data_classes import Box
    from pyquaternion import Quaternion
    from torch.utils.data import DataLoader

    from src.configs import DataConfig
    from src.utils.data import bevformer_collate_fn, decode_boxes, move_batch_to_device
    from src.utils.geometry import box_corners

    loader = DataLoader(real_dataset, batch_size=2, sampler=[0, 3], collate_fn=bevformer_collate_fn)
    batch = move_batch_to_device(next(iter(loader)), 'cpu')
    assert batch['images'].shape == (2, 4, 6, 3, 450, 800)
    assert batch['history_valid_mask'].tolist() == [[False, False, False], [True, True, True]]
    assert batch['previous_valid_mask'].tolist() == [[False, False, False, False], [False, True, True, True]]
    assert batch['camera_from_ego'].shape == (2, 4, 6, 4, 4)
    assert all(Path(path).is_file() for path in batch['lidar_path'])
    for index, targets in enumerate(batch['targets']):
        assert len(targets['boxes']) > 0
        torch.testing.assert_close(decode_boxes(targets['encoded_boxes'], DataConfig().center_range), targets['boxes'], atol=1e-5, rtol=1e-5)
        pose = _lidar_pose(real_dataset, batch['sample_tokens'][index])
        annotations = {record['token']: record for record in real_dataset.annotations[batch['sample_tokens'][index]]}
        corners = box_corners(targets['boxes'], targets['rotations_ego']).numpy()
        for box_index, token in enumerate(targets['annotation_tokens']):
            record = annotations[token]
            oracle = Box(record['translation'], record['size'], Quaternion(record['rotation']))
            oracle.translate(-np.asarray(pose['translation']))
            oracle.rotate(Quaternion(pose['rotation']).inverse)
            np.testing.assert_allclose(targets['boxes'][box_index, :3].numpy(), oracle.center, atol=2e-4)
            # Corner ordering differs; compare the nearest oracle corner for each local corner.
            distances = np.linalg.norm(corners[box_index, :, None] - oracle.corners().T[None], axis=-1)
            assert (distances.min(axis=1) < 3e-4).all()
            direction = oracle.rotation_matrix[:, 0]
            expected_yaw = np.arctan2(direction[1], direction[0])
            actual_yaw = targets['boxes'][box_index, 6].item()
            assert abs(np.arctan2(np.sin(actual_yaw - expected_yaw), np.cos(actual_yaw - expected_yaw))) < 1e-5


def test_real_loader_from_saved_config(real_dataset: NuScenesDataset, tmp_path: Path) -> None:
    from src.configs import DataConfig
    from src.utils.data import build_nuscenes_dataloader, save_scene_split_manifest

    manifest_path = tmp_path / 'manifest.json'
    save_scene_split_manifest(real_dataset.manifest, manifest_path)
    config = DataConfig(
        dataroot=str(real_dataset.dataroot),
        manifest_path=str(manifest_path),
        image_size=(45, 80),
        history_frames=0,
        batch_size=2
    )
    config_path = tmp_path / 'config.json'
    config.save(config_path)
    loader = build_nuscenes_dataloader(DataConfig.load(config_path))
    # Re-seeding independent iterations reproduces the training order.
    loader.generator.manual_seed(config.seed)
    first = next(iter(loader))
    loader.generator.manual_seed(config.seed)
    repeated = next(iter(loader))
    assert first['sample_tokens'] == repeated['sample_tokens']
    assert first['images'].shape == (2, 1, 6, 3, 45, 80)
    assert first['history_valid_mask'].shape == (2, 0)
    assert len(first['targets']) == 2
    torch.testing.assert_close(first['images'], repeated['images'])


def test_real_image_encoder_features(real_dataset: NuScenesDataset) -> None:
    from src.configs import ModelConfig
    from src.models import ImageEncoder

    model = ImageEncoder(ModelConfig()).eval()
    sample = real_dataset[3]
    with torch.no_grad():
        features = model(sample['images'][-1:].contiguous())

    assert [tuple(level.shape) for level in features] == [
        (1, 6, 128, 29, 50), (1, 6, 128, 15, 25), (1, 6, 128, 8, 13)
    ]
    assert all(torch.isfinite(level).all() for level in features)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable in this environment.')
def test_real_cuda_feature_precision_and_backward(real_dataset: NuScenesDataset) -> None:
    import json

    from src.configs import ModelConfig
    from src.models import ImageEncoder
    from src.utils.data import bevformer_collate_fn, move_batch_to_device

    torch.manual_seed(42)
    batch = move_batch_to_device(bevformer_collate_fn([real_dataset[3]]), 'cuda')
    images = batch['images'][:, -1]
    model = ImageEncoder(ModelConfig()).cuda().eval()
    with torch.no_grad():
        reference = [level.float().cpu() for level in model(images)]

    modes = [('fp32', torch.float32), ('fp16', torch.float16)]
    if torch.cuda.is_bf16_supported():
        modes.append(('bf16', torch.bfloat16))

    for name, dtype in modes:
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast('cuda', dtype=dtype, enabled=name != 'fp32'):
            outputs = model(images)
            relative_errors = [
                ((actual.float().cpu() - expected).norm() / expected.norm().clamp_min(1e-6)).item()
                for actual, expected in zip(outputs, reference)
            ]
            projection = camera_from_reference_ego(
                pose_to_matrix(**batch['camera_extrinsics']),
                pose_to_matrix(**batch['camera_ego_poses']),
                batch['ego_to_global']
            )

        assert max(relative_errors) < (0.03 if name == 'bf16' else 0.01)
        torch.testing.assert_close(projection, batch['camera_from_ego'], atol=1e-6, rtol=0)
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=dtype, enabled=name != 'fp32'):
            outputs = model(images)
            # Feature-energy proxy tests autograd only; this is not a detection loss.
            loss = sum(level.float().square().mean() for level in outputs)

        assert torch.isfinite(loss)
        scaler = torch.amp.GradScaler('cuda', enabled=name == 'fp16', init_scale=128)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        assert model.backbone.conv1.weight.grad.abs().sum() > 0
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        print(json.dumps({
            'precision': name,
            'relative_feature_errors': relative_errors,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20
        }))
        # Refresh the reference after each optimizer update and BatchNorm update.
        model.eval()
        with torch.no_grad():
            reference = [level.float().cpu() for level in model(images)]

        del outputs, loss, optimizer, scaler
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def test_real_fpn_deformable_sampling(real_dataset: NuScenesDataset) -> None:
    from src.models import ImageEncoder, MultiScaleDeformableAttention
    from src.utils.data import bevformer_collate_fn

    torch.manual_seed(23)
    batch = bevformer_collate_fn([real_dataset[3]])
    encoder = ImageEncoder().eval()
    with torch.no_grad():
        pyramid = encoder(batch['images'][:, -1])
        projection = project_ego_points(
            bev_reference_points(bev_shape=(4, 4)),
            batch['camera_from_ego'][0, -1],
            batch['camera_intrinsics'][0, -1],
            image_size=(450, 800)
        )

    # Treat each camera independently as a batch entry; this does not implement SCA.
    references = ((projection['grid'] + 1) / 2).reshape(6, 64, 1, 2).expand(6, 64, 3, 2)
    valid = projection['valid_mask'].reshape(6, 64, 1).expand(6, 64, 3)
    assert valid.any() and not valid.all()
    features = [level[0].detach().requires_grad_() for level in pyramid]
    module = MultiScaleDeformableAttention(query_chunk_size=17)
    outputs = module(torch.randn(6, 64, 128), references, features, reference_valid_mask=valid)
    assert outputs.shape == (6, 64, 128)
    assert torch.isfinite(outputs).all()
    assert outputs[~valid.any(dim=-1)].count_nonzero() == 0
    assert outputs[valid.any(dim=-1)].abs().sum() > 0
    outputs.square().mean().backward()
    assert all(feature.grad is not None and torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0 for feature in features)
    assert module.sampling_offsets.weight.grad.abs().sum() > 0
    assert module.attention_weights.weight.grad.abs().sum() > 0


def test_real_spatial_temporal_attention(real_dataset: NuScenesDataset) -> None:
    from src.configs import ModelConfig
    from src.models import ImageEncoder, SpatialCrossAttention, TemporalSelfAttention
    from src.utils.data import bevformer_collate_fn

    torch.manual_seed(32)
    batch = bevformer_collate_fn([real_dataset[3]])
    config = ModelConfig(model_dim=32, num_attention_heads=4, bev_shape=(8, 8), attention_chunk_size=17)
    encoder = ImageEncoder(config).eval()
    spatial = SpatialCrossAttention.from_config(config)
    temporal = TemporalSelfAttention.from_config(config)
    query = torch.randn(1, 64, 32, requires_grad=True)
    with torch.no_grad():
        previous_features = encoder(batch['images'][:, -2])
        previous_update = spatial(
            query,
            previous_features,
            batch['camera_from_ego'][:, -2],
            batch['camera_intrinsics'][:, -2],
            (450, 800)
        )
        history = (query + previous_update).transpose(1, 2).reshape(1, 32, 8, 8)
        current_features = encoder(batch['images'][:, -1])

    current_features = [level.detach().requires_grad_() for level in current_features]
    temporal_update, aligned = temporal(
        query=query,
        previous_bev=history,
        previous_ego_to_global=batch['ego_to_global'][:, -2],
        current_ego_to_global=batch['ego_to_global'][:, -1],
        history_valid_mask=batch['history_valid_mask'][:, -1]
    )
    spatial_update = spatial(
        query=query + temporal_update,
        features=current_features,
        camera_from_ego=batch['camera_from_ego'][:, -1],
        camera_intrinsics=batch['camera_intrinsics'][:, -1],
        image_size=(450, 800)
    )
    assert aligned.shape == (1, 32, 8, 8)
    assert spatial_update.shape == temporal_update.shape == (1, 64, 32)
    assert torch.isfinite(aligned).all() and torch.isfinite(spatial_update).all()
    assert spatial_update.abs().sum() > 0
    loss = (query + temporal_update + spatial_update).square().mean()
    loss.backward()
    assert torch.isfinite(query.grad).all() and query.grad.abs().sum() > 0
    assert not history.requires_grad
    assert all(level.grad is not None and torch.isfinite(level.grad).all() and level.grad.abs().sum() > 0 for level in current_features)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in spatial.parameters())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in temporal.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
def test_real_cuda_full_grid_sca_tsa(real_dataset: NuScenesDataset) -> None:
    import json

    from src.configs import ModelConfig
    from src.models import ImageEncoder, SpatialCrossAttention, TemporalSelfAttention
    from src.utils.data import bevformer_collate_fn, move_batch_to_device

    torch.manual_seed(41)
    batch = move_batch_to_device(bevformer_collate_fn([real_dataset[3]]), 'cuda')
    config = ModelConfig()
    encoder = ImageEncoder(config).cuda().eval()
    spatial = SpatialCrossAttention.from_config(config).cuda()
    temporal = TemporalSelfAttention.from_config(config).cuda()
    query = torch.randn(1, 10000, 128, device='cuda', requires_grad=True)
    with torch.no_grad():
        previous_features = encoder(batch['images'][:, -2])
        history = query + spatial(query, previous_features, batch['camera_from_ego'][:, -2], batch['camera_intrinsics'][:, -2], (450, 800))
        history = history.transpose(1, 2).reshape(1, 128, 100, 100)
        features = encoder(batch['images'][:, -1])
        fp32_temporal, expected_aligned = temporal(query, history, batch['ego_to_global'][:, -2], batch['ego_to_global'][:, -1])
        fp32_spatial = spatial(query + fp32_temporal, features, batch['camera_from_ego'][:, -1], batch['camera_intrinsics'][:, -1], (450, 800))

    features = [level.detach().requires_grad_() for level in features]
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda', dtype=torch.float16):
        temporal_update, aligned = temporal(query, history, batch['ego_to_global'][:, -2], batch['ego_to_global'][:, -1])
        spatial_update = spatial(query + temporal_update, features, batch['camera_from_ego'][:, -1], batch['camera_intrinsics'][:, -1], (450, 800))
        loss = (query + temporal_update + spatial_update).float().square().mean()

    torch.testing.assert_close(aligned, expected_aligned, atol=1e-6, rtol=0)
    temporal_error = (temporal_update - fp32_temporal).norm() / fp32_temporal.norm().clamp_min(1e-6)
    spatial_error = (spatial_update - fp32_spatial).norm() / fp32_spatial.norm().clamp_min(1e-6)
    assert temporal_error < 0.02 and spatial_error < 0.02
    assert torch.isfinite(loss)
    scaler = torch.amp.GradScaler('cuda', init_scale=128)
    scaler.scale(loss).backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in spatial.parameters())
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in temporal.parameters())
    assert all(level.grad is not None and torch.isfinite(level.grad).all() for level in features)
    torch.cuda.synchronize()
    print(json.dumps({
        'device': torch.cuda.get_device_name(),
        'query_shape': list(query.shape),
        'temporal_relative_error': temporal_error.item(),
        'spatial_relative_error': spatial_error.item(),
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20
    }))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_real_bevformer_recurrence(real_dataset: NuScenesDataset, device: str) -> None:
    import json

    from src.configs import DataConfig, ModelConfig
    from src.models import BEVFormer
    from src.loss import DetectionLoss
    from src.utils.data import bevformer_collate_fn, decode_boxes, move_batch_to_device

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    torch.manual_seed(31)
    batch = move_batch_to_device(bevformer_collate_fn([real_dataset[3]]), device)
    config = ModelConfig() if device == 'cuda' else ModelConfig(model_dim=16, bev_shape=(8, 8), ffn_dim=32)
    config.validate_data_config(DataConfig())
    target = batch['targets'][0]
    torch.testing.assert_close(decode_boxes(target['encoded_boxes'], config.detection_center_range), target['boxes'], atol=1e-5, rtol=1e-5)
    model = BEVFormer(config).to(device).eval()
    previous = None
    with torch.no_grad():
        for frame in range(3):
            _, previous = model(
                images=batch['images'][:, frame],
                camera_from_ego=batch['camera_from_ego'][:, frame],
                camera_intrinsics=batch['camera_intrinsics'][:, frame],
                previous_bev=previous,
                previous_ego_to_global=None if frame == 0 else batch['ego_to_global'][:, frame - 1],
                current_ego_to_global=batch['ego_to_global'][:, frame],
                history_valid_mask=batch['previous_valid_mask'][:, frame],
                only_bev=True
            )

        reference_outputs, reference = model(
            images=batch['images'][:, -1],
            camera_from_ego=batch['camera_from_ego'][:, -1],
            camera_intrinsics=batch['camera_intrinsics'][:, -1],
            previous_bev=previous,
            previous_ego_to_global=batch['ego_to_global'][:, -2],
            current_ego_to_global=batch['ego_to_global'][:, -1]
        )

    assert not previous.requires_grad
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
        outputs, current = model(
            images=batch['images'][:, -1],
            camera_from_ego=batch['camera_from_ego'][:, -1],
            camera_intrinsics=batch['camera_intrinsics'][:, -1],
            previous_bev=previous,
            previous_ego_to_global=batch['ego_to_global'][:, -2],
            current_ego_to_global=batch['ego_to_global'][:, -1]
        )
        losses = DetectionLoss()(outputs, batch['targets'])
        loss = losses['loss']

    relative_error = (current.float() - reference).norm() / reference.norm().clamp_min(1e-6)
    assert relative_error < 0.03
    assert outputs['bev_features'] is current
    torch.testing.assert_close(outputs['class_logits'].float(), reference_outputs['class_logits'].float(), atol=0.03, rtol=0.03)
    torch.testing.assert_close(outputs['box_predictions'], reference_outputs['box_predictions'], atol=0.003, rtol=0.01)
    detections = model.detection_head.decode(outputs)
    assert len(detections) == 1 and detections[0]['boxes'].shape[-1] == 7
    assert all(torch.isfinite(value).all() for value in detections[0].values())
    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda', init_scale=128.)
    scaler.scale(loss).backward()
    for component in (model.image_encoder.backbone, model.image_encoder.fpn, model.bev_encoder, model.detection_head):
        gradients = [parameter.grad for parameter in component.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.abs().sum() > 0 for gradient in gradients)

    if device == 'cuda':
        print(json.dumps({
            'losses': {name: value.item() for name, value in losses.items()},
            'relative_error': relative_error.item(),
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20
        }))


def test_real_detection_metric_roundtrip(real_dataset: NuScenesDataset) -> None:
    from src.utils.data import bevformer_collate_fn
    from src.utils.metrics import NuScenesDetectionMetrics

    batch = bevformer_collate_fn([real_dataset[0], real_dataset[3]])
    metrics = NuScenesDetectionMetrics()
    predictions = [
        {'boxes': target['boxes'].clone(), 'labels': target['labels'].clone(), 'scores': torch.full((len(target['labels']),), 0.9)}
        for target in batch['targets']
    ]
    metrics.update(batch['sample_tokens'], predictions, batch['targets'])
    result = metrics.compute()
    present = {box.detection_name for box in metrics.targets.all}
    assert present
    assert result['mAP'] == pytest.approx(len(present) / 10)
    for name in present:
        assert result['per_class'][name]['AP'] == pytest.approx(1.)
        assert result['per_class'][name]['mATE'] == pytest.approx(0.)
        assert result['per_class'][name]['mASE'] == pytest.approx(0.)

    assert result['NDS'] is None


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_real_bevformer_trainer_accumulation_and_resume(
    real_dataset: NuScenesDataset,
    tmp_path: Path,
    device: str
) -> None:
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable.')

    from copy import copy
    from dataclasses import replace

    from torch.utils.data import Subset

    from src.configs import BEVFormerTrainConfig, DataConfig, ModelConfig
    from src.engine import BEVFormerTrainer
    from src.models import BEVFormer

    dataset = copy(real_dataset)
    dataset.image_transform = ImagePreprocessor(output_size=(64, 112))
    data_config = DataConfig(image_size=(64, 112))
    model_config = ModelConfig(
        model_dim=16,
        bev_shape=(8, 8),
        num_object_queries=32,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32,
        encoder_dropout=0.,
        decoder_dropout=0.
    )
    config = BEVFormerTrainConfig(
        precision='fp16' if device == 'cuda' else 'fp32',
        gradient_accumulation_steps=2,
        logging_dir=str(tmp_path),
        progress_bar=False,
        eval_strategy='steps',
        eval_steps=1
    )
    train = Subset(dataset, [0, 3, 10])
    validation = Subset(dataset, [3])
    trainer = BEVFormerTrainer(
        BEVFormer(model_config),
        train,
        validation,
        data_config,
        config=config,
        device=device
    )
    before = trainer.model_module.image_encoder.backbone.conv1.weight.detach().clone()
    trainer.train()
    assert trainer.optimizer_step == 2 and trainer.micro_step == 3
    assert trainer.skipped_updates == 0
    assert not torch.equal(before, trainer.model_module.image_encoder.backbone.conv1.weight)
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['contract']['train_dataset']['indices'] == [0, 3, 10]
    assert 'manifest' in checkpoint['contract']['train_dataset']['dataset']
    resumed = BEVFormerTrainer(
        BEVFormer(model_config),
        train,
        validation,
        data_config,
        config=replace(config, num_epochs=2),
        device=device
    )
    resumed.load_checkpoint(trainer.checkpoint_path)
    resumed.train()
    assert resumed.optimizer_step == 4 and resumed.micro_step == 6
    assert len(resumed.history['validation']) == 4
    assert resumed.model_module.image_encoder.backbone.bn1.num_batches_tracked.item() == 6
def test_real_complete_scene_selection(real_dataset: NuScenesDataset) -> None:
    from copy import copy

    from src.engine import select_overfit_scene

    dataset = copy(real_dataset)
    dataset.image_transform = ImagePreprocessor(output_size=(32, 64))
    selected = select_overfit_scene(dataset)
    assert selected.sample_tokens == dataset.sample_tokens
    assert len(selected) > 4
    assert not selected[0]['history_valid_mask'].any()
    assert selected[-1]['history_valid_mask'].all()
    assert len({sample['scene_token'] for sample in selected}) == 1
    timestamps = [sample['timestamps'][-1].item() for sample in selected]
    assert timestamps == sorted(set(timestamps))
