from typing import Callable

import pytest

import torch

from src.utils.data import CAMERA_CHANNELS
from src.contracts import NuScenesSample, RawTargets


# Batching

def _targets(count: int = 1) -> RawTargets:
    return {
        'centers_global': torch.tensor([[10., 2., 0.]]).repeat(count, 1),
        'sizes_wlh': torch.tensor([[2., 4., 1.5]]).repeat(count, 1),
        'rotations_global_wxyz': torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1),
        'labels': torch.zeros(count, dtype=torch.int64),
        'annotation_tokens': [str(index) for index in range(count)]
    }


def _sample(history: int, count: int) -> NuScenesSample:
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


# Shared fixtures

@pytest.fixture
def sample_factory() -> Callable[[int, int], NuScenesSample]:
    return _sample


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line('markers', "integration: requires installed nuScenes keyframes")
