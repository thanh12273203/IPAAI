from math import cos, pi, sin
from typing import List, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytest

import torch
import torch.nn.functional as F
from torch import Tensor

from src.utils.data.transforms import resize_intrinsics
from src.utils.geometry import (
    bev_cell_centers,
    bev_indices_to_metric,
    bev_reference_points,
    bev_warp_grid,
    camera_from_reference_ego,
    invert_transform,
    metric_to_bev_indices,
    pose_to_matrix,
    project_ego_points,
    quaternion_to_matrix,
    relative_transform,
    transform_points,
    warp_previous_bev
)
from src.utils.viz.geometry import (
    plot_bev_alignment,
    plot_camera_reference_points
)


def _pose(
    translation: Tuple = (0.0, 0.0, 0.0),
    yaw: float = 0.0
) -> Tensor:
    return pose_to_matrix(
        torch.tensor(translation),
        torch.tensor([cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)])
    )


def test_quaternion_rotation_convention_and_sign_equivalence() -> None:
    quaternion = torch.tensor([cos(pi / 4), 0.0, 0.0, sin(pi / 4)])
    expected = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    torch.testing.assert_close(
        quaternion_to_matrix(quaternion),
        expected,
        atol=2e-7,
        rtol=0
    )
    torch.testing.assert_close(
        quaternion_to_matrix(-quaternion),
        expected,
        atol=2e-7,
        rtol=0
    )


def test_relative_pose_preserves_small_motion_at_large_global_origin() -> None:
    target = _pose((1000., 2000., 0.), 0.6)
    source = _pose((1000.125, 2000.0625, 0.), 0.6)
    expected = target[:3, :3].double().T @ torch.tensor(
        [0.125, 0.0625, 0.],
        dtype=torch.float64
    )
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = relative_transform(source, target)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual[:3, 3],
        expected.float(),
        atol=2e-8,
        rtol=0
    )


def test_sensor_ego_global_round_trip_and_batched_points() -> None:
    ego_from_sensor = _pose((1.0, 2.0, 3.0), pi / 2)
    global_from_ego = _pose((10.0, 20.0, 5.0), -pi / 2)
    points_sensor = torch.tensor([[2.0, 0.0, 1.0], [-1.0, 3.0, 0.0]])
    points_ego = transform_points(points_sensor, ego_from_sensor)
    torch.testing.assert_close(points_ego[0], torch.tensor([1.0, 4.0, 4.0]))
    global_from_sensor = global_from_ego @ ego_from_sensor
    points_global = transform_points(points_sensor, global_from_sensor)
    torch.testing.assert_close(
        points_global[0],
        torch.tensor([14.0, 19.0, 9.0])
    )
    torch.testing.assert_close(
        transform_points(points_ego, global_from_ego),
        points_global
    )
    torch.testing.assert_close(
        transform_points(points_global, invert_transform(global_from_sensor)),
        points_sensor,
        atol=2e-6,
        rtol=0
    )
    batched = transform_points(
        points_sensor,
        global_from_sensor.expand(2, 6, 4, 4)
    )
    assert batched.shape == (2, 6, 2, 3)
    torch.testing.assert_close(batched[1, 5], points_global)
    assert transform_points(torch.empty(0, 3), ego_from_sensor).shape == (0, 3)


def test_full_camera_chain_accounts_for_capture_time_and_resize() -> None:
    # Camera axes: right=-ego y, down=-ego z, forward=ego x.
    camera_to_ego = pose_to_matrix(
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([[0.5, -0.5, 0.5, -0.5]])
    )
    reference_pose = _pose((10.0, 20.0, 0.0), pi / 2)
    capture_pose = _pose((10.0, 21.0, 0.0), pi / 2).unsqueeze(0)
    camera_from_ego = camera_from_reference_ego(
        camera_to_ego,
        capture_pose,
        reference_pose
    )
    points = torch.tensor([[6.0, 0.0, 1.0], [6.0, -1.0, 0.0]])
    torch.testing.assert_close(
        transform_points(points, camera_from_ego)[0],
        torch.tensor([[0.0, 0.0, 5.0], [1.0, 1.0, 5.0]]),
        atol=2e-6,
        rtol=0
    )
    intrinsics = torch.tensor([[[10.0, 0.0, 2.0], [0.0, 10.0, 1.0], [0.0, 0.0, 1.0]]])
    result = project_ego_points(points, camera_from_ego, intrinsics, (6, 8))
    torch.testing.assert_close(
        result['pixels'][0],
        torch.tensor([[2.0, 1.0], [4.0, 3.0]])
    )
    assert result['valid_mask'].all()
    resized = project_ego_points(
        points,
        camera_from_ego,
        resize_intrinsics(intrinsics, (6, 8), (3, 4)),
        (3, 4)
    )
    torch.testing.assert_close(resized['pixels'], result['pixels'] / 2)
    wrong_pose = camera_from_reference_ego(
        camera_to_ego,
        reference_pose[None],
        reference_pose
    )
    assert not torch.allclose(camera_from_ego, wrong_pose)


def test_projection_boundaries_depth_masks_and_sampling_convention() -> None:
    points = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [3.0, 2.0, 1.0],
            [4.0, 0.0, 1.0],
            [0.0, 3.0, 1.0],
            [-0.01, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1e-6]
        ]
    )
    result = project_ego_points(points, torch.eye(4)[None], torch.eye(3)[None], (3, 4))
    assert result['valid_mask'].tolist() == [
        [True, True, False, False, False, False, False, False]
    ]
    assert torch.equal(result['hit_mask'], result['valid_mask'])
    assert torch.isfinite(result['grid']).all()
    assert (result['grid'][~result['valid_mask']] == 2).all()
    features = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    sampled = F.grid_sample(
        features,
        result['grid'][:, :2, None, :],
        align_corners=False
    )
    torch.testing.assert_close(sampled.flatten(), torch.tensor([0.0, 11.0]))
    empty = project_ego_points(
        torch.empty(0, 3),
        torch.eye(4)[None],
        torch.eye(3)[None],
        (3, 4)
    )
    assert empty['pixels'].shape == (1, 0, 2)
    assert not empty['hit_mask'].any()


def test_bev_centres_pillars_and_non_square_index_round_trip() -> None:
    grid = bev_cell_centers()
    assert grid.shape == (100, 100, 2)
    torch.testing.assert_close(grid[0, 0], torch.tensor([-50.688, -50.688]))
    torch.testing.assert_close(
        grid[0, 1] - grid[0, 0],
        torch.tensor([1.024, 0.0]),
        atol=4e-6,
        rtol=0
    )
    indices = torch.tensor([[0.0, 0.0], [3.0, 1.0], [-0.5, -0.5], [4.0, 2.0]])
    metric = bev_indices_to_metric(indices, (2, 4), (-4.0, -1.0, 4.0, 3.0))
    torch.testing.assert_close(
        metric[:3],
        torch.tensor([[-3.0, 0.0], [3.0, 2.0], [-4.0, -1.0]])
    )
    torch.testing.assert_close(
        metric_to_bev_indices(metric, (2, 4), (-4.0, -1.0, 4.0, 3.0)),
        indices
    )
    pillars = bev_reference_points((2, 4), (-4.0, -1.0, 4.0, 3.0))
    assert pillars.shape == (8, 4, 3)
    torch.testing.assert_close(
        pillars[0, :, 2],
        torch.tensor([-4.0, -2.0, 0.0, 2.0])
    )
    torch.testing.assert_close(
        pillars[:, 0, :2],
        bev_cell_centers((2, 4), (-4.0, -1.0, 4.0, 3.0)).reshape(-1, 2)
    )
    result = project_ego_points(
        pillars,
        torch.eye(4).expand(2, 6, 4, 4),
        torch.eye(3).expand(2, 6, 3, 3),
        (10, 10)
    )
    assert result['grid'].shape == (2, 6, 8, 4, 2)
    assert result['valid_mask'].shape == (2, 6, 8, 4)
    assert result['hit_mask'].shape == (2, 6, 8)
    assert torch.equal(result['hit_mask'], result['valid_mask'].any(dim=-1))


@pytest.mark.parametrize(
    ('translation', 'yaw', 'expected_row', 'expected_column'),
    [
        ((0.0, 0.0, 0.0), 0.0, 2, 3),
        ((1.0, 0.0, 0.0), 0.0, 2, 2),
        ((0.0, 1.0, 0.0), 0.0, 1, 3),
        ((0.0, 0.0, 0.0), pi / 2, 1, 2),
        ((1.0, 0.0, 0.0), pi / 2, 2, 2)
    ]
)
def test_bev_warp_identity_translation_yaw_and_combination(
    translation: Tuple,
    yaw: float,
    expected_row: int,
    expected_column: int
) -> None:
    previous = torch.zeros(1, 1, 5, 5)
    previous[0, 0, 2, 3] = 1  # A fixed world point at previous ego (x=1, y=0).
    previous.requires_grad_()
    warped = warp_previous_bev(
        previous,
        _pose()[None],
        _pose(translation, yaw)[None],
        (-2.5, -2.5, 2.5, 2.5)
    )
    expected = torch.zeros_like(previous)
    expected[0, 0, expected_row, expected_column] = 1
    torch.testing.assert_close(warped, expected, atol=5e-7, rtol=0)
    warped.sum().backward()
    assert previous.grad is not None and torch.isfinite(previous.grad).all()


def test_warp_handles_non_identity_previous_pose_and_outside_range() -> None:
    previous = torch.arange(15, dtype=torch.float32).reshape(1, 1, 3, 5)
    pose = _pose((10.0, -4.0, 0.0), pi / 3)[None]
    torch.testing.assert_close(
        warp_previous_bev(previous, pose, pose),
        previous,
        atol=1e-5,
        rtol=0
    )
    outside = warp_previous_bev(
        previous,
        _pose()[None],
        _pose((200.0, 0.0, 0.0))[None]
    )
    assert not outside.any()


def test_geometry_stays_fp32_and_unchanged_under_autocast() -> None:
    quaternion = torch.tensor([cos(0.3), 0.0, 0.0, sin(0.3)])
    points = torch.tensor([[1.3, 2.1, 10.2], [0.7, -0.4, 8.5]])
    intrinsics = torch.tensor(
        [[100.0, 0.0, 50.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]]
    )
    pose = pose_to_matrix(torch.tensor([0.1, 0.2, 0.3]), quaternion)
    expected = project_ego_points(points, pose, intrinsics, (100, 100))
    expected_grid = bev_warp_grid(torch.eye(4), pose, (3, 5))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual_pose = pose_to_matrix(torch.tensor([0.1, 0.2, 0.3]), quaternion)
        actual = project_ego_points(
            points,
            actual_pose,
            intrinsics,
            (100, 100)
        )
        actual_grid = bev_warp_grid(torch.eye(4), actual_pose, (3, 5))

    for key in ('pixels', 'grid', 'depth'):
        assert actual[key].dtype == torch.float32
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    assert actual_grid.dtype == actual_pose.dtype == torch.float32
    torch.testing.assert_close(actual_grid, expected_grid, atol=0, rtol=0)


@pytest.mark.parametrize(
    'quaternion',
    [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [float('nan'), 0.0, 0.0, 0.0]
    ]
)
def test_invalid_quaternions_fail(quaternion: List[float]) -> None:
    with pytest.raises(ValueError):
        quaternion_to_matrix(torch.tensor(quaternion))


def test_invalid_geometry_fails() -> None:
    with pytest.raises(ValueError, match='orthonormal'):
        invert_transform(torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0])))

    with pytest.raises(ValueError, match='positive x and y'):
        bev_cell_centers((2, 2), (1.0, 0.0, 1.0, 2.0))

    with pytest.raises(ValueError, match='finite'):
        transform_points(
            torch.tensor([[float('inf'), 0.0, 0.0]]),
            torch.eye(4)
        )


def test_geometry_visualizations_return_figures_without_writing_files() -> None:
    images = torch.zeros(6, 3, 8, 12, dtype=torch.uint8)
    pixels = torch.tensor([[[[3.0, 4.0], [100.0, 100.0]]]]).expand(6, 1, 2, 2)
    mask = torch.tensor([[[True, False]]]).expand(6, 1, 2)
    figure = plot_camera_reference_points(images, pixels, mask)
    assert len(figure.axes) == 6
    assert all(len(axis.collections[0].get_offsets()) == 1 for axis in figure.axes)
    plt.close(figure)
    figure = plot_bev_alignment(torch.zeros(2, 3, 4), torch.zeros(2, 3, 4))
    assert len(figure.axes) == 2
    plt.close(figure)
