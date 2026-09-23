import copy
from typing import Callable, Any, Dict, Tuple

import pytest

import torch
from torch import Tensor

from src.configs import ModelConfig
from src.models import MultiScaleDeformableAttention, SpatialCrossAttention, TemporalSelfAttention


def _spatial_inputs() -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    query = torch.zeros(1, 3, 2)
    points = torch.tensor([[[-1., 0., 1.], [-2., 0., 2.]], [[2., 0., 1.], [4., 0., 2.]], [[0., 0., -1.], [0., 0., -2.]]])
    transforms = torch.eye(4).repeat(1, 2, 1, 1)
    transforms[0, 1, 0, 3] = 3
    intrinsics = torch.tensor([[1., 0., 2.], [0., 1., 2.], [0., 0., 1.]]).repeat(1, 2, 1, 1)
    features = torch.stack((torch.full((2, 5, 5), 2.), torch.full((2, 5, 5), 6.)))[None]
    return query, points, transforms, intrinsics, features


def test_spatial_hit_camera_average_and_invisible_queries(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    query, points, transforms, intrinsics, features = _spatial_inputs()
    module = SpatialCrossAttention(2, 1, 1, 2, 2, bev_shape=(1, 3))
    identity_attention(module.attention)
    output = module(query, [features], transforms, intrinsics, (5, 5), points)
    torch.testing.assert_close(output, torch.tensor([[[4., 4.], [2., 2.], [0., 0.]]]))
    order = torch.tensor([1, 0])
    swapped = module(query, [features[:, order]], transforms[:, order], intrinsics[:, order], (5, 5), points)
    torch.testing.assert_close(swapped, output)
    with torch.no_grad():
        module.attention.output_proj.bias.fill_(9)

    output = module(query, [features], transforms, intrinsics, (5, 5), points)
    assert output[0, 2].count_nonzero() == 0


def test_spatial_masks_invalid_heights_and_batches_independently(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    query, points, transforms, intrinsics, features = _spatial_inputs()
    points[:, 1, 2] = -1
    module = SpatialCrossAttention(2, 1, 1, 2, 2, bev_shape=(1, 3))
    identity_attention(module.attention)
    query = query.repeat(2, 1, 1)
    transforms = transforms.repeat(2, 1, 1, 1)
    transforms[1, :, 0, 3] = 100
    output = module(query, [features.repeat(2, 1, 1, 1, 1)], transforms, intrinsics.repeat(2, 1, 1, 1), (5, 5), points)
    torch.testing.assert_close(output[0], torch.tensor([[2., 2.], [1., 1.], [0., 0.]]))
    assert output[1].count_nonzero() == 0


def test_spatial_chunking_and_feature_gradients() -> None:
    torch.manual_seed(4)
    query, points, transforms, intrinsics, features = _spatial_inputs()
    query = query.requires_grad_()
    features = (features + torch.randn_like(features)).requires_grad_()
    module = SpatialCrossAttention(2, 1, 1, 2, 2, bev_shape=(1, 3), query_chunk_size=None)
    with torch.no_grad():
        module.attention.sampling_offsets.bias.zero_()

    chunked = copy.deepcopy(module)
    chunked.attention.query_chunk_size = 1
    expected = module(query, [features], transforms, intrinsics, (5, 5), points)
    actual = chunked(query, [features], transforms, intrinsics, (5, 5), points)
    torch.testing.assert_close(actual, expected)
    expected_grad = torch.autograd.grad(expected.square().sum(), [features, *module.parameters()])
    actual_grad = torch.autograd.grad(actual.square().sum(), [features, *chunked.parameters()])
    for first, second in zip(expected_grad, actual_grad):
        torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-4)
        assert torch.isfinite(first).all()

    assert expected_grad[0].abs().sum() > 0


def test_repeated_feature_projection_is_reused_without_changing_gradients(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = MultiScaleDeformableAttention(2, 1, 2, 1)
    identity_attention(module)
    feature = torch.randn(1, 2, 3, 3, requires_grad=True)
    calls = []
    hook = module.value_proj.register_forward_hook(lambda layer, args, output: calls.append(output.shape))
    try:
        result = module(torch.zeros(1, 1, 2), torch.full((1, 1, 2, 2), 0.5), [feature, feature])
    finally:
        hook.remove()

    assert len(calls) == 1
    result.sum().backward()
    torch.testing.assert_close(feature.grad[0, :, 1, 1], torch.ones(2))


@pytest.mark.parametrize('detach', [True, False])
def test_temporal_identity_and_history_gradient_policy(identity_attention: Callable[[MultiScaleDeformableAttention], None], detach: bool) -> None:
    module = TemporalSelfAttention(2, 1, 1, bev_shape=(3, 3), bev_range=(-1.5, -1.5, 1.5, 1.5), detach_history=detach)
    identity_attention(module.attention)
    query = torch.ones(1, 9, 2, requires_grad=True)
    previous = torch.full((1, 2, 3, 3), 3., requires_grad=True)
    pose = torch.eye(4)[None]
    output, aligned = module(query, previous, pose, pose)
    torch.testing.assert_close(aligned, previous)
    torch.testing.assert_close(output, torch.full_like(query, 2))
    output.sum().backward()
    assert query.grad.abs().sum() > 0
    if detach:
        assert previous.grad is None
    else:
        assert previous.grad.abs().sum() > 0


def test_temporal_missing_history_and_scene_reset(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = TemporalSelfAttention(2, 1, 1, bev_shape=(3, 3))
    identity_attention(module.attention)
    query = torch.randn(2, 9, 2)
    no_history, context = module(query)
    torch.testing.assert_close(no_history, query)
    torch.testing.assert_close(context.flatten(2).transpose(1, 2), query)
    previous = torch.full((2, 2, 3, 3), 100.)
    poses = torch.eye(4).repeat(2, 1, 1)
    current = poses.clone()
    current[1, 0, 3] = 1000
    output, aligned = module(query, previous, poses, current, torch.tensor([True, False]))
    torch.testing.assert_close(output[0], (query[0] + 100) / 2)
    torch.testing.assert_close(output[1], query[1])
    torch.testing.assert_close(aligned[1].flatten(1).T, query[1])


@pytest.mark.parametrize('motion', ['translation', 'yaw', 'combined'])
def test_temporal_alignment_direction_against_coordinate_ramp(identity_attention: Callable[[MultiScaleDeformableAttention], None], motion: str) -> None:
    module = TemporalSelfAttention(2, 1, 1, bev_shape=(5, 5), bev_range=(-2.5, -2.5, 2.5, 2.5))
    identity_attention(module.attention)
    yy, xx = torch.meshgrid(torch.arange(-2., 3.), torch.arange(-2., 3.), indexing='ij')
    history = torch.stack((xx, yy))[None]
    previous_pose = torch.eye(4)[None]
    current_pose = previous_pose.clone()
    if motion in ('yaw', 'combined'):
        current_pose[0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])

    if motion in ('translation', 'combined'):
        current_pose[0, 0, 3] = 1

    output, aligned = module(torch.zeros(1, 25, 2), history, previous_pose, current_pose)
    source_xy = torch.stack((xx, yy), dim=-1) @ current_pose[0, :2, :2].T + current_pose[0, :2, 3]
    inside = (source_xy.abs() <= 2).all(dim=-1)
    torch.testing.assert_close(aligned[0, :, inside].T, source_xy[inside], atol=1e-6, rtol=0)
    torch.testing.assert_close(output[0].reshape(5, 5, 2)[inside], source_xy[inside] / 2, atol=1e-6, rtol=0)


def test_temporal_chunking_offsets_conditioning_and_out_of_range() -> None:
    torch.manual_seed(9)
    module = TemporalSelfAttention(4, 2, 2, bev_shape=(3, 4), query_chunk_size=None, detach_history=False)
    with torch.no_grad():
        module.attention.sampling_offsets.weight.normal_(std=0.05)
        module.attention.attention_weights.weight.normal_(std=0.05)

    chunked = copy.deepcopy(module)
    chunked.attention.query_chunk_size = 5
    query = torch.randn(1, 12, 4, requires_grad=True)
    previous = torch.randn(1, 4, 3, 4, requires_grad=True)
    pose = torch.eye(4)[None]
    first, _ = module(query, previous, pose, pose)
    second, _ = chunked(query, previous, pose, pose)
    torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)
    first_grad = torch.autograd.grad(first.square().sum(), [query, previous, *module.parameters()])
    second_grad = torch.autograd.grad(second.square().sum(), [query, previous, *chunked.parameters()])
    for one, two in zip(first_grad, second_grad):
        torch.testing.assert_close(one, two, atol=2e-5, rtol=1e-4)
        assert torch.isfinite(one).all()

    assert module.attention.sampling_offsets.in_features == 8
    assert module.attention.attention_weights.in_features == 8
    assert first_grad[2].abs().sum() > 0
    current_pose = pose.clone()
    current_pose[:, 0, 3] = 1000
    output, aligned = module(query, previous, pose, current_pose)
    assert aligned.count_nonzero() == 0
    assert torch.isfinite(output).all()


def test_attention_config_and_validation() -> None:
    config = ModelConfig(model_dim=8, num_attention_heads=2, bev_shape=(3, 4), attention_chunk_size=5)
    assert SpatialCrossAttention.from_config(config).reference_points.shape == (12, 4, 3)
    assert TemporalSelfAttention.from_config(config).bev_shape == (3, 4)
    with pytest.raises(ValueError):
        ModelConfig(bev_shape=(0, 4))

    with pytest.raises(ValueError):
        ModelConfig(model_dim=7)

    module = TemporalSelfAttention(2, 1, bev_shape=(2, 2))
    with pytest.raises(ValueError, match='Valid history'):
        module(torch.zeros(1, 4, 2), history_valid_mask=torch.ones(1, dtype=torch.bool))

    with pytest.raises(ValueError, match='poses'):
        module(torch.zeros(1, 4, 2), previous_bev=torch.zeros(1, 2, 2, 2))


def test_temporal_source_softmax_is_independent_and_mean_is_fixed(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = TemporalSelfAttention(2, 1, 2, bev_shape=(3, 3), bev_range=(-1.5, -1.5, 1.5, 1.5))
    identity_attention(module.attention)
    query = torch.ones(1, 9, 2)
    previous = torch.full((1, 2, 3, 3), 3.)
    pose = torch.eye(4)[None]
    with torch.no_grad():
        module.attention.attention_weights.bias.copy_(torch.tensor([100., 100., -100., -100.]))

    output, _ = module(query, previous, pose, pose)
    torch.testing.assert_close(output, torch.full_like(query, 2.))
    shifted = pose.clone()
    shifted[:, 0, 3] = 100
    output, _ = module(query, previous, pose, shifted)
    torch.testing.assert_close(output, query / 2)


def test_temporal_positions_only_condition_direct_predictors(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = TemporalSelfAttention(2, 1, 1, bev_shape=(3, 3))
    identity_attention(module.attention)
    query = torch.randn(2, 9, 2)
    position = torch.randn(1, 9, 2, requires_grad=True)
    captured = {}

    def capture(layer: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        captured.update(kwargs)

    hook = module.attention.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        output, aligned = module(query, query_pos=position)
    finally:
        hook.remove()

    torch.testing.assert_close(output, query)
    torch.testing.assert_close(aligned.flatten(2).transpose(1, 2), query)
    torch.testing.assert_close(captured['query'], torch.cat((query, query + position), dim=-1))
    for feature in captured['features']:
        torch.testing.assert_close(feature.flatten(2).transpose(1, 2), query)

    with torch.no_grad():
        module.attention.sampling_offsets.weight[:, 2:].fill_(0.01)

    changed, _ = module(query, query_pos=position)
    changed.square().sum().backward()
    assert position.grad is not None and position.grad.abs().sum() > 0
    assert not torch.allclose(changed, output)


def test_spatial_total_point_layout_radial_initialization_and_weighting() -> None:
    module = SpatialCrossAttention(1, 1, 1, 8, 4, bev_shape=(1, 1))
    with torch.no_grad():
        module.attention.value_proj.weight.fill_(1)
        module.attention.value_proj.bias.zero_()
        module.attention.output_proj.weight.fill_(1)
        module.attention.output_proj.bias.zero_()
        module.attention.attention_weights.bias.copy_(torch.arange(8.) / 10)

    points = torch.tensor([[[4., 10., 1.], [8., 10., 1.], [12., 10., 1.], [16., 10., 1.]]])
    feature = torch.arange(32.).expand(1, 1, 1, 32, 32).clone().requires_grad_()
    result = module(torch.zeros(1, 1, 1), [feature], torch.eye(4)[None, None], torch.eye(3)[None, None], (32, 32), points)
    sampled_x = torch.tensor([5., 10., 15., 20., 9., 14., 19., 24.])
    expected = (sampled_x * (torch.arange(8.) / 10).softmax(0)).sum()
    torch.testing.assert_close(result.squeeze(), expected)
    result.sum().backward()
    torch.testing.assert_close(feature.grad.sum(), torch.tensor(1.))
    assert module.attention.num_levels == 1
    assert module.attention.num_points == 8
    with pytest.raises(ValueError, match='divisible'):
        SpatialCrossAttention(num_points=7)

    with pytest.raises(ValueError, match='divisible'):
        ModelConfig(num_spatial_sampling_points=7)
