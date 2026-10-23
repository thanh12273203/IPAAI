import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pytest
from torchvision.models import resnet18, resnet50

import torch
from torch import Tensor

from src.configs import DataConfig, ModelConfig
from src.models import (
    BEVEncoder,
    BEVFormer,
    DetectionHead,
    FPN,
    ImageEncoder,
    MultiScaleDeformableAttention,
    ResNet18,
    ResNet50,
    SpatialCrossAttention,
    TemporalSelfAttention,
    multi_scale_deformable_sample
)


# Image encoder

@pytest.fixture(autouse=True)
def limited_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('architecture', ['resnet18', 'resnet50'])
def test_local_resnet_matches_independent_torchvision(tmp_path: Path, architecture: str) -> None:
    torch.manual_seed(3)
    reference = resnet18 if architecture == 'resnet18' else resnet50
    backbone = ResNet18 if architecture == 'resnet18' else ResNet50
    oracle = reference(weights=None).eval()
    checkpoint = tmp_path / f'{architecture}.pth'
    torch.save(oracle.state_dict(), checkpoint)
    local = backbone(str(checkpoint)).eval()
    images = torch.randn(2, 3, 65, 97)
    with torch.no_grad():
        features = oracle.maxpool(oracle.relu(oracle.bn1(oracle.conv1(images))))
        expected_c4 = oracle.layer3(oracle.layer2(oracle.layer1(features)))
        expected_c5 = oracle.layer4(expected_c4)
        actual = local(images)

    torch.testing.assert_close(actual[0], expected_c4)
    torch.testing.assert_close(actual[1], expected_c5)
    assert local.initialization['source'] == 'checkpoint'
    assert len(local.initialization['sha256']) == 64
    torch.save({'unexpected': torch.zeros(1)}, checkpoint)
    with pytest.raises(RuntimeError):
        backbone(str(checkpoint))


@pytest.mark.parametrize('model_dim', [128])
def test_camera_order_and_odd_spatial_sizes(model_dim: int) -> None:
    model = ImageEncoder(ModelConfig(model_dim=model_dim)).eval()
    images = torch.randn(2, 6, 3, 65, 97)
    order = torch.tensor([4, 2, 5, 0, 1, 3])
    with torch.no_grad():
        features = model(images)
        permuted = model(images[:, order])
        separate = model(images[:1])

    for stride, level, reordered, first in zip((16, 32, 64), features, permuted, separate):
        assert level.shape == (2, 6, model_dim, (65 + stride - 1) // stride, (97 + stride - 1) // stride)
        torch.testing.assert_close(reordered, level[:, order])
        torch.testing.assert_close(first, level[:1])


def test_fpn_top_down_gradient_and_backbone_training() -> None:
    fpn = FPN(16)
    c4 = torch.randn(2, 256, 5, 7, requires_grad=True)
    c5 = torch.randn(2, 512, 3, 4, requires_grad=True)
    fpn([c4, c5])[0].square().mean().backward()
    assert c4.grad.abs().sum() > 0
    assert c5.grad.abs().sum() > 0
    model = ImageEncoder(ModelConfig(model_dim=16)).train()
    features = model(torch.randn(1, 6, 3, 64, 96))
    sum(level.square().mean() for level in features).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    assert model.backbone.conv1.weight.grad.abs().sum() > 0
    assert model.fpn.output6.weight.grad.abs().sum() > 0


def test_frozen_batch_norm_and_invalid_input() -> None:
    model = ImageEncoder(ModelConfig(model_dim=16, freeze_batch_norm=True)).train()
    before = model.backbone.bn1.running_mean.clone()
    model(torch.randn(1, 6, 3, 32, 32))
    torch.testing.assert_close(before, model.backbone.bn1.running_mean)
    assert model.backbone.bn1.weight.requires_grad
    with pytest.raises(ValueError, match='one temporal frame'):
        model(torch.zeros(1, 4, 6, 3, 32, 32))

    with pytest.raises(ValueError, match='Normalize'):
        model(torch.zeros(1, 6, 3, 32, 32, dtype=torch.uint8))

    with pytest.raises(ValueError, match='half C4'):
        model.fpn([torch.zeros(1, 256, 5, 7), torch.zeros(1, 512, 5, 7)])


# Attention fixture

@pytest.fixture
def identity_attention() -> Callable[[MultiScaleDeformableAttention], None]:
    def initialize(module: MultiScaleDeformableAttention) -> None:
        with torch.no_grad():
            for projection in (module.value_proj, module.output_proj):
                projection.weight.copy_(torch.eye(module.model_dim))
                projection.bias.zero_()

            module.sampling_offsets.weight.zero_()
            module.sampling_offsets.bias.zero_()
            module.attention_weights.weight.zero_()
            module.attention_weights.bias.zero_()

    return initialize


# Deformable attention

def _bilinear_oracle(values: List[Tensor], locations: Tensor, weights: Tensor) -> Tensor:
    batch, queries, heads, levels, points = weights.shape
    channels = values[0].shape[2]
    result = torch.zeros(batch, queries, heads, channels)
    for b in range(batch):
        for query in range(queries):
            for head in range(heads):
                total = torch.zeros(channels)
                for level in range(levels):
                    height, width = values[level].shape[-2:]
                    for point in range(points):
                        x = locations[b, query, head, level, point, 0] * width - 0.5
                        y = locations[b, query, head, level, point, 1] * height - 0.5
                        left, top = int(torch.floor(x).item()), int(torch.floor(y).item())
                        for row in (top, top + 1):
                            for column in (left, left + 1):
                                if 0 <= row < height and 0 <= column < width:
                                    coefficient = (1 - (x - column).abs()) * (1 - (y - row).abs())
                                    total = total + values[level][b, head, :, row, column] * coefficient * weights[b, query, head, level, point]

                result[b, query, head] = total

    return result.reshape(batch, queries, heads * channels)


def test_sampling_matches_independent_bilinear_values_and_gradients() -> None:
    torch.manual_seed(11)
    values = [torch.randn(2, 2, 3, 3, 5, requires_grad=True), torch.randn(2, 2, 3, 2, 3, requires_grad=True)]
    locations = (torch.rand(2, 3, 2, 2, 2, 2) * 1.4 - 0.2).requires_grad_()
    weights = torch.rand(2, 3, 2, 2, 2, requires_grad=True)
    actual = multi_scale_deformable_sample(values, locations, weights, query_chunk_size=2)
    expected = _bilinear_oracle(values, locations, weights)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    inputs = [*values, locations, weights]
    actual_gradients = torch.autograd.grad(actual.square().sum(), inputs)
    expected_gradients = torch.autograd.grad(expected.square().sum(), inputs)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=3e-5, rtol=2e-4)


def test_exact_pixel_center_and_zero_padding() -> None:
    values = [torch.tensor([[[[[2., 4.], [6., 8.]]]]])]
    locations = torch.tensor([0.25, 0.25, 0., 0., -1., -1.]).reshape(1, 3, 1, 1, 1, 2)
    result = multi_scale_deformable_sample(values, locations, torch.ones(1, 3, 1, 1, 1))
    torch.testing.assert_close(result.flatten(), torch.tensor([2., 0.5, 0.]))


def test_masking_renormalization_and_output_bias(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = MultiScaleDeformableAttention(2, 1, 2, 1)
    identity_attention(module)
    query = torch.zeros(1, 3, 2)
    references = torch.full((1, 3, 2, 2), 0.5)
    features = [torch.full((1, 2, 3, 5), 3.), torch.full((1, 2, 2, 3), 7.)]
    valid = torch.tensor([[[True, True], [True, False], [False, False]]])
    with torch.no_grad():
        module.output_proj.bias.fill_(2)

    result = module(query, references, features, reference_valid_mask=valid)
    torch.testing.assert_close(result, torch.tensor([[[7., 7.], [5., 5.], [0., 0.]]]))
    with torch.no_grad():
        module.output_proj.bias.zero_()
        module.value_proj.bias.fill_(100)

    masks = [torch.zeros(1, 3, 5, dtype=torch.bool), torch.zeros(1, 2, 3, dtype=torch.bool)]
    torch.testing.assert_close(module(query, references, features, feature_valid_masks=masks), torch.zeros_like(query))
    references.fill_(2)
    torch.testing.assert_close(module(query, references, features), torch.zeros_like(query))


def test_point_and_box_offset_units(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = MultiScaleDeformableAttention(1, 1, 1, 1)
    identity_attention(module)
    with torch.no_grad():
        module.sampling_offsets.bias[0] = 1

    query = torch.zeros(1, 1, 1)
    feature = torch.arange(8.).repeat(4, 1).reshape(1, 1, 4, 8)
    point = torch.tensor([0.5, 0.5]).reshape(1, 1, 1, 2)
    box = torch.tensor([0.5, 0.5, 0.5, 0.5]).reshape(1, 1, 1, 4)
    torch.testing.assert_close(module(query, point, [feature]), torch.tensor([[[4.5]]]))
    torch.testing.assert_close(module(query, box, [feature]), torch.tensor([[[5.5]]]))


def test_initialization_and_chunk_gradient_equivalence() -> None:
    torch.manual_seed(12)
    module = MultiScaleDeformableAttention(8, 2, 2, 2, query_chunk_size=None)
    offsets = module.sampling_offsets.bias.reshape(2, 2, 2, 2)
    torch.testing.assert_close(offsets[0, 0], torch.tensor([[1., 0.], [2., 0.]]))
    assert module.attention_weights.weight.count_nonzero() == 0
    with torch.no_grad():
        # Nonzero projections make query gradients observable beyond initialization.
        module.sampling_offsets.weight.normal_(std=0.03)
        module.attention_weights.weight.normal_(std=0.1)

    chunked = copy.deepcopy(module)
    chunked.query_chunk_size = 3
    query = torch.randn(2, 7, 8, requires_grad=True)
    references = torch.full((2, 7, 2, 2), 0.5, requires_grad=True)
    features = [torch.randn(2, 8, 5, 7, requires_grad=True), torch.randn(2, 8, 3, 4, requires_grad=True)]
    dense = module(query, references, features)
    chunks = chunked(query, references, features)
    torch.testing.assert_close(dense, chunks, atol=1e-6, rtol=1e-5)
    inputs = [query, references, *features]
    dense_gradients = torch.autograd.grad(dense.square().sum(), inputs + list(module.parameters()))
    chunk_gradients = torch.autograd.grad(chunks.square().sum(), inputs + list(chunked.parameters()))
    for first, second in zip(dense_gradients, chunk_gradients):
        torch.testing.assert_close(first, second, atol=2e-5, rtol=2e-4)
        assert torch.isfinite(first).all()

    assert all(gradient.abs().sum() > 0 for gradient in dense_gradients)


def test_empty_queries_and_all_invalid_backward() -> None:
    module = MultiScaleDeformableAttention(4, 2, 1, 2)
    empty = module(torch.empty(1, 0, 4), torch.empty(1, 0, 1, 2), [torch.randn(1, 4, 3, 3)])
    assert empty.shape == (1, 0, 4)
    query = torch.randn(1, 2, 4, requires_grad=True)
    features = [torch.randn(1, 4, 3, 3, requires_grad=True)]
    output = module(query, torch.full((1, 2, 1, 2), 0.5), features, torch.zeros(1, 2, 1, dtype=torch.bool))
    output.sum().backward()
    assert output.count_nonzero() == 0
    assert torch.isfinite(query.grad).all()
    assert features[0].grad.count_nonzero() == 0
    values = [torch.ones(1, 2, 2, 3, 3, requires_grad=True)]
    result = multi_scale_deformable_sample(values, torch.empty(1, 0, 2, 1, 2, 2), torch.empty(1, 0, 2, 1, 2))
    result.sum().backward()
    assert result.shape == (1, 0, 4)


@pytest.mark.parametrize('settings', [{'model_dim': 7}, {'query_chunk_size': 0}])
def test_invalid_settings(settings: Dict[str, int]) -> None:
    with pytest.raises(ValueError):
        MultiScaleDeformableAttention(**settings)


def test_invalid_shapes_and_nonfinite_inputs() -> None:
    module = MultiScaleDeformableAttention(4, 2, 1, 2)
    query = torch.zeros(1, 2, 4)
    references = torch.full((1, 2, 1, 2), 0.5)
    features = [torch.zeros(1, 4, 3, 4)]
    with pytest.raises(ValueError, match='Feature-level'):
        module(query, references, [])

    with pytest.raises(ValueError, match='Boolean'):
        module(query, references, features, torch.ones(1, 2, 1))

    with pytest.raises(ValueError, match='positive'):
        module(query, torch.zeros(1, 2, 1, 4), features)

    references[0, 0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        module(query, references, features)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_cuda_autocast_and_backward(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unavailable.')

    torch.manual_seed(18)
    module = MultiScaleDeformableAttention(32, 4, 3, 4, query_chunk_size=13).cuda()
    query = torch.randn(2, 37, 32, device='cuda', requires_grad=True)
    references = torch.full((2, 37, 3, 2), 0.5, device='cuda', requires_grad=True)
    features = [torch.randn(2, 32, h, w, device='cuda', requires_grad=True) for h, w in ((9, 13), (5, 7), (3, 4))]
    expected = module(query, references, features)
    with torch.autocast('cuda', dtype=dtype):
        actual = module(query, references, features)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.04)
    actual.float().square().mean().backward()
    assert references.grad.dtype == torch.float32
    assert references.grad.abs().sum() > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in module.parameters())
    assert all(feature.grad is not None and feature.grad.abs().sum() > 0 for feature in features)


def test_explicit_visibility_preserves_half_pixel_boundary(identity_attention: Callable[[MultiScaleDeformableAttention], None]) -> None:
    module = MultiScaleDeformableAttention(1, 1, 1, 1)
    identity_attention(module)
    query = torch.zeros(1, 1, 1)
    feature = torch.ones(1, 1, 2, 2)
    # A valid camera pixel near the final edge may map slightly beyond one.
    reference = torch.tensor([1.1, 0.5]).reshape(1, 1, 1, 2)
    automatic = module(query, reference, [feature])
    explicit = module(query, reference, [feature], torch.ones(1, 1, 1, dtype=torch.bool))
    torch.testing.assert_close(automatic, torch.zeros_like(automatic))
    torch.testing.assert_close(explicit, torch.full_like(explicit, 0.3))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_large_finite_values_do_not_overflow_before_fp32_sampling(
    device: str,
    identity_attention: Callable[[MultiScaleDeformableAttention], None]
) -> None:
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable.')

    module = MultiScaleDeformableAttention(4, 1, 1, 1).to(device)
    identity_attention(module)
    with torch.no_grad():
        module.value_proj.weight.mul_(2)

    query = torch.zeros(1, 1, 4, device=device, requires_grad=True)
    reference = torch.zeros(1, 1, 1, 2, device=device)
    feature = torch.full((1, 4, 2, 2), 40000., device=device, dtype=torch.float16, requires_grad=True)
    # Projection reaches 80,000; bilinear boundary sampling retains one quarter.
    with torch.autocast(device_type=device, dtype=torch.float16):
        result = module(query, reference, [feature])

    torch.testing.assert_close(result.float(), torch.full((1, 1, 4), 20000., device=device))
    result.float().mean().backward()
    assert torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in module.parameters())


# Spatiotemporal attention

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


# Detection head

def test_decoder_full_reference_gradient_matches_forward_derivative() -> None:
    torch.manual_seed(29)
    head = DetectionHead(ModelConfig(
        model_dim=8,
        bev_shape=(3, 3),
        num_object_queries=2,
        num_decoder_layers=2,
        num_decoder_heads=2,
        decoder_ffn_dim=16,
        decoder_dropout=0
    )).eval().requires_grad_(False)
    for layer in head.layers:
        torch.nn.init.normal_(layer['regression'][-1].weight, std=0.25)

    before = {name: value.clone() for name, value in head.state_dict().items()}
    bev = torch.randn(1, 8, 3, 3, requires_grad=True)
    legacy = head(bev)
    full = head(bev, detach_references=False)
    for name in legacy:
        torch.testing.assert_close(full[name], legacy[name], rtol=0, atol=0)

    gradient, = torch.autograd.grad(full['box_predictions'][0, 0, 0], bev)
    legacy_gradient, = torch.autograd.grad(legacy['box_predictions'][0, 0, 0], bev)
    discrepancies = []
    for _ in range(3):
        direction = torch.randn_like(bev)
        direction /= direction.norm()
        analytic = (gradient * direction).sum()
        detached = (legacy_gradient * direction).sum()
        for step in (0.01, 0.003):
            plus = head(bev + step * direction)['box_predictions'][0, 0, 0]
            minus = head(bev - step * direction)['box_predictions'][0, 0, 0]
            numerical = (plus - minus) / (2 * step)
            torch.testing.assert_close(analytic, numerical, rtol=0.08, atol=8e-6)
            discrepancies.append(float((detached - numerical).abs().detach()))

    assert max(discrepancies) > 1e-4
    assert bev.grad is None
    assert all(parameter.grad is None for parameter in head.parameters())
    for name, value in head.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_decoder_shapes_refinement_and_gradients() -> None:
    torch.manual_seed(3)
    config = ModelConfig(model_dim=16, bev_shape=(4, 5), num_object_queries=7, num_decoder_layers=2, decoder_ffn_dim=32, decoder_dropout=0.)
    assert config.detection_center_range == DataConfig().center_range
    head = DetectionHead(config)
    bev = torch.randn(2, 16, 4, 5, requires_grad=True)
    outputs = head(bev)
    assert outputs['all_class_logits'].shape == (2, 2, 7, 10)
    assert outputs['all_box_predictions'].shape == (2, 2, 7, 8)
    assert outputs['box_predictions'].dtype == torch.float32
    torch.testing.assert_close(outputs['all_box_predictions'][0], outputs['all_box_predictions'][1])
    loss = outputs['all_class_logits'].square().mean() + outputs['all_box_predictions'].square().mean()
    loss.backward()
    assert bev.grad is not None and torch.isfinite(bev.grad).all() and bev.grad.abs().sum() > 0
    for layer in head.layers:
        assert layer['regression'][-1].weight.grad.abs().sum() > 0
        assert layer['classification'][-1].weight.grad.abs().sum() > 0
        assert layer['cross_attention'].value_proj.weight.grad.abs().sum() > 0

    with torch.no_grad():
        head.layers[0]['regression'][-1].bias[:3].fill_(0.5)

    refined = head(bev)['all_box_predictions']
    expected = (torch.logit(outputs['all_box_predictions'][0, ..., :3].clamp(1e-5, 1 - 1e-5)) + 0.5).sigmoid()
    torch.testing.assert_close(refined[0, ..., :3], expected)
    torch.testing.assert_close(refined[1, ..., :3], expected)
    head.zero_grad(set_to_none=True)
    head(bev)['box_predictions'].sum().backward()
    assert head.layers[0]['regression'][-1].weight.grad is None


def test_decode_known_boxes_topk_and_empty() -> None:
    config = ModelConfig(num_object_queries=2, max_detections=2, detection_score_threshold=0.5)
    head = DetectionHead(config)
    logits = torch.full((1, 2, 10), -20.)
    logits[0, 0, 3], logits[0, 1, 5] = 4., 3.
    encoded = torch.tensor([[[0.5, 0.5, 0.5, 0., 0., 0., 1., 0.], [0., 0., 0., 0., 0., 0., 0., 1.]]])
    result = head.decode({'class_logits': logits, 'box_predictions': encoded})[0]
    assert result['labels'].tolist() == [3, 5]
    assert result['query_indices'].tolist() == [0, 1]
    torch.testing.assert_close(result['boxes'][0], torch.tensor([0., 0., -1., 1., 1., 1., torch.pi / 2]))
    torch.testing.assert_close(result['boxes'][1, :3], torch.tensor([-51.2, -51.2, -5.]))
    logits.fill_(-20.)
    empty = head.decode({'class_logits': logits, 'box_predictions': encoded})[0]
    assert empty['boxes'].shape == (0, 7) and empty['labels'].shape == (0,)
    encoded[..., 3] = 1000
    with pytest.raises(ValueError, match='dimensions'):
        head.decode({'class_logits': logits, 'box_predictions': encoded})


def test_target_config_mismatch_is_rejected() -> None:
    config = ModelConfig()
    config.validate_data_config(DataConfig())
    with pytest.raises(ValueError, match='must match'):
        config.validate_data_config(DataConfig(center_range=(-20., -20., -5., 20., 20., 3.)))


# BEVFormer

def test_attack_candidate_preserves_history_and_full_image_gradients() -> None:
    from src.engine import TemporalBEVState

    torch.manual_seed(29)
    model = BEVFormer(ModelConfig(
        model_dim=8,
        bev_shape=(3, 3),
        bev_range=(-2., -2., 2., 2.),
        num_attention_heads=2,
        ffn_dim=16,
        encoder_dropout=0,
        num_object_queries=2,
        num_decoder_layers=2,
        num_decoder_heads=2,
        decoder_ffn_dim=16,
        decoder_dropout=0
    )).eval().requires_grad_(False)
    for layer in model.detection_head.layers:
        torch.nn.init.normal_(layer['regression'][-1].weight, std=0.25)

    versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    images = torch.randn(1, 1, 6, 3, 32, 32, requires_grad=True)
    transforms = torch.eye(4).repeat(1, 1, 6, 1, 1)
    transforms[..., 2, 3] = 10
    batch = {
        'images': images,
        'camera_from_ego': transforms,
        'camera_intrinsics': torch.tensor([[10., 0., 16.], [0., 10., 16.], [0., 0., 1.]]).repeat(1, 1, 6, 1, 1),
        'ego_to_global': torch.eye(4).reshape(1, 1, 4, 4),
        'sample_tokens': ['history'],
        'scene_tokens': ['scene'],
        'timestamps': torch.tensor([[1]])
    }
    state = TemporalBEVState()
    with torch.no_grad():
        state.forward(model, batch)

    previous = state.bev.clone()
    current_images = images.detach().clone().requires_grad_()
    current = {**batch, 'images': current_images, 'sample_tokens': ['current'], 'timestamps': torch.tensor([[2]])}
    legacy = state.candidate(model, current)
    full = state.candidate(model, current, detach_decoder_references=False)
    for name in legacy.output:
        torch.testing.assert_close(full.output[name], legacy.output[name], rtol=0, atol=0)

    gradient, = torch.autograd.grad(full.output['box_predictions'][0, 0, 0], current_images)
    legacy_gradient, = torch.autograd.grad(legacy.output['box_predictions'][0, 0, 0], current_images)
    repeated = state.candidate(model, current)
    repeated_gradient, = torch.autograd.grad(repeated.output['box_predictions'][0, 0, 0], current_images)
    torch.testing.assert_close(repeated_gradient, legacy_gradient, rtol=0, atol=0)
    assert torch.isfinite(gradient).all()
    assert (gradient.abs().sum(dim=(-1, -2, -3)) > 0).all()
    assert (gradient - legacy_gradient).abs().max() > 1e-8
    assert images.grad is None and current_images.grad is None
    assert not state.bev.requires_grad
    assert state.token == 'history'
    torch.testing.assert_close(state.bev, previous, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert versions == {name: value._version for name, value in model.state_dict(keep_vars=True).items()}


def test_encoder_order_history_reset_and_gradients() -> None:
    torch.manual_seed(17)
    config = ModelConfig(model_dim=16, bev_shape=(3, 4), bev_range=(-2., -2., 2., 2.), num_encoder_layers=2, ffn_dim=32, encoder_dropout=0.)
    encoder = BEVEncoder(config)
    # Positions affect predictors only; their zero initialization blocks the
    # position gradient until those predictors have learned nonzero weights.
    with torch.no_grad():
        for layer in encoder.layers:
            layer['temporal'].attention.sampling_offsets.weight.normal_(std=0.01)
            layer['spatial'].attention.sampling_offsets.weight.normal_(std=0.01)

    features = [torch.randn(2, 6, 16, size, size, requires_grad=True) for size in (8, 4, 2)]
    transforms = torch.eye(4).repeat(2, 6, 1, 1)
    transforms[:, :, 2, 3] = 10
    intrinsics = torch.tensor([[10., 0., 16.], [0., 10., 16.], [0., 0., 1.]]).repeat(2, 6, 1, 1)
    poses = torch.eye(4).repeat(2, 1, 1)
    previous = torch.randn(2, 16, 3, 4, requires_grad=True)
    events = []
    hooks = []
    for index, layer in enumerate(encoder.layers):
        for name in ('temporal', 'temporal_norm', 'spatial', 'spatial_norm', 'ffn', 'ffn_norm'):
            hooks.append(layer[name].register_forward_hook(lambda module, inputs, output, tag=(index, name): events.append(tag)))

    output, aligned = encoder(features, transforms, intrinsics, (32, 32), previous, poses, poses, torch.tensor([True, False]))
    assert events == [(index, name) for index in range(2) for name in ('temporal', 'temporal_norm', 'spatial', 'spatial_norm', 'ffn', 'ffn_norm')]
    for hook in hooks:
        hook.remove()

    fresh, _ = encoder(features, transforms, intrinsics, (32, 32))
    torch.testing.assert_close(output[1], fresh[1])
    assert not torch.allclose(output[0], fresh[0])
    torch.testing.assert_close(aligned[0], previous[0])
    (output * torch.randn_like(output)).mean().backward()
    assert previous.grad is None
    for value in features:
        assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0

    for parameter in (encoder.queries.weight, encoder.row_position.weight, encoder.column_position.weight):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0

    for layer in encoder.layers:
        for name in ('temporal', 'spatial', 'ffn'):
            assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in layer[name].parameters())


def test_model_image_gradients_and_state_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    config = ModelConfig(model_dim=16, bev_shape=(2, 3), bev_range=(-2., -2., 2., 2.), ffn_dim=32, encoder_dropout=0.)
    config.save(tmp_path / 'model.json')
    assert ModelConfig.load(tmp_path / 'model.json') == config
    model = BEVFormer(config).eval()
    images = torch.randn(1, 6, 3, 64, 64, requires_grad=True)
    transforms = torch.eye(4).repeat(1, 6, 1, 1)
    transforms[:, :, 2, 3] = 10
    intrinsics = torch.tensor([[20., 0., 32.], [0., 20., 32.], [0., 0., 1.]]).repeat(1, 6, 1, 1)
    outputs, state = model(images, transforms, intrinsics)
    assert state is outputs['bev_features']
    assert state.shape == (1, 16, 2, 3)
    (state * torch.randn_like(state)).mean().backward()
    assert images.grad is not None and images.grad.abs().sum() > 0
    assert next(model.image_encoder.backbone.parameters()).grad.abs().sum() > 0
    restored = BEVFormer(config).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        _, result = restored(images, transforms, intrinsics)

    torch.testing.assert_close(state, result)


@pytest.mark.parametrize('enabled', [True, False])
def test_explicit_feature_and_motion_embeddings(enabled: bool) -> None:
    config = ModelConfig(
        model_dim=8,
        bev_shape=(2, 2),
        ffn_dim=16,
        encoder_dropout=0.,
        use_camera_embeddings=enabled,
        use_level_embeddings=enabled,
        use_can_bus_embedding=enabled
    )
    model = BEVEncoder(config).eval()
    features = [torch.zeros(1, 6, 8, size, size) for size in (8, 4, 2)]
    transforms = torch.eye(4).repeat(1, 6, 1, 1)
    transforms[:, :, 2, 3] = 10
    intrinsics = torch.tensor([[1., 0., 16.], [0., 1., 16.], [0., 0., 1.]]).repeat(1, 6, 1, 1)
    signals = torch.randn(1, 18, requires_grad=True)
    captured = {}

    def capture(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        captured.update(kwargs)

    hook = model.layers[0]['spatial'].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        output, _ = model(features, transforms, intrinsics, (32, 32), can_bus=signals if enabled else None)
    finally:
        hook.remove()

    for level, feature in enumerate(captured['features']):
        expected = torch.zeros_like(feature)
        if enabled:
            expected = expected + model.camera_embeddings.weight[None, :, :, None, None]
            expected = expected + model.level_embeddings.weight[level][None, None, :, None, None]

        torch.testing.assert_close(feature, expected)
        assert features[level].count_nonzero() == 0

    if enabled:
        (output * torch.randn_like(output)).sum().backward()
        for embedding in (model.camera_embeddings, model.level_embeddings):
            assert embedding.weight.grad is not None and embedding.weight.grad.abs().sum() > 0

        assert signals.grad is not None and signals.grad.abs().sum() > 0
        with pytest.raises(ValueError, match='requires'):
            model(features, transforms, intrinsics, (32, 32))
    else:
        assert model.camera_embeddings is None and model.level_embeddings is None and model.can_bus_embedding is None
        with pytest.raises(ValueError, match='disabled'):
            model(features, transforms, intrinsics, (32, 32), can_bus=signals)


# Configs

def test_model_config_roundtrip(tmp_path: Path) -> None:
    config = ModelConfig(
        model_dim=256,
        freeze_batch_norm=True,
        bev_shape=(3, 4),
        attention_chunk_size=5,
        use_can_bus_embedding=True,
        num_object_queries=7,
        num_decoder_layers=2
    )
    path = tmp_path / 'model.json'
    config.save(path)
    assert path.read_text() == json.dumps(asdict(config), indent=2) + '\n'
    restored = ModelConfig.load(path)
    assert type(restored) is ModelConfig
    assert restored == config


def test_loaded_config_runs_validation(tmp_path: Path) -> None:
    config_type = ModelConfig
    invalid = {'model_dim': 0}
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError):
        config_type.load(path)


@pytest.mark.parametrize(
    'settings',
    [
        {'num_encoder_layers': 0},
        {'model_dim': 0},
        {'num_decoder_heads': 3},
        {'decoder_dropout': 1.},
        {'box_z_range': (1., 0.)},
        {'position_variant': 'unknown'},
        {'fpn_variant': 'unknown'}
    ]
)
def test_model_config_rejects_invalid_contract(settings: Dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**settings)


def test_resnet50_fpn_and_deeper_detector_backward() -> None:
    config = ModelConfig(
        backbone='resnet50',
        freeze_batch_norm=True,
        model_dim=256,
        bev_shape=(4, 4),
        num_encoder_layers=3,
        num_decoder_layers=6,
        num_object_queries=12
    )
    model = BEVFormer(config).train()
    images = torch.randn(1, 6, 3, 32, 48)
    cameras = torch.eye(4).repeat(1, 6, 1, 1)
    cameras[:, :, 2, 3] = 20
    intrinsics = torch.tensor([[10., 0., 24.], [0., 10., 16.], [0., 0., 1.]]).repeat(1, 6, 1, 1)
    output, _ = model(images, cameras, intrinsics)
    output['class_logits'].square().mean().backward()
    assert output['all_class_logits'].shape == (6, 1, 12, 10)
    assert model.image_encoder.backbone.conv1.weight.grad.abs().sum() > 0
    assert model.image_encoder.fpn.lateral4.in_channels == 1024
    assert model.image_encoder.fpn.lateral5.in_channels == 2048
    assert model.image_encoder.backbone.bn1.num_batches_tracked == 0


def test_object_references_cover_bev_at_initialization() -> None:
    torch.manual_seed(42)
    head = DetectionHead(ModelConfig())
    position = head.object_queries.weight[:, :128]
    references = head.reference_points(position).sigmoid()
    assert (references[:, :2].std(0) > 0.15).all()
    assert (references[:, :2].amin(0) < 0.1).all()
    assert (references[:, :2].amax(0) > 0.9).all()


def test_full_checkpoint_construction_needs_no_external_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("A full checkpoint restore must not download backbone weights.")

    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', unexpected_download)
    config = ModelConfig(backbone='resnet50', backbone_weights='IMAGENET1K_V1')
    model = BEVFormer(config, initialize_backbone=False)
    assert model.config == config
    assert model.image_encoder.backbone.initialization['source'] == 'scratch'
