import copy
from typing import Callable, Dict, List

import pytest

import torch
from torch import Tensor

from src.models import MultiScaleDeformableAttention, multi_scale_deformable_sample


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


@pytest.mark.parametrize('settings', [{'model_dim': 7}, {'num_heads': 0}, {'num_levels': 0}, {'num_points': 0}, {'query_chunk_size': 0}])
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
