from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

import torch

from src.configs import ModelConfig
from src.models import BEVEncoder, BEVFormer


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


@pytest.mark.parametrize('settings', [{'num_encoder_layers': 0}, {'ffn_dim': 0}, {'encoder_dropout': 1.}, {'position_variant': 'unknown'}])
def test_invalid_encoder_config(settings: Dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**settings)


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
