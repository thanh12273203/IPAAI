import pytest

import torch

from src.configs import DataConfig, ModelConfig
from src.models import DetectionHead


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
        assert layer['classification'].weight.grad.abs().sum() > 0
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


@pytest.mark.parametrize('field,value', [('num_object_queries', 0), ('num_decoder_layers', 0), ('num_decoder_heads', 3), ('decoder_dropout', 1.), ('box_z_range', (1., 0.))])
def test_invalid_detection_config(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**{field: value})


def test_target_config_mismatch_is_rejected() -> None:
    config = ModelConfig()
    config.validate_data_config(DataConfig())
    with pytest.raises(ValueError, match='must match'):
        config.validate_data_config(DataConfig(center_range=(-20., -20., -5., 20., 20., 3.)))
