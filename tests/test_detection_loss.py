from pathlib import Path

import pytest

import torch

from src.configs import LossConfig, ModelConfig
from src.loss import DetectionLoss, HungarianMatcher
from src.models import DetectionHead


def test_known_matching_and_permutation_invariance() -> None:
    encoded = torch.tensor([[0.2, 0.3, 0.4, 0., 0., 0., 0., 1.], [0.8, 0.7, 0.6, 0., 0., 0., 0., 1.]])
    logits = torch.full((1, 3, 10), -4.)
    logits[0, 0, 2], logits[0, 1, 1] = 4., 4.
    boxes = torch.stack((encoded[1], encoded[0], encoded[0]))[None].requires_grad_()
    logits.requires_grad_()
    targets = [{'labels': torch.tensor([1, 2]), 'encoded_boxes': encoded}]
    predictions = {'class_logits': logits, 'box_predictions': boxes}
    rows, columns = HungarianMatcher()(predictions, targets)[0]
    assert rows.tolist() == [0, 1] and columns.tolist() == [1, 0]
    losses = DetectionLoss()(predictions, targets)
    assert losses['loss_bbox'] == 0
    permutation = torch.tensor([2, 0, 1])
    shuffled = DetectionLoss()({'class_logits': logits[:, permutation], 'box_predictions': boxes[:, permutation]}, targets)
    torch.testing.assert_close(shuffled['loss'], losses['loss'])
    losses['loss'].backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert torch.isfinite(boxes.grad).all()


def test_empty_targets_focal_oracle_and_zero_regression() -> None:
    logits = torch.zeros(1, 2, 10, requires_grad=True)
    boxes = torch.zeros(1, 2, 8, requires_grad=True)
    targets = [{'labels': torch.empty(0, dtype=torch.int64), 'encoded_boxes': torch.empty(0, 8)}]
    losses = DetectionLoss()({'class_logits': logits, 'box_predictions': boxes}, targets)
    expected = 20 * 0.75 * 0.5 ** 2 * torch.log(torch.tensor(2.)) * 2
    torch.testing.assert_close(losses['loss_cls'], expected)
    assert losses['loss_bbox'] == 0
    losses['loss'].backward()
    assert (logits.grad > 0).all()
    assert boxes.grad.count_nonzero() == 0


def test_l1_weights_auxiliary_and_configuration_roundtrip(tmp_path: Path) -> None:
    config = LossConfig(classification_weight=0., box_weight=0.25, box_code_weights=(2., 1., 1., 1., 1., 1., 1., 1.))
    config.save(tmp_path / 'loss.json')
    assert LossConfig.load(tmp_path / 'loss.json') == config
    target = torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]])
    boxes = target[None, None].repeat(2, 1, 1, 1)
    boxes[..., 0] += 0.2
    boxes.requires_grad_()
    classes = torch.zeros(2, 1, 1, 10, requires_grad=True)
    predictions = {'class_logits': classes[-1], 'box_predictions': boxes[-1], 'all_class_logits': classes, 'all_box_predictions': boxes}
    losses = DetectionLoss(config)(predictions, [{'labels': torch.tensor([0]), 'encoded_boxes': target}])
    torch.testing.assert_close(losses['loss_bbox'], torch.tensor(0.1))
    torch.testing.assert_close(losses['loss'], torch.tensor(0.2))
    losses['loss'].backward()
    assert (boxes.grad[..., 0] > 0).all()


def test_decoder_supervised_backward() -> None:
    head = DetectionHead(ModelConfig(model_dim=16, bev_shape=(4, 4), num_object_queries=4, num_decoder_layers=2, decoder_ffn_dim=32))
    bev = torch.randn(2, 16, 4, 4, requires_grad=True)
    targets = [
        {'labels': torch.tensor([3]), 'encoded_boxes': torch.tensor([[0.4, 0.5, 0.6, 0.7, 1., 0.3, 0., 1.]])},
        {'labels': torch.empty(0, dtype=torch.int64), 'encoded_boxes': torch.empty(0, 8)}
    ]
    losses = DetectionLoss()(head(bev), targets)
    losses['loss'].backward()
    assert torch.isfinite(bev.grad).all() and bev.grad.abs().sum() > 0
    for layer in head.layers:
        assert layer['regression'][-1].weight.grad.abs().sum() > 0
        assert layer['classification'].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('invalid', ['nan', 'label', 'dimensions', 'yaw', 'batch'])
def test_invalid_targets_fail_loudly(invalid: str) -> None:
    predictions = {'class_logits': torch.zeros(1, 2, 10), 'box_predictions': torch.zeros(1, 2, 8)}
    targets = [{'labels': torch.tensor([0]), 'encoded_boxes': torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]])}]
    if invalid == 'nan':
        targets[0]['encoded_boxes'][0, 0] = float('nan')
    elif invalid == 'label':
        targets[0]['labels'][0] = 10
    elif invalid == 'dimensions':
        targets[0]['encoded_boxes'][0, 3] = 1000
    elif invalid == 'yaw':
        targets[0]['encoded_boxes'][0, 7] = 0
    else:
        targets = []

    with pytest.raises(ValueError):
        DetectionLoss()(predictions, targets)
