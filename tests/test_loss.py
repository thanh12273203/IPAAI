import json
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import pytest

import torch

from src.configs import LossConfig, ModelConfig
from src.loss import DetectionLoss, HungarianMatcher
from src.models import DetectionHead


# Detection loss

def test_known_matching_and_permutation_invariance() -> None:
    encoded = torch.tensor([[0.2, 0.3, 0.4, 0., 0., 0., 0., 1.], [0.8, 0.7, 0.6, 0., 0., 0., 0., 1.]])
    logits = torch.full((1, 3, 10), -4.)
    logits[0, 0, 2], logits[0, 1, 1] = 4., 4.
    boxes = torch.stack((encoded[1], encoded[0], encoded[0]))[None].requires_grad_()
    logits.requires_grad_()
    targets = [{'labels': torch.tensor([1, 2]), 'encoded_boxes': encoded}]
    predictions = {'class_logits': logits, 'box_predictions': boxes}
    rows, columns = HungarianMatcher(center_range=ModelConfig().detection_center_range)(predictions, targets)[0]
    assert rows.tolist() == [0, 1] and columns.tolist() == [1, 0]
    losses = DetectionLoss(center_range=ModelConfig().detection_center_range)(predictions, targets)
    assert losses['loss_bbox'] == 0
    permutation = torch.tensor([2, 0, 1])
    shuffled = DetectionLoss(center_range=ModelConfig().detection_center_range)(
        {'class_logits': logits[:, permutation],'box_predictions': boxes[:, permutation]},
        targets
    )
    torch.testing.assert_close(shuffled['loss'], losses['loss'])
    losses['loss'].backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert torch.isfinite(boxes.grad).all()


def test_empty_targets_focal_oracle_and_zero_regression() -> None:
    logits = torch.zeros(1, 2, 10, requires_grad=True)
    boxes = torch.zeros(1, 2, 8, requires_grad=True)
    targets = [{'labels': torch.empty(0, dtype=torch.int64), 'encoded_boxes': torch.empty(0, 8)}]
    losses = DetectionLoss(center_range=ModelConfig().detection_center_range)(
        {'class_logits': logits, 'box_predictions': boxes},
        targets
    )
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
    losses = DetectionLoss(config, center_range=(-0.5, -0.5, -0.5, 0.5, 0.5, 0.5))(predictions, [{'labels': torch.tensor([0]), 'encoded_boxes': target}])
    torch.testing.assert_close(losses['loss_bbox'], torch.tensor(0.1))
    torch.testing.assert_close(losses['loss'], torch.tensor(0.2))
    losses['loss'].backward()
    assert (boxes.grad[..., 0] > 0).all()


def test_decoder_supervised_backward() -> None:
    head = DetectionHead(ModelConfig(
        model_dim=16,
        bev_shape=(4, 4),
        num_object_queries=4,
        num_decoder_layers=2,
        decoder_ffn_dim=32
    ))
    bev = torch.randn(2, 16, 4, 4, requires_grad=True)
    targets = [
        {'labels': torch.tensor([3]), 'encoded_boxes': torch.tensor([[0.4, 0.5, 0.6, 0.7, 1., 0.3, 0., 1.]])},
        {'labels': torch.empty(0, dtype=torch.int64), 'encoded_boxes': torch.empty(0, 8)}
    ]
    losses = DetectionLoss(center_range=ModelConfig().detection_center_range)(head(bev), targets)
    losses['loss'].backward()
    assert torch.isfinite(bev.grad).all() and bev.grad.abs().sum() > 0
    for layer in head.layers:
        assert layer['regression'][-1].weight.grad.abs().sum() > 0
        assert layer['classification'][-1].weight.grad.abs().sum() > 0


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
        DetectionLoss(center_range=ModelConfig().detection_center_range)(predictions, targets)


def test_matching_prioritizes_twenty_meter_error_over_reversed_yaw() -> None:
    bounds = ModelConfig().detection_center_range
    encoded = torch.tensor([
        [(51.2 - 10) / 102.4, 0.5, 0.5, 0., 0., 0., 0., 1.],
        [(51.2 + 10) / 102.4, 0.5, 0.5, 0., 0., 0., 0., -1.]
    ])
    predictions = {'class_logits': torch.zeros(1, 2, 10), 'box_predictions': encoded[None].clone()}
    predictions['box_predictions'][0, :, 7] *= -1
    targets = [{'labels': torch.zeros(2, dtype=torch.int64), 'encoded_boxes': encoded}]
    config = LossConfig()
    rows, columns = HungarianMatcher(config, center_range=bounds)(predictions, targets)[0]
    assert rows.tolist() == columns.tolist() == [0, 1]
    # Regression weights must not silently change the assignment cost.
    regression_only = replace(config, box_code_weights=(0., 0., 0., 0., 0., 0., 1., 1.))
    _, columns = HungarianMatcher(regression_only, center_range=bounds)(predictions, targets)[0]
    assert columns.tolist() == [0, 1]
    yaw_only = replace(config, matching_box_code_weights=(0., 0., 0., 0., 0., 0., 1., 1.))
    _, columns = HungarianMatcher(yaw_only, center_range=bounds)(predictions, targets)[0]
    assert columns.tolist() == [1, 0]


@pytest.mark.parametrize('bounds', [(-10., -20., -5., 10., 20., 3.), (-51.2, -51.2, -5., 51.2, 51.2, 3.)])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_physical_center_error_has_same_loss_across_ranges_and_auxiliary_layers(bounds: Tuple[float, ...], axis: int) -> None:
    target = torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]])
    boxes = target[None, None].repeat(2, 1, 1, 1)
    boxes[..., axis] += 2 / (bounds[axis + 3] - bounds[axis])
    boxes.requires_grad_()
    logits = torch.zeros(2, 1, 1, 10)
    output = {'class_logits': logits[-1], 'box_predictions': boxes[-1], 'all_class_logits': logits, 'all_box_predictions': boxes}
    criterion = DetectionLoss(LossConfig(classification_weight=0.), center_range=bounds)
    losses = criterion(output, [{'labels': torch.tensor([0]), 'encoded_boxes': target}])
    torch.testing.assert_close(losses['loss_bbox'], torch.tensor(0.5))
    torch.testing.assert_close(losses['loss_bbox_aux_0'], torch.tensor(0.5))
    torch.testing.assert_close(losses['loss'], torch.tensor(1.))
    losses['loss'].backward()
    assert torch.isfinite(boxes.grad).all()
    assert (boxes.grad[..., axis] > 0).all()


@pytest.mark.parametrize('bounds', [None, (0., 1.), (0., 0., 0., 0., 1., 1.), (0., 0., 0., float('inf'), 1., 1.)])
def test_loss_and_matcher_require_valid_normalization_bounds(bounds: Optional[Tuple[float, ...]]) -> None:
    for factory in (DetectionLoss, HungarianMatcher):
        with pytest.raises(ValueError, match='center_range'):
            factory(center_range=bounds)


def test_loss_config_rejects_unversioned_objective(tmp_path: Path) -> None:
    path = tmp_path / 'old_loss.json'
    path.write_text(json.dumps({'box_weight': 0.25}))
    with pytest.raises(ValueError, match='Unversioned'):
        LossConfig.load(path)

    with pytest.raises(ValueError, match='version'):
        LossConfig(objective_version='normalized_centers_v1')

    with pytest.raises(ValueError, match='matching_box_code_weights'):
        LossConfig(matching_box_code_weights=(1., -1., 1., 1., 1., 1., 1., 1.))
