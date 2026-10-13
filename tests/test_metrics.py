import copy
import math
from types import SimpleNamespace
from typing import Dict
from unittest.mock import patch

import pytest

import torch
from torch import nn

from src.configs import ModelConfig
from src.engine.overfit import measure_overfit, overfit_report
from src.loss import DetectionLoss
from src.models import DetectionHead
from src.utils.metrics import NuScenesDetectionMetrics
from src.contracts import DetectionInput


# Metrics

def _all_classes() -> DetectionInput:
    return {
        'boxes': torch.tensor([[0., 0., 0., 2., 4., 2., 0.]]).repeat(10, 1),
        'labels': torch.arange(10),
        'scores': torch.full((10,), 0.9),
        'velocities': torch.zeros(10, 2),
        'attributes': ['vehicle.parked'] * 5 + ['', 'cycle.without_rider', 'cycle.without_rider', 'pedestrian.standing', '']
    }


def test_perfect_all_classes_and_optional_metrics() -> None:
    frame = _all_classes()
    metrics = NuScenesDetectionMetrics(True, True)
    metrics.update(['sample'], [frame], [frame])
    result = metrics.compute()
    assert result['mAP'] == pytest.approx(1.) and result['NDS'] == pytest.approx(1.)
    for key in ('mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE'):
        assert result[key] == pytest.approx(0.)

    assert result['per_class']['traffic_cone']['mAOE'] is None
    assert result['per_class']['barrier']['mAVE'] is None
    partial = NuScenesDetectionMetrics()
    partial.update(['sample'], [frame], [frame])
    values = partial.compute()
    assert values['mAVE'] is None and values['mAAE'] is None and values['NDS'] is None
    metrics.reset()
    with pytest.raises(ValueError, match='at least one'):
        metrics.compute()


def test_distance_thresholds_and_known_error_formulas() -> None:
    target = _all_classes()
    prediction = copy.deepcopy(target)
    prediction['boxes'][:, 0] = 1.
    prediction['boxes'][:, 3:6] *= 2
    prediction['velocities'][:, 0] = 2.
    metrics = NuScenesDetectionMetrics(True, True)
    metrics.update(['sample'], [prediction], [target])
    result = metrics.compute()
    assert result['mAP'] == pytest.approx(0.5)
    assert result['mATE'] == pytest.approx(1.)
    assert result['mASE'] == pytest.approx(1 - 1 / 8)
    assert result['mAVE'] == pytest.approx(2.)
    assert result['NDS'] == pytest.approx((2.5 + 0 + 0.125 + 1 + 0 + 1) / 10)


def test_orientation_periods_and_attribute_errors() -> None:
    target = _all_classes()
    prediction = copy.deepcopy(target)
    prediction['boxes'][:, 6] = math.pi
    prediction['attributes'][0] = 'vehicle.moving'
    metrics = NuScenesDetectionMetrics(True, True)
    metrics.update(['sample'], [prediction], [target])
    result = metrics.compute()
    assert result['per_class']['car']['mAOE'] == pytest.approx(math.pi, abs=1e-6)
    assert result['per_class']['barrier']['mAOE'] == pytest.approx(0., abs=1e-6)
    assert result['mAAE'] == pytest.approx(1 / 8)


def test_empty_predictions_and_class_range() -> None:
    target = _all_classes()
    empty = {'boxes': torch.empty(0, 7), 'labels': torch.empty(0, dtype=torch.int64), 'scores': torch.empty(0)}
    metrics = NuScenesDetectionMetrics(True, True)
    metrics.update(['sample'], [empty], [target])
    result = metrics.compute()
    assert result['mAP'] == 0 and result['NDS'] == 0
    assert result['mATE'] == 1
    target['boxes'][:, 0] = 100
    metrics.reset()
    metrics.update(['sample'], [target], [target])
    assert len(metrics.targets.all) == len(metrics.predictions.all) == 0


def test_batches_accumulate_and_updates_are_atomic() -> None:
    frame = _all_classes()
    together = NuScenesDetectionMetrics()
    separate = NuScenesDetectionMetrics()
    together.update(['a', 'b'], [frame, frame], [frame, frame])
    separate.update(['a'], [frame], [frame])
    separate.update(['b'], [frame], [frame])
    assert together.compute() == separate.compute()
    with pytest.raises(ValueError, match='Duplicate'):
        separate.update(['a'], [frame], [frame])

    invalid = copy.deepcopy(frame)
    invalid['boxes'][0, 3] = -1
    with pytest.raises(ValueError, match='positive'):
        separate.update(['c', 'd'], [frame, invalid], [frame, frame])

    assert separate.compute()['num_samples'] == 2


def test_enabled_fields_are_required() -> None:
    frame = _all_classes()
    del frame['velocities']
    with pytest.raises(ValueError, match='velocities'):
        NuScenesDetectionMetrics(True).update(['sample'], [frame], [frame])

    frame = _all_classes()
    frame['attributes'][0] = 'pedestrian.standing'
    with pytest.raises(ValueError, match='class'):
        NuScenesDetectionMetrics(evaluate_attributes=True).update(['sample'], [frame], [frame])


# Overfit

def _measurements() -> Dict[str, float]:
    return {
        'loss': 10., 'loss_cls': 4., 'loss_bbox': 6.,
        'matched_xy_error_m': 20., 'matched_recall_2m': 0.,
        'matched_class_accuracy': 0.
    }


def test_diagnostics_use_metric_boxes_and_restore_model_mode() -> None:
    model = nn.Linear(1, 1).train()
    model.config = SimpleNamespace(detection_center_range=(-1., -1., -1., 1., 1., 1.))
    model.detection_head = DetectionHead(ModelConfig(bev_range=(-1., -1., 1., 1.), box_z_range=(-1., 1.)))
    encoded = torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]])
    outputs = {
        'class_logits': torch.tensor([[[10.] + [-10.] * 9]]),
        'box_predictions': encoded[None]
    }
    batches = [{'sample_tokens': ['frame-0'], 'targets': [{
        'labels': torch.tensor([0]),
        'encoded_boxes': encoded,
        'boxes': torch.tensor([[0., 0., 0., 1., 1., 1., 0.]])
    }]}]
    frames = []
    with patch('src.engine.overfit.temporal_detection_forward', return_value=outputs):
        measured = measure_overfit(model, DetectionLoss(center_range=(-1., -1., -1., 1., 1., 1.)), batches, frames)

    assert model.training
    assert measured['matched_xy_error_m'] == 0.
    assert measured['matched_recall_2m'] == 1.
    assert measured['matched_class_accuracy'] == 1.
    assert measured['loss_bbox'] == 0.
    assert frames[0]['sample_token'] == 'frame-0'
    assert frames[0]['center_errors_m'] == [0.]
    assert frames[0]['target_labels'] == frames[0]['predicted_labels'] == [0]
    assert frames[0]['matched_count'] == frames[0]['target_count'] == 1
    assert measured['prediction_count'] == measured['target_count'] == 1
    assert measured['present_class_mAP'] == pytest.approx(1.)
    assert measured['detection_metrics']['mAP'] == pytest.approx(0.1)


def test_extra_confident_predictions_reduce_ap_despite_perfect_matched_centers() -> None:
    model = nn.Linear(1, 1)
    model.config = ModelConfig()
    model.detection_head = DetectionHead(model.config)
    encoded = torch.tensor([[0.5, 0.5, 0.625, 0., 0., 0., 0., 1.]])
    boxes = encoded[None].repeat(1, 33, 1)
    boxes[0, 1:, 0] += 40 / 102.4
    logits = torch.full((1, 33, 10), -10.)
    logits[0, :, 0] = 5.
    logits[0, 0, 0] = 3.
    batch = {'sample_tokens': ['frame'], 'targets': [{
        'labels': torch.tensor([0]),
        'encoded_boxes': encoded,
        'boxes': torch.tensor([[0., 0., 0., 1., 1., 1., 0.]])
    }]}
    with patch('src.engine.overfit.temporal_detection_forward', return_value={'class_logits': logits, 'box_predictions': boxes}):
        result = measure_overfit(model, DetectionLoss(center_range=model.config.detection_center_range), [batch])

    assert result['matched_recall_2m'] == 1.
    assert result['matched_xy_error_m'] == 0.
    assert result['prediction_count'] == 33
    assert result['target_count'] == 1
    assert result['present_class_mAP'] == 0.


@pytest.mark.parametrize('field,value,failed', [
    ('loss', 5., 'total_loss_halved'),
    ('loss_cls', 2.8, 'classification_improved'),
    ('loss_bbox', 4.2, 'box_loss_improved'),
    ('matched_xy_error_m', 10., 'center_error_halved'),
    ('matched_recall_2m', 0.49, 'majority_within_2m'),
    ('matched_class_accuracy', 0.89, 'class_accuracy_at_least_90_percent')
])
def test_acceptance_thresholds_are_not_relaxed(field: str, value: float, failed: str) -> None:
    initial = _measurements()
    final = {**initial, 'loss': 1., 'loss_cls': 0.1, 'loss_bbox': 0.9, 'matched_xy_error_m': 1., 'matched_recall_2m': 0.5, 'matched_class_accuracy': 0.9}
    assert overfit_report(initial, final, 400, 400, 'fp16')['passed']
    result = overfit_report(initial, {**final, field: value}, 400, 400, 'fp16')
    assert not result['passed'] and not result['checks'][failed]
    assert not overfit_report(initial, final, 400, 399, 'fp16')['passed']
    assert not overfit_report(initial, final, 400, 400, 'fp16', skipped_updates=1)['passed']
