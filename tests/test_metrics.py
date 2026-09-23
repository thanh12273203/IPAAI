import copy
import math
from typing import Any, Dict

import pytest

import torch

from src.utils.metrics import NuScenesDetectionMetrics


def _all_classes() -> Dict[str, Any]:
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
