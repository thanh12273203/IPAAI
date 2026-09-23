import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import Mock, patch

import pytest

import torch
from torch import nn
from torch.utils.data import Dataset

from src.engine import BEVFormerTrainer
from src.engine.overfit import measure_overfit, overfit_report, run_overfit, select_overfit_samples, select_overfit_scene
from src.loss import DetectionLoss


class Samples(Dataset):
    def __init__(self) -> None:
        self.reads = []

    def __len__(self) -> int:
        return 10

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.reads.append(index)
        return {'sample_token': str(index), 'images': torch.tensor(index)}


def _measurements() -> Dict[str, float]:
    return {
        'loss': 10., 'loss_cls': 4., 'loss_bbox': 6.,
        'matched_xy_error_m': 20., 'matched_recall_2m': 0.,
        'matched_class_accuracy': 0.
    }


def test_sample_selection_caches_raw_inputs_in_requested_order() -> None:
    dataset = Samples()
    fixed = select_overfit_samples(dataset, [3, 1, 8, 0])
    assert fixed.sample_tokens == ['3', '1', '8', '0']
    assert dataset.reads == [3, 1, 8, 0]
    assert [sample['images'].item() for sample in fixed] == [3, 1, 8, 0]
    assert dataset.reads == [3, 1, 8, 0]


@pytest.mark.parametrize('indices', [[], [1, 1], [0, 1, 2, 3, 4], [-1], [10]])
def test_invalid_overfit_selection_is_rejected(indices: Any) -> None:
    with pytest.raises(ValueError):
        select_overfit_samples(Samples(), indices)


class SceneSamples(Samples):
    def __init__(self) -> None:
        super().__init__()
        self.split = 'train'
        self.manifest = SimpleNamespace(train_scenes=[SimpleNamespace(name='scene-a', token='a')])
        self.sample_tokens = [str(index) for index in range(10)]
        self.samples = {
            str(index): {
                'token': str(index),
                'scene_token': 'a' if index < 6 else 'b',
                'timestamp': index,
                'prev': str(index - 1) if index not in (0, 6) else '',
                'next': str(index + 1) if index not in (5, 9) else ''
            }
            for index in range(10)
        }


def test_complete_scene_selection_keeps_order_and_caches_only_its_frames() -> None:
    dataset = SceneSamples()
    selected = select_overfit_scene(dataset)
    assert selected.sample_tokens == [str(index) for index in range(6)]
    assert selected.scene_name == 'scene-a'
    assert dataset.reads == list(range(6))
    assert selected.manifest is dataset.manifest


@pytest.mark.parametrize('fault', ['partition', 'missing_start', 'missing_middle', 'missing_end', 'timestamp'])
def test_scene_selection_rejects_incomplete_or_unordered_chains(fault: str) -> None:
    dataset = SceneSamples()
    if fault == 'partition':
        dataset.split = 'validation'
    elif fault == 'timestamp':
        dataset.samples['2']['timestamp'] = 0
    else:
        index = {'missing_start': 0, 'missing_middle': 2, 'missing_end': 5}[fault]
        dataset.sample_tokens.remove(str(index))

    with pytest.raises(ValueError):
        select_overfit_scene(dataset)

    assert dataset.reads == []


def test_scene_selection_rejects_unknown_scene() -> None:
    with pytest.raises(ValueError):
        select_overfit_scene(SceneSamples(), 'missing')


def test_diagnostics_use_metric_boxes_and_restore_model_mode() -> None:
    model = nn.Linear(1, 1).train()
    model.config = SimpleNamespace(detection_center_range=(-1., -1., -1., 1., 1., 1.))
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
        measured = measure_overfit(model, DetectionLoss(), batches, frames)

    assert model.training
    assert measured['matched_xy_error_m'] == 0.
    assert measured['matched_recall_2m'] == 1.
    assert measured['matched_class_accuracy'] == 1.
    assert measured['loss_bbox'] == 0.
    assert frames[0]['sample_token'] == 'frame-0'
    assert frames[0]['center_errors_m'] == [0.]
    assert frames[0]['target_labels'] == frames[0]['predicted_labels'] == [0]
    assert frames[0]['matched_count'] == frames[0]['target_count'] == 1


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


def test_overfit_delegates_training_and_records_trainer_artifacts(tmp_path: Path) -> None:
    trainer = Mock(spec=BEVFormerTrainer)
    trainer.train_config = SimpleNamespace(max_optimizer_steps=2, precision='fp32')
    trainer.model_module = SimpleNamespace(config=SimpleNamespace(num_object_queries=4))
    trainer.criterion = DetectionLoss()
    trainer.optimizer_step = 0
    trainer.train.side_effect = lambda: setattr(trainer, 'optimizer_step', 2)
    trainer.micro_step = 2
    trainer.skipped_updates = 0
    trainer.device = torch.device('cpu')
    trainer.run_dir = tmp_path / 'trainer'
    trainer.checkpoint_path = str(tmp_path / 'latest.pt')
    batch = {'targets': [{'labels': torch.tensor([0])}]}
    with patch('src.engine.overfit.measure_overfit', return_value=_measurements()):
        report = run_overfit(trainer, [batch], tmp_path)

    trainer.train.assert_called_once_with()
    assert not report['passed']
    assert json.loads((tmp_path / 'report.json').read_text())['checkpoint_path'] == trainer.checkpoint_path
    assert not (tmp_path / 'final.pt').exists()
