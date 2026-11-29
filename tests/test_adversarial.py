import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import pytest
from nuscenes.utils.splits import create_splits_scenes

import torch
import torch.nn.functional as F
from torch import Tensor

from src.configs import DataConfig, ModelConfig
from src.engine import TemporalBEVState, freeze_adversarial_experiment, load_adversarial_experiment
from src.utils.data import ImagePreprocessor


@pytest.mark.parametrize('leading_shape,output_size', [((6,), (3, 5)), ((2, 4, 6), (12, 18))])
def test_attack_preprocessing_matches_original_clean_path(
    leading_shape: Tuple[int, ...],
    output_size: Tuple[int, int]
) -> None:
    generator = torch.Generator().manual_seed(42)
    images = torch.randint(256, (*leading_shape, 3, 8, 12), dtype=torch.uint8, generator=generator)
    intrinsics = torch.tensor([[10., 1., 6.], [0., 9., 4.], [0., 0., 1.]]).expand(*leading_shape, 3, 3).clone()
    original_images, original_intrinsics = images.clone(), intrinsics.clone()
    transform = ImagePreprocessor(output_size)

    # Preserve the pre-refactor calculation as the numerical regression oracle.
    expected_rgb = F.interpolate(
        input=images.reshape(-1, 3, 8, 12).float() / 255.0,
        size=output_size,
        mode='bilinear',
        align_corners=False,
        antialias=True
    )
    mean = expected_rgb.new_tensor(transform.mean).view(1, 3, 1, 1)
    std = expected_rgb.new_tensor(transform.std).view(1, 3, 1, 1)
    expected = ((expected_rgb - mean) / std).reshape(*leading_shape, 3, *output_size)
    expected_intrinsics = intrinsics.clone()
    expected_intrinsics[..., 0, :] *= output_size[1] / 12
    expected_intrinsics[..., 1, :] *= output_size[0] / 8

    with torch.autocast('cpu', dtype=torch.bfloat16):
        rgb, scaled = transform.resize_rgb(images, intrinsics)
        normalized = transform.normalize(rgb)
        clean, clean_scaled = transform(images, intrinsics)

    assert torch.equal(normalized, expected)
    assert torch.equal(clean, expected)
    assert torch.equal(scaled, expected_intrinsics)
    assert torch.equal(clean_scaled, expected_intrinsics)
    assert rgb.dtype == normalized.dtype == scaled.dtype == torch.float32
    assert 0 <= rgb.min() <= rgb.max() <= 1
    assert torch.equal(images, original_images)
    assert torch.equal(intrinsics, original_intrinsics)


def test_normalization_preserves_six_camera_input_gradients() -> None:
    transform = ImagePreprocessor((4, 8))
    rgb = torch.full((1, 6, 3, 8, 4), 0.5).transpose(-1, -2).detach().requires_grad_()
    original = rgb.detach().clone()
    assert not rgb.is_contiguous()

    with torch.autocast('cpu', dtype=torch.bfloat16):
        normalized = transform.normalize(rgb)
        gradient, = torch.autograd.grad(normalized.sum(), rgb)

    expected = torch.tensor(transform.std).reciprocal().view(1, 1, 3, 1, 1).expand_as(rgb)
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert torch.equal(rgb, original)
    assert rgb.grad is None


@pytest.mark.parametrize('value', [float('nan'), 1.01, 1 + torch.finfo(torch.float32).eps, -1e-8])
def test_normalization_rejects_invalid_attack_pixels(value: float) -> None:
    rgb = torch.full((6, 3, 4, 8), 0.5)
    rgb[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match='finite and within'):
        ImagePreprocessor((4, 8)).normalize(rgb)


def test_normalization_requires_rgb_units_and_accepts_endpoints() -> None:
    transform = ImagePreprocessor((4, 8))
    with pytest.raises(ValueError, match='floating-point'):
        transform.normalize(torch.zeros(6, 3, 4, 8, dtype=torch.uint8))

    for value in (0, 255):
        images = torch.full((6, 3, 8, 16), value, dtype=torch.uint8)
        rgb, _ = transform.resize_rgb(images, torch.eye(3).expand(6, 3, 3))
        assert torch.isfinite(transform.normalize(rgb)).all()


@pytest.fixture
def baseline_checkpoint(tmp_path: Path) -> Path:
    official = create_splits_scenes()
    train = [{'name': name, 'token': f'token-{name}'} for name in official['train']]
    validation = [{'name': name, 'token': f'token-{name}'} for name in official['val']]
    manifest = {
        'schema_version': 1,
        'dataset_version': 'v1.0-trainval',
        'seed': 42,
        'subset_size': 850,
        'validation_fraction': 150 / 850,
        'selected_scenes': train + validation,
        'train_scenes': train,
        'validation_scenes': validation
    }
    checkpoint = {
        'format': 'bevformer_trainer_v1',
        'epoch': 16,
        'batch_offset': 0,
        'optimizer_step': 123,
        'run_name': 'test-baseline',
        'model_state_dict': {'weight': torch.tensor([1.0])},
        'contract': {
            'model': asdict(ModelConfig()),
            'data': asdict(DataConfig()),
            'train_dataset': {'manifest': manifest},
            'val_dataset': {'manifest': manifest}
        }
    }
    path = tmp_path / 'baseline.pt'
    torch.save(checkpoint, path)
    return path


def test_frozen_experiment_partition_and_roundtrip(baseline_checkpoint: Path, tmp_path: Path) -> None:
    scenes_path, source_path = tmp_path / 'scenes.json', tmp_path / 'source.json'
    rng_state = random.getstate()
    checkpoint_bytes = baseline_checkpoint.read_bytes()
    source, scenes = freeze_adversarial_experiment(baseline_checkpoint, scenes_path, source_path)
    assert random.getstate() == rng_state
    assert source['checkpoint_sha256'] == hashlib.sha256(checkpoint_bytes).hexdigest()
    assert baseline_checkpoint.read_bytes() == checkpoint_bytes
    assert source['contract']['model']['detection_score_threshold'] == 0.1
    development = {scene['token'] for scene in scenes['development_scenes']}
    evaluation = {scene['token'] for scene in scenes['evaluation_scenes']}
    smoke = {scene['token'] for scene in scenes['smoke_scenes']}
    assert len(development) == 30 and len(evaluation) == 120 and len(smoke) == 2
    assert not development & evaluation
    assert smoke <= development
    expected = {scene['token'] for scene in source['contract']['val_dataset']['manifest']['validation_scenes']}
    assert development | evaluation == expected
    assert load_adversarial_experiment(scenes_path, source_path) == (source, scenes)

    # Identical reruns reuse artifacts; interrupted publication can complete its pair.
    original_stat = source_path.stat().st_mtime_ns
    assert freeze_adversarial_experiment(baseline_checkpoint, scenes_path, source_path) == (source, scenes)
    scenes_path.unlink()
    assert freeze_adversarial_experiment(baseline_checkpoint, scenes_path, source_path) == (source, scenes)
    assert source_path.stat().st_mtime_ns == original_stat
    original_scenes = scenes_path.read_bytes()
    with pytest.raises(FileExistsError, match='differs'):
        freeze_adversarial_experiment(baseline_checkpoint, scenes_path, source_path, seed=43)

    assert scenes_path.read_bytes() == original_scenes


@pytest.mark.parametrize('mutation', ['weights', 'contract', 'overlap', 'missing_scene', 'smoke', 'seed'])
def test_frozen_experiment_rejects_changed_provenance(
    baseline_checkpoint: Path,
    tmp_path: Path,
    mutation: str
) -> None:
    scenes_path, source_path = tmp_path / 'scenes.json', tmp_path / 'source.json'
    source, scenes = freeze_adversarial_experiment(baseline_checkpoint, scenes_path, source_path)
    if mutation == 'weights':
        checkpoint = torch.load(baseline_checkpoint, weights_only=True)
        checkpoint['model_state_dict']['weight'].add_(1)
        torch.save(checkpoint, baseline_checkpoint)
    elif mutation == 'contract':
        source['contract']['model']['detection_score_threshold'] = 0.3
        source_path.write_text(json.dumps(source), encoding='utf-8')
    else:
        if mutation == 'overlap':
            scenes['evaluation_scenes'][0] = scenes['development_scenes'][0]
        elif mutation == 'missing_scene':
            scenes['evaluation_scenes'].pop()
        elif mutation == 'smoke':
            scenes['smoke_scenes'][0] = scenes['evaluation_scenes'][0]
        else:
            scenes['seed'] += 1

        scenes_path.write_text(json.dumps(scenes), encoding='utf-8')

    with pytest.raises(ValueError, match='does not match'):
        load_adversarial_experiment(scenes_path, source_path)


@pytest.mark.parametrize(
    'mutation',
    ['epoch', 'partial_epoch', 'bare_weights', 'wrong_split', 'train_subset', 'validation_subset']
)
def test_freezing_rejects_wrong_baseline_without_writing(
    baseline_checkpoint: Path,
    tmp_path: Path,
    mutation: str
) -> None:
    checkpoint = torch.load(baseline_checkpoint, weights_only=True)
    if mutation == 'epoch':
        checkpoint['epoch'] = 7
    elif mutation == 'partial_epoch':
        checkpoint['batch_offset'] = 1
    elif mutation == 'bare_weights':
        checkpoint = checkpoint['model_state_dict']
    elif mutation in ('train_subset', 'validation_subset'):
        name = 'train_dataset' if mutation == 'train_subset' else 'val_dataset'
        checkpoint['contract'][name] = {'dataset': checkpoint['contract'][name], 'indices': [0]}
    else:
        checkpoint['contract']['val_dataset']['manifest']['dataset_version'] = 'v1.0-mini'

    torch.save(checkpoint, baseline_checkpoint)
    message = 'complete datasets' if mutation in ('train_subset', 'validation_subset') else None
    with pytest.raises(ValueError, match=message):
        freeze_adversarial_experiment(baseline_checkpoint, tmp_path / 'scenes.json', tmp_path / 'source.json')

    assert not (tmp_path / 'scenes.json').exists()
    assert not (tmp_path / 'source.json').exists()


def test_freezing_preflights_conflicts_before_writing_source(baseline_checkpoint: Path, tmp_path: Path) -> None:
    scenes_path = tmp_path / 'scenes.json'
    scenes_path.write_text('{}', encoding='utf-8')
    with pytest.raises(FileExistsError):
        freeze_adversarial_experiment(baseline_checkpoint, scenes_path, tmp_path / 'source.json')

    assert not (tmp_path / 'source.json').exists()
    assert scenes_path.read_text(encoding='utf-8') == '{}'
    with pytest.raises(ValueError, match='distinct'):
        freeze_adversarial_experiment(baseline_checkpoint, baseline_checkpoint, tmp_path / 'source.json')


class _TemporalProbe(torch.nn.Module):
    def forward(self, **kwargs: Any) -> Tuple[Dict[str, Tensor], Tensor]:
        current = kwargs['images'].sum()
        previous = kwargs['previous_bev']
        bev = current if previous is None else current * previous
        return {'loss': bev, 'class_logits': bev, 'box_predictions': bev}, bev


def _temporal_batch(token: str, timestamp: int, scene: str = 'scene-a') -> Dict[str, Any]:
    return {
        'images': torch.ones(1, 1, 6, 3, 2, 2, requires_grad=True),
        'camera_from_ego': torch.eye(4).expand(1, 1, 6, 4, 4),
        'camera_intrinsics': torch.eye(3).expand(1, 1, 6, 3, 3),
        'ego_to_global': torch.eye(4).expand(1, 1, 4, 4).clone(),
        'sample_tokens': [token],
        'scene_tokens': [scene],
        'timestamps': torch.tensor([[timestamp]])
    }


def test_temporal_trials_are_differentiable_and_commit_only_selected_state() -> None:
    model = _TemporalProbe().eval()
    state = TemporalBEVState()
    history = _temporal_batch('first', 1)
    with torch.inference_mode():
        state.forward(model, history)

    original = state.bev.clone()
    current = _temporal_batch('second', 2)
    first = state.candidate(model, current)
    second = state.candidate(model, current)
    assert torch.equal(first.bev, second.bev)
    assert torch.equal(state.bev, original)
    assert state.token == 'first'
    gradient, = torch.autograd.grad(first.output['loss'], current['images'])
    assert torch.equal(gradient, torch.full_like(gradient, original.item()))
    assert history['images'].grad is None
    state.commit(second)
    assert state.token == 'second' and state.bev.grad_fn is None
    assert not state.bev.requires_grad
    with torch.no_grad():
        second.bev.add_(1)

    assert not torch.equal(state.bev, second.bev)
    with pytest.raises(ValueError, match='stale'):
        state.commit(first)

    with pytest.raises(ValueError, match='another temporal state'):
        TemporalBEVState().commit(second)


def test_temporal_candidate_resets_do_not_change_committed_history() -> None:
    model = _TemporalProbe().eval()
    state = TemporalBEVState()
    first = _temporal_batch('first', 1)
    state.forward(model, first)
    gap = _temporal_batch('gap', 2)
    gap['previous_sample_token'] = ['missing']
    trial = state.candidate(model, gap)
    assert trial.bev.item() == 72
    assert state.token == 'first'
    other = state.candidate(model, _temporal_batch('other', 1, 'scene-b'))
    assert state.finished_scenes == set()
    assert state.scene == 'scene-a'
    state.commit(other)
    assert state.finished_scenes == {'scene-a'}
    with pytest.raises(ValueError, match='revisit'):
        state.candidate(model, _temporal_batch('return', 3))

    with pytest.raises(ValueError, match='increase strictly'):
        state.candidate(model, _temporal_batch('repeat', 1, 'scene-b'))


def test_temporal_clean_forward_matches_explicit_recurrence() -> None:
    model = _TemporalProbe().eval()
    state = TemporalBEVState()
    previous = None
    for index in range(3):
        batch = _temporal_batch(str(index), index)
        expected, previous = model(images=batch['images'][:, -1], previous_bev=previous)
        actual = state.forward(model, batch)
        assert torch.equal(expected['loss'], actual['loss'])
        assert not actual['loss'].requires_grad


def test_failed_temporal_trial_leaves_scene_and_memory_unchanged() -> None:
    state = TemporalBEVState()
    model = _TemporalProbe().eval()
    state.forward(model, _temporal_batch('first', 1))
    previous = state.bev.clone()
    with patch.object(model, 'forward', side_effect=RuntimeError("Trial failed")):
        with pytest.raises(RuntimeError, match='Trial failed'):
            state.candidate(model, _temporal_batch('other', 1, 'scene-b'))

    assert state.scene == 'scene-a' and state.token == 'first'
    assert state.finished_scenes == set()
    assert torch.equal(state.bev, previous)
    state.forward(model, _temporal_batch('second', 2))
    assert state.token == 'second'


class _ReferenceDataset:
    def __init__(self, factory: Callable) -> None:
        self.sample_tokens = ['first', 'second', 'unselected']
        self.samples = {
            token: {'scene_token': 'scene' if index < 2 else 'other'}
            for index, token in enumerate(self.sample_tokens)
        }
        self.factory = factory

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.factory(0, 1)
        sample['sample_token'] = self.sample_tokens[index]
        sample['scene_token'] = self.samples[sample['sample_token']]['scene_token']
        sample['timestamps'] = torch.tensor([index + 1])
        sample['previous_sample_token'] = self.sample_tokens[index - 1] if index else ''
        return sample


def test_clean_reference_records_exact_subset_and_replayable_metrics(tmp_path: Path, sample_factory: Callable) -> None:
    from types import SimpleNamespace

    from src.configs import RobustnessEvaluationConfig
    from src.engine import evaluate_clean_reference
    from src.utils import NuScenesDetectionMetrics

    dataset = _ReferenceDataset(sample_factory)
    source = {
        'checkpoint_path': 'test.pt',
        'checkpoint_sha256': 'a' * 64,
        'contract_sha256': 'b' * 64,
        'contract': {'val_dataset': {'sample_tokens': dataset.sample_tokens}}
    }
    partition = {'smoke_scenes': [{'name': 'scene', 'token': 'scene'}]}
    prediction = {
        'boxes': torch.tensor([[10., 2., 0., 2., 4., 1.5, 0.]]),
        'labels': torch.tensor([0]),
        'scores': torch.tensor([0.9])
    }
    model = _TemporalProbe().eval()
    model.detection_head = SimpleNamespace(decode=lambda output: [prediction])
    inference = SimpleNamespace(
        model=model,
        dataset=dataset,
        data_config=DataConfig(history_frames=0, image_size=(2, 3)),
        metadata={'model': {'detection_score_threshold': 0.1}}
    )
    config = RobustnessEvaluationConfig(output_dir=str(tmp_path / 'outputs'), logging_dir=str(tmp_path / 'logs'))
    with (
        patch('src.engine.adversarial.load_adversarial_experiment', return_value=(source, partition)),
        patch('src.engine.adversarial.load_bevformer_inference', return_value=inference)
    ):
        result = evaluate_clean_reference(config, 'test')
        with pytest.raises(FileExistsError):
            evaluate_clean_reference(config, 'test')

        model.detection_head.decode = lambda output: (_ for _ in ()).throw(RuntimeError("Decode failed"))
        with pytest.raises(RuntimeError, match='Decode failed'):
            evaluate_clean_reference(config, 'failed')

    report = json.loads(result.read_text())
    assert report['sample_tokens'] == ['first', 'second']
    assert report['metrics']['num_samples'] == 2
    assert report['metrics']['mAP'] == pytest.approx(0.1)
    assert report['metrics']['NDS'] is None
    assert report['metrics']['mAVE'] is None and report['metrics']['mAAE'] is None
    records = [json.loads(line) for line in (result.parent / 'predictions/clean.jsonl').read_text().splitlines()]
    replay = NuScenesDetectionMetrics()
    for record in records:
        prediction = {key: torch.tensor(value) for key, value in record['prediction'].items()}
        target = {key: torch.tensor(value) for key, value in record['target'].items()}
        replay.update([record['sample_token']], [prediction], [target])

    assert json.loads(json.dumps(replay.compute())) == report['metrics']
    assert (result.parent / 'per_class.csv').is_file()
    assert json.loads((tmp_path / 'logs/failed/status.json').read_text())['status'] == 'failed'
    assert not (tmp_path / 'outputs/failed/metrics.json').exists()


def test_clean_evaluation_yaml_is_strict(tmp_path: Path) -> None:
    from src.configs import RobustnessEvaluationConfig

    path = tmp_path / 'clean.yaml'
    path.write_text('evaluation:\n  subset: smoke\n  device: cpu\n', encoding='utf-8')
    assert RobustnessEvaluationConfig.load(path).subset == 'smoke'
    path.write_text('evaluation:\n  score_threshold: 0.3\n', encoding='utf-8')
    with pytest.raises(TypeError):
        RobustnessEvaluationConfig.load(path)

    with pytest.raises(ValueError, match='subset'):
        RobustnessEvaluationConfig(subset='mini')


@pytest.mark.parametrize('random_start', [False, True])
def test_pgd_bounds_support_restarts_and_rng(random_start: bool) -> None:
    from src.attacks import bounded_random_noise, projected_gradient_ascent
    from src.configs import PGDConfig

    rgb = torch.full((1, 6, 3, 2, 3), 0.5)
    config = PGDConfig(epsilon=0.1, step_size=0.04, iterations=6, restarts=2, random_start=random_start)
    original = rgb.clone()
    rng = torch.get_rng_state().clone()
    result = projected_gradient_ascent(rgb, lambda value: value[:, 0].sum(), config)
    assert result.status == 'improved'
    assert result.best_objective >= max(row['objective'] for row in result.trace)
    assert result.rgb[:, 0].min() == pytest.approx(0.6)
    assert result.linf <= config.epsilon + 1e-7
    assert torch.equal(result.rgb[:, 1:], rgb[:, 1:])
    assert torch.equal(rgb, original) and torch.equal(torch.get_rng_state(), rng)
    assert not result.rgb.requires_grad
    assert torch.equal(result.rgb, projected_gradient_ascent(rgb, lambda value: value[:, 0].sum(), config).rgb)
    noise = bounded_random_noise(rgb, config)
    assert (noise - rgb).abs().max() <= config.epsilon + 1e-7
    assert torch.equal(noise[:, 1:], rgb[:, 1:])


def test_pgd_preserves_clean_best_and_evaluates_last_update() -> None:
    from src.attacks import projected_gradient_ascent
    from src.configs import PGDConfig

    rgb = torch.full((1, 6, 3, 2, 3), 0.5)
    result = projected_gradient_ascent(rgb, lambda value: -(value - rgb).square().sum(), PGDConfig(iterations=2))
    assert torch.equal(result.rgb, rgb) and result.restart == -1
    assert result.status == 'ineffective'
    result = projected_gradient_ascent(rgb, lambda value: value.sum(), PGDConfig(iterations=2, random_start=False))
    assert result.iteration == 2
    assert len(result.trace) == 4
    zero = projected_gradient_ascent(rgb, lambda value: value.sum(), PGDConfig(epsilon=0), empty_targets=True)
    assert torch.equal(zero.rgb, rgb) and zero.empty_targets
    assert len(zero.trace) == 1
    disconnected = projected_gradient_ascent(rgb, lambda value: torch.tensor(1.), PGDConfig())
    assert disconnected.status == 'no_input_gradient'


def test_pgd_rejects_nonfinite_objectives_and_gradients() -> None:
    from src.attacks import projected_gradient_ascent
    from src.configs import PGDConfig

    rgb = torch.full((1, 6, 3, 2, 3), 0.5)
    with pytest.raises(ValueError, match='finite scalar'):
        projected_gradient_ascent(rgb, lambda value: value.sum() * float('nan'), PGDConfig())

    # Finite sqrt(0) objective with an infinite derivative.
    with pytest.raises(ValueError, match='gradients must be finite'):
        projected_gradient_ascent(rgb, lambda value: (value - 0.5).abs().sqrt().sum(), PGDConfig(random_start=False))

    with torch.inference_mode():
        with pytest.raises(ValueError, match='inference mode'):
            projected_gradient_ascent(rgb, lambda value: value.sum(), PGDConfig())


def test_final_classification_objective_matches_loss_without_auxiliary() -> None:
    from src.attacks import FinalClassificationObjective
    from src.configs import LossConfig
    from src.loss import DetectionLoss

    config = LossConfig()
    bounds = DataConfig().center_range
    logits = torch.randn(1, 3, 10, requires_grad=True)
    boxes = torch.zeros(1, 3, 8, requires_grad=True)
    encoded = torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]])
    targets = [{'labels': torch.tensor([0]), 'encoded_boxes': encoded}]
    final = {'class_logits': logits, 'box_predictions': boxes}
    objective = FinalClassificationObjective(config, bounds)
    # Malformed auxiliary tensors are deliberately ignored by the attack objective.
    predictions = {**final, 'all_class_logits': torch.tensor(float('nan'))}
    with patch.object(objective.criterion.matcher, 'forward', wraps=objective.criterion.matcher.forward) as matcher:
        actual = objective(predictions, targets)
        objective(predictions, targets)
        assert matcher.call_count == 2

    expected = DetectionLoss(config, center_range=bounds).eval()(final, targets)['loss_cls']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient, box_gradient = torch.autograd.grad(actual, (logits, boxes), allow_unused=True)
    assert torch.isfinite(gradient).all()
    assert box_gradient is None
    empty = [{'labels': torch.empty(0, dtype=torch.long), 'encoded_boxes': torch.empty(0, 8)}]
    assert torch.isfinite(objective(final, empty))


def test_pgd_temporal_callback_preserves_weights_buffers_and_history() -> None:
    from src.attacks import projected_gradient_ascent
    from src.configs import PGDConfig

    model = _TemporalProbe().eval()
    model.register_parameter('weight', torch.nn.Parameter(torch.tensor(1.), requires_grad=False))
    model.register_buffer('buffer', torch.tensor(2.))
    state = TemporalBEVState()
    state.forward(model, _temporal_batch('previous', 1))
    batch = _temporal_batch('current', 2)
    history = state.bev.clone()
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    rgb = torch.full((1, 6, 3, 2, 2), 0.5)

    def objective(value: Tensor) -> Tensor:
        return state.candidate(model, {**batch, 'images': value.unsqueeze(1)}).output['loss']

    projected_gradient_ascent(rgb, objective, PGDConfig(iterations=2))
    assert state.token == 'previous' and torch.equal(state.bev, history)
    assert all(torch.equal(saved[key], value) for key, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_pgd_all_camera_budget_and_rgb_endpoints() -> None:
    from src.attacks import projected_gradient_ascent
    from src.configs import PGDConfig
    from src.utils.data import CAMERA_CHANNELS

    rgb = torch.zeros(1, 6, 3, 2, 3)
    rgb[..., 0, :] = 1
    result = projected_gradient_ascent(
        rgb,
        lambda value: value.sum(),
        PGDConfig(cameras=CAMERA_CHANNELS, iterations=2, random_start=False)
    )
    assert result.rgb.min() >= 0 and result.rgb.max() <= 1
    assert (result.rgb - rgb).abs().max() <= 5 / 255 + 1e-7
    assert (result.rgb[..., 1, :] > 0).all()


class _CorpusDataset:
    def __init__(self, factory: Callable, root: Path) -> None:
        self.factory = factory
        self.sample_tokens = [f'{scene}{frame}' for scene in ('a', 'b') for frame in range(3)]
        self.samples = {token: {'scene_token': token[0]} for token in self.sample_tokens}
        self.paths = []
        for index in range(6):
            path = root / f'camera-{index}.bin'
            path.write_bytes(bytes([index]))
            self.paths.append(str(path))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.factory(0, 1)
        token = self.sample_tokens[index]
        sample.update(
            sample_token=token,
            scene_token=token[0],
            timestamps=torch.tensor([index % 3 + 1]),
            previous_sample_token=self.sample_tokens[index - 1] if index % 3 else '',
            camera_paths=[self.paths],
            camera_sample_data_tokens=[[f'{token}-{camera}' for camera in range(6)]]
        )
        sample['images'].fill_(0.5)
        return sample


class _CorpusObjective(torch.nn.Module):
    def forward(self, output: Dict[str, Tensor], targets: object) -> Tensor:
        return output['loss']


@pytest.fixture
def corpus_setup(tmp_path: Path, sample_factory: Callable, monkeypatch: pytest.MonkeyPatch) -> Tuple:
    from types import SimpleNamespace

    from src.configs import LossConfig, PGDConfig, PGDCorpusConfig, RobustnessEvaluationConfig

    dataset = _CorpusDataset(sample_factory, tmp_path)
    model = _TemporalProbe().eval()
    prediction = {
        'boxes': torch.tensor([[10., 2., 0., 2., 4., 1.5, 0.]]),
        'labels': torch.tensor([0]),
        'scores': torch.tensor([0.9]),
        'query_indices': torch.tensor([0])
    }
    def decode(output: Dict[str, Tensor]) -> List[Dict[str, Tensor]]:
        from src.utils.data import decode_boxes

        if output['box_predictions'].ndim == 0:
            return [prediction]

        return [{**prediction, 'boxes': decode_boxes(output['box_predictions'][0], data.center_range)}]

    model.detection_head = SimpleNamespace(decode=decode)
    data = DataConfig(history_frames=0, image_size=(2, 3), mean=(0, 0, 0), std=(1, 1, 1))
    inference = SimpleNamespace(model=model, dataset=dataset, data_config=data)
    source = {'checkpoint_sha256': 'a' * 64, 'contract_sha256': 'b' * 64, 'contract': {'loss': asdict(LossConfig())}}
    partition = {'smoke_scenes': [{'name': scene, 'token': scene} for scene in ('a', 'b')]}
    partition['development_scenes'] = partition['smoke_scenes']
    partition['evaluation_scenes'] = partition['smoke_scenes']
    setup = (source, partition, inference, ImagePreprocessor((2, 3), mean=(0, 0, 0), std=(1, 1, 1)))
    monkeypatch.setattr('src.engine.adversarial_corpus._setup', lambda config: setup)
    monkeypatch.setattr('src.engine.adversarial_workflow._setup', lambda config: setup)
    monkeypatch.setattr('src.engine.observation_processing._setup', lambda config: setup)
    monkeypatch.setattr('src.engine.flowpure_evaluation._setup', lambda config: setup)
    monkeypatch.setattr('src.engine.adversarial_corpus.FinalClassificationObjective', lambda *args: _CorpusObjective())
    monkeypatch.setattr('src.engine.adversarial_workflow.FinalClassificationObjective', lambda *args: _CorpusObjective())
    config = PGDCorpusConfig(
        RobustnessEvaluationConfig(output_dir=str(tmp_path / 'outputs'), logging_dir=str(tmp_path / 'logs')),
        PGDConfig(epsilon=0.1, step_size=0.1, iterations=2, random_start=False),
        artifact_dir=str(tmp_path / 'artifacts')
    )
    return config, dataset, source


def test_classification_config_preserves_legacy_schema_and_rejects_retired_objectives() -> None:
    from src.configs import PGDConfig

    config = PGDConfig(localization_match_distance=3.0, decoder_gradient_policy='full')
    payload = asdict(config)
    assert asdict(PGDConfig(**payload)) == payload
    assert payload['localization_match_distance'] == 3.0
    for objective in ('planar_center', 'orientation'):
        with pytest.raises(ValueError, match="Only classification PGD"):
            PGDConfig(objective=objective)


@pytest.mark.parametrize('protocol', ['isolated', 'continuous', 'burst'])
def test_corpus_temporal_protocols_and_independent_replay(corpus_setup: Tuple, protocol: str) -> None:
    from dataclasses import replace

    from src.engine import generate_adversarial_corpus, report_adversarial_phases, verify_adversarial_corpus
    from src.utils.data import AdversarialReplayDataset

    config, dataset, source = corpus_setup
    config = replace(config, protocol=protocol, burst_start=1, burst_length=1)
    report = generate_adversarial_corpus(config, protocol)
    root = Path(config.artifact_dir) / protocol
    replay = AdversarialReplayDataset(dataset, root, source['checkpoint_sha256'])
    assert len(replay) == 6
    assert replay[0]['images'].shape == (1, 6, 3, 2, 3)
    assert json.loads(report.read_text())['scheduled_samples'] == (2 if protocol == 'burst' else 6)
    if protocol == 'isolated':
        manifest_path = root / 'manifest.json'
        legacy = json.loads(manifest_path.read_text())
        legacy['provenance']['config']['attack'].pop('objective')
        legacy['provenance']['config']['attack'].pop('localization_match_distance')
        legacy['provenance']['config']['attack'].pop('decoder_gradient_policy')
        manifest_path.write_text(json.dumps(legacy))

    verified = verify_adversarial_corpus(config, protocol)
    assert json.loads(verified.read_text())['metrics_match_exactly']
    phases_path = report_adversarial_phases(root, report.parent / 'phase_metrics.json')
    phases = json.loads(phases_path.read_text())['phases']
    assert phases['all']['arms'] == json.loads(report.read_text())['arms']
    if protocol == 'burst':
        assert {name: phase['num_samples'] for name, phase in phases.items()} == {'all': 6, 'warmup': 2, 'attack': 2, 'recovery_1': 2}
        assert phases['recovery_1']['sample_tokens'] == ['a2', 'b2']
    else:
        assert phases['attack']['num_samples'] == 6

    records = replay.records
    if protocol == 'isolated':
        assert records[1]['unperturbed_current_objective'] == pytest.approx(54**2)
    elif protocol == 'continuous':
        assert records[1]['unperturbed_current_objective'] > 54**2
    else:
        assert [row['scheduled'] for row in records[:3]] == [False, True, False]

    assert records[0]['seed'] != records[1]['seed']
    assert records[0]['previous_sample_token'] == records[3]['previous_sample_token'] == ''
    with pytest.raises(ValueError, match='checkpoint'):
        AdversarialReplayDataset(dataset, root, 'wrong')

    # Source bytes and compressed deltas are both independently verified.
    source_path = Path(dataset.paths[0])
    previous = source_path.read_bytes()
    source_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='source image'):
        replay[0]

    source_path.write_bytes(previous)
    delta = root / records[0]['delta_path']
    delta.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='artifact hash'):
        replay[0]


def test_pgd_gradient_policy_is_applied_recorded_and_resume_checked(
    corpus_setup: Tuple,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from src.configs import PGDSweepConfig
    from src.engine import generate_adversarial_corpus, run_pgd_sweep, verify_adversarial_corpus

    config, _, _ = corpus_setup
    full = replace(config, attack=replace(config.attack, decoder_gradient_policy='full'))
    observed = []
    original = _TemporalProbe.forward

    def forward(self: _TemporalProbe, **kwargs: Any) -> Tuple[Dict[str, Tensor], Tensor]:
        if kwargs['images'].requires_grad:
            observed.append(kwargs['detach_decoder_references'])

        return original(self, **kwargs)

    monkeypatch.setattr(_TemporalProbe, 'forward', forward)
    report = generate_adversarial_corpus(full, 'full-gradient')
    assert observed and not any(observed)
    assert json.loads(report.read_text())['provenance']['config']['attack']['decoder_gradient_policy'] == 'full'
    assert json.loads(verify_adversarial_corpus(full, 'full-gradient').read_text())['metrics_match_exactly']
    with pytest.raises(ValueError, match='changed'):
        generate_adversarial_corpus(config, 'full-gradient', resume=True)

    with pytest.raises(ValueError, match='configuration differs'):
        verify_adversarial_corpus(config, 'full-gradient')

    observed.clear()
    sweep = PGDSweepConfig(
        evaluation=config.evaluation,
        variants={'full': full.attack},
        scenes=('a',),
        frame_indices=(1,),
        artifact_dir=config.artifact_dir
    )
    path = run_pgd_sweep(sweep, 'full-sweep')
    assert observed and not any(observed)
    assert json.loads(path.read_text())['provenance']['config']['variants']['full']['decoder_gradient_policy'] == 'full'


def test_corpus_resume_regenerates_only_interrupted_scene(corpus_setup: Tuple) -> None:
    from dataclasses import replace

    from src.attacks import projected_gradient_ascent
    from src.engine import generate_adversarial_corpus

    config, _, _ = corpus_setup
    calls = 0

    def interrupt(*args: object, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("Simulated interruption")

        return projected_gradient_ascent(*args, **kwargs)

    with patch('src.engine.adversarial_corpus.projected_gradient_ascent', side_effect=interrupt):
        with pytest.raises(RuntimeError, match='interruption'):
            generate_adversarial_corpus(config, 'resume')

    root = Path(config.artifact_dir) / 'resume'
    assert json.loads((root / 'manifest.json').read_text())['status'] == 'running'
    complete = (root / 'scenes/a.json').read_bytes()
    with patch('src.engine.adversarial_corpus.projected_gradient_ascent', wraps=projected_gradient_ascent) as attack:
        generate_adversarial_corpus(config, 'resume', resume=True)
        assert attack.call_count == 3

    assert (root / 'scenes/a.json').read_bytes() == complete
    rows = [json.loads(line) for line in (root / 'records.jsonl').read_text().splitlines()]
    assert len(rows) == len({row['sample_token'] for row in rows}) == 6
    generate_adversarial_corpus(config, 'fresh')
    fresh = [json.loads(line) for line in (Path(config.artifact_dir) / 'fresh/records.jsonl').read_text().splitlines()]
    for resumed, original in zip(rows, fresh):
        assert resumed['predictions'] == original['predictions']
        assert resumed['trace'] == original['trace']
        assert resumed['seed'] == original['seed']

    with pytest.raises(ValueError, match='changed'):
        generate_adversarial_corpus(replace(config, warmup_frames=1), 'resume', resume=True)


def test_replay_rejects_changed_geometry_and_budget_even_with_valid_file_hash(corpus_setup: Tuple) -> None:
    import numpy as np

    from src.engine import generate_adversarial_corpus
    from src.utils.data import artifact_sha256, replay_adversarial_observation

    config, dataset, _ = corpus_setup
    generate_adversarial_corpus(config, 'validation')
    root = Path(config.artifact_dir) / 'validation'
    record = json.loads((root / 'records.jsonl').read_text().splitlines()[0])
    sample = dataset[0]
    sample['camera_intrinsics'][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match='provenance changed'):
        replay_adversarial_observation(root, sample, record)

    path = root / record['delta_path']
    with np.load(path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}

    arrays['pgd'].fill(0.5)
    np.savez_compressed(path, **arrays)
    record['delta_sha256'] = artifact_sha256(path)
    with pytest.raises(ValueError, match='budget'):
        replay_adversarial_observation(root, dataset[0], record)

    record['delta_path'] = '../outside.npz'
    with pytest.raises(ValueError, match='escapes'):
        replay_adversarial_observation(root, dataset[0], record)


def test_corpus_manifest_rejects_duplicate_and_incomplete_records(corpus_setup: Tuple) -> None:
    from src.engine import generate_adversarial_corpus
    from src.utils.data import AdversarialReplayDataset, artifact_sha256

    config, dataset, source = corpus_setup
    generate_adversarial_corpus(config, 'validation')
    root = Path(config.artifact_dir) / 'validation'
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest['status'] = 'running'
    (root / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='complete'):
        AdversarialReplayDataset(dataset, root, source['checkpoint_sha256'])

    manifest['status'] = 'complete'
    records_path = root / 'records.jsonl'
    records = records_path.read_text().splitlines()
    records.append(records[0])
    records_path.write_text('\n'.join(records) + '\n')
    manifest['records_sha256'] = artifact_sha256(records_path)
    manifest['sample_tokens'].append(manifest['sample_tokens'][0])
    (root / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='unique'):
        AdversarialReplayDataset(dataset, root, source['checkpoint_sha256'])


def test_sweep_pairs_variants_with_identical_clean_history(corpus_setup: Tuple) -> None:
    from dataclasses import replace

    from src.configs import PGDSweepConfig
    from src.engine import run_pgd_sweep

    corpus, _, _ = corpus_setup
    config = PGDSweepConfig(
        evaluation=corpus.evaluation,
        variants={'baseline': corpus.attack, 'longer': replace(corpus.attack, iterations=4), 'zero': replace(corpus.attack, epsilon=0)},
        scenes=('a', 'b'),
        frame_indices=(1, 2),
        artifact_dir=corpus.artifact_dir
    )
    report = run_pgd_sweep(config, 'sweep')
    summaries = json.loads(report.read_text())['variants']
    root = Path(config.artifact_dir) / 'sweep'
    assert json.loads((root / 'manifest.json').read_text())['status'] == 'complete'
    expected_tokens = ['a1', 'a2', 'b1', 'b2']
    for name in config.variants:
        rows = json.loads((root / name / 'records.json').read_text())
        assert [row['sample_token'] for row in rows] == expected_tokens
        assert [row['unperturbed_current_objective'] for row in rows] == pytest.approx([54**2, 54**3, 54**2, 54**3])
        assert all(row['serialization_verified'] for row in rows)
        assert summaries[name]['arms']['clean'] == summaries['baseline']['arms']['clean']
        if name == 'zero':
            assert all(row['predictions']['pgd'] == row['predictions']['clean'] and row['linf'] == 0 for row in rows)

    with pytest.raises(ValueError, match="development"):
        run_pgd_sweep(replace(config, scenes=('held-out',)), 'invalid')

    assert not (Path(config.artifact_dir) / 'invalid').exists()


def test_repeat_report_verifies_pairing_and_recomputes_metrics(corpus_setup: Tuple) -> None:
    from src.configs import PGDSweepConfig
    from src.engine import report_pgd_repeats, run_pgd_sweep
    from src.utils.data import artifact_sha256

    corpus, _, _ = corpus_setup
    config = PGDSweepConfig(
        evaluation=corpus.evaluation,
        variants={'baseline_20': corpus.attack},
        scenes=('a', 'b'),
        frame_indices=(1, 2),
        artifact_dir=corpus.artifact_dir
    )
    roots = []
    for name in ('repeat-a', 'repeat-b'):
        run_pgd_sweep(config, name)
        roots.append(Path(config.artifact_dir) / name)

    destination = Path(corpus.evaluation.output_dir) / 'comparison.json'
    report_pgd_repeats(roots, destination)
    report = json.loads(destination.read_text())
    assert report['hashes_and_metrics_verified']
    assert report['num_repeats'] == 2 and report['num_samples_per_variant'] == 4
    assert report['summary']['baseline_20']['pgd_mAP']['std'] == 0
    assert report['summary']['baseline_20']['paired_mAP_difference_from_baseline']['mean'] == 0
    record_path = roots[1] / 'baseline_20/records.json'
    rows = json.loads(record_path.read_text())
    rows[0]['seed'] += 1
    record_path.write_text(json.dumps(rows))
    manifest_path = roots[1] / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['records_sha256']['baseline_20'] = artifact_sha256(record_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seed"):
        report_pgd_repeats(roots, destination)


def test_freeze_requires_broader_verified_evidence_and_preserves_decision(corpus_setup: Tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from src.configs import PGDCorpusConfig, PGDSweepConfig
    from src.engine import freeze_pgd_evaluation, run_pgd_sweep

    corpus, _, source = corpus_setup
    root = Path(corpus.artifact_dir).parent
    partition = root / 'partition.json'
    partition.write_text(json.dumps({
        'development_scenes': [{'name': 'a'}, {'name': 'b'}],
        'checkpoint_sha256': source['checkpoint_sha256'],
        'contract_sha256': source['contract_sha256']
    }))
    source_path = root / 'source.json'
    source_path.write_text(json.dumps(source))
    evaluation = replace(corpus.evaluation, manifest_path=str(partition), source_path=str(source_path))

    def forward(self: torch.nn.Module, **kwargs: Any) -> Tuple[Dict[str, Tensor], Tensor]:
        change = kwargs['images'][:, 0].mean()
        bounds = DataConfig().center_range
        box = torch.stack([
            (10. + (change - 0.5) * 100 - bounds[0]) / (bounds[3] - bounds[0]),
            change * 0 + (2. - bounds[1]) / (bounds[4] - bounds[1]),
            change * 0 - bounds[2] / (bounds[5] - bounds[2]),
            change * 0, change * 0, change * 0, change * 0, change * 0 + 1
        ]).reshape(1, 1, 8)
        return {'box_predictions': box, 'class_logits': change.reshape(1, 1, 1), 'loss': change}, change

    monkeypatch.setattr(_TemporalProbe, 'forward', forward)
    config = PGDSweepConfig(evaluation, {'short': corpus.attack, 'long': replace(corpus.attack, iterations=4)}, ('a', 'b'), (1, 2), corpus.artifact_dir)
    run_pgd_sweep(config, 'freeze-sweep')
    sweep_root = Path(corpus.artifact_dir) / 'freeze-sweep'
    destination = root / 'frozen'
    selected = PGDCorpusConfig.load(freeze_pgd_evaluation(sweep_root, destination))
    decision = json.loads((destination / 'decision.json').read_text())
    assert selected.evaluation.subset == 'evaluation'
    assert selected.protocol == 'isolated'
    assert decision['development_scenes'] == 2 and decision['development_frames'] == 4
    assert decision['selected_variant'] in ('short', 'long')
    assert selected.attack == config.variants[decision['selected_variant']]
    with pytest.raises(FileExistsError, match='already exist'):
        freeze_pgd_evaluation(sweep_root, destination)

    payload = json.loads(partition.read_text())
    payload['development_scenes'].append({'name': 'missing'})
    partition.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='every development'):
        freeze_pgd_evaluation(sweep_root, root / 'invalid-freeze')

    assert not (root / 'invalid-freeze').exists()
    partition.write_text(json.dumps({**payload, 'development_scenes': payload['development_scenes'][:2]}))
    rows_path = sweep_root / 'short' / 'records.json'
    rows_path.write_text('[]')
    with pytest.raises(ValueError, match='hash mismatch'):
        freeze_pgd_evaluation(sweep_root, root / 'corrupt-freeze')


    # Exercise the complete staged workflow and its resume/frozen-config guard.
    import yaml

    from src.engine import run_pgd_evaluation_workflow

    monkeypatch.chdir(root)
    workflow_config = root / 'workflow.yaml'
    workflow_config.write_text(yaml.safe_dump({
        'evaluation': asdict(evaluation),
        'attack': asdict(corpus.attack),
        'variants': {'short': {}, 'long': {'iterations': 4}},
        'sweep': {'scenes': ['a', 'b'], 'frame_indices': [1, 2], 'artifact_dir': corpus.artifact_dir}
    }))
    verified = run_pgd_evaluation_workflow(workflow_config, 'cpu', 'workflow')
    assert json.loads(verified.read_text())['metrics_match_exactly']
    assert run_pgd_evaluation_workflow(workflow_config, 'cpu', 'workflow', resume=True) == verified
    frozen_config = root / 'configs/adversarial/frozen/workflow/evaluation.yaml'
    frozen_config.write_text(frozen_config.read_text() + '# Changed frozen file\n')
    with pytest.raises(ValueError, match='Frozen settings differ'):
        run_pgd_evaluation_workflow(workflow_config, 'cpu', 'workflow', resume=True)

    status = json.loads((Path(evaluation.logging_dir) / 'workflow/status.json').read_text())
    assert status['stage'] == 'freeze' and status['status'] == 'failed'


def test_sparse_roundoff_preserves_exact_rgb_and_legacy_replay(corpus_setup: Tuple) -> None:
    import numpy as np

    from src.utils.data import artifact_sha256, replay_adversarial_observation, save_adversarial_observation

    config, dataset, _ = corpus_setup
    sample = dataset[0]
    sample['images'].fill_(0.01)
    observed = sample['images'].clone()
    observed[:, 0] = 0.00001
    assert not torch.equal(sample['images'] + (observed - sample['images']), observed)
    root = Path(config.artifact_dir) / 'roundoff'
    record = save_adversarial_observation(root, sample, {'pgd': observed, 'random_noise': sample['images']}, ['CAM_FRONT'], 0.02, {})
    replay = replay_adversarial_observation(root, sample, record)
    assert torch.equal(replay['images'], observed)
    path = root / record['delta_path']
    with np.load(path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}

    arrays['pgd_roundoff_values'].fill(0.01)
    np.savez_compressed(path, **arrays)
    record['delta_sha256'] = artifact_sha256(path)
    with pytest.raises(ValueError, match='roundoff|Roundoff'):
        replay_adversarial_observation(root, sample, record)

    np.savez_compressed(path, pgd=arrays['pgd'], random_noise=arrays['random_noise'])
    record.pop('delta_encoding')
    record['delta_sha256'] = artifact_sha256(path)
    legacy = replay_adversarial_observation(root, sample, record)['images']
    assert torch.equal(legacy, sample['images'] + (observed - sample['images']))


def test_sweep_resume_verifies_saved_trials_and_only_generates_missing(corpus_setup: Tuple) -> None:
    from src.attacks import projected_gradient_ascent
    from src.configs import PGDSweepConfig
    from src.engine import run_pgd_sweep

    corpus, _, _ = corpus_setup
    config = PGDSweepConfig(corpus.evaluation, {'candidate': corpus.attack}, ('a', 'b'), (1, 2), corpus.artifact_dir)
    count = 0

    def interrupt(*args: object, **kwargs: object) -> None:
        nonlocal count
        count += 1
        if count == 3:
            raise RuntimeError("Interrupted trial")

        return projected_gradient_ascent(*args, **kwargs)

    with patch('src.engine.adversarial_workflow.projected_gradient_ascent', side_effect=interrupt):
        with pytest.raises(RuntimeError, match='Interrupted'):
            run_pgd_sweep(config, 'resume-sweep')

    root = Path(corpus.artifact_dir) / 'resume-sweep'
    saved = json.loads((root / 'candidate/records.json').read_text())
    with patch('src.engine.adversarial_workflow.projected_gradient_ascent', wraps=projected_gradient_ascent) as attack:
        run_pgd_sweep(config, 'resume-sweep', resume=True)
        assert attack.call_count == 2

    rows = json.loads((root / 'candidate/records.json').read_text())
    assert rows[:2] == saved
    assert [row['sample_token'] for row in rows] == ['a1', 'a2', 'b1', 'b2']
    bad = {**rows[0], 'predictions': {**rows[0]['predictions'], 'pgd': {**rows[0]['predictions']['pgd'], 'scores': [0.01]}}}
    (root / 'candidate/records.json').write_text(json.dumps([bad] + rows[1:]))
    with pytest.raises(AssertionError):
        run_pgd_sweep(config, 'resume-sweep', resume=True)


def test_scene_shards_preserve_corpus_metrics_and_independent_replay(corpus_setup: Tuple) -> None:
    from dataclasses import replace

    from src.engine import generate_adversarial_corpus, merge_pgd_shards, verify_adversarial_corpus
    from src.utils.data import AdversarialReplayDataset

    config, dataset, source = corpus_setup
    reference = json.loads(generate_adversarial_corpus(config, 'reference').read_text())
    name = 'parallel'
    scenes = [{'name': scene, 'token': scene} for scene in ('a', 'b')]
    workers = []
    for index, scene in enumerate(scenes):
        worker_name = f'worker-{index}'
        child = replace(
            config,
            artifact_dir=str(Path(config.artifact_dir) / name / 'shards'),
            evaluation=replace(
                config.evaluation,
                output_dir=str(Path(config.evaluation.output_dir) / name / 'shards'),
                logging_dir=str(Path(config.evaluation.logging_dir) / name / 'shards')
            )
        )
        generate_adversarial_corpus(child, worker_name, scene_names=[scene['name']])
        verify_adversarial_corpus(child, worker_name)
        workers.append({
            'name': worker_name,
            'device': child.evaluation.device,
            'scenes': [scene['name']],
            'sample_tokens': [token for token in dataset.sample_tokens if dataset.samples[token]['scene_token'] == scene['token']]
        })
        with pytest.raises(ValueError, match='schedule changed'):
            generate_adversarial_corpus(child, worker_name, resume=True, scene_names=['a', 'b'])

    plan = {
        'config': asdict(config),
        'checkpoint_sha256': source['checkpoint_sha256'],
        'contract_sha256': source['contract_sha256'],
        'scenes': scenes,
        'sample_tokens': dataset.sample_tokens,
        'workers': workers
    }
    logs = Path(config.evaluation.logging_dir) / name
    (logs / 'plan.json').write_text(json.dumps(plan))
    merged = json.loads(merge_pgd_shards(config, name).read_text())
    assert merged['num_samples'] == len(dataset.sample_tokens)
    assert merged['arms'] == reference['arms']
    root = Path(config.artifact_dir) / name
    replay = AdversarialReplayDataset(dataset, root, source['checkpoint_sha256'])
    assert all(record['delta_path'].startswith('shards/') for record in replay.records)
    assert json.loads(verify_adversarial_corpus(config, name).read_text())['metrics_match_exactly']
    assert len(list(root.rglob('*.npz'))) == len(dataset.sample_tokens)

    verification_path = Path(child.evaluation.output_dir) / 'worker-1' / 'replay_verification.json'
    verification = json.loads(verification_path.read_text())
    verification_path.write_text(json.dumps({**verification, 'records_sha256': 'changed'}))
    with pytest.raises(ValueError, match='checksum-bound'):
        merge_pgd_shards(config, name)

    verification_path.write_text(json.dumps(verification))
    (logs / 'plan.json').write_text(json.dumps({**plan, 'workers': workers[:1]}))
    with pytest.raises(ValueError, match='full frozen population'):
        merge_pgd_shards(config, name)

    (logs / 'plan.json').write_text(json.dumps({**plan, 'workers': workers + workers[:1]}))
    with pytest.raises(ValueError, match='schedule differ'):
        merge_pgd_shards(config, name)


def test_scene_shards_reject_unknown_or_duplicate_selection(corpus_setup: Tuple) -> None:
    from src.engine import generate_adversarial_corpus

    config, _, _ = corpus_setup
    for selection in ([], ['a', 'a'], ['unknown']):
        with pytest.raises(ValueError, match='Worker scenes'):
            generate_adversarial_corpus(config, 'invalid', scene_names=selection)


@pytest.mark.parametrize('limit', [2, None])
def test_identity_replay_preserves_protocol_metrics_and_artifacts(
    corpus_setup: Tuple,
    monkeypatch: pytest.MonkeyPatch,
    limit: Optional[int]
) -> None:
    from dataclasses import fields, replace

    from src.engine import (
        InferenceObservation,
        ProcessedObservation,
        generate_adversarial_corpus,
        verify_identity_processing
    )

    config, dataset, _ = corpus_setup
    generate_adversarial_corpus(config, 'original')
    roots = [Path(directory) / 'original' for directory in (
        config.artifact_dir, config.evaluation.output_dir, config.evaluation.logging_dir
    )]
    original = {path: path.read_bytes() for root in roots for path in root.rglob('*') if path.is_file()}
    observed = []

    def processor(observation: InferenceObservation) -> ProcessedObservation:
        assert {item.name for item in fields(observation)} == {
            'images', 'camera_intrinsics', 'camera_from_ego', 'ego_to_global', 'sample_token'
        }
        assert not observation.images.requires_grad
        observed.append(observation.images.mean().item())
        # In-place processor edits must not corrupt evaluator calibration.
        observation.camera_intrinsics.zero_()
        observation.camera_from_ego.zero_()
        observation.ego_to_global.zero_()
        return ProcessedObservation(observation.images)

    monkeypatch.setattr('src.engine.observation_processing.IdentityObservationProcessor', lambda: processor)
    original_forward = _TemporalProbe.forward

    def forward(model: _TemporalProbe, **kwargs: Any) -> Tuple[Dict[str, Tensor], Tensor]:
        for key in ('camera_intrinsics', 'camera_from_ego', 'current_ego_to_global'):
            assert kwargs[key].abs().sum() > 0

        return original_forward(model, **kwargs)

    monkeypatch.setattr(_TemporalProbe, 'forward', forward)
    path = verify_identity_processing(config, 'original', 'identity', max_samples=limit)
    report = json.loads(path.read_text())
    count = limit or len(dataset.sample_tokens)
    assert report['num_samples'] == count
    assert report['full_corpus'] == (limit is None)
    assert report['sample_tokens'] == dataset.sample_tokens[:count]
    assert report['identity_pixels_predictions_state_metrics_exact']
    assert report['saved_clean_pgd_metrics_match_exactly']
    assert report['verified_prediction_arms'] == ['clean', 'random_noise', 'pgd']
    assert report['saved_metrics_match_exactly']
    assert report['arms']['random_noise']['num_samples'] == count
    assert bool(report['historical_metrics_sha256']) == (limit is None)
    logs = Path(config.evaluation.logging_dir) / 'identity'
    assert report['source_metadata_sha256'] == hashlib.sha256((logs / 'source.json').read_bytes()).hexdigest()
    assert report['config_metadata_sha256'] == hashlib.sha256((logs / 'config.json').read_bytes()).hexdigest()
    assert report['arms']['clean'] == report['arms']['sanitized_clean']
    assert report['arms']['pgd'] == report['arms']['sanitized_pgd']
    assert len(observed) == 2 * count
    assert all(clean < attacked for clean, attacked in zip(observed[::2], observed[1::2]))
    assert original == {path: path.read_bytes() for root in roots for path in root.rglob('*') if path.is_file()}
    assert not any(item.suffix == '.npz' for item in path.parent.rglob('*'))
    with pytest.raises(FileExistsError):
        verify_identity_processing(config, 'original', 'identity')
    with pytest.raises(ValueError, match='isolated'):
        verify_identity_processing(replace(config, protocol='continuous'), 'original', 'invalid')


@pytest.mark.parametrize('failure', ['pixels', 'memory'])
def test_identity_replay_rejects_changed_processing_and_leaves_failed_status(
    corpus_setup: Tuple,
    monkeypatch: pytest.MonkeyPatch,
    failure: str
) -> None:
    from src.engine import (
        InferenceObservation,
        ProcessedObservation,
        generate_adversarial_corpus,
        verify_identity_processing
    )

    config, _, _ = corpus_setup
    generate_adversarial_corpus(config, 'original')

    def processor(observation: InferenceObservation) -> ProcessedObservation:
        if failure == 'pixels':
            observation.images.add_(0.001)

        return ProcessedObservation(observation.images, update_memory=failure != 'memory')

    monkeypatch.setattr('src.engine.observation_processing.IdentityObservationProcessor', lambda: processor)
    with pytest.raises((AssertionError, ValueError)):
        verify_identity_processing(config, 'original', 'failed', max_samples=1)

    status = json.loads((Path(config.evaluation.logging_dir) / 'failed/status.json').read_text())
    assert status['status'] == 'failed'
    assert status['completed_samples'] == 0
    assert not (Path(config.evaluation.output_dir) / 'failed/identity_verification.json').exists()


def test_identity_replay_checks_saved_noise_predictions(corpus_setup: Tuple) -> None:
    from src.engine import generate_adversarial_corpus, verify_identity_processing

    config, _, _ = corpus_setup
    generate_adversarial_corpus(config, 'original')
    root = Path(config.artifact_dir) / 'original'
    records_path = root / 'records.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    records[0]['predictions']['random_noise']['scores'][0] = 0.1
    records_path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['records_sha256'] = hashlib.sha256(records_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        verify_identity_processing(config, 'original', 'noise-mismatch', max_samples=1)

    status = json.loads((Path(config.evaluation.logging_dir) / 'noise-mismatch/status.json').read_text())
    assert status['status'] == 'failed'
    assert status['completed_samples'] == 0


@pytest.mark.parametrize('protocol, history_diagnostic', [('isolated', False), ('continuous', False), ('continuous', True)])
def test_flowpure_replay_uses_independent_processed_history(
    corpus_setup: Tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    history_diagnostic: bool
) -> None:
    from dataclasses import replace

    from src.configs import FlowPureExperiment
    from src.engine import (
        InferenceObservation,
        ProcessedObservation,
        evaluate_flowpure,
        generate_adversarial_corpus,
        summarize_flowpure_evaluations
    )
    from src.models import GaussianFlowPure

    config, dataset, _ = corpus_setup
    config = replace(config, protocol=protocol)
    generate_adversarial_corpus(config, 'original')
    experiment = FlowPureExperiment.load('configs/sanitization/flowpure.yaml')
    experiment.data = replace(experiment.data, image_size=(2, 3))
    experiment.train = replace(experiment.train, logging_dir=str(tmp_path / 'sanitizer-logs'))
    experiment.evaluation = replace(experiment.evaluation, output_dir=str(tmp_path / 'sanitizer-outputs'))
    checkpoint = tmp_path / 'weights/best/run.pt'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'test-checkpoint')
    metadata = checkpoint.parent.parent / checkpoint.stem
    metadata.mkdir()
    for name in ('config.json', 'training_source.json'):
        (metadata / name).write_text('{}', encoding='utf-8')

    monkeypatch.setattr(
        'src.engine.flowpure_evaluation._load_purifier',
        lambda *args: GaussianFlowPure(torch.nn.Identity(), sigma=0.)
    )
    class ShiftProcessor:
        def __init__(self, *args: object) -> None:
            pass

        def __call__(self, observation: InferenceObservation) -> ProcessedObservation:
            return ProcessedObservation(observation.images + 0.01, {'clipped_fraction_by_camera': [0.] * 6})

        def noise(self, images: Tensor, token: str) -> Tensor:
            return torch.zeros_like(images)

    monkeypatch.setattr('src.engine.flowpure_evaluation.FlowPureObservationProcessor', ShiftProcessor)
    candidates = {}
    original_candidate = TemporalBEVState.candidate
    def candidate(state: TemporalBEVState, model: torch.nn.Module, batch: Dict, **kwargs: object) -> object:
        result = original_candidate(state, model, batch, **kwargs)
        candidates.setdefault((id(state), result.token), (batch['images'].clone(), result.bev.clone()))
        return result

    monkeypatch.setattr(TemporalBEVState, 'candidate', candidate)
    commits = []
    original_commit = TemporalBEVState.commit
    def commit(state: TemporalBEVState, candidate: object) -> None:
        original_commit(state, candidate)
        commits.append((id(state), state.token, state.bev.clone()))

    monkeypatch.setattr(TemporalBEVState, 'commit', commit)
    reports = []
    for seed in (42, 43):
        reports.append(evaluate_flowpure(
            config,
            'original',
            experiment,
            checkpoint,
            f'paired-{seed}',
            seed=seed,
            history_diagnostic=history_diagnostic
        ))

    first = json.loads(reports[0].read_text())
    assert first['num_samples'] == len(dataset.sample_tokens)
    assert first['run_name'] == 'paired-42'
    assert first['steps'] == experiment.flow.steps
    assert first['full_corpus'] is True
    assert first['scene_names'] is None
    resolved_snapshot = json.loads((Path(experiment.train.logging_dir) / 'paired-42/config.json').read_text())
    assert resolved_snapshot['run_name'] == 'paired-42'
    assert resolved_snapshot['steps'] == experiment.flow.steps
    assert resolved_snapshot['setting_key'] == {
        'sigma': experiment.flow.sigma,
        'sigma_max': experiment.flow.sigma_max,
        'steps': experiment.flow.steps
    }
    assert first['saved_predictions_verified'] and first['saved_metrics_match_exactly']
    assert first['reconstruction_mse'] == pytest.approx(0.0001, rel=1e-5)
    assert first['paired']['clean_cost_absolute'] == 0
    # Each arm owns its state and commits once per keyframe.
    arm_count = 6 if history_diagnostic else 5
    trajectory = commits[:arm_count * len(dataset.sample_tokens)]
    assert len({item[0] for item in trajectory}) == arm_count
    for offset in range(0, len(trajectory), arm_count):
        clean, _, pgd, sanitized_clean, sanitized_pgd = trajectory[offset:offset + 5]
        if protocol == 'isolated':
            torch.testing.assert_close(clean[2], sanitized_clean[2], rtol=0, atol=0)
            torch.testing.assert_close(clean[2], sanitized_pgd[2], rtol=0, atol=0)
        else:
            assert sanitized_clean[2] > clean[2]
            assert sanitized_pgd[2] > pgd[2]

        if history_diagnostic:
            torch.testing.assert_close(clean[2], trajectory[offset + 5][2], rtol=0, atol=0)
            processed = candidates[(sanitized_clean[0], sanitized_clean[1])]
            control = candidates[(trajectory[offset + 5][0], trajectory[offset + 5][1])]
            torch.testing.assert_close(processed[0], control[0], rtol=0, atol=0)
            if offset // arm_count % 3 == 0:
                torch.testing.assert_close(processed[1], control[1], rtol=0, atol=0)
            else:
                assert processed[1] > control[1]

    # Equal clean/PGD inputs restart from no history. Noise-control draws differ
    # by sample identity, so their first-scene values need not be identical.
    for arm in (0, 2, 3, 4):
        torch.testing.assert_close(trajectory[arm][2], trajectory[3 * arm_count + arm][2], rtol=0, atol=0)

    summary = summarize_flowpure_evaluations(reports, tmp_path / 'summary.json')
    summary_payload = json.loads(summary.read_text())
    assert summary_payload['seeds'] == [42, 43]
    assert summary_payload['steps'] == experiment.flow.steps
    assert summary_payload['history_diagnostic'] == history_diagnostic
    with pytest.raises(ValueError, match='distinct'):
        summarize_flowpure_evaluations([reports[0], reports[0]], tmp_path / 'invalid.json')

    if protocol == 'continuous' and not history_diagnostic:
        subset_experiment = replace(experiment, flow=replace(experiment.flow, steps=2))
        subset_report = evaluate_flowpure(
            config,
            'original',
            subset_experiment,
            checkpoint,
            'subset-steps2-seed42',
            seed=42,
            scene_names=('a',)
        )
        subset_payload = json.loads(subset_report.read_text())
        assert subset_payload['steps'] == 2
        assert subset_payload['full_corpus'] is False
        assert subset_payload['scene_names'] == ['a']
        assert subset_payload['num_samples'] == 3
        assert subset_payload['saved_predictions_verified']
        with pytest.raises(ValueError, match='step counts'):
            summarize_flowpure_evaluations([reports[1], subset_report], tmp_path / 'mixed-steps.json')

    if history_diagnostic:
        assert 'history_comparison' in first
        mixed = json.loads(reports[1].read_text())
        mixed['history_diagnostic'] = False
        mixed_path = tmp_path / 'mixed.json'
        mixed_path.write_text(json.dumps(mixed))
        with pytest.raises(ValueError, match='diagnostic arms'):
            summarize_flowpure_evaluations([reports[0], mixed_path], tmp_path / 'mixed-summary.json')

        with pytest.raises(ValueError, match='requires a continuous corpus'):
            evaluate_flowpure(
                replace(config, protocol='isolated'),
                'original',
                experiment,
                checkpoint,
                'invalid-history',
                history_diagnostic=True
            )
