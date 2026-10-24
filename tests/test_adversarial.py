import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple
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


@pytest.mark.parametrize('value', [float('nan'), 1.01])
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
    monkeypatch.setattr('src.engine.adversarial_corpus.FinalClassificationObjective', lambda *args: _CorpusObjective())
    monkeypatch.setattr('src.engine.adversarial_workflow.FinalClassificationObjective', lambda *args: _CorpusObjective())
    config = PGDCorpusConfig(
        RobustnessEvaluationConfig(output_dir=str(tmp_path / 'outputs'), logging_dir=str(tmp_path / 'logs')),
        PGDConfig(epsilon=0.1, step_size=0.1, iterations=2, random_start=False),
        artifact_dir=str(tmp_path / 'artifacts')
    )
    return config, dataset, source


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


def test_localization_fixed_queries_gradients_and_replacement_survival() -> None:
    from src.attacks import FixedLocalizationObjective, evaluate_localization_targets, summarize_localization

    targets = {'boxes': torch.tensor([[0., 0., 0., 2., 4., 1., 0.]]), 'labels': torch.tensor([0])}
    decoded = {**targets, 'boxes': targets['boxes'].clone(), 'scores': torch.tensor([0.9]), 'query_indices': torch.tensor([0])}
    decoded['boxes'][0, 0] = 1.
    objective = FixedLocalizationObjective(decoded, targets, (-10., -10., -10., 10., 10., 10.), 'planar_center')
    encoded = torch.tensor([[[0.65, 0.7, 0.5, 0., 0., 0., 0., 1.], [0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]]], requires_grad=True)
    loss = objective({'box_predictions': encoded}, [targets])
    assert float(loss.detach()) == pytest.approx(5.)
    gradient = torch.autograd.grad(loss, encoded)[0]
    torch.testing.assert_close(gradient[0, 0, :2], torch.tensor([12., 16.]))
    assert not gradient[0, 1].any()
    replacement = {**decoded, 'query_indices': torch.tensor([1])}
    report = evaluate_localization_targets(replacement, targets, objective.associations, 2.)
    assert report['targets'][0]['final_query_index'] == 1
    missing = {key: value[:0] for key, value in decoded.items()}
    absent = evaluate_localization_targets(missing, targets, objective.associations, 2.)
    summary = summarize_localization([report, absent])
    assert summary['survival_rate'] == 0.5
    assert summary['disappeared'] == 1
    assert summary['mean_survivor_translation_error_m'] == 1.
    assert absent['targets'][0]['translation_error_m'] is None


def test_orientation_wrap_barrier_symmetry_and_ineligible_targets() -> None:
    import math

    from src.attacks import FixedLocalizationObjective
    from src.utils.data import DETECTION_CLASSES

    bounds = (-10., -10., -10., 10., 10., 10.)
    for name, target_yaw, predicted_yaw, expected in [('car', math.pi - 0.1, -math.pi + 0.1, 1 - math.cos(0.2)), ('barrier', 0., math.pi, 0.), ('traffic_cone', 0., 0.5, 0.)]:
        targets = {'boxes': torch.tensor([[0., 0., 0., 1., 1., 1., target_yaw]]), 'labels': torch.tensor([DETECTION_CLASSES.index(name)])}
        decoded = {**targets, 'scores': torch.tensor([0.9]), 'query_indices': torch.tensor([0])}
        objective = FixedLocalizationObjective(decoded, targets, bounds, 'orientation')
        encoded = torch.tensor([[[0.5, 0.5, 0.5, 0., 0., 0., math.sin(predicted_yaw), math.cos(predicted_yaw)]]], requires_grad=True)
        loss = objective({'box_predictions': encoded}, [targets])
        assert float(loss.detach()) == pytest.approx(expected, abs=1e-6)
        gradient = torch.autograd.grad(loss, encoded)[0]
        assert torch.isfinite(gradient).all()
        if name == 'car':
            assert gradient.abs().sum() > 0
        elif name == 'traffic_cone':
            assert not objective.associations
            assert not gradient.any()


@pytest.mark.parametrize('objective_name', ['planar_center', 'orientation'])
def test_localization_corpus_generation_and_replay(corpus_setup: Tuple, monkeypatch: pytest.MonkeyPatch, objective_name: str) -> None:
    from dataclasses import replace

    from src.engine import generate_adversarial_corpus, verify_adversarial_corpus

    def forward(self: torch.nn.Module, **kwargs: Any) -> Tuple[Dict[str, Tensor], Tensor]:
        change = kwargs['images'].mean()
        bounds = DataConfig().center_range
        box = torch.stack([
            (10. + change - bounds[0]) / (bounds[3] - bounds[0]),
            change * 0 + (2. - bounds[1]) / (bounds[4] - bounds[1]),
            change * 0 + (0. - bounds[2]) / (bounds[5] - bounds[2]),
            change * 0, change * 0, change * 0, change.sin(), change.cos()
        ]).reshape(1, 1, 8)
        return {'box_predictions': box, 'class_logits': change.reshape(1, 1, 1)}, change

    monkeypatch.setattr(_TemporalProbe, 'forward', forward)
    config, _, _ = corpus_setup
    config = replace(config, attack=replace(config.attack, objective=objective_name))
    report = json.loads(generate_adversarial_corpus(config, objective_name).read_text())
    assert report['improved_samples'] == 6
    assert report['localization']['pgd']['eligible_targets'] == 6
    assert report['localization']['clean']['survival_rate'] == 1.
    field = 'mean_survivor_translation_error_m' if objective_name == 'planar_center' else 'mean_survivor_orientation_error_rad'
    assert report['localization']['pgd'][field] > report['localization']['clean'][field]
    assert json.loads(verify_adversarial_corpus(config, objective_name).read_text())['metrics_match_exactly']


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


def _patch_inputs() -> Tuple:
    targets = {
        'boxes': torch.tensor([[0., 0., 10., 2., 2., 2., 0.], [2., 0., 10., 2., 2., 2., 0.]]),
        'labels': torch.zeros(2, dtype=torch.long),
        'annotation_tokens': ['b', 'a']
    }
    decoded = {
        'boxes': targets['boxes'].clone(),
        'labels': targets['labels'].clone(),
        'scores': torch.tensor([0.9, 0.8]),
        'query_indices': torch.tensor([7, 9])
    }
    cameras = torch.eye(4).repeat(6, 1, 1)
    intrinsic = torch.tensor([[90., 0., 50.], [0., 90., 40.], [0., 0., 1.]]).repeat(6, 1, 1)
    return targets, decoded, cameras, intrinsic


def test_patch_selection_shared_target_and_exact_mask_geometry() -> None:
    from src.attacks import build_patch_masks
    from src.configs import PatchPlacementConfig
    from src.utils.data import CAMERA_CHANNELS

    targets, decoded, cameras, intrinsic = _patch_inputs()
    result = build_patch_masks(
        targets=targets,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens={'a': 'instance-a', 'b': 'instance-b'},
        config=PatchPlacementConfig(cameras=tuple(CAMERA_CHANNELS))
    )
    assert result['target']['annotation_token'] == 'a'
    assert result['target']['instance_token'] == 'instance-a'
    assert result['target']['query_index'] == 9
    placement = result['placements']['CAM_FRONT']
    assert placement['projected_center_xy'] == [68., 40.]
    assert placement['pixel_xyxy'] == [65, 38, 71, 42]
    assert placement['pixel_area'] == 24
    assert placement['image_area_fraction'] == 24 / 8000
    assert result['mask'].shape == (1, 6, 1, 80, 100)
    assert int(result['mask'].sum()) == 24 * 6
    assert not result['mask'].requires_grad
    reordered = {key: value.flip(0) if isinstance(value, Tensor) else list(reversed(value)) for key, value in targets.items()}
    again = build_patch_masks(
        targets=reordered,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens={'a': 'instance-a', 'b': 'instance-b'},
        config=PatchPlacementConfig()
    )
    assert again['target']['annotation_token'] == 'a'
    assert torch.equal(again['mask'][:, 0], result['mask'][:, 0])
    assert not again['mask'][:, 1:].any()


def test_patch_clipping_near_plane_and_empty_eligibility() -> None:
    from src.attacks import build_patch_masks
    from src.configs import PatchPlacementConfig

    targets, decoded, cameras, intrinsic = _patch_inputs()
    targets = {key: value[:1] for key, value in targets.items()}
    decoded = {key: value[:1] for key, value in decoded.items()}
    mapping = {'b': 'instance-b'}
    intrinsic[:, 0, 2] = 0.
    clipped = build_patch_masks(
        targets=targets,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens=mapping,
        config=PatchPlacementConfig()
    )
    assert clipped['placements']['CAM_FRONT']['pixel_xyxy'] == [0, 38, 2, 42]
    assert clipped['placements']['CAM_FRONT']['clipped']
    assert int(clipped['mask'].sum()) == 8
    intrinsic[:, 0, 2] = -8.
    empty = build_patch_masks(
        targets=targets,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens=mapping,
        config=PatchPlacementConfig()
    )
    assert empty['rejected_candidates'][0]['placements']['CAM_FRONT']['status'] == 'empty_after_clipping'
    intrinsic[:, 0, 2] = 0.
    cameras[:, 2, 3] = -9.5
    crossing = build_patch_masks(
        targets=targets,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens=mapping,
        config=PatchPlacementConfig()
    )
    assert crossing['status'] == 'placed'
    assert crossing['placements']['CAM_FRONT']['near_plane_clipped']
    cameras[:, 2, 3] = -20.
    behind = build_patch_masks(
        targets=targets,
        clean_decoded=decoded,
        camera_from_ego=cameras,
        intrinsics=intrinsic,
        image_size=(80, 100),
        instance_tokens=mapping,
        config=PatchPlacementConfig()
    )
    assert behind['status'] == 'no_eligible_target' and not behind['mask'].any()
    assert behind['rejected_candidates'][0]['placements']['CAM_FRONT']['status'] == 'center_behind_near_plane'
    missing = {key: value[:0] for key, value in decoded.items()}
    assert build_patch_masks(targets, missing, cameras, intrinsic, (80, 100), mapping, PatchPlacementConfig())['target'] is None
    with pytest.raises(ValueError, match='instance tokens'):
        build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), {}, PatchPlacementConfig())


def test_patch_optimizer_support_full_range_and_empty_mask() -> None:
    from src.attacks import optimize_patch

    rgb = torch.full((1, 6, 3, 4, 5), 0.3)
    mask = torch.zeros((1, 6, 1, 4, 5), dtype=torch.bool)
    mask[:, [0, 2], :, 1:3, 2:4] = True
    original = rgb.clone()
    support = mask.expand_as(rgb)
    trials = []

    def objective(value: Tensor) -> Tensor:
        assert torch.equal(value[~support], original[~support])
        trials.append(value.detach().clone())
        return value.sum()

    result = optimize_patch(rgb, mask, objective, step_size=0.4, iterations=3, restarts=2)
    assert result.status == 'improved'
    assert torch.equal(result.rgb[support], torch.ones_like(result.rgb[support]))
    assert result.linf > 0.6
    assert len(trials) == 9
    assert torch.equal(rgb, original)
    repeated = optimize_patch(rgb, mask, objective, step_size=0.4, iterations=3, restarts=2)
    assert result.trace == repeated.trace
    empty = optimize_patch(rgb, torch.zeros_like(mask), objective)
    assert empty.status == 'empty_mask' and len(empty.trace) == 1
    assert torch.equal(empty.rgb, rgb)
    with pytest.raises(ValueError, match='Spatial mask'):
        optimize_patch(rgb, mask.float(), objective)


@pytest.mark.parametrize('objective_name', ['classification', 'planar_center', 'orientation'])
def test_patch_objectives_reuse_loss_and_bind_selected_query(objective_name: str) -> None:
    from src.attacks import (
        FinalClassificationObjective,
        build_patch_masks,
        build_patch_objective,
        optimize_patch
    )
    from src.configs import LossConfig, PatchPlacementConfig

    targets, decoded, cameras, intrinsic = _patch_inputs()
    config = PatchPlacementConfig(objective=objective_name)
    placement = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), {'a': 'instance-a', 'b': 'instance-b'}, config)
    bounds = (-10., -10., -10., 10., 10., 20.)
    targets['encoded_boxes'] = torch.tensor([[0.5, 0.5, 2 / 3, 0., 0., 0., 0., 1.], [0.6, 0.5, 2 / 3, 0., 0., 0., 0., 1.]])
    objective = build_patch_objective(config, placement, decoded, targets, LossConfig(), bounds)
    encoded = torch.tensor([0.65, 0.5, 2 / 3, 0., 0., 0., 0.3, 1.]).repeat(1, 10, 1).requires_grad_()
    logits = torch.zeros(1, 10, 10, requires_grad=True)
    predictions = {'box_predictions': encoded, 'class_logits': logits}
    score = objective(predictions, [targets])
    if objective_name == 'classification':
        expected = FinalClassificationObjective(LossConfig(), bounds)(predictions, [targets])
        torch.testing.assert_close(score, expected, rtol=0, atol=0)
        assert torch.autograd.grad(score, logits)[0].abs().sum() > 0
    else:
        assert objective.associations == [{'query_index': 9, 'target_index': 1, 'label': 0}]
        gradient = torch.autograd.grad(score, encoded)[0]
        assert not gradient[:, :9].any() and gradient[:, 9].abs().sum() > 0

    # A synthetic differentiable detector connects the actual objectives to RGB.
    rgb = torch.full((1, 6, 3, 80, 100), 0.3)
    support = placement['mask'].expand_as(rgb)

    def forward(value: Tensor) -> Tensor:
        signal = value[support].mean()
        boxes = encoded.detach().clone()
        boxes[:, 9, 0] = 0.6 + signal * 0.1
        boxes[:, 9, 6] = signal
        return objective({'box_predictions': boxes, 'class_logits': logits.detach() + signal}, [targets])

    result = optimize_patch(rgb, placement['mask'], forward, iterations=2, step_size=0.2, random_start=False)
    assert result.status == 'improved' and result.best_objective > result.clean_objective
    assert torch.equal(result.rgb[~support], rgb[~support])


def test_patch_linear_scale_rounding_and_all_viewport_edges() -> None:
    from src.attacks import build_patch_masks
    from src.configs import PatchPlacementConfig
    from src.utils.data import CAMERA_CHANNELS

    targets, decoded, cameras, intrinsic = _patch_inputs()
    targets = {key: value[:1] for key, value in targets.items()}
    decoded = {key: value[:1] for key, value in decoded.items()}
    # A centered 2 m cube at depth 10 m projects to a 20 x 20 px rectangle.
    centers = [(50., 40.), (0., 40.), (100., 40.), (50., 0.), (50., 80.), (0., 0.)]
    for index, (x, y) in enumerate(centers):
        intrinsic[index, 0, 2], intrinsic[index, 1, 2] = x, y

    for scale, half_width in [(0.1, 1), (0.2, 2), (0.3, 3), (0.4, 4)]:
        result = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), {'b': 'instance-b'}, PatchPlacementConfig(scale=scale, cameras=CAMERA_CHANNELS))
        expected = torch.zeros_like(result['mask'])
        for index, (x, y) in enumerate(centers):
            bounds = [max(0, int(x) - half_width), max(0, int(y) - half_width), min(100, int(x) + half_width), min(80, int(y) + half_width)]
            left, top, right, bottom = bounds
            expected[0, index, 0, top:bottom, left:right] = True
            placement = result['placements'][CAMERA_CHANNELS[index]]
            assert placement['pixel_xyxy'] == bounds
            assert placement['pixel_area'] == (right - left) * (bottom - top)
            assert placement['unclipped_relative_area'] == pytest.approx(scale**2)
            assert placement['clipped'] == (index != 0)

        assert torch.equal(result['mask'], expected)

    # Subpixel support expands only through floor/ceil, without a size minimum.
    intrinsic[:, 0, 2], intrinsic[:, 1, 2] = 50.25, 40.25
    tiny = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), {'b': 'instance-b'}, PatchPlacementConfig(scale=0.001))
    assert tiny['placements']['CAM_FRONT']['pixel_xyxy'] == [50, 40, 51, 41]
    assert int(tiny['mask'].sum()) == 1


def test_patch_full_rotation_and_mask_snapshot_during_optimization() -> None:
    from src.attacks import build_patch_masks, optimize_patch
    from src.configs import PatchPlacementConfig

    targets, decoded, cameras, intrinsic = _patch_inputs()
    targets = {key: value[:1] for key, value in targets.items()}
    targets['boxes'][0, 3:6] = torch.tensor([2., 4., 2.])
    decoded = {key: value[:1] for key, value in decoded.items()}
    # A quarter-turn about camera y exchanges box length and height.
    targets['rotations_ego'] = torch.tensor([[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]])
    result = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), {'b': 'instance-b'}, PatchPlacementConfig(scale=0.4))
    torch.testing.assert_close(torch.tensor(result['placements']['CAM_FRONT']['projected_box_xyxy']), torch.tensor([38.75, 28.75, 61.25, 51.25]))
    assert result['placements']['CAM_FRONT']['pixel_xyxy'] == [45, 35, 55, 45]
    rgb = torch.rand(1, 6, 3, 80, 100)
    original = result['mask'].clone()
    support = original.expand_as(rgb)

    def objective(value: Tensor) -> Tensor:
        # The optimizer must own a snapshot, even if the caller mutates its mask.
        result['mask'].fill_(True)
        assert torch.equal(value[~support], rgb[~support])
        return value.sum()

    optimized = optimize_patch(rgb, result['mask'], objective, iterations=2, random_start=False)
    assert optimized.status == 'improved'
    assert torch.equal(optimized.rgb[~support], rgb[~support])


def test_patch_diagnostic_config_is_development_only_and_strict(tmp_path: Path) -> None:
    from dataclasses import replace

    import yaml

    from src.configs import PatchDiagnosticConfig, PGDConfig

    path = Path('configs/adversarial/patch.yaml')
    config = PatchDiagnosticConfig.load(path)
    assert config.evaluation.subset == 'development'
    assert config.constant_color == (0.5, 0.5, 0.5)
    assert config.selection_policy == 'front'
    assert config.decoder_gradient_policy == PGDConfig().decoder_gradient_policy == 'detached'
    assert PGDConfig(**asdict(PGDConfig(decoder_gradient_policy='full'))).decoder_gradient_policy == 'full'
    with pytest.raises(ValueError, match='decoder_gradient_policy'):
        PGDConfig(decoder_gradient_policy='typo')

    with pytest.raises(ValueError, match='decoder_gradient_policy'):
        replace(config, decoder_gradient_policy='typo')

    with pytest.raises(ValueError, match='selection policy'):
        replace(config, selection_policy='strongest_target')

    with pytest.raises(ValueError, match='development subset'):
        replace(config, evaluation=replace(config.evaluation, subset='evaluation'))
    with pytest.raises(ValueError, match='frame index'):
        replace(config, frame_index=-1)
    with pytest.raises(ValueError, match='iterations'):
        replace(config, iterations=0)
    with pytest.raises(ValueError, match='color'):
        replace(config, constant_color=(0.5, 1.1, 0.5))

    payload = yaml.safe_load(path.read_text())
    payload['optimization']['epsilon'] = 0.01
    invalid = tmp_path / 'invalid.yaml'
    invalid.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match='Unknown settings'):
        PatchDiagnosticConfig.load(invalid)

    payload['optimization'].pop('epsilon')
    payload['optimization']['decoder_gradient_policy'] = 'full'
    payload['schedule'] = {'scenes': ['scene-a', 'scene-b'], 'frame_indices': [0, 30]}
    invalid.write_text(yaml.safe_dump(payload))
    scheduled = PatchDiagnosticConfig.load(invalid)
    assert scheduled.decoder_gradient_policy == 'full'
    assert scheduled.scenes == ('scene-a', 'scene-b')
    assert scheduled.frame_indices == (0, 30)
    with pytest.raises(ValueError, match='increasing'):
        replace(scheduled, frame_indices=(30, 0))

    per_scene = replace(config, scenes=('a', 'b'), scene_frame_indices={'a': [1], 'b': [2]})
    assert per_scene.scene_frame_indices == {'a': (1,), 'b': (2,)}
    with pytest.raises(ValueError, match='Per-scene'):
        replace(per_scene, frame_indices=(1,))
    with pytest.raises(ValueError, match='Per-scene'):
        replace(per_scene, scene_frame_indices={'a': (1,)})


def test_patch_policies_search_candidates_without_a_shared_camera_gate() -> None:
    from src.attacks import enumerate_patch_candidates, select_patch_masks
    from src.configs import PatchPlacementConfig
    from src.utils.data import CAMERA_CHANNELS

    targets, decoded, cameras, intrinsic = _patch_inputs()
    mapping = {'a': 'instance-a', 'b': 'instance-b'}
    config = PatchPlacementConfig(objective='orientation')
    # First token a supports front only; later token b also supports other views.
    cameras[1:, 0, 3] = 4.
    candidates = enumerate_patch_candidates(targets, decoded, cameras, intrinsic, (80, 100), mapping, config)
    assert [item['target']['annotation_token'] for item in candidates] == ['a', 'b']
    assert all(set(item['placements']) == set(CAMERA_CHANNELS) and 'mask' not in item for item in candidates)
    front = select_patch_masks(candidates, config, (80, 100), cameras.device, 'front')
    paired = select_patch_masks(candidates, config, (80, 100), cameras.device, 'paired')
    legacy = select_patch_masks(candidates, config, (80, 100), cameras.device, 'legacy_paired')
    assert front['status'] == paired['status'] == 'eligible'
    assert front['target']['annotation_token'] == 'a'
    assert paired['target']['annotation_token'] == 'b'
    assert legacy['status'] == 'no_multiview_support' and not legacy['arms']
    assert not front['arms']['front']['mask'][:, 1:].any()
    assert paired['arms']['front']['target'] == paired['arms']['joint']['target'] == paired['target']
    assert torch.equal(paired['arms']['front']['mask'][:, 0], paired['arms']['joint']['mask'][:, 0])
    assert paired['arms']['joint']['mask'][:, 1:].any()
    reordered = select_patch_masks(list(reversed(candidates)), config, (80, 100), cameras.device, 'paired')
    assert reordered['target'] == paired['target']
    assert torch.equal(reordered['arms']['joint']['mask'], paired['arms']['joint']['mask'])

    # Valid support outside CAM_FRONT still permits the all-camera experiment.
    cameras[0, 0, 3] = 20.
    candidates = enumerate_patch_candidates(targets, decoded, cameras, intrinsic, (80, 100), mapping, config)
    all_views = select_patch_masks(candidates, config, (80, 100), cameras.device, 'all_cameras')
    assert all_views['status'] == 'eligible'
    assert all_views['target']['annotation_token'] == 'b'
    assert not all_views['arms']['all_cameras']['mask'][:, 0].any()
    assert all_views['arms']['all_cameras']['mask'][:, 1:].any()
    assert select_patch_masks(candidates, config, (80, 100), cameras.device, 'front')['status'] == 'no_camera_support'
    assert select_patch_masks([], config, (80, 100), cameras.device, 'front')['status'] == 'no_clean_match'

    # An intersecting projected box can still have an empty centered patch.
    cameras[:, 0, 3] = 4.
    candidates = enumerate_patch_candidates(targets, decoded, cameras, intrinsic, (80, 100), mapping, config)
    empty = select_patch_masks(candidates[:1], config, (80, 100), cameras.device, 'all_cameras')
    assert empty['status'] == 'empty_patch_support' and not empty['arms']


def test_paired_patch_geometry_keeps_front_target_in_joint_views() -> None:
    from src.attacks import build_patch_masks
    from src.configs import PatchPlacementConfig
    from src.utils.data import CAMERA_CHANNELS

    targets, decoded, cameras, intrinsic = _patch_inputs()
    # Token a sorts first but lies outside CAM_FRONT; token b is front-eligible.
    targets['boxes'][1, 0] = 20.
    decoded['boxes'] = targets['boxes'].clone()
    cameras[1:, 0, 3] = -15.
    mapping = {'a': 'instance-a', 'b': 'instance-b'}
    front = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), mapping, PatchPlacementConfig())
    unrestricted = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), mapping, PatchPlacementConfig(cameras=CAMERA_CHANNELS))
    assert front['target']['annotation_token'] == 'b'
    assert unrestricted['target']['annotation_token'] == 'a'
    joint = build_patch_masks(
        targets,
        decoded,
        cameras,
        intrinsic,
        (80, 100),
        mapping,
        PatchPlacementConfig(cameras=CAMERA_CHANNELS),
        target_index=front['target']['target_index']
    )
    assert joint['target'] == front['target']
    assert torch.equal(joint['mask'][:, 0], front['mask'][:, 0])

    # Removing the higher-scored query changes greedy matching for its neighbor.
    targets, decoded, cameras, intrinsic = _patch_inputs()
    targets['boxes'][1, 0] = 1.5
    decoded['boxes'][1, 0] = 0.5
    front = build_patch_masks(targets, decoded, cameras, intrinsic, (80, 100), mapping, PatchPlacementConfig())
    assert front['target']['target_index'] == 1
    chosen = decoded['query_indices'] == front['target']['query_index']
    filtered = {key: value[chosen] for key, value in decoded.items()}
    rematched = build_patch_masks(targets, filtered, cameras, intrinsic, (80, 100), mapping, PatchPlacementConfig())
    assert rematched['target']['target_index'] == 0
    joint = build_patch_masks(
        targets,
        decoded,
        cameras,
        intrinsic,
        (80, 100),
        mapping,
        PatchPlacementConfig(cameras=CAMERA_CHANNELS),
        target_index=front['target']['target_index']
    )
    assert joint['target'] == front['target']


def test_patch_controls_share_support_rng_and_optimizer_initialization() -> None:
    from src.attacks import build_patch_controls, optimize_patch

    rgb = torch.full((1, 6, 3, 4, 5), 0.4, requires_grad=True)
    mask = torch.zeros(1, 6, 1, 4, 5, dtype=torch.bool)
    mask[:, 0, :, 1:3, 1:4] = True
    joint = mask.clone()
    joint[:, 1, :, :2, :3] = True
    before = torch.random.get_rng_state().clone()
    controls = build_patch_controls(rgb, mask, seed=7, constant_color=(0.1, 0.5, 0.9))
    joint_controls = build_patch_controls(rgb, joint, seed=7, constant_color=(0.1, 0.5, 0.9))
    support = mask.expand_as(rgb)
    color = rgb.new_tensor([0.1, 0.5, 0.9]).view(1, 1, 3, 1, 1).expand_as(rgb)
    for name, value in controls.items():
        assert torch.equal(value[~support], rgb[~support])
        assert torch.equal(value[support], joint_controls[name][support])
        assert not value.requires_grad
        assert 0 <= value.min() <= value.max() <= 1

    assert torch.equal(controls['constant_color'][support], color[support])
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(rgb, torch.full_like(rgb, 0.4))
    seen = []

    def objective(value: Tensor) -> Tensor:
        seen.append(value.detach().clone())
        return value[support].sum()

    result = optimize_patch(rgb, mask, objective, iterations=1, seed=7)
    assert torch.equal(seen[1], controls['random_texture'])
    assert result.best_objective >= float(controls['random_texture'][support].sum())
    with pytest.raises(ValueError, match='mask'):
        build_patch_controls(rgb, mask.float())
    with pytest.raises(ValueError, match='color'):
        build_patch_controls(rgb, mask, constant_color=(0.5, float('nan'), 0.5))


def test_patch_diagnostic_compares_and_replays_equal_mask_controls(
    tmp_path: Path,
    sample_factory: Callable,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import numpy as np

    from src.configs import LossConfig, PatchDiagnosticConfig, RobustnessEvaluationConfig
    from src.engine import (
        recover_patch_calibration_jobs,
        run_patch_calibration,
        run_patch_diagnostic,
        summarize_patch_calibrations,
        summarize_patch_records,
        verify_patch_calibration_job
    )
    from src.utils.data import artifact_sha256

    support_mode = 'all'

    def factory(history: int, count: int) -> Dict:
        sample = sample_factory(history, count)
        sample['camera_extrinsics']['translation'][..., 2] = -10
        if support_mode == 'front':
            sample['camera_extrinsics']['translation'][..., 1:, 0] = 100
        elif support_mode == 'non_front':
            sample['camera_extrinsics']['translation'][..., 0, 0] = 100

        # Separate the capture ego pose from the fixture's shared camera dictionary.
        sample['camera_ego_poses'] = {
            'translation': torch.zeros_like(sample['camera_extrinsics']['translation']),
            'rotation_wxyz': sample['camera_extrinsics']['rotation_wxyz'].clone()
        }
        return sample

    dataset = _CorpusDataset(factory, tmp_path)
    model = _TemporalProbe().eval()
    gradient_policies = []

    def capture(module: torch.nn.Module, args: Tuple, kwargs: Dict) -> None:
        if kwargs['images'].requires_grad:
            gradient_policies.append(kwargs['detach_decoder_references'])

    model.register_forward_pre_hook(capture, with_kwargs=True)

    def decode(output: Dict[str, Tensor]) -> List[Dict[str, Tensor]]:
        return [{
            'boxes': torch.tensor([[10., 2., 0., 2., 4., 1.5, 0.]]),
            'labels': torch.tensor([0]),
            'scores': torch.tensor([0.9]),
            'query_indices': torch.tensor([0])
        }]

    model.detection_head = SimpleNamespace(decode=decode)
    data = DataConfig(history_frames=0, image_size=(2, 3), mean=(0, 0, 0), std=(1, 1, 1))
    inference = SimpleNamespace(model=model, dataset=dataset, data_config=data)
    source = {
        'checkpoint_path': 'synthetic.pt',
        'checkpoint_sha256': 'a' * 64,
        'contract': {'loss': asdict(LossConfig()), 'val_dataset': {'sample_tokens': dataset.sample_tokens}}
    }
    partition = {'development_scenes': [{'name': 'a', 'token': 'a'}]}
    monkeypatch.setattr('src.engine.patch_evaluation.load_adversarial_experiment', lambda *args: (source, partition))
    monkeypatch.setattr('src.engine.adversarial.load_bevformer_inference', lambda *args, **kwargs: inference)
    monkeypatch.setattr('src.engine.patch_evaluation.build_patch_objective', lambda **kwargs: _CorpusObjective())
    monkeypatch.setattr(
        'src.engine.patch_evaluation.iter_metadata_records',
        lambda path: iter([{'token': '0', 'instance_token': 'instance'}])
    )
    config = PatchDiagnosticConfig(
        evaluation=RobustnessEvaluationConfig(
            subset='development',
            output_dir=str(tmp_path / 'outputs'),
            logging_dir=str(tmp_path / 'logs')
        ),
        scene='a',
        frame_index=1,
        iterations=1,
        artifact_dir=str(tmp_path / 'artifacts'),
        decoder_gradient_policy='full'
    )
    path = run_patch_diagnostic(config, 'controls')
    report = json.loads(path.read_text())
    assert report['status'] == 'complete'
    assert report['decoder_gradient_policy'] == 'full'
    assert gradient_policies and not any(gradient_policies)
    assert report['warmup_tokens'] == ['a0']
    assert len(report['arms']) == 18
    assert len(report['comparisons']) == 6
    textures = {}
    for name, comparison in report['comparisons'].items():
        assert comparison['optimized_minus_random'] >= -1e-6
        arrays = []
        for suffix in ('', '_random_texture', '_constant_color'):
            arm = report['arms'][name + suffix]
            assert arm['rgb_replay_exact'] and arm['prediction_replay_verified'] and arm['outside_mask_exact']
            with np.load(arm['artifact_path'], allow_pickle=False) as archive:
                arrays.append(archive['mask'].copy())
                if suffix == '_random_texture':
                    textures[name] = archive['texture'].copy()
                if suffix == '_constant_color':
                    assert np.all(archive['texture'] == 0.5)

        assert np.array_equal(arrays[0], arrays[1]) and np.array_equal(arrays[1], arrays[2])

    for arm in ('front', 'joint'):
        assert np.array_equal(textures[f'classification_{arm}'], textures[f'orientation_{arm}'])
        assert np.array_equal(textures[f'classification_{arm}'], textures[f'planar_center_{arm}'])

    from dataclasses import replace

    from src.engine import evaluate_patch_scenes

    partition['development_scenes'].append({'name': 'b', 'token': 'b'})
    dataset.annotations = {token: [{'token': '0', 'instance_token': 'instance'}] for token in dataset.sample_tokens}
    manifest = tmp_path / 'partition.json'
    manifest.write_text(json.dumps(partition))
    frozen = tmp_path / 'source.json'
    frozen.write_text(json.dumps(source))
    monkeypatch.setattr('src.engine.patch_evaluation.load_adversarial_experiment', lambda *args: (source, partition))
    monkeypatch.setattr('src.engine.adversarial.load_bevformer_inference', lambda *args, **kwargs: inference)
    get_sample = _CorpusDataset.__getitem__

    def get_with_empty_target(self: _CorpusDataset, index: int) -> Dict:
        sample = get_sample(self, index)
        if index == 5:
            sample['targets'] = {key: value[:0] for key, value in sample['targets'].items()}

        return sample

    monkeypatch.setattr(_CorpusDataset, '__getitem__', get_with_empty_target)
    multi = replace(
        config,
        evaluation=replace(config.evaluation, manifest_path=str(manifest), source_path=str(frozen)),
        scenes=('a', 'b'),
        frame_indices=(1, 2)
    )
    summary_path = evaluate_patch_scenes(multi, 'scenes')
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'complete'
    assert summary['coverage']['scheduled_frames'] == 4
    assert summary['coverage']['eligible_frames'] == 3
    assert summary['coverage']['no_eligible_front_target'] == 1
    assert summary['provenance']['sample_tokens'] == ['a1', 'a2', 'b1', 'b2']
    assert not summary['provenance']['complete_scenes']
    for arm in summary['arms'].values():
        assert arm['detection']['num_samples'] == 4
        assert arm['target_survival']['eligible_targets'] == 3
        assert arm['target_survival']['survivors'] == 3

    for reference in summary['frames']:
        frame = json.loads(Path(reference['path']).read_text())
        assert len(frame['warmup_tokens']) == frame['frame_index']
        if frame['status'] == 'complete':
            assert frame['arms']['classification_front']['clean_objective'] == 54 ** (frame['frame_index'] + 1)

    with pytest.raises(ValueError, match='development partition'):
        evaluate_patch_scenes(replace(multi, scenes=('held-out',)), 'forbidden')
    with pytest.raises(ValueError, match='out-of-range'):
        evaluate_patch_scenes(replace(multi, frame_indices=(100,)), 'outside')

    assert not (tmp_path / 'outputs' / 'forbidden').exists()
    assert not (tmp_path / 'outputs' / 'outside').exists()

    complete_path = evaluate_patch_scenes(replace(multi, frame_indices=None), 'complete-scenes')
    complete = json.loads(complete_path.read_text())
    assert complete['provenance']['complete_scenes']
    assert complete['provenance']['sample_tokens'] == dataset.sample_tokens
    assert complete['coverage']['scheduled_frames'] == 6
    assert complete['coverage']['eligible_frames'] == 5
    per_scene_path = evaluate_patch_scenes(
        replace(multi, frame_indices=None, scene_frame_indices={'a': (1,), 'b': (2,)}),
        'per-scene',
        eligibility_only=True
    )
    per_scene = json.loads(per_scene_path.read_text())
    assert per_scene['provenance']['sample_tokens'] == ['a1', 'b2']
    assert not per_scene['provenance']['complete_scenes']
    assert per_scene['coverage']['eligible_frames'] == 1

    with patch('src.engine.patch_evaluation.optimize_patch', side_effect=AssertionError("Survey must not optimize")):
        survey_path = evaluate_patch_scenes(
            replace(multi, frame_indices=None),
            'eligibility',
            eligibility_only=True
        )

    survey = json.loads(survey_path.read_text())
    assert survey['coverage']['scheduled_frames'] == 6
    assert survey['coverage']['eligible_frames'] == 5
    assert survey['coverage']['no_eligible_front_target'] == 1
    assert 'arms' not in survey
    assert sum(survey['scenes']['a'].values()) == 3
    assert not (tmp_path / 'artifacts' / 'eligibility').exists()
    assert (survey_path.parent / 'summary.csv').read_text().splitlines()[0].startswith('scene,eligible,')
    coverage = survey['policy_coverage']
    assert coverage['population_hierarchy_verified']
    for policy in ('front', 'all_cameras', 'paired', 'legacy_paired'):
        assert coverage['policies'][policy]['eligible_frames'] == 5
        assert coverage['policies'][policy]['selected_target_observations'] == 5
        assert coverage['policies'][policy]['rejection_reasons'] == {'no_clean_match': 1}

    for name in ('frames', 'targets', 'strata', 'areas'):
        assert (survey_path.parent / f'coverage_{name}.csv').exists()

    # The survey commits each clean candidate once; predictions match the attack
    # runner, whose trials are followed by a separate clean-state commit.
    for observed, expected in zip(survey['frames'], complete['frames']):
        observed_frame = json.loads(Path(observed['path']).read_text())
        expected_frame = json.loads(Path(expected['path']).read_text())
        assert observed_frame['clean_predictions'] == expected_frame['clean_predictions']

    verification_config = replace(
        multi,
        scenes=('a',),
        frame_indices=None,
        scene_frame_indices={'a': (1,)}
    )
    verified_path = evaluate_patch_scenes(verification_config, 'verify-job-attempt01')
    verified_report = json.loads(verified_path.read_text())
    reference = next(row for row in survey['frames'] if row['sample_token'] == 'a1')
    clean_frame = json.loads(Path(reference['path']).read_text())
    job = {
        'name': 'verify-job',
        'policy': multi.selection_policy,
        'scale': multi.scale,
        'iterations': multi.iterations,
        'samples': [{
            'scene': 'a', 'frame_index': 1, 'sample_token': 'a1',
            'target': clean_frame['target'], 'coverage_frame': reference
        }]
    }
    recovery_plan = {
        'base_config': asdict(multi),
        'roots': {'output': str(tmp_path / 'outputs'), 'logs': str(tmp_path / 'logs'), 'artifacts': str(tmp_path / 'artifacts')},
        'jobs': [job],
        'code_sha256': {},
        'coverage': {'path': str(survey_path), 'sha256': artifact_sha256(survey_path)},
        'previous_decision': {'path': str(frozen), 'sha256': artifact_sha256(frozen)},
        **{key: verified_report['provenance'][key] for key in ('checkpoint_sha256', 'source_sha256', 'partition_sha256')}
    }
    assert verify_patch_calibration_job(verified_path, job, recovery_plan) == verified_report
    plan_path = tmp_path / 'recovery-plan.json'
    plan_path.write_text(json.dumps(recovery_plan))
    job_status = tmp_path / 'logs/jobs/verify-job.json'
    job_status.parent.mkdir()
    failed = {'status': 'failed', 'attempt': 1, 'error': 'Old verification failure'}
    job_status.write_text(json.dumps(failed))
    original = verified_path.read_text()
    verified_report['arms']['clean']['detection']['mAP'] += 0.01
    verified_path.write_text(json.dumps(verified_report))
    with pytest.raises(ValueError, match='pooled metrics'):
        recover_patch_calibration_jobs(plan_path)

    assert json.loads(job_status.read_text()) == failed
    verified_path.write_text(original)
    assert recover_patch_calibration_jobs(plan_path) == ['verify-job']
    recovered = json.loads(job_status.read_text())
    assert recovered['status'] == 'complete' and recovered['attempt'] == 1
    assert recovered['previous_status'] == failed
    assert recover_patch_calibration_jobs(plan_path) == []
    assert verified_path.read_text() == original

    continuation = json.loads(plan_path.read_text())
    continuation['continuation_of'] = {'path': str(plan_path), 'sha256': artifact_sha256(plan_path)}
    continuation['jobs'][0]['iterations'] += 1
    continuation_path = tmp_path / 'changed-plan.json'
    continuation_path.write_text(json.dumps(continuation))
    with pytest.raises(ValueError, match='preserve the frozen experimental plan'):
        recover_patch_calibration_jobs(continuation_path)

    with patch('torch.cuda.is_available', return_value=False):
        with pytest.raises(RuntimeError, match='CUDA devices are unavailable'):
            run_patch_calibration(plan_path, ['cuda:1'])

    assert not (tmp_path / 'logs/status.json').exists()
    assert json.loads(job_status.read_text()) == recovered

    repeated_path = evaluate_patch_scenes(replace(multi, iterations=2), 'longer')
    comparison = summarize_patch_calibrations([summary_path, repeated_path])
    assert comparison['paired_inputs_masks_and_controls_verified']
    assert comparison['variants']['longer']['coverage']['eligible_frames'] == 3

    policy_reports = {}
    for policy, arm_count in (('front', 9), ('all_cameras', 9), ('paired', 18)):
        policy_path = evaluate_patch_scenes(replace(multi, selection_policy=policy), policy)
        policy_report = json.loads(policy_path.read_text())
        policy_reports[policy] = policy_path
        assert policy_report['selection_policy'] == policy
        assert policy_report['coverage']['eligible_frames'] == 3
        assert policy_report['coverage']['no_clean_match'] == 1
        assert len(policy_report['arms']) == arm_count + 1
        frame = json.loads(Path(policy_report['frames'][0]['path']).read_text())
        assert frame['selection_policy'] == policy
        assert frame['candidate_counts']['clean_matches'] == 1
        assert len(frame['candidates'][0]['placements']) == 6
        assert frame['eligibility_reason'] == 'eligible'
        assert all(arm['rgb_replay_exact'] and arm['prediction_replay_verified'] for arm in frame['arms'].values())

    first = json.loads(Path(summary['frames'][0]['path']).read_text())
    incompatible = {**first, 'sample_token': 'different', 'selection_policy': 'paired'}
    with pytest.raises(ValueError, match='one recognized selection policy'):
        summarize_patch_records([first, incompatible])
    with pytest.raises(ValueError, match='source, schedule'):
        summarize_patch_calibrations([policy_reports['front'], policy_reports['all_cameras']])

    # Exercise the real corpus scheduler on tiny CPU scenes, including recovery
    # after interruption, artifact rejection, and both metric denominators.
    from queue import Queue

    from src.engine import prepare_patch_corpus, run_patch_corpus

    calibration_path = tmp_path / 'corpus-calibration-plan.json'
    calibration_path.write_text(json.dumps({
        'base_config': asdict(multi),
        'source_sha256': artifact_sha256(frozen),
        'partition_sha256': artifact_sha256(manifest)
    }))
    decision_path = tmp_path / 'corpus-decision.json'
    decision_path.write_text(json.dumps({
        'status': 'confirmed',
        'strength_checks': {'fixture': {'passed': True}},
        'checkpoint_sha256': source['checkpoint_sha256'],
        'selected_scale': multi.scale,
        'selected_optimization': {
            'iterations': multi.iterations, 'step_size': multi.step_size, 'restarts': multi.restarts
        },
        'plan': {'path': str(calibration_path), 'sha256': artifact_sha256(calibration_path)},
        'reports': {
            f'calibration-{policy}-s20-i80': {'path': str(path), 'sha256': artifact_sha256(path)}
            for policy, path in policy_reports.items()
        }
    }))
    monkeypatch.setattr('src.engine.patch_corpus.load_adversarial_experiment', lambda *args: (source, partition))
    corpus_plan_path = prepare_patch_corpus(multi, decision_path, survey_path, 'corpus')
    corpus_plan = json.loads(corpus_plan_path.read_text())
    with pytest.raises(ValueError, match='gradient policy differs'):
        prepare_patch_corpus(
            replace(multi, decoder_gradient_policy='detached'),
            decision_path,
            survey_path,
            'invalid-gradient-policy'
        )

    assert len(corpus_plan['jobs']) == 6
    assert corpus_plan['unique_frames'] == 6
    assert sum(job['expected_eligible'] for job in corpus_plan['jobs']) == 15
    with pytest.raises(ValueError, match='optimization differs'):
        prepare_patch_corpus(replace(multi, iterations=7), decision_path, survey_path, 'invalid-preset')

    class InlineQueue(Queue):
        def cancel_join_thread(self) -> None:
            pass

        def close(self) -> None:
            pass

    class InlineProcess:
        pid = 12345
        exitcode = None

        def __init__(self, target: Callable, args: Tuple) -> None:
            self.target, self.args = target, args

        def start(self) -> None:
            self.target(*self.args)
            self.exitcode = 0

        def is_alive(self) -> bool:
            return False

        def join(self) -> None:
            pass

    def cpu_scene(config: PatchDiagnosticConfig, run_name: str, objectives: Sequence[str]) -> Path:
        return evaluate_patch_scenes(
            config=replace(config, evaluation=replace(config.evaluation, device='cpu')),
            run_name=run_name,
            objectives=objectives
        )

    context = SimpleNamespace(Queue=InlineQueue, Process=InlineProcess)
    with (
        patch('torch.cuda.is_available', return_value=True),
        patch('torch.cuda.device_count', return_value=1),
        patch('src.engine.patch_corpus.multiprocessing.get_context', return_value=context)
    ):
        with patch('src.engine.patch_corpus.evaluate_patch_scenes', side_effect=RuntimeError("Interrupted fixture")):
            with pytest.raises(RuntimeError, match='Interrupted fixture'):
                run_patch_corpus(corpus_plan_path, ['cuda:0'])

        states = Path(corpus_plan['roots']['logs']) / 'jobs'
        failed_path = next(states.glob('*.json'))
        assert json.loads(failed_path.read_text())['attempt'] == 1
        with patch('src.engine.patch_corpus.evaluate_patch_scenes', side_effect=cpu_scene):
            corpus_result = run_patch_corpus(corpus_plan_path, ['cuda:0'])

        recovered = json.loads(failed_path.read_text())
        assert recovered['attempt'] == 2 and recovered['previous_status']['status'] == 'failed'
        result = json.loads(corpus_result.read_text())
        for policy, reference in result['policies'].items():
            summary = json.loads(Path(reference['path']).read_text())
            assert summary['denominators'] == {'scheduled_frames': 6, 'eligible_frames': 5}
            expected_count = 13 if policy == 'paired' else 7
            for population, count in (('whole_schedule', 6), ('eligible_population', 5)):
                assert len(summary[population]['arms']) == expected_count
                assert all(arm['detection']['num_samples'] == count for arm in summary[population]['arms'].values())
                assert not any(name.startswith('classification') for name in summary[population]['arms'])

        # Recover a final report whose status write was interrupted without rerunning.
        recovered['status'] = 'failed'
        failed_path.write_text(json.dumps(recovered))
        with patch('src.engine.patch_corpus.evaluate_patch_scenes', side_effect=AssertionError("Must reuse scenes")):
            assert run_patch_corpus(corpus_plan_path, ['cuda:0']) == corpus_result

        assert json.loads(failed_path.read_text())['attempt'] == 2
        report = json.loads(Path(recovered['report']['path']).read_text())
        frame = json.loads(Path(report['frames'][0]['path']).read_text())
        artifact = Path(next(iter(frame['arms'].values()))['artifact_path'])
        artifact.write_bytes(artifact.read_bytes() + b'changed')
        with pytest.raises(ValueError, match='artifact hash mismatch'):
            run_patch_corpus(corpus_plan_path, ['cuda:0'])

    longer_front = evaluate_patch_scenes(replace(multi, selection_policy='front', iterations=2), 'front-longer')
    front_comparison = summarize_patch_calibrations([policy_reports['front'], longer_front])
    assert len(front_comparison['variants']['front']['paired_objective_comparisons']) == 3

    support_mode = 'front'
    front_only = run_patch_diagnostic(replace(config, selection_policy='front'), 'only-front-support')
    assert json.loads(front_only.read_text())['status'] == 'complete'
    paired_only = run_patch_diagnostic(replace(config, selection_policy='paired'), 'no-paired-support')
    rejected = json.loads(paired_only.read_text())
    assert rejected['status'] == 'no_multiview_support' and not rejected['arms']
    support_mode = 'non_front'
    non_front = run_patch_diagnostic(replace(config, selection_policy='all_cameras'), 'only-non-front-support')
    non_front_report = json.loads(non_front.read_text())
    assert non_front_report['status'] == 'complete'
    assert non_front_report['candidate_counts']['front_supported'] == 0
    with patch('src.engine.patch_evaluation.optimize_patch', side_effect=AssertionError("Survey must not optimize")):
        surveyed = evaluate_patch_scenes(replace(multi, selection_policy='front'), 'no-front-survey', eligibility_only=True)

    rejected_survey = json.loads(surveyed.read_text())
    assert rejected_survey['coverage']['no_camera_support'] == 3
    assert rejected_survey['coverage']['no_clean_match'] == 1
    assert rejected_survey['coverage']['eligible_frames'] == 0
    assert rejected_survey['policy_coverage']['policies']['all_cameras']['eligible_frames'] == 3
    assert rejected_survey['policy_coverage']['policies']['paired']['eligible_frames'] == 0
    support_mode = 'all'

    with pytest.raises(ValueError, match='source, schedule'):
        summarize_patch_calibrations([summary_path, complete_path])

    changed_frame = Path(json.loads(repeated_path.read_text())['frames'][0]['path'])
    changed_frame.write_text(changed_frame.read_text() + ' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        summarize_patch_calibrations([summary_path, repeated_path])

    assert all(arm['detection']['num_samples'] == 6 for arm in complete['arms'].values())


def test_patch_summary_keeps_ineligible_frames_and_counts_disappearances() -> None:
    from copy import deepcopy

    from src.engine import summarize_patch_records
    from src.utils import NuScenesDetectionMetrics

    target = {'boxes': [[0., 0., 0., 1., 1., 1., 0.]], 'labels': [0]}
    clean = {**target, 'scores': [0.9]}
    detected = {
        'num_targets': 1,
        'survivors': 1,
        'targets': [{
            'query_index': 0,
            'target_index': 0,
            'label': 0,
            'survived': True,
            'final_query_index': 0,
            'translation_error_m': 0.,
            'orientation_error_rad': 0.
        }]
    }
    disappeared = deepcopy(detected)
    disappeared['survivors'] = 0
    disappeared['targets'][0].update(
        survived=False,
        final_query_index=None,
        translation_error_m=None,
        orientation_error_rad=None
    )
    arms = {
        f'{objective}_{camera}{suffix}': {
            'status': 'improved' if not suffix else 'control',
            'predictions': {'boxes': [], 'labels': [], 'scores': []},
            'target_survival': disappeared
        }
        for objective in ('classification', 'planar_center', 'orientation')
        for camera in ('front', 'joint')
        for suffix in ('', '_random_texture', '_constant_color')
    }
    records = [
        {
            'sample_token': 'a',
            'status': 'complete',
            'targets': target,
            'clean_predictions': clean,
            'clean_target_survival': detected,
            'arms': arms
        },
        {
            'sample_token': 'b',
            'status': 'no_multiview_support',
            'targets': target,
            'clean_predictions': clean,
            'arms': {}
        }
    ]
    summary = summarize_patch_records(records)
    arm = summary['arms']['classification_front']
    assert arm['target_survival']['survival_rate'] == 0
    assert arm['target_survival']['disappeared'] == 1
    assert arm['target_survival']['mean_survivor_translation_error_m'] is None
    assert summary['coverage']['eligible_fraction'] == 0.5
    assert arm['detection']['num_samples'] == 2
    expected = NuScenesDetectionMetrics()
    tensor_target = {'boxes': torch.tensor(target['boxes']), 'labels': torch.tensor([0])}
    expected.update(
        ['a', 'b'],
        [
            {'boxes': torch.empty(0, 7), 'labels': torch.empty(0, dtype=torch.long), 'scores': torch.empty(0)},
            {**tensor_target, 'scores': torch.tensor([0.9])}
        ],
        [tensor_target, tensor_target]
    )
    assert arm['detection']['mAP'] == expected.compute()['mAP']
    assert arm['mAP_change_from_clean'] < 0
    with pytest.raises(ValueError, match='unique'):
        summarize_patch_records([records[0], records[0]])

    records[0]['status'] = 'failed'
    with pytest.raises(ValueError, match='Incomplete'):
        summarize_patch_records(records)


def test_patch_calibration_freezes_clean_strata_and_disjoint_confirmation(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.configs import PatchDiagnosticConfig
    from src.engine import prepare_patch_calibration
    from src.utils.data import artifact_sha256

    config = PatchDiagnosticConfig.load('configs/adversarial/patch.yaml')
    source, manifest = tmp_path / 'source.json', tmp_path / 'manifest.json'
    source.write_text('{}')
    manifest.write_text('{}')
    config = replace(
        config,
        evaluation=replace(
            config.evaluation,
            source_path=str(source),
            manifest_path=str(manifest),
            output_dir=str(tmp_path / 'outputs'),
            logging_dir=str(tmp_path / 'logs')
        ),
        artifact_dir=str(tmp_path / 'artifacts')
    )
    references, scenes = [], [f'scene-{index:04d}' for index in range(30)]
    for index, scene in enumerate(scenes):
        target = {'annotation_token': f'ann-{index}', 'target_index': 0, 'label': index % 3}
        placement = {'status': 'placed', 'pixel_area': 100 + index, 'clipped': index % 2 == 0}
        placements = {'CAM_FRONT': placement, 'CAM_FRONT_LEFT': placement}
        selected = {'status': 'eligible', 'target': target, 'placements': {
            'front': placements, 'joint': placements, 'all_cameras': placements
        }}
        frame = {
            'scene': scene,
            'frame_index': index % 5,
            'sample_token': f'sample-{index}',
            'targets': {'boxes': [[index + 1., 0., 0.]]},
            'candidates': [{'target': target, 'placements': placements}],
            'policy_selections': {policy: selected for policy in ('front', 'all_cameras', 'paired', 'legacy_paired')}
        }
        path = tmp_path / f'{scene}.json'
        path.write_text(json.dumps(frame))
        references.append({'path': str(path), 'sha256': artifact_sha256(path), 'sample_token': frame['sample_token']})

    census = {
        'status': 'complete',
        'provenance': {
            'eligibility_only': True,
            'complete_scenes': True,
            'checkpoint_sha256': 'checkpoint',
            'source_sha256': artifact_sha256(source),
            'partition_sha256': artifact_sha256(manifest),
            'sample_tokens': [row['sample_token'] for row in references],
            'config': {'scenes': scenes, 'scale': 0.2, 'match_distance': 2., 'near_depth': 0.1}
        },
        'frames': references
    }
    coverage = tmp_path / 'coverage.json'
    coverage.write_text(json.dumps(census))
    previous = tmp_path / 'previous.json'
    previous.write_text(json.dumps({
        'checkpoint_sha256': 'checkpoint',
        'selection': {'calibration_scenes': scenes[:4], 'confirmation_scenes': scenes[4:6]}
    }))
    first = prepare_patch_calibration(config, coverage, previous, 'first')
    second = prepare_patch_calibration(config, coverage, previous, 'second')
    plan = json.loads(first.read_text())
    assert plan['selections'] == json.loads(second.read_text())['selections']
    assert not set(plan['calibration_scene_pool']) & set(plan['confirmation_scene_pool'])
    assert not set(scenes[:6]) & set(plan['confirmation_scene_pool'])
    assert len(plan['jobs']) == 30
    for stages in plan['selections'].values():
        for stage, count in (('calibration', 8), ('confirmation', 4)):
            chosen = stages[stage]
            assert len(chosen) == len({row['scene'] for row in chosen}) == count
            assert len({row['target']['label'] for row in chosen}) == 3
            assert {row['scene'] for row in chosen} <= set(plan[f'{stage}_scene_pool'])

    Path(references[0]['path']).write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        prepare_patch_calibration(config, coverage, previous, 'corrupted')
