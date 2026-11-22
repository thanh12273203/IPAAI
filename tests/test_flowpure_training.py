import hashlib
import json
import subprocess
import sys
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Iterator, Tuple, Union

import numpy as np
import pytest
import yaml
from nuscenes.utils.splits import create_splits_scenes
from PIL import Image

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Subset

from src.configs import FlowPureExperiment, FlowPureTrainConfig
from src.engine import FlowPureTrainer, profile_flowpure
from src.engine.flowpure_evaluation import _load_purifier
from src.models import DDPMPlusPlus, FlowVelocityUNet
from src.utils.data import (
    CAMERA_CHANNELS,
    FlowPureDataset,
    ImagePreprocessor,
    artifact_sha256,
    build_experiment_partition
)


@pytest.fixture(autouse=True)
def cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def camera_root(tmp_path: Path) -> Path:
    metadata = tmp_path / 'v1.0-trainval'
    metadata.mkdir()
    splits = create_splits_scenes()
    names = splits['train'] + splits['val']
    tables = {key: [] for key in ('scene', 'sample', 'sensor', 'calibrated_sensor', 'sample_data', 'log')}
    tables['log'].append({'token': 'log', 'location': 'test-location'})
    for index, channel in enumerate(CAMERA_CHANNELS):
        tables['sensor'].append({'token': channel, 'channel': channel, 'modality': 'camera'})
        tables['calibrated_sensor'].append({'token': channel, 'sensor_token': channel})
        pixels = (np.arange(12 * 20 * 3).reshape(12, 20, 3) + 11 * index).astype(np.uint8)
        Image.fromarray(pixels).save(tmp_path / f'{channel}.png')

    for name in names:
        tables['scene'].append({
            'name': name,
            'token': name,
            'first_sample_token': f'{name}-0',
            'last_sample_token': f'{name}-1',
            'nbr_samples': 2,
            'log_token': 'log'
        })
        for index in range(2):
            token = f'{name}-{index}'
            tables['sample'].append({
                'token': token,
                'scene_token': name,
                'prev': '' if index == 0 else f'{name}-0',
                'next': '' if index == 1 else f'{name}-1',
                'timestamp': index + 1
            })
            for channel in CAMERA_CHANNELS:
                tables['sample_data'].append({
                    'token': f'{token}-{channel}',
                    'sample_token': token,
                    'calibrated_sensor_token': channel,
                    'filename': f'{channel}.png',
                    'is_key_frame': True
                })

    tables['sample_data'].append({
        'token': 'missing-sweep',
        'sample_token': f'{splits["train"][0]}-0',
        'filename': 'missing-sweep.jpg',
        'is_key_frame': False
    })
    for name, records in tables.items():
        (metadata / f'{name}.json').write_text(json.dumps(records), encoding='utf-8')

    (tmp_path / 'scenes.json').write_text(json.dumps({
        'dataset_version': 'v1.0-trainval',
        'development_scenes': [{'name': name, 'token': name} for name in splits['val'][:30]],
        'evaluation_scenes': [{'name': name, 'token': name} for name in splits['val'][30:]]
    }), encoding='utf-8')
    return tmp_path


def _datasets(root: Path, count: int = 13) -> Tuple[Subset, Subset]:
    train = FlowPureDataset(root, root / 'scenes.json', 'train', image_size=(9, 13))
    validation = FlowPureDataset(root, root / 'scenes.json', 'development', image_size=(9, 13))
    return Subset(train, range(count)), Subset(validation, range(5))


def _model(architecture: str = 'compact', dropout: float = 0.1) -> Union[DDPMPlusPlus, FlowVelocityUNet]:
    torch.manual_seed(71)
    if architecture == 'ddpmpp':
        return DDPMPlusPlus(
            width=8,
            channel_multipliers=(1, 2),
            blocks_per_scale=1,
            attention_levels=(1,),
            dropout=dropout
        )

    return FlowVelocityUNet(width=8, channel_multipliers=(1, 2), blocks_per_scale=1)


def _config(directory: Path) -> FlowPureTrainConfig:
    return FlowPureTrainConfig(
        batch_size=2,
        gradient_accumulation_steps=2,
        num_epochs=2,
        logging_dir=str(directory),
        progress_bar=False,
        checkpoint_steps=1,
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.8}}
    )


def test_image_only_population_resize_and_keyframe_failures(camera_root: Path) -> None:
    train, validation = _datasets(camera_root)
    assert len(train.dataset) == 700 * 2 * 6
    assert len(validation.dataset) == 30 * 2 * 6
    assert not {scene.token for scene in train.dataset.scenes}.intersection(
        scene.token for scene in validation.dataset.scenes
    )
    assert not (camera_root / 'v1.0-trainval/sample_annotation.json').exists()
    images, image_id = train[0]
    assert images.shape == (3, 9, 13)
    assert images.dtype == torch.float32
    assert image_id.endswith('CAM_FRONT')
    with Image.open(camera_root / 'CAM_FRONT.png') as image:
        native = torch.from_numpy(np.array(image)).permute(2, 0, 1)

    expected, _ = ImagePreprocessor((9, 13)).resize_rgb(native, torch.eye(3))
    assert torch.equal(images, expected)
    assert [identity.rsplit('-', 1)[1] for _, identity in train.dataset.records[:6]] == list(CAMERA_CHANNELS)
    (camera_root / 'CAM_FRONT.png').unlink()
    with pytest.raises(FileNotFoundError, match="Missing camera keyframe"):
        _datasets(camera_root)


def test_held_out_partition_and_scene_chain_are_enforced(camera_root: Path) -> None:
    path = camera_root / 'scenes.json'
    original = path.read_text()
    manifest = json.loads(original)
    manifest['development_scenes'][0] = manifest['evaluation_scenes'][0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="partition"):
        _datasets(camera_root)

    path.write_text(original)
    sample_path = camera_root / 'v1.0-trainval/sample.json'
    samples = json.loads(sample_path.read_text())
    samples[1]['prev'] = ''
    sample_path.write_text(json.dumps(samples))
    with pytest.raises(ValueError, match="sample chain"):
        _datasets(camera_root)


def test_fresh_partition_never_indexes_evaluation_images(camera_root: Path) -> None:
    partition = build_experiment_partition(camera_root)
    path = camera_root / 'partition.json'
    path.write_text(json.dumps(partition))
    evaluation = {scene['token'] for scene in partition['evaluation_scenes']}
    records_path = camera_root / 'v1.0-trainval/sample_data.json'
    records = json.loads(records_path.read_text())
    for record in records:
        if record['sample_token'].rsplit('-', 1)[0] in evaluation:
            record['filename'] = 'evaluation-images-not-installed.jpg'

    records_path.write_text(json.dumps(records))
    train = FlowPureDataset(camera_root, path, 'train', image_size=(9, 13))
    development = FlowPureDataset(camera_root, path, 'development', image_size=(9, 13))
    assert len(train) == 700 * 2 * 6
    assert len(development) == 50 * 2 * 6
    assert {scene.token for scene in development.scenes} == {
        scene['token'] for scene in partition['development_scenes']
    }
    assert not {scene.token for scene in train.scenes + development.scenes}.intersection(evaluation)
    with pytest.raises(ValueError, match='split'):
        FlowPureDataset(camera_root, path, 'evaluation')


def test_automatic_cosine_horizon_counts_partial_windows_and_resumes(camera_root: Path) -> None:
    train, validation = _datasets(camera_root, count=7)
    config = replace(
        _config(camera_root / 'automatic-cosine'),
        gradient_accumulation_steps=3,
        scheduler={'name': 'cosine_annealing_lr', 'kwargs': {'T_max': None, 'eta_min': 5e-5}},
        scheduler_interval='optimizer_step'
    )
    reference = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    assert reference.train_config.scheduler['kwargs']['T_max'] == 4
    reference.train()
    interrupted = FlowPureTrainer(
        _model(),
        train,
        validation,
        replace(config, max_optimizer_steps=1, logging_dir=str(camera_root / 'interrupted-cosine')),
        device='cpu'
    )
    interrupted.train()
    resumed = FlowPureTrainer(
        _model(),
        train,
        validation,
        replace(config, logging_dir=str(camera_root / 'interrupted-cosine')),
        device='cpu'
    )
    resumed.load_checkpoint(interrupted.checkpoint_path)
    resumed.train()
    assert reference.optimizer_step == resumed.optimizer_step == 4
    assert reference.scheduler.state_dict() == resumed.scheduler.state_dict()
    for name, value in reference.model_module.state_dict().items():
        assert torch.equal(value, resumed.model_module.state_dict()[name])


def test_sample_weighted_accumulation_matches_physical_batch(camera_root: Path) -> None:
    train, validation = _datasets(camera_root, count=7)
    config = replace(_config(camera_root / 'accumulated'), gradient_accumulation_steps=3, num_epochs=1)
    accumulated = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    physical = FlowPureTrainer(
        _model(),
        train,
        validation,
        replace(config, batch_size=6, gradient_accumulation_steps=1, logging_dir=str(camera_root / 'physical')),
        device='cpu'
    )
    accumulated.train()
    physical.train()
    assert accumulated.optimizer_step == physical.optimizer_step == 2
    assert accumulated.micro_step == 4
    assert any(
        not torch.equal(value, accumulated.model_module.state_dict()[name])
        for name, value in _model().state_dict().items()
    )
    for name, value in accumulated.model_module.state_dict().items():
        torch.testing.assert_close(value, physical.model_module.state_dict()[name], rtol=1e-5, atol=1e-6)

    assert accumulated.history['val_loss'] == pytest.approx(physical.history['val_loss'], rel=1e-6)


@pytest.mark.parametrize('stop', [2, 4])
@pytest.mark.parametrize('architecture', ['compact', 'ddpmpp'])
def test_resume_matches_uninterrupted_updates_and_scheduler(camera_root: Path, stop: int, architecture: str) -> None:
    train, validation = _datasets(camera_root)
    reference_config = _config(camera_root / 'reference')
    reference = FlowPureTrainer(_model(architecture), train, validation, reference_config, device='cpu')
    reference.train()
    config = replace(reference_config, logging_dir=str(camera_root / 'resumed'), max_optimizer_steps=stop)
    interrupted = FlowPureTrainer(_model(architecture), train, validation, config, device='cpu')
    interrupted.train()
    checkpoint = interrupted.checkpoint_path
    resumed = FlowPureTrainer(
        _model(architecture),
        train,
        validation,
        replace(config, max_optimizer_steps=None, num_workers=1),
        device='cpu'
    )
    resumed.load_checkpoint(checkpoint)
    resumed.train()
    assert resumed.optimizer_step == reference.optimizer_step == 8
    assert resumed.micro_step == reference.micro_step == 14
    assert resumed.history == reference.history
    assert resumed.best_model_score == min(resumed.history['val_loss'])
    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()
    for name, value in reference.model_module.state_dict().items():
        assert torch.equal(value, resumed.model_module.state_dict()[name])

    for left, right in zip(reference.optimizer.state.values(), resumed.optimizer.state.values()):
        for key in left:
            assert torch.equal(left[key], right[key])

    assert len(list(Path(resumed.checkpoints_dir).glob('*.pt'))) == 1
    assert len(list(Path(resumed.best_models_dir).glob('*.pt'))) == 1
    assert len(Path(resumed.logging_path).read_text().splitlines()) == 3
    wrong = FlowPureTrainer(_model(architecture), train, validation, replace(config, sigma_max=0.2), device='cpu')
    with pytest.raises(ValueError, match="settings"):
        wrong.load_checkpoint(checkpoint)

    resumed.load_best_model(resumed.best_model_path)
    with pytest.raises(RuntimeError, match="inference only"):
        resumed.save_checkpoint()


def test_validation_pairs_are_fixed_without_consuming_training_rng(camera_root: Path) -> None:
    train, validation = _datasets(camera_root)
    trainer = FlowPureTrainer(_model(), train, validation, _config(camera_root / 'fixed'), device='cpu')
    before = torch.get_rng_state().clone()
    first = trainer.evaluate()
    trainer._epoch = 6
    assert trainer.evaluate() == first
    assert torch.equal(before, torch.get_rng_state())
    assert trainer.model.training
    images, ids = next(iter(trainer.val_loader))
    batch_pair = trainer._pair(images, ids, validation=True)
    single_pairs = [trainer._pair(images[index:index + 1], ids[index:index + 1], validation=True) for index in range(2)]
    for index, batched in enumerate(batch_pair):
        assert torch.equal(batched, torch.cat([pair[index] for pair in single_pairs]))


def test_late_time_sampling_preserves_noise_and_uniform_validation(camera_root: Path) -> None:
    train, validation = _datasets(camera_root)
    config = replace(_config(camera_root / 'uniform'), seed=45)
    uniform = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    focused = FlowPureTrainer(
        _model(),
        train,
        validation,
        replace(config, logging_dir=str(camera_root / 'focused'), late_time_probability=0.5),
        device='cpu'
    )
    images = torch.full((2048, 3, 2, 2), 0.5)
    ids = [f'image-{index}' for index in range(len(images))]
    before = torch.get_rng_state().clone()
    original = uniform._pair(images, ids)
    mixed = focused._pair(images, ids)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(original[2], mixed[2])
    assert ((mixed[0] >= 0) & (mixed[0] < 1)).all()
    assert float((original[0] >= 5 / 6).float().mean()) == pytest.approx(1 / 6, abs=0.04)
    assert float((mixed[0] >= 5 / 6).float().mean()) == pytest.approx(7 / 12, abs=0.04)
    for index in range(2):
        seed = int.from_bytes(hashlib.sha256(json.dumps([45, 0, ids[index]]).encode()).digest()[:8], 'little') % (2 ** 63)
        generator = torch.Generator().manual_seed(seed)
        assert original[0][index] == torch.rand((), generator=generator)
        expected_noise = torch.randn(images[index].shape, generator=generator)
        assert torch.equal(original[2][index], images[index] - (images[index] + 0.3 * expected_noise))
        single = focused._pair(images[index:index + 1], ids[index:index + 1])
        for batch, value in zip(mixed, single):
            assert torch.equal(batch[index:index + 1], value)

    for left, right in zip(uniform._pair(images, ids, True), focused._pair(images, ids, True)):
        assert torch.equal(left, right)

    assert uniform.evaluate() == focused.evaluate()
    assert uniform.validation_bins == focused.validation_bins
    bins = focused.validation_bins.values()
    assert sum(item['count'] for item in bins) == len(validation)
    weighted = sum(item['loss'] * item['count'] for item in bins if item['count']) / len(validation)
    assert weighted == pytest.approx(focused._validation_metrics['loss'], rel=1e-6)
    for changes in [{'late_time_probability': 1}, {'late_time_probability': float('nan')}, {'late_time_start': 0}]:
        with pytest.raises(ValueError, match='late_time'):
            replace(config, **changes)


def test_weight_initialization_and_mid_epoch_final_export(camera_root: Path) -> None:
    train, validation = _datasets(camera_root)
    source = FlowPureTrainer(
        _model(),
        train,
        validation,
        replace(_config(camera_root / 'parent'), max_optimizer_steps=1),
        device='cpu'
    )
    source.train()
    parent = source.export_final()
    parent_hash = artifact_sha256(parent)
    config = replace(
        _config(camera_root / 'child'),
        seed=45,
        optimizer={'name': 'adam', 'kwargs': {'lr': 5e-5}},
        scheduler=None,
        late_time_probability=0.5,
        max_optimizer_steps=2
    )
    child = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    name = child.run_name
    child.initialize_weights(parent)
    assert child.run_name == name and child.log_dir != source.log_dir
    assert child.optimizer_step == child.micro_step == 0
    assert not child.optimizer.state and child.optimizer.param_groups[0]['lr'] == 5e-5
    assert child._contract['initialization']['weights_sha256'] == parent_hash
    for key, value in source.model_module.state_dict().items():
        assert torch.equal(value, child.model_module.state_dict()[key])

    with pytest.raises(RuntimeError, match='completed training horizon'):
        child.export_final()

    child.train()
    final = child.export_final()
    report = json.loads((Path(child.log_dir) / name / 'final.json').read_text())
    assert report['status'] == 'complete' and report['optimizer_step'] == 2
    assert child._epoch == 0 and child._batch_offset > 0
    assert sum(row['count'] for row in report['time_bins'].values()) == len(validation)
    assert report['selection'] == 'fixed_terminal_update'
    assert not Path(child.best_model_path).exists()
    checkpoint = torch.load(child.checkpoint_path, weights_only=True)
    for key, value in torch.load(final, weights_only=True).items():
        assert torch.equal(value, checkpoint['model'][key])

    resumed = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    resumed.load_checkpoint(child.checkpoint_path)
    assert resumed._contract['initialization'] == child._contract['initialization']
    with pytest.raises(RuntimeError, match='fresh training run'):
        resumed.initialize_weights(parent)

    wrong = FlowPureTrainer(_model(), train, validation, replace(config, late_time_probability=0.), device='cpu')
    with pytest.raises(ValueError, match='settings differ'):
        wrong.load_checkpoint(child.checkpoint_path)

    assert artifact_sha256(parent) == parent_hash
    legacy = torch.load(source.checkpoint_path, weights_only=True)
    legacy['contract'].pop('initialization')
    for key in ['late_time_probability', 'late_time_start']:
        legacy['contract']['train'].pop(key)

    legacy_path = camera_root / 'legacy.pt'
    torch.save(legacy, legacy_path)
    restored = FlowPureTrainer(_model(), train, validation, source.train_config, device='cpu')
    restored.load_checkpoint(str(legacy_path))
    assert restored.optimizer_step == source.optimizer_step


def _distributed_worker(rank: int, directory: str, architecture: str) -> None:
    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group(
        'gloo',
        init_method=f'file://{root / "rendezvous"}',
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45)
    )
    try:
        train, validation = _datasets(root, count=12)
        config = replace(_config(root / 'distributed'), num_epochs=1, scheduler=None, late_time_probability=0.5)
        full = FlowPureTrainer(_model(architecture, dropout=0.), train, validation, config, device='cpu')
        full.train()
        stopped = FlowPureTrainer(
            _model(architecture, dropout=0.),
            train,
            validation,
            replace(config, max_optimizer_steps=1, logging_dir=str(root / 'distributed-resume')),
            device='cpu'
        )
        stopped.train()
        resumed = FlowPureTrainer(
            _model(architecture, dropout=0.),
            train,
            validation,
            replace(stopped.train_config, max_optimizer_steps=None),
            device='cpu'
        )
        resumed.load_checkpoint(stopped.checkpoint_path)
        resumed.train()
        resumed.export_final()
        assert resumed.history == full.history
        for name, value in full.model_module.state_dict().items():
            assert torch.equal(value, resumed.model_module.state_dict()[name])

        torch.save({
            'weights': full.model_module.state_dict(),
            'history': full.history,
            'time_bins': resumed.validation_bins,
            'step': full.optimizer_step,
            'run_name': full.run_name
        }, root / f'rank-{rank}.pt')
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('architecture', ['compact', 'ddpmpp'])
def test_ddp_accumulation_validation_and_resume(camera_root: Path, architecture: str) -> None:
    train, validation = _datasets(camera_root, count=12)
    config = replace(_config(camera_root / 'single'), num_epochs=1, batch_size=4, scheduler=None, late_time_probability=0.5)
    reference = FlowPureTrainer(_model(architecture, dropout=0.), train, validation, config, device='cpu')
    reference.train()
    context = mp.spawn(_distributed_worker, args=(str(camera_root), architecture), nprocs=2, join=False)
    deadline = time.monotonic() + 100
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("FlowPure distributed test exceeded its timeout.")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()

        for process in context.processes:
            process.join(timeout=10)

    primary = torch.load(camera_root / 'rank-0.pt', weights_only=True)
    secondary = torch.load(camera_root / 'rank-1.pt', weights_only=True)
    assert primary['run_name'] == secondary['run_name']
    assert primary['step'] == secondary['step'] == reference.optimizer_step == 2
    assert primary['history']['val_loss'] == pytest.approx(reference.history['val_loss'], rel=1e-5)
    assert sum(row['count'] for row in primary['time_bins'].values()) == len(validation)
    assert primary['time_bins'] == secondary['time_bins']
    for name, row in primary['time_bins'].items():
        assert row['count'] == reference.validation_bins[name]['count']
        assert row['loss'] == pytest.approx(reference.validation_bins[name]['loss'], rel=1e-5)

    for name, value in reference.model_module.state_dict().items():
        torch.testing.assert_close(value, primary['weights'][name], rtol=1e-4, atol=1e-6)
        assert torch.equal(primary['weights'][name], secondary['weights'][name])


def test_flowpure_yaml_and_cli_resolve_global_batch(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / 'configs/sanitization/flowpure.yaml'
    experiment = FlowPureExperiment.load(source)
    assert experiment.resolve_train(1).gradient_accumulation_steps == 16
    assert experiment.resolve_train(2).gradient_accumulation_steps == 8
    assert experiment.flow.sigma_max == 0.3
    assert experiment.flow.sigma == 0.025
    assert experiment.model.width == 64
    with pytest.raises(ValueError, match="divisible"):
        experiment.resolve_train(3)

    result = subprocess.run(
        [sys.executable, '-m', 'scripts.train_flowpure', '--check-config', '--num-processes', '2'],
        capture_output=True,
        text=True,
        timeout=30
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['train']['gradient_accumulation_steps'] == 8
    invalid = yaml.safe_load(source.read_text())
    invalid['train']['gradient_accumulation_steps'] = 7
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(invalid))
    with pytest.raises(ValueError, match="accumulation"):
        FlowPureExperiment.load(path)

    invalid['train'].pop('gradient_accumulation_steps')
    invalid['model']['typo'] = 2
    path.write_text(yaml.safe_dump(invalid))
    with pytest.raises(TypeError, match="typo"):
        FlowPureExperiment.load(path)


def test_profile_restores_updates_rng_and_failure_state(camera_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train, validation = _datasets(camera_root)
    validation = Subset(validation.dataset, range(6))
    config = replace(_config(camera_root / 'profile'), num_epochs=1)
    trainer = FlowPureTrainer(_model(), train, validation, config, device='cpu')
    before = {name: value.clone() for name, value in trainer.model_module.state_dict().items()}
    rng = torch.get_rng_state().clone()
    schedule = trainer.scheduler.state_dict().copy()
    report = profile_flowpure(
        trainer,
        warmup_updates=1,
        measured_updates=1,
        validation_batches=1,
        inference_repeats=1
    )
    assert report['updates_per_epoch'] == 4
    assert report['projected_updates'] == 4
    assert report['projected_validation_passes'] == 1
    assert report['estimated_total_hours'] > 0
    assert report['validation']['six_camera_inference']['mean_seconds'] > 0
    assert not list(Path(trainer.checkpoints_dir).glob('*.pt'))
    assert trainer.optimizer_step == trainer.micro_step == trainer._window_images == 0
    assert not trainer.optimizer.state
    assert trainer.scheduler.state_dict() == schedule
    assert torch.equal(torch.get_rng_state(), rng)
    for name, value in trainer.model_module.state_dict().items():
        assert torch.equal(before[name], value)

    update = trainer._apply_update

    def fail_after_update() -> None:
        update()
        if trainer.optimizer_step == 2:
            raise RuntimeError("Deliberate profile failure")

    monkeypatch.setattr(trainer, '_apply_update', fail_after_update)
    with pytest.raises(RuntimeError, match="Deliberate"):
        profile_flowpure(trainer, warmup_updates=1, measured_updates=1, validation_batches=1)

    assert trainer.optimizer_step == trainer._window_images == 0
    assert not trainer.optimizer.state
    assert trainer.scheduler.state_dict() == schedule
    assert torch.equal(torch.get_rng_state(), rng)
    for name, value in trainer.model_module.state_dict().items():
        assert torch.equal(before[name], value)


@pytest.mark.parametrize('architecture', ['compact', 'ddpmpp'])
def test_training_cli_profiles_trains_and_resumes(camera_root: Path, architecture: str) -> None:
    source = Path(__file__).resolve().parents[1] / 'configs/sanitization/flowpure.yaml'
    payload = yaml.safe_load(source.read_text())
    payload['experiment'].update(device='cpu', effective_batch_size=4)
    payload['data'].update(
        dataroot=str(camera_root),
        manifest_path=str(camera_root / 'scenes.json'),
        image_size=[9, 13]
    )
    payload['model'].update(width=8, channel_multipliers=[1, 2], blocks_per_scale=1)
    if architecture == 'ddpmpp':
        payload['model'].update(architecture='ddpmpp', attention_levels=[1], dropout=0.1)

    payload['train'].update(
        batch_size=2,
        num_workers=0,
        num_epochs=1,
        max_optimizer_steps=1,
        progress_bar=False,
        logging_dir=str(camera_root / 'cli-logs')
    )
    payload['evaluation']['output_dir'] = str(camera_root / 'cli-reports')
    config = camera_root / 'flowpure.yaml'
    config.write_text(yaml.safe_dump(payload))
    command = [sys.executable, '-m', 'scripts.train_flowpure', '--config', str(config)]
    result = subprocess.run(
        command + ['--benchmark-updates', '1', '--benchmark-validation-batches', '1'],
        capture_output=True,
        text=True,
        timeout=45
    )
    assert result.returncode == 0, result.stderr
    reports = list((camera_root / 'cli-reports').glob('*/runtime_estimate.json'))
    assert len(reports) == 1
    assert not list((camera_root / 'cli-logs').rglob('*.pt'))
    assert json.loads(reports[0].read_text())['effective_batch_size'] == 4
    result = subprocess.run(command + ['--train'], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    checkpoints = list((camera_root / 'cli-logs').glob('*/checkpoints/*.pt'))
    assert len(checkpoints) == 1
    payload['train']['max_optimizer_steps'] = 2
    config.write_text(yaml.safe_dump(payload))
    result = subprocess.run(
        command + ['--train', '--resume', str(checkpoints[0])],
        capture_output=True,
        text=True,
        timeout=45
    )
    assert result.returncode == 0, result.stderr
    checkpoint = torch.load(checkpoints[0], weights_only=True)
    assert checkpoint['optimizer_step'] == 2
    assert len(list((camera_root / 'cli-logs').glob('*/checkpoints/*.pt'))) == 1

    parent = next((camera_root / 'cli-logs').glob('*/final/*.pt'))
    experiment = FlowPureExperiment.load(config)
    snapshot = parent.parent.parent / parent.stem / 'training_experiment.json'
    if architecture == 'compact':
        legacy = json.loads(snapshot.read_text())
        for key in ['architecture', 'attention_levels', 'attention_chunk_size', 'dropout']:
            legacy['model'].pop(key)

        snapshot.write_text(json.dumps(legacy))

    purifier = _load_purifier(experiment, parent, torch.device('cpu'), str(camera_root / 'scenes.json'))
    assert isinstance(purifier.velocity_model, DDPMPlusPlus if architecture == 'ddpmpp' else FlowVelocityUNet)
    for key, value in torch.load(parent, weights_only=True).items():
        assert torch.equal(value, purifier.velocity_model.state_dict()[key])

    mismatch = replace(experiment, model=replace(experiment.model, width=16))
    with pytest.raises(ValueError, match='architecture differs'):
        _load_purifier(mismatch, parent, torch.device('cpu'), str(camera_root / 'scenes.json'))

    payload['train'].update(
        logging_dir=str(camera_root / 'cli-finetune'),
        late_time_probability=0.5,
        max_optimizer_steps=1
    )
    config.write_text(yaml.safe_dump(payload))
    result = subprocess.run(
        command + ['--train', '--init-weights', str(parent)],
        capture_output=True,
        text=True,
        timeout=45
    )
    assert result.returncode == 0, result.stderr
    final = next((camera_root / 'cli-finetune').glob('*/*/final.json'))
    initial = json.loads((final.parent / 'initial_validation.json').read_text())
    assert initial['validation']['loss'] > 0
    assert json.loads(final.read_text())['optimizer_step'] == 1
    contract = json.loads((final.parent / 'config.json').read_text())
    assert contract['initialization']['weights_sha256'] == artifact_sha256(parent)



