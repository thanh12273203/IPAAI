import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from src.configs import BEVFormerTrainConfig, DataConfig, ModelConfig
from src.engine import BEVFormerTrainer, Trainer
from src.models import BEVFormer
from src.utils import set_seed
from src.utils.data import CAMERA_CHANNELS


class TemporalSamples(Dataset):
    def __init__(self, count: int = 3, varied: bool = False) -> None:
        self.count = count
        self.varied = varied

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Dict[str, Any]:
        poses = {
            'translation': torch.zeros(2, 3),
            'rotation_wxyz': torch.tensor([1., 0., 0., 0.]).repeat(2, 1)
        }
        cameras = {
            'translation': torch.tensor([0., 0., -10.]).repeat(2, 6, 1),
            'rotation_wxyz': torch.tensor([1., 0., 0., 0.]).repeat(2, 6, 1)
        }
        return {
            'images': torch.ones(2, 6, 3, 32, 32) * (index + 1 if self.varied else 1),
            'camera_channels': CAMERA_CHANNELS,
            'history_valid_mask': torch.ones(1, dtype=torch.bool),
            'camera_intrinsics': torch.tensor([[20., 0., 16.], [0., 20., 16.], [0., 0., 1.]]).repeat(2, 6, 1, 1),
            'ego_poses': poses,
            'camera_extrinsics': cameras,
            'camera_ego_poses': {
                'translation': torch.zeros(2, 6, 3),
                'rotation_wxyz': torch.tensor([1., 0., 0., 0.]).repeat(2, 6, 1)
            },
            'sample_token': str(index),
            'scene_token': 'test-scene',
            'targets': {
                'centers_global': torch.tensor([[0., 0., 0.]]),
                'sizes_wlh': torch.tensor([[1., 1., 1.]]),
                'rotations_global_wxyz': torch.tensor([[1., 0., 0., 0.]]),
                'labels': torch.zeros(1, dtype=torch.int64),
                'annotation_tokens': [str(index)]
            }
        }


class ImageSamples(TemporalSamples):
    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = super().__getitem__(index)
        sample['images'] = torch.randn(2, 6, 3, 32, 32, generator=torch.Generator().manual_seed(index))
        return sample


class ScalarDetector(nn.Module):
    def __init__(self, dropout: float = 0.) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.dropout = nn.Dropout(dropout)
        self.config = ModelConfig()
        self.image_encoder = SimpleNamespace(backbone=SimpleNamespace(initialization={'source': 'test'}))
        self.detection_head = SimpleNamespace(decode=self.decode)

    def forward(self, images: Tensor, only_bev: bool = False, **kwargs: Any) -> Any:
        values = self.dropout(images[:, 0, 0, 0, 0]) * self.weight
        return {'value': values}, values.detach()

    def decode(self, outputs: Dict[str, Tensor]) -> Any:
        return [{
            'boxes': torch.tensor([[0., 0., 0., 1., 1., 1., 0.]]),
            'labels': torch.tensor([0]),
            'scores': torch.tensor([0.9])
        } for _ in outputs['value']]


class SquaredLoss(nn.Module):
    def forward(self, predictions: Dict[str, Tensor], targets: Any) -> Dict[str, Tensor]:
        loss = predictions['value'].square().mean()
        return {'loss': loss, 'loss_cls': loss, 'loss_bbox': loss * 0}


class AnalyticTrainer(BEVFormerTrainer):
    def _build_criterion(self, config: Dict) -> nn.Module:
        return SquaredLoss()


def _config(path: Path, **kwargs: Any) -> BEVFormerTrainConfig:
    return BEVFormerTrainConfig(
        logging_dir=str(path),
        precision='fp32',
        optimizer={'name': 'sgd', 'kwargs': {'lr': 0.1}},
        progress_bar=False,
        **kwargs
    )


def _trainer(path: Path, **kwargs: Any) -> AnalyticTrainer:
    return AnalyticTrainer(
        ScalarDetector(),
        TemporalSamples(),
        TemporalSamples(),
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=_config(path, **kwargs),
        device='cpu'
    )


def test_partial_accumulation_is_mean_not_underweighted(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, gradient_accumulation_steps=2)
    assert isinstance(trainer, Trainer)
    trainer.train()
    assert trainer.micro_step == 3 and trainer.optimizer_step == 2
    assert trainer.model_module.weight.item() == pytest.approx(0.64)
    assert not trainer.scaler.is_enabled()
    assert trainer.history['validation'][-1]['val_loss'] == pytest.approx(0.64 ** 2)
    assert (trainer.run_dir / 'validation_predictions.pt').exists()
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['epoch'] == 1 and checkpoint['batch_offset'] == 0
    assert checkpoint['micro_step'] == 3 and checkpoint['optimizer_step'] == 2


@pytest.mark.parametrize('interval,expected', [('optimizer_step', 4), ('epoch', 2), ('validation', 4)])
def test_scheduler_uses_optimizer_steps_with_accumulation(tmp_path: Path, interval: str, expected: int) -> None:
    trainer = _trainer(
        tmp_path,
        num_epochs=2,
        gradient_accumulation_steps=2,
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
        scheduler_interval=interval,
        eval_strategy='steps',
        eval_steps=1
    )
    trainer.train()
    assert trainer.micro_step == 6 and trainer.optimizer_step == 4
    assert trainer.scheduler.last_epoch == expected
    assert trainer.optimizer.param_groups[0]['lr'] == pytest.approx(0.1 * 0.9 ** expected)


def test_mid_epoch_resume_matches_uninterrupted_dropout_run(tmp_path: Path) -> None:
    data = DataConfig(history_frames=1, image_size=(32, 32))
    dataset = TemporalSamples(5, varied=True)
    config = _config(
        tmp_path,
        num_epochs=2,
        gradient_accumulation_steps=2,
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
        scheduler_interval='optimizer_step',
        eval_strategy='steps',
        eval_steps=1
    )
    set_seed(config.seed, deterministic=False)
    full = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device='cpu')
    full.train()
    set_seed(config.seed, deterministic=False)
    interrupted = AnalyticTrainer(
        ScalarDetector(0.25),
        dataset,
        dataset,
        data,
        config=replace(config, max_optimizer_steps=1),
        device='cpu'
    )
    interrupted.train()
    resumed = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device='cpu')
    resumed.load_checkpoint(interrupted.checkpoint_path)
    assert resumed._batch_offset == 2
    resumed.train()
    torch.testing.assert_close(resumed.model_module.weight, full.model_module.weight, rtol=0, atol=0)
    assert resumed.optimizer_step == full.optimizer_step == 6
    assert resumed.micro_step == full.micro_step == 10
    assert resumed.scheduler.state_dict() == full.scheduler.state_dict()
    assert resumed.history == full.history


def test_checkpoint_rejects_changed_accumulation(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_checkpoint(0)
    other = _trainer(tmp_path, gradient_accumulation_steps=2)
    with pytest.raises(ValueError, match='gradient_accumulation_steps'):
        other.load_checkpoint(trainer.checkpoint_path)


@pytest.mark.parametrize('device,precision', [('cpu', 'fp32'), ('cuda', 'fp16'), ('cuda', 'bf16')])
def test_actual_bevformer_training_and_evaluation(tmp_path: Path, device: str, precision: str) -> None:
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable.')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unavailable.')

    torch.manual_seed(5)
    model = BEVFormer(
        ModelConfig(
            model_dim=16,
            bev_shape=(4, 4),
            bev_range=(-4., -4., 4., 4.),
            num_object_queries=4,
            num_decoder_layers=1,
            ffn_dim=32,
            decoder_ffn_dim=32,
            encoder_dropout=0.,
            decoder_dropout=0.
        )
    )
    dataset = ImageSamples(2)
    config = replace(_config(tmp_path, gradient_accumulation_steps=2, save_fig=True), precision=precision)
    trainer = BEVFormerTrainer(
        model,
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32), center_range=(-4., -4., -5., 4., 4., 3.)),
        config=config,
        test_dataset=dataset,
        device=device
    )
    before = model.image_encoder.backbone.conv1.weight.detach().clone()
    trainer.train()
    assert trainer.optimizer_step == 1 and trainer.micro_step == 2
    assert not torch.equal(before, model.image_encoder.backbone.conv1.weight)
    assert model.image_encoder.backbone.bn1.num_batches_tracked.item() == 2
    result = trainer.evaluate()
    assert result['metrics']['NDS'] is None
    assert set(result['predictions']) == {'0', '1'}
    assert trainer.scaler.is_enabled() == (precision == 'fp16')
    assert torch.isfinite(torch.tensor(result['losses']['loss']))
    assert json.loads((trainer.run_dir / 'config.json').read_text())['train']['precision'] == precision
    assert (trainer.run_dir / 'validation_bev.png').exists()
    assert (trainer.run_dir / 'test_bev.png').exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
def test_fp16_overflow_skips_parameter_and_scheduler_updates(tmp_path: Path) -> None:
    dataset = TemporalSamples()
    trainer = AnalyticTrainer(
        ScalarDetector(),
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=replace(
            _config(
                tmp_path,
                scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
                scheduler_interval='optimizer_step'
            ),
            precision='fp16'
        ),
        device='cuda'
    )
    handle = trainer.model_module.weight.register_hook(lambda gradient: torch.full_like(gradient, float('inf')))
    try:
        trainer.train()
    finally:
        handle.remove()

    assert trainer.micro_step == 3 and trainer.optimizer_step == 0
    assert trainer.skipped_updates == 3
    assert trainer.scheduler.last_epoch == 0
    assert trainer.model_module.weight.item() == 1.
    assert trainer.scaler.get_scale() == 16.
    updates = [json.loads(line) for line in (trainer.run_dir / 'updates.jsonl').read_text().splitlines()]
    assert all(not row['updated'] and row['gradient_norm'] is None for row in updates)


@pytest.mark.parametrize('options', [
    {'epoch': 1},
    {'global_step': 1},
    {'epoch_progress': 0.5},
    {'epoch_state': {'count': 1, 'losses': {}}}
])
def test_checkpoint_rejects_ignored_compatibility_arguments(tmp_path: Path, options: Dict[str, Any]) -> None:
    trainer = _trainer(tmp_path)
    with pytest.raises(ValueError, match='internal state'):
        trainer.save_checkpoint(**options)

    trainer.save_checkpoint()
    trainer.save_checkpoint(epoch=0, global_step=0, epoch_progress=0., epoch_state={'count': 0, 'losses': {}})


def test_trainer_construction_does_not_reseed_global_rng(tmp_path: Path) -> None:
    from src.engine.bevformer_trainer import _rng_state, _restore_rng

    set_seed(19, deterministic=False)
    state = _rng_state()
    expected = torch.rand(4)
    _restore_rng(state)
    trainer = _trainer(tmp_path, seed=999)
    torch.testing.assert_close(torch.rand(4), expected, rtol=0, atol=0)
    assert not trainer._contract['rng_policy']['deterministic_algorithms']


def test_fixed_order_and_fp32_validation_policy(tmp_path: Path) -> None:
    trainer = _trainer(
        tmp_path,
        shuffle_train=False,
        validation_precision='fp32',
        validate_at_epoch_end=False,
        num_epochs=2,
        eval_strategy='steps',
        eval_steps=4,
        max_optimizer_steps=6
    )
    assert [batch['sample_tokens'][0] for batch in trainer.train_loader] == ['0', '1', '2']
    trainer.train()
    assert [row['step'] for row in trainer.history['validation']] == [4, 6]


class StochasticSamples(TemporalSamples):
    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = super().__getitem__(index)
        sample['images'] *= torch.rand(())
        return sample


def test_validation_does_not_consume_training_rng(tmp_path: Path) -> None:
    trainer = AnalyticTrainer(
        ScalarDetector(),
        TemporalSamples(),
        StochasticSamples(),
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=_config(tmp_path),
        device='cpu'
    )
    before = torch.get_rng_state().clone()
    trainer._run_validation_loop()
    assert torch.equal(before, torch.get_rng_state())


def test_resume_rejects_changed_rng_policy(tmp_path: Path) -> None:
    original = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        trainer = _trainer(tmp_path)
        trainer.save_checkpoint()
        torch.use_deterministic_algorithms(True)
        resumed = _trainer(tmp_path)
        with pytest.raises(ValueError, match='rng_policy'):
            resumed.load_checkpoint(trainer.checkpoint_path)
    finally:
        torch.use_deterministic_algorithms(original)


@pytest.mark.parametrize('mode', ['rebuild', 'saved_run'])
def test_overfit_resume_rebuilds_trainer_and_continues_next_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str
) -> None:
    from src.engine.overfit import restore_overfit_checkpoint, run_overfit, select_overfit_samples

    dataset = select_overfit_samples(TemporalSamples(varied=True), [0, 1, 2])

    def make_trainer() -> AnalyticTrainer:
        return AnalyticTrainer(
            ScalarDetector(dropout=0.2),
            dataset,
            dataset,
            DataConfig(history_frames=1, image_size=(32, 32)),
            config=_config(tmp_path, num_epochs=2, max_optimizer_steps=6, shuffle_train=False),
            device='cpu'
        )

    def measure(*args: Any) -> Dict[str, float]:
        return {'loss': 1., 'loss_cls': 1., 'loss_bbox': 1., 'matched_xy_error_m': 1., 'matched_recall_2m': 1., 'matched_class_accuracy': 1.}

    monkeypatch.setattr('src.engine.overfit.measure_overfit', measure)
    set_seed(42, deterministic=False)
    uninterrupted = make_trainer()
    uninterrupted.train()
    expected = uninterrupted.model_module.weight.detach().clone()
    set_seed(42, deterministic=False)
    trainer = make_trainer()
    if mode == 'rebuild':
        report = run_overfit(trainer, trainer.val_loader, tmp_path, resume_at=2, trainer_factory=make_trainer)
    else:
        trainer.train_config.max_optimizer_steps = 2
        run_overfit(trainer, trainer.val_loader, tmp_path)
        original_baseline = (tmp_path / 'initial.json').read_bytes()
        resumed = make_trainer()
        restore_overfit_checkpoint(resumed, trainer.checkpoint_path, tmp_path)
        report = run_overfit(resumed, resumed.val_loader, tmp_path)
        assert (tmp_path / 'initial.json').read_bytes() == original_baseline

    checkpoint = torch.load(report['checkpoint_path'], weights_only=True)
    torch.testing.assert_close(checkpoint['model_state_dict']['weight'], expected, atol=0, rtol=0)
    assert report['steps'] == 6 and report['micro_steps'] == 6
    verification = json.loads((tmp_path / 'resume_verification.json').read_text())
    assert verification['batch_offset'] == 2
    assert verification['next_sample_token'] == '2'
    assert verification['rng_equal']
    assert verification['continued_with_expected_frame']
    records = [json.loads(line) for line in (Path(report['trainer_run_dir']) / 'updates.jsonl').read_text().splitlines()]
    assert [record['sample_tokens'] for record in records] == [['0'], ['1'], ['2'], ['0'], ['1'], ['2']]
