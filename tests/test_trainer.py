import json
import subprocess
import sys
import time
from datetime import timedelta
import random
from collections import UserDict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.utils.data import (
    DataLoader,
    Dataset,
    RandomSampler,
    Sampler,
    SequentialSampler,
    TensorDataset
)

from src.configs import BEVFormerTrainConfig, DataConfig, LossConfig, ModelConfig, TrainConfig
from src.engine import BEVFormerTrainer, Trainer, run_overfit, select_overfit_samples
from src.engine.temporal import temporal_detection_forward
from src.loss import DetectionLoss
from src.models import BEVFormer
from src.optim import OPTIM_REGISTRY, SCHEDULER_REGISTRY
from src.utils import (
    CALLBACK_REGISTRY,
    build_train_config,
    get_callbacks_from_config,
    get_loss_from_config,
    get_optim_from_config,
    get_optim_wrapper_from_config,
    get_scheduler_from_config,
    set_seed
)
from src.utils.data import CAMERA_CHANNELS, move_batch_to_device
from src.contracts import BEVBatch


# Trainer

@pytest.mark.parametrize('component', ['loss', 'optimizer', 'optimizer_wrapper', 'scheduler', 'callbacks', 'train'])
def test_config_factories_reject_unknown_options(component: str) -> None:
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match=rf"{component}.*(weight_decya|reducton|gama|patence|num_epohs)"):
        if component == 'loss':
            get_loss_from_config({'name': 'mse', 'kwargs': {'reducton': 'sum'}}, {'mse': nn.MSELoss})
        elif component == 'optimizer':
            get_optim_from_config({'name': 'adamw', 'kwargs': {'weight_decya': 0.2}}, OPTIM_REGISTRY, model)
        elif component == 'optimizer_wrapper':
            get_optim_wrapper_from_config(
                {'name': 'wrapper', 'kwargs': {'weight_decya': 0.2}},
                {'wrapper': lambda optimizer: optimizer},
                optimizer
            )
        elif component == 'scheduler':
            get_scheduler_from_config(
                {'name': 'exponential_lr', 'kwargs': {'gamma': 0.9, 'gama': 0.5}},
                SCHEDULER_REGISTRY,
                optimizer
            )
        elif component == 'callbacks':
            get_callbacks_from_config([{'name': 'early_stopping', 'kwargs': {'patence': 2}}], CALLBACK_REGISTRY)
        else:
            build_train_config({'num_epohs': 2})


def test_config_factories_preserve_supported_options() -> None:
    class InheritedLoss(nn.MSELoss):
        pass

    def wrapper(optimizer: torch.optim.Optimizer, **kwargs: Any) -> torch.optim.Optimizer:
        return torch.optim.AdamW(optimizer.param_groups, **kwargs)

    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    config = {
        'name': 'adamw',
        'kwargs': {'lr': 0.02, 'betas': [0.8, 0.95], 'weight_decay': 0.2},
        'paramwise_lr': {'0': 0.1}
    }
    optimizer = get_optim_from_config(config, OPTIM_REGISTRY, model)
    assert [group['lr'] for group in optimizer.param_groups] == pytest.approx([0.02, 0.002])
    assert all(group['betas'] == (0.8, 0.95) and group['weight_decay'] == 0.2 for group in optimizer.param_groups)
    assert config['kwargs']['betas'] == [0.8, 0.95]
    wrapped = get_optim_wrapper_from_config(
        {'name': 'wrapper', 'kwargs': {'eps': 1e-6}},
        {'wrapper': wrapper},
        optimizer
    )
    assert wrapped.defaults['eps'] == 1e-6
    with pytest.raises(ValueError, match='optimizer_wrapper.*epz'):
        get_optim_wrapper_from_config({'name': 'wrapper', 'kwargs': {'epz': 1e-6}}, {'wrapper': wrapper}, optimizer)

    criterion = get_loss_from_config({'name': 'inherited', 'kwargs': {'reduction': 'sum'}}, {'inherited': InheritedLoss})
    assert criterion(torch.ones(2), torch.zeros(2)).item() == 2
    scheduler = get_scheduler_from_config(
        {'name': 'exponential_lr', 'kwargs': {'gamma': 0.5}},
        SCHEDULER_REGISTRY,
        optimizer
    )
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx([0.01, 0.001])
    callbacks = get_callbacks_from_config([{'name': 'early_stopping', 'kwargs': {'patience': 7}}], CALLBACK_REGISTRY)
    assert callbacks[0].patience == 7
    assert build_train_config({'num_epochs': 3}).num_epochs == 3

def _dataset() -> TensorDataset:
    features = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=torch.float32
    )
    labels = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    return TensorDataset(features, labels)


def _base_config(
    logging_dir: Path,
    scheduler_interval: str = 'validation'
) -> TrainConfig:
    return TrainConfig(
        batch_size=1,
        criterion={'name': 'cross_entropy_loss', 'kwargs': {}},
        optimizer={'name': 'sgd', 'kwargs': {'lr': 0.1}},
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
        scheduler_interval=scheduler_interval,
        num_epochs=2,
        logging_dir=str(logging_dir),
        progress_bar=False,
        save_best=False,
        save_ckpt=False
    )


class CustomLoaderTrainer(Trainer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.loader_calls = []
        super().__init__(*args, **kwargs)

    def _build_dataloader(self, dataset: Dataset, sampler: Optional[Sampler], shuffle: bool) -> DataLoader:
        self.loader_calls.append((dataset, sampler, shuffle))
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=shuffle and sampler is None,
            collate_fn=lambda samples: samples
        )


def test_base_trainer_keeps_tuple_batch_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = _dataset()
    trainer = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=_base_config(tmp_path)
    )

    history, _ = trainer.train()

    assert isinstance(trainer.train_loader.sampler, RandomSampler)
    assert isinstance(trainer.val_loader.sampler, SequentialSampler)
    assert trainer.train_loader.batch_size == 1
    assert trainer.train_loader.num_workers == 0
    assert not trainer.train_loader.pin_memory and not trainer.train_loader.drop_last
    assert not Path(trainer.outputs_dir).exists()
    assert history['scheduler_interval'] == 'validation'
    assert len(history['train_loss']) == 2
    assert len(history['val_loss']) == 2


def test_base_early_stopping_restores_only_after_checkpointing(tmp_path: Path) -> None:
    snapshots = []
    for restore in (False, True):
        config = replace(
            _base_config(tmp_path / str(restore)),
            optimizer={'name': 'adamw', 'kwargs': {'lr': 0.01}},
            callbacks=[{'name': 'early_stopping', 'kwargs': {
                'patience': 0,
                'min_delta': 1000.,
                'restore_best_weights': restore
            }}],
            num_epochs=3,
            eval_strategy='steps',
            eval_steps=1,
            save_ckpt=True
        )
        set_seed(42, deterministic=False)
        trainer = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config, device='cpu')
        trainer.train()
        snapshots.append(torch.load(trainer.checkpoint_path, weights_only=True))
        assert trainer.callbacks[0].should_stop
        if restore:
            for name, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, trainer.callbacks[0].best_weights[name], rtol=0, atol=0)

            with pytest.raises(RuntimeError, match='inference'):
                trainer.save_checkpoint(epoch=0)

            with pytest.raises(RuntimeError, match='inference'):
                trainer.train()

            trainer.load_checkpoint(trainer.checkpoint_path)
            trainer.save_checkpoint(epoch=0, global_step=2)

    for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict'):
        torch.testing.assert_close(snapshots[0][key], snapshots[1][key], rtol=0, atol=0)


def test_dataloader_hook_can_supply_custom_collate_function(tmp_path: Path) -> None:
    dataset = _dataset()
    trainer = CustomLoaderTrainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        test_dataset=dataset,
        config=_base_config(tmp_path)
    )

    assert [shuffle for _, _, shuffle in trainer.loader_calls] == [True, False, False]
    batch = next(iter(trainer.train_loader))
    assert isinstance(batch, list) and len(batch) == 1
    assert isinstance(batch[0], tuple) and batch[0][0].shape == (2,)


@pytest.mark.parametrize('pin_memory', [False, True])
def test_move_batch_to_device_recurses_without_moving_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pin_memory: bool
) -> None:
    dataset = _dataset()
    trainer = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=_base_config(tmp_path),
        pin_memory=pin_memory
    )
    batch = {
        'images': torch.zeros(1, 3),
        'targets': [{'labels': torch.tensor([1])}],
        'sample_tokens': ['sample-token'],
        'lidar_path': 'samples/LIDAR_TOP/example.bin'
    }

    transfers = []
    original_to = torch.Tensor.to

    def record_to(tensor: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        transfers.append(kwargs['non_blocking'])
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'to', record_to)
    moved = trainer._move_batch_to_device(UserDict(batch))
    assert isinstance(moved, UserDict)
    assert transfers == [pin_memory, pin_memory]
    transfers.clear()
    public_batch = move_batch_to_device(batch, trainer.device)
    assert type(public_batch) is dict
    assert transfers == [True, True]
    mapping = UserDict(batch)
    assert move_batch_to_device(mapping, trainer.device) is mapping

    assert moved['images'].device == trainer.device
    assert moved['targets'][0]['labels'].device == trainer.device
    assert moved['sample_tokens'] == ['sample-token']
    assert moved['lidar_path'] == 'samples/LIDAR_TOP/example.bin'


@pytest.mark.parametrize(
    'scheduler_interval,expected_last_epoch,eval_steps',
    [('optimizer_step', 8, 3), ('epoch', 2, 3), ('validation', 2, 0), ('validation', 4, 2)]
)
def test_scheduler_interval_controls_scheduler_cadence(
    tmp_path: Path,
    scheduler_interval: str,
    expected_last_epoch: int,
    eval_steps: int
) -> None:
    dataset = _dataset()
    config = _base_config(tmp_path, scheduler_interval=scheduler_interval)
    if eval_steps:
        config.eval_strategy = 'steps'
        config.eval_steps = eval_steps
        if scheduler_interval == 'validation':
            expected_last_epoch = 4

    trainer = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=config
    )

    trainer.train()

    assert trainer.scheduler.last_epoch == expected_last_epoch
    assert trainer.optimizer.param_groups[0]['lr'] == pytest.approx(0.1 * 0.9 ** expected_last_epoch)


def test_checkpoint_rejects_scheduler_interval_change(tmp_path: Path) -> None:
    dataset = _dataset()
    checkpoint_config = _base_config(tmp_path, scheduler_interval='optimizer_step')
    checkpoint_config.save_ckpt = True
    trainer = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=checkpoint_config
    )
    trainer.save_checkpoint(epoch=0, global_step=1)

    resumed = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=_base_config(tmp_path, scheduler_interval='epoch')
    )

    with pytest.raises(ValueError, match='scheduler_interval'):
        resumed.load_checkpoint(trainer.checkpoint_path)


class DeviceHookTrainer(Trainer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.batch_modes = []
        super().__init__(*args, **kwargs)

    def _move_batch_to_device(self, batch: Any) -> Any:
        self.batch_modes.append(self.model.training)
        return tuple(value.to(self.device) for value in batch)


def test_device_hook_runs_in_training_validation_and_testing(tmp_path: Path) -> None:
    dataset = _dataset()
    config = _base_config(tmp_path)
    config.num_epochs = 1
    config.eval_strategy = 'steps'
    config.eval_steps = 2
    model = nn.Linear(2, 2)
    trainer = DeviceHookTrainer(
        model,
        dataset,
        dataset,
        test_dataset=dataset,
        device=torch.device('cpu'),
        config=config
    )
    assert trainer.model_module is model
    trainer.train()
    assert trainer.batch_modes == [True] * 2 + [False] * 4 + [True] * 2 + [False] * 4
    trainer.batch_modes.clear()
    plot_calls = []
    trainer.evaluate('cross_entropy', plot=lambda targets, predictions, *, savefig: plot_calls.append(savefig))
    assert plot_calls == [None]
    assert trainer.batch_modes == [False] * 4


@pytest.mark.parametrize('interval', ['optimizer_step', 'epoch'])
def test_plateau_rejects_non_validation_interval(tmp_path: Path, interval: str) -> None:
    config = _base_config(tmp_path, scheduler_interval=interval)
    config.scheduler = {'name': 'reduce_lr_on_plateau', 'kwargs': {}}
    with pytest.raises(ValueError, match='requires.*validation'):
        Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config)


def test_plateau_uses_validation_loss_and_requires_metrics(tmp_path: Path) -> None:
    config = _base_config(tmp_path)
    config.scheduler = {'name': 'reduce_lr_on_plateau', 'kwargs': {'patience': 0, 'factor': 0.5}}
    trainer = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config)
    trainer._step_scheduler('optimizer_step')
    trainer._step_scheduler('epoch')
    assert trainer.scheduler.last_epoch == 0
    trainer._step_scheduler('validation', {'loss': 1.})
    trainer._step_scheduler('validation', {'loss': 2.})
    assert trainer.optimizer.param_groups[0]['lr'] == pytest.approx(0.05)
    with pytest.raises(ValueError, match='containing `loss`'):
        trainer._step_scheduler('validation')


def test_epoch_scheduler_is_saved_at_step_validation_boundary(tmp_path: Path) -> None:
    config = _base_config(tmp_path, scheduler_interval='epoch')
    config.num_epochs = 1
    config.save_ckpt = True
    config.eval_strategy = 'steps'
    config.eval_steps = 2
    trainer = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config)
    trainer.train()
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['global_step'] == 4
    assert checkpoint['scheduler_state_dict']['last_epoch'] == 1
    assert checkpoint['optimizer_state_dict']['param_groups'][0]['lr'] == pytest.approx(0.09)

    config.num_epochs = 2
    resumed = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config)
    resumed.load_checkpoint(trainer.checkpoint_path)
    resumed.train()
    assert resumed.scheduler.last_epoch == 2
    assert resumed.optimizer.param_groups[0]['lr'] == pytest.approx(0.081)
    assert resumed.history['step'] == [2, 4, 6, 8]


def test_validation_restores_mode_after_failure(tmp_path: Path) -> None:
    trainer = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=_base_config(tmp_path))

    def fail(outputs: object, targets: object) -> None:
        raise RuntimeError('Deliberate validation failure')

    trainer.criterion = fail
    trainer.model.train()
    with pytest.raises(RuntimeError, match='Deliberate validation failure'):
        trainer._run_validation_loop()

    assert trainer.model.training


@pytest.mark.parametrize('interrupt_batch', [1, 4])
def test_sigint_checkpoint_resumes_at_completed_batch(tmp_path: Path, interrupt_batch: int) -> None:
    import signal

    dataset = _dataset()
    config = _base_config(tmp_path)
    config.save_ckpt = True
    config.scheduler_interval = 'epoch'
    model = nn.Linear(2, 2)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    trainer = Trainer(model, dataset, dataset, config=config, device=torch.device('cpu'))
    trainer.train_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    original = model.forward
    calls = 0

    def forward(inputs: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        if calls == interrupt_batch:
            signal.raise_signal(signal.SIGINT)

        return original(inputs)

    model.forward = forward
    previous_handler = signal.getsignal(signal.SIGINT)
    trainer.train()
    assert signal.getsignal(signal.SIGINT) == previous_handler
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['global_step'] == interrupt_batch
    resumed = Trainer(nn.Linear(2, 2), dataset, dataset, config=config, device=torch.device('cpu'))
    resumed.train_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    resumed.load_checkpoint(trainer.checkpoint_path)
    resumed.train()
    reference_model = nn.Linear(2, 2)
    reference_model.load_state_dict(initial)
    reference = Trainer(reference_model, dataset, dataset, config=config, device=torch.device('cpu'))
    reference.train_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    reference.train()
    for actual, expected in zip(resumed.model.parameters(), reference.model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()


def test_one_progress_bar_spans_all_epochs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from unittest.mock import MagicMock

    module = importlib.import_module('src.engine.trainer')
    factory = MagicMock()
    monkeypatch.setattr(module, 'tqdm', factory)
    config = _base_config(tmp_path)
    config.progress_bar = True
    dataset = _dataset()
    trainer = Trainer(nn.Linear(2, 2), dataset, dataset, config=config, device=torch.device('cpu'))
    trainer.train()
    factory.assert_called_once()
    assert factory.call_args.kwargs['total'] == 8
    assert factory.call_args.kwargs['initial'] == 0
    assert factory.return_value.update.call_count == 8
    factory.return_value.close.assert_called_once()


# Temporal

def _batch() -> BEVBatch:
    transforms = torch.eye(4).repeat(1, 2, 6, 1, 1)
    transforms[..., 2, 3] = 10
    return {
        'images': torch.randn(1, 2, 6, 3, 64, 64, requires_grad=True),
        'camera_from_ego': transforms,
        'camera_intrinsics': torch.tensor([[20., 0., 32.], [0., 20., 32.], [0., 0., 1.]]).repeat(1, 2, 6, 1, 1),
        'ego_to_global': torch.eye(4).repeat(1, 2, 1, 1),
        'previous_valid_mask': torch.tensor([[False, True]]),
        'targets': [{
            'labels': torch.tensor([0]),
            'encoded_boxes': torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]]),
            'boxes': torch.tensor([[0., 0., -1., 1., 1., 1., 0.]])
        }]
    }


def test_history_has_no_gradient_and_preserves_frozen_batch_norm() -> None:
    torch.manual_seed(5)
    model = BEVFormer(ModelConfig(
        model_dim=16,
        bev_shape=(4, 4),
        num_object_queries=4,
        num_decoder_layers=1,
        ffn_dim=32,
        decoder_ffn_dim=32,
        freeze_batch_norm=True,
        encoder_dropout=0.,
        decoder_dropout=0.
    ))
    batch = _batch()
    model.train()
    before = model.image_encoder.backbone.bn1.running_mean.clone()
    output = temporal_detection_forward(model, batch)
    assert model.training
    DetectionLoss(center_range=model.config.detection_center_range)(output, batch['targets'])['loss'].backward()
    assert batch['images'].grad[:, 0].count_nonzero() == 0
    assert batch['images'].grad[:, 1].abs().sum() > 0
    torch.testing.assert_close(model.image_encoder.backbone.bn1.running_mean, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_temporal_autocast_preserves_dtype_gradients_and_batch_norm(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unavailable.')

    torch.manual_seed(5)
    model = BEVFormer(
        ModelConfig(
            model_dim=16,
            bev_shape=(4, 4),
            num_object_queries=4,
            num_decoder_layers=1,
            ffn_dim=32,
            decoder_ffn_dim=32,
            freeze_batch_norm=False,
            encoder_dropout=0.,
            decoder_dropout=0.
        )
    ).cuda().train()
    batch = move_batch_to_device(_batch(), 'cuda')
    batch['images'] = batch['images'].detach().requires_grad_()
    observed = []

    def record(module: nn.Module, inputs: object, output: Tensor) -> None:
        observed.append((output.dtype, output.requires_grad))

    handle = model.image_encoder.backbone.conv1.register_forward_hook(record)
    try:
        with torch.autocast('cuda', dtype=dtype):
            output = temporal_detection_forward(model, batch)
            loss = DetectionLoss(center_range=model.config.detection_center_range)(output, batch['targets'])['loss']

        loss.backward()
    finally:
        handle.remove()

    assert observed == [(dtype, False), (dtype, True)]
    assert model.training
    for module in model.image_encoder.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.num_batches_tracked.item() == 1

    assert batch['images'].grad[:, 0].count_nonzero() == 0
    assert batch['images'].grad[:, 1].abs().sum() > 0
    for component in (model.image_encoder.backbone, model.image_encoder.fpn, model.bev_encoder, model.detection_head):
        gradients = [parameter.grad for parameter in component.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.count_nonzero() > 0 for gradient in gradients)


# BEVFormer trainer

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

    def forward(self, images: Tensor, only_bev: bool = False, **kwargs: object) -> Tuple[Dict[str, Tensor], Tensor]:
        values = self.dropout(images[:, 0, 0, 0, 0]) * self.weight
        return {'value': values}, values.detach()

    def decode(self, outputs: Dict[str, Tensor]) -> List[Dict[str, Tensor]]:
        return [{
            'boxes': torch.tensor([[0., 0., 0., 1., 1., 1., 0.]]),
            'labels': torch.tensor([0]),
            'scores': torch.tensor([0.9])
        } for _ in outputs['value']]


class SquaredLoss(nn.Module):
    def forward(self, predictions: Dict[str, Tensor], targets: object) -> Dict[str, Tensor]:
        loss = predictions['value'].square().mean()
        return {'loss': loss, 'loss_cls': loss, 'loss_bbox': loss * 0}


class AnalyticTrainer(BEVFormerTrainer):
    def _build_criterion(self, config: Dict) -> nn.Module:
        return SquaredLoss()


def _bevformer_config(path: Path, **kwargs: Any) -> BEVFormerTrainConfig:
    return BEVFormerTrainConfig(
        logging_dir=str(path),
        validation_mode='window',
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
        config=_bevformer_config(path, **kwargs),
        device='cpu'
    )


def test_resume_metadata_uses_restored_run_and_backbone(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    assert not trainer.run_dir.exists()
    initialization = {'source': 'imagenet', 'architecture': 'resnet50', 'weights': 'IMAGENET1K_V1', 'sha256': 'test-digest'}
    trainer.model_module.image_encoder.backbone.initialization = initialization
    trainer.train()
    original_config = (trainer.run_dir / 'config.json').read_bytes()
    original_environment = (trainer.run_dir / 'environment.json').read_bytes()
    resumed = _trainer(tmp_path)
    temporary_run = resumed.run_dir
    assert not temporary_run.exists()
    resumed.model_module.image_encoder.backbone.initialization = {'source': 'scratch'}
    resumed.load_checkpoint(trainer.checkpoint_path)
    assert resumed.run_dir == trainer.run_dir
    assert not temporary_run.exists()
    assert (trainer.run_dir / 'config.json').read_bytes() == original_config
    assert (trainer.run_dir / 'environment.json').read_bytes() == original_environment
    environment_path = resumed.run_dir / 'resume_environment.json'
    assert json.loads(environment_path.read_text())['backbone_initialization'] == initialization
    assert json.loads((resumed.run_dir / 'resume_config.json').read_text()) == json.loads(original_config)
    modified = environment_path.stat().st_mtime_ns
    resumed.write_run_metadata()
    assert environment_path.stat().st_mtime_ns == modified


def test_optimizer_metadata_records_effective_groups_and_resume(tmp_path: Path) -> None:
    options = {
        'optimizer': {
            'name': 'adamw',
            'kwargs': {'lr': 0.02, 'betas': [0.8, 0.95]},
            'paramwise_lr': {'weight': 0.1}
        },
        'scheduler': {'name': 'exponential_lr', 'kwargs': {'gamma': 0.5}},
        'scheduler_interval': 'optimizer_step'
    }
    def make_trainer() -> AnalyticTrainer:
        return AnalyticTrainer(
            ScalarDetector(),
            TemporalSamples(),
            TemporalSamples(),
            DataConfig(history_frames=1, image_size=(32, 32)),
            config=replace(_bevformer_config(tmp_path), **options),
            device='cpu'
        )

    trainer = make_trainer()
    trainer.write_run_metadata()
    requested = json.loads((trainer.run_dir / 'config.json').read_text())['train']['optimizer']
    assert requested == options['optimizer']
    original_environment = (trainer.run_dir / 'environment.json').read_bytes()
    initial = json.loads(original_environment)['optimizer']
    assert initial['class'] == 'torch.optim.adamw.AdamW'
    assert initial['param_groups'][0]['lr'] == pytest.approx(0.002)
    assert initial['param_groups'][0]['weight_decay'] == 0.01
    assert initial['param_groups'][0]['betas'] == [0.8, 0.95]
    trainer.train()
    resumed = make_trainer()
    resumed.load_checkpoint(trainer.checkpoint_path)
    environment = json.loads((resumed.run_dir / 'resume_environment.json').read_text())
    groups = [{key: value for key, value in group.items() if key != 'params'} for group in resumed.optimizer.param_groups]
    assert environment['optimizer']['param_groups'] == json.loads(json.dumps(groups))
    assert groups[0]['lr'] < initial['param_groups'][0]['lr']
    assert (resumed.run_dir / 'environment.json').read_bytes() == original_environment


def test_partial_accumulation_is_mean_not_underweighted(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, gradient_accumulation_steps=2)
    assert isinstance(trainer, Trainer)
    trainer.train()
    assert trainer.micro_step == 3 and trainer.optimizer_step == 2
    assert trainer.model_module.weight.item() == pytest.approx(0.64)
    assert not trainer.scaler.is_enabled()
    assert trainer.history['validation'][-1]['val_loss'] == pytest.approx(0.64 ** 2)
    assert {path.name for path in trainer.run_dir.iterdir()} == {'config.json', 'environment.json', 'updates.jsonl'}
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['epoch'] == 1 and checkpoint['batch_offset'] == 0
    assert checkpoint['micro_step'] == 3 and checkpoint['optimizer_step'] == 2
    assert checkpoint['history'] == trainer.history


def test_runtime_probe_restores_training_and_remaining_work(tmp_path: Path) -> None:
    from src.engine.runtime import _remaining_work, estimate_training_runtime

    config = _bevformer_config(
        tmp_path,
        num_epochs=2,
        gradient_accumulation_steps=2,
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
        scheduler_interval='optimizer_step'
    )
    dataset = TemporalSamples(5, varied=True)
    data = DataConfig(history_frames=1, image_size=(32, 32))
    set_seed(config.seed, deterministic=False)
    reference = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device='cpu')
    reference.train()
    set_seed(config.seed, deterministic=False)
    trainer = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device='cpu')
    rng = torch.get_rng_state().clone()
    generator = trainer.train_loader.generator.get_state().clone()
    report = estimate_training_runtime(trainer, warmup_updates=1, measured_updates=2, validation_batches=2)
    assert report['remaining_micro_batches_per_rank'] == 10
    assert report['remaining_optimizer_updates'] == 6
    assert report['remaining_validation_passes'] == 2
    assert report['validation_samples_measured'] == 2
    assert report['estimated_training_hours'] == pytest.approx(report['seconds_per_micro_batch'] * 10 / 3600)
    assert report['estimated_validation_hours'] == pytest.approx(report['seconds_per_validation_sample'] * 10 / 3600)
    assert trainer.optimizer_step == trainer.micro_step == trainer._window_count == 0
    assert trainer.model_module.weight.item() == 1.
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(trainer.train_loader.generator.get_state(), generator)
    trainer.train()
    assert torch.equal(trainer.model_module.weight, reference.model_module.weight)
    assert trainer.scheduler.state_dict() == reference.scheduler.state_dict()
    assert _remaining_work(trainer)['remaining_optimizer_updates'] == 0


def test_runtime_remaining_work_resumed_cap(tmp_path: Path) -> None:
    from src.engine.runtime import _remaining_work

    trainer = _trainer(tmp_path, num_epochs=3, gradient_accumulation_steps=2, max_optimizer_steps=4, eval_strategy='steps', eval_steps=2)
    trainer.optimizer_step = 1
    trainer._batch_offset = 2
    assert _remaining_work(trainer) == {
        'remaining_micro_batches_per_rank': 4,
        'remaining_optimizer_updates': 3,
        'remaining_validation_passes': 2
    }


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
    data_config = DataConfig(history_frames=1, image_size=(32, 32))
    dataset = TemporalSamples(5, varied=True)
    config = _bevformer_config(
        tmp_path,
        num_epochs=2,
        gradient_accumulation_steps=2,
        scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
        scheduler_interval='optimizer_step',
        eval_strategy='steps',
        eval_steps=1
    )
    set_seed(config.seed, deterministic=False)
    full = AnalyticTrainer(
        model=ScalarDetector(0.25),
        train_dataset=dataset,
        val_dataset=dataset,
        data_config=data_config,
        config=config,
        device='cpu'
    )
    full.train()
    set_seed(config.seed, deterministic=False)
    interrupted = AnalyticTrainer(
        model=ScalarDetector(0.25),
        train_dataset=dataset,
        val_dataset=dataset,
        data_config=data_config,
        config=replace(config, max_optimizer_steps=1),
        device='cpu'
    )
    interrupted.train()
    resumed = AnalyticTrainer(
        model=ScalarDetector(0.25),
        train_dataset=dataset,
        val_dataset=dataset,
        data_config=data_config,
        config=config,
        device='cpu'
    )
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


def _early_stopping_trainer(
    path: Path,
    restore_best_weights: bool,
    strategy: str = 'steps',
    device: str = 'cpu'
) -> AnalyticTrainer:
    config = replace(
        _bevformer_config(
            path,
            num_epochs=3,
            gradient_accumulation_steps=2,
            scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.9}},
            scheduler_interval='optimizer_step',
            eval_strategy=strategy,
            eval_steps=1,
            callbacks=[{'name': 'early_stopping', 'kwargs': {
                'patience': 0,
                'min_delta': 1000.,
                'restore_best_weights': restore_best_weights
            }}],
            save_best=False
        ),
        optimizer={'name': 'adamw', 'kwargs': {'lr': 0.05, 'weight_decay': 0.01}}
    )
    dataset = TemporalSamples(5, varied=True)
    trainer = AnalyticTrainer(
        ScalarDetector(0.25),
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=config,
        device=device
    )
    trainer.scaler = torch.amp.GradScaler(torch.device(device).type, enabled=True, init_scale=128., growth_interval=2)
    return trainer


@pytest.mark.parametrize('strategy', ['steps', 'epoch'])
def test_early_stopping_saves_coherent_state_and_resumes_next_update(tmp_path: Path, strategy: str) -> None:
    stopped = _early_stopping_trainer(tmp_path / 'restored', True, strategy)
    set_seed(42, deterministic=False)
    stopped.train()
    reference = _early_stopping_trainer(tmp_path / 'reference', False, strategy)
    set_seed(42, deterministic=False)
    reference.train()
    saved = torch.load(stopped.checkpoint_path, weights_only=True)
    expected = torch.load(reference.checkpoint_path, weights_only=True)
    for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'scaler', 'epoch_totals'):
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0)

    for key in ('epoch', 'batch_offset', 'optimizer_step', 'micro_step', 'skipped_updates', 'last_validation_step'):
        assert saved[key] == expected[key]

    assert saved['callbacks'][0]['should_stop']
    assert saved['callbacks'][0]['wait'] == 1
    assert saved['scaler']['_growth_tracker'] == saved['optimizer_step'] % 2
    assert saved['rng']['python'] == expected['rng']['python']
    torch.testing.assert_close(saved['rng']['torch'], expected['rng']['torch'], rtol=0, atol=0)
    torch.testing.assert_close(stopped.model.weight, stopped.callbacks[0].best_weights['weight'], rtol=0, atol=0)
    assert not torch.equal(stopped.model.weight, saved['model_state_dict']['weight'])

    # The returned model is for inference; it must not overwrite coherent latest state.
    original_bytes = Path(stopped.checkpoint_path).read_bytes()
    with pytest.raises(RuntimeError, match='inference'):
        stopped.save_checkpoint()

    with pytest.raises(RuntimeError, match='inference'):
        stopped.train()

    assert Path(stopped.checkpoint_path).read_bytes() == original_bytes
    stopped.load_checkpoint(stopped.checkpoint_path)
    stopped.train()
    assert stopped.optimizer_step == saved['optimizer_step']
    torch.testing.assert_close(stopped.model.weight, saved['model_state_dict']['weight'], rtol=0, atol=0)

    # Explicitly reopening patience is separate from loading a terminal checkpoint.
    next_states = []
    for trainer in (reference, stopped):
        trainer.load_checkpoint(trainer.checkpoint_path)
        trainer.callbacks[0].should_stop = False
        trainer.callbacks[0].wait = 0
        trainer.train_config.max_optimizer_steps = saved['optimizer_step'] + 1
        trainer.train()
        next_states.append(torch.load(trainer.checkpoint_path, weights_only=True))

    for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'scaler', 'epoch_totals'):
        torch.testing.assert_close(next_states[0][key], next_states[1][key], rtol=0, atol=0)

    assert next_states[0]['optimizer_step'] == next_states[1]['optimizer_step'] == saved['optimizer_step'] + 1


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
    config = replace(_bevformer_config(tmp_path, gradient_accumulation_steps=2, save_fig=True), precision=precision)
    trainer = BEVFormerTrainer(
        model,
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32), center_range=(-4., -4., -5., 4., 4., 3.)),
        config=config,
        test_dataset=dataset,
        device=device
    )
    trainer.outputs_dir = str(tmp_path / 'outputs')
    before = model.image_encoder.backbone.conv1.weight.detach().clone()
    assert trainer.criterion.matcher.center_scale[:3] == (8., 8., 8.)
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
    figure_dir = Path(trainer.outputs_dir) / trainer.run_name
    assert (figure_dir / 'validation_bev.png').exists()
    assert (figure_dir / 'test_bev.png').exists()
    assert not (trainer.run_dir / 'validation_bev.png').exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
def test_fp16_overflow_skips_parameter_and_scheduler_updates(tmp_path: Path) -> None:
    dataset = TemporalSamples()
    trainer = AnalyticTrainer(
        model=ScalarDetector(),
        train_dataset=dataset,
        val_dataset=dataset,
        data_config=DataConfig(history_frames=1, image_size=(32, 32)),
        config=replace(
            _bevformer_config(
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
        model=ScalarDetector(),
        train_dataset=TemporalSamples(),
        val_dataset=StochasticSamples(),
        data_config=DataConfig(history_frames=1, image_size=(32, 32)),
        config=_bevformer_config(tmp_path),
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


@pytest.mark.parametrize(
    'mode,shuffle,resume_at',
    [('rebuild', False, 2), ('rebuild', True, 3), ('saved_run', False, 3), ('saved_run', True, 2)]
)
def test_overfit_resume_rebuilds_trainer_and_continues_next_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    shuffle: bool,
    resume_at: int
) -> None:
    from src.engine.overfit import restore_overfit_checkpoint, run_overfit, select_overfit_samples

    dataset = select_overfit_samples(TemporalSamples(varied=True), [0, 1, 2])

    def make_trainer() -> AnalyticTrainer:
        return AnalyticTrainer(
            ScalarDetector(dropout=0.2),
            dataset,
            dataset,
            DataConfig(history_frames=1, image_size=(32, 32)),
            config=_bevformer_config(tmp_path, num_epochs=2, max_optimizer_steps=6, shuffle_train=shuffle),
            device='cpu'
        )

    def measure(*args: object) -> Dict[str, float]:
        return {'loss': 1., 'loss_cls': 1., 'loss_bbox': 1., 'matched_xy_error_m': 1., 'matched_recall_2m': 1., 'matched_class_accuracy': 1.}

    monkeypatch.setattr('src.engine.overfit.measure_overfit', measure)
    set_seed(42, deterministic=False)
    uninterrupted = make_trainer()
    uninterrupted.train()
    expected = uninterrupted.model_module.weight.detach().clone()
    expected_records = [json.loads(line) for line in (uninterrupted.run_dir / 'updates.jsonl').read_text().splitlines()]
    expected_tokens = [record['sample_tokens'] for record in expected_records]
    set_seed(42, deterministic=False)
    trainer = make_trainer()
    if mode == 'rebuild':
        report = run_overfit(trainer, trainer.val_loader, tmp_path, resume_at=resume_at, trainer_factory=make_trainer)
    else:
        trainer.train_config.max_optimizer_steps = resume_at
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
    assert verification['batch_offset'] == resume_at % len(dataset)
    assert verification['next_sample_token'] == expected_tokens[resume_at][0]
    assert verification['rng_equal']
    assert verification['continued_with_expected_frame']
    records = [json.loads(line) for line in (Path(report['trainer_run_dir']) / 'updates.jsonl').read_text().splitlines()]
    assert [record['sample_tokens'] for record in records] == expected_tokens


def test_resume_rejects_legacy_or_changed_loss_objective(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    trainer.save_checkpoint()
    state = torch.load(trainer.checkpoint_path, weights_only=True)
    state['contract']['loss'].pop('objective_version')
    path = tmp_path / 'legacy.pt'
    torch.save(state, path)
    with pytest.raises(ValueError, match='loss'):
        trainer.load_checkpoint(str(path))

    state['contract']['loss']['objective_version'] = LossConfig().objective_version
    state['contract']['loss']['matching_box_code_weights'] = (0.5,) * 8
    torch.save(state, path)
    with pytest.raises(ValueError, match='loss'):
        trainer.load_checkpoint(str(path))


def test_progress_and_console_keep_full_disk_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import importlib
    from unittest.mock import MagicMock

    module = importlib.import_module('src.engine.bevformer_trainer')
    progress = MagicMock()
    progress.__enter__.return_value = progress
    factory = MagicMock(return_value=progress)
    factory.write.side_effect = print
    monkeypatch.setattr(module, 'tqdm', factory)
    dataset = TemporalSamples(3)
    trainer = AnalyticTrainer(
        ScalarDetector(),
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=_bevformer_config(tmp_path, num_epochs=2, logging_steps=1, gradient_accumulation_steps=2),
        device='cpu'
    )
    trainer.progress_bar = True
    trainer.train()
    factory.assert_called_once()
    assert factory.call_args.kwargs['total'] == 6
    assert factory.call_args.kwargs['initial'] == 0
    assert factory.call_args.kwargs['disable'] is False
    assert progress.update.call_count == 6
    progress.__exit__.assert_called_once()
    console = capsys.readouterr().out
    hidden = ('sample_tokens', 'updated', 'gradient_norm', 'scale', 'peak_allocated_mib', 'peak_reserved_mib')
    assert all(name not in console for name in hidden)
    assert 'Train | step=2' in console and 'loss=' in console
    assert all(len(line) <= 100 for line in console.splitlines())
    records = [json.loads(line) for line in (trainer.run_dir / 'updates.jsonl').read_text().splitlines()]
    assert all(name in records[-1] for name in hidden)

    trainer._print_metrics({
        'optimizer_step': 100,
        'learning_rate': 0.0001,
        'loss': 19.84,
        'loss_cls': 1.023,
        'loss_bbox': 2.214,
        'loss_cls_aux_0': 1.075,
        'loss_bbox_aux_0': 2.244
    })
    trainer._print_metrics({
        'step': 451,
        'val_loss': 17.5,
        'val_loss_cls': 0.9,
        'val_loss_bbox': 1.8,
        'val_mAP': 0.02,
        'val_mATE': 1.1,
        'val_loss_cls_aux_0': 1.0,
        'train_loss': 19.0
    })
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        'Train | step=100 | lr=0.0001 | loss=19.84 | cls=1.023 | box=2.214',
        'Val | step=451 | loss=17.5 | cls=0.9 | box=1.8 | mAP=0.02 | mATE=1.1'
    ]


@pytest.mark.parametrize('interrupt_forward', [1, 5])
def test_sigint_finishes_window_and_resumes(tmp_path: Path, interrupt_forward: int) -> None:
    import signal

    reference = _trainer(tmp_path / 'reference', gradient_accumulation_steps=2)
    reference.train()
    trainer = _trainer(tmp_path / 'interrupted', gradient_accumulation_steps=2)
    original = trainer.model.forward
    calls = 0

    def forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == interrupt_forward:
            signal.raise_signal(signal.SIGINT)

        return original(*args, **kwargs)

    trainer.model.forward = forward
    previous_handler = signal.getsignal(signal.SIGINT)
    trainer.train()
    assert signal.getsignal(signal.SIGINT) == previous_handler
    assert trainer._window_count == 0
    checkpoint = torch.load(trainer.checkpoint_path, weights_only=True)
    assert checkpoint['micro_step'] == (2 if interrupt_forward == 1 else 3)
    resumed = _trainer(tmp_path / 'resumed', gradient_accumulation_steps=2)
    resumed.load_checkpoint(trainer.checkpoint_path)
    resumed.train()
    torch.testing.assert_close(resumed.model.weight, reference.model.weight, rtol=0, atol=0)
    assert resumed.optimizer_step == reference.optimizer_step


def test_second_sigint_forces_exit_and_restores_handler(tmp_path: Path) -> None:
    import signal

    trainer = _trainer(tmp_path)
    previous_handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        with trainer._interrupt_guard():
            signal.raise_signal(signal.SIGINT)
            assert trainer._stop_requested
            signal.raise_signal(signal.SIGINT)

    assert signal.getsignal(signal.SIGINT) == previous_handler
    assert not Path(trainer.checkpoint_path).exists()


def test_resumed_progress_uses_global_batch_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    from unittest.mock import MagicMock

    trainer = _trainer(tmp_path / 'initial', num_epochs=2, gradient_accumulation_steps=2, max_optimizer_steps=1)
    trainer.train()
    resumed = _trainer(tmp_path / 'resumed', num_epochs=2, gradient_accumulation_steps=2)
    resumed.load_checkpoint(trainer.checkpoint_path)
    resumed.progress_bar = True
    module = importlib.import_module('src.engine.bevformer_trainer')
    progress = MagicMock()
    progress.__enter__.return_value = progress
    factory = MagicMock(return_value=progress)
    monkeypatch.setattr(module, 'tqdm', factory)
    resumed.train()
    factory.assert_called_once()
    assert factory.call_args.kwargs['total'] == 6
    assert factory.call_args.kwargs['initial'] == 2
    assert progress.update.call_count == 4
    progress.__exit__.assert_called_once()


# Seed

def test_seed_repeats_sequences_and_separates_strict_determinism() -> None:
    strict = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    try:
        set_seed(7, deterministic=False)
        expected = (random.random(), np.random.random(), torch.rand(3))
        set_seed(7, deterministic=False)
        assert random.random() == expected[0]
        assert np.random.random() == expected[1]
        torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
        assert not torch.are_deterministic_algorithms_enabled()
        set_seed(7)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(strict, warn_only=warn)
        torch.backends.cudnn.deterministic = cudnn
        torch.backends.cudnn.benchmark = benchmark




def test_warmup_cosine_group_ratios_floor_and_resume(tmp_path: Path) -> None:
    from src.optim.schedulers import WarmupCosineLR
    from src.optim import OPTIM_REGISTRY
    from src.utils.get_config import get_optim_from_config

    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    optimizer = get_optim_from_config(
        {'name': 'sgd', 'kwargs': {'lr': 0.1}, 'paramwise_lr': {'0': 0.1}},
        OPTIM_REGISTRY,
        model
    )
    scheduler = WarmupCosineLR(optimizer, total_steps=6, warmup_steps=2, warmup_start_factor=0.5, min_lr_ratio=0.1)
    trace = []
    for _ in range(9):
        trace.append(scheduler.get_last_lr())
        optimizer.step()
        scheduler.step()

    assert trace[0] == pytest.approx([0.05, 0.005])
    assert trace[2] == pytest.approx([0.1, 0.01])
    assert trace[4] == pytest.approx([0.055, 0.0055])
    assert trace[6] == pytest.approx([0.01, 0.001])
    assert trace[8] == pytest.approx(trace[6])
    options = {
        'num_epochs': 2,
        'scheduler_interval': 'optimizer_step',
        'scheduler': {'name': 'warmup_cosine_lr', 'kwargs': {'total_steps': 6, 'warmup_steps': 2}}
    }
    reference = _trainer(tmp_path / 'reference', **options)
    reference.train()
    interrupted = _trainer(tmp_path / 'interrupted', max_optimizer_steps=2, **options)
    interrupted.train()
    resumed = _trainer(tmp_path / 'resumed', **options)
    resumed.load_checkpoint(interrupted.checkpoint_path)
    resumed.train()
    torch.testing.assert_close(resumed.model_module.weight, reference.model_module.weight)
    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()
    assert resumed.optimizer.param_groups[0]['lr'] == reference.optimizer.param_groups[0]['lr']


def test_chronological_validation_keeps_state_and_resets(tmp_path: Path) -> None:
    class ChronologicalSamples(TemporalSamples):
        def __getitem__(self, index: int) -> Dict[str, Any]:
            sample = super().__getitem__(index)
            sample['timestamps'] = torch.tensor([index, index + 1])
            sample['scene_token'] = 'first' if index < 2 else 'second'
            sample['previous_sample_token'] = str(index - 1) if index == 1 else ''
            return sample

    class RecurrentDetector(ScalarDetector):
        def __init__(self) -> None:
            super().__init__()
            self.contexts = []

        def forward(self, images: Tensor, previous_bev: Optional[Tensor] = None, **kwargs: Any) -> Any:
            self.contexts.append(None if previous_bev is None else previous_bev.clone())
            value = images[:, 0, 0, 0, 0] * self.weight
            if previous_bev is not None:
                value = value + previous_bev

            return {'value': value}, value

    dataset = ChronologicalSamples()
    trainer = AnalyticTrainer(
        RecurrentDetector(),
        dataset,
        dataset,
        DataConfig(history_frames=1, image_size=(32, 32)),
        config=replace(_bevformer_config(tmp_path, batch_size=2), validation_mode='chronological'),
        device='cpu'
    )
    first = trainer._evaluate_loader(trainer.val_loader)
    assert trainer.val_loader.batch_size == 1
    assert first['temporal_protocol'] == 'chronological'
    assert first['losses']['loss'] == pytest.approx((1 + 4 + 1) / 3)
    contexts = trainer.model_module.contexts
    assert contexts[0] is None and contexts[2] is None
    assert contexts[1].item() == 1
    trainer.model_module.contexts.clear()
    second = trainer._evaluate_loader(trainer.val_loader)
    assert first['losses'] == second['losses']
    assert trainer.model_module.contexts[0] is None


def test_stream_rejects_reordering_and_resets_sample_gaps() -> None:
    from src.engine.temporal import TemporalBEVState
    from src.utils.data import bevformer_collate_fn

    state = TemporalBEVState()
    model = ScalarDetector().eval()
    samples = TemporalSamples()
    config = DataConfig(history_frames=1, image_size=(32, 32))
    batch = bevformer_collate_fn([samples[0]], config)
    batch['timestamps'] = torch.tensor([[0, 1]])
    state.forward(model, batch)
    with pytest.raises(ValueError, match='increase strictly'):
        state.forward(model, batch)

    batch['timestamps'] = torch.tensor([[1, 2]])
    batch['previous_sample_token'] = ['missing']
    captured = []
    handle = model.register_forward_pre_hook(lambda module, args, kwargs: captured.append(kwargs['previous_bev']), with_kwargs=True)
    state.forward(model, batch)
    handle.remove()
    assert captured == [None]
    batch['scene_tokens'] = ['second-scene']
    state.forward(model, batch)
    batch['scene_tokens'] = ['test-scene']
    with pytest.raises(ValueError, match='revisit'):
        state.forward(model, batch)


def test_warmup_horizon_resolution_and_skipped_update(tmp_path: Path) -> None:
    from unittest.mock import Mock

    trainer = _trainer(
        tmp_path,
        num_epochs=3,
        gradient_accumulation_steps=2,
        scheduler={'name': 'warmup_cosine_lr', 'kwargs': {'warmup_steps': 2}},
        scheduler_interval='optimizer_step'
    )
    assert trainer.scheduler.total_steps == 6
    assert trainer._contract['train']['scheduler']['kwargs']['total_steps'] == 6
    before = trainer.scheduler.state_dict().copy()
    trainer.model_module.weight.grad = torch.tensor(float('inf'))
    trainer._window_count = 1
    trainer.scaler = Mock()
    trainer.scaler.is_enabled.return_value = True
    updated, norm = trainer._update()
    assert not updated and norm is None
    assert trainer.optimizer_step == 0 and trainer.skipped_updates == 1
    assert trainer.scheduler.state_dict() == before


class ChronologicalSamples(TemporalSamples):
    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = super().__getitem__(index)
        sample['timestamps'] = torch.tensor([index, index + 1])
        sample['previous_sample_token'] = str(index - 1) if index else ''
        return sample


class VariableVisibilitySamples(ImageSamples):
    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = super().__getitem__(index)
        if index % 3 == 0:
            # No camera hits on this current frame: image branches become unused.
            sample['camera_extrinsics']['translation'][-1, :, 2] = 100.
        if index % 2 == 0:
            sample['targets'] = {name: value[:0] for name, value in sample['targets'].items()}

        return sample


class BufferedRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.))
        self.register_buffer('offset', torch.tensor(2.))

    def forward(self, values: Tensor) -> Tensor:
        return values * self.weight + self.offset


def _generic_evaluation_trainer(root: Path, count: int) -> Tuple[Trainer, List[Dict]]:
    values = torch.arange(count, dtype=torch.float32).reshape(-1, 1)
    targets = values.clone()
    if count:
        targets[0] = 10.

    observed = []

    def metric(outputs: Tensor, labels: Tensor) -> float:
        observed.append({'outputs': outputs.tolist(), 'targets': labels.tolist()})
        return (outputs - labels).abs().mean().item()

    evaluation = TensorDataset(values, targets)
    trainer = Trainer(
        BufferedRegressor(),
        TensorDataset(torch.arange(4, dtype=torch.float32).reshape(-1, 1), torch.zeros(4, 1)),
        evaluation,
        test_dataset=evaluation,
        device=torch.device('cpu'),
        metric=metric,
        config=TrainConfig(
            batch_size=2,
            criterion={'name': 'mse_loss', 'kwargs': {}},
            optimizer={'name': 'sgd', 'kwargs': {'lr': 0.01}},
            logging_dir=str(root),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )
    )
    return trainer, observed


def _generic_evaluation_result(trainer: Trainer, observed: List[Dict]) -> Dict:
    trainer.model.train()
    validation = trainer._run_validation_loop()
    assert trainer.model.training
    validation_inputs = observed.copy()
    observed.clear()
    loss, metric, targets, predictions = trainer.evaluate('regression')
    return {
        'validation': validation,
        'validation_inputs': validation_inputs,
        'test_loss': loss,
        'test_metric': metric,
        'test_inputs': observed.copy(),
        'targets': targets.tolist(),
        'predictions': predictions.tolist()
    }


def _generic_evaluation_worker(rank: int, directory: str) -> None:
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
        results = {}
        for count in (3, 1, 0):
            trainer, observed = _generic_evaluation_trainer(root / f'ddp-{count}', count)
            # Rank-local training buffers can differ before evaluation.
            trainer.model_module.offset.fill_(2. if rank == 0 else 99.)
            results[str(count)] = _generic_evaluation_result(trainer, observed)
            if count:
                assert trainer.model_module.offset.item() == 2.

            assert len(trainer.train_loader.sampler) == 2

            # Evaluation must leave the distributed training path usable.
            trainer.model.train()
            features, labels = next(iter(trainer.train_loader))
            trainer.optimizer.zero_grad()
            trainer.criterion(trainer.model(features), labels).backward()
            trainer.optimizer.step()
            weights = [torch.zeros_like(trainer.model_module.weight) for _ in range(2)]
            dist.all_gather(weights, trainer.model_module.weight.detach())
            torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)

        (root / f'rank-{rank}.json').write_text(json.dumps(results), encoding='utf-8')
    finally:
        dist.destroy_process_group()


def test_generic_ddp_evaluation_matches_single_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    expected = {}
    for count in (3, 1, 0):
        trainer, observed = _generic_evaluation_trainer(tmp_path / f'single-{count}', count)
        expected[str(count)] = _generic_evaluation_result(trainer, observed)

    context = mp.spawn(_generic_evaluation_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 75
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("Generic distributed evaluation exceeded the test timeout.")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()

        for process in context.processes:
            process.join(timeout=10)

    primary = json.loads((tmp_path / 'rank-0.json').read_text())
    secondary = json.loads((tmp_path / 'rank-1.json').read_text())
    assert primary == expected
    for count, reference in expected.items():
        for name in ('validation', 'test_loss', 'test_metric'):
            assert secondary[count][name] == reference[name]

        for name in ('validation_inputs', 'test_inputs', 'targets', 'predictions'):
            assert secondary[count][name] == []


def _ddp_worker(rank: int, directory: str, backend: str, actual_model: bool) -> None:
    torch.set_num_threads(1)
    root = Path(directory)
    device = torch.device('cuda', rank) if backend == 'nccl' else torch.device('cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    dist.init_process_group(backend, init_method=f'file://{root / "rendezvous"}', rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        data = DataConfig(history_frames=1, image_size=(32, 32))
        if actual_model:
            data = replace(data, center_range=(-4., -4., -5., 4., 4., 3.))
            model = BEVFormer(ModelConfig(
                model_dim=16,
                bev_shape=(4, 4),
                bev_range=(-4., -4., 4., 4.),
                num_object_queries=4,
                num_decoder_layers=2,
                ffn_dim=32,
                decoder_ffn_dim=32,
                freeze_batch_norm=True
            ))
            config = _bevformer_config(root, gradient_accumulation_steps=2, num_epochs=2)
            if device.type == 'cuda':
                config.precision = 'fp16'

            trainer = BEVFormerTrainer(model, VariableVisibilitySamples(5), ImageSamples(3), data, config=config, device=device)
            before = model.image_encoder.backbone.conv1.weight.detach().clone()
            trainer.train()
            assert trainer.optimizer_step > 0
            assert not torch.equal(before, model.image_encoder.backbone.conv1.weight)
            parameters = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
            weights = [torch.empty_like(parameters) for _ in range(2)]
            dist.all_gather(weights, parameters)
            torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)
            return

        dataset = TemporalSamples(6, varied=True)
        validation = ChronologicalSamples(5)
        config = replace(
            _bevformer_config(root, gradient_accumulation_steps=2, max_grad_norm=1000., shuffle_train=False),
            optimizer={'name': 'sgd', 'kwargs': {'lr': 0.01}},
            validation_mode='chronological'
        )
        trainer = AnalyticTrainer(ScalarDetector(), dataset, validation, data, config=config, device=device)
        trainer.train()
        assert trainer.optimizer_step == 2
        assert trainer.model_module.weight.item() == pytest.approx(0.3315, abs=1e-6)
        result = trainer._run_validation_loop()
        assert result['metrics']['num_samples'] == 5
        assert set(result['predictions']) == {str(index) for index in range(5)}
        records = [json.loads(line) for line in (trainer.run_dir / 'updates.jsonl').read_text().splitlines()]
        assert len(records) == 2
        assert sorted(token for record in records for token in record['sample_tokens']) == [str(index) for index in range(6)]
        names = [None, None]
        dist.all_gather_object(names, trainer.run_name)
        assert names[0] == names[1]
        saved = torch.load(trainer.checkpoint_path, weights_only=True, map_location='cpu')
        assert len(saved['rank_states']) == 2
        assert saved['contract']['world_size'] == 2

        # Every rank restores best inference weights only after the latest save.
        early = _early_stopping_trainer(root / 'early-stop', True, device=str(device))
        early.train()
        latest = torch.load(early.checkpoint_path, weights_only=True, map_location=device)
        assert early.optimizer_step == 2 and early.callbacks[0].should_stop
        assert not torch.equal(early.model_module.weight, latest['model_state_dict']['weight'])
        weights = [torch.empty_like(early.model_module.weight) for _ in range(2)]
        dist.all_gather(weights, early.model_module.weight)
        torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)
        with pytest.raises(RuntimeError, match='inference'):
            early.save_checkpoint()

        early.load_checkpoint(early.checkpoint_path)
        early.train()
        assert early.optimizer_step == 2
        torch.testing.assert_close(early.model_module.weight, latest['model_state_dict']['weight'], rtol=0, atol=0)

        # Padded shards, epoch reshuffling, rank-specific dropout and mid-epoch resume.
        dataset = TemporalSamples(9, varied=True)
        config = _bevformer_config(
            root / 'resume',
            num_epochs=2,
            gradient_accumulation_steps=2,
            scheduler={'name': 'warmup_cosine_lr', 'kwargs': {'warmup_steps': 1}},
            scheduler_interval='optimizer_step',
            eval_strategy='steps',
            eval_steps=1
        )
        set_seed(100 + rank, deterministic=False)
        full = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device=device)
        assert full.scheduler.total_steps == 6
        full.train()
        set_seed(100 + rank, deterministic=False)
        stopped = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device=device)
        original_update = stopped._update

        def stop_after_one() -> Any:
            result = original_update()
            if rank == 1:
                stopped._stop_requested = True

            return result

        stopped._update = stop_after_one
        stopped.train()
        assert stopped.optimizer_step == 1
        resumed = AnalyticTrainer(ScalarDetector(0.25), dataset, dataset, data, config=config, device=device)
        resumed.load_checkpoint(stopped.checkpoint_path)
        assert resumed._batch_offset == 2
        resumed.train()
        torch.testing.assert_close(resumed.model_module.weight, full.model_module.weight, rtol=0, atol=0)
        assert resumed.scheduler.state_dict() == full.scheduler.state_dict()
        assert resumed.optimizer_step == full.optimizer_step == 6
        if device.type == 'cpu':
            assert resumed.history == full.history

        full_records = [json.loads(line) for line in (full.run_dir / 'updates.jsonl').read_text().splitlines()]
        resumed_records = [json.loads(line) for line in (resumed.run_dir / 'updates.jsonl').read_text().splitlines()]
        assert [record['sample_tokens'] for record in full_records] == [record['sample_tokens'] for record in resumed_records]

        # Explicit overflow consensus: one rank reports Inf, neither may step.
        full.scaler = torch.amp.GradScaler(device.type, enabled=True, init_scale=128.)
        scaler_state = full.scaler.state_dict()
        scaler_state['_growth_tracker'] = 17
        full.scaler.load_state_dict(scaler_state)
        full.optimizer.zero_grad(set_to_none=True)
        full.scaler.scale(full.model_module.weight.square()).backward()
        if rank == 1:
            full.model_module.weight.grad.fill_(float('inf'))

        full._window_count = 1
        weight = full.model_module.weight.detach().clone()
        steps = full.optimizer_step
        updated, _ = full._update()
        assert not updated and full.optimizer_step == steps
        assert full.scaler.get_scale() == 64.
        assert full.scaler.state_dict()['_growth_tracker'] == 0
        torch.testing.assert_close(weight, full.model_module.weight, rtol=0, atol=0)

        broken = torch.load(full.checkpoint_path, weights_only=True, map_location='cpu')
        broken['contract']['world_size'] = 1
        if rank == 0:
            torch.save(broken, root / 'wrong_world.pt')

        dist.barrier()
        with pytest.raises(ValueError, match='world size'):
            full.load_checkpoint(str(root / 'wrong_world.pt'))

        def failure() -> None:
            raise ValueError("evaluation failure")

        with pytest.raises(RuntimeError, match='evaluation failure'):
            full._on_rank_zero(failure)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('actual_model', [False, True])
@pytest.mark.parametrize('backend', ['gloo', 'nccl'])
def test_bevformer_ddp_updates_validation_and_resume(tmp_path: Path, backend: str, actual_model: bool) -> None:
    if backend == 'nccl' and (not dist.is_nccl_available() or torch.cuda.device_count() < 2):
        pytest.skip("Two CUDA GPUs and NCCL are required.")

    context = mp.spawn(_ddp_worker, args=(str(tmp_path), backend, actual_model), nprocs=2, join=False)
    deadline = time.monotonic() + 150
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("DDP workers exceeded the test timeout.")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()

        for process in context.processes:
            process.join(timeout=10)


def test_training_yaml_validation_and_cli(tmp_path: Path) -> None:
    import yaml
    from src.configs.experiment_config import BEVFormerExperiment

    config = Path(__file__).resolve().parents[1] / 'configs/train_BEVFormer.yaml'
    experiment = BEVFormerExperiment.load(config)
    assert experiment.model.backbone == 'resnet50'
    assert experiment.train.gradient_accumulation_steps == 1
    result = subprocess.run(
        [sys.executable, '-m', 'scripts.train', '--seed', '17', '--check-config'],
        capture_output=True,
        text=True,
        timeout=30
    )
    assert result.returncode == 0, result.stderr
    resolved = json.loads(result.stdout)
    assert resolved['train']['precision'] == 'fp16'
    assert resolved['train']['seed'] == resolved['data']['seed'] == 17
    assert resolved['data']['image_size'] == list(experiment.data.image_size)
    assert resolved['model']['bev_shape'] == list(experiment.model.bev_shape)
    assert resolved['train']['validate_at_epoch_end']
    payload = yaml.safe_load(config.read_text())
    payload['experiment']['typo'] = 1
    invalid = tmp_path / 'invalid.yaml'
    invalid.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match='Unknown experiment'):
        BEVFormerExperiment.load(invalid)

    del payload['experiment']['typo']
    payload['model']['typo'] = 1
    invalid.write_text(yaml.safe_dump(payload))
    with pytest.raises(TypeError, match='typo'):
        BEVFormerExperiment.load(invalid)
