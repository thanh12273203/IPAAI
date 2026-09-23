from collections import UserDict
from pathlib import Path
from typing import Any, Optional

import pytest

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, SequentialSampler, TensorDataset

from src.configs import TrainConfig
from src.engine import Trainer
from src.utils.data import move_batch_to_device


def _dataset() -> TensorDataset:
    features = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=torch.float32
    )
    labels = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    return TensorDataset(features, labels)


def _config(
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


def test_base_trainer_keeps_tuple_batch_contract(tmp_path: Path) -> None:
    dataset = _dataset()
    trainer = Trainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        config=_config(tmp_path)
    )

    history, _ = trainer.train()

    assert isinstance(trainer.train_loader.sampler, RandomSampler)
    assert isinstance(trainer.val_loader.sampler, SequentialSampler)
    assert trainer.train_loader.batch_size == 1
    assert trainer.train_loader.num_workers == 0
    assert not trainer.train_loader.pin_memory and not trainer.train_loader.drop_last
    assert history['scheduler_interval'] == 'validation'
    assert len(history['train_loss']) == 2
    assert len(history['val_loss']) == 2


def test_dataloader_hook_can_supply_custom_collate_function(tmp_path: Path) -> None:
    dataset = _dataset()
    trainer = CustomLoaderTrainer(
        nn.Linear(2, 2),
        dataset,
        dataset,
        test_dataset=dataset,
        config=_config(tmp_path)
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
        config=_config(tmp_path),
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
    ('scheduler_interval', 'expected_last_epoch'),
    [('optimizer_step', 8), ('epoch', 2), ('validation', 2)]
)
@pytest.mark.parametrize('eval_steps', [0, 2, 3])
def test_scheduler_interval_controls_scheduler_cadence(
    tmp_path: Path,
    scheduler_interval: str,
    expected_last_epoch: int,
    eval_steps: int
) -> None:
    dataset = _dataset()
    config = _config(tmp_path, scheduler_interval=scheduler_interval)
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
    checkpoint_config = _config(tmp_path, scheduler_interval='optimizer_step')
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
        config=_config(tmp_path, scheduler_interval='epoch')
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
    config = _config(tmp_path)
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
    trainer.evaluate('cross_entropy')
    assert trainer.batch_modes == [False] * 4


@pytest.mark.parametrize('interval', ['optimizer_step', 'epoch'])
def test_plateau_rejects_non_validation_interval(tmp_path: Path, interval: str) -> None:
    config = _config(tmp_path, scheduler_interval=interval)
    config.scheduler = {'name': 'reduce_lr_on_plateau', 'kwargs': {}}
    with pytest.raises(ValueError, match='requires.*validation'):
        Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=config)


def test_plateau_uses_validation_loss_and_requires_metrics(tmp_path: Path) -> None:
    config = _config(tmp_path)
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
    config = _config(tmp_path, scheduler_interval='epoch')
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
    trainer = Trainer(nn.Linear(2, 2), _dataset(), _dataset(), config=_config(tmp_path))

    def fail(outputs: Any, targets: Any) -> None:
        raise RuntimeError('Deliberate validation failure')

    trainer.criterion = fail
    trainer.model.train()
    with pytest.raises(RuntimeError, match='Deliberate validation failure'):
        trainer._run_validation_loop()

    assert trainer.model.training
