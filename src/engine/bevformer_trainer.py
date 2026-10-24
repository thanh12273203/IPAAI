import copy
import json
import math
import os
from contextlib import nullcontext
import random
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar, Union, cast

import numpy as np
from tqdm.auto import tqdm

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler

from .temporal import TemporalBEVState, temporal_detection_forward
from .trainer import Trainer
from ..configs import BEVFormerTrainConfig, DataConfig, LossConfig
from ..contracts import BEVBatch
from ..loss import DetectionLoss
from ..models import BEVFormer
from ..utils.data import NuScenesDataset, bevformer_collate_fn
from ..utils.metrics import NuScenesDetectionMetrics


_Result = TypeVar('_Result')


def _rng_state() -> Dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    }


def _restore_rng(state: Dict[str, Any]) -> None:
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if isinstance(state['cuda'], torch.Tensor):
        torch.cuda.set_rng_state(state['cuda'].cpu())
    elif state['cuda'] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def _dataset_identity(dataset: Dataset) -> Dict[str, Any]:
    if isinstance(dataset, Subset):
        return {'indices': list(dataset.indices), 'dataset': _dataset_identity(dataset.dataset)}

    result = {'type': type(dataset).__name__, 'length': len(dataset)}
    if hasattr(dataset, 'sample_tokens'):
        result['sample_tokens'] = list(dataset.sample_tokens)
    if hasattr(dataset, 'filter_empty_boxes'):
        result['filter_empty_boxes'] = dataset.filter_empty_boxes
    if hasattr(dataset, 'manifest'):
        result['manifest'] = asdict(dataset.manifest)

    return result


class BEVFormerTrainer(Trainer):
    """
    Train temporal BEV detection using the generic Trainer infrastructure.

    Parameters
    ----------
    model : BEVFormer
        Locally constructed model with explicit temporal state and detection head.
    train_dataset : Dataset
        Preprocessed temporal samples consumed by `bevformer_collate_fn`.
    val_dataset : Dataset
        Unique current-frame samples for prepared-box validation metrics.
    data_config : DataConfig
        Image/history/target contract; checked against the model configuration.
    config : BEVFormerTrainConfig, optional
        Optimization, accumulation, precision, scheduler, and logging settings.
    loss_config : LossConfig, optional
        Focal/L1 loss and Hungarian matching settings.
    test_dataset : Dataset, optional
        Optional detection test dataset.
    device : str or torch.device, optional
        Per-process CPU or CUDA device. CPU requires explicit `precision='fp32'`.

    Notes
    -----
    Reuses base optimizer/scheduler/callback construction, recursive transfer,
    logging paths, CSV writing, best-score comparisons, and `model_module`.
    Historical BEV is rebuilt without gradients; only the current frame trains.
    Validation uses prepared ego-frame nuScenes diagnostics, not official NDS
    or global-coordinate result export. No velocity or attributes are fabricated.
    DDP uses equal-length distributed training shards and rank-zero evaluation
    over the complete validation set. All ranks must call train, evaluate, and
    save_checkpoint together. Only rank zero writes shared artifacts.

    Checkpoints retain one latest state and one best model. Resume is supported
    at completed accumulation windows, including mid-epoch, with RNG, loader
    position, metrics, scaler, scheduler, and callback state. Exact stochastic
    continuation requires deterministic datasets and `num_workers=0`; arbitrary
    worker-local transform state is not serialized.
    """

    def __init__(
        self,
        model: BEVFormer,
        train_dataset: Dataset,
        val_dataset: Dataset,
        data_config: DataConfig,
        config: Optional[BEVFormerTrainConfig] = None,
        loss_config: Optional[LossConfig] = None,
        test_dataset: Optional[Dataset] = None,
        device: Optional[Union[str, torch.device]] = None
    ) -> None:
        self.train_config = config or BEVFormerTrainConfig()
        self.train_config.__post_init__()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        scheduler = self.train_config.scheduler
        if scheduler is not None and scheduler.get('name') == 'warmup_cosine_lr' and scheduler.get('kwargs', {}).get('total_steps') is None:
            updates_per_epoch = math.ceil(
                math.ceil(
                    math.ceil(len(train_dataset) / world_size) / self.train_config.batch_size
                ) / self.train_config.gradient_accumulation_steps
            )
            total_steps = updates_per_epoch * self.train_config.num_epochs
            if self.train_config.max_optimizer_steps is not None:
                total_steps = min(total_steps, self.train_config.max_optimizer_steps)

            self.train_config = replace(
                self.train_config,
                scheduler={**scheduler, 'kwargs': {**scheduler.get('kwargs', {}), 'total_steps': total_steps}}
            )

        self.data_config = data_config
        self.loss_config = loss_config or LossConfig()
        model.config.validate_data_config(data_config)
        for dataset in (train_dataset, val_dataset, test_dataset):
            while isinstance(dataset, Subset):
                dataset = dataset.dataset

            if isinstance(dataset, NuScenesDataset) and dataset.filter_empty_boxes != data_config.filter_empty_boxes:
                raise ValueError("Dataset annotation filtering differs from the recorded data configuration.")

        if not len(train_dataset) or not len(val_dataset):
            raise ValueError("Training and validation datasets must be nonempty.")
        if self.train_config.start_epoch != 0:
            raise ValueError("Use `load_checkpoint` to resume instead of setting `start_epoch`.")

        super().__init__(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            device=None if device is None else torch.device(device),
            config=self.train_config
        )
        if self.device.type != 'cuda' and self.train_config.precision != 'fp32':
            raise ValueError("CPU training requires `precision='fp32'`.")
        if self.train_config.precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 is unavailable on the selected CUDA device.")

        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.train_config.precision == 'fp16',
            init_scale=128.
        )
        self.optimizer_step = 0
        self.micro_step = 0
        self.skipped_updates = 0
        self._epoch = 0
        self._batch_offset = 0
        self._window_count = 0
        self._epoch_totals = {'count': 0, 'losses': {}}
        self._last_validation_step = -1
        self.history = {'scheduler_interval': self.scheduler_interval, 'validation': []}
        self.run_dir = Path(self.log_dir) / self.run_name
        self._metadata_written = False
        self._resumed = False
        self._contract = {
            'world_size': self.world_size,
            'model': asdict(model.config),
            'data': asdict(data_config),
            'loss': asdict(self.loss_config),
            'train': asdict(self.train_config),
            'train_dataset': _dataset_identity(train_dataset),
            'val_dataset': _dataset_identity(val_dataset),
            'rng_policy': {
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'cudnn_benchmark': torch.backends.cudnn.benchmark
            }
        }

    def write_run_metadata(self) -> None:
        """
        Persist metadata after the fresh or resumed run identity is resolved.

        Notes
        -----
        Call on all ranks before exporting run artifacts. Training and checkpoint
        loading call this automatically. Resume snapshots preserve the original
        configuration and environment and record restored backbone provenance.
        Repeated calls for the same initialized run do not rewrite the snapshots.
        """
        if self._metadata_written:
            return

        prefix = 'resume_' if self._resumed else ''
        self._write_json(f'{prefix}config.json', self._contract)
        self._write_json(f'{prefix}environment.json', {
            'torch_version': str(torch.__version__),
            'device': str(self.device),
            'world_size': self.world_size,
            'effective_batch_size': self.batch_size * self.train_config.gradient_accumulation_steps * self.world_size,
            'backbone_initialization': self.model_module.image_encoder.backbone.initialization,
            'optimizer': {
                'class': f'{type(self.optimizer).__module__}.{type(self.optimizer).__qualname__}',
                'param_groups': [
                    {
                        key: value.detach().cpu().tolist() if isinstance(value, Tensor) else value
                        for key, value in group.items() if key != 'params'
                    }
                    for group in self.optimizer.param_groups
                ]
            }
        })
        self._metadata_written = True

    def _get_next_run_index(self) -> str:
        return self._on_rank_zero(lambda: datetime.now().strftime('%Y%m%d-%H%M%S-%f'))

    def _on_rank_zero(self, action: Callable[[], _Result]) -> _Result:
        if not self._is_distributed:
            return action()

        payload = cast(List[object], [None, None])
        if self.rank == 0:
            try:
                payload[0] = action()
            except Exception as error:
                payload[1] = f"{type(error).__name__}: {error}"

        dist.broadcast_object_list(payload, src=0)
        if payload[1] is not None:
            raise RuntimeError(f"Rank-zero operation failed: {payload[1]}")

        return cast(_Result, payload[0])

    def _resolve_device(self, device: Optional[Union[torch.device, int]]) -> torch.device:
        if torch.cuda.is_available() and (device is None or torch.device(device).type == 'cuda'):
            index = int(os.environ.get('LOCAL_RANK', self.rank))
            if device is not None and torch.device(device).index is not None:
                index = torch.device(device).index

            torch.cuda.set_device(index)
            return torch.device('cuda', index)

        return super()._resolve_device(device)

    def _build_sampler(self, dataset: Optional[Dataset], shuffle: bool) -> Optional[DistributedSampler]:
        # Validation must keep complete scene chains without padding duplicates.
        if dataset is None or not self._is_distributed or not shuffle:
            return None

        return DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=self.train_config.shuffle_train,
            seed=self.train_config.seed
        )

    def _mean_across_ranks(self, values: Dict[str, float]) -> Dict[str, float]:
        if not self._is_distributed:
            return values

        names = sorted(values)
        totals = torch.tensor([values[name] for name in names], dtype=torch.float64, device=self.device)
        dist.all_reduce(totals)
        return dict(zip(names, (totals / self.world_size).tolist()))

    def _build_criterion(self, config: Dict) -> nn.Module:
        if config != {'name': 'detection_loss', 'kwargs': {}}:
            raise ValueError("Use `loss_config` for detection losses; the generic criterion must be `detection_loss`.")

        return DetectionLoss(self.loss_config, center_range=self.data_config.center_range)

    def _build_dataloader(self, dataset: Dataset, sampler: Optional[Sampler], shuffle: bool) -> DataLoader:
        data_config = self.data_config
        chronological = not shuffle and self.train_config.validation_mode == 'chronological'
        if chronological:
            base = dataset
            indices = list(range(len(dataset)))
            while isinstance(base, Subset):
                indices = [base.indices[index] for index in indices]
                base = base.dataset

            if isinstance(base, NuScenesDataset):
                base = copy.copy(base)
                base.history_frames = 0
                indices.sort(
                    key=lambda index: (
                        base.samples[base.sample_tokens[index]]['scene_token'],
                        base.samples[base.sample_tokens[index]]['timestamp']
                    )
                )
                dataset = Subset(base, indices)
                data_config = replace(data_config, history_frames=0)

        return DataLoader(
            dataset=dataset,
            batch_size=1 if chronological else self.batch_size,
            sampler=sampler,
            shuffle=shuffle and self.train_config.shuffle_train and sampler is None,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=partial(bevformer_collate_fn, config=data_config),
            generator=torch.Generator().manual_seed(self.train_config.seed)
        )

    def _autocast(self, validation: bool = False) -> torch.autocast:
        precision = self.train_config.validation_precision if validation else self.train_config.precision
        precision = precision or self.train_config.precision
        return torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16 if precision == 'fp16' else torch.bfloat16,
            enabled=precision != 'fp32'
        )

    def _train_iterator(self) -> Iterator[BEVBatch]:
        # Recreate this epoch's order; replayed reads must not consume model RNG.
        rng = _rng_state()
        try:
            if isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(self._epoch)

            self.train_loader.generator.manual_seed(self.train_config.seed + self._epoch)
            iterator = iter(self.train_loader)
            for _ in range(self._batch_offset):
                next(iterator)

            return iterator
        finally:
            _restore_rng(rng)

    def _write_json(self, name: str, data: Dict[str, Any]) -> None:
        def write() -> None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')

        self._on_rank_zero(write)

    def _memory(self) -> Dict[str, float]:
        if self.device.type != 'cuda':
            return {'peak_allocated_mib': 0., 'peak_reserved_mib': 0.}

        return {
            'peak_allocated_mib': torch.cuda.max_memory_allocated(self.device) / 2 ** 20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(self.device) / 2 ** 20
        }

    def _backward_batch(self, batch: BEVBatch, boundary: bool) -> Dict[str, Tensor]:
        sync = self.model.no_sync() if self._is_distributed and not boundary else nullcontext()
        with sync:
            with self._autocast():
                output = temporal_detection_forward(self.model, batch)
                losses = self.criterion(output, batch['targets'])
                normalized = losses['loss'] / self.train_config.gradient_accumulation_steps

            self.scaler.scale(normalized).backward()

        return losses

    def _update(self) -> Tuple[bool, Optional[float]]:
        self.scaler.unscale_(self.optimizer)
        parameters = [parameter for parameter in self.model.parameters() if parameter.grad is not None]
        if not parameters:
            raise RuntimeError("Current-frame loss produced no model gradients.")

        finite = all(torch.isfinite(parameter.grad).all() for parameter in parameters)
        if self._is_distributed:
            flag = torch.tensor(int(finite), device=self.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            finite = bool(flag.item())

        norm = None
        if finite:
            if self.train_config.check_component_gradients:
                model = self.model_module
                for component in (model.image_encoder.backbone, model.image_encoder.fpn, model.bev_encoder, model.detection_head):
                    if not any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in component.parameters()):
                        raise RuntimeError("Every model component must receive a nonzero supervised gradient.")

            # Each micro-loss used the configured divisor. Correct partial windows.
            correction = self.train_config.gradient_accumulation_steps / self._window_count
            for parameter in parameters:
                parameter.grad.mul_(correction)

            norm = torch.nn.utils.clip_grad_norm_(parameters, self.train_config.max_grad_norm, error_if_nonfinite=True).item()
        elif not self.scaler.is_enabled():
            raise RuntimeError("Non-finite unscaled gradients.")

        if finite or not self._is_distributed:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Every rank must skip and use the same next scale, even if only
            # one rank observed nonfinite gradients after unscaling.
            self.scaler.update(new_scale=self.scaler.get_scale() * self.scaler.get_backoff_factor())
            scaler_state = self.scaler.state_dict()
            scaler_state['_growth_tracker'] = 0
            self.scaler.load_state_dict(scaler_state)

        self.optimizer.zero_grad(set_to_none=True)
        self._window_count = 0
        if finite:
            self.optimizer_step += 1
            self._step_scheduler('optimizer_step')
        else:
            self.skipped_updates += 1

        return finite, norm

    def _evaluate_loader(self, loader: DataLoader, stage: str = 'validation') -> Dict[str, Any]:
        return self._on_rank_zero(lambda: self._evaluate_local_loader(loader, stage))

    @torch.no_grad()
    def _evaluate_local_loader(self, loader: DataLoader, stage: str = 'validation') -> Dict[str, Any]:
        training = self.model.training
        criterion_training = self.criterion.training
        self.criterion.eval()
        rng = _rng_state()
        self.model.eval()
        metric = NuScenesDetectionMetrics()
        totals = {}
        count = 0
        predictions = {}
        state = TemporalBEVState() if self.train_config.validation_mode == 'chronological' else None
        try:
            for raw_batch in loader:
                batch = self._move_batch_to_device(raw_batch)
                with self._autocast(validation=True):
                    output = state.forward(self.model_module, batch) if state is not None else temporal_detection_forward(self.model_module, batch)
                    losses = self.criterion(output, batch['targets'])

                decoded = self.model_module.detection_head.decode(output)
                metric.update(batch['sample_tokens'], decoded, batch['targets'])
                if self.save_fig and count == 0:
                    import matplotlib.pyplot as plt
                    from ..utils.viz import plot_detection_comparison

                    figure = plot_detection_comparison(
                        batch['targets'][0]['boxes'],
                        decoded[0]['boxes'],
                        target_labels=batch['targets'][0]['labels'],
                        predicted_labels=decoded[0]['labels'],
                        bev_range=self.model_module.config.bev_range,
                        savefig=Path(self.outputs_dir) / self.run_name / f'{stage}_bev.png',
                        show=False
                    )
                    plt.close(figure)

                size = len(batch['targets'])
                count += size
                for name, loss in losses.items():
                    totals[name] = totals.get(name, 0.) + loss.item() * size

                for token, prediction in zip(batch['sample_tokens'], decoded):
                    predictions[token] = {name: tensor.detach().cpu() for name, tensor in prediction.items()}

            if not count:
                raise ValueError("Detection evaluation requires a nonempty loader.")

            return {
                'losses': {name: value / count for name, value in totals.items()},
                'metrics': metric.compute(),
                'temporal_protocol': self.train_config.validation_mode,
                'predictions': predictions
            }
        finally:
            self.model.train(training)
            self.criterion.train(criterion_training)
            _restore_rng(rng)

    def _run_validation_loop(self) -> Dict[str, Any]:
        return self._evaluate_loader(self.val_loader)

    def evaluate(self) -> Dict[str, Any]:
        """
        Evaluate decoded detections on the optional test dataset.

        Returns
        -------
        Dict[str, Any]
            Component `losses`, prepared-box `metrics`, and CPU `predictions`
            keyed by sample token. The previous model mode is restored.
        """
        if self.test_loader is None:
            raise ValueError("Test dataset is not provided.")

        return self._evaluate_loader(self.test_loader, stage='test')

    def _print_metrics(self, metrics: Dict[str, Any]) -> None:
        if self.rank != 0:
            return

        validation = 'val_loss' in metrics
        fields = ["Val" if validation else "Train"]
        selected = (
            ('step', 'step'), ('val_loss', 'loss'), ('val_loss_cls', 'cls'),
            ('val_loss_bbox', 'box'), ('val_mAP', 'mAP'), ('val_mATE', 'mATE')
        ) if validation else (
            ('optimizer_step', 'step'), ('learning_rate', 'lr'),
            ('loss', 'loss'), ('loss_cls', 'cls'), ('loss_bbox', 'box')
        )
        for name, label in selected:
            if name not in metrics:
                continue

            value = metrics[name]
            formatted = f"{value:.4g}" if isinstance(value, float) else str(value)
            fields.append(f"{label}={formatted}")

        tqdm.write(" | ".join(fields))

    def _validate(self) -> bool:
        result = self._run_validation_loop()
        train_losses = self._mean_across_ranks({name: value / max(self._epoch_totals['count'], 1) for name, value in self._epoch_totals['losses'].items()})
        memory = self._on_rank_zero(self._memory)
        logs = {
            'epoch': self._epoch + self._batch_offset / len(self.train_loader),
            'step': self.optimizer_step,
            'micro_step': self.micro_step,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            **{f'train_{name}': value for name, value in train_losses.items()},
            **{f'val_{name}': value for name, value in result['losses'].items()},
            **{f'val_{name}': result['metrics'][name] for name in ('mAP', 'mATE', 'mASE', 'mAOE')},
            **memory
        }
        score = self._extract_best_model_score(logs)
        if self._is_better_best_model_score(score):
            self.best_model_score = score
            if self.best_model_path:
                self._on_rank_zero(lambda: torch.save(self.model_module.state_dict(), self.best_model_path))

        self._step_scheduler('validation', {'loss': result['losses']['loss']})
        logs['learning_rate'] = self.optimizer.param_groups[0]['lr']
        self.history['validation'].append(logs)
        self.log_csv(logs)
        self._last_validation_step = self.optimizer_step
        self._print_metrics(logs)
        stop = self._run_validation_callbacks(self._epoch, logs)
        if self._is_distributed:
            flag = torch.tensor(int(stop), device=self.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop = bool(flag.item())

        return stop

    def _limit_reached(self) -> bool:
        limit = self.train_config.max_optimizer_steps
        return limit is not None and self.optimizer_step >= limit

    def train(self) -> Tuple[Dict[str, Any], nn.Module]:
        """
        Train current frames with accumulation and optimizer-step scheduling.

        On the main thread, the first SIGINT finishes the accumulation window
        and saves when `save_ckpt=True`. A second SIGINT forces exit.

        Returns
        -------
        Tuple[Dict[str, Any], nn.Module]
            Named validation history and the trained model. Per-window losses,
            gradient norms, learning rates, AMP scales and step counters are
            also saved in `updates.jsonl`. Resume from a completed window only.
        """
        with self._interrupt_guard():
            return self._train_impl()

    def _train_impl(self) -> Tuple[Dict[str, Any], nn.Module]:
        self._check_resumable_state()
        if any(getattr(callback, 'should_stop', False) for callback in self.callbacks):
            return self.history, self.model

        self.write_run_metadata()
        if self._limit_reached():
            return self.history, self.model
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

        for callback in self.callbacks:
            callback.on_train_begin(trainer=self)

        self.optimizer.zero_grad(set_to_none=True)
        stop = False
        with (
            ((self.run_dir / 'updates.jsonl').open('a', encoding='utf-8') if self.rank == 0 else nullcontext()) as stream,
            tqdm(
                total=self.num_epochs * len(self.train_loader),
                initial=self._epoch * len(self.train_loader) + self._batch_offset,
                desc="Training",
                unit='batch',
                disable=not self.progress_bar or self.rank != 0,
                dynamic_ncols=True
            ) as progress
        ):
            while self._epoch < self.num_epochs and not stop:
                progress.set_description(f"Training | epoch {self._epoch + 1}/{self.num_epochs}")
                self.model.train()
                if self._batch_offset == 0:
                    self._epoch_totals = {'count': 0, 'losses': {}}
                    for callback in self.callbacks:
                        callback.on_epoch_begin(self._epoch, trainer=self)

                iterator = self._train_iterator()
                window_losses = {}
                window_tokens = []
                for raw_batch in iterator:
                    batch = self._move_batch_to_device(raw_batch)
                    boundary = (
                        self._window_count + 1 == self.train_config.gradient_accumulation_steps
                        or self._batch_offset + 1 == len(self.train_loader)
                    )
                    losses = self._backward_batch(batch, boundary)

                    self.micro_step += 1
                    self._batch_offset += 1
                    progress.update(1)
                    self._window_count += 1
                    window_tokens.extend(batch['sample_tokens'])
                    size = len(batch['targets'])
                    self._epoch_totals['count'] += size
                    for name, loss in losses.items():
                        value = loss.item()
                        self._epoch_totals['losses'][name] = self._epoch_totals['losses'].get(name, 0.) + value * size
                        window_losses[name] = window_losses.get(name, 0.) + value

                    epoch_end = self._batch_offset == len(self.train_loader)
                    if self._window_count < self.train_config.gradient_accumulation_steps and not epoch_end:
                        continue

                    window_size = self._window_count
                    learning_rate = self.optimizer.param_groups[0]['lr']
                    updated, norm = self._update()
                    if epoch_end:
                        self._step_scheduler('epoch')

                    window_losses = self._mean_across_ranks(window_losses)
                    if self._is_distributed:
                        tokens = [None] * self.world_size
                        dist.all_gather_object(tokens, window_tokens)
                        window_tokens = [token for rank_tokens in tokens for token in rank_tokens]

                    record = {
                        'optimizer_step': self.optimizer_step,
                        'micro_step': self.micro_step,
                        'sample_tokens': window_tokens,
                        'updated': updated,
                        'gradient_norm': norm,
                        'learning_rate': learning_rate,
                        'scale': self.scaler.get_scale(),
                        **{name: value / window_size for name, value in window_losses.items()},
                        **self._memory()
                    }
                    if stream is not None:
                        stream.write(json.dumps(record, allow_nan=False) + '\n')
                        stream.flush()

                    window_losses = {}
                    window_tokens = []
                    if updated and self.optimizer_step % self.logging_steps == 0:
                        self._print_metrics(record)
                        progress.set_postfix(
                            step=self.optimizer_step,
                            loss=f"{record['loss']:.4g}",
                            refresh=False
                        )

                    stopping = self._limit_reached()
                    requested_stop = self._stop_at_boundary()
                    validation_due = (epoch_end and self.train_config.validate_at_epoch_end) or stopping or (
                        updated and self.eval_strategy == 'steps' and self.optimizer_step % self.eval_steps == 0
                    )
                    if validation_due and self._last_validation_step != self.optimizer_step:
                        stop = self._validate()

                    requested_stop = self._stop_at_boundary() or requested_stop
                    stop = stop or requested_stop
                    if epoch_end:
                        self._epoch += 1
                        self._batch_offset = 0
                        self._epoch_totals = {'count': 0, 'losses': {}}

                    checkpoint_due = self.train_config.checkpoint_steps and updated and self.optimizer_step % self.train_config.checkpoint_steps == 0
                    if validation_due or checkpoint_due or stop or epoch_end:
                        self.save_checkpoint()

                    if self._stop_at_boundary() and not stop:
                        self.save_checkpoint()
                        stop = True

                    if stop or stopping or epoch_end:
                        stop = stop or stopping
                        break

        for callback in self.callbacks:
            callback.on_train_end(trainer=self)

        return self.history, self.model

    def save_checkpoint(
        self,
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
        epoch_progress: Optional[float] = None,
        epoch_state: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Atomically replace the latest resumable state at an update boundary.

        All DDP ranks must call this method together; rank zero writes the file.

        Parameters
        ----------
        epoch : int, optional
            Compatibility argument; if supplied, must equal the internal epoch.
        global_step : int, optional
            If supplied, must equal the successful optimizer-update count.
        epoch_progress : float, optional
            If supplied, must equal the internal fractional epoch position.
        epoch_state : Dict[str, Any], optional
            If supplied, must equal the named internal accumulated loss totals.
        """
        self._check_resumable_state()
        expected = {
            'epoch': (epoch, self._epoch),
            'global_step': (global_step, self.optimizer_step),
            'epoch_progress': (epoch_progress, self._epoch + self._batch_offset / len(self.train_loader)),
            'epoch_state': (epoch_state, self._epoch_totals)
        }
        for name, (supplied, current) in expected.items():
            if supplied is not None and supplied != current:
                raise ValueError(f"Checkpoint `{name}` must match the trainer's internal state.")

        if not self.checkpoint_path:
            return
        if self._window_count:
            raise RuntimeError("Checkpointing requires a completed accumulation window.")

        self.write_run_metadata()
        local_state = {
            'rng': _rng_state(),
            'epoch_totals': self._epoch_totals,
            'buffers': {name: value.detach().cpu().clone() for name, value in self.model_module.named_buffers()}
        }
        rank_states = [local_state]
        if self._is_distributed:
            rank_states = [None] * self.world_size
            dist.all_gather_object(rank_states, local_state)

        at_epoch_end = self._batch_offset == len(self.train_loader)
        state = {
            'format': 'bevformer_trainer_v1',
            'contract': self._contract,
            'run_name': self.run_name,
            'model_state_dict': self.model_module.state_dict(),
            'backbone_initialization': self.model_module.image_encoder.backbone.initialization,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': None if self.scheduler is None else self.scheduler.state_dict(),
            'scaler': self.scaler.state_dict(),
            'optimizer_step': self.optimizer_step,
            'micro_step': self.micro_step,
            'skipped_updates': self.skipped_updates,
            'epoch': self._epoch + int(at_epoch_end),
            'batch_offset': 0 if at_epoch_end else self._batch_offset,
            'epoch_totals': {'count': 0, 'losses': {}} if at_epoch_end else self._epoch_totals,
            'last_validation_step': self._last_validation_step,
            'best_model_score': self.best_model_score,
            'history': self.history,
            'callbacks': [callback.__dict__ for callback in self.callbacks],
            'rng': local_state['rng'],
            'rank_states': rank_states
        }
        path = Path(self.checkpoint_path)
        temporary = path.with_suffix('.tmp')

        def write() -> None:
            torch.save(state, temporary)
            temporary.replace(path)

        self._on_rank_zero(write)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Restore a compatible completed-window checkpoint and its random state.

        Parameters
        ----------
        checkpoint_path : str
            Trusted checkpoint produced by this subclass. Epoch/step limits and
            logging directory may change; architecture, data, optimization and
            accumulation settings and world size must match. All ranks load their
            own RNG/buffer state. Stochastic loader-worker state is not saved.
        """
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        if state.get('format') != 'bevformer_trainer_v1':
            raise ValueError("Expected a BEVFormerTrainer checkpoint.")

        if state['contract'].get('world_size', 1) != self.world_size:
            raise ValueError("Checkpoint world size differs; equivalent resume requires the same worker count.")

        for name in ('model', 'data', 'loss', 'train_dataset', 'val_dataset', 'rng_policy'):
            if state['contract'].get(name) != self._contract[name]:
                raise ValueError(f"Checkpoint `{name}` contract differs from this trainer.")

        mutable = {'num_epochs', 'max_optimizer_steps', 'logging_dir', 'logging_steps', 'progress_bar', 'checkpoint_steps'}
        for name, value in self._contract['train'].items():
            if name not in mutable and state['contract']['train'].get(name) != value:
                raise ValueError(f"Checkpoint training option `{name}` differs from this trainer.")

        self.model_module.load_state_dict(state['model_state_dict'])
        if 'backbone_initialization' in state:
            self.model_module.image_encoder.backbone.initialization = state['backbone_initialization']

        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state['scheduler_state_dict'])

        self.scaler.load_state_dict(state['scaler'])
        self.optimizer_step = state['optimizer_step']
        self.micro_step = state['micro_step']
        self.skipped_updates = state['skipped_updates']
        self._epoch = state['epoch']
        self._batch_offset = state['batch_offset']
        self._epoch_totals = state['epoch_totals']
        self._last_validation_step = state['last_validation_step']
        self.best_model_score = state['best_model_score']
        self.history = state['history']
        for callback, saved in zip(self.callbacks, state['callbacks']):
            callback.__dict__.update(saved)

        self._set_logging_paths(state['run_name'])
        self.run_dir = Path(self.log_dir) / self.run_name
        self._log_header_written = Path(self.logging_path).exists()
        rank_state = state.get('rank_states', [state])[self.rank]
        if self._batch_offset:
            self._epoch_totals = rank_state['epoch_totals']

        with torch.no_grad():
            for name, buffer in self.model_module.named_buffers():
                if 'buffers' in rank_state:
                    buffer.copy_(rank_state['buffers'][name])

        _restore_rng(rank_state['rng'])
        self._resumed = True
        self._metadata_written = False
        self.write_run_metadata()
        self._weights_only_restored = False
