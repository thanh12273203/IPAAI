import copy
import math
import statistics
import time
from itertools import islice
from typing import Dict, cast

import torch
import torch.distributed as dist

from .bevformer_trainer import BEVFormerTrainer, _restore_rng, _rng_state
from ..utils.data import move_batch_to_device
from ..contracts import DeviceMemoryReport, RuntimeEstimate


def _remaining_work(trainer: BEVFormerTrainer) -> Dict[str, int]:
    batches = len(trainer.train_loader)
    accumulation = trainer.train_config.gradient_accumulation_steps
    limit = trainer.train_config.max_optimizer_steps
    step = trainer.optimizer_step
    last_validation = trainer._last_validation_step
    micro_batches = 0
    validations = 0
    for epoch in range(trainer._epoch, trainer.num_epochs):
        offset = trainer._batch_offset if epoch == trainer._epoch else 0
        while offset < batches and (limit is None or step < limit):
            count = min(accumulation, batches - offset)
            micro_batches += count
            offset += count
            step += 1
            validation_due = (
                (offset == batches and trainer.train_config.validate_at_epoch_end)
                or (trainer.eval_strategy == 'steps' and step % trainer.eval_steps == 0)
                or (limit is not None and step == limit)
            )
            if validation_due and last_validation != step:
                validations += 1
                last_validation = step

    return {
        'remaining_micro_batches_per_rank': micro_batches,
        'remaining_optimizer_updates': step - trainer.optimizer_step,
        'remaining_validation_passes': validations
    }


def _synchronize(trainer: BEVFormerTrainer) -> None:
    if trainer.device.type == 'cuda':
        torch.cuda.synchronize(trainer.device)
    if trainer.world_size > 1:
        dist.barrier()


def _device_memory(trainer: BEVFormerTrainer) -> DeviceMemoryReport:
    memory = cast(DeviceMemoryReport, {'rank': trainer.rank, 'device': str(trainer.device), **trainer._memory()})
    if trainer.device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(trainer.device)
        memory.update(
            name=torch.cuda.get_device_name(trainer.device),
            total_mib=total / 2 ** 20,
            free_mib=free / 2 ** 20
        )

    return memory


def estimate_training_runtime(
    trainer: BEVFormerTrainer,
    warmup_updates: int = 2,
    measured_updates: int = 5,
    validation_batches: int = 8
) -> RuntimeEstimate:
    """
    Measure the actual temporal training path and estimate remaining wall time.

    Parameters
    ----------
    trainer : BEVFormerTrainer
        Initialized trainer, optionally resumed, at an accumulation boundary.
        All DDP ranks must call together. Rank zero benchmarks serial validation.
    warmup_updates : int
        Successful untimed optimizer windows before training measurements.
    measured_updates : int
        Successful timed optimizer windows including loading, backward and DDP.
    validation_batches : int
        Timed validation prefix, including chronological recurrence and decoding.

    Returns
    -------
    RuntimeEstimate
        Measured throughput, per-rank memory, and remaining train/validation hours.
        Weights, optimizer, scheduler, scaler, RNG and counters are restored.
        Reports are estimates, not cluster reservations or accuracy guarantees.

    Notes
    -----
    Estimates assume no future AMP skips or early stopping. Queueing, preemption,
    checkpoint/plot exports, full-set metric finalization and changing cluster
    contention are not modeled. A short sample cannot bound worst-case memory.
    Dataset-side mutable state and worker-local random transforms are not saved.
    """
    if any(type(value) is not int or value < 1 for value in (warmup_updates, measured_updates, validation_batches)):
        raise ValueError("Benchmark warmup, update, and validation counts must be positive integers.")
    if trainer._window_count:
        raise ValueError("Runtime estimation requires an accumulation boundary.")

    work = _remaining_work(trainer)
    state = {
        'model': {name: tensor.detach().cpu().clone() for name, tensor in trainer.model_module.state_dict().items()},
        'optimizer': copy.deepcopy(move_batch_to_device(trainer.optimizer.state_dict(), 'cpu')),
        'scheduler': None if trainer.scheduler is None else copy.deepcopy(trainer.scheduler.state_dict()),
        'scaler': copy.deepcopy(trainer.scaler.state_dict()),
        'rng': _rng_state(),
        'optimizer_step': trainer.optimizer_step,
        'skipped_updates': trainer.skipped_updates,
        'training': trainer.model.training,
        'criterion_training': trainer.criterion.training,
        'save_fig': trainer.save_fig,
        'train_generator': trainer.train_loader.generator.get_state(),
        'val_generator': trainer.val_loader.generator.get_state()
    }
    start = time.perf_counter()
    initial_memory = _device_memory(trainer)
    durations = []
    micro_counts = []
    train_tokens = []
    try:
        trainer.save_fig = False
        trainer.model.train()
        trainer.criterion.train()
        trainer.optimizer.zero_grad(set_to_none=True)
        iterator = trainer._train_iterator()
        offset = trainer._batch_offset
        update = 0
        attempts = 0
        while update < warmup_updates + measured_updates:
            if update == warmup_updates and trainer.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(trainer.device)

            _synchronize(trainer)
            begin = time.perf_counter()
            count = 0
            while True:
                if offset == len(trainer.train_loader):
                    # Tiny diagnostics can wrap; the real benchmark uses a shuffled prefix.
                    trainer.train_loader.generator.manual_seed(trainer.train_config.seed + trainer._epoch)
                    iterator = iter(trainer.train_loader)
                    offset = 0

                raw_batch = next(iterator)
                batch = trainer._move_batch_to_device(raw_batch)
                offset += 1
                count += 1
                boundary = count == trainer.train_config.gradient_accumulation_steps or offset == len(trainer.train_loader)
                losses = trainer._backward_batch(batch, boundary)
                trainer._window_count += 1
                train_tokens.extend(batch['sample_tokens'])
                del losses, batch, raw_batch
                if boundary:
                    break

            updated, _ = trainer._update()
            _synchronize(trainer)
            duration = time.perf_counter() - begin
            attempts += 1
            if updated and update >= warmup_updates:
                durations.append(duration)
                micro_counts.append(count)
            if trainer.rank == 0:
                phase = 'warmup' if update < warmup_updates else 'measured'
                print(f"Runtime probe | {phase} update={update + 1}/{warmup_updates + measured_updates} | {duration:.2f}s | updated={updated}", flush=True)

            if updated:
                update += 1
            elif attempts - update >= 20:
                raise RuntimeError("Runtime probe skipped 20 AMP updates; resolve gradient overflow before estimating a full run.")

        training_memory = _device_memory(trainer)
        if trainer.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(trainer.device)

        # Use the existing complete chronological evaluation path on a short prefix.
        trainer._evaluate_loader(islice(trainer.val_loader, min(2, len(trainer.val_loader))))
        _synchronize(trainer)
        begin = time.perf_counter()
        validation = trainer._evaluate_loader(islice(trainer.val_loader, validation_batches))
        _synchronize(trainer)
        validation_seconds = time.perf_counter() - begin
        validation_count = validation['metrics']['num_samples']
        local = {
            'initial': initial_memory,
            'training': training_memory,
            'validation': _device_memory(trainer),
            'train_sample_tokens': train_tokens
        }
        devices = [local]
        if trainer.world_size > 1:
            devices = [None] * trainer.world_size
            dist.all_gather_object(devices, local)

        seconds_per_micro = sum(durations) / sum(micro_counts)
        seconds_per_validation_sample = validation_seconds / validation_count
        training_seconds = seconds_per_micro * work['remaining_micro_batches_per_rank']
        validation_total_seconds = seconds_per_validation_sample * len(trainer.val_loader.dataset) * work['remaining_validation_passes']
        p90_micro_seconds = sorted(duration / count for duration, count in zip(durations, micro_counts))[math.ceil(0.9 * len(durations)) - 1]
        result = {
            **work,
            'world_size': trainer.world_size,
            'torch_num_threads': torch.get_num_threads(),
            'dataloader_workers_per_rank': trainer.train_loader.num_workers,
            'per_gpu_batch_size': trainer.batch_size,
            'gradient_accumulation_steps': trainer.train_config.gradient_accumulation_steps,
            'effective_batch_size': trainer.batch_size * trainer.train_config.gradient_accumulation_steps * trainer.world_size,
            'train_samples': len(trainer.train_loader.dataset),
            'validation_samples': len(trainer.val_loader.dataset),
            'warmup_updates': warmup_updates,
            'measured_updates': measured_updates,
            'update_seconds': durations,
            'mean_update_seconds': statistics.mean(durations),
            'seconds_per_micro_batch': seconds_per_micro,
            'validation_samples_measured': validation_count,
            'seconds_per_validation_sample': seconds_per_validation_sample,
            'estimated_training_hours': training_seconds / 3600,
            'estimated_validation_hours': validation_total_seconds / 3600,
            'estimated_remaining_hours': (training_seconds + validation_total_seconds) / 3600,
            'p90_training_scenario_hours': (p90_micro_seconds * work['remaining_micro_batches_per_rank'] + validation_total_seconds) / 3600,
            'amp_skipped_updates': trainer.skipped_updates - state['skipped_updates'],
            'devices': devices,
            'benchmark_wall_seconds': time.perf_counter() - start,
            'limitations': (
                "Short-sample estimate; excludes queueing, preemption, checkpoint/plot exports, full-set metric finalization, and changing cluster load. "
                "Future AMP skips and early stopping are not modeled. Memory is observed, not a worst-case bound."
            )
        }
        return trainer._on_rank_zero(lambda: cast(RuntimeEstimate, result))
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.model_module.load_state_dict(state['model'])
        trainer.optimizer.load_state_dict(state['optimizer'])
        if trainer.scheduler is not None:
            trainer.scheduler.load_state_dict(state['scheduler'])

        trainer.scaler.load_state_dict(state['scaler'])
        trainer.optimizer_step = state['optimizer_step']
        trainer.skipped_updates = state['skipped_updates']
        trainer._window_count = 0
        trainer.model.train(state['training'])
        trainer.criterion.train(state['criterion_training'])
        trainer.save_fig = state['save_fig']
        trainer.train_loader.generator.set_state(state['train_generator'])
        trainer.val_loader.generator.set_state(state['val_generator'])
        _restore_rng(state['rng'])
        if trainer.device.type == 'cuda':
            torch.cuda.empty_cache()
