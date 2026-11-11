import copy
import math
import statistics
import time
from typing import Dict

import torch
import torch.distributed as dist

from .flowpure_trainer import FlowPureTrainer
from ..models import GaussianFlowPure


def _synchronize(trainer: FlowPureTrainer) -> None:
    if trainer.device.type == 'cuda':
        torch.cuda.synchronize(trainer.device)
    if trainer.world_size > 1:
        dist.barrier()


def _memory(trainer: FlowPureTrainer) -> Dict:
    report = {'rank': trainer.rank, 'device': str(trainer.device)}
    if trainer.device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(trainer.device)
        report.update({
            'name': torch.cuda.get_device_name(trainer.device),
            'peak_allocated_gib': torch.cuda.max_memory_allocated(trainer.device) / 2 ** 30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved(trainer.device) / 2 ** 30,
            'free_gib': free / 2 ** 30,
            'total_gib': total / 2 ** 30
        })

    return report


def profile_flowpure(
    trainer: FlowPureTrainer,
    sigma: float = 0.15,
    steps: int = 10,
    camera_batch_size: int = 4,
    warmup_updates: int = 1,
    measured_updates: int = 3,
    validation_batches: int = 6,
    inference_repeats: int = 3
) -> Dict:
    """
    Benchmark real loading, FP32 updates and six-camera Euler inference, then restore.

    Parameters
    ----------
    trainer : FlowPureTrainer
        Fresh optimization state on the desired devices; weights may be initialized
        from a trained checkpoint. All DDP ranks must participate.
        No checkpoints, validation history or training logs are written.
    sigma : float
        Inference noise standard deviation.
    steps : int
        Euler interval count.
    camera_batch_size : int
        Camera micro-batch size, from one to six.
    warmup_updates : int
        Full untimed accumulation windows, including initial Adam allocation.
    measured_updates : int
        Full timed optimizer updates.
    validation_batches : int
        Timed rank-zero development batches after one untimed batch.
    inference_repeats : int
        Timed six-camera passes after one untimed pass.

    Returns
    -------
    Dict
        Per-phase latency/memory and a full-horizon projection. Uses the slowest
        rank per update. Validation and purifier inference run only on rank zero.
        Inference uses cached resized RGB, includes transfers and all Euler steps,
        and excludes image decoding, detector execution and visualization.

    Notes
    -----
    This is a cost measurement, not a learned purification test.
    Model/optimizer/scheduler, RNG, loader generators and update count are restored
    even after failure. Only fresh runs are accepted; no resume projection is made.
    Checkpoint I/O, scheduler preemption and future cluster contention are excluded.
    """
    counts = (warmup_updates, measured_updates, validation_batches, inference_repeats)
    if any(type(value) is not int or value < 1 for value in counts):
        raise ValueError("Profiling counts must be positive integers.")
    if type(camera_batch_size) is not int or not 1 <= camera_batch_size <= 6:
        raise ValueError("Camera batch size must be an integer from one to six.")
    if trainer.optimizer_step or trainer._window_images or trainer._batch_offset or trainer.optimizer.state:
        raise ValueError("Profile a fresh trainer before starting or resuming training.")

    accumulation = trainer.train_config.gradient_accumulation_steps
    if len(trainer.train_loader) < (warmup_updates + measured_updates) * accumulation:
        raise ValueError("Training data is too short for the requested full-update probe.")
    if len(trainer.val_loader.dataset) < 6:
        raise ValueError("Profiling requires six development camera images.")

    purifier = GaussianFlowPure(trainer.model_module, trainer.train_config.sigma_max, sigma, steps)
    original = {
        'model': {name: value.detach().cpu().clone() for name, value in trainer.model_module.state_dict().items()},
        'optimizer': copy.deepcopy(trainer.optimizer.state_dict()),
        'scheduler': None if trainer.scheduler is None else copy.deepcopy(trainer.scheduler.state_dict()),
        'training': trainer.model.training,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(trainer.device) if trainer.device.type == 'cuda' else None,
        'train_generator': trainer.train_loader.generator.get_state(),
        'val_generator': trainer.val_loader.generator.get_state()
    }
    try:
        trainer.model.train()
        trainer.optimizer.zero_grad(set_to_none=True)
        iterator = iter(trainer.train_loader)
        durations = []
        for update in range(warmup_updates + measured_updates):
            if update == warmup_updates and trainer.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(trainer.device)

            _synchronize(trainer)
            started = time.perf_counter()
            for micro in range(accumulation):
                images, ids = next(iterator)
                images = images.to(trainer.device, non_blocking=trainer.pin_memory)
                trainer._backward_images(images, ids, micro + 1 == accumulation)

            trainer._apply_update()
            _synchronize(trainer)
            elapsed = time.perf_counter() - started
            if update >= warmup_updates:
                durations.append(elapsed)

            if trainer.rank == 0:
                print(f"Profile update {update + 1}/{warmup_updates + measured_updates}: {elapsed:.3f}s", flush=True)

        local = {'updates_seconds': durations, 'training_memory': _memory(trainer)}
        ranks = [local]
        if trainer.world_size > 1:
            ranks = [None] * trainer.world_size
            dist.all_gather_object(ranks, local)

        validation = {}

        def measure_inference() -> None:
            trainer.model.eval()
            if trainer.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(trainer.device)

            elapsed, count = 0., 0
            iterator = iter(trainer.val_loader)
            with torch.no_grad():
                for index in range(min(validation_batches + 1, len(trainer.val_loader))):
                    if trainer.device.type == 'cuda':
                        torch.cuda.synchronize(trainer.device)

                    started = time.perf_counter()
                    images, ids = next(iterator)
                    images = images.to(trainer.device, non_blocking=trainer.pin_memory)
                    time_values, state, target = trainer._pair(images, ids, validation=True)
                    trainer.criterion(trainer.model_module(time_values, state), target)
                    if trainer.device.type == 'cuda':
                        torch.cuda.synchronize(trainer.device)
                    if index:
                        elapsed += time.perf_counter() - started
                        count += len(images)

                if count == 0:
                    raise ValueError("Validation needs an untimed batch and at least one timed batch.")

                validation.update(seconds_per_image=elapsed / count, images_measured=count, memory=_memory(trainer))
                del images, state, target
                cameras = torch.stack([trainer.val_loader.dataset[index][0] for index in range(6)])
                generator = torch.Generator(device=trainer.device).manual_seed(trainer.train_config.validation_seed)
                noise = torch.randn(cameras.shape, device=trainer.device, generator=generator, dtype=torch.float32)
                inference_seconds, clipping = [], []
                if trainer.device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(trainer.device)

                for repeat in range(inference_repeats + 1):
                    if trainer.device.type == 'cuda':
                        torch.cuda.synchronize(trainer.device)

                    started = time.perf_counter()
                    fractions = []
                    for start in range(0, 6, camera_batch_size):
                        rgb = cameras[start:start + camera_batch_size].to(trainer.device)
                        result = purifier(rgb, noise=noise[start:start + camera_batch_size])
                        fractions.extend(result.clipped_fraction.cpu().tolist())
                        del result, rgb

                    if trainer.device.type == 'cuda':
                        torch.cuda.synchronize(trainer.device)
                    if repeat:
                        inference_seconds.append(time.perf_counter() - started)
                        clipping.append(statistics.mean(fractions))

                validation['six_camera_inference'] = {
                    'seconds': inference_seconds,
                    'mean_seconds': statistics.mean(inference_seconds),
                    'camera_batch_size': camera_batch_size,
                    'clipped_fraction': clipping,
                    'memory': _memory(trainer)
                }

        trainer._on_rank_zero(measure_inference)
        result = [validation]
        if trainer.world_size > 1:
            dist.broadcast_object_list(result, src=0)

        validation = result[0]
        slowest = [max(rank['updates_seconds'][index] for rank in ranks) for index in range(measured_updates)]
        updates_per_epoch = math.ceil(trainer._batches_per_epoch / accumulation)
        updates = updates_per_epoch * trainer.num_epochs
        if trainer.train_config.max_optimizer_steps is not None:
            updates = min(updates, trainer.train_config.max_optimizer_steps)

        validation_passes = updates // updates_per_epoch
        if updates % updates_per_epoch:
            validation_passes += 1
        if trainer._contract['initialization'] is not None:
            validation_passes += 1

        training_seconds = updates * statistics.mean(slowest)
        validation_seconds = validation_passes * len(trainer.val_loader.dataset) * validation['seconds_per_image']
        return {
            'world_size': trainer.world_size,
            'model_class': type(trainer.model_module).__name__,
            'model_parameters': sum(parameter.numel() for parameter in trainer.model_module.parameters()),
            'physical_batch_per_gpu': trainer.batch_size,
            'accumulation_steps': accumulation,
            'effective_batch_size': trainer.batch_size * accumulation * trainer.world_size,
            'training_images': len(trainer.train_loader.dataset),
            'development_images': len(trainer.val_loader.dataset),
            'updates_per_epoch': updates_per_epoch,
            'projected_updates': updates,
            'projected_validation_passes': validation_passes,
            'weight_initialization': trainer._contract['initialization'],
            'mean_update_seconds': statistics.mean(slowest),
            'max_measured_update_seconds': max(slowest),
            'estimated_training_hours': training_seconds / 3600,
            'estimated_validation_hours': validation_seconds / 3600,
            'estimated_total_hours': (training_seconds + validation_seconds) / 3600,
            'slowest_measured_update_scenario_hours': (updates * max(slowest) + validation_seconds) / 3600,
            'devices': ranks,
            'validation': validation,
            'limitations': (
                "Short update probe; no efficacy measurement. Includes terminal and initial validation when applicable. "
                "Excludes startup, checkpoint I/O, "
                "preemption and changing contention. Six-camera timing excludes decode/detector/video. "
                "Phase memory includes resident training optimizer state. No adaptive backward benchmark."
            )
        }
    finally:
        trainer.model_module.load_state_dict(original['model'])
        trainer.optimizer.load_state_dict(original['optimizer'])
        if trainer.scheduler is not None:
            trainer.scheduler.load_state_dict(original['scheduler'])

        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.optimizer_step = 0
        trainer._window_images = 0
        trainer.model.train(original['training'])
        torch.set_rng_state(original['torch_rng'])
        if original['cuda_rng'] is not None:
            torch.cuda.set_rng_state(original['cuda_rng'], trainer.device)

        trainer.train_loader.generator.set_state(original['train_generator'])
        trainer.val_loader.generator.set_state(original['val_generator'])

