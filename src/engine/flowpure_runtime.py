import copy
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

import torch
import torch.distributed as dist
from torch import Tensor

from .adversarial_corpus import _candidate, _setup, _write_json
from .flowpure_evaluation import _load_purifier
from .flowpure_trainer import FlowPureTrainer
from .observation_processing import FlowPureObservationProcessor, _process_observation
from .temporal import TemporalBEVState
from ..configs import FlowPureExperiment, GaussianFlowConfig, PGDCorpusConfig
from ..models import GaussianFlowPure
from ..utils.data import artifact_sha256, bevformer_collate_fn, move_batch_to_device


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


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _latency_summary(samples_seconds: Sequence[float]) -> Dict:
    values = [float(item) for item in samples_seconds]
    mean_seconds = statistics.mean(values)
    p95_seconds = float(np.percentile(np.asarray(values, dtype=np.float64), 95))
    return {
        'count': len(values),
        'mean_seconds': mean_seconds,
        'p95_seconds': p95_seconds,
        'mean_ms': mean_seconds * 1000.0,
        'p95_ms': p95_seconds * 1000.0,
        'min_seconds': min(values),
        'max_seconds': max(values),
        'samples_seconds': values
    }


def _benchmark_preloaded_batches(
    detector: torch.nn.Module,
    transform: object,
    purifier_builder: object,
    batches: Sequence[Dict],
    device: torch.device,
    sigmas: Sequence[float],
    step_counts: Sequence[int],
    camera_batch_size: int,
    warmup_frames: int,
    seed: int
) -> Dict:
    measured_batches = list(batches)
    if len(measured_batches) <= warmup_frames:
        raise ValueError("Controlled latency benchmark requires more frames than `warmup_frames`.")

    detector_samples = []
    detector_state = TemporalBEVState()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for index, batch in enumerate(measured_batches):
            _sync_device(device)
            started = time.perf_counter()
            moved = move_batch_to_device(batch, device)
            rgb = moved['images'][:, -1]
            candidate = _candidate(detector, detector_state, moved, rgb, transform)
            detector.detection_head.decode(candidate.output)
            detector_state.commit(candidate)
            _sync_device(device)
            elapsed = time.perf_counter() - started
            if index >= warmup_frames:
                detector_samples.append(elapsed)

    detector_peak_gib = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None
    rows = []
    for sigma in sigmas:
        for steps in step_counts:
            purifier = purifier_builder(float(sigma), int(steps))
            processor = FlowPureObservationProcessor(purifier, seed, camera_batch_size)
            purifier_only = []
            combined = []
            state = TemporalBEVState()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)

            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                for index, batch in enumerate(measured_batches):
                    _sync_device(device)
                    started = time.perf_counter()
                    moved = move_batch_to_device(batch, device)
                    rgb = moved['images'][:, -1]
                    processed = _process_observation(processor, rgb, moved)
                    _sync_device(device)
                    purifier_elapsed = time.perf_counter() - started
                    candidate = _candidate(detector, state, moved, processed.images, transform)
                    detector.detection_head.decode(candidate.output)
                    state.commit(candidate)
                    _sync_device(device)
                    total_elapsed = time.perf_counter() - started
                    if index >= warmup_frames:
                        purifier_only.append(purifier_elapsed)
                        combined.append(total_elapsed)

            rows.append({
                'sigma': float(sigma),
                'steps': int(steps),
                'purifier_only': _latency_summary(purifier_only),
                'purifier_plus_detector': _latency_summary(combined),
                'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None,
                'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2 ** 30 if device.type == 'cuda' else None
            })

    return {
        'detector_only': _latency_summary(detector_samples),
        'detector_peak_allocated_gib': detector_peak_gib,
        'candidates': rows
    }


@torch.no_grad()
def measure_flowpure_latency(
    config: PGDCorpusConfig,
    experiment: FlowPureExperiment,
    checkpoint: Path,
    destination: Path,
    *,
    sigmas: Sequence[float] = (0.025, 0.05, 0.1, 0.2),
    step_counts: Sequence[int] = (2, 5, 10),
    warmup_frames: int = 5,
    measured_frames: int = 30,
    seed: int = 42,
    scene_names: Optional[Sequence[str]] = None
) -> Path:
    """
    Measure controlled per-keyframe purifier and purifier-plus-detector latency.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen detector source, scene partition and device settings.
    experiment : FlowPureExperiment
        Frozen purifier architecture, `sigma_max` and camera batch size.
    checkpoint : Path
        FlowPure weights with sibling run metadata.
    destination : Path
        New JSON destination; existing files are never overwritten.
    sigmas : Sequence[float]
        Inference Gaussian standard deviations to benchmark.
    step_counts : Sequence[int]
        Euler interval counts to benchmark, e.g. `(2, 5, 10)`.
    warmup_frames : int
        Untimed chronological keyframes preceding measurement.
    measured_frames : int
        Timed chronological keyframes after warmup.
    seed : int
        Paired sample/camera noise seed used during purification.
    scene_names : Sequence[str], optional
        Complete scenes from the configured subset to preload in chronological
        order. Omission uses scenes in partition order until enough frames exist.

    Returns
    -------
    Path
        Controlled latency JSON with mean and p95 timings, hardware and scope.

    Notes
    -----
    Resized RGB tensors and calibration are preloaded to CPU memory before
    timing so disk I/O and JPEG decoding stay outside inference latency.
    Timed spans include CPU-to-device transfer, paired noise generation,
    purifier Euler steps, detector normalization, chronological BEV forward,
    box decoding, state commitment and CUDA synchronization. Metric
    accumulation and video encoding are excluded.
    """
    checkpoint = Path(checkpoint)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Latency report already exists: {destination}")
    if type(warmup_frames) is not int or warmup_frames < 1:
        raise ValueError("`warmup_frames` must be a positive integer.")
    if type(measured_frames) is not int or measured_frames < 1:
        raise ValueError("`measured_frames` must be a positive integer.")
    if not sigmas or not step_counts:
        raise ValueError("Provide at least one sigma and one step count.")

    validated_sigmas = []
    for sigma in sigmas:
        GaussianFlowConfig(sigma_max=experiment.flow.sigma_max, sigma=float(sigma), steps=1)
        validated_sigmas.append(float(sigma))

    validated_steps = []
    for steps in step_counts:
        GaussianFlowConfig(sigma_max=experiment.flow.sigma_max, sigma=0.0, steps=int(steps))
        validated_steps.append(int(steps))

    if experiment.allow_tf32:
        raise ValueError("Controlled FlowPure latency benchmarking requires strict FP32 with TF32 disabled.")

    source, partition, inference, transform = _setup(config)
    device = torch.device(config.evaluation.device)
    if tuple(inference.data_config.image_size) != tuple(experiment.data.image_size):
        raise ValueError("Detector and purifier image sizes differ.")

    subset_scenes = partition[f'{config.evaluation.subset}_scenes']
    if scene_names is None:
        selected_scene_tokens = [scene['token'] for scene in subset_scenes]
        selected_names = [scene['name'] for scene in subset_scenes]
    else:
        known = {scene['name']: scene['token'] for scene in subset_scenes}
        requested = list(scene_names)
        if not requested or len(set(requested)) != len(requested) or any(name not in known for name in requested):
            raise ValueError("Selected scenes must be unique names from the configured subset.")

        selected_scene_tokens = [known[name] for name in requested]
        selected_names = requested

    total_needed = warmup_frames + measured_frames
    selected_set = set(selected_scene_tokens)
    indices = [
        idx for idx, token in enumerate(inference.dataset.sample_tokens)
        if inference.dataset.samples[token]['scene_token'] in selected_set
    ]
    if len(indices) < total_needed:
        raise ValueError("Selected scenes do not contain enough keyframes for warmup plus measurement.")

    chosen_indices = indices[:total_needed]
    preloaded_batches = [
        bevformer_collate_fn([inference.dataset[idx]], inference.data_config)
        for idx in chosen_indices
    ]
    base_purifier = _load_purifier(experiment, checkpoint, device, config.evaluation.manifest_path)
    velocity_model = base_purifier.velocity_model.eval().requires_grad_(False)
    inference.model.eval().requires_grad_(False)

    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started_wall = time.perf_counter()
    try:
        measured = _benchmark_preloaded_batches(
            detector=inference.model,
            transform=transform,
            purifier_builder=lambda sigma, steps: GaussianFlowPure(
                velocity_model,
                sigma_max=experiment.flow.sigma_max,
                sigma=sigma,
                steps=steps
            ).to(device).eval().requires_grad_(False),
            batches=preloaded_batches,
            device=device,
            sigmas=validated_sigmas,
            step_counts=validated_steps,
            camera_batch_size=experiment.evaluation.camera_batch_size,
            warmup_frames=warmup_frames,
            seed=seed
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32

    wall_seconds = time.perf_counter() - started_wall
    used_tokens = [batch['sample_tokens'][0] for batch in preloaded_batches]
    used_scenes = sorted({batch['scene_tokens'][0] for batch in preloaded_batches})
    report = {
        'schema': 'flowpure_controlled_latency_v1',
        'status': 'complete',
        'measured_utc': datetime.now(timezone.utc).isoformat(),
        'subset': config.evaluation.subset,
        'selected_scene_names': selected_names,
        'used_scene_tokens': used_scenes,
        'warmup_frames': warmup_frames,
        'measured_frames': measured_frames,
        'warmup_sample_tokens': used_tokens[:warmup_frames],
        'measured_sample_tokens': used_tokens[warmup_frames:],
        'seed': seed,
        'sigma_max': experiment.flow.sigma_max,
        'sigmas': validated_sigmas,
        'step_counts': validated_steps,
        'camera_batch_size': experiment.evaluation.camera_batch_size,
        'precision': 'fp32',
        'tf32_enabled': False,
        'hardware': {
            'device': str(device),
            'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
            'platform': platform.platform(),
            'torch_version': str(torch.__version__),
            'cuda_version': torch.version.cuda,
            'cpu_threads': torch.get_num_threads()
        },
        'provenance': {
            'detector_checkpoint_sha256': source['checkpoint_sha256'],
            'detector_contract_sha256': source['contract_sha256'],
            'purifier_checkpoint_sha256': artifact_sha256(checkpoint)
        },
        'scope': {
            'included': [
                'host_to_device_transfer_of_resized_rgb_and_calibration',
                'paired_gaussian_noise_draw',
                'purifier_all_six_cameras_euler_integration_and_final_clamp',
                'detector_imagenet_normalization_chronological_forward_decode_and_state_commit',
                'cuda_synchronization'
            ],
            'excluded': [
                'disk_io_and_jpeg_decoding',
                'resize_preprocessing',
                'metric_accumulation',
                'video_encoding'
            ]
        },
        'wall_seconds': wall_seconds,
        **measured
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json(destination, report)
    return destination

