import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.configs import BEVFormerExperiment
from src.engine import BEVFormerTrainer, estimate_training_runtime
from src.models import BEVFormer
from src.utils import cleanup_ddp, set_seed, setup_ddp
from src.utils.data import (
    ImagePreprocessor,
    NuScenesDataset,
    SceneSplitManifest,
    experiment_scene_manifest,
    load_experiment_partition,
    load_scene_split_manifest
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BEVFormer from YAML config")

    # Model and configuration arguments
    parser.add_argument('--config-path', '--config', type=Path, default=Path('configs/train_BEVFormer.yaml'), help="Path to YAML config")
    parser.add_argument('--checkpoint-path', '--resume', type=Path, help="Checkpoint to restore trainer state")
    parser.add_argument('--seed', type=int, help="Override the data and training random seed")
    parser.add_argument('--check-config', action='store_true', help="Validate and print config without loading data or weights")

    # Runtime estimation arguments
    estimation = parser.add_mutually_exclusive_group()
    estimation.add_argument('--estimate-only', action='store_true', help="Benchmark and print the estimate, then exit without training")
    estimation.add_argument('--skip-runtime-estimate', action='store_true', help="Skip the startup benchmark")
    parser.add_argument('--benchmark-warmup', type=int, default=2, help="Untimed warmup updates")
    parser.add_argument('--benchmark-updates', type=int, default=5, help="Measured optimizer updates")
    parser.add_argument('--benchmark-validation-batches', type=int, default=8, help="Measured validation batches")

    # Processing arguments
    parser.add_argument('--device', help="Override the configured device: auto, cpu, cuda, or cuda:N")
    parser.add_argument('--num-processes', type=int, help="Local worker count; defaults to the configured effective batch with available GPUs, or one CPU worker")
    return parser.parse_args()


def _load_experiment(
    config_path: Path,
    checkpoint_path: Optional[Path],
    seed: Optional[int],
    device: Optional[str]
) -> BEVFormerExperiment:
    experiment = BEVFormerExperiment.load(config_path)
    if checkpoint_path is not None:
        experiment.resume_checkpoint = str(checkpoint_path)
    if seed is not None:
        experiment.data = replace(experiment.data, seed=seed)
        experiment.train = replace(experiment.train, seed=seed)
    if device is not None:
        experiment.device = device

    return experiment


def _save_run_artifacts(
    trainer: BEVFormerTrainer,
    experiment: BEVFormerExperiment,
    manifest: SceneSplitManifest
) -> None:
    prefix = 'resume_' if experiment.resume_checkpoint is not None else ''
    snapshot = asdict(experiment)
    snapshot['train'] = asdict(trainer.train_config)
    snapshot['world_size'] = trainer.world_size
    snapshot['result_dir'] = str(Path(experiment.output_dir) / trainer.run_name)
    (trainer.run_dir / f'{prefix}experiment.json').write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    (trainer.run_dir / 'scene_manifest.json').write_text(json.dumps(manifest.to_dict(), indent=2) + '\n', encoding='utf-8')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    status = subprocess.run(['git', 'status', '--short'], capture_output=True, text=True, check=False)
    (trainer.run_dir / f'{prefix}source.json').write_text(
        json.dumps({'revision': revision.stdout.strip(), 'status': status.stdout}, indent=2) + '\n',
        encoding='utf-8'
    )


def main(
    rank: int,
    world_size: int,
    config_path: Path,
    checkpoint_path: Optional[Path] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    init_method: str = 'env://',
    estimate_only: bool = False,
    skip_runtime_estimate: bool = False,
    benchmark_warmup: int = 2,
    benchmark_updates: int = 5,
    benchmark_validation_batches: int = 8
) -> None:
    started = time.perf_counter()
    # Load configurations and select this worker's device
    experiment = _load_experiment(config_path, checkpoint_path, seed, device)
    effective_batch = experiment.train.batch_size * experiment.train.gradient_accumulation_steps * world_size
    if experiment.effective_batch_size is not None and effective_batch != experiment.effective_batch_size:
        raise ValueError("Worker count and accumulation must match the declared effective batch size.")

    manifest = load_scene_split_manifest(experiment.data.manifest_path)
    if experiment.partition_path is not None:
        partition = load_experiment_partition(experiment.partition_path, experiment.data.dataroot)
        if manifest != experiment_scene_manifest(partition):
            raise ValueError("Detector training manifest must match the frozen train/development partition exactly.")

    requested = experiment.device
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'

    device = torch.device(requested)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        local_rank = int(os.environ.get('LOCAL_RANK', rank))
        if world_size > 1 and device.index not in (None, local_rank):
            raise ValueError("Use device='cuda' or 'auto' for DDP; each worker uses its local rank.")

        device = torch.device('cuda', local_rank if world_size > 1 else device.index or 0)
        torch.cuda.set_device(device)
    elif device.type == 'cpu':
        experiment.train = replace(experiment.train, precision=experiment.cpu_precision, pin_memory=False)
        experiment.data = replace(experiment.data, pin_memory=False)
    else:
        raise ValueError("Training supports CPU and CUDA devices.")

    try:
        # Initialize multi-GPU processing and reproducibility settings
        setup_ddp(rank, world_size, backend='nccl' if device.type == 'cuda' else 'gloo', init_method=init_method, timeout=timedelta(hours=2))
        set_seed(experiment.train.seed, deterministic=False)
        experiment.restore_scheduler_horizon()
        data_config = experiment.data
        model_config = experiment.model
        train_config = experiment.train

        if rank == 0:
            print(f"Preparing {world_size} worker(s): loading metadata and model weights...", flush=True)

        # Create datasets from the existing scene manifest
        if len(manifest.train_scenes) != experiment.train_scenes or len(manifest.validation_scenes) != experiment.validation_scenes:
            raise ValueError("Scene manifest counts differ from the YAML split; the manifest was not changed.")

        dataset_options = {
            'dataroot': data_config.dataroot,
            'manifest': manifest,
            'history_frames': data_config.history_frames,
            'image_transform': ImagePreprocessor(data_config.image_size, data_config.mean, data_config.std),
            'filter_empty_boxes': data_config.filter_empty_boxes
        }
        train_dataset = NuScenesDataset(split='train', **dataset_options)
        val_dataset = NuScenesDataset(split='validation', **dataset_options)

        # Initialize the model; rank zero loads weights before DDP broadcasts them
        model = BEVFormer(model_config, initialize_backbone=experiment.resume_checkpoint is None and rank == 0)
        if world_size > 1:
            initialization = [model.image_encoder.backbone.initialization if rank == 0 else None]
            dist.broadcast_object_list(initialization, src=0)
            model.image_encoder.backbone.initialization = initialization[0]

        # Initialize the trainer
        trainer = BEVFormerTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            data_config=data_config,
            config=train_config,
            loss_config=experiment.loss,
            device=device
        )
        trainer.outputs_dir = experiment.output_dir
        set_seed(train_config.seed + rank, deterministic=False)

        # Resume checkpoint if provided; incompatible state must fail before training
        if experiment.resume_checkpoint is not None:
            trainer.load_checkpoint(experiment.resume_checkpoint)

        trainer.write_run_metadata()
        # Record the run and train the model
        if rank == 0:
            _save_run_artifacts(trainer, experiment, manifest)
            effective_batch = trainer.batch_size * train_config.gradient_accumulation_steps * world_size
            print(f"Run: {trainer.run_dir} | workers={world_size} | effective batch={effective_batch}", flush=True)
            print(f"Per-rank batches/epoch: {len(trainer.train_loader)} | precision={train_config.precision}", flush=True)
            print(f"Latest checkpoint: {trainer.checkpoint_path}", flush=True)

        # Measure the real execution path before committing to the full run
        if not skip_runtime_estimate:
            if rank == 0:
                print("Benchmarking training and validation; temporary updates will be restored.", flush=True)

            estimate = estimate_training_runtime(trainer, benchmark_warmup, benchmark_updates, benchmark_validation_batches)
            estimate['startup_and_probe_hours'] = (time.perf_counter() - started) / 3600
            estimate['estimated_total_hours'] = estimate['estimated_remaining_hours'] + estimate['startup_and_probe_hours']
            estimate['wall_time_budget_hours'] = experiment.wall_time_budget_hours
            estimate['within_budget'] = None if experiment.wall_time_budget_hours is None else estimate['estimated_total_hours'] <= experiment.wall_time_budget_hours
            trainer._write_json('runtime_estimate.json', estimate)
            if rank == 0:
                print(f"Runtime estimate | training={estimate['estimated_training_hours']:.2f}h | validation={estimate['estimated_validation_hours']:.2f}h | total={estimate['estimated_total_hours']:.2f}h", flush=True)
                print(f"P90 training-time scenario: {estimate['p90_training_scenario_hours']:.2f}h plus startup; {estimate['remaining_optimizer_updates']:,} remaining updates.", flush=True)
                if experiment.wall_time_budget_hours is not None:
                    verdict = 'within' if estimate['within_budget'] else 'over'
                    print(f"Allocation: {experiment.wall_time_budget_hours:g}h | estimate is {verdict} budget.", flush=True)

                for entry in estimate['devices']:
                    train_memory = entry['training']['peak_allocated_mib'] / 1024
                    val_memory = entry['validation']['peak_allocated_mib'] / 1024
                    print(f"Rank {entry['training']['rank']} peak allocated: training={train_memory:.2f} GiB, validation={val_memory:.2f} GiB (validation runs on rank 0).", flush=True)

                print(estimate['limitations'], flush=True)
                print(f"Runtime report: {trainer.run_dir / 'runtime_estimate.json'}", flush=True)

            if estimate_only:
                return

        trainer.train()
        if rank == 0:
            print(f"Finished at optimizer update {trainer.optimizer_step}. Latest checkpoint: {trainer.checkpoint_path}", flush=True)
    finally:
        # Clean up distributed processing even when training fails
        cleanup_ddp()


if __name__ == '__main__':
    # Parse and validate configuration before launching workers
    args = parse_args()
    if min(args.benchmark_warmup, args.benchmark_updates, args.benchmark_validation_batches) < 1:
        raise ValueError("Benchmark counts must be positive.")

    experiment = _load_experiment(args.config_path, args.checkpoint_path, args.seed, args.device)
    if args.check_config:
        print(json.dumps(asdict(experiment), indent=2))
    else:
        # torchrun supplies ranks; direct execution spawns local workers
        torchrun = 'RANK' in os.environ
        requested_device = experiment.device
        if requested_device == 'auto':
            requested_device = 'cuda' if torch.cuda.is_available() else 'cpu'

        selected_device = torch.device(requested_device)
        batch_per_worker = experiment.train.batch_size * experiment.train.gradient_accumulation_steps
        preferred_workers = experiment.effective_batch_size // batch_per_worker if experiment.effective_batch_size else 2
        default_workers = min(preferred_workers, torch.cuda.device_count()) if selected_device.type == 'cuda' and selected_device.index is None else 1
        world_size = int(os.environ['WORLD_SIZE']) if torchrun else args.num_processes or default_workers
        if args.num_processes is not None and (args.num_processes < 1 or torchrun):
            raise ValueError("--num-processes must be positive and is only used for direct Python launches.")
        if selected_device.type == 'cuda' and (world_size < 1 or (not torchrun and world_size > torch.cuda.device_count())):
            raise ValueError("Requested more CUDA workers than available GPUs.")
        if world_size > 1 and selected_device.index is not None:
            raise ValueError("Use device='cuda' with multiple workers; select GPUs through CUDA_VISIBLE_DEVICES.")

        if world_size > 1 and not torchrun:
            with TemporaryDirectory(prefix='bevformer-ddp-') as directory:
                mp.spawn(
                    main,
                    args=(
                        world_size,
                        args.config_path,
                        args.checkpoint_path,
                        args.seed,
                        args.device,
                        (Path(directory) / 'rendezvous').as_uri(),
                        args.estimate_only,
                        args.skip_runtime_estimate,
                        args.benchmark_warmup,
                        args.benchmark_updates,
                        args.benchmark_validation_batches
                    ),
                    nprocs=world_size,
                    join=True
                )
        else:
            main(
                rank=int(os.environ['RANK']) if torchrun else 0,
                world_size=world_size,
                config_path=args.config_path,
                checkpoint_path=args.checkpoint_path,
                seed=args.seed,
                device=args.device,
                estimate_only=args.estimate_only,
                skip_runtime_estimate=args.skip_runtime_estimate,
                benchmark_warmup=args.benchmark_warmup,
                benchmark_updates=args.benchmark_updates,
                benchmark_validation_batches=args.benchmark_validation_batches
            )
