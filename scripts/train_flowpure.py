import argparse
import json
import os
import subprocess
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
import torch.multiprocessing as mp

from src.configs import FlowPureExperiment
from src.engine import FlowPureTrainer, profile_flowpure
from src.models import build_flow_velocity_model
from src.utils import cleanup_ddp, set_seed, setup_ddp
from src.utils.data import FlowPureDataset, artifact_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile or train Gaussian FlowPure from YAML")
    parser.add_argument('--config-path', '--config', type=Path, default=Path('configs/sanitization/flowpure.yaml'), help="Path to the FlowPure YAML configuration")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--checkpoint-path', '--resume', type=Path, help="Restore a training checkpoint with --train")
    initialization.add_argument('--init-weights', type=Path, help="Initialize compatible weights with fresh optimization state")
    parser.add_argument('--check-config', action='store_true', help="Validate and print resolved settings without loading data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--profile-only', action='store_true', help="Measure cost and exit; this is the default")
    mode.add_argument('--train', action='store_true', help="Start training with the reviewed settings")
    parser.add_argument('--device', help="Override auto, cpu, cuda or cuda:N")
    parser.add_argument('--dataroot', type=Path, help="Override the installed nuScenes root")
    parser.add_argument('--batch-size', type=int, help="Override physical images per process; accumulation is resolved")
    parser.add_argument('--num-processes', type=int, help="Local process count; defaults to one, or torchrun's world size")
    parser.add_argument('--benchmark-warmup', type=int, default=1, help="Untimed complete optimizer updates")
    parser.add_argument('--benchmark-updates', type=int, default=3, help="Timed complete optimizer updates")
    parser.add_argument('--benchmark-validation-batches', type=int, default=6, help="Timed development batches")
    return parser.parse_args()


def _load_experiment(
    config_path: Path,
    device: Optional[str],
    dataroot: Optional[Path],
    batch_size: Optional[int]
) -> FlowPureExperiment:
    experiment = FlowPureExperiment.load(config_path)
    if device is not None:
        experiment = replace(experiment, device=device)
    if dataroot is not None:
        experiment.data = replace(experiment.data, dataroot=str(dataroot))
    if batch_size is not None:
        experiment.train = replace(experiment.train, batch_size=batch_size)

    return experiment


def _save_snapshot(trainer: FlowPureTrainer, experiment: FlowPureExperiment, profile_only: bool) -> None:
    directory = Path(trainer.log_dir) / trainer.run_name
    snapshot = asdict(experiment)
    snapshot['train'] = asdict(trainer.train_config)
    snapshot['world_size'] = trainer.world_size
    snapshot['profile_only'] = profile_only
    prefix = 'profile_' if profile_only else 'training_'
    (directory / f'{prefix}experiment.json').write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    files = sorted(Path('src').rglob('*.py')) + [Path(__file__).resolve()]
    source = {
        'revision': revision.stdout.strip(),
        'torch_version': str(torch.__version__),
        'cuda_version': torch.version.cuda,
        'file_sha256': {str(path): artifact_sha256(path) for path in files}
    }
    (directory / f'{prefix}source.json').write_text(json.dumps(source, indent=2) + '\n', encoding='utf-8')


def main(
    rank: int,
    world_size: int,
    config_path: Path,
    checkpoint_path: Optional[Path] = None,
    device: Optional[str] = None,
    dataroot: Optional[Path] = None,
    batch_size: Optional[int] = None,
    init_method: str = 'env://',
    profile_only: bool = True,
    benchmark_warmup: int = 1,
    benchmark_updates: int = 3,
    benchmark_validation_batches: int = 6,
    initial_weights_path: Optional[Path] = None
) -> None:
    experiment = _load_experiment(config_path, device, dataroot, batch_size)
    if checkpoint_path is not None and initial_weights_path is not None:
        raise ValueError("Weight initialization and checkpoint resume are mutually exclusive.")
    if checkpoint_path is not None and profile_only:
        raise ValueError("Profiling requires fresh optimization state; --resume requires --train.")
    if initial_weights_path is not None:
        manifest = json.loads(Path(experiment.data.manifest_path).read_text(encoding='utf-8'))
        if manifest.get('protocol') == 'nuscenes_700_50_100_v1':
            raise ValueError("The experiment protocol forbids --init-weights; only same-run resume is allowed.")

    requested = experiment.device
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'

    selected = torch.device(requested)
    if selected.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        local_rank = int(os.environ.get('LOCAL_RANK', rank))
        if world_size > 1 and selected.index is not None:
            raise ValueError("Select GPUs through CUDA_VISIBLE_DEVICES and use device=cuda for DDP.")

        selected = torch.device('cuda', local_rank if world_size > 1 else selected.index or 0)
        torch.cuda.set_device(selected)

    torch.set_num_threads(experiment.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = experiment.allow_tf32
    torch.backends.cudnn.allow_tf32 = experiment.allow_tf32
    try:
        setup_ddp(
            rank,
            world_size,
            backend='nccl' if selected.type == 'cuda' else 'gloo',
            init_method=init_method,
            timeout=timedelta(hours=2)
        )
        set_seed(experiment.train.seed, deterministic=False)
        train_config = experiment.resolve_train(world_size)
        if selected.type == 'cpu':
            train_config = replace(train_config, pin_memory=False)

        if rank == 0:
            print("Loading clean training/development cameras; evaluation scenes remain held out.", flush=True)

        dataset_options = asdict(experiment.data)
        train_dataset = FlowPureDataset(split='train', **dataset_options)
        val_dataset = FlowPureDataset(split='development', **dataset_options)
        model = build_flow_velocity_model(experiment.model)
        trainer = FlowPureTrainer(model, train_dataset, val_dataset, train_config, device=selected)
        if checkpoint_path is not None:
            trainer.load_checkpoint(str(checkpoint_path))
        elif initial_weights_path is not None:
            trainer.initialize_weights(initial_weights_path)

        trainer.write_run_metadata()
        trainer._on_rank_zero(lambda: _save_snapshot(trainer, experiment, profile_only))
        if rank == 0:
            print(
                f"Physical batch {trainer.batch_size} x {world_size} ranks x "
                f"accumulation {train_config.gradient_accumulation_steps} = {experiment.effective_batch_size} images.",
                flush=True
            )
            print(f"Run metadata: {Path(trainer.log_dir) / trainer.run_name}", flush=True)

        if profile_only:
            report = profile_flowpure(
                trainer,
                sigma=experiment.flow.sigma,
                steps=experiment.flow.steps,
                camera_batch_size=experiment.evaluation.camera_batch_size,
                warmup_updates=benchmark_warmup,
                measured_updates=benchmark_updates,
                validation_batches=benchmark_validation_batches
            )
            report['wall_time_budget_hours'] = experiment.wall_time_budget_hours
            report['within_budget'] = (
                None if experiment.wall_time_budget_hours is None
                else report['estimated_total_hours'] <= experiment.wall_time_budget_hours
            )
            destination = Path(experiment.evaluation.output_dir) / trainer.run_name / 'runtime_estimate.json'

            def save_report() -> None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
                print(json.dumps(report, indent=2), flush=True)
                print(f"Runtime report: {destination}", flush=True)
                print("Profiling finished; temporary updates were restored. Full training was not started.", flush=True)

            trainer._on_rank_zero(save_report)
            return

        if initial_weights_path is not None:
            initial_metrics = trainer.evaluate()
            initial_report = {'validation': initial_metrics, 'time_bins': trainer.validation_bins}
            trainer._on_rank_zero(lambda: (Path(trainer.log_dir) / trainer.run_name / 'initial_validation.json').write_text(
                json.dumps(initial_report, indent=2) + '\n',
                encoding='utf-8'
            ))
            if rank == 0:
                print(f"Initial fixed-noise development CFM: {initial_metrics['loss']:.8f}", flush=True)

        trainer.train()
        if trainer._limit_reached() or trainer._epoch >= trainer.num_epochs:
            final_weights = trainer.export_final()
            if rank == 0:
                print(f"Final validated weights: {final_weights}", flush=True)

        if rank == 0:
            print(f"Stopped at update {trainer.optimizer_step}. Latest checkpoint: {trainer.checkpoint_path}", flush=True)
    finally:
        cleanup_ddp()


if __name__ == '__main__':
    args = parse_args()
    if min(args.benchmark_warmup, args.benchmark_updates, args.benchmark_validation_batches) < 1:
        raise ValueError("Benchmark counts must be positive.")
    if args.checkpoint_path is not None and not args.train:
        raise ValueError("--resume requires --train.")

    experiment = _load_experiment(args.config_path, args.device, args.dataroot, args.batch_size)
    torchrun = 'RANK' in os.environ
    if args.num_processes is not None and (args.num_processes < 1 or torchrun):
        raise ValueError("--num-processes must be positive and is only for direct launches.")

    world_size = int(os.environ['WORLD_SIZE']) if torchrun else args.num_processes or 1
    if not args.check_config:
        requested = experiment.device
        if requested == 'auto':
            requested = 'cuda' if torch.cuda.is_available() else 'cpu'

        selected = torch.device(requested)
        if selected.type == 'cuda' and not torchrun and world_size > torch.cuda.device_count():
            raise ValueError("Requested more CUDA processes than visible GPUs.")
        if world_size > 1 and selected.index is not None:
            raise ValueError("Use device=cuda with multiple processes and select GPUs through CUDA_VISIBLE_DEVICES.")

    if args.check_config:
        resolved = asdict(experiment)
        resolved['train'] = asdict(experiment.resolve_train(world_size))
        resolved['world_size'] = world_size
        print(json.dumps(resolved, indent=2))
    elif world_size > 1 and not torchrun:
        with TemporaryDirectory(prefix='flowpure-ddp-') as directory:
            mp.spawn(
                main,
                args=(
                    world_size,
                    args.config_path,
                    args.checkpoint_path,
                    args.device,
                    args.dataroot,
                    args.batch_size,
                    (Path(directory) / 'rendezvous').as_uri(),
                    not args.train,
                    args.benchmark_warmup,
                    args.benchmark_updates,
                    args.benchmark_validation_batches,
                    args.init_weights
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
            device=args.device,
            dataroot=args.dataroot,
            batch_size=args.batch_size,
            profile_only=not args.train,
            benchmark_warmup=args.benchmark_warmup,
            benchmark_updates=args.benchmark_updates,
            benchmark_validation_batches=args.benchmark_validation_batches,
            initial_weights_path=args.init_weights
        )

