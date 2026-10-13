import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from src.configs import BEVFormerTrainConfig, DataConfig, LossConfig, ModelConfig
from src.engine import (
    BEVFormerTrainer,
    restore_overfit_checkpoint,
    run_overfit,
    select_overfit_samples,
    select_overfit_scene,
    temporal_detection_forward
)
from src.models import BEVFormer
from src.utils import set_seed
from src.utils.data import (
    build_nuscenes_dataloader,
    build_nuscenes_manifest,
    move_batch_to_device,
    save_scene_split_manifest
)
from src.utils.viz import plot_camera_boxes, plot_detection_comparison
from src.contracts import BEVBatch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised memorization check on one to four keyframes or one complete nuScenes training scene.")
    parser.add_argument('--dataroot', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/overfit'))
    parser.add_argument('--log-dir', type=Path, default=Path('logs/overfit'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--sample-indices', type=int, nargs='+', default=[3])
    selection.add_argument('--scene', action='store_true')
    parser.add_argument('--resume-check-step', type=int)
    parser.add_argument('--resume-dir', type=Path)
    parser.add_argument('--steps', type=int, help='Total updates; defaults to 400 per selected frame for new runs or the saved budget on resume.')
    parser.add_argument('--learning-rate', type=float, default=0.0005)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def _save_previews(
    model: BEVFormer,
    batches: Union[List[BEVBatch], DataLoader],
    config: DataConfig,
    directory: Path,
    stage: str,
    indices: Sequence[int]
) -> None:
    model.eval()
    with torch.no_grad():
        for index, raw_batch in enumerate(batches):
            if index not in indices:
                continue

            batch = move_batch_to_device(raw_batch, next(model.parameters()).device)
            outputs = temporal_detection_forward(model, batch)
            predictions = model.detection_head.decode(outputs)[0]
            torch.save({key: value.cpu() for key, value in predictions.items()}, directory / f'{stage}_{index}_predictions.pt')
            bounds = config.center_range
            figure = plot_detection_comparison(
                batch['targets'][0]['boxes'],
                predictions['boxes'],
                target_labels=batch['targets'][0]['labels'],
                predicted_labels=predictions['labels'],
                bev_range=(bounds[0], bounds[1], bounds[3], bounds[4]),
                title=f"{stage}: fixed sample {index}",
                savefig=directory / f'{stage}_{index}_bev.png',
                show=False
            )
            plt.close(figure)
            images = batch['images'][0, -1].cpu()
            images = (images * images.new_tensor(config.std)[None, :, None, None] + images.new_tensor(config.mean)[None, :, None, None]).clamp(0, 1)
            for name, boxes in [('predictions', predictions['boxes']), ('targets', batch['targets'][0]['boxes'])]:
                figure = plot_camera_boxes(
                    images=images,
                    boxes=boxes.cpu(),
                    labels=(predictions if name == 'predictions' else batch['targets'][0])['labels'].cpu(),
                    camera_from_ego=batch['camera_from_ego'][0, -1].cpu(),
                    intrinsics=batch['camera_intrinsics'][0, -1].cpu(),
                    title=f"{stage}: {name}, fixed sample {index}",
                    savefig=directory / f'{stage}_{index}_{name}_cameras.png',
                    show=False
                )
                plt.close(figure)


def main(
    dataroot: Path,
    output_dir: Path,
    sample_indices: Sequence[int],
    steps: Optional[int],
    learning_rate: float,
    device: str,
    precision: str,
    seed: int,
    scene: bool = False,
    resume_check_step: Optional[int] = None,
    resume_dir: Optional[Path] = None,
    log_dir: Path = Path('logs/overfit')
) -> None:
    if resume_dir is not None:
        saved = json.loads((resume_dir / 'run.json').read_text())
        scene = saved['mode'] == 'scene'
        sample_indices = saved['sample_indices']
        steps = saved['steps'] if steps is None else steps
        learning_rate, precision, seed = (saved[name] for name in ('learning_rate', 'precision', 'seed'))
        resume_check_step = None

    if steps is not None and steps < 1:
        raise ValueError("The update budget must be positive.")
    if not scene and (not 1 <= len(sample_indices) <= 4 or len(set(sample_indices)) != len(sample_indices)):
        raise ValueError("Choose one to four distinct fixed sample indices.")
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable.")

    set_seed(seed, deterministic=False)
    torch.set_num_threads(2)
    directory = resume_dir or log_dir / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory.mkdir(parents=True, exist_ok=resume_dir is not None)
    results_dir = Path(saved['output_dir']) if resume_dir is not None else output_dir / directory.name
    results_dir.mkdir(parents=True, exist_ok=resume_dir is not None)
    if resume_dir is None:
        manifest = build_nuscenes_manifest(dataroot, subset_size=2, validation_fraction=0.5, seed=seed)
        manifest_path = save_scene_split_manifest(manifest, directory / 'scene_manifest.json', overwrite=False)
        data_config = DataConfig(
            dataroot=str(dataroot.resolve()),
            manifest_path=str(manifest_path.resolve()),
            image_size=(224, 400),
            seed=seed
        )
    else:
        data_config = DataConfig.load(directory / 'data_config.json')

    model_config = ModelConfig(
        model_dim=64,
        bev_shape=(20, 20),
        ffn_dim=128,
        freeze_batch_norm=False,
        encoder_dropout=0.,
        decoder_dropout=0.,
        num_object_queries=100,
        num_decoder_layers=2,
        decoder_ffn_dim=128,
        max_detections=100
    )
    if resume_dir is not None:
        model_config = ModelConfig.load(directory / 'model_config.json')

    model_config.validate_data_config(data_config)
    loss_config = LossConfig() if resume_dir is None else LossConfig.load(directory / 'loss_config.json')
    loader = build_nuscenes_dataloader(data_config)
    fixed_samples = select_overfit_scene(loader.dataset) if scene else select_overfit_samples(loader.dataset, sample_indices)
    steps = 400 * len(fixed_samples) if steps is None else steps
    shuffle_train = scene if resume_dir is None else saved['shuffle_train']
    if resume_dir is None:
        data_config.save(directory / 'data_config.json')
        model_config.save(directory / 'model_config.json')
        loss_config.save(directory / 'loss_config.json')

    metadata = {
        'mode': 'scene' if scene else 'samples',
        'scene_name': getattr(fixed_samples, 'scene_name', None),
        'sample_indices': list(range(len(fixed_samples))) if scene else list(sample_indices),
        'sample_tokens': fixed_samples.sample_tokens,
        'resume_check_step': resume_check_step,
        'steps': steps,
        'updates_per_frame': steps / len(fixed_samples),
        'shuffle_train': shuffle_train,
        'objective_version': loss_config.objective_version,
        'learning_rate': learning_rate,
        'seed': seed,
        'precision': precision,
        'device': device,
        'torch_version': torch.__version__,
        'diagnostic_only': True
    }
    metadata['output_dir'] = str(results_dir.resolve())
    if resume_dir is None:
        (directory / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')

    print(f"Logs and checkpoints: {directory}", flush=True)
    print(f"Visualizations and results: {results_dir}", flush=True)
    train_config = BEVFormerTrainConfig(
        validation_mode='window',
        optimizer={'name': 'adamw', 'kwargs': {'lr': learning_rate, 'weight_decay': 0.}},
        precision=precision,
        validation_precision='fp32',
        shuffle_train=shuffle_train,
        check_component_gradients=True,
        validate_at_epoch_end=False,
        eval_strategy='steps',
        eval_steps=max(25, len(fixed_samples) * 5) if scene else 25,
        logging_steps=25,
        num_epochs=math.ceil(steps / len(fixed_samples)),
        max_optimizer_steps=steps,
        seed=seed,
        logging_dir=str(directory),
        progress_bar=False
    )

    def make_trainer() -> BEVFormerTrainer:
        return BEVFormerTrainer(
            model=BEVFormer(model_config),
            train_dataset=fixed_samples,
            val_dataset=fixed_samples,
            data_config=data_config,
            config=train_config,
            loss_config=loss_config,
            device=device
        )

    trainer = make_trainer()
    batches = trainer.val_loader
    preview_indices = sorted({0, len(fixed_samples) // 2, len(fixed_samples) - 1}) if scene else list(range(len(fixed_samples)))
    (results_dir / 'previews.json').write_text(
        json.dumps({str(index): fixed_samples.sample_tokens[index] for index in preview_indices}, indent=2) + '\n',
        encoding='utf-8'
    )
    if resume_dir is None:
        _save_previews(trainer.model_module, batches, data_config, results_dir, 'before', preview_indices)
    else:
        checkpoints = list((directory / 'BEVFormer' / 'checkpoints').glob('*.pt'))
        if len(checkpoints) != 1:
            raise ValueError("Expected exactly one resumable checkpoint in the run directory.")

        restore_overfit_checkpoint(trainer, str(checkpoints[0]), results_dir)

    report = run_overfit(trainer, batches, results_dir, resume_check_step, make_trainer)
    if resume_check_step is not None:
        trainer.load_checkpoint(report['checkpoint_path'])

    _save_previews(trainer.model_module, batches, data_config, results_dir, 'after', preview_indices)
    print(json.dumps(report, indent=2), flush=True)
    if not report['passed']:
        raise SystemExit("Overfit acceptance checks failed; inspect report.json and the recorded trainer artifact directory.")


if __name__ == '__main__':
    args = parse_args()
    main(
        dataroot=args.dataroot,
        output_dir=args.output_dir,
        sample_indices=args.sample_indices,
        steps=args.steps,
        learning_rate=args.learning_rate,
        device=args.device,
        precision=args.precision,
        seed=args.seed,
        scene=args.scene,
        resume_check_step=args.resume_check_step,
        resume_dir=args.resume_dir,
        log_dir=args.log_dir
    )
