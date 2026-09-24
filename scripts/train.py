import argparse
import copy
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

from src.configs import DataConfig, ModelConfig
from src.models import ImageEncoder
from src.utils import set_seed
from src.utils.data import (
    build_nuscenes_dataloader,
    build_nuscenes_manifest,
    load_scene_split_manifest,
    move_batch_to_device,
    save_scene_split_manifest
)
from src.utils.viz import plot_image_features, plot_model_batch, plot_preprocessed_sample, plot_raw_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare nuScenes data and preview shared ResNet18/FPN image features.")
    parser.add_argument('--dataroot', type=Path, default=Path('data'), help="Installed raw nuScenes keyframes and metadata.")
    parser.add_argument('--manifest', type=Path, help="Reuse an existing manifest; otherwise generate a scene split for this run.")
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/data_preparation'))
    parser.add_argument('--log-dir', type=Path, default=Path('logs/data_preparation'))
    parser.add_argument('--subset-size', type=int, default=200)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--image-size', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'), default=(450, 800))
    parser.add_argument('--history-frames', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='cpu', help="Torch device for the prepared batch, e.g. cpu or cuda.")
    parser.add_argument('--example-index', type=int, default=3, help="Training keyframe index for all three preview stages.")
    parser.add_argument('--no-visualizations', action='store_true')
    parser.add_argument('--model-dim', type=int, default=128)
    parser.add_argument('--backbone-checkpoint', type=Path, help="Optional local ResNet18 weights; default is scratch.")
    parser.add_argument('--freeze-batch-norm', action='store_true')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    return parser.parse_args()


def main(
    dataroot: Path,
    manifest: Optional[Path],
    output_dir: Path,
    subset_size: int,
    validation_fraction: float,
    seed: int,
    image_size: Sequence[int],
    history_frames: int,
    batch_size: int,
    num_workers: int,
    device: str,
    example_index: int,
    no_visualizations: bool,
    model_dim: int,
    backbone_checkpoint: Optional[Path],
    freeze_batch_norm: bool,
    precision: str,
    log_dir: Path = Path('logs/data_preparation')
) -> None:
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in the active environment.")

    if precision != 'fp32' and device.type != 'cuda':
        raise ValueError("Mixed-precision feature previews require CUDA; use fp32 on CPU.")
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported by the selected CUDA environment.")

    model_config = ModelConfig(
        model_dim=model_dim,
        backbone_checkpoint=str(backbone_checkpoint.resolve()) if backbone_checkpoint is not None else None,
        freeze_batch_norm=freeze_batch_norm
    )
    config = DataConfig(
        dataroot=str(dataroot.resolve()),
        history_frames=history_frames,
        image_size=tuple(image_size),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == 'cuda',
        seed=seed
    )
    set_seed(config.seed, deterministic=False)

    # Start from unmodified, installed keyframe images and nuScenes metadata.
    # Download/extract the licensed dataset separately before this entry point.
    if manifest is None:
        scene_manifest = build_nuscenes_manifest(
            dataroot=config.dataroot,
            subset_size=subset_size,
            validation_fraction=validation_fraction,
            seed=config.seed
        )
    else:
        scene_manifest = load_scene_split_manifest(manifest)

    run_dir = output_dir / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir.mkdir(parents=True, exist_ok=False)
    artifact_dir = log_dir / run_dir.name
    artifact_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = save_scene_split_manifest(scene_manifest, artifact_dir / 'scene_manifest.json', overwrite=False)
    config = replace(config, manifest_path=str(manifest_path.resolve()))
    config.save(artifact_dir / 'data_config.json')
    model_config.save(artifact_dir / 'model_config.json')
    print(f"Indexing {len(scene_manifest.train_scenes)} training and {len(scene_manifest.validation_scenes)} validation scenes...", flush=True)
    train_loader = build_nuscenes_dataloader(config, split='train')
    validation_loader = build_nuscenes_dataloader(config, split='validation')
    if not 0 <= example_index < len(train_loader.dataset):
        raise ValueError(f"`example_index` must be between 0 and {len(train_loader.dataset) - 1}.")

    # The preview uses the same dataset transform and collator as training.
    sample = train_loader.dataset[example_index]
    preview_batch = train_loader.collate_fn([sample])

    # Optional pipeline visualizations: comment out this block when extending training.
    if not no_visualizations:
        raw_dataset = copy.copy(train_loader.dataset)
        raw_dataset.image_transform = None
        raw_sample = raw_dataset[example_index]
        figure = plot_raw_sample(raw_sample, savefig=run_dir / '01_raw.png', show=False)
        plt.close(figure)
        del raw_sample, raw_dataset

        figure = plot_preprocessed_sample(
            sample,
            config,
            savefig=run_dir / '02_preprocessed.png',
            show=False
        )
        plt.close(figure)
        figures = plot_model_batch(
            preview_batch,
            config,
            savefig=run_dir / '03.png',
            show=False
        )
        for figure in figures.values():
            plt.close(figure)

    # Actual shuffled training batch, including the configured physical batch size.
    batch = move_batch_to_device(next(iter(train_loader)), device)
    image_encoder = ImageEncoder(model_config).to(device)
    image_encoder.eval()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=precision != 'fp32'):
        features = image_encoder(batch['images'][:, -1])
        if not all(torch.isfinite(level).all() for level in features):
            raise RuntimeError("Non-finite image features.")

        # Optional feature preview: the same sample as the preceding pipeline figures.
        if not no_visualizations:
            preview_images = preview_batch['images'][:, -1].to(device)
            preview_features = image_encoder(preview_images)
            figure = plot_image_features(
                images=preview_images,
                features=preview_features,
                config=config,
                initialization=image_encoder.backbone.initialization['source'],
                savefig=run_dir / '04_image_features.png',
                show=False
            )
            plt.close(figure)

    feature_summary = {
        'backbone_initialization': image_encoder.backbone.initialization,
        'fpn_initialization': 'scratch',
        'fpn_strides': [16, 32, 64],
        'feature_shapes': [list(level.shape) for level in features],
        'feature_dtypes': [str(level.dtype) for level in features],
        'precision': precision,
        'seed': config.seed,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'torch_version': str(torch.__version__),
        'mode': 'eval',
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None
    }
    (run_dir / 'feature_summary.json').write_text(json.dumps(feature_summary, indent=2) + '\n', encoding='utf-8')
    summary = {
        'train_samples': len(train_loader.dataset),
        'validation_samples': len(validation_loader.dataset),
        'preview_sample_token': sample['sample_token'],
        'preview_scene_token': sample['scene_token'],
        'preview_frame_tokens': sample['frame_sample_tokens'],
        'batch_sample_tokens': batch['sample_tokens'],
        'image_shape': list(batch['images'].shape),
        'image_dtype': str(batch['images'].dtype),
        'device': str(batch['images'].device),
        'target_counts': [len(target['boxes']) for target in batch['targets']],
        'box_encoding': config.box_encoding,
        'image_encoder_forward': True,
        'model_forward': False
    }
    (run_dir / 'batch_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"Ready: {len(train_loader.dataset)} train / {len(validation_loader.dataset)} validation keyframes.")
    print(f"Batch images: `{list(batch['images'].shape)}`, {batch['images'].dtype}, {batch['images'].device}.")
    print(f"Visualizations and results: {run_dir.resolve()}")
    print(f"Run configuration: {artifact_dir.resolve()}")
    print(f"FPN feature shapes: `{[list(level.shape) for level in features]}`.")
    # This preview uses eval/inference mode. The trainer will call train() and
    # recompute features with gradients for current frames; these tensors are diagnostics.
    # Continue here with BEV attention, the detection head, criterion, and trainer.
    # Use history masks to avoid recurrent updates for padded frames; keep geometry FP32.


if __name__ == '__main__':
    args = parse_args()
    main(
        dataroot=args.dataroot,
        manifest=args.manifest,
        output_dir=args.output_dir,
        subset_size=args.subset_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        image_size=args.image_size,
        history_frames=args.history_frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        example_index=args.example_index,
        no_visualizations=args.no_visualizations,
        model_dim=args.model_dim,
        backbone_checkpoint=args.backbone_checkpoint,
        freeze_batch_norm=args.freeze_batch_norm,
        precision=args.precision,
        log_dir=args.log_dir
    )
