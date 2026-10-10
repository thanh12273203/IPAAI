import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from src.configs import BEVFormerExperiment
from src.engine import export_comparison_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export side-by-side nuScenes ground truth and model predictions")

    # Checkpoint and configuration arguments
    parser.add_argument('--config-path', '--config', type=Path, default=Path('configs/train_BEVFormer.yaml'), help="YAML used to locate checkpoints and output directory")
    parser.add_argument('--checkpoint-path', '--checkpoint', type=Path, help="Full trainer checkpoint; defaults to the most recently saved checkpoint")
    parser.add_argument('--dataroot', type=Path, help="Override the saved dataset root")
    parser.add_argument('--scene', help="Validation scene name or token; defaults to the first by name")

    # Video and processing arguments
    parser.add_argument('--output-path', '--output', type=Path, help="New MP4 file; defaults to a timestamped file under outputs/")
    parser.add_argument('--score-threshold', type=float, default=0.3, help="Minimum prediction confidence")
    parser.add_argument('--fps', type=float, default=2.0, help="Playback frames per second")
    parser.add_argument('--max-frames', type=int, help="Limit the segment to its first N keyframes")
    parser.add_argument('--device', default='cpu', help="Inference device, e.g. cpu or cuda:0; CPU leaves training GPUs available")
    parser.add_argument('--cpu-threads', type=int, default=2, help="CPU inference thread limit")
    parser.add_argument('--layout', choices=('comparison', 'bev-camera'), default='comparison', help="Left panel: camera ground truth or BEV comparison; right panel: six-camera predictions")
    return parser.parse_args()


def main(
    config_path: Path,
    checkpoint_path: Optional[Path] = None,
    dataroot: Optional[Path] = None,
    scene: Optional[str] = None,
    output_path: Optional[Path] = None,
    score_threshold: float = 0.3,
    fps: float = 2.0,
    max_frames: Optional[int] = None,
    device: str = 'cpu',
    layout: str = 'comparison'
) -> None:
    # Load configuration and resolve the checkpoint and video destination
    experiment = BEVFormerExperiment.load(config_path)
    if checkpoint_path is None:
        checkpoints = list((Path(experiment.train.logging_dir) / 'BEVFormer' / 'checkpoints').glob('*.pt'))
        if not checkpoints:
            raise FileNotFoundError("No checkpoint found; provide --checkpoint-path.")

        checkpoint_path = max(checkpoints, key=lambda path: path.stat().st_mtime_ns)

    if output_path is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        output_path = Path(experiment.output_dir) / checkpoint_path.stem / f'{layout}-{stamp}.mp4'

    result = export_comparison_video(
        checkpoint_path,
        output_path,
        scene=scene,
        dataroot=dataroot,
        device=device,
        score_threshold=score_threshold,
        fps=fps,
        max_frames=max_frames,
        layout=layout
    )
    print(f"Video saved to {result}\nOpen the MP4 in a video player to compare both panels.")


if __name__ == '__main__':
    # Parse and validate processing settings before launching the export
    args = parse_args()
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive.")

    torch.set_num_threads(args.cpu_threads)
    # One worker preserves chronological BEV state throughout the selected scene
    main(
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        dataroot=args.dataroot,
        scene=args.scene,
        output_path=args.output_path,
        score_threshold=args.score_threshold,
        fps=args.fps,
        max_frames=args.max_frames,
        device=args.device,
        layout=args.layout
    )
