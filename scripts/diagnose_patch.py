import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.configs import PatchDiagnosticConfig
from src.engine import evaluate_patch_scenes, run_patch_diagnostic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare optimized, random-texture, and constant-color patches on single-camera and joint development views")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/patch.yaml'), help="Patch diagnostic YAML")
    parser.add_argument('--device', help="Override execution device, e.g. cuda:2")
    parser.add_argument('--run-name', help="New output directory name")
    parser.add_argument('--scenes', nargs='+', help="Evaluate these complete development scenes instead of one diagnostic frame")
    parser.add_argument('--frame-indices', nargs='+', type=int, help="Restrict scene metrics to these frames, retaining preceding clean history")
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    run_name: Optional[str] = None,
    scenes: Optional[List[str]] = None,
    frame_indices: Optional[List[int]] = None
) -> None:
    config = PatchDiagnosticConfig.load(config_path)
    if device is not None:
        config = replace(config, evaluation=replace(config.evaluation, device=device))
    if scenes is not None or frame_indices is not None:
        config = replace(
            config,
            scenes=tuple(scenes) if scenes is not None else config.scenes,
            frame_indices=tuple(frame_indices) if frame_indices is not None else config.frame_indices
        )
    if run_name is None:
        prefix = 'patch-scenes' if config.scenes else 'patch-frame'
        run_name = f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"

    result = evaluate_patch_scenes(config, run_name) if config.scenes else run_patch_diagnostic(config, run_name)
    print(f"Patch results saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        device=args.device,
        run_name=args.run_name,
        scenes=args.scenes,
        frame_indices=args.frame_indices
    )
