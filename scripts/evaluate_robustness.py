import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from src.configs import RobustnessEvaluationConfig
from src.engine import evaluate_clean_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the clean baseline on a frozen adversarial subset")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/clean.yaml'), help="Evaluation YAML configuration")
    parser.add_argument('--device', help="Override the inference device, e.g. cuda:1")
    parser.add_argument('--subset', choices=('smoke', 'development', 'evaluation'), help="Override the complete-scene subset")
    parser.add_argument('--run-name', help="New run directory name; defaults to a timestamp")
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    subset: Optional[str] = None,
    run_name: Optional[str] = None
) -> None:
    config = RobustnessEvaluationConfig.load(config_path)
    if device is not None:
        config = replace(config, device=device)
    if subset is not None:
        config = replace(config, subset=subset)

    torch.set_num_threads(config.cpu_threads)
    if run_name is None:
        run_name = f"clean-{config.subset}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"

    result = evaluate_clean_reference(config, run_name)
    print(f"Clean reference metrics saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    # A single worker preserves chronological state across complete scenes.
    main(
        config_path=args.config_path,
        device=args.device,
        subset=args.subset,
        run_name=args.run_name
    )
