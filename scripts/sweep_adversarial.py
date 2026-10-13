import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from src.configs import PGDSweepConfig
from src.engine import run_pgd_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PGD strength on fixed development frames")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/pgd_sweep.yaml'), help="Sweep YAML settings")
    parser.add_argument('--device', help="Override execution device, e.g. cuda:1")
    parser.add_argument('--run-name', help="New artifact directory name; defaults to a timestamp")
    parser.add_argument('--resume', action='store_true', help="Verify and reuse completed trials from an interrupted sweep")
    return parser.parse_args()


def main(config_path: Path, device: Optional[str] = None, run_name: Optional[str] = None, resume: bool = False) -> None:
    config = PGDSweepConfig.load(config_path)
    if device is not None:
        config = replace(config, evaluation=replace(config.evaluation, device=device))

    torch.set_num_threads(config.evaluation.cpu_threads)
    if resume and run_name is None:
        raise ValueError("Sweep resume requires an explicit run name.")

    if run_name is None:
        run_name = f"pgd-sweep-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"

    result = run_pgd_sweep(config, run_name, resume=resume)
    print(f"Sweep results saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        device=args.device,
        run_name=args.run_name,
        resume=args.resume
    )
