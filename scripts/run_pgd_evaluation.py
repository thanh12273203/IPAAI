import argparse
from pathlib import Path

from src.engine import run_pgd_evaluation_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate PGD settings on development scenes, freeze, generate evaluation data, and verify replay")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/pgd_sweep_development.yaml'), help="Broader development sweep YAML")
    parser.add_argument('--device', default='cuda:1', help="Device used sequentially for all stages")
    parser.add_argument('--run-name', required=True, help="Unique workflow identifier")
    parser.add_argument('--tolerance', type=float, default=0.005, help="Predeclared mAP tolerance for the faster setting")
    parser.add_argument('--resume', action='store_true', help="Verify and reuse completed development trials; evaluation resumes at scene boundaries")
    return parser.parse_args()


def main(config_path: Path, device: str, run_name: str, tolerance: float = 0.005, resume: bool = False) -> None:
    result = run_pgd_evaluation_workflow(config_path, device, run_name, tolerance, resume)
    print(f"Evaluation generation and replay verification completed: {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        device=args.device,
        run_name=args.run_name,
        tolerance=args.tolerance,
        resume=args.resume
    )
