import argparse
from pathlib import Path
from typing import List, Optional

from src.configs import PatchDiagnosticConfig
from src.engine import prepare_patch_calibration, run_patch_calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run clean-stratified patch strength confirmation and separate spatial budgets")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/patch.yaml'), help="Base patch YAML")
    parser.add_argument(
        '--coverage-path',
        type=Path,
        default=Path('outputs/adversarial/bevformer_r50_epoch16/patch-coverage-development-20261015/metrics.json'),
        help="Verified full development coverage report"
    )
    parser.add_argument(
        '--previous-decision-path',
        type=Path,
        default=Path('outputs/adversarial/bevformer_r50_epoch16/patch-calibration-development-20261014/decision.json'),
        help="Historical decision whose scenes are excluded from new confirmation"
    )
    parser.add_argument('--run-name', help="New study parent directory name")
    parser.add_argument('--plan-path', type=Path, help="Execute or resume an existing frozen plan")
    parser.add_argument('--devices', nargs='+', default=['cuda:1', 'cuda:2'], help="One worker per listed GPU")
    parser.add_argument('--calibration-count', type=int, default=8, help="Clean-selected calibration scenes per policy")
    parser.add_argument('--confirmation-count', type=int, default=4, help="Separate confirmation scenes per policy")
    parser.add_argument('--prepare-only', action='store_true', help="Freeze the schedule without launching attacks")
    return parser.parse_args()


def main(
    config_path: Path,
    coverage_path: Path,
    previous_decision_path: Path,
    run_name: Optional[str],
    plan_path: Optional[Path],
    devices: List[str],
    calibration_count: int,
    confirmation_count: int,
    prepare_only: bool
) -> None:
    if (plan_path is None) == (run_name is None):
        raise ValueError("Specify either a new --run-name or an existing --plan-path.")

    if plan_path is None:
        plan_path = prepare_patch_calibration(
            config=PatchDiagnosticConfig.load(config_path),
            coverage_path=coverage_path,
            previous_decision_path=previous_decision_path,
            run_name=run_name,
            calibration_count=calibration_count,
            confirmation_count=confirmation_count
        )

    print(f"Frozen calibration plan: {plan_path}", flush=True)
    if not prepare_only:
        result = run_patch_calibration(plan_path, devices)
        print(f"Patch strength results: {result}", flush=True)


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        coverage_path=args.coverage_path,
        previous_decision_path=args.previous_decision_path,
        run_name=args.run_name,
        plan_path=args.plan_path,
        devices=args.devices,
        calibration_count=args.calibration_count,
        confirmation_count=args.confirmation_count,
        prepare_only=args.prepare_only
    )
