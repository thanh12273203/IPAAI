import argparse
import json
from pathlib import Path
from typing import List, Optional

from src.configs import PatchDiagnosticConfig
from src.engine import prepare_patch_corpus, run_patch_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume full development patch localization evaluation")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/patch.yaml'), help="Base patch YAML")
    parser.add_argument(
        '--decision-path',
        type=Path,
        default=Path('outputs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/decision.json'),
        help="Confirmed development strength decision"
    )
    parser.add_argument(
        '--coverage-path',
        type=Path,
        default=Path('outputs/adversarial/bevformer_r50_epoch16/patch-coverage-development-20261015/metrics.json'),
        help="Full clean development coverage survey"
    )
    parser.add_argument('--run-name', help="New corpus directory name")
    parser.add_argument('--plan-path', type=Path, help="Resume an existing corpus plan")
    parser.add_argument('--devices', nargs='+', default=['cuda:1', 'cuda:2'], help="Distinct CUDA worker devices")
    parser.add_argument('--prepare-only', action='store_true', help="Freeze the schedule and print estimates without generation")
    return parser.parse_args()


def main(
    config_path: Path,
    decision_path: Path,
    coverage_path: Path,
    run_name: Optional[str],
    plan_path: Optional[Path],
    devices: List[str],
    prepare_only: bool
) -> None:
    if (plan_path is None) == (run_name is None):
        raise ValueError("Specify either --run-name or --plan-path.")

    if plan_path is None:
        plan_path = prepare_patch_corpus(
            config=PatchDiagnosticConfig.load(config_path),
            decision_path=decision_path,
            coverage_path=coverage_path,
            run_name=run_name
        )

    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    estimate = plan['estimate']
    hours = estimate['gpu_hours'] / max(1, len(devices))
    gib = estimate['artifact_and_report_bytes'] / 2**30
    print(f"Frozen patch corpus: {plan_path}", flush=True)
    print(f"Full-run estimate: {hours:.1f} hours on {len(devices)} GPUs; {gib:.1f} GiB of artifacts/reports.", flush=True)
    print(estimate['method'], flush=True)
    if not prepare_only:
        result = run_patch_corpus(plan_path, devices)
        print(f"Verified patch corpus results: {result}", flush=True)


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        decision_path=args.decision_path,
        coverage_path=args.coverage_path,
        run_name=args.run_name,
        plan_path=args.plan_path,
        devices=args.devices,
        prepare_only=args.prepare_only
    )
