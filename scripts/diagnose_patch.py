import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.configs import PatchDiagnosticConfig
from src.engine import evaluate_patch_scenes, run_patch_diagnostic, summarize_patch_calibrations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare optimized patches and equal-mask controls under explicit camera-selection policies")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/patch.yaml'), help="Patch diagnostic YAML")
    parser.add_argument('--device', help="Override execution device, e.g. cuda:2")
    parser.add_argument(
        '--selection-policy',
        choices=('front', 'all_cameras', 'paired', 'legacy_paired'),
        help="Select independent front, all-camera, paired, or historical paired eligibility"
    )
    parser.add_argument('--run-name', help="New output directory name")
    parser.add_argument('--scenes', nargs='+', help="Evaluate these complete development scenes instead of one diagnostic frame")
    parser.add_argument('--frame-indices', nargs='+', type=int, help="Restrict scene metrics to these frames, retaining preceding clean history")
    parser.add_argument('--iterations', type=int, help="Override patch updates per restart for development calibration")
    parser.add_argument('--step-size', type=float, help="Override the patch step size in RGB [0, 1] units")
    parser.add_argument('--restarts', type=int, help="Override patch restart count for development calibration")
    parser.add_argument('--compare-reports', nargs='+', type=Path, help="Compare completed paired calibration metrics.json files")
    parser.add_argument('--comparison-output', type=Path, help="New JSON destination for the paired calibration comparison")
    parser.add_argument(
        '--eligibility-only',
        action='store_true',
        help="Survey all four target-selection policies from shared clean predictions without optimizing patches"
    )
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    run_name: Optional[str] = None,
    scenes: Optional[List[str]] = None,
    frame_indices: Optional[List[int]] = None,
    eligibility_only: bool = False,
    iterations: Optional[int] = None,
    step_size: Optional[float] = None,
    restarts: Optional[int] = None,
    compare_reports: Optional[List[Path]] = None,
    comparison_output: Optional[Path] = None,
    selection_policy: Optional[str] = None
) -> None:
    if compare_reports is not None:
        if comparison_output is None or comparison_output.exists():
            raise ValueError("Provide a new --comparison-output path for report comparison.")
        if eligibility_only or any(value is not None for value in (
            device, run_name, scenes, frame_indices, iterations, step_size, restarts, selection_policy
        )):
            raise ValueError("Report comparison cannot also run or override a patch experiment.")

        summary = summarize_patch_calibrations(compare_reports)
        comparison_output.parent.mkdir(parents=True, exist_ok=True)
        comparison_output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f"Paired calibration comparison saved to {comparison_output}")
        return
    if comparison_output is not None:
        raise ValueError("--comparison-output requires --compare-reports.")

    config = PatchDiagnosticConfig.load(config_path)
    overrides = {
        key: value for key, value in (
            ('iterations', iterations), ('step_size', step_size), ('restarts', restarts),
            ('selection_policy', selection_policy)
        ) if value is not None
    }
    if overrides:
        config = replace(config, **overrides)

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

    if eligibility_only and not config.scenes:
        raise ValueError("Eligibility surveys require --scenes or a configured scene schedule.")

    result = evaluate_patch_scenes(
        config,
        run_name,
        eligibility_only=eligibility_only
    ) if config.scenes else run_patch_diagnostic(config, run_name)
    print(f"Patch results saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        device=args.device,
        run_name=args.run_name,
        scenes=args.scenes,
        frame_indices=args.frame_indices,
        eligibility_only=args.eligibility_only,
        iterations=args.iterations,
        step_size=args.step_size,
        restarts=args.restarts,
        compare_reports=args.compare_reports,
        comparison_output=args.comparison_output,
        selection_policy=args.selection_policy
    )
