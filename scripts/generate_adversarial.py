import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch

from src.configs import PGDCorpusConfig, PGDDiagnosticConfig, PGDSweepConfig
from src.engine import (
    generate_adversarial_corpus,
    report_adversarial_phases,
    report_pgd_repeats,
    run_parallel_pgd_corpus,
    run_pgd_diagnostic,
    run_pgd_evaluation_workflow,
    run_pgd_sweep,
    verify_adversarial_corpus
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate, calibrate, replay, and report saved PGD experiments")
    commands = parser.add_subparsers(dest='command', required=True)
    descriptions = {
        'diagnostic': "Compare one development frame against clean and random-noise controls",
        'parallel-corpus': "Generate complete scene shards on several GPUs and verify replay",
        'corpus': "Generate complete scene corpora, optionally resuming completed scenes",
        'replay': "Verify predictions and metrics from a completed corpus",
        'report-phases': "Report attack and recovery phases from saved corpus predictions",
        'sweep': "Compare PGD settings on fixed development frames",
        'workflow': "Confirm development settings, freeze, generate evaluation data, and verify replay"
    }
    defaults = {
        'diagnostic': Path('configs/adversarial/pgd.yaml'),
        'sweep': Path('configs/adversarial/pgd_sweep.yaml'),
        'workflow': Path('configs/adversarial/pgd_sweep_development.yaml')
    }
    for command, description in descriptions.items():
        subparser = commands.add_parser(command, help=description, description=description)
        subparser.add_argument(
            '--config-path',
            type=Path,
            default=defaults.get(command),
            required=command not in defaults,
            help="YAML settings for this operation"
        )
        subparser.add_argument('--device', help="Override execution device, e.g. cuda:1")
        subparser.add_argument(
            '--run-name',
            required=command in ('replay', 'report-phases', 'workflow'),
            help="Run identifier; required when reading existing results"
        )
        if command in ('corpus', 'parallel-corpus', 'sweep', 'workflow'):
            subparser.add_argument('--resume', action='store_true', help="Verify and reuse completed work")
        if command == 'parallel-corpus':
            subparser.add_argument('--devices', nargs='+', required=True, help="Distinct CUDA worker devices")

        if command == 'workflow':
            subparser.set_defaults(device='cuda:1')
            subparser.add_argument('--tolerance', type=float, default=0.005, help="Predeclared mAP tolerance for settings selection")

    repeats = commands.add_parser('report-repeats', help="Verify paired sweep repeats and report variability")
    repeats.add_argument('--roots', type=Path, nargs='+', required=True, help="Completed sweep directories")
    repeats.add_argument('--output-path', type=Path, required=True, help="New JSON report and companion CSV")
    repeats.add_argument('--baseline', default='baseline_20', help="Variant used for paired mAP differences")
    return parser.parse_args()


def main(
    command: str,
    config_path: Optional[Path] = None,
    device: Optional[str] = None,
    run_name: Optional[str] = None,
    resume: bool = False,
    tolerance: float = 0.005,
    roots: Optional[List[Path]] = None,
    output_path: Optional[Path] = None,
    baseline: str = 'baseline_20',
    devices: Optional[List[str]] = None
) -> None:
    if command == 'report-repeats':
        if roots is None or output_path is None:
            raise ValueError("Repeat reporting requires roots and an output path.")

        result = report_pgd_repeats(roots, output_path, baseline)
    else:
        if config_path is None:
            raise ValueError("This operation requires a configuration path.")
        if (resume or command in ('replay', 'report-phases', 'workflow')) and run_name is None:
            raise ValueError("Resume, replay, reports, and workflows require an explicit run name.")

        if command == 'workflow':
            result = run_pgd_evaluation_workflow(config_path, device or 'cuda:1', run_name, tolerance, resume)
        else:
            if command == 'diagnostic':
                config = PGDDiagnosticConfig.load(config_path)
            elif command == 'sweep':
                config = PGDSweepConfig.load(config_path)
            elif command in ('corpus', 'parallel-corpus', 'replay', 'report-phases'):
                config = PGDCorpusConfig.load(config_path)
            else:
                raise ValueError(f"Unknown PGD operation: {command}")

            if device is not None:
                config = replace(config, evaluation=replace(config.evaluation, device=device))
            if run_name is None:
                run_name = f"pgd-{command}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"

            torch.set_num_threads(config.evaluation.cpu_threads)
            if command == 'diagnostic':
                result = run_pgd_diagnostic(config, run_name)
            elif command == 'sweep':
                result = run_pgd_sweep(config, run_name, resume=resume)
            elif command == 'parallel-corpus':
                result = run_parallel_pgd_corpus(config, run_name, devices or [], resume=resume)
            elif command == 'corpus':
                result = generate_adversarial_corpus(config, run_name, resume=resume)
            elif command == 'replay':
                result = verify_adversarial_corpus(config, run_name)
            else:
                if Path(run_name).name != run_name or run_name in ('.', '..'):
                    raise ValueError("Run name must be one directory name.")

                result = report_adversarial_phases(
                    Path(config.artifact_dir) / run_name,
                    Path(config.evaluation.output_dir) / run_name / 'phase_metrics.json'
                )

    print(f"Attack results saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(**vars(args))
