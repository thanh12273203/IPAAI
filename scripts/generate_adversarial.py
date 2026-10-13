import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from src.configs import PGDCorpusConfig, PGDDiagnosticConfig
from src.engine import generate_adversarial_corpus, report_adversarial_phases, run_pgd_diagnostic, verify_adversarial_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PGD diagnostics or complete scene corpora and verify saved replay")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/pgd.yaml'), help="Diagnostic or corpus YAML settings")
    parser.add_argument('--device', help="Override execution device, e.g. cuda:1")
    parser.add_argument('--run-name', help="New artifact directory name; defaults to a timestamp")
    parser.add_argument('--corpus', action='store_true', help="Generate complete scenes using a corpus YAML")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true', help="Resume an existing corpus at scene boundaries")
    mode.add_argument('--verify-replay', action='store_true', help="Re-run inference from an existing completed corpus")
    mode.add_argument('--report-phases', action='store_true', help="Report attack and recovery metrics from saved predictions")
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    run_name: Optional[str] = None,
    corpus: bool = False,
    resume: bool = False,
    verify_replay: bool = False,
    report_phases: bool = False
) -> None:
    if (resume or verify_replay or report_phases) and (not corpus or run_name is None):
        raise ValueError("Resume/replay/phase reporting requires --corpus and an explicit --run-name.")

    config = PGDCorpusConfig.load(config_path) if corpus else PGDDiagnosticConfig.load(config_path)
    if device is not None:
        config = replace(config, evaluation=replace(config.evaluation, device=device))

    torch.set_num_threads(config.evaluation.cpu_threads)
    if run_name is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        prefix = 'pgd-corpus' if corpus else 'pgd-frame'
        run_name = f'{prefix}-{stamp}'

    if report_phases:
        if Path(run_name).name != run_name or run_name in ('.', '..'):
            raise ValueError("`run_name` must be one directory name.")

        result = report_adversarial_phases(
            Path(config.artifact_dir) / run_name,
            Path(config.evaluation.output_dir) / run_name / 'phase_metrics.json'
        )
    elif corpus:
        result = verify_adversarial_corpus(config, run_name) if verify_replay else generate_adversarial_corpus(config, run_name, resume)
    else:
        result = run_pgd_diagnostic(config, run_name)

    print(f"Attack results saved to {result}")


if __name__ == '__main__':
    args = parse_args()
    main(
        config_path=args.config_path,
        device=args.device,
        run_name=args.run_name,
        corpus=args.corpus,
        resume=args.resume,
        verify_replay=args.verify_replay,
        report_phases=args.report_phases
    )
