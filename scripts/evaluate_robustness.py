import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from src.configs import PGDCorpusConfig, RobustnessEvaluationConfig
from src.engine import evaluate_clean_reference, verify_identity_processing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a clean reference or verify identity processing on saved PGD")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/clean.yaml'), help="Evaluation YAML configuration")
    parser.add_argument('--device', help="Override the inference device, e.g. cuda:1")
    parser.add_argument('--subset', choices=('smoke', 'development', 'evaluation'), help="Override the complete-scene subset")
    parser.add_argument('--run-name', help="New run directory name; defaults to a timestamp")
    parser.add_argument('--corpus-name', help="Verify identity processing on this saved corpus; requires its PGD YAML")
    parser.add_argument('--max-samples', type=int, help="Identity verification only: limit to a chronological prefix")
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    subset: Optional[str] = None,
    run_name: Optional[str] = None,
    corpus_name: Optional[str] = None,
    max_samples: Optional[int] = None
) -> None:
    if corpus_name is not None:
        if subset is not None:
            raise ValueError("Identity replay uses the saved corpus schedule; do not override its subset.")

        corpus_config = PGDCorpusConfig.load(config_path)
        if device is not None:
            corpus_config = replace(corpus_config, evaluation=replace(corpus_config.evaluation, device=device))

        torch.set_num_threads(corpus_config.evaluation.cpu_threads)
        if run_name is None:
            run_name = f"identity-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"

        result = verify_identity_processing(corpus_config, corpus_name, run_name, max_samples=max_samples)
        print(f"Identity verification saved to {result}")
        return

    if max_samples is not None:
        raise ValueError("`--max-samples` requires `--corpus-name` for identity verification.")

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
        run_name=args.run_name,
        corpus_name=args.corpus_name,
        max_samples=args.max_samples
    )
