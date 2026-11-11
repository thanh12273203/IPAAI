import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import torch

from src.configs import FlowPureExperiment, PGDCorpusConfig, RobustnessEvaluationConfig
from src.engine import (
    evaluate_clean_reference,
    evaluate_flowpure,
    summarize_flowpure_evaluations,
    verify_identity_processing
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate clean detection, identity replay or FlowPure on saved PGD")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/clean.yaml'), help="Evaluation YAML configuration")
    parser.add_argument('--device', help="Override the inference device, e.g. cuda:1")
    parser.add_argument('--subset', choices=('smoke', 'development', 'evaluation'), help="Override the complete-scene subset")
    parser.add_argument('--run-name', help="New run directory name; defaults to a timestamp")
    parser.add_argument('--corpus-name', help="Saved corpus for identity or FlowPure evaluation; requires its PGD YAML")
    parser.add_argument('--max-samples', type=int, help="Identity verification only: limit to a chronological prefix")
    parser.add_argument('--flowpure-config', type=Path, help="FlowPure YAML for paired sanitizer evaluation")
    parser.add_argument('--flowpure-checkpoint', type=Path, help="Best FlowPure weights with sibling training metadata")
    parser.add_argument('--replicate-seed', type=int, default=42, help="Independent FlowPure trajectory seed")
    parser.add_argument('--save-video', action='store_true', help="Save six-camera prediction comparisons")
    parser.add_argument(
        '--flowpure-history-diagnostic',
        action='store_true',
        help="Add a clean-only fixed-prehistory control to continuous FlowPure evaluation"
    )
    parser.add_argument('--summarize-flowpure', nargs='+', type=Path, help="Completed replicate metrics JSON paths")
    parser.add_argument('--summary-path', type=Path, help="New destination JSON for replicate summary")
    return parser.parse_args()


def main(
    config_path: Path,
    device: Optional[str] = None,
    subset: Optional[str] = None,
    run_name: Optional[str] = None,
    corpus_name: Optional[str] = None,
    max_samples: Optional[int] = None,
    flowpure_config: Optional[Path] = None,
    flowpure_checkpoint: Optional[Path] = None,
    replicate_seed: int = 42,
    save_video: bool = False,
    summarize_flowpure: Optional[Sequence[Path]] = None,
    summary_path: Optional[Path] = None,
    flowpure_history_diagnostic: bool = False
) -> None:
    if flowpure_history_diagnostic and (flowpure_config is None or summarize_flowpure is not None):
        raise ValueError("The history diagnostic requires FlowPure evaluation mode.")

    if summarize_flowpure is not None:
        if summary_path is None or corpus_name is not None or flowpure_config is not None:
            raise ValueError("Summary mode requires --summary-path and no corpus or FlowPure config.")

        print(f"Replicate summary saved to {summarize_flowpure_evaluations(summarize_flowpure, summary_path)}")
        return

    if flowpure_config is not None:
        if corpus_name is None or flowpure_checkpoint is None or subset is not None or max_samples is not None:
            raise ValueError("FlowPure requires a complete saved corpus and checkpoint, without subset/frame overrides.")

        corpus_config = PGDCorpusConfig.load(config_path)
        experiment = FlowPureExperiment.load(flowpure_config)
        if device is not None:
            corpus_config = replace(corpus_config, evaluation=replace(corpus_config.evaluation, device=device))

        torch.set_num_threads(corpus_config.evaluation.cpu_threads)
        if experiment.allow_tf32:
            raise ValueError("The trained FlowPure evaluation requires strict FP32 with TF32 disabled.")

        torch.backends.cuda.matmul.allow_tf32 = False
        if run_name is None:
            run_name = f"flowpure-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-seed{replicate_seed}"

        result = evaluate_flowpure(
            config=corpus_config,
            corpus_name=corpus_name,
            experiment=experiment,
            checkpoint=flowpure_checkpoint,
            run_name=run_name,
            seed=replicate_seed,
            save_video=save_video,
            history_diagnostic=flowpure_history_diagnostic
        )
        print(f"FlowPure evaluation saved to {result}")
        return

    if flowpure_checkpoint is not None or save_video or summary_path is not None:
        raise ValueError("FlowPure checkpoint/video/summary options require the corresponding evaluation mode.")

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
        max_samples=args.max_samples,
        flowpure_config=args.flowpure_config,
        flowpure_checkpoint=args.flowpure_checkpoint,
        replicate_seed=args.replicate_seed,
        save_video=args.save_video,
        summarize_flowpure=args.summarize_flowpure,
        summary_path=args.summary_path,
        flowpure_history_diagnostic=args.flowpure_history_diagnostic
    )
