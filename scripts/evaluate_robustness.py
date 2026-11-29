import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import torch

from src.configs import FlowPureExperiment, GaussianFlowConfig, PGDCorpusConfig, RobustnessEvaluationConfig
from src.engine import (
    build_flowpure_comparison,
    evaluate_clean_reference,
    evaluate_flowpure,
    flowpure_run_name,
    measure_flowpure_latency,
    select_flowpure_development_candidate,
    summarize_flowpure_evaluations,
    verify_identity_processing
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate clean detection, identity replay or FlowPure on saved PGD")
    parser.add_argument('--config-path', type=Path, default=Path('configs/adversarial/clean.yaml'), help="Evaluation YAML configuration")
    parser.add_argument('--device', help="Override the inference device, e.g. cuda:1")
    parser.add_argument('--subset', choices=('smoke', 'development', 'evaluation'), help="Override the complete-scene subset")
    parser.add_argument('--run-name', help="New run directory name; defaults to a step-aware timestamp")
    parser.add_argument('--corpus-name', help="Saved corpus for identity or FlowPure evaluation; requires its PGD YAML")
    parser.add_argument('--max-samples', type=int, help="Identity verification only: limit to a chronological prefix")
    parser.add_argument('--flowpure-config', type=Path, help="FlowPure YAML for paired sanitizer evaluation")
    parser.add_argument('--flowpure-checkpoint', type=Path, help="Best FlowPure weights with sibling training metadata")
    parser.add_argument('--flowpure-sigma', type=float, help="Override inference Gaussian sigma within [0, sigma_max]")
    parser.add_argument('--flowpure-steps', type=int, help="Override FlowPure Euler interval count, e.g. 2, 5 or 10")
    parser.add_argument('--scenes', nargs='+', help="FlowPure diagnostic subset: complete scene names from the corpus")
    parser.add_argument('--replicate-seed', type=int, default=42, help="Independent FlowPure trajectory seed")
    parser.add_argument('--save-video', action='store_true', help="Save six-camera prediction comparisons")
    parser.add_argument(
        '--flowpure-history-diagnostic',
        action='store_true',
        help="Add a clean-only fixed-prehistory control to continuous FlowPure evaluation"
    )
    parser.add_argument('--summarize-flowpure', nargs='+', type=Path, help="Completed replicate metrics JSON paths")
    parser.add_argument('--summary-path', type=Path, help="New destination JSON for replicate summary")
    parser.add_argument('--build-comparison', nargs='+', type=Path, help="Completed FlowPure replicate summary JSON paths")
    parser.add_argument('--comparison-path', type=Path, help="New destination JSON for multi-sigma/step comparison")
    parser.add_argument('--benchmark-latency', action='store_true', help="Measure controlled purifier and detector latency")
    parser.add_argument('--latency-path', type=Path, help="New destination JSON for controlled latency benchmark")
    parser.add_argument('--latency-sigmas', nargs='+', type=float, default=[0.025, 0.05, 0.1, 0.2], help="Sigmas for latency benchmark")
    parser.add_argument('--latency-steps', nargs='+', type=int, default=[2, 5, 10], help="Euler step counts for latency benchmark")
    parser.add_argument('--warmup-frames', type=int, default=5, help="Untimed warmup keyframes for latency benchmark")
    parser.add_argument('--measured-frames', type=int, default=30, help="Timed keyframes for latency benchmark")
    parser.add_argument('--select-development', type=Path, help="Verified development comparison JSON for frozen selection")
    parser.add_argument('--checkpoint-order', nargs='+', help="Ordered purifier checkpoint SHA256 hashes for selection")
    parser.add_argument('--latency-reports', nargs='+', type=Path, help="Controlled latency JSON files paired by purifier hash")
    parser.add_argument('--selection-path', type=Path, help="New destination JSON for frozen development selection")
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
    flowpure_sigma: Optional[float] = None,
    flowpure_steps: Optional[int] = None,
    scenes: Optional[Sequence[str]] = None,
    replicate_seed: int = 42,
    save_video: bool = False,
    summarize_flowpure: Optional[Sequence[Path]] = None,
    summary_path: Optional[Path] = None,
    flowpure_history_diagnostic: bool = False,
    build_comparison: Optional[Sequence[Path]] = None,
    comparison_path: Optional[Path] = None,
    benchmark_latency: bool = False,
    latency_path: Optional[Path] = None,
    latency_sigmas: Sequence[float] = (0.025, 0.05, 0.1, 0.2),
    latency_steps: Sequence[int] = (2, 5, 10),
    warmup_frames: int = 5,
    measured_frames: int = 30,
    select_development: Optional[Path] = None,
    checkpoint_order: Optional[Sequence[str]] = None,
    latency_reports: Optional[Sequence[Path]] = None,
    selection_path: Optional[Path] = None
) -> None:
    if select_development is not None:
        if selection_path is None or not checkpoint_order:
            raise ValueError("Development selection requires --selection-path and --checkpoint-order.")

        latency_map = None
        if latency_reports:
            latency_map = {}
            for path in latency_reports:
                payload = json.loads(Path(path).read_text(encoding='utf-8'))
                latency_map[payload['provenance']['purifier_checkpoint_sha256']] = Path(path)

        result = select_flowpure_development_candidate(
            select_development,
            checkpoint_order,
            selection_path,
            latency_paths=latency_map
        )
        print(f"Development selection saved to {result}")
        return
    if selection_path is not None or checkpoint_order is not None or latency_reports is not None:
        raise ValueError("`--selection-path`, `--checkpoint-order` and `--latency-reports` require `--select-development`.")

    if benchmark_latency:
        if flowpure_config is None or flowpure_checkpoint is None or latency_path is None:
            raise ValueError("Latency benchmark requires --flowpure-config, --flowpure-checkpoint and --latency-path.")

        corpus_config = PGDCorpusConfig.load(config_path)
        experiment = FlowPureExperiment.load(flowpure_config)
        if device is not None:
            corpus_config = replace(corpus_config, evaluation=replace(corpus_config.evaluation, device=device))
        if subset is not None:
            corpus_config = replace(corpus_config, evaluation=replace(corpus_config.evaluation, subset=subset))

        torch.set_num_threads(corpus_config.evaluation.cpu_threads)
        result = measure_flowpure_latency(
            config=corpus_config,
            experiment=experiment,
            checkpoint=flowpure_checkpoint,
            destination=latency_path,
            sigmas=latency_sigmas,
            step_counts=latency_steps,
            warmup_frames=warmup_frames,
            measured_frames=measured_frames,
            seed=replicate_seed,
            scene_names=scenes
        )
        print(f"Controlled latency report saved to {result}")
        return
    if latency_path is not None:
        raise ValueError("`--latency-path` requires `--benchmark-latency`.")

    if flowpure_history_diagnostic and (flowpure_config is None or summarize_flowpure is not None or build_comparison is not None):
        raise ValueError("The history diagnostic requires FlowPure evaluation mode.")

    if build_comparison is not None:
        if (
            comparison_path is None
            or summarize_flowpure is not None
            or summary_path is not None
            or corpus_name is not None
            or flowpure_config is not None
            or flowpure_checkpoint is not None
            or flowpure_sigma is not None
            or flowpure_steps is not None
            or scenes is not None
        ):
            raise ValueError("Comparison mode requires --comparison-path and no evaluation or summary options.")

        print(f"Comparison report saved to {build_flowpure_comparison(build_comparison, comparison_path)}")
        return
    if comparison_path is not None:
        raise ValueError("`--comparison-path` requires `--build-comparison`.")

    if summarize_flowpure is not None:
        if (
            summary_path is None
            or corpus_name is not None
            or flowpure_config is not None
            or flowpure_sigma is not None
            or flowpure_steps is not None
            or scenes is not None
        ):
            raise ValueError("Summary mode requires --summary-path and no corpus or FlowPure evaluation options.")

        print(f"Replicate summary saved to {summarize_flowpure_evaluations(summarize_flowpure, summary_path)}")
        return

    if flowpure_config is not None:
        if corpus_name is None or flowpure_checkpoint is None or subset is not None or max_samples is not None:
            raise ValueError("FlowPure requires a complete saved corpus and checkpoint, without subset/frame overrides.")

        corpus_config = PGDCorpusConfig.load(config_path)
        experiment = FlowPureExperiment.load(flowpure_config)
        if flowpure_sigma is not None or flowpure_steps is not None:
            flow = GaussianFlowConfig(
                sigma_max=experiment.flow.sigma_max,
                sigma=experiment.flow.sigma if flowpure_sigma is None else flowpure_sigma,
                steps=experiment.flow.steps if flowpure_steps is None else flowpure_steps
            )
            experiment = replace(experiment, flow=flow)

        if device is not None:
            corpus_config = replace(corpus_config, evaluation=replace(corpus_config.evaluation, device=device))

        torch.set_num_threads(corpus_config.evaluation.cpu_threads)
        if experiment.allow_tf32:
            raise ValueError("The trained FlowPure evaluation requires strict FP32 with TF32 disabled.")

        torch.backends.cuda.matmul.allow_tf32 = False
        if run_name is None:
            run_name = flowpure_run_name(
                f"flowpure-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}",
                experiment.flow.sigma,
                experiment.flow.steps,
                replicate_seed
            )

        result = evaluate_flowpure(
            config=corpus_config,
            corpus_name=corpus_name,
            experiment=experiment,
            checkpoint=flowpure_checkpoint,
            run_name=run_name,
            seed=replicate_seed,
            save_video=save_video,
            history_diagnostic=flowpure_history_diagnostic,
            scene_names=scenes
        )
        print(f"FlowPure evaluation saved to {result}")
        return

    if (
        flowpure_checkpoint is not None
        or flowpure_sigma is not None
        or flowpure_steps is not None
        or scenes is not None
        or save_video
        or summary_path is not None
    ):
        raise ValueError("FlowPure checkpoint/sigma/steps/scenes/video/summary options require the corresponding evaluation mode.")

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
        flowpure_sigma=args.flowpure_sigma,
        flowpure_steps=args.flowpure_steps,
        scenes=args.scenes,
        replicate_seed=args.replicate_seed,
        save_video=args.save_video,
        summarize_flowpure=args.summarize_flowpure,
        summary_path=args.summary_path,
        flowpure_history_diagnostic=args.flowpure_history_diagnostic,
        build_comparison=args.build_comparison,
        comparison_path=args.comparison_path,
        benchmark_latency=args.benchmark_latency,
        latency_path=args.latency_path,
        latency_sigmas=args.latency_sigmas,
        latency_steps=args.latency_steps,
        warmup_frames=args.warmup_frames,
        measured_frames=args.measured_frames,
        select_development=args.select_development,
        checkpoint_order=args.checkpoint_order,
        latency_reports=args.latency_reports,
        selection_path=args.selection_path
    )
