import json
import math
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

import torch
from torch import Tensor

from .adversarial_corpus import (
    _candidate,
    _commit_observation,
    _json_payload,
    _normalized_config,
    _prediction_tensors,
    _setup,
    _write_json
)
from .observation_processing import FlowPureObservationProcessor, _process_observation
from .temporal import TemporalBEVState
from ..configs import FlowPureExperiment, FlowPureModelConfig, PGDCorpusConfig
from ..contracts import BEVBatch, DetectionData
from ..models import GaussianFlowPure, build_flow_velocity_model
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    CAMERA_CHANNELS,
    AdversarialReplayDataset,
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    replay_adversarial_observation
)
from ..utils.viz import CAMERA_DISPLAY_ORDER, render_adversarial_camera_comparison


def _synchronize(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def flowpure_run_name(
    prefix: str,
    sigma: float,
    steps: int,
    seed: int
) -> str:
    """
    Build a collision-free single-directory run name encoding sigma, steps and seed.

    Parameters
    ----------
    prefix : str
        Nonempty single-segment prefix identifying the experiment or timestamp.
    sigma : float
        Inference Gaussian standard deviation in RGB `[0, 1]` units.
    steps : int
        Positive Euler interval count.
    seed : int
        Nonnegative replicate trajectory seed.

    Returns
    -------
    str
        Single-segment directory name including formatted sigma, step count and seed.
    """
    if not isinstance(prefix, str) or not prefix or Path(prefix).name != prefix or prefix in ('.', '..'):
        raise ValueError("`prefix` must be a nonempty single directory name.")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("`sigma` must be finite and nonnegative.")
    if type(steps) is not int or steps < 1:
        raise ValueError("`steps` must be a positive integer.")
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise ValueError("`seed` must be a nonnegative integer below `2**63`.")

    sigma_tag = f'{float(sigma):g}'.replace('.', 'p')
    return f'{prefix}-sigma{sigma_tag}-steps{steps}-seed{seed}'


def _comparison_frame(
    original: Tensor,
    processed: Tensor,
    predictions: Sequence[DetectionData],
    batch: BEVBatch,
    caption: str,
    base: str
) -> np.ndarray:
    tiles = []
    for camera_name in CAMERA_DISPLAY_ORDER:
        index = CAMERA_CHANNELS.index(camera_name)
        frame = render_adversarial_camera_comparison(
            images=(original[0, index], processed[0, index]),
            predictions=(predictions[0], predictions[1]),
            batch=batch,
            camera_index=index,
            caption=f"{caption} | {CAMERA_CHANNELS[index]}",
            score_threshold=0.25,
            titles=(f"{base} | predictions", "FlowPure | predictions")
        )
        tiles.append(cv2.resize(frame, (960, 320)))

    return np.concatenate((np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)), axis=0)


def _paired_summary(arms: Dict) -> Dict:
    clean = arms['clean']['mAP']
    attacked = arms['pgd']['mAP']
    benign = arms['sanitized_clean']['mAP']
    recovered = arms['sanitized_pgd']['mAP']
    return {
        'clean_cost_absolute': clean - benign,
        'clean_cost_relative': (clean - benign) / clean if clean else None,
        'recovery_absolute': recovered - attacked,
        'recovery_fraction': (recovered - attacked) / (clean - attacked) if clean > attacked else None
    }


def _load_purifier(
    experiment: FlowPureExperiment,
    checkpoint: Path,
    device: torch.device,
    manifest_path: str
) -> GaussianFlowPure:
    # Best artifacts are bare state dictionaries; their sibling run metadata
    # supplies the architecture and data contract without guessing from weights.
    metadata = checkpoint.parent.parent / checkpoint.stem
    contract = json.loads((metadata / 'config.json').read_text(encoding='utf-8'))
    launch = json.loads((metadata / 'training_experiment.json').read_text(encoding='utf-8'))
    # Missing architecture/options in historical snapshots mean the original compact model.
    saved_model = FlowPureModelConfig(**launch['model'])
    if contract['format'] != 'flowpure_training_v1' or saved_model != experiment.model:
        raise ValueError("FlowPure checkpoint architecture differs from the selected configuration.")
    if contract['train']['sigma_max'] != experiment.flow.sigma_max or contract['precision'] != 'fp32':
        raise ValueError("FlowPure training noise or precision differs from the selected configuration.")
    if contract['train_dataset']['image_size'] != list(experiment.data.image_size):
        raise ValueError("FlowPure training image size differs from inference.")
    if contract['train_dataset']['manifest_sha256'] != artifact_sha256(manifest_path):
        raise ValueError("FlowPure and the detector must use the same frozen scene partition.")

    model = build_flow_velocity_model(experiment.model)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return GaussianFlowPure(model, **asdict(experiment.flow)).to(device).eval().requires_grad_(False)


@torch.no_grad()
def evaluate_flowpure(
    config: PGDCorpusConfig,
    corpus_name: str,
    experiment: FlowPureExperiment,
    checkpoint: Path,
    run_name: str,
    seed: int = 42,
    save_video: bool = False,
    history_diagnostic: bool = False,
    scene_names: Optional[Sequence[str]] = None
) -> Path:
    """
    Evaluate one seeded FlowPure trajectory against a complete saved PGD corpus.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen attack settings and scene schedule; isolated or continuous.
    corpus_name : str
        Saved corpus under the configured artifact root, never modified.
    experiment : FlowPureExperiment
        Frozen purifier model/noise settings and camera micro-batch size.
    checkpoint : Path
        Best FlowPure weights with sibling training metadata.
    run_name : str
        New report/log directory under the FlowPure experiment roots.
    seed : int
        Full-trajectory replicate seed, paired across sanitized arms.
    save_video : bool
        Write two six-camera prediction comparison videos at keyframe rate.
    history_diagnostic : bool
        Add a clean-only control using the identical purified current image but
        unprocessed clean prehistory. Requires a continuous corpus; this control
        is diagnostic and must not replace deployment evaluation.
    scene_names : Sequence[str], optional
        Optional subset of complete scene names from the corpus partition for
        diagnostic profiling. Omission evaluates the complete frozen corpus.

    Returns
    -------
    Path
        Metrics, paired benign cost/recovery, reconstruction and timing report.

    Notes
    -----
    Each of five arms owns independent temporal state. Continuous arms commit
    their own processed observations; isolated arms commit fixed clean history.
    Reference predictions and aggregate metrics must match the saved corpus.
    Reconstruction compares the injected Gaussian input against its clean target
    only in evaluator diagnostics; the processor never receives a clean target.
    This is non-adaptive recovery, not defended white-box robustness.
    """
    for name in (corpus_name, run_name):
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError("Corpus and run names must be single directory names.")

    if config.protocol not in ('isolated', 'continuous'):
        raise ValueError("FlowPure evaluation supports isolated or continuous corpora.")
    if history_diagnostic and config.protocol != 'continuous':
        raise ValueError("The clean-history diagnostic requires a continuous corpus.")

    root = Path(config.artifact_dir) / corpus_name
    output = Path(experiment.evaluation.output_dir) / run_name
    logs = Path(experiment.train.logging_dir) / run_name
    if len({path.resolve() for path in (root, output, logs)}) != 3:
        raise ValueError("Corpus, logs and result directories must be distinct.")
    if output.exists() or logs.exists():
        raise FileExistsError("FlowPure evaluation run already exists; use a new name.")
    if any(root.resolve() in path.resolve().parents for path in (output, logs)):
        raise ValueError("Evaluation reports must stay outside the saved corpus.")

    source, partition, inference, transform = _setup(config)
    device = torch.device(config.evaluation.device)
    if tuple(inference.data_config.image_size) != tuple(experiment.data.image_size):
        raise ValueError("Detector and purifier image sizes differ.")

    replay = AdversarialReplayDataset(inference.dataset, root, source['checkpoint_sha256'])
    subset_scenes = partition[f'{config.evaluation.subset}_scenes']
    scenes = {scene['token'] for scene in subset_scenes}
    expected = [token for token in inference.dataset.sample_tokens if inference.dataset.samples[token]['scene_token'] in scenes]
    if replay.manifest['sample_tokens'] != expected:
        raise ValueError("Replay must cover the complete frozen subset in chronological order.")

    saved = _normalized_config(replay.manifest['provenance']['config'])
    current = _normalized_config(asdict(config))
    for key in ('device', 'cpu_threads', 'dataroot', 'output_dir', 'logging_dir'):
        saved['evaluation'][key] = current['evaluation'][key]

    if saved != current or replay.manifest['provenance']['contract_sha256'] != source['contract_sha256']:
        raise ValueError("Frozen attack configuration or detector contract differs from the corpus.")

    selected_scene_names = None
    if scene_names is None:
        selected_positions = list(range(len(replay)))
    else:
        requested = list(scene_names)
        known_by_name = {scene['name']: scene['token'] for scene in subset_scenes}
        if not requested or len(set(requested)) != len(requested) or any(name not in known_by_name for name in requested):
            raise ValueError("Selected scenes must be unique names from the frozen corpus subset.")

        selected_tokens = {known_by_name[name] for name in requested}
        selected_positions = [
            position for position, record in enumerate(replay.records)
            if record['scene_token'] in selected_tokens
        ]
        found_tokens = {replay.records[position]['scene_token'] for position in selected_positions}
        if not selected_positions or found_tokens != selected_tokens:
            raise ValueError("Every selected scene must contain its complete keyframe chain.")

        selected_scene_names = requested

    selected_records = [replay.records[position] for position in selected_positions]
    selected_indices = [replay.indices[position] for position in selected_positions]
    selected_sample_tokens = [record['sample_token'] for record in selected_records]
    if not selected_records or selected_records[0]['previous_sample_token']:
        raise ValueError("Evaluation must start at a scene boundary.")

    purifier = _load_purifier(experiment, checkpoint, device, config.evaluation.manifest_path)
    processor = FlowPureObservationProcessor(purifier, seed, experiment.evaluation.camera_batch_size)
    inference.model.eval().requires_grad_(False)
    output.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[2]
    files = sorted((project / 'src').rglob('*.py')) + [project / 'scripts/evaluate_robustness.py']
    metadata = checkpoint.parent.parent / checkpoint.stem
    provenance = {
        'detector_checkpoint_sha256': source['checkpoint_sha256'],
        'detector_contract_sha256': source['contract_sha256'],
        'purifier_checkpoint_sha256': artifact_sha256(checkpoint),
        'purifier_training_metadata_sha256': artifact_sha256(metadata / 'config.json'),
        'purifier_training_source_sha256': artifact_sha256(metadata / 'training_source.json'),
        'records_sha256': replay.manifest['records_sha256'],
        'manifest_sha256': artifact_sha256(root / 'manifest.json'),
        'source_sha256': {str(path.relative_to(project)): artifact_sha256(path) for path in files}
    }
    _write_json(logs / 'source.json', provenance)
    _write_json(logs / 'config.json', {
        'run_name': run_name,
        'corpus': asdict(config),
        'flowpure': asdict(experiment),
        'sigma': experiment.flow.sigma,
        'sigma_max': experiment.flow.sigma_max,
        'steps': experiment.flow.steps,
        'setting_key': {
            'sigma': experiment.flow.sigma,
            'sigma_max': experiment.flow.sigma_max,
            'steps': experiment.flow.steps
        },
        'full_corpus': selected_scene_names is None,
        'scene_names': selected_scene_names,
        'checkpoint': str(checkpoint.resolve()),
        'seed': seed,
        'rng': 'sha256_sample_camera_seed_v1',
        'save_video': save_video,
        'history_diagnostic': history_diagnostic,
        'torch_version': str(torch.__version__),
        'cuda_version': torch.version.cuda,
        'precision': 'fp32',
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'purifier_cudnn_tf32': False
    })
    arms = ('clean', 'random_noise', 'pgd', 'sanitized_clean', 'sanitized_pgd')
    diagnostic_arm = 'sanitized_clean_clean_history'
    evaluated_arms = arms + (diagnostic_arm,) if history_diagnostic else arms
    states = {arm: TemporalBEVState() for arm in evaluated_arms}
    metrics = {arm: NuScenesDetectionMetrics() for arm in evaluated_arms}
    recorded = {arm: NuScenesDetectionMetrics() for arm in arms[:3]}
    writers = {}
    timing = {arm: 0. for arm in evaluated_arms}
    processing = {'sanitized_clean': 0., 'sanitized_pgd': 0.}
    completed = 0
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    diagnostics = []
    total_samples = len(selected_records)
    _write_json(logs / 'status.json', {'status': 'running', 'completed_samples': 0, 'expected_samples': total_samples})
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            for position, record in enumerate(selected_records):
                clean = inference.dataset[selected_indices[position]]
                batch = move_batch_to_device(bevformer_collate_fn([clean], inference.data_config), device)
                rgb = batch['images'][:, -1]
                observations = {
                    arm: replay_adversarial_observation(root, clean, record, arm)['images'].to(device)
                    for arm in ('random_noise', 'pgd')
                }
                observations['clean'] = rgb
                predictions = {}
                detail = {'sample_token': record['sample_token'], 'scene_token': record['scene_token']}
                for arm in arms:
                    base = arm.removeprefix('sanitized_')
                    value = observations[base]
                    if arm.startswith('sanitized_'):
                        _synchronize(device)
                        before = time.perf_counter()
                        processed = _process_observation(processor, value, batch)
                        _synchronize(device)
                        processing[arm] += time.perf_counter() - before
                        if processed.update_memory is not True:
                            raise ValueError("FlowPure evaluation requires committing every processed observation.")

                        value = processed.images
                        observations[arm] = value
                        detail[arm] = processed.diagnostics
                        if arm == 'sanitized_clean':
                            noise = processor.noise(rgb, record['sample_token'])
                            detail['gaussian_input_mse'] = float((experiment.flow.sigma * noise).square().mean())
                            detail['reconstruction_mse'] = float((value - rgb).square().mean())
                            detail['reconstruction_mse_by_camera'] = (value - rgb).square().mean(dim=(0, 2, 3, 4)).cpu().tolist()

                    _synchronize(device)
                    before = time.perf_counter()
                    candidate = _candidate(inference.model, states[arm], batch, value, transform)
                    decoded = inference.model.detection_head.decode(candidate.output)[0]
                    predictions[arm] = {key: item.detach().cpu() for key, item in decoded.items()}
                    metrics[arm].update(batch['sample_tokens'], [decoded], batch['targets'])
                    if arm in recorded:
                        expected_prediction = _prediction_tensors(record['predictions'][arm])
                        torch.testing.assert_close(predictions[arm], expected_prediction, rtol=1e-5, atol=1e-6)
                        recorded[arm].update(
                            batch['sample_tokens'],
                            [expected_prediction],
                            [_prediction_tensors(record['targets'])]
                        )

                    # Sanitized-clean is deliberately not called 'clean' here:
                    # isolated mode must commit unprocessed clean prehistory.
                    _commit_observation(
                        inference.model,
                        states[arm],
                        candidate,
                        batch,
                        rgb,
                        transform,
                        config.protocol,
                        arm
                    )
                    _synchronize(device)
                    timing[arm] += time.perf_counter() - before

                if history_diagnostic:
                    # Reuse the exact purified image, without another noise draw.
                    # The control owns its state and commits only clean observations.
                    _synchronize(device)
                    before = time.perf_counter()
                    candidate = _candidate(
                        inference.model,
                        states[diagnostic_arm],
                        batch,
                        observations['sanitized_clean'],
                        transform
                    )
                    decoded = inference.model.detection_head.decode(candidate.output)[0]
                    metrics[diagnostic_arm].update(batch['sample_tokens'], [decoded], batch['targets'])
                    _commit_observation(
                        inference.model,
                        states[diagnostic_arm],
                        candidate,
                        batch,
                        rgb,
                        transform,
                        'isolated',
                        diagnostic_arm
                    )
                    _synchronize(device)
                    timing[diagnostic_arm] += time.perf_counter() - before

                if save_video:
                    for base in ('clean', 'pgd'):
                        frame = _comparison_frame(
                            observations[base],
                            observations['sanitized_' + base],
                            (predictions[base], predictions['sanitized_' + base]),
                            batch,
                            f"{record['scene_token']} | frame {position + 1} | seed {seed}",
                            base
                        )
                        if base not in writers:
                            writer = cv2.VideoWriter(
                                str(output / f'{base}-flowpure-six-camera.mp4'),
                                cv2.VideoWriter_fourcc(*'mp4v'),
                                2.,
                                (frame.shape[1], frame.shape[0])
                            )
                            if not writer.isOpened():
                                raise RuntimeError("Unable to open the comparison video writer.")

                            writers[base] = writer

                        writers[base].write(frame)

                diagnostics.append(detail)
                completed = position + 1
                elapsed = time.perf_counter() - started
                _write_json(logs / 'status.json', {
                    'status': 'running',
                    'completed_samples': completed,
                    'expected_samples': total_samples,
                    'runtime_seconds': elapsed,
                    'estimated_remaining_seconds': elapsed / completed * (total_samples - completed)
                })
                if completed == 1 or completed % 10 == 0 or completed == total_samples:
                    print(
                        f"FlowPure sigma={experiment.flow.sigma:g} steps={experiment.flow.steps} "
                        f"seed {seed}: {completed}/{total_samples} frames ({elapsed:.1f}s)",
                        flush=True
                    )

        results = {arm: metric.compute() for arm, metric in metrics.items()}
        historical_root = Path(replay.manifest['provenance']['config']['evaluation']['output_dir']) / corpus_name
        historical_path = historical_root / 'metrics.json'
        historical = json.loads(historical_path.read_text(encoding='utf-8')) if selected_scene_names is None else None
        for arm in recorded:
            if _json_payload(results[arm]) != _json_payload(recorded[arm].compute()):
                raise AssertionError("Reference metrics differ from saved corpus predictions.")
            if historical is not None and _json_payload(results[arm]) != _json_payload(historical['arms'][arm]):
                raise AssertionError("Reference metrics differ from the original corpus report.")

        _write_json(output / 'diagnostics.json', diagnostics)
        report = {
            'status': 'complete',
            'run_name': run_name,
            'protocol': config.protocol,
            'history_diagnostic': history_diagnostic,
            'corpus_name': corpus_name,
            'full_corpus': selected_scene_names is None,
            'scene_names': selected_scene_names,
            'seed': seed,
            'steps': experiment.flow.steps,
            'flow_settings': asdict(experiment.flow),
            'camera_batch_size': experiment.evaluation.camera_batch_size,
            'num_samples': total_samples,
            'sample_tokens': selected_sample_tokens,
            'provenance': provenance,
            'historical_metrics_sha256': artifact_sha256(historical_path) if selected_scene_names is None else None,
            'saved_predictions_verified': True,
            'saved_metrics_match_exactly': True,
            'arms': results,
            'paired': _paired_summary(results),
            'gaussian_input_mse': statistics.mean(item['gaussian_input_mse'] for item in diagnostics),
            'reconstruction_mse': statistics.mean(item['reconstruction_mse'] for item in diagnostics),
            'mean_clipped_fraction': {
                arm: statistics.mean(value for item in diagnostics for value in item[arm]['clipped_fraction_by_camera'])
                for arm in processing
            },
            'purification_seconds_per_keyframe': {arm: value / total_samples for arm, value in processing.items()},
            'detector_seconds_per_keyframe': {arm: value / total_samples for arm, value in timing.items()},
            'runtime_seconds': time.perf_counter() - started,
            'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else None,
            'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2 ** 30 if device.type == 'cuda' else None,
            'metric_scope': "Prepared-box local diagnostics; non-adaptive saved-attack recovery only."
        }
        if history_diagnostic:
            report['history_comparison'] = {
                'clean_history_minus_processed_history_mAP': results[diagnostic_arm]['mAP'] - results['sanitized_clean']['mAP'],
                'scope': "Clean-only control; identical purified current inputs, independent clean prehistory. Not deployment performance."
            }

        _write_json(output / 'metrics.json', report)
        _write_json(logs / 'status.json', {'status': 'complete', 'completed_samples': completed})
    except Exception as error:
        _write_json(logs / 'status.json', {'status': 'failed', 'completed_samples': completed, 'error': str(error)})
        raise
    finally:
        for writer in writers.values():
            writer.release()

    return output / 'metrics.json'


def summarize_flowpure_evaluations(reports: Sequence[Path], destination: Path) -> Path:
    """
    Summarize independent trajectory replicates without pooling their detections.

    Parameters
    ----------
    reports : Sequence[Path]
        Completed paired reports with identical weights, schedules and settings.
    destination : Path
        New JSON summary file; existing reports are never replaced.

    Returns
    -------
    Path
        Per-replicate mAP and mean/population standard deviation across seeds.
    """
    if len(reports) < 2 or destination.exists():
        raise ValueError("Provide at least two reports and a new summary path.")

    values = [json.loads(path.read_text(encoding='utf-8')) for path in reports]
    if len({item['seed'] for item in values}) != len(values):
        raise ValueError("Replicate seeds must be distinct.")

    reference = values[0]
    reference_flow = reference['flow_settings']
    reference_steps = reference_flow['steps']
    if type(reference_steps) is not int or reference_steps < 1:
        raise ValueError("Replicate Euler step count must be a positive integer.")

    for item in values:
        if item['status'] != 'complete':
            raise ValueError("All replicate evaluations must be complete.")
        if (
            item.get('history_diagnostic', False) != reference.get('history_diagnostic', False)
            or item['arms'].keys() != reference['arms'].keys()
        ):
            raise ValueError("Replicate diagnostic arms differ.")
        if 'steps' in item and item['steps'] != item['flow_settings']['steps']:
            raise ValueError("Replicate top-level `steps` disagrees with `flow_settings`.")
        if item['flow_settings']['steps'] != reference_steps:
            raise ValueError("Replicate Euler step counts differ; do not mix step counts in one summary.")

        for key in ('protocol', 'corpus_name', 'sample_tokens', 'flow_settings', 'camera_batch_size'):
            if item[key] != reference[key]:
                raise ValueError(f"Replicate `{key}` differs.")

        item_provenance = {key: value for key, value in item['provenance'].items() if key != 'source_sha256'}
        reference_provenance = {key: value for key, value in reference['provenance'].items() if key != 'source_sha256'}
        if item_provenance != reference_provenance:
            raise ValueError("Replicate `provenance` differs.")

    summary = {}
    for arm in reference['arms']:
        summary[arm] = {}
        for metric in ('mAP', 'mATE', 'mASE', 'mAOE'):
            numbers = [item['arms'][arm][metric] for item in values]
            summary[arm][metric] = {
                'values': numbers,
                'mean': statistics.mean(numbers) if all(value is not None for value in numbers) else None,
                'std': statistics.pstdev(numbers) if all(value is not None for value in numbers) else None
            }

    _write_json(destination, {
        'reports': [str(path) for path in reports],
        'report_sha256': [artifact_sha256(path) for path in reports],
        'seeds': [item['seed'] for item in values],
        'protocol': reference['protocol'],
        'corpus_name': reference['corpus_name'],
        'num_samples': reference['num_samples'],
        'purifier_checkpoint_sha256': reference['provenance']['purifier_checkpoint_sha256'],
        'detector_checkpoint_sha256': reference['provenance']['detector_checkpoint_sha256'],
        'sigma': reference_flow['sigma'],
        'sigma_max': reference_flow['sigma_max'],
        'steps': reference_steps,
        'flow_settings': reference_flow,
        'history_diagnostic': reference.get('history_diagnostic', False),
        'arms': summary,
        'paired': [item['paired'] for item in values],
        'scope': "Independent full trajectories; detections are not pooled across draws."
    })
    return destination


def build_flowpure_comparison(
    summaries: Sequence[Path],
    destination: Path,
    *,
    scope: Optional[str] = None,
    selection_note: Optional[str] = None
) -> Path:
    """
    Build a verified multi-sigma and multi-step FlowPure comparison table.

    Parameters
    ----------
    summaries : Sequence[Path]
        Completed replicate summary JSON files from `summarize_flowpure_evaluations`.
    destination : Path
        New comparison JSON path; existing files are never overwritten.
    scope : str, optional
        Human-readable evaluation scope statement recorded in the comparison.
    selection_note : str, optional
        Selection status or development-selection summary recorded verbatim.

    Returns
    -------
    Path
        Verified comparison JSON keyed by `(purifier_checkpoint_sha256, sigma, steps)`.
    """
    if not summaries or destination.exists():
        raise ValueError("Provide at least one summary and a new comparison path.")

    rows = []
    seen_keys = set()
    shared_identity = None
    purifier_hashes = set()
    for summary_path in summaries:
        summary_path = Path(summary_path)
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        report_paths = summary.get('reports', [])
        report_hashes = summary.get('report_sha256', [])
        if not report_paths or len(report_paths) != len(report_hashes):
            raise ValueError(f"Summary is missing verified report hashes: {summary_path}")

        reports = []
        for report_file, expected_hash in zip(report_paths, report_hashes):
            report_path = Path(report_file)
            if artifact_sha256(report_path) != expected_hash:
                raise ValueError(f"Replicate report hash mismatch: {report_path}")

            report = json.loads(report_path.read_text(encoding='utf-8'))
            if (
                report['status'] != 'complete'
                or not report['saved_predictions_verified']
                or not report['saved_metrics_match_exactly']
                or report['num_samples'] != len(report['sample_tokens'])
            ):
                raise ValueError(f"Incomplete or unverified replicate report: {report_path}")

            reports.append(report)

        first = reports[0]
        flow = first['flow_settings']
        steps = flow['steps']
        sigma = flow['sigma']
        sigma_max = flow['sigma_max']
        if type(steps) is not int or steps < 1:
            raise ValueError(f"Invalid Euler step count in summary: {summary_path}")
        if 'steps' in summary and summary['steps'] != steps:
            raise ValueError(f"Summary step count disagrees with replicate reports: {summary_path}")
        if 'flow_settings' in summary and summary['flow_settings'] != flow:
            raise ValueError(f"Summary flow settings disagree with replicate reports: {summary_path}")

        purifier_sha = first['provenance']['purifier_checkpoint_sha256']
        for report in reports:
            if report['flow_settings'] != flow:
                raise ValueError(f"Summary mixes different flow settings or step counts: {summary_path}")
            if report['provenance']['purifier_checkpoint_sha256'] != purifier_sha:
                raise ValueError(f"Summary mixes different purifier checkpoints: {summary_path}")

            identity = {
                'protocol': report['protocol'],
                'corpus_name': report['corpus_name'],
                'sample_tokens': report['sample_tokens'],
                'detector_checkpoint_sha256': report['provenance']['detector_checkpoint_sha256'],
                'detector_contract_sha256': report['provenance']['detector_contract_sha256'],
                'records_sha256': report['provenance']['records_sha256'],
                'manifest_sha256': report['provenance']['manifest_sha256'],
                'references': {arm: report['arms'][arm] for arm in ('clean', 'pgd', 'random_noise')}
            }
            if shared_identity is not None and identity != shared_identity:
                raise ValueError("Comparison populations, detector checkpoints or reference metrics differ.")

            shared_identity = identity

        key = (purifier_sha, float(sigma), steps)
        if key in seen_keys:
            raise ValueError(
                f"Duplicate FlowPure comparison entry for checkpoint `{purifier_sha}`, "
                f"sigma `{sigma}`, steps `{steps}`."
            )

        seen_keys.add(key)
        purifier_hashes.add(purifier_sha)
        clean_costs = [item['paired']['clean_cost_relative'] for item in reports]
        recoveries = [item['paired']['recovery_fraction'] for item in reports]
        rows.append({
            'purifier_checkpoint_sha256': purifier_sha,
            'sigma': sigma,
            'sigma_max': sigma_max,
            'steps': steps,
            'seeds': [item['seed'] for item in reports],
            'purified_clean_mAP': statistics.mean(item['arms']['sanitized_clean']['mAP'] for item in reports),
            'purified_pgd_mAP': statistics.mean(item['arms']['sanitized_pgd']['mAP'] for item in reports),
            'relative_clean_cost': statistics.mean(clean_costs) if all(v is not None for v in clean_costs) else None,
            'lost_map_recovery': statistics.mean(recoveries) if all(v is not None for v in recoveries) else None,
            'purifier_seconds_per_keyframe': statistics.mean(
                item['purification_seconds_per_keyframe']['sanitized_pgd'] for item in reports
            ),
            'detector_seconds_per_keyframe': statistics.mean(
                item['detector_seconds_per_keyframe']['sanitized_pgd'] for item in reports
            ),
            'summary': str(summary_path)
        })

    rows.sort(key=lambda item: (item['purifier_checkpoint_sha256'], item['sigma'], item['steps']))
    unique_steps = sorted({row['steps'] for row in rows})
    unique_sigmas = sorted({row['sigma'] for row in rows})
    checkpoint_field = next(iter(purifier_hashes)) if len(purifier_hashes) == 1 else sorted(purifier_hashes)
    default_scope = (
        f"{len(shared_identity['sample_tokens'])} unique frames, "
        f"sigmas {unique_sigmas}, Euler steps {unique_steps}, "
        f"{shared_identity['protocol']} purified history."
    )
    _write_json(destination, {
        'status': 'complete',
        'scope': scope or default_scope,
        'protocol': shared_identity['protocol'],
        'corpus_name': shared_identity['corpus_name'],
        'num_samples': len(shared_identity['sample_tokens']),
        'checkpoint_sha256': checkpoint_field,
        'detector_checkpoint_sha256': shared_identity['detector_checkpoint_sha256'],
        'sigmas_evaluated': unique_sigmas,
        'steps_evaluated': unique_steps,
        'reference_and_sample_identity_verified': True,
        'rows': rows,
        'selection_note': selection_note or "No configuration selected in this comparison file."
    })
    return destination


def select_flowpure_development_candidate(
    comparison_path: Path,
    checkpoint_order: Sequence[str],
    destination: Path,
    *,
    latency_paths: Optional[Dict[str, Path]] = None,
    sigma_order: Tuple[float, ...] = (0.025, 0.05, 0.1, 0.2),
    step_order: Tuple[int, ...] = (2, 5, 10),
    max_clean_cost: float = 0.10,
    min_recovery: float = 0.75,
    metric_tolerance: float = 1e-9,
    latency_tolerance_seconds: float = 0.001
) -> Path:
    """
    Apply the frozen Stage 3 development selection rule across checkpoints, sigmas and steps.

    Parameters
    ----------
    comparison_path : Path
        Verified development comparison JSON produced by `build_flowpure_comparison`.
    checkpoint_order : Sequence[str]
        Ordered purifier checkpoint SHA256 hashes (minimum dev-CFM checkpoint first,
        then completed epoch-ten checkpoint). Identical hashes are coalesced.
    destination : Path
        New JSON path for the immutable selection record; never overwritten.
    latency_paths : Dict[str, Path], optional
        Mapping from purifier checkpoint SHA256 to its controlled latency JSON from
        `measure_flowpure_latency`. Required when a metric tie reaches latency tie-breaking.
    sigma_order : Tuple[float, ...]
        Fixed candidate sigma priority order for tie-breaking.
    step_order : Tuple[int, ...]
        Fixed candidate Euler step priority order for tie-breaking.
    max_clean_cost : float
        Maximum allowed mean relative clean mAP cost (zero threshold tolerance).
    min_recovery : float
        Minimum required mean lost-mAP recovery fraction (zero threshold tolerance).
    metric_tolerance : float
        Absolute tie tolerance for purified-PGD mAP and relative clean cost.
    latency_tolerance_seconds : float
        Absolute tie tolerance in seconds for controlled mean purifier latency.

    Returns
    -------
    Path
        Immutable decision JSON containing all candidates, qualification flags,
        applied tie-break stages and the winning configuration (or explicit stop).
    """
    comparison_path = Path(comparison_path)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Selection decision already exists: {destination}")
    if not checkpoint_order:
        raise ValueError("Provide at least one purifier checkpoint SHA256 in `checkpoint_order`.")

    coalesced_checkpoints = []
    for digest in checkpoint_order:
        if digest not in coalesced_checkpoints:
            coalesced_checkpoints.append(digest)

    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    if comparison.get('status') != 'complete' or not comparison.get('reference_and_sample_identity_verified'):
        raise ValueError("Development selection requires a complete, identity-verified comparison.")

    rows = comparison.get('rows', [])
    if not rows:
        raise ValueError("Development comparison contains no candidate rows.")

    latency_lookup = {}
    latency_hashes = {}
    if latency_paths:
        for checkpoint_sha, path in latency_paths.items():
            path = Path(path)
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('status') != 'complete' or payload.get('schema') != 'flowpure_controlled_latency_v1':
                raise ValueError(f"Invalid controlled latency report: {path}")
            if payload['provenance']['purifier_checkpoint_sha256'] != checkpoint_sha:
                raise ValueError(f"Latency report purifier hash does not match `{checkpoint_sha}`.")
            if payload['provenance']['detector_checkpoint_sha256'] != comparison.get('detector_checkpoint_sha256'):
                raise ValueError(f"Latency report detector hash disagrees with comparison: {path}")

            latency_hashes[checkpoint_sha] = {'path': str(path), 'sha256': artifact_sha256(path)}
            for entry in payload['candidates']:
                latency_lookup[(checkpoint_sha, float(entry['sigma']), int(entry['steps']))] = {
                    'purifier_mean_seconds': float(entry['purifier_only']['mean_seconds']),
                    'purifier_p95_seconds': float(entry['purifier_only']['p95_seconds']),
                    'purifier_plus_detector_mean_seconds': float(entry['purifier_plus_detector']['mean_seconds']),
                    'purifier_plus_detector_p95_seconds': float(entry['purifier_plus_detector']['p95_seconds'])
                }

    sigma_index = {float(value): index for index, value in enumerate(sigma_order)}
    step_index = {int(value): index for index, value in enumerate(step_order)}
    checkpoint_index = {digest: index for index, digest in enumerate(coalesced_checkpoints)}
    candidates = []
    seen_candidates = set()
    for row in rows:
        checkpoint_sha = row.get('purifier_checkpoint_sha256') or comparison.get('checkpoint_sha256')
        sigma = float(row['sigma'])
        steps = int(row['steps'])
        if checkpoint_sha not in checkpoint_index:
            raise ValueError(f"Unexpected purifier checkpoint SHA256 in comparison: `{checkpoint_sha}`.")
        if sigma not in sigma_index or steps not in step_index:
            raise ValueError(f"Candidate `(sigma={sigma}, steps={steps})` is outside the frozen search budget.")

        key = (checkpoint_sha, sigma, steps)
        if key in seen_candidates:
            raise ValueError(f"Duplicate development candidate for `{key}`.")

        seen_candidates.add(key)
        clean_cost = row.get('relative_clean_cost')
        recovery = row.get('lost_map_recovery')
        reasons = []
        if clean_cost is None:
            reasons.append("clean_cost_undefined")
        elif clean_cost > max_clean_cost:
            reasons.append("clean_cost_exceeds_limit")

        if recovery is None:
            reasons.append("recovery_undefined")
        elif recovery < min_recovery:
            reasons.append("recovery_below_limit")

        timing = latency_lookup.get(key)
        candidates.append({
            'candidate_rank_order': [checkpoint_index[checkpoint_sha], sigma_index[sigma], step_index[steps]],
            'purifier_checkpoint_sha256': checkpoint_sha,
            'sigma': sigma,
            'sigma_max': float(row.get('sigma_max', 0.3)),
            'steps': steps,
            'seeds': row.get('seeds'),
            'purified_clean_mAP': float(row['purified_clean_mAP']),
            'purified_pgd_mAP': float(row['purified_pgd_mAP']),
            'relative_clean_cost': None if clean_cost is None else float(clean_cost),
            'lost_map_recovery': None if recovery is None else float(recovery),
            'controlled_latency': timing,
            'summary': row['summary'],
            'qualifies': len(reasons) == 0,
            'failure_reasons': reasons
        })

    candidates.sort(key=lambda item: item['candidate_rank_order'])
    qualifying = [item for item in candidates if item['qualifies']]
    undefined_recovery = all(item['lost_map_recovery'] is None for item in candidates)
    tie_break_stage = None
    selected = None
    if undefined_recovery:
        status = 'no_qualifying_candidate'
        decision_reason = "Attack degradation is nonpositive and lost-mAP recovery is undefined."
    elif not qualifying:
        status = 'no_qualifying_candidate'
        decision_reason = (
            f"No candidate satisfied mean relative clean cost <= {max_clean_cost:.4f} "
            f"and lost-mAP recovery >= {min_recovery:.4f} with zero tolerance."
        )
    else:
        status = 'selected'
        best_pgd_map = max(item['purified_pgd_mAP'] for item in qualifying)
        tied_map = [item for item in qualifying if best_pgd_map - item['purified_pgd_mAP'] <= metric_tolerance]
        if len(tied_map) == 1:
            selected = tied_map[0]
            tie_break_stage = 'purified_pgd_mAP'
        else:
            best_clean_cost = min(item['relative_clean_cost'] for item in tied_map)
            tied_cost = [item for item in tied_map if item['relative_clean_cost'] - best_clean_cost <= metric_tolerance]
            if len(tied_cost) == 1:
                selected = tied_cost[0]
                tie_break_stage = 'relative_clean_cost'
            else:
                if any(item['controlled_latency'] is None for item in tied_cost):
                    raise ValueError(
                        "Controlled purifier latency measurements are required to break a metric tie "
                        "between qualifying candidates."
                    )

                best_latency = min(item['controlled_latency']['purifier_mean_seconds'] for item in tied_cost)
                tied_latency = [
                    item for item in tied_cost
                    if item['controlled_latency']['purifier_mean_seconds'] - best_latency <= latency_tolerance_seconds
                ]
                selected = tied_latency[0]
                tie_break_stage = 'controlled_purifier_latency' if len(tied_latency) == 1 else 'fixed_candidate_order'

        decision_reason = (
            f"Selected checkpoint `{selected['purifier_checkpoint_sha256']}`, "
            f"sigma `{selected['sigma']:g}`, steps `{selected['steps']}` via `{tie_break_stage}`."
        )

    decision = {
        'schema': 'flowpure_development_selection_v1',
        'status': status,
        'decided_utc': datetime.now(timezone.utc).isoformat(),
        'comparison_path': str(comparison_path),
        'comparison_sha256': artifact_sha256(comparison_path),
        'latency_sources': latency_hashes,
        'policy': {
            'checkpoint_order_requested': list(checkpoint_order),
            'checkpoint_order_coalesced': coalesced_checkpoints,
            'sigma_order': list(sigma_order),
            'step_order': list(step_order),
            'max_clean_cost': max_clean_cost,
            'min_recovery': min_recovery,
            'threshold_tolerance': 0.0,
            'metric_tolerance': metric_tolerance,
            'latency_tolerance_seconds': latency_tolerance_seconds
        },
        'num_candidates': len(candidates),
        'num_qualifying': len(qualifying),
        'tie_break_stage': tie_break_stage,
        'reason': decision_reason,
        'selected': selected,
        'candidates': candidates
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_json(destination, decision)
    return destination
