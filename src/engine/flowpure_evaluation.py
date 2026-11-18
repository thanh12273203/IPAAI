import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Sequence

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
    history_diagnostic: bool = False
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
    scenes = {scene['token'] for scene in partition[f'{config.evaluation.subset}_scenes']}
    expected = [token for token in inference.dataset.sample_tokens if inference.dataset.samples[token]['scene_token'] in scenes]
    if replay.manifest['sample_tokens'] != expected:
        raise ValueError("Replay must cover the complete frozen subset in chronological order.")

    saved = _normalized_config(replay.manifest['provenance']['config'])
    current = _normalized_config(asdict(config))
    for key in ('device', 'cpu_threads', 'dataroot', 'output_dir', 'logging_dir'):
        saved['evaluation'][key] = current['evaluation'][key]

    if saved != current or replay.manifest['provenance']['contract_sha256'] != source['contract_sha256']:
        raise ValueError("Frozen attack configuration or detector contract differs from the corpus.")
    if not replay.records or replay.records[0]['previous_sample_token']:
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
        'corpus': asdict(config),
        'flowpure': asdict(experiment),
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
    _write_json(logs / 'status.json', {'status': 'running', 'completed_samples': 0, 'expected_samples': len(replay)})
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            for position, record in enumerate(replay.records):
                clean = inference.dataset[replay.indices[position]]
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
                    'expected_samples': len(replay),
                    'runtime_seconds': elapsed,
                    'estimated_remaining_seconds': elapsed / completed * (len(replay) - completed)
                })
                if completed == 1 or completed % 10 == 0 or completed == len(replay):
                    print(f"FlowPure seed {seed}: {completed}/{len(replay)} frames ({elapsed:.1f}s)", flush=True)

        results = {arm: metric.compute() for arm, metric in metrics.items()}
        historical_root = Path(replay.manifest['provenance']['config']['evaluation']['output_dir']) / corpus_name
        historical_path = historical_root / 'metrics.json'
        historical = json.loads(historical_path.read_text(encoding='utf-8'))
        for arm in recorded:
            if _json_payload(results[arm]) != _json_payload(recorded[arm].compute()):
                raise AssertionError("Reference metrics differ from saved corpus predictions.")
            if _json_payload(results[arm]) != _json_payload(historical['arms'][arm]):
                raise AssertionError("Reference metrics differ from the original corpus report.")

        _write_json(output / 'diagnostics.json', diagnostics)
        report = {
            'status': 'complete',
            'protocol': config.protocol,
            'history_diagnostic': history_diagnostic,
            'corpus_name': corpus_name,
            'seed': seed,
            'flow_settings': asdict(experiment.flow),
            'camera_batch_size': experiment.evaluation.camera_batch_size,
            'num_samples': len(replay),
            'sample_tokens': replay.manifest['sample_tokens'],
            'provenance': provenance,
            'historical_metrics_sha256': artifact_sha256(historical_path),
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
            'purification_seconds_per_keyframe': {arm: value / len(replay) for arm, value in processing.items()},
            'detector_seconds_per_keyframe': {arm: value / len(replay) for arm, value in timing.items()},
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
    for item in values:
        if item['status'] != 'complete':
            raise ValueError("All replicate evaluations must be complete.")
        if (
            item.get('history_diagnostic', False) != reference.get('history_diagnostic', False)
            or item['arms'].keys() != reference['arms'].keys()
        ):
            raise ValueError("Replicate diagnostic arms differ.")

        for key in ('protocol', 'corpus_name', 'sample_tokens', 'provenance', 'flow_settings', 'camera_batch_size'):
            if item[key] != reference[key]:
                raise ValueError(f"Replicate `{key}` differs.")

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
        'history_diagnostic': reference.get('history_diagnostic', False),
        'arms': summary,
        'paired': [item['paired'] for item in values],
        'scope': "Independent full trajectories; detections are not pooled across draws."
    })
    return destination
