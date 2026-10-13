import csv
import hashlib
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Sequence, cast

import torch

from .adversarial import load_adversarial_experiment
from .adversarial_corpus import _prediction_tensors
from .evaluator import load_bevformer_inference
from .patch_diagnostic import _evaluate_patch_frame, _write_report
from .temporal import TemporalBEVState
from ..attacks import summarize_localization
from ..configs import LossConfig, PatchDiagnosticConfig
from ..contracts import BEVBatch
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    ImagePreprocessor,
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    observation_fingerprint
)


_PATCH_ARMS = tuple(
    f'{objective}_{camera}{suffix}'
    for objective in ('classification', 'planar_center', 'orientation')
    for camera in ('front', 'joint')
    for suffix in ('', '_random_texture', '_constant_color')
)
_INELIGIBLE = ('no_eligible_front_target', 'no_multiview_support')


def summarize_patch_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pool saved patch-frame predictions without excluding ineligible samples.

    Parameters
    ----------
    records : Sequence[Dict[str, Any]]
        Deserialized frame reports from one matched evaluation schedule.

    Returns
    -------
    Dict[str, Any]
        Detection metrics over every scheduled frame, shared eligibility
        coverage, and survivor-only localization with explicit disappearances.
        Duplicate samples and incomplete or partially populated arms fail.
    """
    tokens = [record['sample_token'] for record in records]
    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("Patch evaluation requires nonempty, unique scheduled samples.")

    metrics = {name: NuScenesDetectionMetrics() for name in ('clean', *_PATCH_ARMS)}
    localization = {name: [] for name in metrics}
    statuses = {name: Counter() for name in metrics}
    coverage = Counter()
    for record in records:
        status = record['status']
        if status not in ('complete', *_INELIGIBLE):
            raise ValueError("Incomplete patch frames cannot enter final metrics.")
        if status == 'complete' and set(record['arms']) != set(_PATCH_ARMS):
            raise ValueError("Eligible patch frames require all paired comparison arms.")
        if status in _INELIGIBLE and record['arms']:
            raise ValueError("Ineligible patch frames cannot contain partial attack arms.")

        coverage[status] += 1
        token = record['sample_token']
        target = _prediction_tensors(record['targets'])
        for name, metric in metrics.items():
            attacked = name != 'clean' and status == 'complete'
            prediction = record['arms'][name]['predictions'] if attacked else record['clean_predictions']
            metric.update([token], [_prediction_tensors(prediction)], [target])
            arm_status = 'clean' if name == 'clean' else status
            if attacked:
                arm_status = record['arms'][name]['status']

            statuses[name][arm_status] += 1
            if status == 'complete':
                localization[name].append(
                    record['clean_target_survival'] if name == 'clean' else record['arms'][name]['target_survival']
                )

    computed = {name: metric.compute() for name, metric in metrics.items()}
    return {
        'scope': "Pooled prepared-ego-box metrics over exactly the scheduled development frames; not official full-validation scoring.",
        'temporal_protocol': 'isolated_frames_with_clean_history',
        'target_policy': 'fixed_front_eligible_non_cone_target_with_at_least_two_joint_views',
        'coverage': {
            'scheduled_frames': len(records),
            'eligible_frames': coverage['complete'],
            'eligible_fraction': coverage['complete'] / len(records),
            **{reason: coverage[reason] for reason in _INELIGIBLE}
        },
        'arms': {
            name: {
                'detection': computed[name],
                'mAP_change_from_clean': computed[name]['mAP'] - computed['clean']['mAP'],
                'target_survival': summarize_localization(localization[name]),
                'status_counts': dict(statuses[name])
            }
            for name in metrics
        }
    }


def evaluate_patch_scenes(config: PatchDiagnosticConfig, run_name: str) -> Path:
    """
    Pool paired patch metrics across explicitly scheduled development scenes.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Nonempty `scenes` selects scene names from the frozen development split.
        `frame_indices=None` evaluates every keyframe. Explicit indices select
        diagnostic frames while retaining every preceding clean history frame.
    run_name : str
        New directory name shared by outputs, logs, and saved patch textures.

    Returns
    -------
    Path
        Aggregate `metrics.json` with global pooled mAP, conditional target
        survival/localization, eligibility counts, and all comparison arms.

    Notes
    -----
    Attack trials never update memory. Commit only the clean observation once
    per chronological frame. Ineligible frames remain in all detection metrics
    as clean observations. Conditional target metrics include only the common
    paired-eligible population, with missing detections counted as failures.
    Seeds depend on the sample token, independently of scene execution order.
    Existing runs are rejected; incomplete runs never receive final metrics.
    This is prepared-box evaluation, not official full-validation nuScenes NDS.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Patch run name must be one directory name.")
    if not config.scenes:
        raise ValueError("Multi-scene patch evaluation requires an explicit scene schedule.")

    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    artifacts = Path(config.artifact_dir) / run_name
    roots = (output, logs, artifacts)
    if len({path.resolve() for path in roots}) != 3 or any(path.exists() for path in roots):
        raise ValueError("Patch output, logs, and artifacts must be distinct new directories.")

    source, partition = load_adversarial_experiment(config.evaluation.manifest_path, config.evaluation.source_path)
    available = {scene['name']: scene for scene in partition['development_scenes']}
    if any(name not in available for name in config.scenes):
        raise ValueError("Every patch scene must belong to the frozen development partition.")

    torch.set_num_threads(config.evaluation.cpu_threads)
    device = torch.device(config.evaluation.device)
    inference = load_bevformer_inference(
        source['checkpoint_path'],
        device=str(device),
        dataroot=config.evaluation.dataroot,
        expected_sha256=source['checkpoint_sha256']
    )
    dataset, model = inference.dataset, inference.model
    if dataset.sample_tokens != source['contract']['val_dataset']['sample_tokens']:
        raise ValueError("Dataset sample order differs from the frozen detector.")

    schedule = {}
    selected = {}
    for name in config.scenes:
        indices = [
            index for index, token in enumerate(dataset.sample_tokens)
            if dataset.samples[token]['scene_token'] == available[name]['token']
        ]
        frames = list(range(len(indices))) if config.frame_indices is None else list(config.frame_indices)
        if not indices or any(frame >= len(indices) for frame in frames):
            raise ValueError("Patch schedule contains an empty scene or an out-of-range frame index.")

        schedule[name] = indices
        selected[name] = frames

    transform = ImagePreprocessor(inference.data_config.image_size, mean=inference.data_config.mean, std=inference.data_config.std)
    dataset.image_transform = transform.resize_rgb
    tokens = [dataset.sample_tokens[schedule[name][frame]] for name in config.scenes for frame in selected[name]]
    environment = {
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'precision': 'fp32',
        'cpu_threads': torch.get_num_threads()
    }
    provenance = {
        'config': asdict(config),
        'sample_tokens': tokens,
        'checkpoint_sha256': source['checkpoint_sha256'],
        'partition_sha256': artifact_sha256(Path(config.evaluation.manifest_path)),
        'source_sha256': artifact_sha256(Path(config.evaluation.source_path)),
        'preprocessing': asdict(inference.data_config),
        'environment': environment,
        'seed_algorithm': 'base_plus_sha256_sample_token_mod_2**63',
        'complete_scenes': config.frame_indices is None
    }
    for path in roots:
        path.mkdir(parents=True, exist_ok=False)

    _write_report(logs / 'config.json', asdict(config))
    _write_report(logs / 'source.json', source)
    _write_report(logs / 'environment.json', environment)
    status = {'status': 'running', 'completed_frames': 0, 'scheduled_frames': len(tokens)}
    _write_report(logs / 'status.json', status)
    records, references = [], []
    try:
        for scene in config.scenes:
            state = TemporalBEVState()
            warmup = []
            for frame, index in enumerate(schedule[scene][:max(selected[scene]) + 1]):
                sample = dataset[index]
                batch = cast(BEVBatch, move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device))
                token = sample['sample_token']
                if frame in selected[scene]:
                    seed = (config.seed + int(hashlib.sha256(token.encode('utf-8')).hexdigest(), 16)) % 2**63
                    frame_config = replace(config, seed=seed)
                    frame_artifacts = artifacts / scene / f'{frame:04d}'
                    frame_artifacts.mkdir(parents=True, exist_ok=False)
                    frame_output = output / scene
                    frame_output.mkdir(parents=True, exist_ok=True)
                    report_path = frame_output / f'{frame:04d}.json'
                    report = {
                        'status': 'running',
                        'scene': scene,
                        'frame_index': frame,
                        'sample_token': token,
                        'warmup_tokens': list(warmup),
                        'seed': seed,
                        'observation_sha256': observation_fingerprint(sample),
                        'source_image_sha256': [artifact_sha256(path) for path in sample['camera_paths'][-1]],
                        'comparisons': {},
                        'arms': {}
                    }
                    mapping = {row['token']: row['instance_token'] for row in dataset.annotations[token]}
                    _evaluate_patch_frame(
                        config=frame_config,
                        inference=inference,
                        transform=transform,
                        batch=batch,
                        state=state,
                        mapping=mapping,
                        artifacts=frame_artifacts,
                        report=report,
                        report_path=report_path,
                        loss_config=LossConfig(**source['contract']['loss'])
                    )
                    records.append(report)
                    references.append({'path': str(report_path), 'sha256': artifact_sha256(report_path), 'sample_token': token})
                    status['completed_frames'] = len(records)
                    _write_report(logs / 'status.json', status)
                    print(f"Patch evaluation {len(records)}/{len(tokens)}: {scene} frame {frame}, {report['status']}", flush=True)

                normalized = batch.copy()
                normalized['images'] = transform.normalize(batch['images'])
                state.forward(model, normalized)
                warmup.append(token)

        report = summarize_patch_records(records)
        report.update(status='complete', provenance=provenance, frames=references)
        with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            columns = ['arm', 'mAP', 'mAP_change_from_clean', 'mATE', 'mAOE', 'survival_rate', 'translation_error_m', 'orientation_error_rad']
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for name, arm in report['arms'].items():
                writer.writerow({
                    'arm': name,
                    **{key: arm['detection'][key] for key in ('mAP', 'mATE', 'mAOE')},
                    'mAP_change_from_clean': arm['mAP_change_from_clean'],
                    'survival_rate': arm['target_survival']['survival_rate'],
                    'translation_error_m': arm['target_survival']['mean_survivor_translation_error_m'],
                    'orientation_error_rad': arm['target_survival']['mean_survivor_orientation_error_rad']
                })

        _write_report(output / 'metrics.json', report)
        status['status'] = 'complete'
    except BaseException as error:
        status.update(status='failed', error=str(error))
        _write_report(logs / 'status.json', status)
        raise

    _write_report(logs / 'status.json', status)
    return output / 'metrics.json'
