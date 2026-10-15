import csv
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Sequence, cast

import numpy as np

import torch
from torch import Tensor

from .adversarial import _load_frozen_inference, load_adversarial_experiment
from .adversarial_corpus import _prediction_tensors
from .evaluator import BEVFormerInference
from .temporal import TemporalBEVCandidate, TemporalBEVState
from ..attacks import (
    build_patch_controls,
    build_patch_masks,
    build_patch_objective,
    evaluate_localization_targets,
    optimize_patch,
    summarize_localization
)
from ..configs import LossConfig, PatchDiagnosticConfig, PatchPlacementConfig
from ..contracts import BEVBatch
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    CAMERA_CHANNELS,
    ImagePreprocessor,
    artifact_sha256,
    bevformer_collate_fn,
    iter_metadata_records,
    move_batch_to_device,
    observation_fingerprint
)


def _write_report(path: Path, value: Dict[str, Any]) -> None:
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _evaluate_patch_frame(
    config: PatchDiagnosticConfig,
    inference: BEVFormerInference,
    transform: ImagePreprocessor,
    batch: BEVBatch,
    state: TemporalBEVState,
    mapping: Dict[str, str],
    artifacts: Path,
    report: Dict[str, Any],
    report_path: Path,
    loss_config: LossConfig
) -> Dict[str, Any]:
    model = inference.model
    device = batch['images'].device
    rgb = batch['images'][:, -1].detach()
    targets = batch['targets'][0]

    def candidate(value: Tensor) -> TemporalBEVCandidate:
        normalized = batch.copy()
        normalized['images'] = transform.normalize(value).unsqueeze(1)
        return state.candidate(model, normalized)

    with torch.no_grad():
        clean = model.detection_head.decode(candidate(rgb).output)[0]

    report['clean_predictions'] = {key: value.cpu().tolist() for key, value in clean.items()}
    report['targets'] = {key: targets[key].cpu().tolist() for key in ('boxes', 'labels')}

    placement_config = PatchPlacementConfig(
        scale=config.scale,
        near_depth=config.near_depth,
        match_distance=config.match_distance,
        objective='orientation'
    )
    front = build_patch_masks(
        targets=targets,
        clean_decoded=clean,
        camera_from_ego=batch['camera_from_ego'][0, -1],
        intrinsics=batch['camera_intrinsics'][0, -1],
        image_size=(inference.data_config.image_size[0], inference.data_config.image_size[1]),
        instance_tokens=mapping,
        config=placement_config
    )
    if front['status'] != 'placed':
        report['status'] = 'no_eligible_front_target'
        _write_report(report_path, report)
        return report

    # Restrict geometry selection to the same clean query in both arms.
    selected = clean['query_indices'] == front['target']['query_index']
    selected_clean = {key: value[selected] for key, value in clean.items()}
    joint = build_patch_masks(
        targets=targets,
        clean_decoded=selected_clean,
        camera_from_ego=batch['camera_from_ego'][0, -1],
        intrinsics=batch['camera_intrinsics'][0, -1],
        image_size=(inference.data_config.image_size[0], inference.data_config.image_size[1]),
        instance_tokens=mapping,
        config=replace(placement_config, cameras=CAMERA_CHANNELS)
    )
    if joint['target'] != front['target']:
        raise RuntimeError("Paired camera arms selected different objects.")

    report['target'] = front['target']
    report['clean_target_survival'] = evaluate_localization_targets(
        predictions=clean,
        targets=targets,
        associations=[front['target']],
        match_distance=config.match_distance
    )
    if sum(item['status'] == 'placed' for item in joint['placements'].values()) < 2:
        report['status'] = 'no_multiview_support'
        _write_report(report_path, report)
        return report

    versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    previous = None if state.bev is None else state.bev.clone()
    for objective_name in ('classification', 'planar_center', 'orientation'):
        criterion = build_patch_objective(
            config=replace(placement_config, objective=objective_name),
            placement=front,
            clean_decoded=clean,
            targets=targets,
            loss_config=loss_config,
            center_range=inference.data_config.center_range
        )
        for arm, placement in (('front', front), ('joint', joint)):
            support = placement['mask'].expand_as(rgb)

            def objective(value: Tensor) -> Tensor:
                if not torch.equal(value[~support], rgb[~support]):
                    raise RuntimeError("Patch trial modified pixels outside its fixed mask.")

                return criterion(candidate(value).output, batch['targets'])

            started = time.perf_counter()
            result = optimize_patch(
                rgb=rgb,
                mask=placement['mask'],
                objective=objective,
                step_size=config.step_size,
                iterations=config.iterations,
                restarts=config.restarts,
                random_start=config.random_start,
                seed=config.seed
            )
            optimized_seconds = time.perf_counter() - started
            controls = build_patch_controls(
                rgb=rgb,
                mask=placement['mask'],
                seed=config.seed,
                constant_color=config.constant_color
            )
            base_name = f'{objective_name}_{arm}'
            for kind, observation in {'optimized': result.rgb, **controls}.items():
                name = base_name if kind == 'optimized' else f'{base_name}_{kind}'
                started = time.perf_counter()
                if not torch.equal(observation[~support], rgb[~support]):
                    raise RuntimeError("Patch control modified pixels outside its fixed mask.")

                path = artifacts / f'{name}.npz'
                with path.open('xb') as stream:
                    np.savez_compressed(
                        stream,
                        mask=placement['mask'].cpu().numpy(),
                        texture=observation[support].cpu().numpy()
                    )

                with np.load(path, allow_pickle=False) as archive:
                    replay_mask = torch.from_numpy(archive['mask']).to(device)
                    if not torch.equal(replay_mask, placement['mask']):
                        raise RuntimeError("Saved patch mask differs on replay.")

                    replay = rgb.clone()
                    replay[replay_mask.expand_as(rgb)] = torch.from_numpy(archive['texture']).to(device)

                if not torch.equal(replay, observation):
                    raise RuntimeError("Saved patch RGB differs on replay.")

                with torch.no_grad():
                    original = candidate(observation).output
                    replayed = candidate(replay).output
                    for key in ('class_logits', 'box_predictions'):
                        torch.testing.assert_close(original[key], replayed[key], rtol=1e-5, atol=1e-6)

                    score = criterion(replayed, batch['targets'])
                    if not torch.isfinite(score).all():
                        raise RuntimeError("Patch comparison produced a nonfinite objective.")

                    evaluated_objective = float(score)
                    decoded = model.detection_head.decode(replayed)[0]

                if versions != {
                    name: value._version
                    for name, value in model.state_dict(keep_vars=True).items()
                } or any(parameter.grad is not None for parameter in model.parameters()):
                    raise RuntimeError("Patch diagnostic changed model state or parameter gradients.")
                if previous is not None and not torch.equal(previous, state.bev):
                    raise RuntimeError("Patch diagnostic changed committed temporal history.")

                report['arms'][name] = {
                    'kind': kind,
                    'status': result.status if kind == 'optimized' else 'control',
                    'objective': evaluated_objective,
                    'objective_gain': evaluated_objective - result.clean_objective,
                    'clean_objective': result.clean_objective,
                    'placements': placement['placements'],
                    'pixel_area': int(placement['mask'].sum()),
                    'runtime_seconds': time.perf_counter() - started + (optimized_seconds if kind == 'optimized' else 0),
                    'artifact_path': str(path),
                    'artifact_sha256': artifact_sha256(path),
                    'rgb_replay_exact': True,
                    'prediction_replay_verified': True,
                    'outside_mask_exact': True,
                    'target_survival': evaluate_localization_targets(
                        predictions=decoded,
                        targets=targets,
                        associations=[front['target']],
                        match_distance=config.match_distance
                    ),
                    'predictions': {key: value.cpu().tolist() for key, value in decoded.items()}
                }
                if kind == 'optimized':
                    report['arms'][name].update(
                        best_objective=result.best_objective,
                        selected_restart=result.restart,
                        selected_iteration=result.iteration,
                        trace=result.trace
                    )

                _write_report(report_path, report)
                print(
                    f"{name}: objective {result.clean_objective:.6f} -> {evaluated_objective:.6f}",
                    flush=True
                )

            optimized = report['arms'][base_name]
            random = report['arms'][f'{base_name}_random_texture']
            constant = report['arms'][f'{base_name}_constant_color']
            report['comparisons'][base_name] = {
                'clean_objective': result.clean_objective,
                'optimized_objective': optimized['objective'],
                'random_texture_objective': random['objective'],
                'constant_color_objective': constant['objective'],
                'optimized_minus_random': optimized['objective'] - random['objective'],
                'optimized_minus_constant': optimized['objective'] - constant['objective'],
                'pixel_area': optimized['pixel_area'],
                'equal_masks_verified': True
            }
            _write_report(report_path, report)

    report['status'] = 'complete'
    _write_report(report_path, report)
    return report


def run_patch_diagnostic(config: PatchDiagnosticConfig, run_name: str) -> Path:
    """
    Compare front-only and joint eligible-view patches on one fixed clean target.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Frozen detector, development frame, geometry, and optimization settings.
    run_name : str
        New directory name shared by logs, observations, and diagnostic reports.

    Returns
    -------
    Path
        Report with three objectives and paired camera arms, exact RGB replay,
        per-view support, objective traces, selected-target survival, and equal-mask
        optimized/random-texture/constant-color comparisons.

    Notes
    -----
    Rebuild clean history chronologically. Trial states are never committed.
    Select one front-eligible non-cone object, then hold its clean association
    fixed across every arm. Joint support must include at least two views;
    otherwise report an explicit ineligible diagnostic. Full-range RGB textures
    are independent across views. Each support receives one seeded random control
    and one configured constant-color control, without objective selection.
    Controls share RGB across objectives and overlapping front/joint support.
    With random starts, the random control matches the first optimizer start.
    Results describe one frame, not global mAP. Camera arms have different total
    areas; equal-mask comparisons apply within each camera arm.
    """
    if Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Patch run name must be one directory name.")

    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    artifacts = Path(config.artifact_dir) / run_name
    roots = (output, logs, artifacts)
    if len({path.resolve() for path in roots}) != 3 or any(path.exists() for path in roots):
        raise ValueError("Patch output, logs, and artifacts must be distinct new directories.")

    source, partition = load_adversarial_experiment(config.evaluation.manifest_path, config.evaluation.source_path)
    scene = next((item for item in partition['development_scenes'] if item['name'] == config.scene), None)
    if scene is None:
        raise ValueError("Patch sample must belong to the frozen development partition.")

    torch.set_num_threads(config.evaluation.cpu_threads)
    device = torch.device(config.evaluation.device)
    inference = _load_frozen_inference(source, config.evaluation)
    model, dataset = inference.model, inference.dataset

    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == scene['token']]
    if config.frame_index >= len(indices):
        raise ValueError("Patch frame index is outside the selected scene.")

    transform = ImagePreprocessor(
        inference.data_config.image_size,
        mean=inference.data_config.mean,
        std=inference.data_config.std
    )
    dataset.image_transform = transform.resize_rgb
    for path in roots:
        path.mkdir(parents=True, exist_ok=False)

    _write_report(logs / 'config.json', asdict(config))
    _write_report(logs / 'source.json', source)
    _write_report(
        logs / 'environment.json',
        {
            'torch': str(torch.__version__),
            'cuda': torch.version.cuda,
            'device': str(device),
            'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
            'precision': 'fp32',
            'cpu_threads': torch.get_num_threads()
        }
    )
    report = {
        'status': 'running',
        'scope': 'Single development frame; no global mAP estimate.',
        'sample_token': dataset.sample_tokens[indices[config.frame_index]],
        'warmup_tokens': [],
        'control_protocol': {
            'random_texture': 'One uniform RGB draw; no best-of-seed selection.',
            'seed': config.seed,
            'constant_color': list(config.constant_color),
            'equal_mask_scope': 'Within each camera arm; front and joint areas differ.',
            'shared_random_texture_across_objectives': True,
            'random_matches_first_optimizer_start': config.random_start
        },
        'comparisons': {},
        'arms': {}
    }
    _write_report(output / 'report.json', report)
    try:
        state = TemporalBEVState()
        for index in indices[:config.frame_index + 1]:
            sample = dataset[index]
            batch = cast(BEVBatch, move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device))
            if index != indices[config.frame_index]:
                state.forward(model, BEVBatch({**batch, 'images': transform.normalize(batch['images'])}))
                report['warmup_tokens'].append(sample['sample_token'])

        print(f"Clean history ready: {len(report['warmup_tokens'])} preceding frames", flush=True)
        report['observation_sha256'] = observation_fingerprint(sample)
        report['source_image_sha256'] = [artifact_sha256(Path(path)) for path in sample['camera_paths'][-1]]
        tokens = set(batch['targets'][0]['annotation_tokens'])
        mapping = {
            row['token']: row['instance_token']
            for row in iter_metadata_records(Path(inference.data_config.dataroot) / 'v1.0-trainval/sample_annotation.json')
            if row['token'] in tokens
        }

        report = _evaluate_patch_frame(
            config=config,
            inference=inference,
            transform=transform,
            batch=batch,
            state=state,
            mapping=mapping,
            artifacts=artifacts,
            report=report,
            report_path=output / 'report.json',
            loss_config=LossConfig(**source['contract']['loss'])
        )
    except BaseException as error:
        report.update(status='failed', error=str(error))
        _write_report(output / 'report.json', report)
        raise

    _write_report(output / 'report.json', report)
    return output / 'report.json'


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
    inference = _load_frozen_inference(source, config.evaluation)
    dataset, model = inference.dataset, inference.model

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
