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
    build_patch_objective,
    enumerate_patch_candidates,
    evaluate_localization_targets,
    optimize_patch,
    select_patch_masks,
    summarize_localization
)
from ..configs import LossConfig, PatchDiagnosticConfig, PatchPlacementConfig
from ..contracts import BEVBatch
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    DETECTION_CLASSES,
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
    loss_config: LossConfig,
    eligibility_only: bool = False,
    objectives: Sequence[str] = ('classification', 'planar_center', 'orientation')
) -> Dict[str, Any]:
    model = inference.model
    device = batch['images'].device
    rgb = batch['images'][:, -1].detach()
    targets = batch['targets'][0]

    def candidate(value: Tensor) -> TemporalBEVCandidate:
        normalized = batch.copy()
        normalized['images'] = transform.normalize(value).unsqueeze(1)
        return state.candidate(
            model,
            normalized,
            detach_decoder_references=config.decoder_gradient_policy == 'detached'
        )

    with torch.no_grad():
        clean_candidate = candidate(rgb)
        clean = model.detection_head.decode(clean_candidate.output)[0]

    report['clean_predictions'] = {key: value.cpu().tolist() for key, value in clean.items()}
    report['targets'] = {key: targets[key].cpu().tolist() for key in ('boxes', 'labels')}

    placement_config = PatchPlacementConfig(
        scale=config.scale,
        near_depth=config.near_depth,
        match_distance=config.match_distance,
        objective='orientation'
    )
    candidates = enumerate_patch_candidates(
        targets=targets,
        clean_decoded=clean,
        camera_from_ego=batch['camera_from_ego'][0, -1],
        intrinsics=batch['camera_intrinsics'][0, -1],
        image_size=inference.data_config.image_size,
        instance_tokens=mapping,
        config=placement_config
    )
    selection = select_patch_masks(
        candidates=candidates,
        config=placement_config,
        image_size=inference.data_config.image_size,
        device=device,
        policy=config.selection_policy
    )
    report['selection_policy'] = config.selection_policy
    report['decoder_gradient_policy'] = config.decoder_gradient_policy
    report['target_policy'] = _TARGET_POLICIES[config.selection_policy]
    report['eligibility_reason'] = selection['status']
    report['candidates'] = candidates
    report['candidate_counts'] = {
        'clean_matches': len(candidates),
        'front_supported': sum(item['placements']['CAM_FRONT']['status'] == 'placed' for item in candidates),
        'any_camera_supported': sum(any(value['status'] == 'placed' for value in item['placements'].values()) for item in candidates),
        'paired_supported': sum(
            item['placements']['CAM_FRONT']['status'] == 'placed'
            and sum(value['status'] == 'placed' for value in item['placements'].values()) >= 2
            for item in candidates
        )
    }
    report['placement_status_counts'] = dict(Counter(
        value['status'] for item in candidates for value in item['placements'].values()
    ))
    report['target'] = selection['target']
    if eligibility_only:
        report['policy_selections'] = {}
        for policy in _TARGET_POLICIES:
            chosen = selection if policy == config.selection_policy else select_patch_masks(
                candidates=candidates,
                config=placement_config,
                image_size=inference.data_config.image_size,
                device=device,
                policy=policy
            )
            report['policy_selections'][policy] = {
                'status': chosen['status'],
                'target': chosen['target'],
                'placements': {name: arm['placements'] for name, arm in chosen['arms'].items()}
            }

        state.commit(clean_candidate)

    if selection['target'] is not None:
        report['clean_target_survival'] = evaluate_localization_targets(
            predictions=clean,
            targets=targets,
            associations=[selection['target']],
            match_distance=config.match_distance
        )

    if selection['status'] != 'eligible':
        status = selection['status']
        if config.selection_policy == 'legacy_paired' and status != 'no_multiview_support':
            status = 'no_eligible_front_target'

        report['status'] = status
        _write_report(report_path, report)
        return report

    placements = selection['arms']
    if eligibility_only:
        report.update(
            status='eligible',
            placements={name: placement['placements'] for name, placement in placements.items()}
        )
        _write_report(report_path, report)
        return report

    versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    previous = None if state.bev is None else state.bev.clone()
    for objective_name in objectives:
        criterion = build_patch_objective(
            config=replace(placement_config, objective=objective_name),
            placement=next(iter(placements.values())),
            clean_decoded=clean,
            targets=targets,
            loss_config=loss_config,
            center_range=inference.data_config.center_range
        )
        for arm, placement in placements.items():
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
                        associations=[selection['target']],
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
    Compare optimized patches and equal-mask controls under one selection policy.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Frozen detector, development frame, geometry, and optimization settings.
    run_name : str
        New directory name shared by logs, observations, and diagnostic reports.

    Returns
    -------
    Path
        Report with three objectives and policy-specific camera arms, exact RGB replay,
        per-view support, objective traces, selected-target survival, and equal-mask
        optimized/random-texture/constant-color comparisons.

    Notes
    -----
    Rebuild clean history chronologically. Trial states are never committed.
    Enumerate all non-cone clean associations before applying the declared
    selection policy. Each experiment holds one target fixed across its arms.
    Front-only and all-camera experiments have independent eligibility; paired
    experiments require front plus another view of one object. Full-range RGB textures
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
    if len({path.resolve() for path in roots}) != len(roots) or any(path.exists() for path in roots):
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


_TARGET_POLICIES = {
    'front': 'first_clean_matched_non_cone_target_with_front_support',
    'all_cameras': 'first_clean_matched_non_cone_target_with_any_camera_support',
    'paired': 'first_clean_matched_non_cone_target_with_front_and_another_view',
    'legacy_paired': 'fixed_front_eligible_non_cone_target_with_at_least_two_joint_views'
}


def _patch_arms(
    policy: str,
    objectives: Sequence[str] = ('classification', 'planar_center', 'orientation')
) -> Sequence[str]:
    cameras = {
        'front': ('front',),
        'all_cameras': ('all_cameras',),
        'paired': ('front', 'joint'),
        'legacy_paired': ('front', 'joint')
    }[policy]
    return tuple(
        f'{objective}_{camera}{suffix}'
        for objective in objectives
        for camera in cameras
        for suffix in ('', '_random_texture', '_constant_color')
    )


def _ineligible_statuses(policy: str) -> Sequence[str]:
    if policy == 'legacy_paired':
        return ('no_eligible_front_target', 'no_multiview_support')

    statuses = ('no_clean_match', 'no_camera_support', 'empty_patch_support')
    return (*statuses, 'no_multiview_support') if policy == 'paired' else statuses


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

    policies = {record.get('selection_policy', 'legacy_paired') for record in records}
    if len(policies) != 1 or not policies.issubset(_TARGET_POLICIES):
        raise ValueError("Patch summaries require one recognized selection policy.")

    objective_sets = {
        tuple(record.get('objectives', ('classification', 'planar_center', 'orientation')))
        for record in records
    }
    if len(objective_sets) != 1:
        raise ValueError("Patch summaries require identical objective schedules.")

    objectives = objective_sets.pop()
    _validate_patch_objectives(objectives)
    policy = policies.pop()
    arms = _patch_arms(policy, objectives)
    ineligible = _ineligible_statuses(policy)
    metrics = {name: NuScenesDetectionMetrics() for name in ('clean', *arms)}
    localization = {name: [] for name in metrics}
    statuses = {name: Counter() for name in metrics}
    coverage = Counter()
    for record in records:
        status = record['status']
        if status not in ('complete', *ineligible):
            raise ValueError("Incomplete patch frames cannot enter final metrics.")
        if status == 'complete' and set(record['arms']) != set(arms):
            raise ValueError("Eligible patch frames require all comparison arms for their selection policy.")
        if status in ineligible and record['arms']:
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
        'selection_policy': policy,
        'target_policy': _TARGET_POLICIES[policy],
        'coverage': {
            'scheduled_frames': len(records),
            'eligible_frames': coverage['complete'],
            'eligible_fraction': coverage['complete'] / len(records),
            **{reason: coverage[reason] for reason in ineligible}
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


def _coverage_bin(value: float, boundaries: Sequence[int]) -> str:
    for lower, upper in zip(boundaries, boundaries[1:]):
        if lower <= value < upper:
            return f'{lower}-{upper}'

    return f'{boundaries[-1]}+'


def _summarize_patch_coverage(records: Sequence[Dict[str, Any]], output: Path) -> Dict[str, Any]:
    tokens = [record['sample_token'] for record in records]
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError("Coverage requires nonempty, unique scheduled observations.")

    policies, frame_rows, target_rows, area_rows, strata = {}, [], [], [], []
    for policy in _TARGET_POLICIES:
        counts = Counter(record['policy_selections'][policy]['status'] for record in records)
        scenes = {}
        for scene in sorted({record['scene'] for record in records}):
            reasons = Counter(
                record['policy_selections'][policy]['status'] for record in records if record['scene'] == scene
            )
            scenes[scene] = {'scheduled_frames': sum(reasons.values()), **dict(reasons)}

        rows = []
        for record in records:
            chosen = record['policy_selections'][policy]
            selected = chosen['target']['annotation_token'] if chosen['status'] == 'eligible' else None
            frame_rows.append({
                'policy': policy,
                'scene': record['scene'],
                'frame_index': record['frame_index'],
                'sample_token': record['sample_token'],
                'status': chosen['status'],
                'selected_annotation_token': selected
            })
            for arm, placements in chosen['placements'].items():
                placed = [item for item in placements.values() if item['status'] == 'placed']
                area_rows.append({
                    'policy': policy,
                    'scene': record['scene'],
                    'sample_token': record['sample_token'],
                    'annotation_token': selected,
                    'arm': arm,
                    'patched_cameras': len(placed),
                    'pixel_area': sum(item['pixel_area'] for item in placed),
                    'six_camera_area_fraction': sum(item['image_area_fraction'] for item in placed) / 6,
                    'clipped_views': sum(item['clipped'] for item in placed)
                })

            for candidate in record['candidates']:
                target = candidate['target']
                placed = {
                    name: item for name, item in candidate['placements'].items() if item['status'] == 'placed'
                }
                front = 'CAM_FRONT' in placed
                eligible = {
                    'front': front,
                    'all_cameras': bool(placed),
                    'paired': front and len(placed) >= 2,
                    'legacy_paired': target['annotation_token'] == selected
                }[policy]
                area = (
                    placed.get('CAM_FRONT', {}).get('pixel_area', 0) if policy == 'front' else
                    sum(item['pixel_area'] for item in placed.values())
                )
                box = record['targets']['boxes'][target['target_index']]
                distance = float(np.hypot(box[0], box[1]))
                rows.append({
                    'policy': policy,
                    'scene': record['scene'],
                    'sample_token': record['sample_token'],
                    'annotation_token': target['annotation_token'],
                    'instance_token': target['instance_token'],
                    'class': DETECTION_CLASSES[target['label']],
                    'distance_m': distance,
                    'distance_bin_m': _coverage_bin(distance, (0, 10, 20, 30, 40, 50)),
                    'supported_cameras': len(placed),
                    'pixel_area': area,
                    'pixel_area_bin': _coverage_bin(area, (0, 1, 100, 1000, 10000)),
                    'eligible': eligible,
                    'selected': target['annotation_token'] == selected
                })

        target_rows.extend(rows)
        for dimension in ('scene', 'class', 'distance_bin_m', 'supported_cameras', 'pixel_area_bin'):
            for value in sorted({row[dimension] for row in rows}, key=str):
                group = [row for row in rows if row[dimension] == value]
                strata.append({
                    'policy': policy,
                    'dimension': dimension,
                    'value': value,
                    'candidate_observations': len(group),
                    'eligible_target_observations': sum(row['eligible'] for row in group),
                    'selected_target_observations': sum(row['selected'] for row in group),
                    'frames_with_candidate': len({row['sample_token'] for row in group}),
                    'frames_with_eligible_candidate': len({row['sample_token'] for row in group if row['eligible']})
                })

        policies[policy] = {
            'scheduled_frames': len(records),
            'eligible_frames': counts['eligible'],
            'eligible_fraction': counts['eligible'] / len(records),
            'rejection_reasons': {key: value for key, value in counts.items() if key != 'eligible'},
            'scenes_with_eligible_frames': sum(values.get('eligible', 0) > 0 for values in scenes.values()),
            'candidate_observations': len(rows),
            'eligible_target_observations': sum(row['eligible'] for row in rows),
            'selected_target_observations': sum(row['selected'] for row in rows),
            'unique_selected_instances': len({row['instance_token'] for row in rows if row['selected']}),
            'scenes': scenes
        }

    populations = {
        policy: {record['sample_token'] for record in records if record['policy_selections'][policy]['status'] == 'eligible'}
        for policy in _TARGET_POLICIES
    }
    if not populations['legacy_paired'] <= populations['paired'] <= populations['front'] <= populations['all_cameras']:
        raise ValueError("Patch policy populations violate the expected support hierarchy.")

    for filename, rows, columns in (
        ('coverage_frames.csv', frame_rows, ('policy', 'scene', 'frame_index', 'sample_token', 'status', 'selected_annotation_token')),
        ('coverage_targets.csv', target_rows, (
            'policy', 'scene', 'sample_token', 'annotation_token', 'instance_token', 'class',
            'distance_m', 'distance_bin_m', 'supported_cameras', 'pixel_area', 'pixel_area_bin', 'eligible', 'selected'
        )),
        ('coverage_strata.csv', strata, (
            'policy', 'dimension', 'value', 'candidate_observations', 'eligible_target_observations',
            'selected_target_observations', 'frames_with_candidate', 'frames_with_eligible_candidate'
        )),
        ('coverage_areas.csv', area_rows, (
            'policy', 'scene', 'sample_token', 'annotation_token', 'arm', 'patched_cameras',
            'pixel_area', 'six_camera_area_fraction', 'clipped_views'
        ))
    ):
        with (output / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    return {
        'scope': "All policies share one clean chronological prediction pass; no attacks or temporal tracks evaluated.",
        'candidate_denominator': "Clean-matched non-cone object observations; repeated instances across frames count separately.",
        'legacy_candidate_eligibility': "Only the selected first-front object can qualify under the historical policy.",
        'distance': "Planar distance from current ego origin in meters; bins are lower-inclusive, upper-exclusive.",
        'area': "Actual clipped pixels, without RGB-channel multiplication; front uses front area, other policies sum supported views.",
        'area_fraction': "Selected-arm area divided by all six image areas, including unpatched cameras.",
        'visibility': "Projection support does not establish visibility through occluders.",
        'population_hierarchy_verified': True,
        'policies': policies
    }


def _validate_patch_objectives(objectives: Sequence[str]) -> None:
    if (
        not objectives
        or len(set(objectives)) != len(objectives)
        or set(objectives) - {'classification', 'planar_center', 'orientation'}
    ):
        raise ValueError("Specify distinct supported patch objectives.")


def evaluate_patch_scenes(
    config: PatchDiagnosticConfig,
    run_name: str,
    eligibility_only: bool = False,
    objectives: Sequence[str] = ('classification', 'planar_center', 'orientation')
) -> Path:
    """
    Pool policy-specific patch metrics across scheduled development scenes.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Nonempty `scenes` selects scene names from the frozen development split.
        `frame_indices=None` evaluates every keyframe. Explicit indices select
        diagnostic frames while retaining every preceding clean history frame.
    run_name : str
        New directory name shared by outputs, logs, and saved patch textures.
    eligibility_only : bool
        Survey the same clean target/mask policy without optimizing or saving
        patches. Also compare all four selection policies using the same clean
        predictions and write frame, candidate, stratum, and selected-area CSVs.
    objectives : Sequence[str]
        Explicit attack objectives; defaults preserve the three-objective
        diagnostic protocol. Localization corpora select center and orientation.

    Returns
    -------
    Path
        Aggregate `metrics.json` with global pooled mAP, conditional target
        survival/localization, eligibility counts, and all comparison arms.

    Notes
    -----
    Attack trials never update memory. Commit only the clean observation once
    per chronological frame. Ineligible frames remain in all detection metrics
    as clean observations. Conditional target metrics include only the declared
    policy's eligible population, with missing detections counted as failures.
    Reports without a selection policy retain the historical paired meaning;
    records from different policies cannot be pooled.
    Seeds depend on the sample token, independently of scene execution order.
    Existing runs are rejected; incomplete runs never receive final metrics.
    This is prepared-box evaluation, not official full-validation nuScenes NDS.
    """
    _validate_patch_objectives(objectives)
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Patch run name must be one directory name.")
    if not config.scenes:
        raise ValueError("Multi-scene patch evaluation requires an explicit scene schedule.")

    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    artifacts = Path(config.artifact_dir) / run_name
    roots = (output, logs) if eligibility_only else (output, logs, artifacts)
    if len({path.resolve() for path in roots}) != len(roots) or any(path.exists() for path in roots):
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
        if config.scene_frame_indices is not None:
            frames = list(config.scene_frame_indices[name])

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
        'complete_scenes': config.frame_indices is None and config.scene_frame_indices is None,
        'eligibility_only': eligibility_only
    }
    if tuple(objectives) != ('classification', 'planar_center', 'orientation'):
        provenance['objectives'] = list(objectives)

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
                    if not eligibility_only:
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
                    if tuple(objectives) != ('classification', 'planar_center', 'orientation'):
                        report['objectives'] = list(objectives)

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
                        loss_config=LossConfig(**source['contract']['loss']),
                        eligibility_only=eligibility_only,
                        objectives=objectives
                    )
                    records.append(report)
                    references.append({'path': str(report_path), 'sha256': artifact_sha256(report_path), 'sample_token': token})
                    status['completed_frames'] = len(records)
                    _write_report(logs / 'status.json', status)
                    print(f"Patch evaluation {len(records)}/{len(tokens)}: {scene} frame {frame}, {report['status']}", flush=True)

                if not eligibility_only or frame not in selected[scene]:
                    normalized = batch.copy()
                    normalized['images'] = transform.normalize(batch['images'])
                    state.forward(model, normalized)

                warmup.append(token)

        policy = config.selection_policy
        ineligible = _ineligible_statuses(policy)
        if eligibility_only:
            coverage = Counter(record['status'] for record in records)
            if set(coverage) - {'eligible', *ineligible}:
                raise ValueError("Eligibility survey contains incomplete frame reports.")

            report = {
                'scope': "Clean development eligibility survey; no patches optimized or attack metrics computed.",
                'selection_policy': policy,
                'target_policy': _TARGET_POLICIES[policy],
                'coverage': {
                    'scheduled_frames': len(records),
                    'eligible_frames': coverage['eligible'],
                    'eligible_fraction': coverage['eligible'] / len(records),
                    **{reason: coverage[reason] for reason in ineligible}
                },
                'scenes': {
                    scene: dict(Counter(record['status'] for record in records if record['scene'] == scene))
                    for scene in config.scenes
                }
            }
            report['policy_coverage'] = _summarize_patch_coverage(records, output)
        else:
            report = summarize_patch_records(records)

        report.update(status='complete', provenance=provenance, frames=references)
        with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            columns = (
                ['scene', 'eligible', *ineligible] if eligibility_only else
                ['arm', 'mAP', 'mAP_change_from_clean', 'mATE', 'mAOE', 'survival_rate', 'translation_error_m', 'orientation_error_rad']
            )
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for scene, counts in report.get('scenes', {}).items():
                writer.writerow({'scene': scene, **{key: counts.get(key, 0) for key in columns[1:]}})

            for name, arm in report.get('arms', {}).items():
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


def summarize_patch_calibrations(report_paths: Sequence[Path]) -> Dict[str, Any]:
    """
    Compare completed strength variants on identical development observations.

    Parameters
    ----------
    report_paths : Sequence[Path]
        At least two multi-scene patch metrics reports. Only iteration count,
        step size, restart count, and execution device may differ.

    Returns
    -------
    Dict
        Paired coverage, detection survival, survivor localization, global
        diagnostic mAP, objective gains against both equal-mask controls, and
        runtime. No automatic claim of convergence or evaluation-set selection.

    Notes
    -----
    Verify report references and patch hashes before comparison. Seeds, target
    identities, masks, clean observations/history, and control textures must
    agree. Ineligible scheduled samples remain in pooled detection metrics.
    """
    if len(report_paths) < 2 or len({Path(path).resolve() for path in report_paths}) != len(report_paths):
        raise ValueError("Calibration comparison requires at least two distinct reports.")

    baseline = None
    baseline_frames = None
    variants = {}
    for path in map(Path, report_paths):
        report = json.loads(path.read_text(encoding='utf-8'))
        if report.get('status') != 'complete' or report.get('provenance', {}).get('eligibility_only'):
            raise ValueError("Calibration requires complete attack reports, not eligibility surveys.")
        if not report['coverage']['eligible_frames']:
            raise ValueError("Calibration needs eligible attacked frames.")
        if path.parent.name in variants:
            raise ValueError("Calibration reports must have distinct run names.")

        provenance = report['provenance']
        identity = json.loads(json.dumps(provenance))
        identity.pop('environment', None)
        identity['config']['evaluation'].pop('device', None)
        identity['config'].setdefault('decoder_gradient_policy', 'detached')
        policy = identity['config'].setdefault('selection_policy', 'legacy_paired')
        if policy not in _TARGET_POLICIES:
            raise ValueError("Unknown patch selection policy in calibration provenance.")

        for key in ('iterations', 'step_size', 'restarts'):
            identity['config'].pop(key)

        if baseline is None:
            baseline = identity
        elif identity != baseline:
            raise ValueError("Calibration variants differ in source, schedule, geometry, controls, or seeds.")

        frames = []
        for reference in report['frames']:
            frame_path = Path(reference['path'])
            if artifact_sha256(frame_path) != reference['sha256']:
                raise ValueError("Calibration frame report hash mismatch.")

            frame = json.loads(frame_path.read_text(encoding='utf-8'))
            if frame.get('selection_policy', 'legacy_paired') != policy:
                raise ValueError("Calibration frame selection policy differs from provenance.")
            if frame['sample_token'] != reference['sample_token']:
                raise ValueError("Calibration frame reference identity mismatch.")

            for arm in frame['arms'].values():
                if artifact_sha256(Path(arm['artifact_path'])) != arm['artifact_sha256']:
                    raise ValueError("Calibration patch artifact hash mismatch.")
                if not all(arm[key] for key in ('rgb_replay_exact', 'prediction_replay_verified', 'outside_mask_exact')):
                    raise ValueError("Calibration patch failed replay or support verification.")

            frames.append(frame)

        if [frame['sample_token'] for frame in frames] != provenance['sample_tokens']:
            raise ValueError("Calibration reports differ from their recorded sample schedule.")

        recomputed = json.loads(json.dumps(summarize_patch_records(frames)))
        if recomputed['coverage'] != report['coverage'] or recomputed['arms'] != report['arms']:
            raise ValueError("Calibration aggregate metrics differ from their frame reports.")
        if baseline_frames is None:
            baseline_frames = frames
        else:
            for first, frame in zip(baseline_frames, frames):
                for key in (
                    'status', 'target', 'seed', 'warmup_tokens', 'observation_sha256',
                    'source_image_sha256', 'targets', 'clean_predictions'
                ):
                    if first.get(key) != frame.get(key):
                        raise ValueError(f"Calibration frame differs in `{key}`.")

                for name, arm in frame['arms'].items():
                    original = first['arms'][name]
                    if original['placements'] != arm['placements']:
                        raise ValueError("Calibration patch masks differ between variants.")

                    with np.load(original['artifact_path'], allow_pickle=False) as a:
                        with np.load(arm['artifact_path'], allow_pickle=False) as b:
                            if not np.array_equal(a['mask'], b['mask']):
                                raise ValueError("Calibration patch mask arrays differ.")
                            if arm['kind'] != 'optimized' and not np.array_equal(a['texture'], b['texture']):
                                raise ValueError("Calibration control textures differ.")

        gains = {}
        for name in (name for name in _patch_arms(policy) if not name.endswith(('_random_texture', '_constant_color'))):
            eligible = [frame for frame in frames if frame['status'] == 'complete']
            comparisons = [frame['comparisons'][name] for frame in eligible]
            gains[name] = {
                'mean_objective_gain': float(np.mean([frame['arms'][name]['objective_gain'] for frame in eligible])),
                'mean_gain_over_random': float(np.mean([item['optimized_minus_random'] for item in comparisons])),
                'mean_gain_over_constant': float(np.mean([item['optimized_minus_constant'] for item in comparisons])),
                'fraction_above_random': float(np.mean([item['optimized_minus_random'] > 1e-6 for item in comparisons])),
                'fraction_above_constant': float(np.mean([item['optimized_minus_constant'] > 1e-6 for item in comparisons])),
                'runtime_seconds': sum(frame['arms'][name]['runtime_seconds'] for frame in eligible)
            }

        variants[path.parent.name] = {
            'report_path': str(path),
            'report_sha256': artifact_sha256(path),
            'optimization': {
                key: provenance['config'][key] for key in ('iterations', 'step_size', 'restarts')
            },
            'coverage': report['coverage'],
            'arms': report['arms'],
            'paired_objective_comparisons': gains
        }

    return {
        'status': 'complete',
        'scope': "Paired development strength calibration; eligibility-conditioned samples are not evaluation-corpus metrics.",
        'paired_inputs_masks_and_controls_verified': True,
        'provenance': baseline,
        'variants': variants
    }
