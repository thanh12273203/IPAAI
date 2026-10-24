import argparse
import contextlib
import fcntl
import gc
import json
import multiprocessing
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch

from src.attacks import FinalClassificationObjective
from src.configs import (
    LossConfig,
    PatchDiagnosticConfig,
    PGDConfig,
    PGDSweepConfig,
    RobustnessEvaluationConfig
)
from src.engine import (
    TemporalBEVState,
    evaluate_patch_scenes,
    load_adversarial_experiment,
    load_bevformer_inference,
    run_pgd_sweep,
    verify_patch_calibration_job
)
from src.utils import NuScenesDetectionMetrics
from src.utils.data import (
    ImagePreprocessor,
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    observation_fingerprint
)


ROOT = Path('outputs/adversarial/bevformer_r50_epoch16/audit-strength-preparation-20261023')
OLD_PLAN = Path('logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/plan.json')
SOURCE = Path('logs/adversarial/bevformer_r50_epoch16/frozen/source.json')
PARTITION = Path('configs/adversarial/scenes.json')


def _read(path: Path) -> Dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path: Path, value: Dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _reference(path: Path) -> Dict:
    return {'path': str(path), 'sha256': artifact_sha256(path)}


def _prepare() -> None:
    source, partition = load_adversarial_experiment(PARTITION, SOURCE)
    old = _read(OLD_PLAN)
    selections = {}
    for policy, stages in old['selections'].items():
        report_path = Path(
            'outputs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015'
        ) / f'calibration-{policy}-s20-i80-attempt01/metrics.json'
        report = _read(report_path)
        gains = {}
        for reference in report['frames']:
            frame_path = Path(reference['path'])
            assert artifact_sha256(frame_path) == reference['sha256']
            frame = _read(frame_path)
            values = [
                arm['objective_gain'] / max(abs(arm['clean_objective']), 1e-3)
                for name, arm in frame['arms'].items()
                if arm['kind'] == 'optimized' and name.startswith(('planar_center_', 'orientation_'))
            ]
            gains[frame['sample_token']] = max(values)

        weak = min(stages['calibration'], key=lambda row: (gains[row['sample_token']], row['sample_token']))
        clean = [row for row in stages['calibration'] if row['scene'] != weak['scene']][:3]
        selections[policy] = {
            'calibration': [dict(row, selection_stratum='historical_weak' if row == weak else 'clean_coverage') for row in clean + [weak]],
            'confirmation': stages['confirmation'][:2],
            'historical_report': _reference(report_path),
            'weak_selection_score': gains[weak['sample_token']]
        }

    pgd = {}
    coverage_root = Path(old['coverage']['path']).parent
    for stage, count in [('calibration', 4), ('confirmation', 2)]:
        pgd[stage] = []
        for scene in old[f'{stage}_scene_pool'][:count]:
            for frame in (3, 10):
                path = coverage_root / scene / f'{frame:04d}.json'
                record = _read(path)
                pgd[stage].append({
                    'scene': scene,
                    'frame_index': frame,
                    'sample_token': record['sample_token'],
                    'coverage_frame': _reference(path)
                })

    calibration = {row['scene'] for group in [pgd, *selections.values()] for row in group['calibration']}
    confirmation = {row['scene'] for group in [pgd, *selections.values()] for row in group['confirmation']}
    development = {row['name'] for row in partition['development_scenes']}
    assert not calibration & confirmation and calibration | confirmation <= development
    for group in [pgd, *selections.values()]:
        for stage in ('calibration', 'confirmation'):
            for row in group[stage]:
                reference = row['coverage_frame']
                assert artifact_sha256(Path(reference['path'])) == reference['sha256']

    plan = {
        'schema_version': 1,
        'created_unix': time.time(),
        'checkpoint': {'path': source['checkpoint_path'], 'sha256': source['checkpoint_sha256']},
        'source': _reference(SOURCE),
        'partition': _reference(PARTITION),
        'historical_plan': _reference(OLD_PLAN),
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'code_sha256': {str(path): artifact_sha256(path) for path in sorted(Path('src').rglob('*.py'))},
        'runner': _reference(Path(__file__)),
        'precision': 'fp32',
        'seed': 42,
        'temporal_protocol': 'isolated_frame_clean_history',
        'historical_use': (
            "Development scenes, including confirmation, have prior attack results; "
            "confirmation is disjoint within this study, not untouched data."
        ),
        'pgd': pgd,
        'patch': selections,
        'benchmark_samples': {
            'pgd': pgd['calibration'][0],
            **{policy: min(group['calibration'], key=lambda row: (row['frame_index'], row['scene'])) for policy, group in selections.items()}
        },
        'benchmark_iterations': [2, 6],
        'gradient_policies': ['detached', 'full'],
        'fixed_settings': {
            'pgd_epsilon': 5 / 255,
            'pgd_step_size': 0.5 / 255,
            'patch_scale': 0.2,
            'patch_step_size': 4 / 255,
            'restarts': 1
        },
        'study_variants': {
            'pgd': [[20, 0.5 / 255, 1], [40, 0.5 / 255, 1], [80, 0.5 / 255, 1], [80, 0.25 / 255, 1], [80, 1 / 255, 1], [80, 0.5 / 255, 3]],
            'patch': [[80, 4 / 255, 1], [160, 4 / 255, 1], [320, 4 / 255, 1], [320, 2 / 255, 1], [320, 8 / 255, 1], [320, 4 / 255, 3]]
        },
        'decision_criteria': {
            'objective_relative_denominator': 'max(abs(reference_objective), 0.001)',
            'late_improvement_median_max': 0.01,
            'late_improvement_any_case_max': 0.05,
            'survivor_center_increase_m_max': 0.1,
            'survivor_orientation_increase_rad_max': 0.02,
            'new_target_disappearance_max': 0,
            'paired_map_decrease_max': 0.005,
            'rule': (
                "Check each objective/camera-policy separately. Any threshold exceeded leaves optimization "
                "sufficiency unresolved; no automatic expansion. Small-sample mAP is descriptive."
            ),
            'selection': (
                "Compare increasing schedules first, then step sizes and restarts at the longest tested schedule. "
                "Choose the least-cost recipe within all tolerances of the strongest observed candidate; "
                "confirm against that candidate on reserved scenes."
            ),
            'claim': "Practical sensitivity assessment, never proof of global convergence."
        },
        'clean_tolerances': {'historical_rtol': 1e-4, 'historical_atol': 1e-4, 'gradient_policy_forward': 'bitwise_equal'},
        'compute_cap_gpu_hours': 48,
        'compute_cap_storage_gib': 50,
        'planning_margin': 1.3,
        'initial_comparison_updates': {'pgd': 480, 'patch': 7680},
        'confirmation_rule': (
            "Evaluate the selected and strongest observed full-gradient recipes; deduplicate identical recipes. "
            "Baseline detached/full comparison remains paired on all scheduled samples."
        )
    }
    ROOT.mkdir(parents=True, exist_ok=False)
    _write(ROOT / 'plan.json', plan)
    print(f"Frozen study: {ROOT / 'plan.json'}", flush=True)


def _load_plan() -> Dict:
    plan = _read(ROOT / 'plan.json')
    for reference in (plan['source'], plan['partition']):
        assert artifact_sha256(Path(reference['path'])) == reference['sha256']

    for name, digest in plan['code_sha256'].items():
        assert artifact_sha256(Path(name)) == digest, name

    return plan


def _gate(device: str) -> None:
    plan = _load_plan()
    destination = ROOT / 'clean_gate.json'
    if destination.exists():
        raise FileExistsError("Clean gate report already exists.")

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    started = time.perf_counter()
    inference = load_bevformer_inference(
        plan['checkpoint']['path'],
        device=device,
        expected_sha256=plan['checkpoint']['sha256']
    )
    source = _read(SOURCE)
    assert inference.dataset.sample_tokens == source['contract']['val_dataset']['sample_tokens']
    report = {
        'status': 'running',
        'plan': _reference(ROOT / 'plan.json'),
        'runner': _reference(Path(__file__)),
        'load_seconds': time.perf_counter() - started,
        'device': device,
        'samples': [],
        'validation_population': len(inference.dataset),
        'checkpoint_sha256': inference.metadata['checkpoint_sha256']
    }
    model, dataset = inference.model, inference.dataset
    transform = ImagePreprocessor(inference.data_config.image_size, inference.data_config.mean, inference.data_config.std)
    dataset.image_transform = transform.resize_rgb
    versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    try:
        for kind, row in plan['benchmark_samples'].items():
            historical = _read(Path(row['coverage_frame']['path']))
            tokens = historical['warmup_tokens'] + [row['sample_token']]
            lookup = {token: index for index, token in enumerate(dataset.sample_tokens)}
            state = TemporalBEVState()
            history_seconds = []
            io_seconds = []
            for token in tokens:
                started = time.perf_counter()
                sample = dataset[lookup[token]]
                batch = move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device)
                normalized = batch.copy()
                normalized['images'] = transform.normalize(batch['images'])
                torch.cuda.synchronize()
                io_seconds.append(time.perf_counter() - started)
                if token == row['sample_token']:
                    break

                started = time.perf_counter()
                with torch.no_grad():
                    state.forward(model, normalized)

                torch.cuda.synchronize()
                history_seconds.append(time.perf_counter() - started)

            assert observation_fingerprint(sample) == historical['observation_sha256']
            assert [artifact_sha256(Path(path)) for path in sample['camera_paths'][-1]] == historical['source_image_sha256']
            with torch.no_grad():
                detached = state.candidate(model, normalized, detach_decoder_references=True)
                full = state.candidate(model, normalized, detach_decoder_references=False)
                for key in ('class_logits', 'box_predictions', 'bev_features'):
                    torch.testing.assert_close(detached.output[key], full.output[key], rtol=0, atol=0)

                clean = model.detection_head.decode(detached.output)[0]
                expected = historical['clean_predictions']
                order = clean['query_indices'].argsort()
                expected_order = torch.tensor(expected['query_indices'], device=device).argsort()
                differences = {}
                for key in ('boxes', 'scores', 'labels', 'query_indices'):
                    saved = torch.tensor(expected[key], device=device, dtype=clean[key].dtype)
                    actual, saved = clean[key][order], saved[expected_order]
                    torch.testing.assert_close(actual, saved, rtol=1e-4, atol=1e-4)
                    differences[key] = float((actual - saved).abs().max()) if actual.numel() else 0.

            record = {
                'kind': kind,
                'sample_token': row['sample_token'],
                'history_frames': len(history_seconds),
                'history_seconds': history_seconds,
                'io_seconds': io_seconds,
                'historical_max_abs_difference': differences,
                'gradient_policy_forward_equal': True
            }
            if kind == 'pgd':
                objective = FinalClassificationObjective(LossConfig(**source['contract']['loss']), inference.data_config.center_range)
                gradients = []
                for detach in (True, False):
                    rgb = batch['images'][:, -1].detach().clone().requires_grad_()
                    trial = batch.copy()
                    trial['images'] = transform.normalize(rgb).unsqueeze(1)
                    candidate = state.candidate(model, trial, detach_decoder_references=detach)
                    gradient, = torch.autograd.grad(objective(candidate.output, batch['targets']), rgb)
                    assert torch.isfinite(gradient).all()
                    gradients.append(gradient[:, 0].detach().flatten())
                    del candidate, trial, rgb

                record['front_image_gradient'] = {
                    'detached_l2': float(gradients[0].norm()),
                    'full_l2': float(gradients[1].norm()),
                    'cosine': float(torch.nn.functional.cosine_similarity(gradients[0], gradients[1], dim=0)),
                    'relative_l2_difference': float((gradients[1] - gradients[0]).norm() / gradients[0].norm())
                }
                del gradients

            report['samples'].append(record)
            _write(destination, report)
            print(f"Clean gate passed: {kind} {row['scene']} frame {row['frame_index']}", flush=True)

        assert versions == {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
        assert all(parameter.grad is None for parameter in model.parameters())
        report.update(status='complete', model_state_unchanged=True)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        _write(destination, report)


def _benchmark(device: str, kinds: List[str]) -> None:
    plan = _load_plan()
    assert _read(ROOT / 'clean_gate.json')['status'] == 'complete'
    destination = ROOT / f"benchmark-{device.replace(':', '-')}.json"
    if destination.exists():
        raise FileExistsError("Benchmark report already exists.")

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    report = {
        'status': 'running',
        'plan': _reference(ROOT / 'plan.json'),
        'runner': _reference(Path(__file__)),
        'device': device,
        'device_name': torch.cuda.get_device_name(),
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'started_unix': time.time(),
        'trials': []
    }
    evaluation = RobustnessEvaluationConfig(
        manifest_path=str(PARTITION),
        source_path=str(SOURCE),
        subset='development',
        device=device,
        output_dir=str(ROOT / 'trials'),
        logging_dir=f'logs/adversarial/bevformer_r50_epoch16/{ROOT.name}'
    )
    artifacts = f'data/adversarial/bevformer_r50_epoch16/{ROOT.name}'
    try:
        for kind in kinds:
            sample = plan['benchmark_samples'][kind]
            for policy in plan['gradient_policies']:
                for iterations in plan['benchmark_iterations']:
                    name = f'{kind}-{policy}-i{iterations}'
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    if kind == 'pgd':
                        config = PGDSweepConfig(
                            evaluation=evaluation,
                            variants={'benchmark': PGDConfig(
                                iterations=iterations,
                                step_size=0.5 / 255,
                                decoder_gradient_policy=policy
                            )},
                            scenes=(sample['scene'],),
                            frame_indices=(sample['frame_index'],),
                            artifact_dir=artifacts
                        )
                        result = run_pgd_sweep(config, name)
                        records = json.loads((Path(artifacts) / name / 'benchmark/records.json').read_text(encoding='utf-8'))
                        arm_seconds = {'classification_front': records[0]['runtime_seconds']}
                        control_seconds = 0.
                    else:
                        config = PatchDiagnosticConfig(
                            evaluation=evaluation,
                            scene=sample['scene'],
                            frame_index=sample['frame_index'],
                            step_size=4 / 255,
                            iterations=iterations,
                            selection_policy=kind,
                            decoder_gradient_policy=policy,
                            scenes=(sample['scene'],),
                            frame_indices=(sample['frame_index'],),
                            artifact_dir=artifacts
                        )
                        result = evaluate_patch_scenes(config, name, objectives=('planar_center', 'orientation'))
                        frame = _read(Path(_read(result)['frames'][0]['path']))
                        assert frame['target'] == sample['target']
                        arm_seconds = {name: arm['runtime_seconds'] for name, arm in frame['arms'].items() if arm['kind'] == 'optimized'}
                        control_seconds = sum(arm['runtime_seconds'] for arm in frame['arms'].values() if arm['kind'] != 'optimized')
                        assert arm_seconds

                    torch.cuda.synchronize()
                    trial = {
                        'kind': kind,
                        'gradient_policy': policy,
                        'iterations': iterations,
                        'elapsed_seconds': time.perf_counter() - started,
                        'arm_seconds': arm_seconds,
                        'control_seconds': control_seconds,
                        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                        'artifact_bytes': sum(path.stat().st_size for path in (Path(artifacts) / name).rglob('*') if path.is_file()),
                        'report': _reference(result)
                    }
                    report['trials'].append(trial)
                    _write(destination, report)
                    print(f"Measured {name}: {trial['elapsed_seconds']:.1f}s, {trial['peak_allocated_gib']:.2f} GiB", flush=True)
                    gc.collect()

        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report['finished_unix'] = time.time()
        _write(destination, report)


def _estimate() -> None:
    plan = _load_plan()
    gate = _read(ROOT / 'clean_gate.json')
    measurements = [_read(path) for path in sorted(ROOT.glob('benchmark-*.json'))]
    assert len(measurements) == 2 and all(report['status'] == 'complete' for report in measurements)
    history_cost = max(
        duration + row['io_seconds'][index]
        for row in gate['samples']
        for index, duration in enumerate(row['history_seconds'])
    )
    models = {}
    for report in measurements:
        for kind in {trial['kind'] for trial in report['trials']}:
            for policy in plan['gradient_policies']:
                pair = sorted(
                    [trial for trial in report['trials'] if trial['kind'] == kind and trial['gradient_policy'] == policy],
                    key=lambda trial: trial['iterations']
                )
                short, long = pair
                controls = []
                for trial in pair:
                    # Read actual arm kinds: controls are random_texture/constant_color.
                    # The initial benchmark runner's aggregate field used the wrong name.
                    if kind == 'pgd':
                        controls.append(0.)
                        continue

                    metrics = _read(Path(trial['report']['path']))
                    frame = _read(Path(metrics['frames'][0]['path']))
                    controls.append(sum(arm['runtime_seconds'] for arm in frame['arms'].values() if arm['kind'] != 'optimized'))
                    if trial['control_seconds'] != controls[-1]:
                        trial['control_seconds_correction'] = {
                            'original_value': trial['control_seconds'],
                            'source_frame': metrics['frames'][0],
                            'reason': "Sum random_texture and constant_color arms; initial aggregate used a nonexistent control kind."
                        }
                        trial['control_seconds'] = controls[-1]

                slopes = {
                    arm: (seconds - short['arm_seconds'][arm]) / (long['iterations'] - short['iterations'])
                    for arm, seconds in long['arm_seconds'].items()
                }
                if min(slopes.values()) <= 0:
                    raise ValueError("Nonpositive timing slope; collect longer timings before extrapolation.")

                # Use the slowest measured objective within a camera policy for planning.
                rate = max(slopes.values())
                fixed = sum(max(0., seconds - rate * long['iterations']) for seconds in long['arm_seconds'].values())
                setup = max(trial['elapsed_seconds'] - sum(trial['arm_seconds'].values()) - control for trial, control in zip(pair, controls))
                models[f'{kind}:{policy}'] = {
                    'device': report['device'],
                    'objective_slopes_seconds': slopes,
                    'planning_seconds_per_update': rate,
                    'fixed_seconds_per_observation': fixed + max(controls),
                    'setup_seconds_per_job': setup,
                    'arm_count': len(slopes),
                    'artifact_bytes_per_observation': max(trial['artifact_bytes'] for trial in pair),
                    'peak_allocated_gib': max(trial['peak_allocated_gib'] for trial in pair),
                    'peak_reserved_gib': max(trial['peak_reserved_gib'] for trial in pair)
                }

        _write(ROOT / f"benchmark-{report['device'].replace(':', '-')}.json", report)

    jobs = []
    for kind in ('pgd', 'front', 'all_cameras', 'paired'):
        group = plan['pgd'] if kind == 'pgd' else plan['patch'][kind]
        recipes = plan['study_variants']['pgd' if kind == 'pgd' else 'patch']
        requests = []
        for policy in plan['gradient_policies']:
            requests.append(('policy_comparison', 'calibration', policy, recipes[0]))
            requests.append(('confirmation', 'confirmation', policy, recipes[0]))

        requests.extend(('calibration', 'calibration', 'full', recipe) for recipe in recipes[1:])
        # Upper-bound the not-yet-selected confirmation pair with the two costliest recipes.
        expensive = sorted(recipes[1:], key=lambda recipe: recipe[0] * recipe[2], reverse=True)[:2]
        requests.extend(('confirmation', 'confirmation', 'full', recipe) for recipe in expensive)
        for stage, population, policy, recipe in requests:
            model = models[f'{kind}:{policy}']
            samples = group[population]
            iterations, step_size, restarts = recipe
            updates = len(samples) * model['arm_count'] * iterations * restarts
            prefixes = {}
            for sample in samples:
                prefixes[sample['scene']] = max(prefixes.get(sample['scene'], 0), sample['frame_index'] + 1)

            history = sum(prefixes.values()) * history_cost
            seconds = (
                updates * model['planning_seconds_per_update']
                + len(samples) * restarts * model['fixed_seconds_per_observation']
                + model['setup_seconds_per_job'] + history
            )
            replay = (
                model['setup_seconds_per_job'] + history
                + len(samples) * (1 + 3 * model['arm_count']) * history_cost
            )
            benchmark_area = plan['benchmark_samples'][kind].get('pixel_area', 1)
            area_factor = sum(max(1., sample.get('pixel_area', 1) / benchmark_area) for sample in samples)
            jobs.append({
                'stage': stage,
                'kind': kind,
                'population': population,
                'gradient_policy': policy,
                'iterations': iterations,
                'step_size': step_size,
                'restarts': restarts,
                'samples': [{'scene': row['scene'], 'frame_index': row['frame_index'], 'sample_token': row['sample_token']} for row in samples],
                'device': model['device'],
                'gradient_updates': updates,
                'generation_seconds': seconds * plan['planning_margin'],
                'fresh_replay_seconds': replay * plan['planning_margin'],
                'artifact_bytes': 2 * area_factor * model['artifact_bytes_per_observation']
            })

    stages = {}
    for stage in ('policy_comparison', 'calibration', 'confirmation'):
        selected = [job for job in jobs if job['stage'] == stage]
        device_hours = {}
        for device in ('cuda:1', 'cuda:2'):
            device_hours[device] = sum(job['generation_seconds'] + job['fresh_replay_seconds'] for job in selected if job['device'] == device) / 3600

        stages[stage] = {'gpu_hours_by_device': device_hours, 'wall_hours': max(device_hours.values())}

    gpu_hours = sum(job['generation_seconds'] + job['fresh_replay_seconds'] for job in jobs) / 3600
    storage_gib = sum(job['artifact_bytes'] for job in jobs) / 2**30
    within_cap = gpu_hours <= plan['compute_cap_gpu_hours'] and storage_gib <= plan['compute_cap_storage_gib']
    result = {
        'status': 'within_predeclared_cap' if within_cap else 'exceeds_predeclared_cap',
        'plan': _reference(ROOT / 'plan.json'),
        'runner': _reference(Path(__file__)),
        'measurements': [_reference(path) for path in sorted(ROOT.glob('benchmark-*.json'))],
        'timing_models': models,
        'history_and_input_seconds_per_frame': history_cost,
        'stages': stages,
        'jobs': jobs,
        'total_gradient_updates': sum(job['gradient_updates'] for job in jobs),
        'generation_gpu_hours': sum(job['generation_seconds'] for job in jobs) / 3600,
        'fresh_replay_gpu_hours': sum(job['fresh_replay_seconds'] for job in jobs) / 3600,
        'total_gpu_hours': gpu_hours,
        'two_gpu_wall_hours': sum(stage['wall_hours'] for stage in stages.values()),
        'artifact_storage_gib': storage_gib,
        'peak_allocated_gib': max(model['peak_allocated_gib'] for model in models.values()),
        'peak_reserved_gib': max(model['peak_reserved_gib'] for model in models.values()),
        'method': (
            "2/6-step finite-difference timing slopes; slowest objective per policy; measured fixed costs, "
            "full history prefixes and startup per job; 30% time and 2x area-scaled storage margins. "
            "Fixed measured worker assignments, sequential stage barriers, no perfect two-GPU scaling assumption."
        ),
        'limitations': (
            "One calibration observation per camera policy, two short schedule timings. Extrapolation is not "
            "a guarantee under shared-cluster load. Recheck cost at the first 20/80-step stage. "
            "Fresh patch replay is estimated from measured inference/history, not implemented or executed here. "
            "Patch control overhead is reconstructed from the authoritative arm reports; aggregate corrections "
            "retain their original value and source reference. Raw arm reports are unchanged. "
            "Restart-independent fixed costs are conservatively multiplied by restarts. Confirmation uses a "
            "worst-case distinct recipe pair, to be replaced only after calibration."
        )
    }
    _write(ROOT / 'estimate.json', result)
    print(json.dumps({key: result[key] for key in ('status', 'total_gpu_hours', 'two_gpu_wall_hours', 'artifact_storage_gib')}, indent=2))


def _checked(reference: Dict) -> Dict:
    path = Path(reference['path'])
    if artifact_sha256(path) != reference['sha256']:
        raise ValueError(f"Artifact hash mismatch: {path}")

    return _read(path)


def _comparison_config(job: Dict) -> Union[PGDSweepConfig, PatchDiagnosticConfig]:
    payload = job['config'].copy()
    evaluation = RobustnessEvaluationConfig(**payload.pop('evaluation'))
    if job['kind'] == 'pgd':
        payload['variants'] = {name: PGDConfig(**value) for name, value in payload['variants'].items()}
        return PGDSweepConfig(evaluation=evaluation, **payload)

    return PatchDiagnosticConfig(evaluation=evaluation, **payload)


def _prepare_comparison(path: Path) -> None:
    study = _load_plan()
    gate = _read(ROOT / 'clean_gate.json')
    estimate = _read(ROOT / 'estimate.json')
    if gate['status'] != 'complete' or estimate['status'] != 'within_predeclared_cap':
        raise ValueError("The clean and resource gates must pass before scheduling comparison.")

    for report in (gate, estimate):
        _checked(report['plan'])

    roots = {
        'logs': str(path.parent),
        'output': str(ROOT.parent / path.parent.name),
        'artifacts': str(Path('data/adversarial/bevformer_r50_epoch16') / path.parent.name)
    }
    if path.exists() or any(Path(value).exists() for value in roots.values()):
        raise FileExistsError("Comparison requires a new run name in each artifact tree.")

    jobs = []
    for kind in ('pgd', 'front', 'all_cameras', 'paired'):
        group = study['pgd'] if kind == 'pgd' else study['patch'][kind]
        samples = sorted(group['calibration'], key=lambda row: (row['scene'], row['frame_index']))
        device = 'cuda:1' if kind in ('pgd', 'front') else 'cuda:2'
        evaluation = RobustnessEvaluationConfig(
            manifest_path=study['partition']['path'],
            source_path=study['source']['path'],
            subset='development',
            device=device,
            output_dir=roots['output'],
            logging_dir=roots['logs']
        )
        for policy in study['gradient_policies']:
            iterations, step_size, restarts = study['study_variants']['pgd' if kind == 'pgd' else 'patch'][0]
            if kind == 'pgd':
                config = PGDSweepConfig(
                    evaluation=evaluation,
                    variants={'baseline': PGDConfig(
                        epsilon=study['fixed_settings']['pgd_epsilon'],
                        iterations=iterations,
                        step_size=step_size,
                        restarts=restarts,
                        seed=study['seed'],
                        decoder_gradient_policy=policy
                    )},
                    scenes=tuple(dict.fromkeys(row['scene'] for row in samples)),
                    frame_indices=tuple(sorted({row['frame_index'] for row in samples})),
                    artifact_dir=roots['artifacts']
                )
            else:
                config = PatchDiagnosticConfig(
                    evaluation=evaluation,
                    scene=samples[0]['scene'],
                    frame_index=samples[0]['frame_index'],
                    scale=study['fixed_settings']['patch_scale'],
                    iterations=iterations,
                    step_size=step_size,
                    restarts=restarts,
                    seed=study['seed'],
                    selection_policy=kind,
                    decoder_gradient_policy=policy,
                    scenes=tuple(row['scene'] for row in samples),
                    scene_frame_indices={row['scene']: (row['frame_index'],) for row in samples},
                    artifact_dir=roots['artifacts']
                )

            jobs.append({
                'name': f'{kind}-{policy}',
                'kind': kind,
                'gradient_policy': policy,
                'device': device,
                'samples': samples,
                'config': asdict(config)
            })

    path.parent.mkdir(parents=True)
    for name in ('output', 'artifacts'):
        Path(roots[name]).mkdir(parents=True)

    (path.parent / 'jobs').mkdir()
    execution = {
        'stage': 'calibration_policy_comparison',
        'study': _reference(ROOT / 'plan.json'),
        'clean_gate': _reference(ROOT / 'clean_gate.json'),
        'estimate': _reference(ROOT / 'estimate.json'),
        'runner': _reference(Path(__file__)),
        'runner_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'roots': roots,
        'jobs': jobs,
        'created_unix': time.time(),
        'next_stage_automatic': False
    }
    _write(path, execution)
    path.with_suffix('.sha256').write_text(artifact_sha256(path) + '\n', encoding='utf-8')
    print(f"Frozen comparison: {path}", flush=True)


def _load_comparison(path: Path) -> Dict:
    if artifact_sha256(path) != path.with_suffix('.sha256').read_text(encoding='utf-8').strip():
        raise ValueError("Execution plan changed after freezing.")

    plan = _read(path)
    study = _checked(plan['study'])
    _checked(plan['clean_gate'])
    _checked(plan['estimate'])
    if artifact_sha256(Path(__file__)) != plan['runner']['sha256']:
        raise ValueError("Runner changed after planning; restore the matching script revision before executing this plan.")

    for key in ('source', 'partition'):
        _checked(study[key])

    for name, digest in study['code_sha256'].items():
        if artifact_sha256(Path(name)) != digest:
            raise ValueError(f"Frozen production source changed: {name}")

    if artifact_sha256(Path(study['checkpoint']['path'])) != study['checkpoint']['sha256']:
        raise ValueError("Frozen checkpoint hash mismatch.")

    for job in plan['jobs']:
        _comparison_config(job)
        for sample in job['samples']:
            _checked(sample['coverage_frame'])

    return plan


def _verify_comparison_job(plan: Dict, job: Dict, path: Path) -> Tuple[Dict, List[Dict]]:
    study = _checked(plan['study'])
    config = _comparison_config(job)
    expected_config = json.loads(json.dumps(asdict(config)))
    report = _read(path)
    if report['provenance']['config'] != expected_config:
        raise ValueError("Comparison settings differ from the resolved execution plan.")
    if report['provenance']['checkpoint_sha256'] != study['checkpoint']['sha256']:
        raise ValueError("Comparison detector differs from the frozen checkpoint.")

    if isinstance(config, PatchDiagnosticConfig):
        adapter = {
            'base_config': expected_config,
            'roots': plan['roots'],
            'checkpoint_sha256': study['checkpoint']['sha256'],
            'source_sha256': study['source']['sha256'],
            'partition_sha256': study['partition']['sha256']
        }
        scheduled = dict(job, policy=job['kind'], scale=config.scale, iterations=config.iterations)
        report = verify_patch_calibration_job(path, scheduled, adapter)
        rows = [_checked(reference) for reference in report['frames']]
        if any(row['objectives'] != ['planar_center', 'orientation'] for row in rows):
            raise ValueError("Patch comparison must contain only the scheduled localization objectives.")

        return report, rows

    root = Path(config.artifact_dir) / path.parent.name
    manifest = _read(root / 'manifest.json')
    if manifest['status'] != 'complete' or manifest['provenance'] != report['provenance']:
        raise ValueError("PGD manifest is incomplete or differs from its report.")
    if artifact_sha256(root / 'history_sources.json') != manifest['history_sources_sha256']:
        raise ValueError("PGD clean-history fingerprint mismatch.")

    records_path = root / 'baseline/records.json'
    if artifact_sha256(records_path) != manifest['records_sha256']['baseline']:
        raise ValueError("PGD record hash mismatch.")

    rows = json.loads(records_path.read_text(encoding='utf-8'))
    if [row['sample_token'] for row in rows] != [row['sample_token'] for row in job['samples']]:
        raise ValueError("PGD observations differ from the frozen schedule.")

    metrics = {arm: NuScenesDetectionMetrics() for arm in ('clean', 'random_noise', 'pgd')}
    for row, sample in zip(rows, job['samples']):
        clean = _checked(sample['coverage_frame'])
        for key in ('warmup_tokens', 'observation_sha256', 'source_image_sha256', 'targets'):
            if row[key] != clean[key]:
                raise ValueError(f"PGD observation differs from the clean survey in `{key}`.")

        if row['predictions']['clean'] != clean['clean_predictions']:
            raise ValueError("PGD clean predictions changed.")
        if not row['serialization_verified'] or row['linf'] > config.variants['baseline'].epsilon + 1e-7:
            raise ValueError("PGD serialization or budget verification failed.")

        delta = (root / 'baseline' / row['delta_path']).resolve()
        if not delta.is_relative_to((root / 'baseline').resolve()) or artifact_sha256(delta) != row['delta_sha256']:
            raise ValueError("PGD perturbation path or hash mismatch.")

        target = {key: torch.tensor(value) for key, value in row['targets'].items()}
        target['boxes'] = target['boxes'].reshape(-1, 7)
        for arm, metric in metrics.items():
            prediction = {key: torch.tensor(value) for key, value in row['predictions'][arm].items()}
            prediction['boxes'] = prediction['boxes'].reshape(-1, 7)
            metric.update([row['sample_token']], [prediction], [target])

    actual = json.loads(json.dumps({arm: metric.compute() for arm, metric in metrics.items()}))
    if actual != report['variants']['baseline']['arms']:
        raise ValueError("Recomputed PGD metrics differ from the saved report.")

    return report, rows


def _comparison_worker(plan: Dict, device: str) -> None:
    logs = Path(plan['roots']['logs'])
    with (logs / f"worker-{device.replace(':', '-')}.log").open('a', encoding='utf-8', buffering=1) as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            torch.set_num_threads(2)
            torch.cuda.set_device(device)
            for job in (item for item in plan['jobs'] if item['device'] == device):
                status_path = logs / 'jobs' / f"{job['name']}.json"
                previous = _read(status_path) if status_path.exists() else {}
                if previous.get('status') == 'complete':
                    result = Path(previous['report']['path'])
                    _checked(previous['report'])
                    _verify_comparison_job(plan, job, result)
                    print(f"Reusing verified job: {job['name']}", flush=True)
                    continue

                attempt = previous.get('attempt', 0) + 1
                name = f"{job['name']}-attempt{attempt:02d}"
                status = {
                    'status': 'running',
                    'attempt': attempt,
                    'device': device,
                    'started_unix': time.time(),
                    'previous_attempt': previous or None
                }
                _write(status_path, status)
                started = time.perf_counter()
                try:
                    config = _comparison_config(job)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    if isinstance(config, PGDSweepConfig):
                        result = run_pgd_sweep(config, name)
                    else:
                        result = evaluate_patch_scenes(config, name, objectives=('planar_center', 'orientation'))

                    _verify_comparison_job(plan, job, result)
                    status.update(
                        status='complete',
                        report=_reference(result),
                        elapsed_seconds=time.perf_counter() - started,
                        finished_unix=time.time(),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30
                    )
                    _write(status_path, status)
                    print(f"Verified comparison job: {job['name']}", flush=True)
                except BaseException as error:
                    status.update(
                        status='failed',
                        error=str(error),
                        elapsed_seconds=time.perf_counter() - started,
                        finished_unix=time.time()
                    )
                    _write(status_path, status)
                    raise

                gc.collect()


def _finish_comparison(plan: Dict) -> Path:
    logs = Path(plan['roots']['logs'])
    estimate = _checked(plan['estimate'])
    variants, statuses, records = {}, [], {}
    for job in plan['jobs']:
        status = _read(logs / 'jobs' / f"{job['name']}.json")
        if status['status'] != 'complete':
            raise ValueError("Every comparison job must complete before reporting.")

        _checked(status['report'])
        report, rows = _verify_comparison_job(plan, job, Path(status['report']['path']))
        statuses.append(status)
        records[job['name']] = rows
        variants[job['name']] = {
            'report': status['report'],
            'elapsed_seconds': status['elapsed_seconds'],
            'arms': report['variants']['baseline']['arms'] if job['kind'] == 'pgd' else report['arms']
        }

    paired = {}
    for kind in ('pgd', 'front', 'all_cameras', 'paired'):
        comparisons = []
        for left, right in zip(records[f'{kind}-detached'], records[f'{kind}-full']):
            for key in ('sample_token', 'seed', 'warmup_tokens', 'observation_sha256', 'source_image_sha256', 'targets'):
                if left[key] != right[key]:
                    raise ValueError(f"Paired comparison differs in `{key}`.")

            if kind == 'pgd':
                for arm in ('clean', 'random_noise'):
                    if left['predictions'][arm] != right['predictions'][arm]:
                        raise ValueError("Paired PGD clean/noise predictions differ.")

                arms = {'classification_front': (left, right)}
            else:
                if left['target'] != right['target'] or left['clean_predictions'] != right['clean_predictions']:
                    raise ValueError("Paired patch targets or clean predictions differ.")

                arms = {}
                for name, arm in left['arms'].items():
                    other = right['arms'][name]
                    if arm['placements'] != other['placements'] or arm['clean_objective'] != other['clean_objective']:
                        raise ValueError("Paired patch support or clean objective differs.")

                    if arm['kind'] == 'optimized':
                        arms[name] = arm, other
                    elif arm['artifact_sha256'] != other['artifact_sha256'] or arm['predictions'] != other['predictions']:
                        raise ValueError("Paired patch controls differ.")

            for name, (first, second) in arms.items():
                if first['trace'][:2] != second['trace'][:2]:
                    raise ValueError("Paired initial objectives differ before optimization.")

                values = {}
                for policy, arm in (('detached', first), ('full', second)):
                    best = arm['best_objective']
                    iterations = max(point['iteration'] for point in arm['trace'])
                    earlier = max(point['objective'] for point in arm['trace'] if point['iteration'] <= 3 * iterations // 4)
                    values[policy] = {
                        'best_objective': best,
                        'final_quarter_gain': best - earlier,
                        'selected_iteration': arm['selected_iteration'],
                        'target_survival': arm.get('target_survival')
                    }

                comparisons.append({
                    'sample_token': left['sample_token'],
                    'arm': name,
                    'objective_difference_full_minus_detached': second['best_objective'] - first['best_objective'],
                    **values
                })

        paired[kind] = comparisons

    measured = sum(status['elapsed_seconds'] for status in statuses) / 3600
    projected_stage = sum(job['generation_seconds'] for job in estimate['jobs'] if job['stage'] == 'policy_comparison') / 3600
    factors = {}
    for job, status in zip(plan['jobs'], statuses):
        forecast = next(
            item for item in estimate['jobs']
            if item['stage'] == 'policy_comparison' and item['kind'] == job['kind']
            and item['gradient_policy'] == job['gradient_policy']
        )
        # Forecast already includes 30% margin; only increase the remaining budget.
        factors[job['name']] = max(1., status['elapsed_seconds'] / forecast['generation_seconds'])

    remaining = sum(
        job['generation_seconds'] * factors[f"{job['kind']}-{job['gradient_policy']}"]
        for job in estimate['jobs'] if job['stage'] != 'policy_comparison'
    ) / 3600
    projected_total = measured + remaining + estimate['fresh_replay_gpu_hours']
    study = _checked(plan['study'])
    output = Path(plan['roots']['output']) / 'comparison.json'
    failed_seconds = 0.
    for status in statuses:
        prior = status.get('previous_attempt')
        while prior:
            failed_seconds += prior.get('elapsed_seconds', 0.)
            prior = prior.get('previous_attempt')

    projected_total += failed_seconds / 3600
    comparison = {
        'status': 'complete',
        'study': plan['study'],
        'execution_plan': _reference(logs / 'plan.json'),
        'variants': variants,
        'paired': paired,
        'measured_generation_gpu_hours': measured,
        'failed_attempt_gpu_hours': failed_seconds / 3600,
        'original_stage_generation_gpu_hours': projected_stage,
        'projected_total_gpu_hours': projected_total,
        'within_compute_cap': projected_total <= study['compute_cap_gpu_hours'],
        'next_stage_automatic': False,
        'independent_patch_replay': False,
        'notes': (
            "Calibration observations only; fixed-budget gradient-policy comparison, not convergence or confirmation. "
            "Pooled metrics retain each policy's distinct population. Survivor errors exclude disappeared targets; "
            "inspect disappearances separately. Generation-time replay and hashes verified; independent patch replay pending. "
            "Remaining cost retains the original margin and increases it where measured jobs exceeded their forecasts."
        )
    }
    _write(output, comparison)
    return output


def _run_comparison(path: Path, verify_only: bool = False) -> None:
    plan = _load_comparison(path)
    logs = Path(plan['roots']['logs'])
    with (logs / 'coordinator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify_only:
            print(f"Verified comparison: {_finish_comparison(plan)}", flush=True)
            return

        devices = list(dict.fromkeys(job['device'] for job in plan['jobs']))
        if not torch.cuda.is_available() or any(int(device.split(':')[1]) >= torch.cuda.device_count() for device in devices):
            raise RuntimeError("Restore access to the scheduled CUDA devices before running comparison.")

        status = {
            'status': 'running',
            'pid': os.getpid(),
            'started_unix': time.time(),
            'plan': _reference(path),
            'worker_pids': []
        }
        processes = []
        context = multiprocessing.get_context('spawn')
        try:
            for device in devices:
                process = context.Process(target=_comparison_worker, args=(plan, device))
                process.start()
                processes.append(process)
                status['worker_pids'].append(process.pid)

            _write(logs / 'status.json', status)
            while any(process.is_alive() for process in processes):
                for process in processes:
                    process.join(timeout=1)
                    if process.exitcode not in (None, 0):
                        raise RuntimeError("Comparison worker failed; inspect its log before resuming.")

                if len(devices) * (time.time() - status['started_unix']) > _read(Path(plan['study']['path']))['compute_cap_gpu_hours'] * 3600:
                    raise RuntimeError("Comparison exhausted the study compute cap; no automatic continuation.")

            if any(process.exitcode != 0 for process in processes):
                raise RuntimeError("Comparison worker failed.")

            result = _finish_comparison(plan)
            status.update(status='complete', report=_reference(result), finished_unix=time.time())
            print(f"Comparison complete; review before longer schedules: {result}", flush=True)
        except BaseException as error:
            for process in processes:
                if process.is_alive():
                    process.terminate()

            for process in processes:
                process.join()

            for job in plan['jobs']:
                job_path = logs / 'jobs' / f"{job['name']}.json"
                state = _read(job_path) if job_path.exists() else {}
                if state.get('status') == 'running':
                    state.update(
                        status='interrupted',
                        elapsed_seconds=time.time() - state['started_unix'],
                        finished_unix=time.time()
                    )
                    _write(job_path, state)

            status.update(status='failed', error=str(error), finished_unix=time.time())
            raise
        finally:
            _write(logs / 'status.json', status)


def main(command: str, device: str, kinds: List[str], comparison_plan: Path) -> None:
    if command == 'prepare':
        _prepare()
    elif command == 'gate':
        _gate(device)
    elif command == 'estimate':
        _estimate()
    elif command == 'prepare-comparison':
        _prepare_comparison(comparison_plan)
    elif command in ('compare', 'verify-comparison'):
        _run_comparison(comparison_plan, verify_only=command == 'verify-comparison')
    else:
        _benchmark(device, kinds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Freeze and benchmark the bounded AUD-001/AUD-012 study")
    parser.add_argument(
        'command',
        choices=['prepare', 'gate', 'benchmark', 'estimate', 'prepare-comparison', 'compare', 'verify-comparison']
    )
    parser.add_argument(
        '--comparison-plan',
        type=Path,
        default=Path('logs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/plan.json'),
        help="Resolved comparison execution plan; defaults to the current audit study"
    )
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--kinds', nargs='+', choices=['pgd', 'front', 'all_cameras', 'paired'], default=['pgd', 'front'])
    args = parser.parse_args()
    main(args.command, args.device, args.kinds, args.comparison_plan)
