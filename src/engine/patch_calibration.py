import contextlib
import hashlib
import json
import multiprocessing
import os
import random
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from .patch_evaluation import (
    _coverage_bin,
    _write_report,
    evaluate_patch_scenes,
    summarize_patch_calibrations,
    summarize_patch_records
)
from ..configs import PatchDiagnosticConfig, RobustnessEvaluationConfig
from ..utils.data import DETECTION_CLASSES, artifact_sha256


def _select_coverage_samples(rows: Sequence[Dict], count: int, seed: int) -> List[Dict]:
    selected, used_scenes, features = [], set(), Counter()
    while len(selected) < count:
        available = [row for row in rows if row['scene'] not in used_scenes]
        if not available:
            raise ValueError("Insufficient eligible scenes for the predetermined calibration sample.")

        def priority(row: Dict) -> Tuple[float, str]:
            diversity = sum(
                (4 if feature.startswith('class:') else 2 if feature.startswith('distance:') else 1)
                / (1 + features[feature]) for feature in row['features']
            )
            tie = hashlib.sha256(f"{seed}:{row['sample_token']}".encode('utf-8')).hexdigest()
            return -diversity, tie

        chosen = min(available, key=priority)
        selected.append(chosen)
        used_scenes.add(chosen['scene'])
        features.update(chosen['features'])

    return selected


def prepare_patch_calibration(
    config: PatchDiagnosticConfig,
    coverage_path: Path,
    previous_decision_path: Path,
    run_name: str,
    calibration_count: int = 8,
    confirmation_count: int = 4
) -> Path:
    """
    Freeze clean-data sample selection and a bounded patch strength experiment.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Base YAML settings; the study fixes 40/80 updates at scale 0.2 and
        separately tests scales 0.1, 0.3, and 0.4 with 80 updates.
    coverage_path : Path
        Complete all-policy development coverage report with hashed frame records.
    previous_decision_path : Path
        Historical decision whose calibration and confirmation scenes are kept
        out of the new confirmation pool.
    run_name : str
        New parent directory shared by outputs, logs, and saved patches.
    calibration_count : int
        Distinct calibration scenes selected independently for each policy.
    confirmation_count : int
        Distinct confirmation scenes per policy, disjoint from calibration.

    Returns
    -------
    Path
        Immutable resolved `plan.json` under logs. Selection uses only clean
        associations and geometry; no attack outcomes influence the schedule.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Calibration run name must be one directory name.")
    if calibration_count < 2 or confirmation_count < 2:
        raise ValueError("Calibration and confirmation each require at least two scenes.")
    if config.scale != 0.2 or config.step_size != 4 / 255 or config.restarts != 1 or not config.random_start:
        raise ValueError("This study requires scale 0.2, step 4/255, one restart, and a random start.")

    coverage = json.loads(coverage_path.read_text(encoding='utf-8'))
    previous = json.loads(previous_decision_path.read_text(encoding='utf-8'))
    provenance = coverage['provenance']
    if coverage['status'] != 'complete' or not provenance['eligibility_only'] or not provenance['complete_scenes']:
        raise ValueError("Sample selection requires a complete clean coverage census.")
    if previous['checkpoint_sha256'] != provenance['checkpoint_sha256']:
        raise ValueError("Historical calibration and coverage must use the same detector.")
    if artifact_sha256(Path(config.evaluation.source_path)) != provenance['source_sha256']:
        raise ValueError("Coverage source differs from the current experiment.")
    if artifact_sha256(Path(config.evaluation.manifest_path)) != provenance['partition_sha256']:
        raise ValueError("Coverage partition differs from the current experiment.")

    for key in ('scale', 'match_distance', 'near_depth'):
        if getattr(config, key) != provenance['config'][key]:
            raise ValueError(f"Coverage geometry differs in `{key}`.")

    rows = {policy: [] for policy in ('front', 'all_cameras', 'paired')}
    tokens = []
    for reference in coverage['frames']:
        path = Path(reference['path'])
        if artifact_sha256(path) != reference['sha256']:
            raise ValueError("Coverage frame hash mismatch.")

        frame = json.loads(path.read_text(encoding='utf-8'))
        tokens.append(frame['sample_token'])
        if tokens[-1] != reference['sample_token']:
            raise ValueError("Coverage sample identity mismatch.")

        for policy in rows:
            selection = frame['policy_selections'][policy]
            if selection['status'] != 'eligible':
                continue

            target = selection['target']
            candidate = next(item for item in frame['candidates'] if item['target'] == target)
            placed = [item for item in candidate['placements'].values() if item['status'] == 'placed']
            placements = selection['placements']['front' if policy == 'front' else 'joint' if policy == 'paired' else 'all_cameras']
            support = [item for item in placements.values() if item['status'] == 'placed']
            box = frame['targets']['boxes'][target['target_index']]
            distance = (box[0] ** 2 + box[1] ** 2) ** 0.5
            area = sum(item['pixel_area'] for item in support)
            features = [
                f"class:{DETECTION_CLASSES[target['label']]}",
                f"distance:{_coverage_bin(distance, (0, 10, 20, 30, 40, 50))}",
                f"cameras:{len(placed)}",
                f"area:{_coverage_bin(area, (0, 1, 100, 1000, 10000))}",
                f"clipped:{any(item['clipped'] for item in support)}",
                f"front_support:{candidate['placements']['CAM_FRONT']['status'] == 'placed'}",
                f"legacy_eligible:{frame['policy_selections']['legacy_paired']['status'] == 'eligible'}"
            ]
            rows[policy].append({
                'scene': frame['scene'],
                'frame_index': frame['frame_index'],
                'sample_token': frame['sample_token'],
                'target': target,
                'distance_m': distance,
                'pixel_area': area,
                'features': features,
                'coverage_frame': reference
            })

    if tokens != provenance['sample_tokens'] or len(tokens) != len(set(tokens)):
        raise ValueError("Coverage schedule must contain exactly its unique recorded samples.")

    historical = set(previous['selection']['calibration_scenes'] + previous['selection']['confirmation_scenes'])
    scenes = set(provenance['config']['scenes'])
    remaining = sorted(scenes - historical)
    random.Random(config.seed).shuffle(remaining)
    confirmation_scenes = set(remaining[:10])
    calibration_scenes = scenes - confirmation_scenes
    selections, jobs = {}, []
    for policy, candidates in rows.items():
        selections[policy] = {}
        for stage, pool, count in (
            ('calibration', calibration_scenes, calibration_count),
            ('confirmation', confirmation_scenes, confirmation_count)
        ):
            selected = _select_coverage_samples([row for row in candidates if row['scene'] in pool], count, config.seed)
            selections[policy][stage] = selected
            for scale, iterations, subset in (
                (0.2, 40, selected), (0.2, 80, selected),
                (0.1, 80, selected[:2]), (0.3, 80, selected[:2]), (0.4, 80, selected[:2])
            ):
                jobs.append({
                    'name': f'{stage}-{policy}-s{round(scale * 100):02d}-i{iterations}',
                    'stage': stage,
                    'policy': policy,
                    'scale': scale,
                    'iterations': iterations,
                    'samples': sorted(subset, key=lambda row: (row['scene'], row['frame_index']))
                })

    roots = {
        'output': str(Path(config.evaluation.output_dir) / run_name),
        'logs': str(Path(config.evaluation.logging_dir) / run_name),
        'artifacts': str(Path(config.artifact_dir) / run_name)
    }
    if len(set(roots.values())) != 3 or any(Path(path).exists() for path in roots.values()):
        raise ValueError("Calibration requires distinct new parent directories.")

    plan = {
        'schema_version': 1,
        'scope': "Stratified single-frame development strength confirmation; not full-corpus evaluation or temporal attacks.",
        'base_config': asdict(config),
        'roots': roots,
        'coverage': {'path': str(coverage_path), 'sha256': artifact_sha256(coverage_path)},
        'previous_decision': {'path': str(previous_decision_path), 'sha256': artifact_sha256(previous_decision_path)},
        'checkpoint_sha256': provenance['checkpoint_sha256'],
        'source_sha256': provenance['source_sha256'],
        'partition_sha256': provenance['partition_sha256'],
        'selection_rule': (
            "Seeded disjoint scene pools; greedy clean-feature diversity with inverse-frequency weights: "
            "class 4, distance 2, other features 1; SHA256 sample-token ties; one frame per scene per policy."
        ),
        'confirmation_pool_rule': "First ten seeded-shuffled scenes after excluding all historical calibration and confirmation scenes.",
        'calibration_scene_pool': sorted(calibration_scenes),
        'confirmation_scene_pool': sorted(confirmation_scenes),
        'selections': selections,
        'jobs': jobs,
        'scale_ablation_rule': (
            "First two clean-selected samples per stage and policy at each additional scale; "
            "new scale may change target or eligibility, reported separately."
        ),
        'decision_rule': (
            "Retain 80 updates only if mean gain exceeds both controls and is no lower than 40 "
            "for every objective/arm in both stages; otherwise require review. "
            "Scale remains 0.2; spatial budgets are never pooled or selected by worst damage."
        ),
        'code_sha256': {
            str(path): artifact_sha256(path) for path in (
                Path(__file__).relative_to(Path.cwd()), Path('src/engine/patch_evaluation.py'),
                Path('src/attacks/patch_geometry.py'), Path('src/attacks/patch.py'), Path('src/attacks/pgd.py')
            )
        }
    }
    for name in ('output', 'logs'):
        Path(roots[name]).mkdir(parents=True, exist_ok=False)

    path = Path(roots['logs']) / 'plan.json'
    _write_report(path, plan)
    return path


def _calibration_config(plan: Dict, job: Dict, device: str) -> PatchDiagnosticConfig:
    payload = plan['base_config'].copy()
    evaluation = RobustnessEvaluationConfig(**payload.pop('evaluation'))
    config = PatchDiagnosticConfig(**payload, evaluation=evaluation)
    return replace(
        config,
        evaluation=replace(
            evaluation,
            device=device,
            output_dir=plan['roots']['output'],
            logging_dir=plan['roots']['logs']
        ),
        artifact_dir=plan['roots']['artifacts'],
        selection_policy=job['policy'],
        scale=job['scale'],
        iterations=job['iterations'],
        scenes=tuple(row['scene'] for row in job['samples']),
        frame_indices=None,
        scene_frame_indices={row['scene']: (row['frame_index'],) for row in job['samples']}
    )


def verify_patch_calibration_job(path: Path, job: Dict, plan: Dict) -> Dict:
    """
    Verify a serialized calibration job against its frozen plan and artifacts.

    Parameters
    ----------
    path : Path
        Completed job's `metrics.json`.
    job : Dict
        Named schedule and attack settings from the resolved study plan.
    plan : Dict
        Resolved source identity, base configuration, and clean-data evidence.

    Returns
    -------
    Dict
        Verified report. Recomputed metrics use JSON-compatible keys before
        exact comparison; numeric differences still fail verification.
    """
    report = json.loads(path.read_text(encoding='utf-8'))
    if report['status'] != 'complete' or report['provenance']['sample_tokens'] != [row['sample_token'] for row in job['samples']]:
        raise ValueError("Calibration job is incomplete or differs from its frozen schedule.")

    provenance = report['provenance']
    expected_config = _calibration_config(plan, job, provenance['config']['evaluation']['device'])
    if provenance['config'] != json.loads(json.dumps(asdict(expected_config))):
        raise ValueError("Calibration job settings differ from the frozen plan.")

    for key in ('checkpoint_sha256', 'source_sha256', 'partition_sha256'):
        if provenance[key] != plan[key]:
            raise ValueError(f"Calibration source differs in `{key}`.")

    samples = {row['sample_token']: row for row in job['samples']}
    records = []
    for reference in report['frames']:
        frame_path = Path(reference['path'])
        if artifact_sha256(frame_path) != reference['sha256']:
            raise ValueError("Calibration frame hash mismatch.")

        frame = json.loads(frame_path.read_text(encoding='utf-8'))
        if frame['sample_token'] != reference['sample_token']:
            raise ValueError("Calibration frame identity differs from its reference.")
        sample = samples[frame['sample_token']]
        clean_reference = sample['coverage_frame']
        if artifact_sha256(Path(clean_reference['path'])) != clean_reference['sha256']:
            raise ValueError("Clean selection evidence changed after planning.")

        clean_frame = json.loads(Path(clean_reference['path']).read_text(encoding='utf-8'))
        for key in ('warmup_tokens', 'observation_sha256', 'source_image_sha256', 'targets', 'clean_predictions'):
            if frame[key] != clean_frame[key]:
                raise ValueError(f"Calibration observation differs from the clean survey in `{key}`.")

        if job['scale'] == 0.2 and (
            frame['status'] != 'complete' or frame['target'] != samples[frame['sample_token']]['target']
        ):
            raise ValueError("Primary calibration target differs from the clean survey selection.")

        for arm in frame['arms'].values():
            if artifact_sha256(Path(arm['artifact_path'])) != arm['artifact_sha256']:
                raise ValueError("Calibration texture hash mismatch.")
            if not all(arm[key] for key in ('rgb_replay_exact', 'prediction_replay_verified', 'outside_mask_exact')):
                raise ValueError("Calibration replay or support verification failed.")

        records.append(frame)

    if [frame['sample_token'] for frame in records] != provenance['sample_tokens']:
        raise ValueError("Calibration frame references differ from the frozen schedule.")

    pooled = json.loads(json.dumps(summarize_patch_records(records), allow_nan=False))
    if pooled['coverage'] != report['coverage'] or pooled['arms'] != report['arms']:
        raise ValueError("Calibration pooled metrics differ from their frame reports.")

    return report


def _calibration_worker(plan: Dict, jobs: Sequence[Dict], device: str) -> None:
    logs = Path(plan['roots']['logs'])
    worker_log = logs / f"worker-{device.replace(':', '-')}.log"
    with worker_log.open('a', encoding='utf-8', buffering=1) as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            for job in jobs:
                status_path = logs / 'jobs' / f"{job['name']}.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                if _recover_completed_job(plan, job):
                    print(f"Reusing verified job: {job['name']}", flush=True)
                    continue

                attempt = status.get('attempt', 0) + 1
                name = f"{job['name']}-attempt{attempt:02d}"
                config = _calibration_config(plan, job, device)
                status = {'status': 'running', 'attempt': attempt, 'device': device, 'started_unix': time.time()}
                _write_report(status_path, status)
                try:
                    result = evaluate_patch_scenes(config, name)
                    verify_patch_calibration_job(result, job, plan)
                    status.update(status='complete', report_path=str(result), finished_unix=time.time())
                except BaseException as error:
                    status.update(status='failed', error=str(error), finished_unix=time.time())
                    _write_report(status_path, status)
                    raise

                _write_report(status_path, status)


def _finish_patch_calibration(plan: Dict, plan_path: Path) -> Path:
    output, logs = Path(plan['roots']['output']), Path(plan['roots']['logs'])
    reports, comparisons, checks, ablations = {}, {}, {}, {}
    for job in plan['jobs']:
        state = json.loads((logs / 'jobs' / f"{job['name']}.json").read_text())
        path = Path(state['report_path'])
        report = verify_patch_calibration_job(path, job, plan)
        reports[job['name']] = {'path': str(path), 'sha256': artifact_sha256(path)}
        if job['scale'] != 0.2:
            target_changes = []
            for reference, sample in zip(report['frames'], job['samples']):
                frame = json.loads(Path(reference['path']).read_text(encoding='utf-8'))
                target_changes.append({
                    'sample_token': sample['sample_token'],
                    'status': frame['status'],
                    'same_target_as_scale02': frame['status'] == 'complete' and frame['target'] == sample['target']
                })

            ablations[job['name']] = {
                'scale': job['scale'], 'stage': job['stage'], 'policy': job['policy'],
                'coverage': report['coverage'], 'arms': report['arms'],
                'target_comparison_to_scale02': target_changes,
                'reference': reports[job['name']]
            }

    for policy in plan['selections']:
        for stage in ('calibration', 'confirmation'):
            prefix = f'{stage}-{policy}-s20'
            comparison = summarize_patch_calibrations([
                Path(reports[f'{prefix}-i{iterations}']['path']) for iterations in (40, 80)
            ])
            destination = output / f'{stage}-{policy}-comparison.json'
            _write_report(destination, comparison)
            comparisons[f'{stage}-{policy}'] = {'path': str(destination), 'sha256': artifact_sha256(destination)}
            variants = {value['optimization']['iterations']: value for value in comparison['variants'].values()}
            for arm, strong in variants[80]['paired_objective_comparisons'].items():
                weak = variants[40]['paired_objective_comparisons'][arm]
                checks[f'{stage}-{policy}-{arm}'] = {
                    'gain_40': weak['mean_objective_gain'],
                    'gain_80': strong['mean_objective_gain'],
                    'gain_over_random_80': strong['mean_gain_over_random'],
                    'gain_over_gray_80': strong['mean_gain_over_constant'],
                    'passed': (
                        strong['mean_objective_gain'] >= weak['mean_objective_gain'] - 1e-6
                        and strong['mean_gain_over_random'] > 0
                        and strong['mean_gain_over_constant'] > 0
                    )
                }

    passed = all(item['passed'] for item in checks.values())
    decision = {
        'status': 'confirmed' if passed else 'needs_review',
        'scope': plan['scope'],
        'checkpoint_sha256': plan['checkpoint_sha256'],
        'selected_optimization': {'iterations': 80, 'step_size': 4 / 255, 'restarts': 1} if passed else None,
        'selected_scale': 0.2,
        'rationale': plan['decision_rule'],
        'strength_checks': checks,
        'comparisons': comparisons,
        'scale_ablations': ablations,
        'reports': reports,
        'plan': {'path': str(plan_path), 'sha256': artifact_sha256(plan_path)},
        'unique_base_observations': len({
            row['sample_token'] for stages in plan['selections'].values() for rows in stages.values() for row in rows
        }),
        'limitations': [
            "Clean-eligibility-conditioned samples are not a full development or evaluation corpus.",
            "Scale ablations use two observations per stage and policy; target identity and eligibility may change with scale.",
            "Mean surrogate gains do not imply every detection worsens or that optimization has converged.",
            "Read survivor-only localization errors with disappearance counts; camera policies can select different objects.",
            "Single-frame clean history does not establish temporal attack behavior."
        ]
    }
    destination = output / 'decision.json'
    _write_report(destination, decision)
    return destination


def _load_calibration_plan(plan_path: Path) -> Dict:
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for name, expected in plan['code_sha256'].items():
        if artifact_sha256(Path(name)) != expected:
            raise ValueError(f"Calibration code changed after planning: {name}")

    for name in ('coverage', 'previous_decision'):
        reference = plan[name]
        if artifact_sha256(Path(reference['path'])) != reference['sha256']:
            raise ValueError("Calibration evidence changed after planning.")

    for key, field in (('source_sha256', 'source_path'), ('partition_sha256', 'manifest_path')):
        if artifact_sha256(Path(plan['base_config']['evaluation'][field])) != plan[key]:
            raise ValueError("Frozen experiment identity changed after planning.")

    if 'continuation_of' in plan:
        reference = plan['continuation_of']
        parent_path = Path(reference['path'])
        if artifact_sha256(parent_path) != reference['sha256']:
            raise ValueError("Original calibration plan hash mismatch.")

        original = json.loads(parent_path.read_text(encoding='utf-8'))
        ignored = {'code_sha256', 'continuation_of', 'continuation_reason'}
        if (
            {key: value for key, value in original.items() if key not in ignored}
            != {key: value for key, value in plan.items() if key not in ignored}
        ):
            raise ValueError("A recovery continuation must preserve the frozen experimental plan.")

    return plan


def _assert_no_live_coordinator(logs: Path) -> None:
    status_path = logs / 'status.json'
    old = json.loads(status_path.read_text()) if status_path.exists() else {}
    if old.get('status') in ('running', 'failed'):
        for pid in [old['pid'], *old.get('worker_pids', [])]:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue

            raise RuntimeError("This calibration still has a live coordinator or worker.")


def _recover_completed_job(plan: Dict, job: Dict) -> bool:
    logs = Path(plan['roots']['logs'])
    status_path = logs / 'jobs' / f"{job['name']}.json"
    if not status_path.exists():
        return False

    status = json.loads(status_path.read_text(encoding='utf-8'))
    if status.get('status') == 'complete':
        verify_patch_calibration_job(Path(status['report_path']), job, plan)
        return True
    if not status.get('attempt'):
        return False

    name = f"{job['name']}-attempt{status['attempt']:02d}"
    report_path = Path(plan['roots']['output']) / name / 'metrics.json'
    if not report_path.exists():
        return False

    verify_patch_calibration_job(report_path, job, plan)
    recovered = {
        **status,
        'status': 'complete',
        'report_path': str(report_path),
        'report_sha256': artifact_sha256(report_path),
        'recovered_unix': time.time(),
        'previous_status': status
    }
    recovered.pop('error', None)
    _write_report(status_path, recovered)
    return True


def recover_patch_calibration_jobs(plan_path: Path) -> List[str]:
    """
    Adopt complete verified attempts without rerunning attacks or requiring CUDA.

    Parameters
    ----------
    plan_path : Path
        Frozen plan or an auditable recovery continuation of that plan.

    Returns
    -------
    List[str]
        Names of newly recovered jobs. Prior failure metadata remains in each
        recovered status record; incomplete attempts remain untouched.
    """
    plan = _load_calibration_plan(plan_path)
    logs = Path(plan['roots']['logs'])
    _assert_no_live_coordinator(logs)
    recovered = []
    for job in plan['jobs']:
        path = logs / 'jobs' / f"{job['name']}.json"
        status = json.loads(path.read_text()) if path.exists() else {}
        if _recover_completed_job(plan, job) and status.get('status') != 'complete':
            recovered.append(job['name'])

    return recovered


def run_patch_calibration(plan_path: Path, devices: Sequence[str]) -> Path:
    """
    Execute or resume independent calibration jobs, then verify and compare them.

    Parameters
    ----------
    plan_path : Path
        Frozen plan returned by `prepare_patch_calibration`.
    devices : Sequence[str]
        Distinct GPU devices, one worker per device. Complete verified jobs are
        reused. An interrupted job gets a new attempt, preserving its old files.

    Returns
    -------
    Path
        Decision report with separate iteration comparisons and spatial budgets.
        A completed experiment can require review rather than confirm a preset.
    """
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Provide distinct worker devices.")

    plan = _load_calibration_plan(plan_path)
    for name in devices:
        device = torch.device(name)
        if device.type == 'cuda' and (
            not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())
        ):
            raise RuntimeError("CUDA devices are unavailable; restore GPU driver access before resuming calibration.")

    logs = Path(plan['roots']['logs'])
    (logs / 'jobs').mkdir(exist_ok=True)
    status_path = logs / 'status.json'
    _assert_no_live_coordinator(logs)

    status = {
        'status': 'running',
        'pid': os.getpid(),
        'devices': list(devices),
        'started_unix': time.time(),
        'worker_pids': [],
        'plan_path': str(plan_path),
        'plan_sha256': artifact_sha256(plan_path)
    }
    _write_report(status_path, status)
    assignments = [[] for device in devices]
    loads = [0] * len(devices)
    for policy in ('paired', 'front', 'all_cameras'):
        jobs = [job for job in plan['jobs'] if job['policy'] == policy]
        jobs.sort(key=lambda job: (job['scale'] != 0.2, job['stage'] == 'confirmation', job['iterations'], job['name']))
        index = min(range(len(devices)), key=lambda index: loads[index])
        assignments[index].extend(jobs)
        loads[index] += sum(job['iterations'] * len(job['samples']) * (2 if policy == 'paired' else 1) for job in jobs)

    context = multiprocessing.get_context('spawn')
    processes = []
    try:
        for device, jobs in zip(devices, assignments):
            if jobs:
                process = context.Process(target=_calibration_worker, args=(plan, jobs, device))
                process.start()
                processes.append(process)
                status['worker_pids'].append(process.pid)
                _write_report(status_path, status)

        for process in processes:
            process.join()

        if any(process.exitcode != 0 for process in processes):
            raise RuntimeError("A calibration worker failed; inspect worker logs and resume the frozen plan.")

        decision = _finish_patch_calibration(plan, plan_path)
        status.update(status='complete', decision_path=str(decision), finished_unix=time.time())
    except BaseException as error:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

        status.update(status='failed', error=str(error), finished_unix=time.time())
        _write_report(status_path, status)
        raise

    _write_report(status_path, status)
    return decision
