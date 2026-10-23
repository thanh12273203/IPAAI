import contextlib
import hashlib
import json
import multiprocessing
import os
import queue
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from .adversarial import load_adversarial_experiment
from .patch_evaluation import _write_report, evaluate_patch_scenes, summarize_patch_records
from ..configs import PatchDiagnosticConfig, RobustnessEvaluationConfig
from ..utils.data import artifact_sha256


_LOCALIZATION_OBJECTIVES = ('planar_center', 'orientation')
_POLICIES = ('front', 'all_cameras', 'paired')


def _reference(path: Path) -> Dict:
    return {'path': str(path), 'sha256': artifact_sha256(path)}


def _read_reference(reference: Dict) -> Dict:
    path = Path(reference['path'])
    if artifact_sha256(path) != reference['sha256']:
        raise ValueError(f"Patch corpus evidence changed: {path}")

    return json.loads(path.read_text(encoding='utf-8'))


def _scene_config(plan: Dict, job: Dict, device: str) -> PatchDiagnosticConfig:
    payload = dict(plan['base_config'])
    evaluation = RobustnessEvaluationConfig(**payload.pop('evaluation'))
    return replace(
        PatchDiagnosticConfig(evaluation=evaluation, **payload),
        evaluation=replace(
            evaluation,
            device=device,
            output_dir=plan['roots']['output'],
            logging_dir=plan['roots']['logs']
        ),
        artifact_dir=plan['roots']['artifacts'],
        selection_policy=job['policy'],
        scenes=(job['scene'],),
        frame_indices=None,
        scene_frame_indices=None
    )


def prepare_patch_corpus(
    config: PatchDiagnosticConfig,
    decision_path: Path,
    coverage_path: Path,
    run_name: str
) -> Path:
    """
    Freeze a development localization corpus and estimate its resource needs.

    Parameters
    ----------
    config : PatchDiagnosticConfig
        Base settings matching the confirmed calibration protocol.
    decision_path : Path
        Confirmed strength decision with hashed calibration reports.
    coverage_path : Path
        Complete clean development survey with hashed frame records.
    run_name : str
        New directory name shared by logs, outputs, and patch artifacts.

    Returns
    -------
    Path
        Immutable plan for all development scenes and three camera policies.
        Estimates use measured calibration runtimes and artifact sizes.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Patch corpus name must be one directory name.")

    decision = json.loads(decision_path.read_text(encoding='utf-8'))
    coverage = json.loads(coverage_path.read_text(encoding='utf-8'))
    if (
        decision['status'] != 'confirmed'
        or not decision['strength_checks']
        or not all(check['passed'] for check in decision['strength_checks'].values())
    ):
        raise ValueError("A confirmed strength decision is required before full evaluation.")

    calibration = _read_reference(decision['plan'])
    source, partition = load_adversarial_experiment(
        config.evaluation.manifest_path,
        config.evaluation.source_path
    )
    if (
        source['checkpoint_sha256'] != decision['checkpoint_sha256']
        or coverage['provenance']['checkpoint_sha256'] != source['checkpoint_sha256']
        or coverage['status'] != 'complete'
        or not coverage['provenance']['complete_scenes']
        or not coverage['provenance']['eligibility_only']
    ):
        raise ValueError("Coverage and calibration must describe the same frozen detector.")

    for name in ('source', 'partition'):
        field = 'source_path' if name == 'source' else 'manifest_path'
        expected = artifact_sha256(Path(getattr(config.evaluation, field)))
        if coverage['provenance'][f'{name}_sha256'] != expected or calibration[f'{name}_sha256'] != expected:
            raise ValueError("Patch evidence uses a different source or scene partition.")

    settings = asdict(config)
    if config.decoder_gradient_policy != calibration['base_config'].get('decoder_gradient_policy', 'detached'):
        raise ValueError("Patch decoder gradient policy differs from calibration.")

    for key in ('scale', 'match_distance', 'near_depth', 'random_start', 'seed', 'constant_color'):
        if json.loads(json.dumps(settings[key])) != calibration['base_config'][key]:
            raise ValueError(f"Patch settings differ from calibration in `{key}`.")

    if config.scale != decision['selected_scale'] or any(
        settings[key] != value for key, value in decision['selected_optimization'].items()
    ):
        raise ValueError("Patch optimization differs from the confirmed preset.")

    scenes = defaultdict(list)
    frames = {}
    for reference in coverage['frames']:
        frame = _read_reference(reference)
        token = frame['sample_token']
        if token != reference['sample_token'] or token in frames:
            raise ValueError("Coverage contains duplicate or inconsistent sample identities.")

        frames[token] = frame
        scenes[frame['scene']].append(reference)

    if set(scenes) != {scene['name'] for scene in partition['development_scenes']}:
        raise ValueError("The corpus must include every development scene and no other scenes.")
    if list(frames) != coverage['provenance']['sample_tokens']:
        raise ValueError("Coverage frame order differs from its declared schedule.")

    for references in scenes.values():
        for index, reference in enumerate(references):
            frame = frames[reference['sample_token']]
            if frame['frame_index'] != index or frame['warmup_tokens'] != [row['sample_token'] for row in references[:index]]:
                raise ValueError("Coverage must contain complete chronological scenes from frame zero.")

    measurements = {}
    for policy in _POLICIES:
        seconds, sizes, report_sizes = [], [], []
        for name, reference in decision['reports'].items():
            if not name.startswith(f'calibration-{policy}-s20-i80'):
                continue

            report = _read_reference(reference)
            for frame_reference in report['frames']:
                frame = _read_reference(frame_reference)
                arms = [arm for name, arm in frame['arms'].items() if name.startswith(_LOCALIZATION_OBJECTIVES)]
                seconds.append(sum(arm['runtime_seconds'] for arm in arms))
                sizes.append(sum(Path(arm['artifact_path']).stat().st_size for arm in arms))
                report_sizes.append(Path(frame_reference['path']).stat().st_size)

        if not seconds:
            raise ValueError(f"Missing measured calibration work for {policy}.")

        measurements[policy] = {
            'measured_frames': len(seconds),
            'mean_attack_seconds': sum(seconds) / len(seconds),
            'mean_artifact_bytes': sum(sizes) / len(sizes),
            'max_report_bytes': max(report_sizes)
        }

    roots = {
        'logs': str(Path(config.evaluation.logging_dir) / run_name),
        'output': str(Path(config.evaluation.output_dir) / run_name),
        'artifacts': str(Path(config.artifact_dir) / run_name)
    }
    if len({Path(value).resolve() for value in roots.values()}) != 3 or any(Path(value).exists() for value in roots.values()):
        raise ValueError("Patch corpus roots must be distinct new directories.")

    jobs = []
    for policy in _POLICIES:
        for scene, references in scenes.items():
            eligible = sum(
                frames[row['sample_token']]['policy_selections'][policy]['status'] == 'eligible'
                for row in references
            )
            measured = measurements[policy]
            jobs.append({
                'name': f'{policy}-{scene}',
                'policy': policy,
                'scene': scene,
                'frames': references,
                'expected_eligible': eligible,
                'estimated_seconds': 60 + 1.3 * (eligible * measured['mean_attack_seconds'] + 2 * len(references)),
                'estimated_bytes': int(2 * (eligible * measured['mean_artifact_bytes'] + len(references) * measured['max_report_bytes']))
            })

    plan = {
        'schema_version': 1,
        'scope': 'Full development localization evaluation with isolated clean history',
        'base_config': settings,
        'objectives': list(_LOCALIZATION_OBJECTIVES),
        'roots': roots,
        'source': _reference(Path(config.evaluation.source_path)),
        'partition': _reference(Path(config.evaluation.manifest_path)),
        'decision': _reference(decision_path),
        'coverage': _reference(coverage_path),
        'checkpoint_sha256': source['checkpoint_sha256'],
        'jobs': jobs,
        'unique_frames': len(frames),
        'scene_count': len(scenes),
        'measurements': measurements,
        'estimate': {
            'gpu_hours': sum(job['estimated_seconds'] for job in jobs) / 3600,
            'artifact_and_report_bytes': sum(job['estimated_bytes'] for job in jobs),
            'method': (
                "Measured 80-update localization arms and controls; 30% runtime margin, "
                "two seconds per clean frame, 60 seconds per scene startup, and 2x storage margin. "
                "Estimates exclude preserved failed attempts and depend on cluster load."
            )
        },
        'code_sha256': {
            str(path): artifact_sha256(path)
            for path in sorted([*Path('src').rglob('*.py'), Path('scripts/evaluate_patch.py')])
        }
    }
    logs = Path(roots['logs'])
    logs.mkdir(parents=True)
    _write_report(logs / 'plan.json', plan)
    return logs / 'plan.json'


def _load_corpus_plan(path: Path) -> Dict:
    plan = json.loads(path.read_text(encoding='utf-8'))
    for name, digest in plan['code_sha256'].items():
        if artifact_sha256(Path(name)) != digest:
            raise ValueError(f"Patch corpus code changed after planning: {name}")

    for name in ('source', 'partition', 'decision', 'coverage'):
        _read_reference(plan[name])

    return plan


def _verify_scene_report(plan: Dict, job: Dict, path: Path) -> List[Dict]:
    report = json.loads(path.read_text(encoding='utf-8'))
    provenance = report['provenance']
    expected_config = _scene_config(plan, job, provenance['config']['evaluation']['device'])
    if (
        report['status'] != 'complete'
        or provenance['config'] != json.loads(json.dumps(asdict(expected_config)))
        or provenance.get('objectives') != plan['objectives']
        or provenance['sample_tokens'] != [row['sample_token'] for row in job['frames']]
        or not provenance['complete_scenes']
        or provenance['eligibility_only']
        or provenance['checkpoint_sha256'] != plan['checkpoint_sha256']
        or provenance['source_sha256'] != plan['source']['sha256']
        or provenance['partition_sha256'] != plan['partition']['sha256']
    ):
        raise ValueError("Scene report differs from the frozen corpus schedule or settings.")
    if len(report['frames']) != len(job['frames']):
        raise ValueError("Scene report has missing or extra frames.")

    records = []
    for reference, clean_reference in zip(report['frames'], job['frames']):
        frame, clean = _read_reference(reference), _read_reference(clean_reference)
        if frame.get('objectives') != plan['objectives'] or frame['selection_policy'] != job['policy']:
            raise ValueError("Scene frame has different attack objectives.")

        seed = (plan['base_config']['seed'] + int(hashlib.sha256(frame['sample_token'].encode()).hexdigest(), 16)) % 2**63
        if frame['seed'] != seed:
            raise ValueError("Scene frame has a different sample-derived seed.")

        for key in (
            'sample_token', 'scene', 'frame_index', 'warmup_tokens',
            'observation_sha256', 'source_image_sha256', 'clean_predictions', 'targets'
        ):
            if frame[key] != clean[key]:
                raise ValueError(f"Scene frame differs from clean coverage in `{key}`.")

        chosen = clean['policy_selections'][job['policy']]
        expected_status = 'complete' if chosen['status'] == 'eligible' else chosen['status']
        if frame['status'] != expected_status or frame['target'] != chosen['target']:
            raise ValueError("Scene target selection differs from the clean survey.")
        if reference['sample_token'] != frame['sample_token']:
            raise ValueError("Scene reference has a different sample identity.")

        for name, arm in frame['arms'].items():
            camera = name.removeprefix('planar_center_').removeprefix('orientation_')
            camera = camera.removesuffix('_random_texture').removesuffix('_constant_color')
            if arm['placements'] != chosen['placements'][camera]:
                raise ValueError("Scene patch placement differs from clean coverage.")
            if artifact_sha256(Path(arm['artifact_path'])) != arm['artifact_sha256']:
                raise ValueError("Saved patch artifact hash mismatch.")
            if not all(arm[key] for key in ('rgb_replay_exact', 'prediction_replay_verified', 'outside_mask_exact')):
                raise ValueError("Patch RGB, prediction replay, or support verification failed.")

        records.append(frame)

    pooled = json.loads(json.dumps(summarize_patch_records(records), allow_nan=False))
    if pooled['coverage'] != report['coverage'] or pooled['arms'] != report['arms']:
        raise ValueError("Scene aggregate metrics differ from saved predictions.")
    if pooled['coverage']['eligible_frames'] != job['expected_eligible']:
        raise ValueError("Scene eligibility differs from the predetermined clean population.")

    return records


def _completed_scene(plan: Dict, job: Dict) -> bool:
    status_path = Path(plan['roots']['logs']) / 'jobs' / f"{job['name']}.json"
    if not status_path.exists():
        return False

    state = json.loads(status_path.read_text())
    path = Path(plan['roots']['output']) / f"{job['name']}-attempt{state['attempt']:02d}" / 'metrics.json'
    if not path.exists():
        if state['status'] == 'complete':
            raise ValueError("A completed scene is missing its report.")

        return False

    if state['status'] == 'complete' and _reference(path) != state['report']:
        raise ValueError("Completed scene report hash mismatch.")

    _verify_scene_report(plan, job, path)
    if state['status'] != 'complete':
        _write_report(status_path, {
            **state,
            'status': 'complete',
            'report': _reference(path),
            'recovered_unix': time.time(),
            'previous_status': state
        })

    return True


def _corpus_worker(plan: Dict, work: multiprocessing.Queue, device: str) -> None:
    logs = Path(plan['roots']['logs'])
    with (logs / f"worker-{device.replace(':', '-')}.log").open('a', encoding='utf-8', buffering=1) as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            while True:
                try:
                    job = work.get(timeout=1)
                except queue.Empty:
                    return

                status_path = logs / 'jobs' / f"{job['name']}.json"
                previous = json.loads(status_path.read_text()) if status_path.exists() else {}
                attempt = previous.get('attempt', 0) + 1
                name = f"{job['name']}-attempt{attempt:02d}"
                state = {
                    'status': 'running',
                    'attempt': attempt,
                    'device': device,
                    'started_unix': time.time(),
                    'previous_status': previous
                }
                _write_report(status_path, state)
                try:
                    path = evaluate_patch_scenes(
                        config=_scene_config(plan, job, device),
                        run_name=name,
                        objectives=plan['objectives']
                    )
                    _verify_scene_report(plan, job, path)
                    state.update(status='complete', report=_reference(path), finished_unix=time.time())
                except BaseException as error:
                    state.update(status='failed', error=str(error), finished_unix=time.time())
                    _write_report(status_path, state)
                    raise

                _write_report(status_path, state)
                print(f"Verified scene: {job['name']}", flush=True)


def _finish_corpus(plan: Dict, plan_path: Path) -> Path:
    output = Path(plan['roots']['output'])
    policies = {}
    for policy in _POLICIES:
        records, references = [], []
        for job in plan['jobs']:
            if job['policy'] != policy:
                continue

            state = json.loads((Path(plan['roots']['logs']) / 'jobs' / f"{job['name']}.json").read_text())
            if state['status'] != 'complete':
                raise ValueError("All scenes must complete before corpus finalization.")

            _read_reference(state['report'])
            records.extend(_verify_scene_report(plan, job, Path(state['report']['path'])))
            references.append(state['report'])

        eligible = [record for record in records if record['status'] == 'complete']
        summary = {
            'status': 'complete',
            'policy': policy,
            'whole_schedule': summarize_patch_records(records),
            'eligible_population': summarize_patch_records(eligible) if eligible else None,
            'denominators': {'scheduled_frames': len(records), 'eligible_frames': len(eligible)},
            'scene_reports': references,
            'verification': {
                'all_frame_and_artifact_hashes_verified': True,
                'saved_rgb_and_prediction_replay_verified_during_generation': True,
                'aggregate_metrics_recomputed': True,
                'clean_survey_identity_verified': True
            }
        }
        if len(records) != plan['unique_frames']:
            raise ValueError("Policy summary does not cover the full development schedule.")

        path = output / f'{policy}-metrics.json'
        _write_report(path, summary)
        policies[policy] = _reference(path)

    destination = output / 'metrics.json'
    _write_report(destination, {
        'status': 'complete',
        'scope': plan['scope'],
        'plan': _reference(plan_path),
        'policies': policies,
        'limitations': [
            "Local prepared-box metrics, not official NDS; velocity and attributes remain unavailable.",
            "Different selection policies can target different objects; do not pool their denominators.",
            "Ineligible frames remain clean in whole-schedule metrics; disappearances stay in eligible metrics.",
            "Attacks use clean historical BEV and do not establish temporal-memory robustness."
        ]
    })
    return destination


def run_patch_corpus(plan_path: Path, devices: Sequence[str]) -> Path:
    """
    Execute or resume verified scene attempts and pool both evaluation populations.

    Parameters
    ----------
    plan_path : Path
        Frozen development corpus plan from `prepare_patch_corpus`.
    devices : Sequence[str]
        Distinct CUDA worker devices. Each worker processes one complete scene
        at a time. Interrupted attempts are preserved and restarted from frame zero.

    Returns
    -------
    Path
        Final metrics index referencing separate policy reports. Finalization
        verifies scene artifacts and recomputes aggregate metrics from predictions.
    """
    # Keep POSIX locking local so importing model/notebook APIs works on Windows.
    import fcntl

    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Provide distinct CUDA worker devices.")

    plan = _load_corpus_plan(plan_path)
    logs = Path(plan['roots']['logs'])
    with (logs / 'coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This patch corpus already has an active coordinator.") from error

        status_path = logs / 'status.json'
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        if previous and previous['plan'] != _reference(plan_path):
            raise ValueError("The corpus plan changed since its previous execution.")
        if previous.get('status') == 'running':
            for pid in previous.get('worker_pids', []):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    continue

                raise RuntimeError("A previous corpus worker is still alive; do not start duplicate work.")

        for name in devices:
            device = torch.device(name)
            if device.type != 'cuda' or device.index is None or not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
                raise RuntimeError("Each corpus worker requires an available indexed CUDA device.")

        (logs / 'jobs').mkdir(exist_ok=True)
        pending = [job for job in plan['jobs'] if not _completed_scene(plan, job)]
        required_bytes = sum(job['estimated_bytes'] for job in pending)
        for root in (Path(plan['roots']['artifacts']), Path(plan['roots']['output'])):
            parent = root
            while not parent.exists():
                parent = parent.parent

            if shutil.disk_usage(parent).free < required_bytes:
                raise RuntimeError("Insufficient disk space for the estimated remaining corpus.")

        Path(plan['roots']['output']).mkdir(parents=True, exist_ok=True)
        state = {
            'status': 'running',
            'started_unix': time.time(),
            'devices': list(devices),
            'pid': os.getpid(),
            'plan': _reference(plan_path),
            'reused_scenes': len(plan['jobs']) - len(pending),
            'pending_scenes': len(pending),
            'previous_status': previous,
            'worker_pids': []
        }
        context = multiprocessing.get_context('spawn')
        work = context.Queue()
        for job in sorted(pending, key=lambda value: value['estimated_seconds'], reverse=True):
            work.put(job)

        processes = []
        _write_report(status_path, state)
        try:
            for device in devices[:len(pending)]:
                process = context.Process(target=_corpus_worker, args=(plan, work, device))
                process.start()
                processes.append(process)
                state['worker_pids'].append(process.pid)
                _write_report(status_path, state)

            while any(process.is_alive() for process in processes):
                if any(process.exitcode not in (None, 0) for process in processes):
                    raise RuntimeError("A patch corpus worker failed; inspect worker logs and resume the plan.")

                time.sleep(1)

            for process in processes:
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError("A patch corpus worker failed; inspect worker logs and resume the plan.")

            result = _finish_corpus(plan, plan_path)
            state.update(status='complete', finished_unix=time.time(), report=_reference(result))
            _write_report(status_path, state)
            return result
        except BaseException as error:
            for process in processes:
                if process.is_alive():
                    process.terminate()

                process.join()

            state.update(status='failed', error=str(error), finished_unix=time.time())
            _write_report(status_path, state)
            raise
        finally:
            work.cancel_join_thread()
            work.close()
