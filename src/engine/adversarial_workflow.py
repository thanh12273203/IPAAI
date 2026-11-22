import contextlib
import csv
import gc
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import statistics
import tempfile
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

import torch
from torch import Tensor

from .adversarial_corpus import (
    _candidate,
    _json_payload,
    _prediction_tensors,
    _setup,
    _summarize,
    _write_json,
    generate_adversarial_corpus,
    verify_adversarial_corpus
)
from .temporal import TemporalBEVState
from ..attacks import (
    FinalClassificationObjective,
    bounded_random_noise,
    projected_gradient_ascent
)
from ..configs import LossConfig, PGDConfig, PGDCorpusConfig, PGDSweepConfig, RobustnessEvaluationConfig
from ..contracts import DistributionSummary, WorkflowStatus
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    replay_adversarial_observation,
    save_adversarial_observation
)


def _pgd_worker_config(config: PGDCorpusConfig, run_name: str, device: str) -> PGDCorpusConfig:
    return replace(
        config,
        artifact_dir=str(Path(config.artifact_dir) / run_name / 'shards'),
        evaluation=replace(
            config.evaluation,
            device=device,
            output_dir=str(Path(config.evaluation.output_dir) / run_name / 'shards'),
            logging_dir=str(Path(config.evaluation.logging_dir) / run_name / 'shards')
        )
    )


def _pgd_corpus_worker(config: PGDCorpusConfig, name: str, scenes: List[str], console: str, resume: bool) -> None:
    with open(console, 'a', buffering=1, encoding='utf-8') as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            try:
                torch.set_num_threads(config.evaluation.cpu_threads)
                root = Path(config.artifact_dir) / name
                generate_adversarial_corpus(
                    config,
                    name,
                    resume=resume and (root / 'manifest.json').exists(),
                    scene_names=scenes
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                _write_json(Path(config.evaluation.logging_dir) / name / 'status.json', {'status': 'replaying'})
                verify_adversarial_corpus(config, name)
                _write_json(Path(config.evaluation.logging_dir) / name / 'status.json', {'status': 'verified'})
            except BaseException as error:
                _write_json(
                    Path(config.evaluation.logging_dir) / name / 'status.json',
                    {'status': 'failed', 'error': str(error)}
                )
                traceback.print_exc()
                raise


def merge_pgd_shards(config: PGDCorpusConfig, run_name: str) -> Path:
    """
    Pool independently verified scene shards without copying perturbation arrays.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen parent configuration.
    run_name : str
        Parent run whose logging directory contains the immutable worker plan.

    Returns
    -------
    Path
        Global paired metrics, recomputed over the complete scheduled population.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Run name must be one directory name.")

    logs = Path(config.evaluation.logging_dir) / run_name
    root = Path(config.artifact_dir) / run_name
    output = Path(config.evaluation.output_dir) / run_name
    plan = _read_json(logs / 'plan.json')
    if plan['config'] != json.loads(_json_payload(asdict(config))):
        raise ValueError("Parent configuration differs from the frozen worker plan.")

    records = {}
    manifests = []
    expected_scenes = {scene['name']: scene for scene in plan['scenes']}
    seen_scenes = set()
    for worker in plan['workers']:
        name = worker['name']
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError("Worker name must be one directory name.")

        shard = root / 'shards' / name
        manifest = _read_json(shard / 'manifest.json')
        verification = _read_json(output / 'shards' / name / 'replay_verification.json')
        digest = artifact_sha256(shard / 'records.jsonl')
        if (
            manifest['status'] != 'complete'
            or manifest['records_sha256'] != digest
            or verification.get('records_sha256') != digest
            or verification['status'] != 'complete'
            or not verification['predictions_verified']
            or not verification['metrics_match_exactly']
        ):
            raise ValueError("Each shard requires complete, checksum-bound independent replay.")

        provenance = manifest['provenance']
        expected_config = _pgd_worker_config(config, run_name, worker['device'])
        if (
            provenance['config'] != json.loads(_json_payload(asdict(expected_config)))
            or provenance['checkpoint_sha256'] != plan['checkpoint_sha256']
            or provenance['contract_sha256'] != plan['contract_sha256']
            or provenance['scenes'] != [expected_scenes[name] for name in worker['scenes']]
            or provenance['sample_tokens'] != worker['sample_tokens']
            or manifest['sample_tokens'] != worker['sample_tokens']
            or verification['num_samples'] != len(worker['sample_tokens'])
            or seen_scenes.intersection(worker['scenes'])
        ):
            raise ValueError("Shard settings, identity, or complete-scene schedule differ from the plan.")
        if manifests and provenance['preprocessing'] != manifests[0]['provenance']['preprocessing']:
            raise ValueError("Shard preprocessing differs.")

        seen_scenes.update(worker['scenes'])
        rows = [json.loads(line) for line in (shard / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
        if [record['sample_token'] for record in rows] != worker['sample_tokens']:
            raise ValueError("Shard records do not match the scheduled sample chain.")

        for record in rows:
            token = record['sample_token']
            if token in records:
                raise ValueError("Shards contain overlapping sample tokens.")

            delta = (shard / record['delta_path']).resolve()
            if not delta.is_relative_to(shard.resolve()) or artifact_sha256(delta) != record['delta_sha256']:
                raise ValueError("Shard perturbation path or checksum changed after replay.")

            records[token] = {**record, 'delta_path': str(delta.relative_to(root.resolve()))}

        manifests.append(manifest)

    if seen_scenes != set(expected_scenes) or set(records) != set(plan['sample_tokens']):
        raise ValueError("Shards do not cover the full frozen population exactly once.")

    ordered = [records[token] for token in plan['sample_tokens']]
    provenance = {
        **manifests[0]['provenance'],
        'config': plan['config'],
        'scenes': plan['scenes'],
        'sample_tokens': plan['sample_tokens'],
        'worker_manifests': manifests
    }
    report = _summarize(ordered, provenance)
    temporary = root / 'records.jsonl.tmp'
    temporary.write_text(''.join(_json_payload(record) + '\n' for record in ordered), encoding='utf-8')
    temporary.replace(root / 'records.jsonl')
    digest = artifact_sha256(root / 'records.jsonl')
    _write_json(output / 'metrics.json', report)
    _write_json(output / 'replay_verification.json', {
        'status': 'complete',
        'num_samples': len(ordered),
        'records_sha256': digest,
        'predictions_verified': True,
        'metrics_match_exactly': True,
        'scope': "Independent chronological re-inference per shard; global metrics pooled from verified predictions."
    })
    _write_json(root / 'manifest.json', {
        'status': 'complete',
        'checkpoint_sha256': plan['checkpoint_sha256'],
        'records_sha256': digest,
        'sample_tokens': plan['sample_tokens'],
        'provenance': provenance
    })
    return output / 'metrics.json'


def run_parallel_pgd_corpus(config: PGDCorpusConfig, run_name: str, devices: Sequence[str], resume: bool = False) -> Path:
    """
    Generate and independently replay disjoint complete scenes on several GPUs.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen corpus settings shared by every worker.
    run_name : str
        New parent run, or existing parent when explicitly resuming.
    devices : Sequence[str]
        Distinct indexed CUDA devices, with one process per device.
    resume : bool
        Verify the frozen plan and reuse completed scenes.

    Returns
    -------
    Path
        Pooled metrics after all worker replays succeed.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Run name must be one directory name.")
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Provide distinct worker devices.")
    if any(torch.device(device).type != 'cuda' or torch.device(device).index is None for device in devices):
        raise ValueError("Parallel corpus workers require explicit CUDA device indices.")

    if os.name != 'posix':
        raise RuntimeError("Parallel corpus generation requires POSIX file locking.")

    import fcntl

    logs = Path(config.evaluation.logging_dir) / run_name
    roots = [Path(config.artifact_dir) / run_name, Path(config.evaluation.output_dir) / run_name, logs]
    if len({path.resolve() for path in roots}) != 3:
        raise ValueError("Data, logs, and outputs must have distinct run directories.")
    if not resume and any(path.exists() for path in roots):
        raise FileExistsError("Parent run exists; use explicit resume or a new run name.")

    logs.mkdir(parents=True, exist_ok=True)
    with (logs / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu_config = replace(config, evaluation=replace(config.evaluation, device='cpu'))
        source, partition, inference, _ = _setup(cpu_config)
        scenes = partition[f'{config.evaluation.subset}_scenes']
        if len(scenes) < len(devices):
            raise ValueError("There must be at least one complete scene per worker.")

        dataset = inference.dataset
        tokens = {
            scene['name']: [token for token in dataset.sample_tokens if dataset.samples[token]['scene_token'] == scene['token']]
            for scene in scenes
        }
        if any(not chain for chain in tokens.values()):
            raise ValueError("Every scheduled scene must have a complete keyframe chain.")

        workers = [
            dict(name=f'worker-{index}', device=device, scenes=[], sample_tokens=[])
            for index, device in enumerate(devices)
        ]
        for scene in sorted(scenes, key=lambda item: -len(tokens[item['name']])):
            worker = min(workers, key=lambda item: len(item['sample_tokens']))
            worker['scenes'].append(scene['name'])
            worker['sample_tokens'].extend(tokens[scene['name']])

        for worker in workers:
            worker['scenes'] = [scene['name'] for scene in scenes if scene['name'] in worker['scenes']]
            worker['sample_tokens'] = [token for name in worker['scenes'] for token in tokens[name]]

        plan = {
            'config': asdict(config),
            'checkpoint_sha256': source['checkpoint_sha256'],
            'contract_sha256': source['contract_sha256'],
            'scenes': scenes,
            'sample_tokens': [token for scene in scenes for token in tokens[scene['name']]],
            'workers': workers,
            'source_sha256': {
                str(path): artifact_sha256(path)
                for folder in ('src', 'scripts')
                for path in sorted(Path(folder).rglob('*.py'))
            }
        }
        plan = json.loads(_json_payload(plan))
        if resume:
            if plan != _read_json(logs / 'plan.json'):
                raise ValueError("Frozen configuration, source files, or worker schedule changed.")
        else:
            _write_json(logs / 'plan.json', plan)
            _write_json(logs / 'config.json', asdict(config))
            _write_json(logs / 'source.json', source)

        del inference, dataset
        gc.collect()
        processes = []
        started = time.time()
        try:
            _write_json(logs / 'status.json', {'status': 'running', 'started_unix': started})
            for worker in workers:
                worker_config = _pgd_worker_config(config, run_name, worker['device'])
                process = multiprocessing.get_context('spawn').Process(
                    target=_pgd_corpus_worker,
                    args=(
                        worker_config,
                        worker['name'],
                        worker['scenes'],
                        str(logs / f"{worker['name']}.console.log"),
                        resume
                    )
                )
                process.start()
                processes.append(process)
                print(f"Started {worker['name']} on {worker['device']}: {len(worker['scenes'])} scenes, {len(worker['sample_tokens'])} frames", flush=True)

            while any(process.is_alive() for process in processes):
                if any(process.exitcode not in (None, 0) for process in processes):
                    raise RuntimeError("A PGD worker failed; inspect its console and status files.")

                for process in processes:
                    process.join(timeout=1)

            if any(process.exitcode != 0 for process in processes):
                raise RuntimeError("A PGD worker failed; inspect its console and status files.")

            result = merge_pgd_shards(config, run_name)
            _write_json(logs / 'status.json', {'status': 'complete', 'elapsed_seconds': time.time() - started})
            return result
        except BaseException as error:
            for process in processes:
                if process.is_alive():
                    process.terminate()

            for process in processes:
                process.join()

            _write_json(logs / 'status.json', {'status': 'failed', 'error': str(error)})
            raise


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _contract(provenance: Dict[str, Any]) -> Dict[str, Any]:
    contract = json.loads(json.dumps(provenance))
    contract['config']['evaluation'].pop('device')
    contract['environment'].pop('device')
    return contract


def _distribution(values: List[float]) -> DistributionSummary:
    return {'values': values, 'mean': statistics.mean(values), 'std': statistics.stdev(values), 'min': min(values), 'max': max(values)}


def _verify_sweep(
    root: Path,
    reference_contract: Optional[Dict[str, Any]] = None,
    reference_rows: Optional[List[Dict[str, Any]]] = None
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    manifest = _read_json(root / 'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError("All sweep repeats must be complete.")

    provenance = manifest['provenance']
    contract = _contract(provenance)
    if reference_contract is not None and contract != reference_contract:
        raise ValueError("Repeat settings, checkpoint, preprocessing, or environment differ.")

    reference_contract = contract
    if artifact_sha256(root / 'history_sources.json') != manifest['history_sources_sha256']:
        raise ValueError("Clean history provenance hash mismatch.")

    original = _read_json(Path(provenance['config']['evaluation']['output_dir']) / root.name / 'metrics.json')
    variants = {}
    for name, attack in provenance['config']['variants'].items():
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError("Variant must be one directory name.")

        path = root / name / 'records.json'
        if artifact_sha256(path) != manifest['records_sha256'][name]:
            raise ValueError("Sweep record hash mismatch.")

        rows = _read_json(path)
        tokens = [row['sample_token'] for row in rows]
        expected_count = len(provenance['config']['scenes']) * len(provenance['config']['frame_indices'])
        if len(rows) != expected_count or len(set(tokens)) != len(tokens):
            raise ValueError("Sweep must contain every unique selected frame.")
        if reference_rows is None:
            reference_rows = rows

        metrics = {arm: NuScenesDetectionMetrics() for arm in ('clean', 'random_noise', 'pgd')}
        for row, reference in zip(rows, reference_rows):
            if not row.get('serialization_verified') or row['linf'] > attack['epsilon'] + 1e-7:
                raise ValueError("Sweep replay or perturbation-budget verification failed.")

            for key in ('sample_token', 'seed', 'warmup_tokens', 'observation_sha256', 'source_image_sha256', 'targets'):
                if row[key] != reference[key]:
                    raise ValueError("Repeat sample order, seed, source, history, or targets differ.")

            for arm in ('clean', 'random_noise'):
                if row['predictions'][arm] != reference['predictions'][arm]:
                    raise ValueError("Matched clean/noise predictions differ across repeat settings.")

            delta = (root / name / row['delta_path']).resolve()
            if not delta.is_relative_to((root / name).resolve()) or artifact_sha256(delta) != row['delta_sha256']:
                raise ValueError("Invalid perturbation path or hash.")

            for arm, metric in metrics.items():
                metric.update([row['sample_token']], [_prediction_tensors(row['predictions'][arm])], [_prediction_tensors(row['targets'])])

        arms = {arm: json.loads(json.dumps(metric.compute())) for arm, metric in metrics.items()}
        if arms != original['variants'][name]['arms']:
            raise ValueError("Recomputed repeat metrics differ from generation.")

        before_half = [max(point['objective'] for point in row['trace'] if point['iteration'] <= attack['iterations'] // 2) for row in rows]
        before_quarter = [max(point['objective'] for point in row['trace'] if point['iteration'] <= 3 * attack['iterations'] // 4) for row in rows]
        best = [row['best_objective'] for row in rows]
        variants[name] = {
            'arms': arms,
            'runtime_seconds': sum(row['runtime_seconds'] for row in rows),
            'mean_best_objective': statistics.mean(best),
            'mean_objective_gain_second_half': statistics.mean(last - first for first, last in zip(before_half, best)),
            'mean_objective_gain_final_quarter': statistics.mean(last - first for first, last in zip(before_quarter, best)),
            'selected_iterations': [row['selected_iteration'] for row in rows],
            'selected_restarts': [row['selected_restart'] for row in rows],
            'improved_samples': sum(row['attack_status'] == 'improved' for row in rows)
        }

    return contract, reference_rows, {'root': str(root), 'device': provenance['environment']['device'], 'variants': variants}


def report_pgd_repeats(roots: Sequence[Path], destination: Path, baseline: str = 'baseline_20') -> Path:
    """
    Verify paired sweep repeats and summarize regeneration variability.

    Parameters
    ----------
    roots : Sequence[Path]
        Distinct completed sweep artifact directories. Settings and environment
        must match except for the execution device index.
    destination : Path
        Output JSON path; a sibling CSV contains the compact comparison table.
    baseline : str
        Variant used for paired per-repeat mAP differences.

    Returns
    -------
    Path
        Report with recomputed metrics, sample standard deviations, paired
        differences, and within-trajectory objective gains. Repeat variability
        is conditional on the selected frames and is not a dataset confidence
        interval. GPU indices may differ but GPU models must match.
    """
    if len(roots) < 2 or len({root.resolve() for root in roots}) != len(roots):
        raise ValueError("Repeat reporting requires at least two distinct runs.")

    reference_contract = None
    reference_rows = None
    repeats = []
    for root in roots:
        reference_contract, reference_rows, verified = _verify_sweep(root, reference_contract, reference_rows)
        repeats.append(verified)

    names = reference_contract['config']['variants']
    if baseline not in names:
        raise ValueError("Baseline variant is absent from the repeats.")

    summary = {}
    for name in names:
        values = [repeat['variants'][name] for repeat in repeats]
        summary[name] = {
            'attack': names[name],
            'pgd_mAP': _distribution([value['arms']['pgd']['mAP'] for value in values]),
            'paired_mAP_difference_from_baseline': _distribution(
                [repeat['variants'][name]['arms']['pgd']['mAP'] - repeat['variants'][baseline]['arms']['pgd']['mAP'] for repeat in repeats]
            ),
            'runtime_seconds': _distribution([value['runtime_seconds'] for value in values]),
            'mean_best_objective': _distribution([value['mean_best_objective'] for value in values]),
            'mean_objective_gain_final_quarter': _distribution([value['mean_objective_gain_final_quarter'] for value in values])
        }

    report = {
        'status': 'complete',
        'contract': reference_contract,
        'num_repeats': len(repeats),
        'num_samples_per_variant': len(reference_rows),
        'hashes_and_metrics_verified': True,
        'baseline': baseline,
        'summary': summary,
        'repeats': repeats,
        'notes': (
            "Fixed-seed regeneration repeats on identical development frames. "
            "Standard deviations describe these repeats, not dataset uncertainty. "
            "Device indices may differ; saved configuration and GPU model match. "
            "Lower mAP means stronger degradation. Objective convergence and mAP stability are different criteria."
        )
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(destination)
    with destination.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'variant', 'mAP_mean', 'mAP_std', 'mAP_min',
            'mAP_max', 'paired_difference_mean', 'runtime_mean_seconds',
            'final_quarter_objective_gain_mean'
        ])
        for name, value in summary.items():
            metric = value['pgd_mAP']
            writer.writerow([
                name,
                metric['mean'],
                metric['std'],
                metric['min'],
                metric['max'],
                value['paired_mAP_difference_from_baseline']['mean'],
                value['runtime_seconds']['mean'],
                value['mean_objective_gain_final_quarter']['mean']
            ])

    return destination


def freeze_pgd_evaluation(sweep_root: Path, destination: Path, tolerance: float = 0.005) -> Path:
    """
    Audit broader development evidence and freeze a primary evaluation config.

    Parameters
    ----------
    sweep_root : Path
        Completed sweep covering every frozen development scene. Variants must
        share the classification objective, camera support, budget, and seed.
    destination : Path
        New directory for immutable decision metadata and evaluation YAML.
    tolerance : float
        Maximum mAP difference from the strongest variant when choosing the
        fastest qualifying setting. Must be declared before running the sweep.

    Returns
    -------
    Path
        Frozen evaluation YAML. Incomplete evidence, changed artifacts, or a
        selected attack failing to beat both clean and noise controls raises.
        This practical rule does not prove optimization convergence.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Selection tolerance must be finite and nonnegative.")
    if destination.exists():
        raise FileExistsError("Frozen settings already exist; never overwrite an evaluation decision.")

    contract, rows, verified = _verify_sweep(sweep_root)
    manifest = _read_json(sweep_root / 'manifest.json')
    evaluation = manifest['provenance']['config']['evaluation']
    partition = _read_json(Path(evaluation['manifest_path']))
    source = _read_json(Path(evaluation['source_path']))
    if source['checkpoint_sha256'] != contract['checkpoint_sha256'] or source['contract_sha256'] != contract['contract_sha256']:
        raise ValueError("Frozen model source differs from development evidence.")

    development = {scene['name'] for scene in partition['development_scenes']}
    if set(contract['config']['scenes']) != development:
        raise ValueError("Freezing requires evidence from every development scene.")
    if source.get('schema_version') == 2:
        if partition != source.get('experiment_partition'):
            raise ValueError("Development partition differs from the pretraining detector binding.")
    elif contract['checkpoint_sha256'] != partition['checkpoint_sha256'] or contract['contract_sha256'] != partition['contract_sha256']:
        raise ValueError("Development partition and sweep checkpoint differ.")

    variants = contract['config']['variants']
    if any(tuple(attack['cameras']) != ('CAM_FRONT',) for attack in variants.values()):
        raise ValueError("This freeze workflow is scoped to the primary front-camera attack.")

    fixed = [{key: value for key, value in attack.items() if key in ('cameras', 'epsilon', 'seed', 'objective')} for attack in variants.values()]
    if any(item != fixed[0] for item in fixed) or any(attack.get('objective', 'classification') != 'classification' for attack in variants.values()):
        raise ValueError("Freeze one classification threat model at a time.")

    summaries = verified['variants']
    strongest = min(value['arms']['pgd']['mAP'] for value in summaries.values())
    eligible = [name for name, value in summaries.items() if value['arms']['pgd']['mAP'] <= strongest + tolerance]
    selected = min(eligible, key=lambda name: (summaries[name]['runtime_seconds'], name))
    arms = summaries[selected]['arms']
    if arms['pgd']['mAP'] >= min(arms['clean']['mAP'], arms['random_noise']['mAP']):
        raise ValueError("Selected PGD must outperform both clean and random-noise controls before evaluation.")

    config = PGDCorpusConfig(
        evaluation=RobustnessEvaluationConfig(**{**evaluation, 'subset': 'evaluation'}),
        attack=PGDConfig(**variants[selected]),
        protocol='isolated',
        artifact_dir=contract['config']['artifact_dir']
    )
    payload = {
        'evaluation': asdict(config.evaluation),
        'attack': asdict(config.attack),
        'generation': {key: value for key, value in asdict(config).items() if key not in ('evaluation', 'attack')}
    }
    decision = {
        'status': 'frozen',
        'rule': "Fastest measured setting within the declared mAP tolerance of the strongest development setting; must beat clean and bounded-noise controls.",
        'tolerance_mAP': tolerance,
        'selected_variant': selected,
        'eligible_variants': eligible,
        'development_scenes': len(development),
        'development_frames': len(rows),
        'evidence': str(sweep_root),
        'evidence_manifest_sha256': artifact_sha256(sweep_root / 'manifest.json'),
        'partition_sha256': artifact_sha256(Path(evaluation['manifest_path'])),
        'source_sha256': artifact_sha256(Path(evaluation['source_path'])),
        'checkpoint_sha256': contract['checkpoint_sha256'],
        'contract_sha256': contract['contract_sha256'],
        'variants': summaries,
        'convergence_proven': False,
        'scope': (
            "Primary front-camera classification PGD with isolated clean history. "
            "No selection uses evaluation outcomes. "
            "Other camera masks and temporal protocols are separate experiments."
        )
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + '-', dir=destination.parent))
    try:
        config_path = temporary / 'evaluation.yaml'
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        decision['evaluation_config_sha256'] = artifact_sha256(config_path)
        (temporary / 'decision.json').write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise

    return destination / 'evaluation.yaml'


def run_pgd_sweep(config: PGDSweepConfig, run_name: str, resume: bool = False) -> Path:
    """
    Compare named PGD settings on fixed development frames with clean history.

    Parameters
    ----------
    config : PGDSweepConfig
        Named attack variants and explicit scene-relative frame indices.
    run_name : str
        New run directory shared by logs, reports, and perturbation artifacts.

    resume : bool
        Validate saved trial prefixes, rebuild clean history, and re-infer saved
        observations before reusing completed trials. Incomplete trials rerun.

    Returns
    -------
    Path
        Paired metrics report, with objective traces and replayable FP32 deltas
        saved for every variant and frame. Partial runs are never marked complete.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("`run_name` must be one directory name.")

    root = Path(config.artifact_dir) / run_name
    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    paths = (root, output, logs)
    if len({path.resolve() for path in paths}) != 3:
        raise ValueError("Sweep artifact, output, and log directories must differ.")
    if not resume and any(path.exists() for path in paths):
        raise FileExistsError("Sweep requires new directories unless explicitly resuming.")
    if resume and not (root / 'manifest.json').is_file():
        raise ValueError("Sweep resume requires an existing manifest.")

    source, partition, inference, transform = _setup(config)
    development = {scene['name']: scene['token'] for scene in partition['development_scenes']}
    if any(scene not in development for scene in config.scenes):
        raise ValueError("Sweep scenes must belong to the frozen development partition.")

    model, dataset = inference.model, inference.dataset
    scenes = {}
    for name in config.scenes:
        indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == development[name]]
        if max(config.frame_indices) >= len(indices):
            raise ValueError("Sweep frame selection extends past a development scene.")

        scenes[name] = indices

    device = torch.device(config.evaluation.device)
    criterion = FinalClassificationObjective(LossConfig(**source['contract']['loss']), inference.data_config.center_range).eval()
    environment = {
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'precision': 'fp32',
        'cpu_threads': torch.get_num_threads(),
        'matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32
    }
    provenance = {
        'config': asdict(config),
        'checkpoint_sha256': source['checkpoint_sha256'],
        'contract_sha256': source['contract_sha256'],
        'preprocessing': asdict(inference.data_config),
        'environment': environment,
        'protocol': 'isolated_frame_clean_history'
    }
    if resume:
        prior = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if _json_payload(prior['provenance']) != _json_payload(provenance):
            raise ValueError("Sweep resume configuration, model, or environment changed.")

    for path in paths:
        path.mkdir(parents=True, exist_ok=resume)

    _write_json(logs / 'config.json', asdict(config))
    _write_json(logs / 'source.json', source)
    _write_json(logs / 'environment.json', environment)
    _write_json(logs / 'status.json', {'status': 'running'})
    _write_json(root / 'manifest.json', {'status': 'running', 'provenance': provenance})
    records = {name: [] for name in config.variants}
    expected = [dataset.sample_tokens[indices[frame]] for indices in scenes.values() for frame in config.frame_indices]
    if resume:
        for name in records:
            path = root / name / 'records.json'
            records[name] = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
            rows = records[name]
            if [row['sample_token'] for row in rows] != expected[:len(rows)] or len(rows) > len(expected):
                raise ValueError("Saved sweep trials must form the exact scheduled prefix.")

    completed = {name: {row['sample_token']: row for row in rows} for name, rows in records.items()}
    history_sources = []
    before = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
    try:
        for scene_name, indices in scenes.items():
            state = TemporalBEVState()
            warmup_tokens = []
            for frame_index, index in enumerate(indices[:max(config.frame_indices) + 1]):
                sample = dataset[index]
                history_sources.append({
                    'sample_token': sample['sample_token'],
                    'source_image_sha256': [artifact_sha256(path) for path in sample['camera_paths'][-1]]
                })
                batch = move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device)
                rgb = batch['images'][:, -1]
                with torch.no_grad():
                    clean = _candidate(model, state, batch, rgb, transform)

                if frame_index in config.frame_indices:
                    for name, base_attack in config.variants.items():
                        if sample['sample_token'] in completed[name]:
                            saved = completed[name][sample['sample_token']]
                            if saved['warmup_tokens'] != warmup_tokens or saved['frame_index'] != frame_index or not saved['serialization_verified']:
                                raise ValueError("Saved trial history or verification status changed.")

                            saved_seed = int.from_bytes(hashlib.sha256(f"{base_attack.seed}:{sample['sample_token']}".encode()).digest()[:8], 'big') % (2**63 - 1)
                            targets = {key: batch['targets'][0][key].cpu().tolist() for key in ('boxes', 'labels')}
                            if (
                                saved['seed'] != saved_seed
                                or saved['cameras'] != list(base_attack.cameras)
                                or saved['epsilon'] != base_attack.epsilon
                                or saved['targets'] != targets
                            ):
                                raise ValueError("Saved trial attack settings or targets changed.")

                            with torch.no_grad():
                                for arm in ('clean', 'random_noise', 'pgd'):
                                    replayed = replay_adversarial_observation(root / name, sample, saved, 'pgd' if arm == 'clean' else arm)['images'].to(device)
                                    proposed = clean if arm == 'clean' else _candidate(model, state, batch, replayed, transform)
                                    decoded = model.detection_head.decode(proposed.output)[0]
                                    for key, value in decoded.items():
                                        expected_value = torch.tensor(saved['predictions'][arm][key], dtype=value.dtype, device=device).reshape(value.shape)
                                        torch.testing.assert_close(value, expected_value, rtol=1e-5, atol=1e-6)

                            print(f"Verified saved trial {scene_name} frame {frame_index} {name}", flush=True)
                            continue

                        started = time.perf_counter()
                        seed = int.from_bytes(hashlib.sha256(f"{base_attack.seed}:{sample['sample_token']}".encode()).digest()[:8], 'big') % (2**63 - 1)
                        attack = replace(base_attack, seed=seed)
                        if device.type == 'cuda':
                            torch.cuda.synchronize(device)
                            torch.cuda.reset_peak_memory_stats(device)

                        def objective(value: Tensor) -> Tensor:
                            proposed = _candidate(
                                model,
                                state,
                                batch,
                                value,
                                transform,
                                decoder_gradient_policy=attack.decoder_gradient_policy
                            )
                            return criterion(proposed.output, batch['targets'])

                        result = projected_gradient_ascent(
                            rgb=rgb,
                            objective=objective,
                            config=attack,
                            empty_targets=len(batch['targets'][0]['labels']) == 0
                        )

                        observations = {'pgd': result.rgb, 'random_noise': bounded_random_noise(rgb, attack)}
                        record = save_adversarial_observation(
                            root / name,
                            sample,
                            observations,
                            list(attack.cameras),
                            attack.epsilon,
                            {
                                'variant': name,
                                'frame_index': frame_index,
                                'warmup_tokens': list(warmup_tokens),
                                'scheduled': True,
                                'seed': seed,
                                'attack_status': result.status,
                                'empty_targets': result.empty_targets,
                                'unperturbed_current_objective': result.clean_objective,
                                'best_objective': result.best_objective,
                                'selected_iteration': result.iteration,
                                'selected_restart': result.restart,
                                'linf': result.linf,
                                'trace': result.trace
                            }
                        )

                        record['predictions'] = {}
                        record['targets'] = {key: batch['targets'][0][key].cpu().tolist() for key in ('boxes', 'labels')}
                        with torch.no_grad():
                            for arm in ('clean', 'random_noise', 'pgd'):
                                if arm == 'clean':
                                    proposed = clean
                                else:
                                    replay = replay_adversarial_observation(root / name, sample, record, arm)['images'].to(device)
                                    torch.testing.assert_close(replay, observations[arm], rtol=0, atol=0)
                                    proposed = _candidate(model, state, batch, replay, transform)
                                    original = _candidate(model, state, batch, observations[arm], transform)
                                    for key in ('class_logits', 'box_predictions'):
                                        torch.testing.assert_close(proposed.output[key], original.output[key], rtol=1e-5, atol=1e-6)

                                decoded = model.detection_head.decode(proposed.output)[0]
                                record['predictions'][arm] = {key: value.cpu().tolist() for key, value in decoded.items()}

                        if before != {
                            key: value._version for key, value in model.state_dict(keep_vars=True).items()
                        } or any(p.grad is not None for p in model.parameters()):
                            raise RuntimeError("Sweep changed model state or populated parameter gradients.")
                        if device.type == 'cuda':
                            torch.cuda.synchronize(device)

                        record['runtime_seconds'] = time.perf_counter() - started
                        record['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
                        record['serialization_verified'] = True
                        records[name].append(record)
                        _write_json(root / name / 'records.json', records[name])
                        _write_json(
                            logs / 'progress.json',
                            {
                                'scene': scene_name,
                                'frame_index': frame_index,
                                'variant': name,
                                'completed_trials': sum(len(rows) for rows in records.values())
                            }
                        )
                        print(f"Sweep {scene_name} frame {frame_index} {name}: {record['runtime_seconds']:.1f}s", flush=True)

                state.commit(clean)
                warmup_tokens.append(sample['sample_token'])

        summaries = {name: _summarize(rows, provenance) for name, rows in records.items()}
        for name, summary in summaries.items():
            summary.pop('provenance')
            summary['mean_clean_objective'] = sum(row['unperturbed_current_objective'] for row in records[name]) / len(records[name])
            summary['mean_best_objective'] = sum(row['best_objective'] for row in records[name]) / len(records[name])
            summary['attack'] = asdict(config.variants[name])

        _write_json(root / 'history_sources.json', history_sources)
        _write_json(root / 'manifest.json', {
            'status': 'complete',
            'provenance': provenance,
            'records_sha256': {name: artifact_sha256(root / name / 'records.json') for name in records},
            'history_sources_sha256': artifact_sha256(root / 'history_sources.json')
        })
        _write_json(output / 'metrics.json', {'provenance': provenance, 'variants': summaries})
        with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow([
                'variant', 'epsilon', 'step_size', 'iterations',
                'restarts', 'samples', 'clean_mAP', 'noise_mAP',
                'pgd_mAP', 'mean_best_objective', 'runtime_seconds'
            ])
            for name, summary in summaries.items():
                attack = config.variants[name]
                writer.writerow([
                    name,
                    attack.epsilon,
                    attack.step_size,
                    attack.iterations,
                    attack.restarts,
                    summary['num_samples'],
                    summary['arms']['clean']['mAP'],
                    summary['arms']['random_noise']['mAP'],
                    summary['arms']['pgd']['mAP'],
                    summary['mean_best_objective'],
                    summary['runtime_seconds']
                ])

        _write_json(logs / 'status.json', {'status': 'complete'})
    except BaseException as error:
        _write_json(logs / 'status.json', {'status': 'failed', 'error': str(error)})
        raise

    return output / 'metrics.json'


def _write_status(path: Path, state: WorkflowStatus) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
    print(f"Workflow: {state['stage']} ({state['status']})", flush=True)


def _release_memory(device: str) -> None:
    gc.collect()
    if torch.device(device).type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def run_pgd_evaluation_workflow(
    config_path: Path,
    device: str,
    run_name: str,
    tolerance: float = 0.005,
    resume: bool = False
) -> Path:
    """
    Validate on development scenes, freeze settings, generate, and verify replay.

    Parameters
    ----------
    config_path : Path
        Broader development sweep YAML. Its variants and selection tolerance
        are recorded before any evaluation observations are attacked.
    device : str
        One GPU or CPU device for sequential stage execution.
    run_name : str
        Workflow identifier; development and evaluation runs receive suffixes.
    tolerance : float
        Predeclared mAP tolerance for the fastest qualifying development setting.
    resume : bool
        Re-verify completed development trials and resume missing trials. Resume
        evaluation at scene boundaries after auditing frozen settings.

    Returns
    -------
    Path
        Independent evaluation replay report. Workflow status is complete only
        after every scene and all replay checks succeed. Exceptions stop the
        workflow and persist a failed stage without starting dependent stages.
    """
    import fcntl

    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("Workflow name must be one directory name.")

    sweep = PGDSweepConfig.load(config_path)
    sweep = replace(sweep, evaluation=replace(sweep.evaluation, device=device))
    torch.set_num_threads(sweep.evaluation.cpu_threads)
    logs = Path(sweep.evaluation.logging_dir) / run_name
    frozen = Path('configs/adversarial/frozen') / run_name
    sweep_name, evaluation_name = run_name + '-development', run_name + '-evaluation'
    sweep_root = Path(sweep.artifact_dir) / sweep_name
    plan = {
        'sweep': asdict(sweep),
        'config_sha256': artifact_sha256(config_path),
        'partition_sha256': artifact_sha256(Path(sweep.evaluation.manifest_path)),
        'source_sha256': artifact_sha256(Path(sweep.evaluation.source_path)),
        'tolerance_mAP': tolerance,
        'evaluation_run': evaluation_name,
        'frozen_directory': str(frozen)
    }
    plan = json.loads(json.dumps(plan, allow_nan=False))
    if logs.exists() and not resume:
        raise FileExistsError("Workflow exists; use explicit resume or a new name.")
    if resume and not (logs / 'plan.json').is_file():
        raise ValueError("Resume requires a saved workflow plan.")

    logs.mkdir(parents=True, exist_ok=True)
    with (logs / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = logs / 'plan.json'
        if resume:
            if json.loads(plan_path.read_text(encoding='utf-8')) != plan:
                raise ValueError("Workflow inputs or selection rule changed.")
        else:
            with plan_path.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(plan, indent=2, allow_nan=False) + '\n')

        state = WorkflowStatus(status='running', stage='development', evaluation_run=evaluation_name)
        status_path = logs / 'status.json'
        _write_status(status_path, state)
        try:
            if sweep_root.exists():
                manifest_path = sweep_root / 'manifest.json'
                manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
                if manifest['provenance']['config'] != json.loads(json.dumps(asdict(sweep))):
                    raise ValueError("Development evidence differs from the workflow plan.")
                if manifest.get('status') != 'complete':
                    run_pgd_sweep(sweep, sweep_name, resume=True)
            else:
                run_pgd_sweep(sweep, sweep_name)

            _release_memory(device)
            for path, key in (
                (config_path, 'config_sha256'),
                (Path(sweep.evaluation.manifest_path), 'partition_sha256'),
                (Path(sweep.evaluation.source_path), 'source_sha256')
            ):
                if artifact_sha256(path) != plan[key]:
                    raise ValueError("Workflow inputs changed during development validation.")

            state['stage'] = 'freeze'
            _write_status(status_path, state)
            if frozen.exists():
                audit_parent = Path(tempfile.mkdtemp(prefix='pgd-freeze-audit-'))
                try:
                    audited = freeze_pgd_evaluation(sweep_root, audit_parent / 'frozen', tolerance)
                    for name in ('decision.json', 'evaluation.yaml'):
                        if (audited.parent / name).read_bytes() != (frozen / name).read_bytes():
                            raise ValueError("Frozen settings differ from verified development evidence.")
                finally:
                    shutil.rmtree(audit_parent)

                config = frozen / 'evaluation.yaml'
            else:
                config = freeze_pgd_evaluation(sweep_root, frozen, tolerance)

            corpus = PGDCorpusConfig.load(config)
            state['frozen_config'] = str(config)
            state['stage'] = 'evaluation_generation'
            _write_status(status_path, state)
            root = Path(corpus.artifact_dir) / evaluation_name
            manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8')) if (root / 'manifest.json').exists() else {}
            if manifest.get('status') != 'complete':
                generate_adversarial_corpus(corpus, evaluation_name, resume=bool(manifest))

            _release_memory(device)
            state['stage'] = 'evaluation_replay'
            _write_status(status_path, state)
            report = verify_adversarial_corpus(corpus, evaluation_name)
            state.update(status='complete', stage='complete', replay_report=str(report))
            _write_status(status_path, state)
            return report
        except BaseException as error:
            state.update(status='failed', error=str(error))
            _write_status(status_path, state)
            raise
